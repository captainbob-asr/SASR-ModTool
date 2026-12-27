"""Track Studio - core (no GUI): load a Wii (.sif/.sig) or PC (.zif/.zig) track, hold its editable data and write the edits back.

The viewer / editor (trackstudio_gui.py) is a thin layer over this module; everything here can be used and tested without Tk.

What can be edited and how it is written back (all through the existing, game-tested importers of the tool):
  racing line (waypoints)  -> trackedit.import_lap        (TRAK rebuilt: waypoints, road edges, start line, checkpoints, grid slots)
  cameras                  -> trackedit.import_cameras    (positions / rotations in cameras.Forest; a track without cameras gets some)
  collision                -> trackedit.import_collision  (COLI rebuilt from a collision OBJ)
  visual model             -> sifwiiimport / sifpcimport  (an edited OBJ exported from the track)
"""
import csv
import math
import os
import re
import shutil
import struct
import tempfile
import zlib

import numpy as np

from . import sif as S
from . import trackedit
from . import wiitrackdata as WD


# ------------------------------------------------------------------------------------------------------------- helpers
def read_maybe_zlib(path):
    """File bytes; a zlib-compressed .zif / .zig (as stored in the PC archives) is decompressed."""
    b = open(path, "rb").read()
    if len(b) > 2 and b[0] == 0x78 and b[1] in (0x01, 0x5E, 0x9C, 0xDA):
        try:
            return zlib.decompress(b)
        except zlib.error:
            pass
    return b


def companion(path):
    stem, ext = os.path.splitext(path)
    m = {".sif": ".sig", ".zif": ".zig", ".sig": ".sif", ".zig": ".zif"}
    e = m.get(ext.lower())
    if not e:
        return None
    for c in (stem + e, stem + e.upper()):
        if os.path.exists(c):
            return c
    return stem + e


def _norm(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _f(r, k, d=0.0):
    try:
        return float(r[k])
    except (KeyError, ValueError, TypeError):
        return d


# ------------------------------------------------------------------------------------------------------------- project
class Track:
    """An opened track and its editable data.  Coordinates are the file's own (no scaling)."""

    def __init__(self):
        self.work = tempfile.mkdtemp(prefix="sasr_track_")
        self.path = self.zig = None          # decompressed working copies of the track files
        self.src_path = None                 # what the user opened
        self.platform = ""
        self.other_routes = []
        self.clips = []
        self.waypoints = []                  # dicts: name x y z fwd up dist width
        self.objects = []                    # lap objects (read only): kind x y z fwd width dist
        self.cams = []                       # dicts: name kind x y z rot(4)
        self.coll = None                     # dict V (n,3), T (m,3), S (m,) surface index, names [str]
        self.scratch = None                  # from-scratch track options (road_png, kerbs, ground) or None
        self._scratch_sig = None
        self.mesh = None                     # dict V (n,3), T (m,3), C (m,3) rgb 0..1
        self.dirty = set()                   # {"line", "cams", "coll", "model"}
        self.auto_cams = False               # a track without cameras: let the importer place some along the racing line
        self.new_coll = None                 # path of a collision OBJ to import
        self.summary = ""
        self.log = print

    # --------------------------------------------------------------------------------------------- open
    def close(self):
        shutil.rmtree(self.work, ignore_errors=True)

    def open(self, path, log=print, want_mesh=True):
        self.log = log
        self.src_path = path
        zp = companion(path)
        base = os.path.splitext(path)[0]
        main = path if path.lower().endswith((".sif", ".zif")) else (zp or path)
        sec = companion(main)
        if not sec or not os.path.exists(sec):
            raise ValueError("the matching .sig / .zig next to %s was not found" % main)
        pc = main.lower().endswith(".zif")
        self.platform = "pc" if pc else "wii"
        self.path = os.path.join(self.work, "track" + (".zif" if pc else ".sif"))
        self.zig = os.path.join(self.work, "track" + (".zig" if pc else ".sig"))
        open(self.path, "wb").write(read_maybe_zlib(main))
        open(self.zig, "wb").write(read_maybe_zlib(sec))
        data = os.path.join(self.work, "data")
        if os.path.isdir(data):
            shutil.rmtree(data)
        WD.run(self.path, self.zig, data, log=lambda s: None)
        self.summary = open(os.path.join(data, "summary.txt")).read() if os.path.exists(os.path.join(data, "summary.txt")) else ""
        self._read_waypoints(data)
        self._read_objects(data)
        self._read_cams(data)
        self._read_collision(data)
        self.mesh = self._read_mesh(log) if want_mesh else None
        try:
            self.clips = camera_clips(self.path)
        except Exception as ex:                  # an unusual camera forest: the simulators just have no clips
            log("camera clips not read: %s" % ex)
            self.clips = []
        self.dirty = set()
        self.new_coll = None
        return self

    def _rows(self, data, name):
        p = os.path.join(data, name)
        if not os.path.exists(p):
            return []
        with open(p, newline="") as f:
            return list(csv.DictReader(f))

    def _read_waypoints(self, data):
        self.waypoints = []
        self.other_routes = []               # waypoints of shortcut routes: shown, but not kept by the rebuilt TRAK (one route only)
        for r in self._rows(data, "waypoints.csv"):
            tgt = self.other_routes if re.match(r"waypoint_([1-9]\d*)_", r["name"]) else self.waypoints
            tgt.append(dict(name=r["name"], pos=np.array([_f(r, "x"), _f(r, "y"), _f(r, "z")]),
                                       fwd=np.array([_f(r, "fwd_x"), _f(r, "fwd_y"), _f(r, "fwd_z")]),
                                       up=np.array([_f(r, "up_x"), _f(r, "up_y", 1), _f(r, "up_z")]),
                                       dist=_f(r, "distance"), width=_f(r, "road_width", 40)))

    def _read_objects(self, data):
        self.objects = []
        for r in self._rows(data, "lap_objects.csv"):
            self.objects.append(dict(kind=r.get("meaning", "?"), flags=r.get("type_flags", ""), pos=np.array([_f(r, "x"), _f(r, "y"), _f(r, "z")]),
                                     fwd=np.array([_f(r, "fwd_x"), _f(r, "fwd_y"), _f(r, "fwd_z")]), width=_f(r, "width"), dist=_f(r, "distance"), row=r))

    def _read_cams(self, data):
        self.cams = []
        for r in self._rows(data, "cameras.csv"):
            self.cams.append(dict(name=r["name"], kind=r.get("kind", ""), pos=np.array([_f(r, "x"), _f(r, "y"), _f(r, "z")]),
                                  rot=np.array([_f(r, "rot_x"), _f(r, "rot_y"), _f(r, "rot_z"), _f(r, "rot_w", 1)]), row=r))

    def _read_collision(self, data):
        p = os.path.join(data, "collision.obj")
        self.coll = None
        if not os.path.exists(p):
            return
        self.coll = read_collision_obj(p)

    def _read_mesh(self, log, max_tris=400000):
        try:
            m = S.load(open(self.path, "rb").read(), open(self.zig, "rb").read(), platform="wii" if self.platform == "wii" else "auto") \
                if self.platform == "wii" else _load_pc(self.path, self.zig)
        except Exception as ex:
            log("visual model not read: %s" % ex)
            return None
        Vs, Ts, Cs = [], [], []
        n = 0
        ntex = 0
        for fo in m.forests:
            if fo.name in ("cameras.Forest", "envmap.Forest", "vehiclelights.Forest", "item_attach_locators.Forest", "item.Forest", "LensFlare.Forest"):
                continue
            tex_cache = {}
            for t in fo.trees:
                world = _branch_world(t)
                for gname, bidx, prims in S.tree_groups(t):
                    W = world.get(bidx)
                    for p in prims:
                        P = np.asarray(p.positions, np.float64).reshape(-1, 3)
                        I = np.asarray(p.indices, np.int64)
                        I = I[:len(I) // 3 * 3].reshape(-1, 3)
                        if not len(I) or not len(P) or I.max() >= len(P):
                            continue
                        if W is not None:
                            P = P @ W[:3, :3].T + W[:3, 3]
                        col, keep = _prim_texture_colours(m, p, I, tex_cache)
                        if col is None:
                            col = np.tile(_prim_colour(p), (len(I), 1))
                        else:
                            ntex += 1
                        if keep is not None:
                            I, col = I[keep], col[keep]
                            if not len(I):
                                continue
                        Ts.append(I + n)
                        Vs.append(P)
                        Cs.append(col)
                        n += len(P)
        self.textured_prims = ntex
        if not Vs:
            return None
        V, T, C = np.vstack(Vs), np.vstack(Ts), np.vstack(Cs)
        ref = [w["pos"] for w in self.waypoints]
        if self.coll is not None and len(self.coll["V"]):
            ref = list(self.coll["V"][::max(1, len(self.coll["V"]) // 2000)]) + ref
        if ref:                                                  # drop the sky dome and far scenery: keep triangles near the playable area
            R = np.array(ref)
            lo, hi = R.min(0), R.max(0)
            pad = 0.6 * float(np.max(hi - lo))
            cen = V[T].mean(1)
            keep = np.all((cen > lo - pad) & (cen < hi + pad), axis=1)
            if keep.sum() > 100:
                T, C = T[keep], C[keep]
        if len(T) > max_tris:                                  # keep memory sane; the viewer itself drops sub-pixel triangles
            k = np.linspace(0, len(T) - 1, max_tris).astype(int)
            T, C = T[k], C[k]
        return dict(V=V, T=T, C=C, total=len(Ts) and sum(len(x) for x in Ts))

    # --------------------------------------------------------------------------------------------- waypoint editing
    def recompute_line(self):
        """After the waypoints were moved / inserted / deleted: travel directions and distances from the new positions."""
        W = self.waypoints
        n = len(W)
        if n < 2:
            return
        d = 0.0
        W[0]["dist"] = W[0]["dist"] if abs(W[0]["dist"]) < 1e-6 else 0.0
        for i, w in enumerate(W):
            nxt = W[(i + 1) % n]["pos"]
            travel = _norm(nxt - w["pos"])
            w["fwd"] = travel if i == 0 else -travel          # the CSV stores the travel direction reversed for all but the start line
            if i:
                d += float(np.linalg.norm(w["pos"] - W[i - 1]["pos"]))
                w["dist"] = d
            else:
                w["dist"] = 0.0
        for i, w in enumerate(W):
            w["name"] = "waypoint_0_%d" % i
        self.dirty.add("line")

    def set_line_from_points(self, pts, spacing=20.0, width=40.0, close=True):
        """A new racing line from a hand-drawn polyline: closed, resampled to an even spacing and lightly smoothed."""
        P = [np.asarray(p, float) for p in pts]
        if len(P) < 3:
            raise ValueError("draw at least 3 points")
        if close:
            P.append(P[0])
        seg = [float(np.linalg.norm(P[i + 1] - P[i])) for i in range(len(P) - 1)]
        total = sum(seg)
        n = max(8, int(round(total / spacing)))
        out, acc, k = [], 0.0, 0
        for j in range(n):
            tgt = total * j / n
            while k < len(seg) - 1 and acc + seg[k] < tgt:
                acc += seg[k]
                k += 1
            f = (tgt - acc) / seg[k] if seg[k] > 1e-9 else 0.0
            out.append(P[k] + (P[k + 1] - P[k]) * f)
        self.waypoints = [dict(name="waypoint_0_%d" % i, pos=q, fwd=np.array([0, 0, 1.0]), up=np.array([0, 1.0, 0]), dist=0.0, width=width) for i, q in enumerate(out)]
        self.smooth_line(2)
        self.recompute_line()

    def line_length(self):
        W = self.waypoints
        if len(W) < 2:
            return 0.0
        return sum(float(np.linalg.norm(W[(i + 1) % len(W)]["pos"] - W[i]["pos"])) for i in range(len(W)))

    def insert_waypoint(self, after):
        W = self.waypoints
        a, b = W[after], W[(after + 1) % len(W)]
        nw = dict(name="waypoint_0_x", pos=(a["pos"] + b["pos"]) / 2, fwd=a["fwd"].copy(), up=a["up"].copy(), dist=0.0, width=(a["width"] + b["width"]) / 2)
        W.insert(after + 1, nw)
        self.recompute_line()
        return after + 1

    def delete_waypoint(self, i):
        if len(self.waypoints) <= 4:
            raise ValueError("a track needs at least 4 waypoints")
        del self.waypoints[i]
        self.recompute_line()

    def reverse_line(self):
        W = self.waypoints
        W[1:] = W[1:][::-1]
        self.recompute_line()

    def rotate_start(self, k):
        """Make waypoint k the start line (the line is a loop)."""
        W = self.waypoints
        self.waypoints = W[k:] + W[:k]
        self.recompute_line()

    def scale_line(self, f):
        for w in self.waypoints:
            w["pos"] = w["pos"] * f
            w["width"] *= f
        self.recompute_line()

    def smooth_line(self, iters=2):
        W = self.waypoints
        n = len(W)
        for _ in range(iters):
            P = [w["pos"].copy() for w in W]
            for i in range(n):
                W[i]["pos"] = 0.25 * P[i - 1] + 0.5 * P[i] + 0.25 * P[(i + 1) % n]
        self.recompute_line()

    def snap_to_floor(self, height=0.5):
        """Drop every waypoint onto the collision floor below it (the highest triangle under the waypoint, up to 40 units below)."""
        if not self.coll:
            return 0
        V, T = self.coll["V"], self.coll["T"]
        A, B, C = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        moved = 0
        for w in self.waypoints:
            x, y, z = w["pos"]
            d = (B[:, 2] - C[:, 2]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 2] - C[:, 2])
            ok = np.abs(d) > 1e-9
            a = np.where(ok, ((B[:, 2] - C[:, 2]) * (x - C[:, 0]) + (C[:, 0] - B[:, 0]) * (z - C[:, 2])) / np.where(ok, d, 1), -1)
            b = np.where(ok, ((C[:, 2] - A[:, 2]) * (x - C[:, 0]) + (A[:, 0] - C[:, 0]) * (z - C[:, 2])) / np.where(ok, d, 1), -1)
            c = 1 - a - b
            inside = ok & (a >= 0) & (b >= 0) & (c >= 0)
            if not inside.any():
                continue
            ys = (a * A[:, 1] + b * B[:, 1] + c * C[:, 1])[inside]
            ys = ys[(ys <= y + 40) & (ys >= y - 200)]
            if len(ys):
                w["pos"] = np.array([x, ys.max() + height, z])
                moved += 1
        self.recompute_line()
        return moved

    # --------------------------------------------------------------------------------------------- cameras
    def move_camera(self, i, pos):
        self.cams[i]["pos"] = np.asarray(pos, float)
        self.dirty.add("cams")

    def aim_camera(self, i, target):
        c = self.cams[i]
        f = _norm(np.asarray(target, float) - c["pos"])
        if not np.linalg.norm(f):
            return
        c["rot"] = quat_look(f)
        self.dirty.add("cams")

    # --------------------------------------------------------------------------------------------- write back
    def write_csvs(self, folder):
        """waypoints.csv / lap_objects.csv / cameras.csv in the format of wii-track-data (edited values)."""
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, "waypoints.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index", "name", "x", "y", "z", "fwd_x", "fwd_y", "fwd_z", "up_x", "up_y", "up_z", "distance", "road_width"])
            for i, n in enumerate(self.waypoints):
                w.writerow([i, n["name"], *["%.4f" % x for x in n["pos"]], *["%.4f" % x for x in n["fwd"]], *["%.4f" % x for x in n["up"]],
                            "%.3f" % n["dist"], "%.3f" % n["width"]])
        src = os.path.join(self.work, "data", "lap_objects.csv")
        if os.path.exists(src):
            shutil.copy(src, os.path.join(folder, "lap_objects.csv"))
        if self.cams:
            with open(os.path.join(folder, "cameras.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["name", "kind", "x", "y", "z", "rot_x", "rot_y", "rot_z", "rot_w"])
                for c in self.cams:
                    w.writerow([c["name"], c["kind"], *["%.3f" % v for v in c["pos"]], *["%.5f" % v for v in c["rot"]]])

    def build(self, out_path, log=print):
        """Apply every edit to a copy of the opened track and write it to out_path (.sif or .zif; the companion file is written next to it)."""
        pc = self.platform == "pc"
        cur, cur_zig = self.path, self.zig
        step = 0
        tmp = os.path.join(self.work, "build")
        os.makedirs(tmp, exist_ok=True)

        def nxt():
            nonlocal step
            step += 1
            return os.path.join(tmp, "s%d%s" % (step, ".zif" if pc else ".sif"))

        if "model" in self.dirty and getattr(self, "model_files", None):
            cur, cur_zig = self.model_files
        elif self.scratch is not None and len(self.waypoints) >= 4 and pc:
            from . import trackscratch
            dz = self.scratch["donor"]
            cur, cur_zig = nxt(), os.path.join(tmp, "scratch.zig")
            trackscratch.build_pc(dz[0], dz[1], self.scratch_nodes(), cur, cur_zig, os.path.join(tmp, "scratch_obj"), self.scratch.get("road_png"),
                                  self.scratch.get("kerbs", True), self.scratch.get("ground", True), log=log)
            self.generate_collision()                                    # sets dirty 'coll': the normal collision step below writes it
            self._pc_logc_donor = WD._body(open(dz[0], "rb").read(), WD._chain(open(dz[0], "rb").read()), b"LOGC")
        elif self.scratch is not None and len(self.waypoints) >= 4 and not pc:
            from . import trackscratch
            sif_b, sig_b = trackscratch.build(self.scratch_nodes(), self.scratch.get("road_png"), self.scratch.get("kerbs", True), self.scratch.get("ground", True), log=log)
            cur, cur_zig = nxt(), os.path.join(tmp, "scratch.sig")
            open(cur, "wb").write(sif_b)
            open(cur_zig, "wb").write(sig_b)
        if "clips" in self.dirty and self.clips:
            if cur != self.path:
                log("camera animation edits were NOT applied (the visual model was replaced / the track was generated, which moves the animation data)")
            else:
                o = nxt()
                nch = write_camera_clips(cur, o, self.clips)
                log("camera animation: %d edited channel(s) written" % nch)
                cur = o
                if pc:
                    shutil.copy(cur_zig, os.path.splitext(o)[0] + ".zig")
                    cur_zig = os.path.splitext(o)[0] + ".zig"
        if "coll" in self.dirty and self.new_coll:
            o = nxt()
            trackedit.import_collision(cur, self.new_coll, o, getattr(self, "coll_scale", 1.0))
            cur = o
            if pc:
                shutil.copy(cur_zig, os.path.splitext(o)[0] + ".zig")
                cur_zig = os.path.splitext(o)[0] + ".zig"
        if "line" in self.dirty:
            folder = os.path.join(tmp, "csv%d" % step)
            self.write_csvs(folder)
            o = nxt()
            trackedit.import_lap(cur, folder, o, log=log)
            cur = o
            if not pc:
                cur = self._logic(cur, nxt, log)
            if pc:
                shutil.copy(cur_zig, os.path.splitext(o)[0] + ".zig")
                cur_zig = os.path.splitext(o)[0] + ".zig"
                if self.scratch is not None and getattr(self, "_pc_logc_donor", None):
                    from . import trackscratch
                    body = trackscratch.logc_pc(self._pc_logc_donor, self.scratch_nodes(), log=log)
                    o2 = nxt()
                    open(o2, "wb").write(trackedit.replace_chunk(open(cur, "rb").read(), b"LOGC", body, size2=len(body)))
                    shutil.copy(cur_zig, os.path.splitext(o2)[0] + ".zig")
                    cur, cur_zig = o2, os.path.splitext(o2)[0] + ".zig"
        out_zig = os.path.splitext(out_path)[0] + (".zig" if pc else ".sig")
        if "cams" in self.dirty and (self.cams or self.auto_cams):
            folder = os.path.join(tmp, "cam")
            self.write_csvs(folder)
            o = nxt()
            if pc:
                shutil.copy(cur_zig, os.path.splitext(o)[0] + ".zig")
            trackedit.import_cameras(cur, (os.path.join(folder, "cameras.csv") if self.cams else None), o, log=log, zig_path=(os.path.splitext(o)[0] + ".zig") if pc else None,
                                     out_zig=(os.path.splitext(o)[0] + "_out.zig") if pc else None)
            if pc and os.path.exists(os.path.splitext(o)[0] + "_out.zig"):
                cur_zig = os.path.splitext(o)[0] + "_out.zig"
            elif pc:
                cur_zig = os.path.splitext(o)[0] + ".zig"
            cur = o
        shutil.copy(cur, out_path)
        shutil.copy(cur_zig, out_zig)
        if pc and self.scratch is not None and self.scratch.get("compress"):       # like the retail files: each file one zlib stream
            for f in (out_path, out_zig):
                raw = open(f, "rb").read()
                if not (raw[:1] == b"\x78" and raw[1:2] in (b"\x01", b"\x5e", b"\x9c", b"\xda")):
                    open(f, "wb").write(zlib.compress(raw, 9))
            log("compressed both files (zlib), %d + %d bytes" % (os.path.getsize(out_path), os.path.getsize(out_zig)))
        log("wrote %s and %s" % (out_path, out_zig))
        return out_path, out_zig

    def scratch_nodes(self):
        """The racing line as generator nodes: travel direction, cumulative distance."""
        W = self.waypoints
        nodes, d = [], 0.0
        for i, w in enumerate(W):
            if i:
                d += float(np.linalg.norm(w["pos"] - W[i - 1]["pos"]))
            nodes.append(dict(pos=np.asarray(w["pos"], float), fwd=_norm(W[(i + 1) % len(W)]["pos"] - w["pos"]), up=np.asarray(w["up"], float), width=float(w["width"]), dist=d))
        return nodes

    def refresh_scratch_preview(self):
        """Viewer mesh of the generated road / kerbs / ground (a from-scratch track has no model until it is saved)."""
        if self.scratch is None or "model" in self.dirty:
            return
        W = self.waypoints
        sig = (len(W), hash(np.array([w["pos"] for w in W]).tobytes()) if W else 0, tuple(sorted(self.scratch.items(), key=lambda kv: kv[0])))
        if sig == self._scratch_sig:
            return
        self._scratch_sig = sig
        if len(W) < 4:
            self.mesh = None
            return
        from . import trackscratch
        try:
            self.mesh = trackscratch.scene_mesh(trackscratch.make_scene(self.scratch_nodes(), self.scratch.get("road_png"), self.scratch.get("kerbs", True), self.scratch.get("ground", True)))
        except Exception:
            self.mesh = None

    def _logic(self, cur, nxt, log):
        """A blank template track has an almost empty LOGC (start position, item boxes, ...): give it the bundled one placed on this racing line."""
        from . import wiitrackbuild
        b = open(cur, "rb").read()
        lb = WD._body(b, WD._chain(b), b"LOGC")
        if lb is not None and len(lb) >= 0x1000:
            return cur
        nodes = []
        W = self.waypoints
        for i, w in enumerate(W):
            tr = _norm(W[(i + 1) % len(W)]["pos"] - w["pos"])
            nodes.append(dict(pos=w["pos"], fwd=tr, up=w["up"], width=w["width"]))
        body = wiitrackbuild.logc_from_template(b, nodes, "boxes", log=log)
        o = nxt()
        open(o, "wb").write(trackedit.replace_chunk(b, b"LOGC", body, size2=len(body)))
        log("LOGC: start position and item boxes placed on the new racing line")
        return o

    # --------------------------------------------------------------------------------------------- model
    def export_model_obj(self, folder, log=print):
        m = S.load(open(self.path, "rb").read(), open(self.zig, "rb").read(), platform="wii") if self.platform == "wii" else _load_pc(self.path, self.zig)
        return S.export_obj(m, folder, "track", all_lods=False, log=log)

    def import_model_obj(self, folder, log=print, all_lods=False):
        o_sif = os.path.join(self.work, "model_out" + os.path.splitext(self.path)[1])
        o_sig = os.path.join(self.work, "model_out" + os.path.splitext(self.zig)[1])
        if self.platform == "wii":
            from . import sifwiiimport
            sifwiiimport.import_obj(self.path, self.zig, folder, o_sif, o_sig, all_lods, log=log)
        else:
            from . import sifpcimport
            sifpcimport.import_obj(self.path, self.zig, folder, o_sif, o_sig, all_lods, log=log)
        self.model_files = (o_sif, o_sig)
        self.dirty.add("model")
        return o_sif, o_sig

    def set_collision_obj(self, obj_path, scale=1.0):
        self.coll = read_collision_obj(obj_path)
        self.new_coll = obj_path
        self.coll_scale = scale
        self.dirty.add("coll")

    def generate_collision(self, floor=True, walls=True, extend=0.0):
        """Collision for a track that has none (or to replace it): a drivable ribbon along the racing line (road width + `extend` on each side) and invisible walls
        along both edges.  The visual model is not used - for a road with off-road areas draw / import the collision as an OBJ instead."""
        from . import colibuild, wiitrackbuild
        W = self.waypoints
        if len(W) < 4:
            raise ValueError("draw / open a racing line first")
        nodes = []
        for i, w in enumerate(W):
            tr = _norm(W[(i + 1) % len(W)]["pos"] - w["pos"])
            nodes.append(dict(pos=w["pos"], fwd=tr, up=w["up"], width=w["width"] + 2 * extend))
        V, T, G = [], [], []
        road_h = colibuild.HASH_ROAD_WII if self.platform == "wii" else colibuild.HASH_ROAD
        wall_h = wiitrackbuild.HASH_WALL_WII if self.platform == "wii" else colibuild.HASH_WALL
        if floor:
            L, R = [], []
            for n in nodes:
                side = np.cross(n["up"], n["fwd"])
                side = side / (np.linalg.norm(side) or 1)
                L.append(n["pos"] - side * n["width"] / 2)
                R.append(n["pos"] + side * n["width"] / 2)
            for i in range(len(nodes)):
                j = (i + 1) % len(nodes)
                k = len(V)
                V.extend([L[i], R[i], R[j], L[j]])
                for tri in ((0, 1, 2), (0, 2, 3)):
                    t = [k + a for a in tri]
                    if np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])[1] < 0:
                        t = [t[0], t[2], t[1]]
                    T.append(t)
                    G.append(road_h)
        if walls:
            bv, bt = wiitrackbuild.road_barriers(nodes, margin=0.5)
            k = len(V)
            V.extend(list(bv))
            T.extend([[a + k for a in t] for t in bt.tolist()])
            G.extend([wall_h] * len(bt))
        out = os.path.join(self.work, "generated_collision.obj")
        with open(out, "w") as f:
            f.write("# generated by Track Studio\n")
            for v in V:
                f.write("v %.4f %.4f %.4f\n" % tuple(v))
            for h in sorted(set(G)):
                f.write("g surface_%08x\n" % h)
                for t, g in zip(T, G):
                    if g == h:
                        f.write("f %d %d %d\n" % (t[0] + 1, t[1] + 1, t[2] + 1))
        self.set_collision_obj(out, 1.0)
        return len(T)

    def export_collision_obj(self, out):
        src = self.new_coll or os.path.join(self.work, "data", "collision.obj")
        shutil.copy(src, out)


# ------------------------------------------------------------------------------------------------------------- misc readers
def _load_pc(zif, zig):
    from . import sifpc
    return sifpc.load(open(zif, "rb").read(), open(zig, "rb").read())


def _quat_matrix(q):
    x, y, z, w = [float(v) for v in q[:4]]
    n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _branch_world(tree):
    """{branch index: 4x4 world matrix} from the translation / rotation / scale chain of a tree."""
    br = {b.index: b for b in tree.branches}
    out = {}

    def get(i, depth=0):
        if i in out:
            return out[i]
        b = br[i]
        M = np.eye(4)
        M[:3, :3] = _quat_matrix(b.rotation) * np.asarray(b.scale[:3], float)[None, :]
        M[:3, 3] = np.asarray(b.translation[:3], float)
        if b.parent in br and b.parent != i and depth < 64:
            M = get(b.parent, depth + 1) @ M
        out[i] = M
        return M
    for i in br:
        get(i)
    return out


def _small_texture(model, tex, cache, size=32):
    """Texture reduced to <= size x size RGBA floats (box filter), cached; None when it cannot be decoded."""
    key = (getattr(tex, "offset", 0), getattr(tex, "name", ""), getattr(tex, "data_offset", 0))
    if key in cache:
        return cache[key]
    out = None
    try:
        img = S.decode_texture(model, tex)
        if img is not None and img.ndim == 3 and img.shape[0] >= 1:
            img = np.asarray(img, np.float64)
            if img.shape[2] == 3:
                img = np.concatenate([img, np.full(img.shape[:2] + (1,), 255.0)], 2)
            h, w = img.shape[:2]
            fy, fx = max(1, h // size), max(1, w // size)
            h2, w2 = h // fy * fy, w // fx * fx
            img = img[:h2, :w2].reshape(h2 // fy, fy, w2 // fx, fx, 4).mean((1, 3)) / 255.0
            out = img
    except Exception:
        out = None
    cache[key] = out
    return out


def _prim_texture_colours(model, p, I, cache):
    """Per-triangle colour sampled from the primitive's colour texture at the UV centre -> (colours (m,3), keep mask or None)."""
    m = getattr(p, "material", None)
    uv = getattr(p, "uvs", None)
    if m is None or uv is None:
        return None, None
    try:
        tex = m.color_texture()
    except Exception:
        tex = None
    if tex is None:
        return None, None
    img = _small_texture(model, tex, cache)
    uv = np.asarray(uv, np.float64).reshape(len(p.positions), -1)[:, :2] if len(uv) else None
    if img is None or uv is None or len(uv) != len(p.positions):
        return None, None
    h, w = img.shape[:2]
    uv = np.nan_to_num(uv, nan=0.0, posinf=0.0, neginf=0.0)
    U, Vv = uv[I, 0], uv[I, 1]
    span = np.maximum(U.max(1) - U.min(1), Vv.max(1) - Vv.min(1))
    cu, cv = U.mean(1), Vv.mean(1)
    px = np.floor((cu % 1.0) * w).astype(int) % w
    py = np.floor((cv % 1.0) * h).astype(int) % h
    s = img[py, px]
    mean = img.reshape(-1, 4).mean(0)
    big = span > 1.5                                           # tiled many times: the average reads better than one texel
    s[big] = mean
    keep = s[:, 3] > 0.35
    return np.clip(s[:, :3], 0, 1), (keep if not keep.all() else None)


def _prim_colour(p):
    m = getattr(p, "material", None)
    f = getattr(m, "floats", None) if m else None
    if f is not None and len(f) >= 5:
        c = np.clip(np.asarray(f[2:5], float), 0, 1)
        if c.sum() > 0.05:
            return c
    return np.array([0.62, 0.62, 0.66])


def read_collision_obj(path):
    V, T, Sx, names = [], [], [], []
    cur = 0
    for ln in open(path):
        p = ln.split()
        if not p:
            continue
        if p[0] == "v":
            V.append([float(x) for x in p[1:4]])
        elif p[0] in ("g", "o"):
            nm = p[1] if len(p) > 1 else "g"
            if nm not in names:
                names.append(nm)
            cur = names.index(nm)
        elif p[0] == "f":
            ix = [int(t.split("/")[0]) for t in p[1:]]
            ix = [i - 1 if i > 0 else len(V) + i for i in ix]
            for k in range(1, len(ix) - 1):
                T.append([ix[0], ix[k], ix[k + 1]])
                Sx.append(cur)
    return dict(V=np.array(V, float).reshape(-1, 3), T=np.array(T, np.int64).reshape(-1, 3), S=np.array(Sx, np.int64), names=names)


def quat_look(look):
    """Rotation quaternion (x, y, z, w) for a camera that looks in the direction `look` (the camera's rotated +Z points the other way)."""
    return np.array(trackedit._quat_from_forward(-_norm(look)), float)


def quat_forward(q):
    return np.array(trackedit._fwd_of(q), float)


def new_from_template(out_sif, out_sig, log=print):
    """Write the bundled Wii template track (a complete, drivable track) as a starting point for a new one."""
    from . import wiitrackbuild
    sif_b, sig_b = wiitrackbuild.bundled_template()
    open(out_sif, "wb").write(sif_b)
    open(out_sig, "wb").write(sig_b)
    log("template written: %s / %s" % (out_sif, out_sig))


def new_pc_from_template(out_zif, out_zig, log=print):
    """Write the bundled PC template (blank scenery, donor game records) as a starting point for a new PC track."""
    from . import trackscratch
    zif, zig = trackscratch.bundled_pc_template()
    open(out_zif, "wb").write(zif)
    open(out_zig, "wb").write(zig)
    log("PC template written: %s / %s" % (out_zif, out_zig))


# ------------------------------------------------------------------------------------------------------------- camera clips (version 4)
def _hermite(ts, P, M0, M1, t):
    """Cubic Hermite through keys P (times ts); tangents in value units per segment."""
    if t <= ts[0]:
        return P[0]
    if t >= ts[-1]:
        return P[-1]
    i = 1
    while ts[i] < t:
        i += 1
    s = (t - ts[i - 1]) / float(ts[i] - ts[i - 1]) if ts[i] > ts[i - 1] else 1.0
    s2, s3 = s * s, s * s * s
    return (2 * s3 - 3 * s2 + 1) * P[i - 1] + (s3 - 2 * s2 + s) * M0[i - 1] + (-2 * s3 + 3 * s2) * P[i] + (s3 - s2) * M1[i - 1]


def camera_clips(path):
    """The camera animation clips of a track's cameras.Forest (version 4: plain float32 keys).  -> list of dicts
    {tree, name, duration (frames), bones [names], channels {bone index: {"T": curve, "R": curve}}} where a curve is
    {times, p, m0, m1}.  Frames are 1/30 s."""
    import struct as st
    from . import animexport as A
    b = open(path, "rb").read()
    shift = 0
    if b[:4] == b"TRAK":
        b = b"\0\0\0\0" + b
        shift = 4
    out = []
    for name, F, e, _o in A.forests(b):
        if name != "cameras.Forest":
            continue
        for ti, tr in A.trees_with_clips(F, e):
            bones = [x.name for x in A.skeleton(F, e, tr)]
            for cname, off in A.clip_table(F, e, tr):
                h = st.unpack_from(e + "6I", F, off)
                if h[0] != 4 or h[2] != len(bones):
                    continue
                nodes = h[2] + h[4]
                nw = (nodes + 7) // 8
                nibw = st.unpack_from(e + "%dI" % nw, F, off + 24)
                nib = [(q >> (4 * k)) & 15 for q in nibw for k in range(8)][:nodes]
                tab_off = off + 24 + 4 * nw
                dp = h[5]
                tab = st.unpack_from(e + "%dH" % ((dp - tab_off) // 2), F, tab_off)
                pos, o = 0, dp
                ch = {}
                for ni, v in enumerate(nib):
                    for bit in (1, 2, 4, 8):
                        if not v & bit:
                            continue
                        n = tab[pos + 1]
                        times = [0] + list(tab[pos + 2:pos + 2 + n])
                        pos += 2 + n
                        if bit == 8:
                            continue
                        comps = 4 if bit == 2 else 3
                        cnt = comps * (3 * n + 1)
                        vals = np.array(st.unpack_from(e + "%df" % cnt, F, o), float).reshape(3 * n + 1, comps)
                        ch.setdefault(ni, {})[{1: "T", 2: "R", 4: "S"}[bit]] = dict(times=times, p=vals[0::3].copy(), m0=vals[1::3].copy(), m1=vals[2::3].copy(),
                                                                                      file=dict(data=_o - shift + o, tab=_o - shift + tab_off + 2 * (pos - n), e=e), dirty=False)
                        o += 4 * cnt
                out.append(dict(tree=ti, name=cname, duration=h[1], bones=bones, channels=ch))
    return out


def _auto_tangents(times, P):
    """Smooth (Catmull-Rom style) Hermite tangents for keys P at times: per segment m0 (leaving key i) and m1 (arriving at key i+1), in value units per segment."""
    n = len(times) - 1
    P = np.asarray(P, float)
    tan = np.zeros_like(P)
    for i in range(n + 1):
        a, b = max(i - 1, 0), min(i + 1, n)
        dt = float(times[b] - times[a])
        tan[i] = (P[b] - P[a]) / dt if dt > 0 else 0.0
    m0 = np.array([tan[i] * (times[i + 1] - times[i]) for i in range(n)])
    m1 = np.array([tan[i + 1] * (times[i + 1] - times[i]) for i in range(n)])
    return m0, m1


def clip_set_key(curve, k, value, rotation=False):
    """Change the value of key k (0 .. n) of a curve and re-smooth the tangents of the neighbouring segments."""
    v = np.asarray(value, float)
    if rotation:
        v = v / (np.linalg.norm(v) or 1)
        for j in (k - 1, k + 1):                                         # keep the keys on the same side of the quaternion sphere
            if 0 <= j < len(curve["p"]) and np.dot(curve["p"][j], v) < 0:
                v = -v
    curve["p"][k] = v
    _retangent(curve, k)
    curve["dirty"] = True


def clip_retime_key(curve, k, frame):
    """Move key k (1 .. n; key 0 stays at frame 0) to an integer frame between its neighbours; returns the frame used."""
    ts = curve["times"]
    if k <= 0:
        return ts[0]
    hi = ts[k + 1] - 1 if k + 1 < len(ts) else 65535
    f = int(max(ts[k - 1] + 1, min(hi, round(frame))))
    ts[k] = f
    _retangent(curve, k)
    curve["dirty"] = True
    return f


def _retangent(curve, k):
    ts = curve["times"]
    n = len(ts) - 1
    m0, m1 = _auto_tangents(ts, curve["p"])
    for j in range(max(0, k - 2), min(n, k + 2)):
        curve["m0"][j], curve["m1"][j] = m0[j], m1[j]


def write_camera_clips(src, dst, clips):
    """Copy src to dst with the edited camera clip channels (key values, tangents and key times) written in place; the clip sizes do not change."""
    import struct as st
    data = bytearray(open(src, "rb").read())
    n = 0
    for clip in clips:
        for ni, ch in clip["channels"].items():
            for key, cv in ch.items():
                if not cv.get("dirty"):
                    continue
                f = cv["file"]
                e = f["e"]
                nk = len(cv["times"]) - 1
                comps = cv["p"].shape[1]
                vals = np.zeros((3 * nk + 1, comps))
                vals[0::3], vals[1::3], vals[2::3] = cv["p"], cv["m0"], cv["m1"]
                st.pack_into(e + "%df" % vals.size, data, f["data"], *vals.reshape(-1).tolist())
                st.pack_into(e + "%dH" % nk, data, f["tab"], *[int(x) for x in cv["times"][1:]])
                n += 1
    open(dst, "wb").write(bytes(data))
    return n


def quat_to_ypr(q):
    """(yaw, pitch, roll) in degrees of a camera quaternion: yaw / pitch of the viewing direction, roll about it."""
    f = np.array(trackedit._fwd_of(q), float)
    look = -f if False else quat_dir(q)
    yaw = math.degrees(math.atan2(look[0], look[2]))
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, look[1]))))
    base = quat_look(look)
    d = quat_mul(quat_conj(base), np.asarray(q, float))
    roll = math.degrees(2 * math.atan2(d[2], d[3]))
    if roll > 180:
        roll -= 360
    if roll < -180:
        roll += 360
    return yaw, pitch, roll


def ypr_to_quat(yaw, pitch, roll):
    y, p = math.radians(yaw), math.radians(pitch)
    look = np.array([math.cos(p) * math.sin(y), math.sin(p), math.cos(p) * math.cos(y)])
    r = math.radians(roll) / 2
    return quat_mul(quat_look(look), np.array([0, 0, math.sin(r), math.cos(r)]))


def quat_dir(q):
    """Viewing direction of a camera quaternion (cameras look along -Z of their rotation)."""
    return cam_basis(q)[2]


def quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], float)


def quat_mul(a, b):
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], float)


def sample_clip(clip, bone, t):
    """(position, rotation quaternion) of a bone at frame t, or None if the bone has no animation."""
    c = clip["channels"].get(bone)
    if not c:
        return None
    pos = rot = None
    if "T" in c:
        k = c["T"]
        pos = np.asarray(_hermite(k["times"], k["p"], k["m0"], k["m1"], t), float)
    if "R" in c:
        k = c["R"]
        q = np.asarray(_hermite(k["times"], k["p"], k["m0"], k["m1"], t), float)
        rot = q / (np.linalg.norm(q) or 1)
    return pos, rot


def cam_basis(quat):
    """(right, up, forward = viewing direction) of a camera with rotation quaternion (x, y, z, w); cameras look along -Z of their rotation."""
    x, y, z, w = quat
    xa = np.array([1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y)])
    ya = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    za = np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
    return xa, ya, -za


def lap_order(waypoints):
    """Indices of the waypoints in LAP order (ascending distance from the start line).  Retail files list the waypoints in another order
    (descending index, with inserted nodes first), so drawing / driving them in list order jumps around and runs the lap backwards."""
    d = [float(w["dist"]) for w in waypoints]
    if len(d) < 3 or max(d) - min(d) < 1e-6:
        return list(range(len(waypoints)))
    return sorted(range(len(waypoints)), key=lambda i: d[i])


def line_point(waypoints, d):
    """Position and heading on the closed racing line at distance d (units) from the start line."""
    W = [waypoints[i] for i in lap_order(waypoints)]
    n = len(W)
    L = [float(np.linalg.norm(W[(i + 1) % n]["pos"] - W[i]["pos"])) for i in range(n)]
    tot = sum(L)
    d = d % tot if tot else 0.0
    for i in range(n):
        if d <= L[i] or i == n - 1:
            f = d / L[i] if L[i] > 1e-9 else 0.0
            a, b = W[i]["pos"], W[(i + 1) % n]["pos"]
            return a + (b - a) * f, _norm(b - a), next(j for j, x in enumerate(waypoints) if x is W[i])
        d -= L[i]


def replay_cameras(cams):
    """[(N, camera dict, zone-centre dict or None)] for the ReplayCamN / ReplayCamRadiusN pairs."""
    cam, zone = {}, {}
    for c in cams:
        m = re.match(r"ReplayCam(Radius)?(\d+)$", c["name"])
        if m:
            (zone if m.group(1) else cam)[int(m.group(2))] = c
    return [(k, cam[k], zone.get(k)) for k in sorted(cam)]
