"""Track data extractor (Wii .sif big endian, PC .zif little endian): cameras, lap / checkpoint data (TRAK) and collision (COLI) of a Wii track .sif/.sig.

The Wii track .sif is a chain of big endian chunks (TRAK, RELO, FORE, RELO, COLI, RELO, LOGC, RELO).  TRAK and COLI have the same layout as the
PC chunks (see trakbuild.py / colibuild.py), only big endian.  Cameras are branches of the 'cameras.Forest' forest of the FORE chunk:
ReplayCamN (camera position + rotation), ReplayCamRadiusN (centre of the zone that switches to it) and ScenicCam_N (intro / scenic cameras).

Writes into the output folder:
  collision.obj            COLI triangles, one group per surface hash (g surface_xxxxxxxx), plus collision_surfaces.csv
  racing_line.obj          TRAK nodes as a polyline (l) + waypoints.csv (name, position, forward, up, distance, road width)
  lap_objects.csv / .obj   TRAK objects (start line / checkpoints): type flags, position, forward, width, distance
  cameras.csv / .obj       camera branches with position and rotation (quaternion) and the radius-zone centres
  logic.txt                LOGC chunk: section table and decoded records (hash, positions)
  summary.txt
"""
import csv
import os
import re
import struct

import numpy as np

from . import sif as S

EN = ">"          # byte order of the file being read: set by _chain() (">" Wii .sif, "<" PC .zif)


def _chain(b):
    """Chunk table {tag: [(offset, size)]}; also sets EN.  A PC .zif has a u32 total length first and little endian chunks from offset 4."""
    global EN
    if len(b) >= 20 and struct.unpack_from("<I", b, 16)[0] == 0x44332211 and struct.unpack_from(">I", b, 12)[0] != 0x44332211:
        EN, o = "<", 4
    elif len(b) >= 20 and struct.unpack_from(">I", b, 16)[0] == 0x44332211 and struct.unpack_from(">I", b, 12)[0] != 0x44332211:
        EN, o = ">", 4                       # Xbox 360 .zif: u32 length, then big endian chunks
    else:
        EN, o = ">", 0
    out = {}
    while o + 16 <= len(b) and struct.unpack_from(EN + "I", b, o + 12)[0] == 0x44332211:
        tag = bytes(b[o:o + 4])
        size = struct.unpack_from(EN + "I", b, o + 4)[0]
        if size < 16:
            break
        out.setdefault(tag, []).append((o, size))
        o += size
    return out


def _body(b, ch, tag):
    if tag not in ch:
        return None
    o, size = ch[tag][0]
    return bytes(b[o + 16:o + size])


def _u(b, o):
    return struct.unpack_from(EN + "I", b, o)[0]


def _f3(b, o):
    return struct.unpack_from(EN + "3f", b, o)


# ------------------------------------------------------------------------------------------------------------------------------
def read_coli(body):
    nv, nt, nn, nr = _u(body, 8), _u(body, 0xC), _u(body, 0x10), _u(body, 0x14)
    off = [_u(body, 0x30 + 4 * i) for i in range(6)]
    V = np.frombuffer(body, EN + "f4", nv * 4, off[0]).reshape(nv, 4)[:, :3].astype(np.float64)
    t = np.frombuffer(body, np.dtype([("a", EN + "u2"), ("b", EN + "u2"), ("c", EN + "u2"), ("f", EN + "u2"), ("h", EN + "u4")]), nt, off[1])
    return dict(verts=V, tris=np.stack([t["a"], t["b"], t["c"]], 1).astype(np.int64), flags=t["f"].astype(np.int64), hashes=t["h"].astype(np.int64),
                nodes=nn, refs=nr, bounds=struct.unpack_from(EN + "6f", body, 0x18))


def write_collision(coli, out):
    V, T, F, H = coli["verts"], coli["tris"], coli["flags"], coli["hashes"]
    surf = {}
    with open(os.path.join(out, "collision.obj"), "w") as f:
        f.write("# Wii track collision (COLI): %d vertices, %d triangles\n" % (len(V), len(T)))
        for v in V:
            f.write("v %.5f %.5f %.5f\n" % tuple(v))
        for h in sorted(set(H.tolist())):
            sel = np.flatnonzero(H == h)
            f.write("g surface_%08x\n" % h)
            for i in sel:
                a, b, c = T[i] + 1
                f.write("f %d %d %d\n" % (a, b, c))
            kinds = {}
            for fl in F[sel]:
                kinds[int(fl)] = kinds.get(int(fl), 0) + 1
            surf[h] = (len(sel), kinds)
    with open(os.path.join(out, "collision_surfaces.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["surface_hash", "triangles", "flags (flag:count)"])
        for h, (n, k) in sorted(surf.items(), key=lambda x: -x[1][0]):
            w.writerow(["%08x" % h, n, " ".join("%04x:%d" % kv for kv in sorted(k.items()))])
    return surf


# ------------------------------------------------------------------------------------------------------------------------------
def read_trak(body):
    N, C = _u(body, 0x18), _u(body, 0x20)
    p_nodes, p_rl, p_obj = _u(body, 0x44), _u(body, 0x48), _u(body, 0x4C)
    nsz = 0xA0 if _u(body, 4) <= 6 else 0xB0                       # TRAK version 6 (Wii RouletteTest) has 0xA0 byte nodes; 7 (PC RouletteTest) and 8 use 0xB0
    nodes = []
    for i in range(N):
        o = p_nodes + nsz * i
        seg = _u(body, o + 0x84)
        l, r = np.array(_f3(body, seg + 0x10)), np.array(_f3(body, seg + 0x20))
        nodes.append(dict(name=body[o + 0x30:o + 0x70].split(b"\0")[0].decode("latin-1"), pos=_f3(body, o), fwd=_f3(body, o + 0x10),
                          up=_f3(body, o + 0x20), dist=struct.unpack_from(EN + "f", body, o + 0x70)[0], width=float(np.linalg.norm(l - r)),
                          left=tuple(l), right=tuple(r)))
    objs = []
    for i in range(C):
        o = p_obj + 0x60 * i
        objs.append(dict(pos=_f3(body, o), fwd=_f3(body, o + 0x10), up=_f3(body, o + 0x20), kind=_u(body, o + 0x30),
                         width=struct.unpack_from(EN + "f", body, o + 0x34)[0], node_off=_u(body, o + 0x38), sub=_u(body, o + 0x3C),
                         dist=struct.unpack_from(EN + "f", body, o + 0x40)[0]))
    rl = []
    n_rl = _u(body, p_rl)
    ent = _u(body, p_rl + 4)
    for i in range(n_rl):
        o = ent + 0x40 * i
        rl.append(dict(a=_f3(body, o), b=_f3(body, o + 0x10)))
    return dict(nodes=nodes, objects=objs, line=rl, length=struct.unpack_from(EN + "f", body, 0x64)[0])


def write_trak(t, out):
    N, O = t["nodes"], t["objects"]
    with open(os.path.join(out, "waypoints.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "name", "x", "y", "z", "fwd_x", "fwd_y", "fwd_z", "up_x", "up_y", "up_z", "distance", "road_width"])
        for i, n in enumerate(N):
            w.writerow([i, n["name"], *["%.4f" % x for x in n["pos"]], *["%.4f" % x for x in n["fwd"]], *["%.4f" % x for x in n["up"]],
                        "%.3f" % n["dist"], "%.3f" % n["width"]])
    with open(os.path.join(out, "racing_line.obj"), "w") as f:
        f.write("# TRAK waypoints in lap order (polyline); left / right road edges as separate lines\n")
        for n in N:
            f.write("v %.4f %.4f %.4f\n" % tuple(n["pos"]))
        routes = {}                                                        # waypoint_<route>_<n>: route 0 = main lap, 1.. = other routes / shortcuts
        for i, n in enumerate(N):
            m = re.match(r"waypoint_(\d+)_", n["name"])
            routes.setdefault(int(m.group(1)) if m else 0, []).append(i)
        for r, idx in sorted(routes.items()):
            idx.sort(key=lambda i: N[i]["dist"])
            f.write("o route_%d\nl " % r + " ".join(str(i + 1) for i in idx) + "\n")
        base = len(N)
        for k, key in enumerate(("left", "right")):
            for n in N:
                f.write("v %.4f %.4f %.4f\n" % tuple(n[key]))
            for r, idx in sorted(routes.items()):
                f.write("o road_%s_route_%d\nl " % (key, r) + " ".join(str(base + k * len(N) + i + 1) for i in idx) + "\n")
    with open(os.path.join(out, "lap_objects.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "type_flags", "meaning", "x", "y", "z", "fwd_x", "fwd_y", "fwd_z", "width", "node_offset", "sub", "distance"])
        for i, o in enumerate(O):
            w.writerow([i, "0x%x" % o["kind"], {1: "start line", 0x11: "checkpoint"}.get(o["kind"], "?"), *["%.4f" % x for x in o["pos"]],
                        *["%.4f" % x for x in o["fwd"]], "%.3f" % o["width"], "0x%x" % o["node_off"], o["sub"], "%.3f" % o["dist"]])
    with open(os.path.join(out, "lap_objects.obj"), "w") as f:
        f.write("# start line / checkpoints as lines across the road (position +- width/2 along fwd x up)\n")
        k = 1
        for i, o in enumerate(O):
            p, fw, up = np.array(o["pos"]), np.array(o["fwd"]), np.array(o["up"])
            side = np.cross(up, fw)
            side = side / (np.linalg.norm(side) or 1)
            a, b = p - side * o["width"] / 2, p + side * o["width"] / 2
            f.write("v %.4f %.4f %.4f\nv %.4f %.4f %.4f\no %s_%d\nl %d %d\n" % (*a, *b, "start" if o["kind"] == 1 else "checkpoint", i, k, k + 1))
            k += 2


# ------------------------------------------------------------------------------------------------------------------------------
def read_cameras(model):
    out = []
    for fo in model.forests:
        if fo.name != "cameras.Forest":
            continue
        for t in fo.trees:
            for b in t.branches:
                if b.name.startswith(("ReplayCam", "ScenicCam", "CameraAnim")):
                    out.append(dict(name=b.name, pos=tuple(b.translation[:3]), rot=tuple(b.rotation), parent=b.parent))
    return out


def write_cameras(cams, out):
    with open(os.path.join(out, "cameras.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "kind", "x", "y", "z", "rot_x", "rot_y", "rot_z", "rot_w", "forward_x", "forward_y", "forward_z", "look_x", "look_y", "look_z"])
        for c in cams:
            x, y, z, wq = c["rot"]
            fwd = (2 * (x * z + wq * y), 2 * (y * z - wq * x), 1 - 2 * (x * x + y * y))            # rotation of +Z
            kind = "zone centre" if "Radius" in c["name"] else "scenic" if c["name"].startswith("Scenic") else "replay" if c["name"].startswith("ReplayCam") else "anim"
            w.writerow([c["name"], kind, *["%.3f" % v for v in c["pos"]], *["%.5f" % v for v in c["rot"]], *["%.4f" % v for v in fwd], *["%.4f" % -v for v in fwd]])
    with open(os.path.join(out, "cameras.obj"), "w") as f:
        f.write("# camera positions as points (p), named; ReplayCamRadius = zone centre that selects the camera of the same number\n")
        for i, c in enumerate(cams):
            f.write("v %.3f %.3f %.3f\no %s\np %d\n" % (*c["pos"], c["name"], i + 1))


# ------------------------------------------------------------------------------------------------------------------------------
def dump_logc(body, path):
    n = _u(body, 8)
    offs = [_u(body, 0xC + 4 * i) for i in range(n)]
    lines = ["LOGC chunk (%d bytes), tag %08x version %08x, %d sections at %s" % (len(body), _u(body, 0), _u(body, 4), n, [hex(o) for o in offs]), ""]
    bounds = sorted(set(offs + [len(body)]))
    for k, o in enumerate(offs):
        end = next(b for b in bounds if b > o)
        lines.append("section %d @0x%x (%d bytes)" % (k, o, end - o))
        for p in range(o, end - 3, 16):
            w = [_u(body, q) for q in range(p, min(p + 16, end - 3), 4)]
            fl = [struct.unpack(EN + "f", struct.pack(EN + "I", x))[0] for x in w]
            lines.append("  %04x  %s   %s" % (p, " ".join("%08x" % x for x in w), " ".join("%.3f" % v if abs(v) < 1e6 and (v == 0 or abs(v) > 1e-4) else "." for v in fl)))
        lines.append("")
    open(path, "w").write("\n".join(lines))


def run(sif_path, sig_path=None, out=None, log=print):
    b = open(sif_path, "rb").read()
    ch = _chain(b)
    if b"TRAK" not in ch and b"COLI" not in ch:
        raise ValueError("this file has no TRAK / COLI chunk - is it a track .sif / .zif?")
    stem = os.path.splitext(os.path.basename(sif_path))[0]
    out = out or os.path.join(os.path.dirname(os.path.abspath(sif_path)), stem + "_trackdata")
    os.makedirs(out, exist_ok=True)
    summ = ["%s: chunks %s" % (stem, ", ".join("%s@0x%x" % (t.decode(), v[0][0]) for t, v in ch.items()))]
    cb = _body(b, ch, b"COLI")
    if cb:
        c = read_coli(cb)
        s = write_collision(c, out)
        summ.append("collision: %d vertices, %d triangles, %d octree nodes, %d surface types -> collision.obj" % (len(c["verts"]), len(c["tris"]), c["nodes"], len(s)))
    tb = _body(b, ch, b"TRAK")
    if tb:
        try:
            t = read_trak(tb)
        except (struct.error, IndexError) as ex:
            raise ValueError("TRAK chunk (version %d) could not be read: %s" % (_u(tb, 4), ex))
        write_trak(t, out)
        starts = sum(o["kind"] == 1 for o in t["objects"])
        summ.append("lap data: %d waypoints, %d lap objects (%d start line, %d other), lap length %.1f, racing line entries %d -> waypoints.csv, lap_objects.csv, racing_line.obj"
                    % (len(t["nodes"]), len(t["objects"]), starts, len(t["objects"]) - starts, t["length"], len(t["line"])))
    lb = _body(b, ch, b"LOGC")
    if lb:
        dump_logc(lb, os.path.join(out, "logic.txt"))
        summ.append("LOGC: %d bytes -> logic.txt" % len(lb))
    if sig_path and os.path.exists(sig_path):
        try:
            m = S.load(b, open(sig_path, "rb").read(), platform="wii" if EN == ">" else "auto")
            cams = read_cameras(m)
        except Exception as ex:
            cams = []
            log("cameras not read (%s)" % ex)
        if cams:
            write_cameras(cams, out)
            summ.append("cameras: %d (%d replay, %d zone centres, %d scenic) -> cameras.csv, cameras.obj"
                        % (len(cams), sum(c["name"].startswith("ReplayCam") and "Radius" not in c["name"] for c in cams),
                           sum("Radius" in c["name"] and not c["name"].endswith("Shape") for c in cams), sum(c["name"].startswith("Scenic") for c in cams)))
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(summ) + "\n")
    for s in summ:
        log(s)
    return out
