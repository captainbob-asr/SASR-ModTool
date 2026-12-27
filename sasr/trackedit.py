"""Track data round trip for PC .zif and Wii .sif tracks: extract (see wiitrackdata) and import edited data back.

  import_collision(track, obj, out, scale)   edited collision.obj  -> new COLI chunk (octree rebuilt); surface hashes come from the OBJ's 'g surface_xxxxxxxx' groups
  import_lap(track, folder, out)             edited waypoints.csv / lap_objects.csv -> new TRAK chunk (waypoint graph, racing line and cross-sections are regenerated;
                                             the number of checkpoints follows lap_objects.csv; positions of the lap objects are then taken from that file)
  import_cameras(track, cameras.csv, out)   edited camera positions / rotations -> the 'cameras.Forest' branches (patched in place)
Collision / lap import copy all other chunks unchanged; the camera import patches floats of the FORE chunk in place (same size). The .sig / .zig stays valid.  Untested in game.
"""
import csv
import os
import re
import struct

import numpy as np

from . import colibuild, trakbuild, wiitrackdata as WD


def _split(b):
    """-> (en, [(tag, size2, body_with_padding_stripped_to_size)]) in file order."""
    ch = WD._chain(b)
    en = WD.EN
    items = sorted((o, size, tag) for tag, v in ch.items() for o, size in v)
    out = []
    for o, size, tag in items:
        out.append((tag, struct.unpack_from(en + "I", b, o + 8)[0], bytes(b[o + 16:o + size])))
    return en, out


def _join(en, chunks):
    out = bytearray(b"\0\0\0\0" if en == "<" else b"")
    for tag, size2, data in chunks:
        out += tag + struct.pack(en + "III", 16 + len(data), size2, 0x44332211) + data
    if en == "<":
        out[0:4] = struct.pack("<I", len(out) - 4)
    return bytes(out)


def replace_chunk(b, tag, body, size2=None):
    en, chunks = _split(b)
    out, done = [], False
    for t, s2, data in chunks:
        if t == tag and not done:
            done = True
            data = bytes(body) + b"\0" * ((-(16 + len(body))) % 0x80)
            s2 = len(body) if size2 is None else size2
        out.append((t, s2, data))
    if not done:
        raise ValueError("this file has no %s chunk - is it a track?" % tag.decode())
    return _join(en, out)


def platform(b):
    WD._chain(b)
    return "PC .zif" if WD.EN == "<" else "Wii .sif"


# ----------------------------------------------------------------------------------------------------------------- collision
def read_obj_groups(path):
    P, T, H = [], [], []
    cur = None
    for line in open(path, encoding="utf-8", errors="replace"):
        w = line.split()
        if not w:
            continue
        if w[0] == "v":
            P.append([float(x) for x in w[1:4]])
        elif w[0] == "g" and len(w) > 1:
            m = re.match(r"surface_([0-9a-fA-F]{8})$", w[1])
            cur = int(m.group(1), 16) if m else None
        elif w[0] == "f":
            ix = [int(t.split("/")[0]) for t in w[1:]]
            ix = [i - 1 if i > 0 else len(P) + i for i in ix]
            for k in range(1, len(ix) - 1):
                T.append([ix[0], ix[k], ix[k + 1]])
                H.append(-1 if cur is None else cur)
    return np.array(P, np.float64).reshape(-1, 3), np.array(T, np.int64).reshape(-1, 3), np.array(H, np.int64)


def import_collision(track_path, obj_path, out_path, scale=1.0, log=print):
    b = open(track_path, "rb").read()
    plat = platform(b)
    en = WD.EN
    P, T, H = read_obj_groups(obj_path)
    if not len(T):
        raise ValueError("the OBJ has no triangles")
    V, W, kept = colibuild.weld(P * scale, T)
    H = H[kept]
    n = np.cross(V[W[:, 1]].astype(np.float64) - V[W[:, 0]], V[W[:, 2]].astype(np.float64) - V[W[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-20)[:, None]
    up = n[:, 1] > 0.7
    flags = np.where(up, colibuild.FLOOR_FLAG, colibuild.WALL_FLAG)
    # triangles of a 'surface_xxxxxxxx' group keep that surface hash; the others (new geometry) get the default road / wall surface by slope
    road, wall = colibuild.HASH_ROAD, colibuild.HASH_WALL
    old = None
    try:
        old = WD.read_coli(WD._body(b, WD._chain(b), b"COLI"))
        r0, w0 = colibuild.default_surfaces(old)          # new triangles get a road / wall surface THIS track already uses (the constants are Samba_Easy_4p's)
        road, wall = r0 or road, w0 or wall
    except Exception:
        pass
    hashes = np.where(H >= 0, H, np.where(up, road, wall))
    # a known surface keeps the flag its triangles had in the original
    try:
        if old is None:
            raise ValueError
        fl = {}
        for h, f in zip(old["hashes"].tolist(), old["flags"].tolist()):
            fl.setdefault(h, {}).setdefault(f, 0)
            fl[h][f] += 1
        for i, h in enumerate(hashes.tolist()):
            if h in fl:
                flags[i] = max(fl[h].items(), key=lambda kv: kv[1])[0]
    except Exception:
        pass
    old_en = colibuild.EN
    colibuild.EN = en
    try:
        body = colibuild.build(V, W, flags, hashes)
    finally:
        colibuild.EN = old_en
    end = struct.unpack_from(en + "I", body, 0x30 + 20)[0] + len(colibuild.NAME)
    open(out_path, "wb").write(replace_chunk(b, b"COLI", body, end))
    log("%s: collision rebuilt, %d vertices, %d triangles, %d surface type(s)" % (plat, len(V), len(W), len(set(hashes.tolist()))))
    return len(W)


# ----------------------------------------------------------------------------------------------------------------- lap data
def _rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _lap_objects(plat, old, nodes, log):
    """Start line + kind 3 checkpoints + 8 kind 4 grid slots (what the game's own Wii and PC tracks have; 'kind 0x11' objects are something else
    and do not count laps). Checkpoints keep their lap fractions from the original track when it has some."""
    L = old.get("length") or 0
    fr = sorted(((o["dist"] / L) % 1.0) for o in old["objects"] if o["kind"] == 3) if L else []
    fr = [f for f in fr if 0.02 < f < 0.98] or [0.195, 0.602, 0.856]
    log("Lap triggers: start line, %d checkpoint(s) at %s of the lap, 8 grid slots" % (len(fr), ", ".join("%.0f%%" % (100 * f) for f in fr)))
    return trakbuild.wii_objects(nodes, fr)



def import_lap(track_path, folder, out_path, log=print):
    b = open(track_path, "rb").read()
    plat = platform(b)
    en = WD.EN
    ob = WD._body(b, WD._chain(b), b"TRAK")
    if ob and struct.unpack_from(en + "I", ob, 4)[0] < 8:
        log("note: the original TRAK is version %d (prototype layout); the rebuilt one is written as version 8" % struct.unpack_from(en + "I", ob, 4)[0])
    rows = _rows(os.path.join(folder, "waypoints.csv"))
    main = [r for r in rows if not re.match(r"waypoint_([1-9]\d*)_", r["name"])]
    if len(main) < 4:
        raise ValueError("waypoints.csv needs at least 4 waypoints")
    if len(main) != len(rows):
        log("note: %d waypoint(s) of other routes / shortcuts are not kept (the rebuilt TRAK has one route)" % (len(rows) - len(main)))
    main.sort(key=lambda r: float(r["distance"]))
    nodes = []
    for i, r in enumerate(main):
        f = lambda k: float(r[k])
        # the file stores the travel direction reversed for every waypoint except the start line (build_trak reverses it again)
        sgn = 1.0 if i == 0 else -1.0
        nodes.append(dict(pos=np.array([f("x"), f("y"), f("z")]), fwd=sgn * np.array([f("fwd_x"), f("fwd_y"), f("fwd_z")]), up=np.array([f("up_x"), f("up_y"), f("up_z")]),
                          width=f("road_width"), dist=f("distance"), name=r["name"]))
    objs = _rows(os.path.join(folder, "lap_objects.csv")) if os.path.exists(os.path.join(folder, "lap_objects.csv")) else []
    cps = max(len(objs) - 1, 1) if objs else 7
    old = trakbuild.EN
    trakbuild.EN = en
    try:
        wo = _lap_objects(plat, WD.read_trak(ob), nodes, log) if ob else None
        body = bytearray(trakbuild.build_trak(nodes, checkpoints=cps, objects=wo))
    finally:
        trakbuild.EN = old
    # lap objects: positions / headings / widths from lap_objects.csv (same count as built)
    C, p_obj = struct.unpack_from(en + "I", body, 0x20)[0], struct.unpack_from(en + "I", body, 0x4C)[0]
    if objs and len(objs) == C and wo is None:
        for i, r in enumerate(objs):
            o = p_obj + 0x60 * i
            struct.pack_into(en + "3f", body, o, float(r["x"]), float(r["y"]), float(r["z"]))
            struct.pack_into(en + "3f", body, o + 0x10, float(r["fwd_x"]), float(r["fwd_y"]), float(r["fwd_z"]))
            struct.pack_into(en + "f", body, o + 0x34, float(r["width"]))
    open(out_path, "wb").write(replace_chunk(b, b"TRAK", bytes(body)))
    log("%s: lap data rebuilt, %d waypoints, %d lap objects (start line + %d checkpoints)" % (plat, len(nodes), C, C - 1))
    return len(nodes)


def _obj_lines(path):
    """racing_line.obj -> (vertices, {object name: [vertex index lists of its l lines]})."""
    V, objs, cur = [], {}, "default"
    for ln in open(path, errors="replace"):
        t = ln.split()
        if not t:
            continue
        if t[0] == "v":
            V.append([float(x) for x in t[1:4]])
        elif t[0] in ("o", "g") and len(t) > 1:
            cur = t[1]
        elif t[0] == "l":
            objs.setdefault(cur, []).append([int(x.split("/")[0]) - 1 for x in t[1:]])
    return np.array(V, float).reshape(-1, 3), objs


def _chain(lines):
    """The l lines of one object -> one vertex order (a single polyline keeps its order; separate edges - Blender writes them one by one - are walked)."""
    if len(lines) == 1:
        return list(lines[0]), True
    adj = {}
    for ln in lines:
        for a, b in zip(ln, ln[1:]):
            adj.setdefault(a, []).append(b)
            adj.setdefault(b, []).append(a)
    ends = [v for v, n in adj.items() if len(n) == 1]
    cur = ends[0] if ends else next(iter(adj))
    path, seen = [cur], {cur}
    while True:
        nx = [v for v in adj[cur] if v not in seen]
        if not nx:
            break
        cur = nx[0]
        path.append(cur)
        seen.add(cur)
    return path, False


def import_racing_line(track_path, obj_path, out_path, log=print):
    """Edited racing_line.obj (from wii-track-data) -> new TRAK. The route_0 polyline is the racing line (vertex order = lap order, the first vertex is
    the start line); every vertex becomes a waypoint. Road width and up vector come from the original waypoint (same index when the count is unchanged,
    otherwise the nearest one), the travel direction from the line itself. Start line / checkpoints are regenerated along the new line."""
    b = open(track_path, "rb").read()
    plat = platform(b)
    en = WD.EN
    ob = WD._body(b, WD._chain(b), b"TRAK")
    if not ob:
        raise ValueError("the track has no TRAK chunk")
    old = WD.read_trak(ob)
    om = [n for n in old["nodes"] if not re.match(r"waypoint_([1-9]\d*)_", n["name"])]
    om.sort(key=lambda n: n["dist"])
    V, objs = _obj_lines(obj_path)
    key = next((k for k in objs if re.fullmatch(r"route_0", k)), None) or next((k for k in objs if k.startswith("route_")), None)
    if key is None:
        raise ValueError("no 'route_0' line in the .obj (export it from wii-track-data / keep the object name route_0)")
    order, given = _chain(objs[key])
    if len(order) < 4:
        raise ValueError("the racing line needs at least 4 waypoints")
    if len(order) > 1 and order[0] == order[-1]:
        order = order[:-1]
    P = V[order]
    O = np.array([n["pos"] for n in om], float)
    if not given:                                           # unordered edges: start at the vertex nearest to the original start line, travel like the original
        k = int(np.argmin(np.linalg.norm(P - O[0], axis=1)))
        P = np.roll(P, -k, axis=0)
        fw = np.roll(P, -1, axis=0) - P
        near = np.argmin(np.linalg.norm(P[:, None] - O[None], axis=2), axis=1)
        if np.sum(fw * np.array([om[j]["fwd"] for j in near])) < 0:
            P = np.concatenate([P[:1], P[:0:-1]])
    N = len(P)
    fw = np.roll(P, -1, axis=0) - P
    seg = np.linalg.norm(fw, axis=1)
    if (seg < 1e-6).any():
        raise ValueError("two waypoints of the racing line are at the same position")
    fw = fw / seg[:, None]
    dist = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
    same = N == len(om)
    nodes = []
    for i in range(N):
        j = i if same else int(np.argmin(np.linalg.norm(O - P[i], axis=1)))
        up = np.array(om[j]["up"], float)
        up = up - fw[i] * np.dot(up, fw[i])
        up = up / (np.linalg.norm(up) or 1) if np.linalg.norm(up) > 1e-6 else np.array([0.0, 1.0, 0.0])
        nodes.append(dict(pos=P[i], fwd=fw[i], up=up, width=om[j]["width"], dist=float(dist[i]), name=""))
    if len(om) != len(old["nodes"]):
        log("note: waypoints of other routes / shortcuts are not kept (the rebuilt TRAK has one route)")
    if not same:
        log("note: %d waypoints now (was %d): width / up vector taken from the nearest original waypoint" % (N, len(om)))
    old_en = trakbuild.EN
    trakbuild.EN = en
    try:
        wo = _lap_objects(plat, old, nodes, log)
        body = bytes(trakbuild.build_trak(nodes, checkpoints=max(old["objects"].__len__() - 1, 1), objects=wo))
    finally:
        trakbuild.EN = old_en
    open(out_path, "wb").write(replace_chunk(b, b"TRAK", body))
    log("%s: racing line imported, %d waypoints, lap length %.1f" % (plat, N, float(seg.sum())))
    return N


def convert_trak_v8(track_path, out_path, log=print):
    """Track with a TRAK version 6 / 7 (prototype layout, 0xA0 byte nodes) -> the same track with a version 8 TRAK (0xB0 byte nodes, the layout of the
    retail tracks). Waypoints (position, up vector, real road edges), the lap length and every lap trigger (start line, checkpoints, grid slots ...)
    are kept; the racing line / neighbour tables are regenerated and the waypoints are written in driving order starting at the start line."""
    b = open(track_path, "rb").read()
    plat = platform(b)
    en = WD.EN
    ob = WD._body(b, WD._chain(b), b"TRAK")
    if not ob:
        raise ValueError("the track has no TRAK chunk")
    ver = struct.unpack_from(en + "I", ob, 4)[0]
    if ver >= 8:
        raise ValueError("the TRAK is already version %d" % ver)
    old = WD.read_trak(ob)
    p0 = struct.unpack_from(en + "I", ob, 0x44)[0]
    nsz = 0xA0 if ver <= 6 else 0xB0
    main = [(i, n) for i, n in enumerate(old["nodes"]) if not re.match(r"waypoint_([1-9]\d*)_", n["name"])]
    if len(main) != len(old["nodes"]):
        log("note: %d waypoint(s) of other routes / shortcuts are not kept (the v8 TRAK built here has one route)" % (len(old["nodes"]) - len(main)))
    main.sort(key=lambda t: t[1]["dist"])
    P = np.array([n["pos"] for _, n in main], float)
    N = len(main)
    nodes = []
    for k, (i, n) in enumerate(main):
        fw = P[(k + 1) % N] - P[k]
        fw = fw / (np.linalg.norm(fw) or 1)
        nodes.append(dict(pos=P[k], fwd=fw, up=np.array(n["up"], float), width=n["width"], dist=n["dist"], name="", e1=np.array(n["left"], float), e2=np.array(n["right"], float)))
    new_of = {i: k for k, (i, _) in enumerate(main)}
    objs, cnt = [], {}
    for o in old["objects"]:
        j = (o["node_off"] - p0) // nsz
        k = new_of.get(j)
        if k is None:
            k = int(np.argmin(np.linalg.norm(P - np.array(o["pos"]), axis=1)))
        while cnt.get(k, 0) >= 3:                           # a node's attachment slot holds 3 pointers
            k = (k - 1) % N
        cnt[k] = cnt.get(k, 0) + 1
        objs.append(dict(node=k, kind=o["kind"], sub=o["sub"], pos=o["pos"], fwd=o["fwd"], up=o["up"], width=o["width"], dist=0.0 if o["kind"] == 1 else o["dist"]))
    old_en = trakbuild.EN
    trakbuild.EN = en
    try:
        body = bytes(trakbuild.build_trak(nodes, objects=objs, total_length=old.get("length")))
    finally:
        trakbuild.EN = old_en
    open(out_path, "wb").write(replace_chunk(b, b"TRAK", body))
    log("%s: TRAK version %d -> 8, %d waypoints, %d lap objects kept" % (plat, ver, N, len(objs)))
    return N


def import_camera_forest(track_zif, track_zig, x360_zif, x360_zig, out_zif, out_zig, log=print):
    """PC track .zif/.zig: replace (or add) its 'cameras.Forest' with the one of an Xbox 360 version of the same track, converted to PC. Unlike
    import_cameras this brings EVERYTHING: all replay / zone / scenic cameras and the CameraAnim fly-through clip (intro / outro camera)."""
    from . import x360track
    zif, zig = open(track_zif, "rb").read(), open(track_zig, "rb").read()
    if platform(zif) != "PC .zif":
        raise ValueError("the track must be a PC .zif/.zig")
    xz, xg = open(x360_zif, "rb").read(), open(x360_zig, "rb").read()
    di, dg, warn = x360track.x360_forest_to_pc(xz, xg, "cameras.Forest", log=log)
    for w in warn:
        log("warning: " + w)
    ni, ng = x360track.add_forests(zif, zig, di, dg, ["cameras.Forest"], log=log, replace=True)
    open(out_zif, "wb").write(ni)
    open(out_zig, "wb").write(ng)
    log("PC .zif: cameras.Forest of the Xbox 360 track (cameras + intro / outro animation) written -> %s, %s" % (out_zif, out_zig))
    return True


# ----------------------------------------------------------------------------------------------------------------- cameras
def _quat_from_forward(f):
    """Yaw / pitch rotation (no roll) that turns +Z into the unit vector f -> quaternion (x, y, z, w); the inverse of the forward vector
    wiitrackdata.write_cameras writes (rotation of +Z)."""
    f = np.asarray(f, float)
    n = np.linalg.norm(f)
    if n < 1e-9:
        raise ValueError("a camera's forward vector is zero")
    f = f / n
    yaw = np.arctan2(f[0], f[2])
    pitch = -np.arcsin(np.clip(f[1], -1, 1))
    qy = (0.0, np.sin(yaw / 2), 0.0, np.cos(yaw / 2))
    qx = (np.sin(pitch / 2), 0.0, 0.0, np.cos(pitch / 2))
    x1, y1, z1, w1 = qy
    x2, y2, z2, w2 = qx
    return (w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2, w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2, w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2)


def _fwd_of(q):
    x, y, z, w = q
    return (2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y))


def _camera_slots(b):
    """[(name, tr_file_offset, ro_file_offset)] of the camera branches (ReplayCam*, ScenicCam*, CameraAnim*) of 'cameras.Forest',
    in the order wiitrackdata.read_cameras returns them."""
    ch = WD._chain(b)
    en = WD.EN
    if b"FORE" not in ch:
        raise ValueError("this file has no FORE chunk - is it a track .sif / .zif?")
    base = ch[b"FORE"][0][0] + 16
    u = lambda o: struct.unpack_from(en + "I", b, o)[0]
    n = u(base)
    out = []
    for fi in range(n):
        e = base + 4 + 16 * fi
        name = bytes(b[base + u(e + 4):base + u(e + 4) + 64]).split(b"\0")[0].decode("latin-1")
        if name != "cameras.Forest":
            continue
        F = base + u(e + 8)
        tc, tp = u(F), u(F + 4)
        for ti in range(tc):
            to = F + u(F + tp + 4 * ti)
            nb, bp, tr, ro = u(to + 8), u(to + 12), u(to + 16), u(to + 20)
            for bi in range(nb):
                bo = F + u(F + bp + 4 * bi)
                nm_o = F + u(bo + 12)
                nm = bytes(b[nm_o:nm_o + 96]).split(b"\0")[0].decode("latin-1")
                if nm.startswith(("ReplayCam", "ScenicCam", "CameraAnim")) and tr and ro:
                    out.append((nm, F + tr + 16 * bi, F + ro + 16 * bi))
    return en, out


def _read_cam_rows(src):
    """cameras.csv (or a folder holding it) -> {name: [row, ...]} in file order;  cameras.obj (points named by 'o') is accepted too (positions only)."""
    if os.path.isdir(src):
        src = os.path.join(src, "cameras.csv") if os.path.exists(os.path.join(src, "cameras.csv")) else os.path.join(src, "cameras.obj")
    rows = {}
    if src.lower().endswith(".obj"):
        name, v = None, []
        pts = []
        for ln in open(src):
            p = ln.split()
            if not p:
                continue
            if p[0] == "v":
                v.append([float(x) for x in p[1:4]])
            elif p[0] == "o":
                name = p[1]
            elif p[0] == "p":
                pts.append((name, v[int(p[1]) - 1]))
        for nm, pos in pts:
            rows.setdefault(nm, []).append(dict(x=pos[0], y=pos[1], z=pos[2]))
        return rows
    for r in _rows(src):
        d = dict(x=float(r["x"]), y=float(r["y"]), z=float(r["z"]))
        if all(r.get(k) not in (None, "") for k in ("rot_x", "rot_y", "rot_z", "rot_w")):
            d["rot"] = tuple(float(r[k]) for k in ("rot_x", "rot_y", "rot_z", "rot_w"))
        if all(r.get(k) not in (None, "") for k in ("look_x", "look_y", "look_z")):
            d["look"] = tuple(float(r[k]) for k in ("look_x", "look_y", "look_z"))
        if all(r.get(k) not in (None, "") for k in ("forward_x", "forward_y", "forward_z")):
            d["fwd"] = tuple(float(r[k]) for k in ("forward_x", "forward_y", "forward_z"))
        rows.setdefault(r["name"], []).append(d)
    return rows


def _slots_by_tree(b):
    """[(tree file offset, [(branch name, branch index)])] of 'cameras.Forest' (for the animation switch-off)."""
    ch = WD._chain(b)
    en = WD.EN
    base = ch[b"FORE"][0][0] + 16
    u = lambda o: struct.unpack_from(en + "I", b, o)[0]
    out = []
    for fi in range(u(base)):
        e = base + 4 + 16 * fi
        if bytes(b[base + u(e + 4):base + u(e + 4) + 64]).split(b"\0")[0] != b"cameras.Forest":
            continue
        F = base + u(e + 8)
        for ti in range(u(F)):
            to = F + u(F + u(F + 4) + 4 * ti)
            nb, bp = u(to + 8), u(to + 12)
            names = []
            for bi in range(nb):
                bo = F + u(F + bp + 4 * bi)
                nm_o = F + u(bo + 12)
                names.append(bytes(b[nm_o:nm_o + 96]).split(b"\0")[0].decode("latin-1"))
            out.append((to, names))
    return out


def _switch_off_camera_anim(b):
    """The donor's CameraAnim (intro / outro fly-through) is in the donor's coordinates: copy the animation words of a static camera tree into the
    CameraAnim trees so they stand still (as wiitrackbuild.place_cameras does when the animation is switched off)."""
    trees = _slots_by_tree(b)
    stat = next((t for t, n in trees if n == ["ReplayCam1"]), None)
    if stat is None:
        return 0
    k = 0
    for t, names in trees:
        if any(n.startswith("CameraAnim") for n in names):
            for o in list(range(0x1C, 0x48, 4)) + list(range(0x4C, 0x64 if WD.EN == "<" else 0x74, 4)):   # PC trees have a shorter header: the branch list starts at +0x64
                b[t + o:t + o + 4] = b[stat + o:stat + o + 4]
            k += 1
    return k


def _auto_place(b, en, slots, nodes):
    """Place ReplayCam / ReplayCamRadius / ScenicCam along the racing line (the layout wiitrackbuild.place_cameras uses for converted tracks)."""
    from . import wiitrackbuild as WB
    P = np.array([n["pos"] for n in nodes], float)
    N = len(P)
    fw = np.roll(P, -1, axis=0) - P                                 # travel direction from the waypoint order (the TRAK's own forward is stored reversed)
    Wd = np.array([n["width"] for n in nodes], float)

    def cam_at(i, side, height, back, aim=14.0):
        i %= N
        f = fw[i] / (np.linalg.norm(fw[i]) or 1)
        lat = np.cross(f, (0, 1, 0))
        lat /= np.linalg.norm(lat) or 1
        pos = P[i] + lat * side * Wd[i] - f * back + np.array([0, height, 0])
        return pos, WB._look_quat(pos, P[(i + 2) % N] + f * aim)

    reps, rads, scen = {}, {}, {}
    for nm, tr, ro in slots:
        m = re.match(r"(ReplayCamRadius|ReplayCam|ScenicCam_)(\d+)$", nm)
        if m:
            {"ReplayCam": reps, "ReplayCamRadius": rads, "ScenicCam_": scen}[m.group(1)][int(m.group(2))] = (tr, ro)

    def put(slot, pos, q=None):
        struct.pack_into(en + "4f", b, slot[0], *[float(x) for x in pos], 1.0)
        if q is not None:
            struct.pack_into(en + "4f", b, slot[1], *q)

    for k, slot in sorted(reps.items()):
        i = (k - 1) * N // max(1, len(reps))
        pos, q = cam_at(i, 1.1 if k % 2 else -1.1, 14.0, 20.0)
        put(slot, pos, q)
        if k in rads:
            put(rads[k], P[i])
    nsc = len(scen)
    for k, slot in sorted(scen.items()):
        if k <= 3:
            i, side, h, back = [(0, 1.8, 10, 30), (N - 8, -1.6, 12, 10), (6, 1.4, 20, -25)][k - 1]
        else:
            i = int((k - 3) * N / (nsc - 3 + 1))
            side, h, back = (2.2 if k % 2 else -2.2), 26.0 + 4 * (k % 3), 30.0
        pos, q = cam_at(i, side, h, back, 30.0)
        put(slot, pos, q)
    return len(reps), len(rads), nsc


def _add_cameras(b, zig, log):
    """The track has no cameras.Forest: add one (donor camera records: the bundled Wii template, or a small bundled PC one) -> (new .sif/.zif, new .zig or None)."""
    from . import sifcopyforest, wiitrackbuild as WB, x360track
    ch = WD._chain(b)
    if WD.EN == "<":
        if zig is None:
            raise ValueError("a PC track without cameras needs its .zig as well (it is rewritten): put it next to the .zif")
        import lzma
        donor = lzma.decompress(open(os.path.join(os.path.dirname(__file__), "data", "pc_cameras_donor.xz"), "rb").read())
        zi, zg = x360track.add_forests(bytes(b), bytes(zig), donor, struct.pack("<I", 0), ["cameras.Forest"], log)
        return bytearray(zi), zg
    if struct.unpack_from(">I", b, 0)[0] not in (struct.unpack_from(">I", b, 0)[0],) or bytes(b[:4]) not in (b"FORE", b"TRAK", b"COLI", b"LOGC", b"PVD4", b"RELO") and False:
        pass
    if bytes(b[4:8]) in (b"FORE", b"TRAK", b"COLI", b"LOGC", b"PVD4", b"RELO", b"INDX") and bytes(b[:4]) not in (b"FORE", b"TRAK", b"COLI", b"LOGC", b"PVD4", b"RELO"):
        raise ValueError("an Xbox 360 .zif without cameras is not supported (only Wii .sif and PC .zif)")
    tsif, _tsig = WB.bundled_template()
    return bytearray(sifcopyforest.copy_forests(bytes(b), tsif, ["cameras.Forest"], log)), None


def import_cameras(track_path, src, out_path, log=print, zig_path=None, out_zig=None):
    """Write the camera positions / rotations of cameras.csv (as made by wii-track-data; or cameras.obj for positions only) into the track's
    'cameras.Forest' branches.  Cameras are matched by name (several with one name: in file order).  Edit x / y / z, the rotation quaternion,
    look_x/y/z (the direction the camera looks in) or forward_x/y/z (the rotation of +Z; the camera looks the other way): when only a direction
    column was changed the rotation is rebuilt from it (yaw and pitch, no roll).  Nothing else in the file changes, so the .sig / .zig stays valid.

    A track WITHOUT cameras (no 'cameras.Forest'): the forest is added first (donor records: bundled), its cameras are placed along the track's racing
    line (TRAK) and its fly-through animation is switched off (it is in the donor's coordinates); then the CSV (if any) is applied on top.  A PC
    .zif then also needs its .zig (zig_path, default the same name; the rewritten one goes to out_zig, default next to out_path)."""
    b = bytearray(open(track_path, "rb").read())
    en, slots = _camera_slots(bytes(b))
    new_zig = None
    note = ""
    if not slots:
        zig = None
        if WD.EN == "<":
            zp = zig_path or os.path.splitext(track_path)[0] + ".zig"
            if not os.path.exists(zp):
                raise ValueError("a PC track without cameras needs its .zig as well (not found: %s)" % zp)
            zig = open(zp, "rb").read()
        b, new_zig = _add_cameras(b, zig, log)
        en, slots = _camera_slots(bytes(b))
        if not slots:
            raise ValueError("adding the camera forest failed")
        _switch_off_camera_anim(b)
        tb = WD._body(bytes(b), WD._chain(bytes(b)), b"TRAK")
        nodes = None
        if tb:
            try:
                nodes = WD.read_trak(tb)["nodes"]
            except (struct.error, IndexError):
                nodes = None
        if nodes and len(nodes) >= 4:
            nrep, nrad, nsc = _auto_place(b, en, slots, nodes)
            note = "; no cameras in the track: camera forest added, %d replay / %d zone centres / %d scenic placed along the racing line, fly-through animation off" % (nrep, nrad, nsc)
        elif src is None:
            raise ValueError("the track has no cameras and no usable lap data (TRAK) to place new ones: give a cameras.csv")
        else:
            note = "; no cameras in the track: camera forest added (positions come from the CSV, the others stay at the donor's)"
    rows = _read_cam_rows(src) if src else {}
    used, moved, turned, missing = {}, 0, 0, []
    for nm, tr, ro in slots:
        k = used.get(nm, 0)
        used[nm] = k + 1
        lst = rows.get(nm)
        if not lst or k >= len(lst):
            missing.append(nm)
            continue
        r = lst[k]
        old_p = struct.unpack_from(en + "4f", b, tr)
        new_p = (r["x"], r["y"], r["z"])
        if any(abs(a - c) > 1e-3 for a, c in zip(old_p[:3], new_p)):
            struct.pack_into(en + "3f", b, tr, *new_p)
            moved += 1
        old_q = struct.unpack_from(en + "4f", b, ro)
        q = None
        if "rot" in r and any(abs(a - c) > 1e-5 for a, c in zip(old_q, r["rot"])):
            n = float(np.linalg.norm(r["rot"])) or 1.0
            q = tuple(c / n for c in r["rot"])
        elif "look" in r and any(abs(a + c) > 1e-3 for a, c in zip(_fwd_of(old_q), r["look"])):
            q = _quat_from_forward(-np.asarray(r["look"], float))       # the camera looks along its local -Z
        elif "fwd" in r and any(abs(a - c) > 1e-3 for a, c in zip(_fwd_of(old_q), r["fwd"])):
            q = _quat_from_forward(r["fwd"])
        if q is not None:
            struct.pack_into(en + "4f", b, ro, *q)
            turned += 1
    unknown = [n for n in rows if n not in {s[0] for s in slots}]
    open(out_path, "wb").write(bytes(b))
    if new_zig is not None:
        oz = out_zig or os.path.splitext(out_path)[0] + ".zig"
        open(oz, "wb").write(new_zig)
        note += "; the rewritten .zig is %s" % oz
    log("%s: %d camera(s) in the track, %d moved, %d turned%s%s%s" % (
        "PC .zif" if en == "<" else "Wii .sif", len(slots), moved, turned,
        "; %d not in the CSV (unchanged)" % len(missing) if (missing and src) else "",
        "; ignored (no such camera): %s" % ", ".join(unknown[:6]) if unknown else "", note))
    return moved + turned
