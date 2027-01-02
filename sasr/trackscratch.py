"""A complete Wii track generated from a racing line alone (Track Studio: "New track from scratch").

Visible model: a textured road ribbon, low kerb walls on both edges and a big ground plane, built as a synthetic 'scene' and written into the bundled
Wii template's track.Forest by the same code the mobile -> Wii converter uses (wiitrackbuild.MobConv).  Lap data, collision, logic and cameras are
generated from the racing line like in a converted track.
"""
import re
import struct

import numpy as np

from . import colibuild, trakbuild
from . import wiitrackbuild as WB


def _tex_road(w=128, h=128):
    rng = np.random.RandomState(7)
    img = np.zeros((h, w, 4), np.uint8)
    base = 78 + rng.randint(-9, 10, (h, w))
    img[..., 0] = img[..., 1] = img[..., 2] = base
    img[..., 3] = 255
    img[:, 3:6, :3] = 235                                   # edge lines
    img[:, w - 6:w - 3, :3] = 235
    img[0:h // 2, w // 2 - 2:w // 2 + 2, :3] = [240, 200, 40]   # dashed centre line
    return img


def _tex_kerb(w=64, h=32):
    img = np.full((h, w, 4), 255, np.uint8)
    img[:, :w // 2, :3] = [210, 30, 30]
    return img


def _tex_ground(w=64, h=64):
    rng = np.random.RandomState(3)
    img = np.zeros((h, w, 4), np.uint8)
    g = rng.randint(-14, 15, (h, w))
    img[..., 0], img[..., 1], img[..., 2], img[..., 3] = 60 + g // 2, 130 + g, 52 + g // 2, 255
    return img


def _png_tex(path):
    from PIL import Image
    return np.asarray(Image.open(path).convert("RGBA"), np.uint8)


def _frames(nodes):
    N = len(nodes)
    P = np.array([n["pos"] for n in nodes], float)
    side, L, R = [], [], []
    for i, n in enumerate(nodes):
        up = np.asarray(n["up"], float)
        f = np.asarray(n["fwd"], float)
        s = np.cross(up, f)
        s = s / (np.linalg.norm(s) or 1)
        side.append(s)
        L.append(P[i] - s * n["width"] / 2)
        R.append(P[i] + s * n["width"] / 2)
    d = np.zeros(N + 1)
    for i in range(N):
        d[i + 1] = d[i] + np.linalg.norm(P[(i + 1) % N] - P[i])
    return P, np.array(L), np.array(R), np.array(side), d


def make_scene(nodes, road_png=None, kerbs=True, ground=True, kerb_h=4.0, tile=None):
    """-> list of (tree name, [SPrim ...]) in world units."""
    P, L, R, side, d = _frames(nodes)
    N = len(nodes)
    wmed = float(np.median([n["width"] for n in nodes]))
    tile = tile or wmed * 1.5                                   # road length of one texture repeat
    mats = {}

    def mat(name, img):
        if name not in mats:
            mats[name] = WB.SMat(name, WB.STex(-100 - len(mats), name + ".tga", img))
        return mats[name]

    road_m = mat("ASPHALT", _png_tex(road_png) if road_png else _tex_road())
    scene = []
    chunk = 12                                                  # segments per primitive; v restarts at an integer so UVs stay small
    prims = []
    for a in range(0, N, chunk):
        idx = list(range(a, min(a + chunk, N - 1 + 1)))
        idx = [i % N for i in range(a, min(a + chunk, N) + 1)]
        v0 = np.floor(d[a] / tile)
        V, UV, T = [], [], []
        for k, i in enumerate(idx):
            dist = d[a + k]
            v = dist / tile - v0
            V += [L[i], R[i]]
            UV += [(0.0, v), (1.0, v)]
        for k in range(len(idx) - 1):
            b = 2 * k
            T += [(b, b + 1, b + 3), (b, b + 3, b + 2)]
        V = np.array(V)
        T = np.array(T)
        for j, t in enumerate(T):                               # up-facing
            if np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])[1] < 0:
                T[j] = (t[0], t[2], t[1])
        Nrm = np.tile([0.0, 1.0, 0.0], (len(V), 1))
        prims.append((V, T, Nrm, np.array(UV), road_m))
    scene.append(("road", prims))
    if kerbs:
        km = mat("KERB", _tex_kerb())
        kp = []
        for sgn, edge in ((1, R), (-1, L)):
            for a in range(0, N, chunk):
                idx = [i % N for i in range(a, min(a + chunk, N) + 1)]
                V, UV, T = [], [], []
                for k, i in enumerate(idx):
                    out = edge[i] + side[i] * sgn * 1.0
                    V += [edge[i], out, out + [0, kerb_h, 0], edge[i] + [0, kerb_h, 0]]
                    v = d[a + k] / 8.0 - np.floor(d[a] / 8.0)
                    UV += [(0, v), (0, v), (1, v), (1, v)]
                for k in range(len(idx) - 1):
                    b = 4 * k
                    for q in ((1, 2), (2, 3), (0, 1)):          # top, inner face, outer slope
                        p, r = b + q[0], b + q[1]
                        T += [(p, r, p + 4), (r, r + 4, p + 4)]
                V = np.array(V, float)
                T = np.array(T)
                Nrm = np.tile([0.0, 1.0, 0.0], (len(V), 1))
                kp.append((V, T, Nrm, np.array(UV, float), km))
        scene.append(("kerbs", kp))
    if ground:
        gm = mat("GRASS", _tex_ground())
        lo, hi = P.min(0), P.max(0)
        c = (lo + hi) / 2
        r = max(hi[0] - lo[0], hi[2] - lo[2]) / 2 + 1500
        y = float(P[:, 1].min()) - 3.0
        div = 8
        gp = []
        for ix in range(div):
            for iz in range(div):
                x0, x1 = c[0] - r + 2 * r * ix / div, c[0] - r + 2 * r * (ix + 1) / div
                z0, z1 = c[2] - r + 2 * r * iz / div, c[2] - r + 2 * r * (iz + 1) / div
                V = np.array([[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]])
                rep = (2 * r / div) / 80.0
                UV = np.array([[0, 0], [rep, 0], [rep, rep], [0, rep]])
                T = np.array([[0, 2, 1], [0, 3, 2]])
                if np.cross(V[T[0][1]] - V[T[0][0]], V[T[0][2]] - V[T[0][0]])[1] < 0:
                    T = T[:, ::-1]
                gp.append((V, T, np.tile([0.0, 1.0, 0.0], (4, 1)), UV, gm))
        scene.append(("ground", gp))
    return scene


def scene_mesh(scene):
    """Viewer mesh (V, T, C) of a scene (texture average colour per primitive)."""
    Vs, Ts, Cs = [], [], []
    n = 0
    for _name, prims in scene:
        for P_, T_, _N, _UV, m in prims:
            col = np.asarray(m.textures[0][1].rgba[..., :3], float).reshape(-1, 3).mean(0) / 255.0
            Vs.append(np.asarray(P_, float))
            Ts.append(np.asarray(T_, int) + n)
            Cs.append(np.tile(col, (len(T_), 1)))
            n += len(P_)
    return dict(V=np.vstack(Vs), T=np.vstack(Ts), C=np.vstack(Cs), total=sum(len(t) for t in Ts))


def build(nodes, road_png=None, kerbs=True, ground=True, checkpoints=3, log=print):
    """nodes: dicts pos / fwd (TRAVEL direction) / up / width / dist.  -> (sif bytes, sig bytes) of a complete Wii track."""
    from . import ps3track, sifcopyforest, wiiunshare, wiigroups
    donor_sif, donor_sig = WB.bundled_template()
    scene = make_scene(nodes, road_png, kerbs, ground)
    N = len(nodes)
    # collision: the road ribbon + invisible walls
    P, L, R, side, d = _frames(nodes)
    V, T, Gh = [], [], []
    for i in range(N):
        j = (i + 1) % N
        k = len(V)
        V.extend([L[i], R[i], R[j], L[j]])
        for tri in ((0, 1, 2), (0, 2, 3)):
            t = [k + a for a in tri]
            if np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])[1] < 0:
                t = [t[0], t[2], t[1]]
            T.append(t)
            Gh.append(colibuild.HASH_ROAD_WII)
    bv, bt = WB.road_barriers(nodes, margin=0.5)
    k = len(V)
    V.extend(list(bv))
    T.extend([[a + k for a in t] for t in bt.tolist()])
    Gh.extend([WB.HASH_WALL_WII] * len(bt))
    V = np.array(V, float)
    T = np.array(T, int)
    old = trakbuild.EN, colibuild.EN
    trakbuild.EN = colibuild.EN = ">"
    try:
        coli = colibuild.build(V, T, hashes=np.array(Gh))
        trak = trakbuild.build_trak(nodes, checkpoints=checkpoints, objects=trakbuild.wii_objects(nodes), travel_fwd=True)
        logc = WB.logc_from_template(donor_sif, nodes, "boxes", log)
    finally:
        trakbuild.EN, colibuild.EN = old
    c = WB.MobConv(donor_sif, donor_sig, scene, 1.0, 1.0, 256, log)
    c.uv_fract = False
    c.no_shade = True
    _fin = c._finish

    def finish():
        c.w.head = bytearray(c.w.head)
        WB.place_cameras(c.w.head, c.wmodel, [dict(n, fwd=-np.asarray(n["fwd"], float)) for n in nodes], False, log)
        WB.strip_donor_items(c.w.head, c.wmodel, log)
        return _fin()
    c._finish = finish
    fore, newsig = c.run()
    dch = ps3track._chunks(donor_sif)
    relo = {}
    for kk, (tag, o, size) in enumerate(dch):
        if tag == b"RELO":
            relo[dch[kk - 1][0]] = bytes(donor_sif[o:o + size])
    coli_end = struct.unpack_from(">I", coli, 0x30 + 20)[0] + len(colibuild.NAME)
    out = (WB._chunk(b"TRAK", trak) + relo[b"TRAK"] + fore + relo[b"FORE"] + WB._chunk(b"COLI", coli, coli_end) + relo[b"COLI"]
           + WB._chunk(b"LOGC", logc, len(logc)) + relo[b"LOGC"])
    newsig = WB.neutral_reflection(out, newsig, log)
    out = WB.rename_donor_strings(out, log)
    out = sifcopyforest.copy_forests(out, donor_sif, {"vehiclelights.Forest"}, log, replace=True)
    out, newsig, _n = wiiunshare.unshare(out, newsig, log)
    out, newsig, _n = wiigroups.add_groups(out, newsig, log=log)
    return out, newsig


# ------------------------------------------------------------------------------------------------------------------ PC
def _obj_write(path, objs, mtl_name=None, mats=None):
    """objs: [(name, V (n,3), UV (n,2) or None, faces (m,3), material or None)] -> one OBJ (vertices per object, global indices)."""
    lines = []
    if mtl_name:
        lines.append("mtllib %s" % mtl_name)
    base = 1
    for name, V, UV, F, mat in objs:
        lines.append("o %s" % name)
        for v in V:
            lines.append("v %.6f %.6f %.6f" % tuple(v))
        if UV is None:
            UV = np.zeros((len(V), 2))
        for u in UV:
            lines.append("vt %.6f %.6f" % (u[0], 1.0 - u[1]))
        for _ in V:
            lines.append("vn 0 1 0")
        for mname, FF in (mat if isinstance(mat, list) else [(mat, F)]):
            if mname:
                lines.append("usemtl %s" % mname)
            for f in FF:
                a, b, c = (int(i) + base for i in f)
                lines.append("f %d/%d/%d %d/%d/%d %d/%d/%d" % (a, a, a, b, b, b, c, c, c))
        base += len(V)
    open(path, "w").write("\n".join(lines) + "\n")


TEX_GAIN = 1.0
# grey-scale textures the mobile game colours at run time (the Highway Zero acid pool, ALAVA, is white without it): texture name -> RGB multiplier
TEX_TINT = {"ALAVA.TGA": (0.25, 1.0, 0.3)}


def build_pc(donor_zif, donor_zig, nodes, out_zif, out_zig, folder, road_png=None, kerbs=True, ground=True, log=print, keep_pvd4=False, blank_only=False, scene_override=None):
    """Visible model of a from-scratch PC track: the three biggest trees of the donor's track.Forest become road / kerbs / ground, every other
    mesh of the donor's track.Forest and track_shadow.Forest is collapsed to a degenerate triangle far below the track.  Cameras are re-placed
    along the racing line.  (TRAK / COLI / LOGC are written afterwards by the normal Track Studio steps.)"""
    import os
    from PIL import Image
    from . import sif as S, sifpcimport as PI, trackedit
    os.makedirs(folder, exist_ok=True)
    pc = PI.PCFile(open(donor_zif, "rb").read(), open(donor_zig, "rb").read())
    model = pc.model
    fi = next(i for i, f in enumerate(model.forests) if f.name == "track.Forest")
    scene = [] if blank_only else (scene_override if scene_override is not None else make_scene(nodes, road_png, kerbs, ground))
    parts = []                                              # [name, V, UV, None, [(material name, faces)]]
    mats = {}
    uniq = {}
    for tname, prims in scene:
        Vs, UVs, fl, n = [], [], {}, 0
        for P_, T_, _N, UV_, m in prims:
            if np.asarray(UV_).ndim != 2 or len(UV_) != len(P_) or not getattr(m, "textures", None):
                continue                                    # untextured helper meshes
            key = id(m)
            if key not in uniq:
                uniq[key] = "%s_%d" % (re.sub(r"[^A-Za-z0-9_]", "_", m.name or "mat")[:24], len(uniq))
                rgba_ = np.asarray(m.textures[0][1].rgba)
                tn_ = (getattr(m.textures[0][1], "name", "") or "").upper()
                if tn_ in TEX_TINT:
                    rgba_ = rgba_.copy()
                    rgba_[..., :3] = np.clip(rgba_[..., :3].astype(np.float64) * np.array(TEX_TINT[tn_]) * 1.15, 0, 255).astype(np.uint8)
                elif TEX_GAIN != 1.0:                         # the PC shader lights the track brighter than the mobile one: a gain below 1 keeps pale textures from clipping to white
                    rgba_ = rgba_.copy()
                    rgba_[..., :3] = np.clip(rgba_[..., :3].astype(np.float64) * TEX_GAIN, 0, 255).astype(np.uint8)
                mats[uniq[key]] = rgba_
            Vs.append(np.asarray(P_, float))
            UVs.append(np.asarray(UV_, float))
            fl.setdefault(uniq[key], []).append(np.asarray(T_, int) + n)
            n += len(P_)
        if not Vs:
            continue
        parts.append([re.sub(r"[^A-Za-z0-9]", "", tname) or "part", np.vstack(Vs), np.vstack(UVs), None, [(k, np.vstack(v)) for k, v in fl.items()]])

    def groups_of(t):
        return S.tree_groups(t, True)

    from . import animexport as AX
    animated = set()                                         # trees with animation clips would spin / move the road, so they are never used for it
    try:
        for fname, F, en0, _off in AX.forests(open(donor_zif, "rb").read()):
            if fname == "track.Forest":
                animated = {i for i, _t in AX.trees_with_clips(F, en0)}
    except Exception:
        pass
    big = sorted(((ti not in animated, sum(len(p.positions) for g in groups_of(t) for p in g[2]), ti) for ti, t in enumerate(model.forests[fi].trees) if groups_of(t)), reverse=True)
    big = [(n, ti) for _a, n, ti in big]
    clean = [ti for _n, ti in big if ti not in animated]
    if parts and len(clean) < len(parts):                              # not enough still trees: put the extra parts (kerbs + ground) into the last still tree, one object, several materials
        keep = max(1, len(clean))
        head, tail = parts[:keep - 1], parts[keep - 1:]
        V = np.vstack([p_[1] for p_ in tail])
        UV = np.vstack([p_[2] for p_ in tail])
        off, fl = 0, []
        for p_ in tail:
            fl += [(mn, ff + off) for mn, ff in p_[4]]
            off += len(p_[1])
        parts = head + [["_".join(p_[0] for p_ in tail)[:40], V, UV, None, fl]]
    # the PC format indexes a primitive with 16 bits and one material = one primitive: split a material with too many vertices into several material names with the same texture
    for part in parts:
        newm = []
        byname = {}
        for mn, ff in part[4]:                               # the same material can come from several merged parts
            byname.setdefault(mn, []).append(np.asarray(ff, int))
        for mn, ff in [(k, np.vstack(v)) for k, v in byname.items()]:
            ff = np.asarray(ff, int)
            if len(ff) <= 20000:                              # the OBJ round trip may not share vertices: keep triangles x 3 under the 16-bit limit
                newm.append((mn, ff))
                continue
            cen = part[1][ff].mean(1)
            order = np.argsort(cen[:, 0] * 1.0 + cen[:, 2] * 1e-3)
            chunks = [list(order[i:i + 20000]) for i in range(0, len(order), 20000)]
            for k, c in enumerate(chunks):
                if not c:
                    continue
                nn = mn if k == 0 else "%s_c%d" % (mn, k)
                if k and mn in mats:
                    mats[nn] = mats[mn]
                newm.append((nn, ff[np.array(c)]))
        part[4] = newm
    for name, rgba in mats.items():
        Image.fromarray(np.asarray(rgba, np.uint8), "RGBA").save(os.path.join(folder, name + ".png"))
    with open(os.path.join(folder, "scratch.mtl"), "w") as f:
        for name in mats:
            f.write("newmtl %s\nKd 1 1 1\nmap_Kd %s.png\n\n" % (name, name))
    chosen = {ti: parts[k] for k, ti in enumerate(clean[:len(parts)])}
    if not blank_only and len(chosen) < len(parts):
        raise ValueError("the donor's track.Forest has no still (non-animated) tree with geometry - pick another donor track")
    tiny = np.array([[0.0, -9000.0, 0.0], [0.002, -9000.0, 0.0], [0.0, -9000.0, 0.002]])
    for f_i, fo in enumerate(model.forests):
        if fo.name not in ("track.Forest", "track_shadow.Forest"):
            continue
        for ti, t in enumerate(fo.trees):
            gr = groups_of(t)
            if not gr:
                continue
            objs = []
            for g in gr:
                bidx = g[1]
                if f_i == fi and ti in chosen:
                    name, V, UV, F, mat = chosen[ti]
                    biggest = max(gr, key=lambda x: sum(len(p.positions) for p in x[2]))[1]
                    if bidx == biggest and not any(o[0].endswith("_%d" % bidx) and o[0].startswith(name) for o in objs):
                        objs.append(("%s_%d" % (name, bidx), V, UV, F, mat))
                        continue
                objs.append(("blank_%d" % bidx, tiny, None, np.array([[0, 1, 2]]), None))
            _obj_write(os.path.join(folder, "scratch_forest%d_tree%d.obj" % (f_i, ti)), objs, "scratch.mtl" if (f_i == fi and ti in chosen) else None)
    tmp_zif, tmp_zig = out_zif + ".tmp", out_zig + ".tmp"
    PI.import_obj(donor_zif, donor_zig, folder, tmp_zif, tmp_zig, True, log=lambda s: None)
    os.replace(tmp_zig, out_zig)
    b = bytearray(open(tmp_zif, "rb").read())
    os.remove(tmp_zif)
    en, slots = trackedit._camera_slots(bytes(b))
    if slots and not blank_only:
        trackedit._switch_off_camera_anim(b)
        nrep, nrad, nsc = trackedit._auto_place(b, en, slots, [dict(n, fwd=-np.asarray(n["fwd"], float)) for n in nodes])
        log("cameras: %d replay / %d zone centres / %d scenic placed along the racing line" % (nrep, nrad, nsc))
    data = bytes(b)
    if not keep_pvd4:                                        # the donor's visibility data (PVD4 + its RELO) lists the donor's own trees: drop it, like the Wii template has none
        en2, chunks = trackedit._split(data)
        out, skip = [], False
        for c in chunks:
            if c[0] == b"PVD4":
                skip = True
                continue
            if skip and c[0] == b"RELO":
                skip = False
                continue
            skip = False
            out.append(c)
        data = trackedit._join(en2, out)
        log("donor visibility data (PVD4) removed")
    open(out_zif, "wb").write(data)
    return out_zif, out_zig


def _snap_and_fill(nodes, V, W, log=print):
    """Put every racing-line node ON the collision floor under it (the walker can follow a tunnel roof or another deck), and where a stretch of road has
    no collision at all (its mesh uses a material that is not treated as solid) lay an invisible flat ribbon along the node edges so the karts do not fall through."""
    V = np.asarray(V, float)
    W = np.asarray(W, int)
    A, B, C = V[W[:, 0]], V[W[:, 1]], V[W[:, 2]]
    nr = np.cross(B - A, C - A)
    up = nr[:, 1] > 0.5 * np.linalg.norm(nr, axis=1)
    Au, Bu, Cu = A[up], B[up], C[up]
    d0 = (Bu[:, 2] - Cu[:, 2]) * (Au[:, 0] - Cu[:, 0]) + (Cu[:, 0] - Bu[:, 0]) * (Au[:, 2] - Cu[:, 2])
    ok = np.abs(d0) > 1e-9
    dd = np.where(ok, d0, 1.0)
    lo = np.minimum(np.minimum(Au, Bu), Cu)
    hi = np.maximum(np.maximum(Au, Bu), Cu)

    def floors(x, z):
        m = ok & (lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 2] <= z) & (hi[:, 2] >= z)
        if not m.any():
            return np.zeros(0)
        l1 = ((Bu[m, 2] - Cu[m, 2]) * (x - Cu[m, 0]) + (Cu[m, 0] - Bu[m, 0]) * (z - Cu[m, 2])) / dd[m]
        l2 = ((Cu[m, 2] - Au[m, 2]) * (x - Cu[m, 0]) + (Au[m, 0] - Cu[m, 0]) * (z - Cu[m, 2])) / dd[m]
        l3 = 1 - l1 - l2
        k = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        return (l1 * Au[m, 1] + l2 * Bu[m, 1] + l3 * Cu[m, 1])[k]

    med = float(np.median([n["width"] for n in nodes]))
    gap, snapped = [], 0
    for i, nd in enumerate(nodes):
        p = np.asarray(nd["pos"], float)
        ys = floors(p[0], p[2])
        cand = ys[(ys <= p[1] + 3.0) & (ys > p[1] - 1.2 * med)]
        if len(cand):
            sh = float(cand.max() - p[1])
            if abs(sh) > 0.4:
                for key in ("pos", "e1", "e2"):
                    if key in nd:
                        a = np.asarray(nd[key], float).copy()
                        a[1] += sh
                        nd[key] = a
                snapped += 1
        else:
            gap.append(i)
    N = len(nodes)
    segs = set()
    for i in gap:
        segs.add(((i - 1) % N, i))
        segs.add((i, (i + 1) % N))
    nv, nt = [], []
    for a, b in sorted(segs):
        na, nb = nodes[a], nodes[b]
        def _lvl(nd_, key):
            e_ = np.asarray(nd_[key], float).copy()
            e_[1] = float(np.asarray(nd_["pos"], float)[1])          # the edge heights come from whatever road is nearby: keep the ribbon level with the node
            return e_
        q = [_lvl(na, "e1"), _lvl(na, "e2"), _lvl(nb, "e2"), _lvl(nb, "e1")]
        base = len(V) + len(nv)
        nv += q
        for tri in ((0, 1, 2), (0, 2, 3)):
            t_ = [base + k for k in tri]
            P_ = [nv[k - len(V)] for k in t_]
            if np.cross(P_[1] - P_[0], P_[2] - P_[0])[1] < 0:
                t_ = [t_[0], t_[2], t_[1]]
            nt.append(t_)
    log("racing line snapped to the collision floor at %d waypoints; %d waypoints had no collision under them (%s): invisible road ribbon added" % (snapped, len(gap), ",".join(map(str, gap))))
    if nv:
        V = np.concatenate([V, np.array(nv)])
        W = np.concatenate([W, np.array(nt, int)])
    return V, W


def logc_pc(donor_logc, nodes, log=print, back=0.0):
    """PC logic chunk of a from-scratch track: the donor's header / start / gates, the start position moved to our start line and ONLY the donor's item boxes
    (hash 5F13A00F), spread along the racing line.  All other donor objects (its traps, triggers, boost pads) are dropped."""
    b = bytearray(donor_logc)
    P0 = np.asarray(nodes[0]["pos"], float)
    F0 = np.asarray(nodes[0]["fwd"], float).copy()
    if back > 0:
        _L = nodes[-1]["dist"] + float(np.linalg.norm(np.asarray(nodes[0]["pos"]) - np.asarray(nodes[-1]["pos"])))
        P0, F0, _u, _w, _j = trakbuild._at_distance(nodes, _L, _L - back)
    F0[1] = 0
    F0 /= np.linalg.norm(F0) or 1
    struct.pack_into("<3f", b, 0x30, P0[0], P0[1] + 1.0, P0[2])
    struct.pack_into("<3f", b, 0x40, F0[0], 0.0, F0[2])
    start = struct.unpack_from("<I", b, 0xC + 4 * 3)[0]                  # section 3 = objects
    boxes = [bytes(b[o:o + 0x50]) for o in range(start, len(b) - 0x4F, 0x50) if struct.unpack_from("<I", b, o)[0] == 0x5F13A00F]
    n = len(nodes)
    out = bytearray(b[:start])
    for i, rec in enumerate(boxes):
        nd = nodes[int((i + 0.5) * n / len(boxes)) % n]
        r = bytearray(rec)
        p = np.asarray(nd["pos"], float) + np.asarray(nd["up"], float) * 1.5
        struct.pack_into("<3f", r, 0x30, *p)
        struct.pack_into("<4f", r, 0x40, 0.0, 0.0, 0.0, 1.0)
        out += r
    log("LOGC (PC): start moved, %d item boxes along the racing line, donor objects removed" % len(boxes))
    return bytes(out)


def _keep_ranges(pc):
    """.zig byte ranges still used by the model's primitives and textures (track / track_shadow textures: DDS header only)."""
    from . import sif as S
    keep = []
    for fo in pc.model.forests:
        for t in fo.trees:
            for g in S.tree_groups(t, True):
                for p in g[2]:
                    q = getattr(p, "pc_src", None)
                    if q:
                        keep.append((q["vo"], q["vo"] + q["stride"] * q["vc"]))
                        keep.append((q["io"], q["io"] + q["ic"] * 2))
        for tex in fo.textures.values():
            o = getattr(tex, "data_offset", None)
            if o is None:
                continue
            if fo.name in ("track.Forest", "track_shadow.Forest"):
                keep.append((o, o + 128))
                continue
            w, h = getattr(tex, "width", 0), getattr(tex, "height", 0)
            bpp = 4 if tex.fmt == 0x99 else (0.5 if tex.fmt == 0x86 else 1)
            n, lw, lh = 0, w, h
            for _ in range(max(1, getattr(tex, "mips", 1))):
                n += max(4, lw) * max(4, lh) * bpp if tex.fmt != 0x99 else lw * lh * 4
                lw, lh = max(1, lw // 2), max(1, lh // 2)
            keep.append((o, o + 128 + int(n * (6 if getattr(tex, "cube", False) else 1))))
    return keep


def make_pc_template(donor_zif, donor_zig, out_xz, log=print):
    """Slim PC track template from any PC track: every track / shadow mesh blanked, the donor's unused .zig data zeroed, PVD4 dropped, whole thing lzma-packed."""
    import lzma
    import os
    import tempfile
    from . import sifpcimport as PI
    tmp = tempfile.mkdtemp()
    nodes = []
    z, g = build_pc(donor_zif, donor_zig, nodes, os.path.join(tmp, "b.zif"), os.path.join(tmp, "b.zig"), os.path.join(tmp, "obj"), log=log, blank_only=True)
    pc = PI.PCFile(open(z, "rb").read(), open(g, "rb").read())
    keep = _keep_ranges(pc)
    G = pc.G
    new = bytearray(len(G))
    for a, b in keep:
        a, b = max(0, int(a)), min(len(G), int(b))
        new[a:b] = G[a:b]
    log(".zig %d bytes, %d kept" % (len(G), sum(1 for x in new if x)) if False else ".zig %d bytes, %d ranges kept" % (len(G), len(keep)))
    zif = open(z, "rb").read()
    zig = struct.pack("<I", len(new)) + bytes(new)
    blob = struct.pack("<I", len(zif)) + zif + zig
    open(out_xz, "wb").write(lzma.compress(blob, preset=9))
    log("template: %d bytes (%d .zif + %d .zig raw)" % (os.path.getsize(out_xz), len(zif), len(zig)))
    return out_xz


def bundled_pc_template():
    import lzma
    import os
    blob = lzma.decompress(open(os.path.join(os.path.dirname(__file__), "data", "pc_track_template.xz"), "rb").read())
    n = struct.unpack_from("<I", blob, 0)[0]
    return blob[4:4 + n], blob[4 + n:]


def _road_width_estimate(P, samples=300):
    """Typical road width of a ribbon of points P: the local minor-axis spread of a strip is width / sqrt(12); iterate the neighbourhood size."""
    from scipy.spatial import cKDTree
    XZ = np.asarray(P, float)[:, [0, 2]]
    tree = cKDTree(XZ)
    rng = np.random.default_rng(1)
    pick = rng.choice(len(XZ), min(samples, len(XZ)), replace=False)
    ws = []
    for i in pick:
        w = 200.0
        for _ in range(5):
            idx = tree.query_ball_point(XZ[i], 1.5 * w)
            if len(idx) < 8:
                break
            Q = XZ[idx] - XZ[idx].mean(0)
            ev = np.linalg.eigvalsh(Q.T @ Q / len(Q))
            w = float(np.sqrt(12 * max(ev[0], 1e-9)))
        else:
            ws.append(w)
    return float(np.median(ws)) if ws else 668.0


def mobile_to_pc(sif, sig, out_zif, out_zig, folder, scale_factor=1.0, flip=True, checkpoints=3, mountains=False, log=print, donor=None, compress=False, brightness=0.8, road_width=None, start_back=0.0):
    """Mobile track (.sif/.sig) -> PC track on the bundled PC template (or `donor`: (zif, zig) bytes).
    Visible model = the mobile meshes + textures (scaled so the road is about 35 units wide, times scale_factor); collision, start line / checkpoints / grid
    slots, item boxes and cameras are generated like in the Wii converter and the from-scratch builder."""
    import os
    import zlib
    from . import colibuild, trackedit, trakbuild, wiitrackdata as WD
    import numpy as np
    from . import mobiletrack as MT
    if donor is None:
        donor = bundled_pc_template()
    os.makedirs(folder, exist_ok=True)
    dz, dg = os.path.join(folder, "donor.zif"), os.path.join(folder, "donor.zig")
    open(dz, "wb").write(donor[0])
    open(dg, "wb").write(donor[1])
    scene, geom = WB.read_mobile(sif, sig, mountains, log, False, scenery=True)
    log("mobile track: %d meshes, %d primitives" % (len(scene), sum(len(p) for _, p in scene)))
    start_xz, link_tree, (lv, lt, lname) = (None, None, (None, None, None))
    w_est = _road_width_estimate(MT.road_points(geom, 40.0))
    if road_width:
        w_est = float(road_width)
    k_ = w_est / 668.0                                       # the step sizes were tuned on Sunshine Tour (road about 668 mobile units wide)
    log("%s road width %.0f mobile units" % ("given" if road_width else "estimated", w_est))
    r = WB.close_loop(scene, geom, False, log, k=k_, bridge=12, want_start=True)
    if r[0] is not None:
        start_xz, link_tree, (lv, lt, lname) = r
        if link_tree is not None:
            scene.append(link_tree)
            geom.append((lv, lt, "ASPHALT_link"))
    P = MT.road_points(geom, 40.0 * k_)
    coarse, _, _ = MT.walk_centreline(MT.road_points(geom, 150.0 * k_), start=start_xz, ds=300.0 * k_, reverse=False, log=log, bridge=12)
    c0, e0, _ = MT.refine(P, coarse, 400.0 * k_)
    wm = float(np.median([np.linalg.norm(e[0] - e[1]) for e in e0]))
    if wm > 1.3 * w_est:                                     # the edge measurement picked up neighbouring roads / plazas
        log("measured road width %.0f is far above the estimate %.0f: using the estimate" % (wm, w_est))
        wm = w_est
    scale = 35.0 / wm * scale_factor
    log("road width %.0f mobile units -> scale %.4f (default %.4f x %.4f)" % (wm, scale, 35.0 / wm, scale_factor))
    centres, edges, length = MT.refine(P, coarse, 19.4 / scale)
    centres = [c * scale for c in centres]
    edges = [(a * scale, b * scale) for a, b in edges]
    sgeom = [(Pg * scale, T, n) for Pg, T, n in geom]
    pts = MT.road_points(sgeom, 8.0)

    def _cen(rx):
        return [(Pg[T].mean(1).mean(0)) for Pg, T, n in sgeom if re.search(rx, n or "", re.I) and len(T)]
    st = _cen(r"^SDA_START") or _cen(r"^Startline_ground$") or _cen(r"grid") or _cen(r"start")
    start = np.mean(st, axis=0)[[0, 2]] if st else None
    nodes = MT.build_nodes(centres, edges, pts, start)
    if flip:
        nodes = WB.flip_direction(nodes)
    sscene = [(name, [(Pp * scale, T, N, UV, m) for Pp, T, N, UV, m in prims if not re.search(r"shdes|shadow", getattr(m, "name", "") or "", re.I)]) for name, prims in scene]
    return finish_pc(nodes, sgeom, sscene, donor, dz, dg, folder, out_zif, out_zig, checkpoints, compress, brightness, start_back, log)


def _floor_points(geom):
    """Vertices and centroids of the upward-facing triangles of [(P, T, ...)]: a point cloud of drivable floor."""
    if not geom:
        return None
    out = []
    for g in geom:
        P, T = np.asarray(g[0], float), np.asarray(g[1], int).reshape(-1, 3)
        if not len(T):
            continue
        n = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
        n = n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        up = T[n[:, 1] > 0.6]
        out.append(P[up].mean(1))
        out.append(P[np.unique(up)])
    return np.vstack(out) if out else None


def _clear_corridor(nodes, V, W, log=print):
    """Drop the non-floor collision triangles that hang inside the drivable corridor above the road (animated creatures, gates, props the original
    moves or breaks, decoration the racing line passes through): they would block the road."""
    from scipy.spatial import cKDTree
    P = np.array([np.asarray(n["pos"], float) for n in nodes])
    Fw = np.array([np.asarray(n["fwd"], float) for n in nodes])
    Wd = np.array([float(n["width"]) for n in nodes])
    A, B, C = (V[W[:, i]].astype(np.float64) for i in range(3))
    nrm = np.cross(B - A, C - A)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
    cen = (A + B + C) / 3
    kd = cKDTree(P[:, [0, 2]])
    # sample every triangle (corners, edge midpoints, centroid and an interior grid for big ones): a large cliff / gate face crossing the road has its centroid far away
    ws = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3)]
    g = 6
    ws += [(i / g, j / g, 1 - i / g - j / g) for i in range(1, g) for j in range(1, g - i)]
    bad = np.zeros(len(W), bool)
    for wa, wb, wc in ws:
        pt = A * wa + B * wb + C * wc
        d, k = kd.query(pt[:, [0, 2]])
        f = Fw[k].copy()
        f[:, 1] = 0
        f /= np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-9)
        lat = np.stack([-f[:, 2], np.zeros(len(f)), f[:, 0]], 1)
        r = pt - P[k]
        bad |= (np.abs((r * lat).sum(1)) < 0.45 * Wd[k]) & (np.abs((r * f).sum(1)) < 12) & (r[:, 1] > 0.7) & (r[:, 1] < 10)
    bad &= nrm[:, 1] < 0.7                                # below the PC road/wall split (0.7): steep rock faces count as walls
    log("collision: %d triangles hanging inside the road corridor removed" % int(bad.sum()))
    return W[~bad]


def road_walls(nodes, height=16.0, depth=6.0, margin=1.5, dy=7.0, floor=None):
    """Invisible walls along both road edges (vertical quads facing the road), skipped where another part of the lap passes over / under the wall segment."""
    N = len(nodes)
    P = np.array([np.asarray(n["pos"], float) for n in nodes])
    from scipy.spatial import cKDTree
    kd = cKDTree(P[:, [0, 2]])
    V, T = [], []
    fkd = fy = None
    if floor is not None and len(floor):
        fkd = cKDTree(floor[:, [0, 2]])
        fy = floor[:, 1]
    for side in (+1.0, -1.0):
        pts = []
        for n in nodes:
            f = np.asarray(n["fwd"], float)
            u = np.asarray(n["up"], float)
            lat = np.cross(f, u)
            lat = lat / max(np.linalg.norm(lat), 1e-9)
            pts.append(np.asarray(n["pos"], float) + side * lat * (float(n["width"]) / 2 + margin))
        for i in range(N):
            a, b = pts[i], pts[(i + 1) % N]
            m = (a + b) / 2
            rad = float(nodes[i]["width"]) * 0.8 + 20.0
            skip = False
            for j in kd.query_ball_point(m[[0, 2]], rad):
                dj = min((j - i) % N, (i - j) % N)
                if dj > 12 and abs(P[j, 1] - m[1]) > dy:
                    skip = True
                    break
            if skip:
                continue
            if fkd is not None:                              # drivable floor just outside the edge (a shortcut, a side path): no wall there
                lat_o = (a - P[i])
                lat_o[1] = 0
                lat_o = lat_o / max(np.linalg.norm(lat_o), 1e-9)
                open_side = False
                for dd in (3.5, 7.0, 11.0):
                    q0 = m + lat_o * dd
                    if any(abs(fy[j] - m[1]) < 4.0 for j in fkd.query_ball_point(q0[[0, 2]], 3.5)):
                        open_side = True
                        break
                if open_side:
                    continue
            q = [a + [0, -depth, 0], b + [0, -depth, 0], b + [0, height, 0], a + [0, height, 0]]
            k = len(V)
            V.extend(q)
            inward = (P[i] + P[(i + 1) % N]) / 2 - m
            inward[1] = 0
            for tri in ((0, 1, 2), (0, 2, 3)):
                t = [k + j for j in tri]
                nrm = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
                if nrm @ inward < 0:
                    t = [t[0], t[2], t[1]]
                T.append(t)
    return np.array(V, float).reshape(-1, 3), np.array(T, int).reshape(-1, 3)


def finish_pc(nodes, sgeom, sscene, donor, dz, dg, folder, out_zif, out_zig, checkpoints=3, compress=False, brightness=0.8, start_back=0.0, log=print, solid=None, skip=None, walls="floor", floor_geom=None):
    """Second half of mobile_to_pc: collision from the (scaled) solid geometry near the racing line, the visible model `sscene` on the PC template, lap data, logic."""
    import os
    import zlib
    from . import colibuild, trackedit, trakbuild, wiitrackdata as WD
    from . import mobiletrack as MT
    sv, stt = MT.solid_geometry(sgeom, [n["pos"] for n in nodes], float(np.median([n["width"] for n in nodes])), solid, skip)
    V, W, _ = colibuild.weld(sv, stt)
    V, W = _snap_and_fill(nodes, V, W, log)
    if walls == "road":
        W = _clear_corridor(nodes, V, W, log)
    log("racing line: %d waypoints, collision %d triangles" % (len(nodes), len(W)))
    if os.environ.get("SASR_DEBUG_COLL"):
        np.savez(os.environ["SASR_DEBUG_COLL"], V=V, W=W, P=np.array([n["pos"] for n in nodes], float), F=np.array([n["fwd"] for n in nodes], float), WD=np.array([n["width"] for n in nodes], float))
    from . import sifpcimport as _PI
    _PI.TRACK_REF = True
    global TEX_GAIN
    TEX_GAIN = float(brightness)
    try:
        z, g = build_pc(dz, dg, WB.travel_nodes(nodes), os.path.join(folder, "m.zif"), os.path.join(folder, "m.zig"), os.path.join(folder, "obj"), log=log, scene_override=sscene)
    finally:
        _PI.TRACK_REF = False
        TEX_GAIN = 1.0
    b = open(z, "rb").read()
    # collision + lap data + logic
    old_coli = colibuild.parse(colibuild.find_coli(b))
    road_h, wall_h = colibuild.default_surfaces(old_coli)
    A_, B_, C_ = (V[W[:, i]].astype(np.float64) for i in range(3))
    nrm = np.cross(B_ - A_, C_ - A_)
    up = nrm[:, 1] > 0.7 * np.linalg.norm(nrm, axis=1)
    # only the floor that is part of the road (near a waypoint and at its height) gets walls and widens the racing line: roofs, canopies and
    # stage tops are up-facing too, and the 110-unit-tall invisible walls hung from their edges cut straight across the road below
    NP = np.array([n_["pos"] for n_ in nodes], float)
    NW = np.array([float(n_["width"]) for n_ in nodes])
    cen = (A_ + B_ + C_) / 3
    from scipy.spatial import cKDTree
    dmin, k_ = cKDTree(NP[:, [0, 2]]).query(cen[:, [0, 2]])
    near = dmin <= 1.5 * NW[k_] + 30.0
    upr = nrm[:, 1] > 0.4 * np.linalg.norm(nrm, axis=1)        # steep ramps (up to ~65 degrees) join the road floor too, or walls would be hung across their ends
    seed = upr & near & (np.abs(cen[:, 1] - NP[k_, 1]) < 6.0)
    # grow the seed over the up-facing triangles that share vertices with it (the rest of the same floor), so no artificial boundaries appear
    if walls == "road":
        # the racing line already holds the road edges (Transformed navigation): no floor fitting, low invisible walls along both edges,
        # left out where another stretch of the road crosses over / under them (bridges of a figure-8)
        hs = np.where(up, road_h, wall_h)
        bv, bt = road_walls(nodes, floor=_floor_points(floor_geom))
    else:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        ui = np.where(upr)[0]
        vid = W[ui]
        nv_ = len(V)
        rows = np.repeat(np.arange(len(ui)), 3)
        inc = coo_matrix((np.ones(len(rows)), (rows, vid.ravel())), shape=(len(ui), nv_)).tocsr()
        adj = (inc @ inc.T).tocsr()
        _, comp = connected_components(adj, directed=False)
        good = np.unique(comp[seed[ui]])
        drive = np.zeros(len(W), bool)
        drive[ui] = np.isin(comp, good)
        log("road floor for the walls: %d of %d up-facing triangles (the rest are roofs / stage tops / far away)" % (drive.sum(), up.sum()))
        WB.fit_nodes_to_floor(nodes, V, W, drive, log)
        hs = np.where(up, road_h, wall_h)
        bv, bt = WB.edge_barriers(V, W, drive, nodes=nodes)
    W2 = np.concatenate([W, bt + len(V)])
    V2 = np.concatenate([np.asarray(V, float), bv])
    hs = np.concatenate([hs, np.full(len(bt), wall_h)])
    log("barriers: %d invisible wall triangles" % len(bt))
    tn = WB.travel_nodes(nodes)
    _extra = float(start_back) * float(np.median([n_["width"] for n_ in nodes]))     # the grid goes this far behind the start line; the lap trigger stays on the finish line
    old = trakbuild.EN, colibuild.EN
    trakbuild.EN = colibuild.EN = "<"
    try:
        coli = colibuild.build(V2, W2, hashes=hs)
        trak = trakbuild.build_trak(tn, checkpoints=checkpoints, objects=trakbuild.wii_objects(tn, grid_extra=_extra), travel_fwd=True)
    finally:
        trakbuild.EN, colibuild.EN = old
    WD.EN = "<"
    donor_logc = WD._body(donor[0], WD._chain(donor[0]), b"LOGC")
    logc = logc_pc(donor_logc, tn, log=log, back=_extra)
    b = trackedit.replace_chunk(b, b"TRAK", trak)
    b = trackedit.replace_chunk(b, b"COLI", coli)
    b = trackedit.replace_chunk(b, b"LOGC", logc, size2=len(logc))
    if compress:
        b, gz = zlib.compress(b, 9), zlib.compress(open(g, "rb").read(), 9)
    else:
        gz = open(g, "rb").read()
    open(out_zif, "wb").write(b)
    open(out_zig, "wb").write(gz)
    log("wrote %s / %s" % (out_zif, out_zig))
    return nodes
