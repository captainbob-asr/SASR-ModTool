"""Transformed (PC) track .cpu.spc / .gpu.spc / .navpc  ->  PC (original game) track .zif / .zig.

  * visible model: the big world-space level models of the .spc (props that sit at the origin are skipped), one PC material per diffuse texture
    (DXT -> RGBA -> the track template's materials, like the mobile converter), scaled so the road is about 35 units wide
  * racing line / lap data: the car-only racing line of the .navpc (waypoints and road edges), resampled every 19.4 units
  * collision, start grid, checkpoints, item boxes, cameras: generated from the racing line and the geometry next to it, exactly like mobile-to-pc-scratch
Transformed tracks branch for the three vehicle types (car / boat / plane); only the car lap is used.  Untested in game.
"""
import io
import os
import re

import numpy as np

from . import mobiletrack as MT
from . import spc, trackscratch as TS, transnav
from . import wiitrackbuild as WB

SKIP_NAMES = re.compile(r"(facecamera|sky|cloud|water|glass|banner|foliage|leaf|wisp|decal|shadow|fx_|_fx|particle)", re.I)
CUTOUT = re.compile(r"(fence|grate|grille|chain|wire|mesh|net_|leaf|foliage|tree|bush|flag|banner)", re.I)
# effect / destruction models only appear (animated) when the game triggers them: drawn at rest they float around the track
SKIP_INST_MAT = None                      # regex: instanced copies whose texture name matches are left out (test switch)
INST_RADIUS = 250.0                       # instanced scenery farther than this from every drivable route is left out
SKIP_FULL = re.compile(r"shelcoof", re.I)
# the scaffold bridge file holds the real (world space) deck AND its destruction pieces in local space piled at the origin: keep only the former
WORLD_ONLY = re.compile(r"(destructionpiece|scaffoldbridge)", re.I)
SKIP_MODELS = re.compile(r"(sky|bluedragon|goleg|basewing|boostpad|pickup|medal|hoverboard|ristar|outerglass|waterfall|wisp|chevron|transformgate|centipede)", re.I)


class SpcTrackError(Exception):
    pass


def car_line(nav, line=None):
    """The racing line used for the lap: `line` (index) or the first looping line whose waypoints are all car-only."""
    W = nav["waypoints"]
    if line is not None:
        return nav["lines"][line]
    for r in nav["lines"]:
        ws = [s["link"]["fr"] for s in r["segs"] if s["link"]]
        if r["looping"] and ws and all((W[i]["perm"] & 0x38) == 0x10 for i in ws if i is not None):
            return r
    for r in nav["lines"]:
        if r["looping"] and r["perm"] & 0x10:
            return r
    raise SpcTrackError("no car racing line in the navigation file")


def lap_points(nav, line=None):
    """-> centres (n,3), left edges, right edges, widths, in driving order starting at the start line."""
    r = car_line(nav, line)
    W = nav["waypoints"]
    C, L, R = [], [], []
    for s in r["segs"]:
        lk = s["link"]
        if lk is None or lk["fr"] is None:
            raise SpcTrackError("racing line segment without a link")
        C.append(W[lk["fr"]]["pos"])
        L.append(lk["left"])
        R.append(lk["right"])
    return np.array(C), np.array(L), np.array(R)


def resample(C, L, R, step):
    """Closed polyline resampled every `step` units (arc length of the centre line)."""
    n = len(C)
    seg = np.linalg.norm(np.roll(C, -1, axis=0) - C, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = s[-1]
    k = max(8, int(round(total / step)))
    q = np.arange(k) * total / k

    def cl(A):
        A2 = np.vstack([A, A[:1]])
        return np.stack([np.interp(q, s, A2[:, i]) for i in range(3)], axis=1)
    return cl(C), cl(L), cl(R), total


def _decode(dds, max_tex, alpha):
    from PIL import Image
    try:
        im = Image.open(io.BytesIO(dds))
        im.load()
        im = im.convert("RGBA")
    except Exception:
        im = Image.new("RGBA", (8, 8), (150, 150, 150, 255))
    if max(im.size) > max_tex:
        k = max_tex / max(im.size)
        im = im.resize((max(4, int(im.size[0] * k)), max(4, int(im.size[1] * k))), Image.LANCZOS)
    a = np.array(im, np.uint8)
    if not alpha:
        a[..., 3] = 255
    return np.ascontiguousarray(a)


def _split_prim(P, T, N, UV, sm, max_v=25000):
    """The PC format indexes a primitive's vertices with 16 bits: split big primitives into spatial chunks."""
    if len(P) <= max_v:
        return [(P, T, N, UV, sm)]
    cen = P[T].mean(1)
    order = np.argsort(cen[:, 0] + 1e-3 * cen[:, 2])
    out, cur = [], []
    used = set()

    def flush():
        if not cur:
            return
        Tk = T[np.array(cur)]
        u, inv = np.unique(Tk, return_inverse=True)
        out.append((P[u], inv.reshape(-1, 3), N[u], UV[u], sm))
    for t in order:
        tri = T[t]
        new = [v for v in tri if v not in used]
        if len(used) + len(new) > max_v:
            flush()
            cur, used = [], set()
        cur.append(t)
        used.update(int(v) for v in tri)
    flush()
    return out


def read_scene(cpu, gpu, nav_pts, models=None, max_tex=512, log=print):
    """-> (scene, geom): scene = [(tree name, [(P, T, N, UV, SMat)])], geom = [(P, T, material name)] for the collision (world units)."""
    al = spc._allocs(cpu)
    mat_tex = spc.material_textures(cpu)
    dds = {t["hash"]: (t["name"], t["dds"]) for t in spc.textures(cpu, gpu)}
    from scipy.spatial import cKDTree
    kd = cKDTree(nav_pts)
    smats, scene, geom = {}, [], []
    used = set()
    n_in = n_out = 0
    for o, tag, size in spc.records(cpu):
        if tag != spc.TAG_MODEL:
            continue
        full = spc._name(cpu, o, size)
        entity = "se_entity" in full
        nm = full.split("|")[-1].split(":")[-1].replace(".model", "") or "model_%x" % o
        ms = spc.model_meshes(cpu, gpu, o, size, al)
        if ms:
            inst = spc.model_instances(cpu[o:o + size])
            exp = []
            for m in ms:
                I = inst.get(m["seg"])
                if not I:
                    # stored in place: small pieces sitting at the origin are prefabs placed by the scene graph (flags, destruction pieces) that I can't place
                    if not (float((m["P"].max(0) - m["P"].min(0)).max()) < 60 and float(np.linalg.norm(m["P"].mean(0))) < 20):
                        exp.append(m)
                    continue
                c0 = m["P"].mean(0)
                bc = (m["P"].max(0) + m["P"].min(0)) / 2
                # prefabs modelled away from the origin are positioned around their bounding box centre (measured: the instance translations then land on the track, applying the matrix to the stored positions does not)
                piv = bc if float(np.linalg.norm(bc)) >= 30 else np.zeros(3)
                T0 = np.asarray(m["T"]).reshape(-1, 3)
                for M in I:                      # one copy per instance (row vector matrices), only those near a drivable route
                    R = M[:3, :3]
                    if not np.isfinite(M).all() or abs(np.linalg.det(R)) < 1e-9:
                        continue
                    dist = float(kd.query(((c0 - piv) @ R + M[3, :3])[None])[0][0])
                    if dist > INST_RADIUS:
                        continue
                    sc = float(np.cbrt(abs(np.linalg.det(R))))
                    N = None if m["N"] is None else (m["N"] @ R) / max(sc, 1e-9)
                    N = None if N is None else N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
                    exp.append(dict(m, P=(m["P"] - piv) @ R + M[3, :3], N=N, T=T0 if np.linalg.det(R) > 0 else T0[:, [0, 2, 1]], inst=True, far=dist > 60))
            ms = exp
        if not ms:
            continue
        V = np.concatenate([m["P"] for m in ms])
        ext = V.max(0) - V.min(0)
        near = float((kd.query(V[::max(1, len(V) // 4000)])[0] < 25).mean())
        far = float(np.linalg.norm(V.mean(0)[[0, 2]]))
        if models is not None:
            ok = ("%x" % o) in models or nm in models
        else:
            ok = not SKIP_MODELS.search(nm) and not SKIP_FULL.search(full) and (max(ext[0], ext[2]) >= 100 or far >= 60) and near >= 0.12
        log("  %-44s %6d verts  %s  near road %.0f%%  -> %s" % (nm[:44], len(V), (ext.round(0)).tolist(), near * 100, "USED" if ok else "skipped"))
        if not ok:
            n_out += 1
            continue
        n_in += 1
        prims = []
        for m in ms:
            h = m["mat"]
            th, tname = mat_tex.get(h, (None, None))
            if SKIP_INST_MAT is not None and m.get("inst") and SKIP_INST_MAT.search(tname or ""):
                continue
            key = th if th is not None else "grey"
            if key not in smats:
                if th is not None and th in dds:
                    alpha = bool(CUTOUT.search(tname or ""))
                    img = _decode(dds[th][1], max_tex, alpha)
                else:
                    img = np.full((8, 8, 4), 170, np.uint8)
                    img[..., 3] = 255
                nm_ = re.sub(r"[^A-Za-z0-9_]", "_", tname or "grey")
                smats[key] = WB.SMat(nm_, WB.STex(-100 - len(smats), nm_ + ".tga", img))
            sm = smats[key]
            UV = m["UV"] if m["UV"] is not None else np.zeros((len(m["P"]), 2))
            N = m["N"] if m["N"] is not None else np.tile([0.0, 1.0, 0.0], (len(m["P"]), 1))
            prims.extend(_split_prim(m["P"], np.asarray(m["T"]).reshape(-1, 3), N, UV, sm))
            if not SKIP_NAMES.search(sm.name):
                Tg = np.asarray(m["T"]).reshape(-1, 3)
                if entity or m.get("inst"):     # entity props / instanced scenery (wrecks, fences) have their own collision proxies in the game: only their walkable floor is solid here, their hulls / sails would block the road
                    fn = np.cross(m["P"][Tg[:, 1]] - m["P"][Tg[:, 0]], m["P"][Tg[:, 2]] - m["P"][Tg[:, 0]])
                    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
                    Tg = Tg[np.abs(fn[:, 1]) > 0.5]
                if len(Tg) and not m.get("far") and near >= 0.3:      # far copies are scenery only
                    geom.append((m["P"], Tg, sm.name))
        base = re.sub(r"[^A-Za-z0-9_]", "_", nm)[:30] or "model"
        name = base
        while name in used:
            name = "%s_%d" % (base, len(used))
        used.add(name)
        # primitives sharing a material are merged per tree later, so keep each tree's total per material under the 16-bit limit
        trees = []
        for pr in prims:
            for tr in trees:
                if tr[1].get(id(pr[4]), 0) + len(pr[0]) <= 30000:
                    break
            else:
                tr = ([], {})
                trees.append(tr)
            tr[0].append(pr)
            tr[1][id(pr[4])] = tr[1].get(id(pr[4]), 0) + len(pr[0])
        for k, tr in enumerate(trees):
            nm2 = name if k == 0 else "%s_p%d" % (name[:26], k)
            used.add(nm2)
            scene.append((nm2, tr[0]))
    if not scene:
        raise SpcTrackError("no track model found in the .spc")
    log("%d models used (%d skipped), %d materials" % (n_in, n_out, len(smats)))
    return scene, geom


def drivable_points(nav):
    """Every point of every route a car can drive (shortcuts included): waypoints and link samples with the car permission bit."""
    W = nav["waypoints"]
    pts = []
    for w in W:
        if not w["perm"] & 0x10:
            continue
        pts.append(np.asarray(w["pos"], float))
        for lk in w["to"]:
            if lk["to"] is None or not W[lk["to"]]["perm"] & 0x10:
                continue
            a, b = np.asarray(w["pos"], float), np.asarray(W[lk["to"]]["pos"], float)
            n = max(1, int(np.linalg.norm(b - a) / 6.0))
            pts += [a + (b - a) * k / n for k in range(1, n)]
    return np.array(pts)


def limit_collision(geom, C, max_tris=50000, log=print):
    """The PC collision file indexes triangles and vertices with 16 bits: keep the triangles nearest the racing line (horizontal radius r, height window h,
    both in Transformed units) with the widest window that fits, and drop the vertices nothing uses."""
    from scipy.spatial import cKDTree
    kd = cKDTree(C[:, [0, 2]])
    parts = []
    g = 5
    ws = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (.5, .5, 0), (0, .5, .5), (.5, 0, .5), (1 / 3, 1 / 3, 1 / 3)] + [(i / g, j / g, 1 - i / g - j / g) for i in range(1, g) for j in range(1, g - i)]
    for P, T, n in geom:
        # a triangle counts by its NEAREST sample: big road / bridge faces have their centre far from the racing line
        dmin = np.full(len(T), 1e9)
        dymin = np.full(len(T), 1e9)
        for wa, wb, wc in ws:
            pt = P[T[:, 0]] * wa + P[T[:, 1]] * wb + P[T[:, 2]] * wc
            d, i = kd.query(pt[:, [0, 2]])
            dy = np.abs(pt[:, 1] - C[i, 1])
            better = (d < dmin) & (dy < 40)
            dmin = np.where(better, d, dmin)
            dymin = np.where(better, dy, dymin)
        parts.append((P, T, n, dmin, dymin))
    for r, h in ((32, 25), (25, 25), (20, 25), (20, 12), (15, 12), (12, 10), (10, 8), (8, 6)):
        cnt = sum(int(((d < r) & (dy < h)).sum()) for _P, _T, _n, d, dy in parts)
        if cnt <= max_tris:
            break
    out = []
    for P, T, n, d, dy in parts:
        k = (d < r) & (dy < h)
        if not k.any():
            continue
        Tk = T[k]
        u, inv = np.unique(Tk, return_inverse=True)
        out.append((P[u], inv.reshape(-1, 3), n))
    log("collision: kept triangles within %d units (height %d) of the racing line: %d" % (r, h, cnt))
    return out


def convert(cpu_path, gpu_path, nav_path, out_zif, out_zig, folder, scale_factor=1.0, line=None, models=None, checkpoints=3, max_tex=512,
            brightness=0.8, start_back=0.0, compress=False, reverse=False, log=print):
    os.makedirs(folder, exist_ok=True)
    cpu, gpu = open(cpu_path, "rb").read(), open(gpu_path, "rb").read()
    nav = transnav.parse(open(nav_path, "rb").read())
    C, L, R = lap_points(nav, line)
    if reverse:
        C, L, R = C[::-1], R[::-1], L[::-1]
    width = float(np.median(np.linalg.norm(L - R, axis=1)))
    scale = 35.0 / width * scale_factor
    log("racing line: %d waypoints, road width %.1f Transformed units -> scale %.4f" % (len(C), width, scale))
    c, l, r, total = resample(C * scale, L * scale, R * scale, 19.4)
    log("lap length %.0f units, %d nodes" % (total, len(c)))
    nodes = MT.build_nodes(list(c), list(zip(l, r)), None, None, clip=(0.6, 1.6))
    scene, geom = read_scene(cpu, gpu, np.vstack([C, drivable_points(nav)]), models, max_tex, log)
    sgeom = [(P * scale, T, n) for P, T, n in limit_collision(geom, np.vstack([C, drivable_points(nav)]), log=log)]
    sscene = [(name, [(P * scale, T, N, UV, m) for P, T, N, UV, m in prims]) for name, prims in scene]
    donor = TS.bundled_pc_template()
    dz, dg = os.path.join(folder, "donor.zif"), os.path.join(folder, "donor.zig")
    open(dz, "wb").write(donor[0])
    open(dg, "wb").write(donor[1])
    TS.finish_pc(nodes, sgeom, sscene, donor, dz, dg, folder, out_zif, out_zig, checkpoints, compress, brightness, start_back, log,
                 solid=re.compile("."), skip=SKIP_NAMES, walls="road", floor_geom=[(P * scale, T, n) for P, T, n in geom])
    return nodes
