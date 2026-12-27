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

SKIP_NAMES = re.compile(r"(sky|cloud|water|glass|banner|foliage|leaf|wisp|decal|shadow|fx_|_fx|particle)", re.I)
CUTOUT = re.compile(r"(fence|grate|grille|chain|wire|mesh|net_|leaf|foliage|tree|bush|flag|banner)", re.I)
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
        nm = spc._name(cpu, o, size).split("|")[-1].split(":")[-1].replace(".model", "") or "model_%x" % o
        ms = spc.model_meshes(cpu, gpu, o, size, al)
        if not ms:
            continue
        V = np.concatenate([m["P"] for m in ms])
        ext = V.max(0) - V.min(0)
        near = float((kd.query(V[::max(1, len(V) // 4000)])[0] < 25).mean())
        far = float(np.linalg.norm(V.mean(0)[[0, 2]]))
        if models is not None:
            ok = ("%x" % o) in models or nm in models
        else:
            ok = not SKIP_MODELS.search(nm) and (max(ext[0], ext[2]) >= 100 or far >= 60) and near >= 0.3
        log("  %-44s %6d verts  %s  near road %.0f%%  -> %s" % (nm[:44], len(V), (ext.round(0)).tolist(), near * 100, "USED" if ok else "skipped"))
        if not ok:
            n_out += 1
            continue
        n_in += 1
        prims = []
        for m in ms:
            h = m["mat"]
            th, tname = mat_tex.get(h, (None, None))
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
            prims.append((m["P"], m["T"], N, UV, sm))
            if not SKIP_NAMES.search(sm.name):
                geom.append((m["P"], m["T"], sm.name))
        base = re.sub(r"[^A-Za-z0-9_]", "_", nm)[:30] or "model"
        name = base
        while name in used:
            name = "%s_%d" % (base, len(used))
        used.add(name)
        scene.append((name, prims))
    if not scene:
        raise SpcTrackError("no track model found in the .spc")
    log("%d models used (%d skipped), %d materials" % (n_in, n_out, len(smats)))
    return scene, geom


def limit_collision(geom, C, max_tris=50000, log=print):
    """The PC collision file indexes triangles and vertices with 16 bits: keep the triangles nearest the racing line (horizontal radius r, height window h,
    both in Transformed units) with the widest window that fits, and drop the vertices nothing uses."""
    from scipy.spatial import cKDTree
    kd = cKDTree(C[:, [0, 2]])
    parts = []
    for P, T, n in geom:
        cen = P[T].mean(1)
        d, i = kd.query(cen[:, [0, 2]])
        parts.append((P, T, n, d, np.abs(cen[:, 1] - C[i, 1])))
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
    scene, geom = read_scene(cpu, gpu, C, models, max_tex, log)
    sgeom = [(P * scale, T, n) for P, T, n in limit_collision(geom, C, log=log)]
    sscene = [(name, [(P * scale, T, N, UV, m) for P, T, N, UV, m in prims]) for name, prims in scene]
    donor = TS.bundled_pc_template()
    dz, dg = os.path.join(folder, "donor.zif"), os.path.join(folder, "donor.zig")
    open(dz, "wb").write(donor[0])
    open(dg, "wb").write(donor[1])
    TS.finish_pc(nodes, sgeom, sscene, donor, dz, dg, folder, out_zif, out_zig, checkpoints, compress, brightness, start_back, log,
                 solid=re.compile("."), skip=SKIP_NAMES, walls="road")
    return nodes
