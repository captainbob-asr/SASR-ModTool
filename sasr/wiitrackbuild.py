"""Mobile track (.sif/.sig) -> Wii track (.sif/.sig), with generated collision, lap data and cameras.   (experimental)

Geometry and textures come from the mobile track; everything that has no mobile counterpart comes from a donor Wii track (e.g. CasinoPark_Hard):
record templates (trees, meshes, primitives, materials, textures), the other forests (item boxes, environment map, vehicle lights, cameras) and the
chunk wrappers.  The donor's own track trees are dropped and their space is reused (see ps3track.Conv).

  TRAK  waypoints / racing line / start line + checkpoints, generated from the road geometry (the PC generator, written big endian)
  COLI  collision generated from the solid-looking triangles near the road (the PC generator, written big endian)
  LOGC  empty logic chunk (no item boxes, boost pads or triggers)
  FORE  'track.Forest' rebuilt from the mobile meshes; cameras.Forest keeps the donor's records, with the ReplayCam / ReplayCamRadius / ScenicCam
        transforms re-placed along the new racing line.  The donor's camera animation (CameraAnim, 300 frames) can be kept or switched off.
"""
import re
import struct
import zlib
from types import SimpleNamespace

import numpy as np

from . import colibuild, trakbuild
from . import mobiletrack as MT
from . import ps3track
from . import sif as S
from . import sifpc, sifpcimport as PI

BE = ps3track.BE
TARGET_WIDTH = 41.8                      # road width in Wii units (was 38; +10% on request; CasinoPark_Hard: ~40)


# ------------------------------------------------------------------------------------------------------------------ source scene
class STex:
    def __init__(self, ident, name, rgba):
        self.offset, self.name, self.rgba = ident, name, rgba
        self.height, self.width = rgba.shape[:2]


class SMat:
    def __init__(self, name, tex=None):
        self.name = name
        self.textures = [(0x020000, tex)] if tex is not None else []


class SPrim:
    def __init__(self, positions, indices, normals, uvs, material):
        self.positions, self.indices, self.normals, self.uvs, self.material = positions, indices, normals, uvs, material


class SMesh:
    def __init__(self, ident, name, prims):
        self.offset, self.name, self.primitives = ident, name, prims


class SBranch:
    def __init__(self, name, mesh, h):
        self.parent = self.child = self.sibling = -1
        self.flags, self.hash, self.name, self.meshes = 8, h, name, [mesh]


class STree:
    def __init__(self, branch):
        self.branches, self.hash, self.offset = [branch], branch.hash, 0


def _qmat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def read_mobile(sif, sig, mountains=False, log=print, road_only=False, scenery=False):
    """-> (trees, geom) with positions in mobile units (world space).  geom = [(P, tris, material name)] for the road detection."""
    sif, sig = S.unwrap_comp(sif), S.unwrap_comp(sig)
    mob = PI.PCFile(sif, sig)
    model = mob.model
    fo = next((f for f in model.forests if f.name == "track.Forest"), model.forests[0])
    texs, mats, trees, geom = {}, {}, [], []
    used = set()

    def tex(t):
        if t.offset not in texs:
            img = sifpc.decode_texture(model, t)
            texs[t.offset] = None if img is None else STex(t.offset, t.name, np.ascontiguousarray(img[..., :4]))
        return texs[t.offset]

    def mat(m):
        key = m.offset if m else 0
        if key not in mats:
            t = next((tx for fl, tx in m.textures if "*" not in tx.name), None) if m else None
            st = tex(t) if t is not None else None
            if st is None:                                       # untextured material: a plain white texture (the donor has no untextured template)
                st = texs.setdefault("white", STex(-1, "white.tga", np.full((8, 8, 4), 255, np.uint8)))
            mats[key] = SMat(m.name if m and m.name else "mat", st)
        return mats[key]

    for ti, t in enumerate(fo.trees):
        is_scen = False
        if ti > 0 and not mountains:
            has_road = any(MT.ROAD.match(getattr(getattr(p.material, "name", None), "__str__", lambda: "")() if False else (p.material.name if p.material else "") or "")
                           for b in t.branches for me in b.meshes for p in me.primitives)
            if not has_road and not scenery:
                log("skipping tree %d (%d branches, distant scenery; use --mountains to keep it)" % (ti, len(t.branches)))
                continue
            is_scen = not has_road
            if has_road:
                log("tree %d holds part of the road (%d branches): kept" % (ti, len(t.branches)))
            else:
                log("tree %d (%d branches) is scenery (sky / mountains / ground / distant houses): drawn, not used for the road or collision" % (ti, len(t.branches)))
        W = {}

        def world(i):
            if i in W:
                return W[i]
            b = t.branches[i]
            R = _qmat(b.rotation) * np.asarray(b.scale[:3])
            M = np.eye(4)
            M[:3, :3] = R
            M[:3, 3] = b.translation[:3]
            if b.parent >= 0:
                M = world(b.parent) @ M
            W[i] = M
            return M

        for bi, b in enumerate(t.branches):
            M = world(bi)
            for me in b.meshes:
                prims = []
                for p in me.primitives:
                    if p.positions is None or not len(p.indices) or not hasattr(p, "stride"):
                        continue
                    P = np.asarray(p.positions, np.float64)
                    P = P @ M[:3, :3].T + M[:3, 3]
                    N = None if p.normals is None else np.asarray(p.normals, np.float64) @ M[:3, :3].T
                    UV = None if p.uvs is None else np.asarray(p.uvs, np.float64)
                    T = np.asarray(p.indices, np.int64).reshape(-1, 3)
                    if road_only and not MT.ROAD.match((p.material.name if p.material else "") or ""):
                        continue                                  # test build: only the asphalt
                    m = mat(p.material)
                    prims.append((P, T, N, UV, m))
                    if not is_scen:
                        geom.append((P, T, m.name))
                if prims:
                    nm = (b.name.split("|")[-1] or "mesh")
                    base = nm
                    while nm in used:
                        nm = "%s_%d" % (base, len(used))
                    used.add(nm)
                    trees.append((nm, prims))
    return trees, geom


# ------------------------------------------------------------------------------------------------------------------ closing an open course
def close_loop(scene, geom, reverse, log, k=1.0, bridge=0, want_start=False):
    """The mobile Sunshine Tour road is an open 'C'.  A Wii lap needs a closed ring, so a link road (same width and asphalt material) is added
    along a smooth Hermite curve from the end of the road back to its beginning.  Returns (start point for the final walk, tree entry)."""
    Pc = MT.road_points(geom, 150.0 * k)
    apex = Pc[np.argmax(Pc[:, 0])][[0, 2]]                                # start in the middle of the open road and walk both ways
    fa, fe, _ = MT.walk_centreline(Pc, start=apex, ds=300.0 * k, log=lambda *a: None, open_end=True, bridge=bridge)
    if len(fa) > 12 and np.linalg.norm(np.asarray(fa[-1]) - np.asarray(fa[0])) < 300.0 * k * 2.5:      # the forward walk already went round the whole ring
        coarse, cedges = list(fa), list(fe)
        if want_start:
            log("the road already forms a ring (the forward walk came back to its start)")
            return np.asarray(fa[0], float)[[0, 2]] if len(np.asarray(fa[0])) == 3 else np.asarray(fa[0], float), None, (None, None, None)
    else:
        ra, re_, _ = MT.walk_centreline(Pc, start=apex, ds=300.0 * k, reverse=True, log=lambda *a: None, open_end=True, bridge=bridge)
        coarse = ra[::-1] + fa[1:]
        cedges = re_[::-1] + fe[1:]
    from scipy.spatial import cKDTree
    kd = cKDTree(MT.road_points(geom, 40.0 * k)[:, [0, 2]])
    on = kd.query(np.array(coarse)[:, [0, 2]])[0] < 150.0 * k if bridge == 0 else kd.query(np.array(coarse)[:, [0, 2]])[0] < 150.0 * k * bridge                # the walker overshoots past the end of the asphalt: trim
    first = int(np.argmax(on))
    last = len(on) - int(np.argmax(on[::-1]))
    coarse, cedges = coarse[first:last], cedges[first:last]
    if reverse:
        coarse, cedges = coarse[::-1], cedges[::-1]
    C = np.array(coarse)
    if len(C) < 8:
        raise ValueError("could not follow the road (only %d steps)" % len(C))
    gap = float(np.linalg.norm(C[-1] - C[0]))
    wid = float(np.median([e[3] - e[2] for e in cedges]))
    if gap < wid * 3:
        log("the road already forms a ring (gap %.0f)" % gap)
        return None, None
    d0 = C[-1] - C[-4]
    d0[1] = 0
    d0 /= np.linalg.norm(d0)
    d1 = C[3] - C[0]
    d1[1] = 0
    d1 /= np.linalg.norm(d1)
    Pf = MT.road_points(geom, 40.0 * k)

    def reach(c, d, sign):
        """how far the asphalt really continues beyond the last walked centre (the walker stops a step early)"""
        rel = Pf[:, [0, 2]] - c[[0, 2]]
        along = rel @ d[[0, 2]] * sign
        lat = np.abs(rel @ np.array([-d[2], d[0]]))
        ok = (lat < wid * 0.55) & (along > 0) & (along < 1500)
        return float(along[ok].max()) if ok.any() else 0.0
    q0 = C[-1] + d0 * reach(C[-1], d0, 1) - d0 * 40
    q1 = C[0] - d1 * reach(C[0], d1, -1) + d1 * 40
    q0[1], q1[1] = C[-1][1], C[0][1]
    gap = float(np.linalg.norm(q1 - q0))
    k = gap * 1.2
    p0, p1, m0, m1 = q0, q1, d0 * k, d1 * k
    n = max(12, int(gap * 1.6 / 120))
    t = np.linspace(0, 1, n + 1)[:, None]
    h00, h10, h01, h11 = 2 * t ** 3 - 3 * t ** 2 + 1, t ** 3 - 2 * t ** 2 + t, -2 * t ** 3 + 3 * t ** 2, t ** 3 - t ** 2
    path = h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1
    path[:, 1] = p0[1] + (p1[1] - p0[1]) * t[:, 0]                      # height: straight blend
    tan = np.gradient(path, axis=0)
    tan[:, 1] = 0
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    lat = np.stack([-tan[:, 2], np.zeros(len(tan)), tan[:, 0]], 1)      # same side convention as the walker (lat = (-dz, dx) in XZ)
    # use the width of the real road's last / first section
    lo0, hi0 = cedges[-1][2], cedges[-1][3]
    lo1, hi1 = cedges[0][2], cedges[0][3]
    lo = lo0 + (lo1 - lo0) * t[:, 0]
    hi = hi0 + (hi1 - hi0) * t[:, 0]
    # the walker's centre is the mid of [lo, hi] (lat measured from the path point)
    L = path + lat * lo[:, None]
    R = path + lat * hi[:, None]
    q = len(path)
    Vs, Ts, UVs = [], [], []
    for i in range(q - 1):                                              # one quad per segment with its own 0..1 UVs (no texture wrapping needed)
        k0 = len(Vs)
        Vs += [L[i], R[i], L[i + 1], R[i + 1]]
        UVs += [(0, 0), (1, 0), (0, 1), (1, 1)]
        Ts += [(k0, k0 + 2, k0 + 1), (k0 + 1, k0 + 2, k0 + 3)]
    V, T, UV = np.array(Vs), np.array(Ts, np.int64), np.array(UVs, np.float64)
    N = np.tile([0, 1, 0], (len(V), 1)).astype(np.float64)
    if np.cross(V[T[0, 1]] - V[T[0, 0]], V[T[0, 2]] - V[T[0, 0]])[1] < 0:    # make sure the triangles face up
        T = T[:, [0, 2, 1]]
    mat = next((m for _, pr in scene for (_, _, _, _, m) in pr if re.match(r"^asphalt", m.name, re.I)), None)
    if mat is None:
        raise ValueError("no asphalt material to reuse for the link road")
    log("link road closes the gap of %.0f units (%d segments)" % (gap, q - 1))
    start = C[len(C) // 5]
    return start[[0, 2]], ("road_link", [(V, T, N, UV, mat)]), (V, T, mat.name)


# ------------------------------------------------------------------------------------------------------------------ the converter
class MobConv(ps3track.Conv):
    """ps3track.Conv with a synthetic source scene instead of a PS3 model."""

    def __init__(self, wii_sif, wii_sig, scene, scale, ratio, max_tex, log):
        self.log = log
        self.ratio, self.max_tex = ratio, max_tex
        wmodel = S.load(wii_sif, wii_sig, platform="wii")
        ch = {t: (o, s) for t, o, s in ps3track._chunks(wii_sif)}
        fo_o, fo_s = ch[b"FORE"]
        self.wii_sif = bytes(wii_sif)
        self.wii_fore = (fo_o, fo_s)
        fore_only = self.wii_sif[fo_o:fo_o + fo_s]
        self.wmodel = wmodel
        self.wfo = next(f for f in wmodel.forests if f.name == "track.Forest")
        self.w = ps3track.WW.Writer(fore_only, wii_sig, data_offset=self.wfo.data_offset)
        self.gpu_off = self.wfo.gpu_offset
        self.w.G = bytearray(wii_sig[:self.gpu_off])
        fi = wmodel.forests.index(self.wfo)
        self.nf = len(wmodel.forests)
        self.after = [wmodel.forests[i].data_offset for i in range(fi + 1, self.nf)]
        self.f4_len = (self.after[0] - self.wfo.data_offset) if self.after else len(self.w.F)
        self.track_index = fi
        self.tail_f = bytes(self.w.F[self.f4_len:])
        del self.w.F[self.f4_len:]
        self.F = self.w.F
        self.prim_tpl_hole = None
        self._holes()
        self.max_trees = None
        self.strings, self.tex_cache, self.mat_cache, self.mesh_cache = {}, {}, {}, {}
        self.new_tex = []
        self.stats = dict(tris_in=0, tris_out=0, prims=0, skipped=0)
        # a static single-branch tree of the donor is the tree record template (animated trees would carry their animation pointers)
        FD = S.fore_data(wii_sif)[self.wfo.data_offset:]
        self.tree_tpl_index = next(i for i, t in enumerate(self.wfo.trees)
                                   if len(t.branches) == 1 and t.branches[0].meshes and BE(FD, t.offset + 0x1C) == 0 and BE(FD, t.offset + 0x4C) == 0)
        self.need_untextured = False
        self._templates()
        self.scene = scene
        self.scale = scale
        self.uid = 0

    # --- textures come straight from the decoded mobile images
    def _decode(self, tex):
        return tex.rgba

    def _tags(self):
        return 0, 0

    def _mesh_src(self, name, prims):
        sp = []
        for P, T, N, UV, m in prims:
            P = (P * self.scale).astype(np.float32)
            if UV is not None:
                UV = np.stack([UV[:, 0], 1.0 - UV[:, 1]], 1)          # Conv flips V once more: the mobile V already is the Wii one
            sp.append(SPrim(P, T.reshape(-1), None if N is None else N.astype(np.float32), None if UV is None else UV.astype(np.float32), m))
        self.uid += 1
        return SMesh(self.uid, name, sp)

    def _mesh(self, me):
        prim_offs = [x for p in me.primitives for x in (self._prim(p) or [])]
        if not prim_offs:
            return 0
        allp = np.concatenate([p.positions for p in me.primitives])
        lo, hi = allp.min(0), allp.max(0)
        c = (lo + hi) / 2
        r = float(np.linalg.norm(allp - c, axis=1).max())
        base = self.w.alloc_f(b"\0" * (0x28 + 4 * len(prim_offs)), 0x20)
        ptr_off = base + 0x28
        head = bytearray(0x28)
        struct.pack_into(">4f", head, 0, *c, r)
        struct.pack_into(">II", head, 0x10, len(prim_offs), ptr_off)
        struct.pack_into(">II", head, 0x18, 0, ptr_off)
        struct.pack_into(">II", head, 0x20, ptr_off, self.s(me.name or "mesh"))
        self.F[base:base + 0x28] = head
        for i, po in enumerate(prim_offs):
            struct.pack_into(">I", self.F, ptr_off + 4 * i, po)
        return base

    def _tree(self, t):
        F = self.F
        b = t.branches[0]
        mesh = self._mesh(b.meshes[0])
        ptrs = self.w.alloc_f(b"\0" * 4, 4)
        flags = 8 if mesh else 0
        size = 0x18 if flags & 8 else 0x14
        o = self.w.alloc_f(b"\0" * size, 4)
        struct.pack_into(">hhhh", F, o, -1, -1, -1, flags)
        struct.pack_into(">II", F, o + 8, b.hash, self.s(b.name))
        if size == 0x18:
            struct.pack_into(">I", F, o + 0x14, mesh)
        struct.pack_into(">I", F, ptrs, o)
        arrs = [self.w.alloc_f(struct.pack(">4f", *v), 0x10) for v in ((0, 0, 0, 1), (0, 0, 0, 1), (1, 1, 1, 1))]
        to = self.w.alloc_f(self.tree_tpl, 0x20)
        struct.pack_into(">II", F, to, 0, t.hash)
        struct.pack_into(">I", F, to + 8, 1)
        struct.pack_into(">I", F, to + 0xC, ptrs)
        struct.pack_into(">3I", F, to + 0x10, *arrs)
        struct.pack_into(">I", F, to + 0x48, mesh)
        return to

    def run(self):
        trees = []
        for name, prims in self.scene:
            me = self._mesh_src(name, prims)
            br = SBranch(name, me, zlib.crc32(name.encode()) & 0xFFFFFFFF or 1)
            trees.append(STree(br))
        self.pfo = SimpleNamespace(trees=trees)
        return super().run()


# ------------------------------------------------------------------------------------------------------------------ cameras
def _look_quat(pos, target, up=(0, 1, 0)):
    """Quaternion (x, y, z, w) of a camera at pos looking at target; the camera looks along its local -Z (checked on the donor's cameras)."""
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f) or 1.0
    r = np.cross(f, up)
    r /= np.linalg.norm(r) or 1.0
    u = np.cross(r, f)
    M = np.stack([r, u, -f], 1)
    t = np.trace(M)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = ((M[2, 1] - M[1, 2]) / s, (M[0, 2] - M[2, 0]) / s, (M[1, 0] - M[0, 1]) / s, s / 4)
    else:
        i = int(np.argmax(np.diag(M)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(M[i, i] - M[j, j] - M[k, k] + 1) * 2
        q = [0, 0, 0, 0]
        q[i] = s / 4
        q[j] = (M[j, i] + M[i, j]) / s
        q[k] = (M[k, i] + M[i, k]) / s
        q[3] = (M[k, j] - M[j, k]) / s
    return tuple(float(x) for x in q)


def place_cameras(head, model, nodes, keep_anim, log):
    """Re-place the donor's ReplayCam / ReplayCamRadius / ScenicCam branches along the new racing line (edits the forest data in `head`)."""
    fo = next((f for f in model.forests if f.name == "cameras.Forest"), None)
    if fo is None:
        log("donor has no cameras.Forest - cameras skipped")
        return
    N = len(nodes)
    P = np.array([n["pos"] for n in nodes])
    Fw = np.array([n["fwd"] for n in nodes])
    Wd = np.array([n["width"] for n in nodes])
    base = fo.data_offset
    PFo = bytes(head[base:])

    def put(tree, bi, pos, quat=None):
        ptr = BE(PFo, tree.offset + 0x10) + 16 * bi
        struct.pack_into(">4f", head, base + ptr, *[float(x) for x in pos], 1.0)
        if quat is not None:
            struct.pack_into(">4f", head, base + BE(PFo, tree.offset + 0x14) + 16 * bi, *quat)

    def cam_at(i, side, height, back, aim_ahead=14.0):
        i %= N
        f = Fw[i] / (np.linalg.norm(Fw[i]) or 1)
        lat = np.cross(f, (0, 1, 0))
        lat /= np.linalg.norm(lat) or 1
        pos = P[i] + lat * side * Wd[i] - f * back + np.array([0, height, 0])
        tgt = P[(i + 2) % N] + f * aim_ahead
        return pos, _look_quat(pos, tgt)

    reps, rads, scen = {}, {}, {}
    for t in fo.trees:
        for bi, b in enumerate(t.branches):
            m = re.match(r"(ReplayCamRadius|ReplayCam|ScenicCam_)(\d+)$", b.name)
            if m:
                {"ReplayCam": reps, "ReplayCamRadius": rads, "ScenicCam_": scen}[m.group(1)][int(m.group(2))] = (t, bi)
    nrep = len(reps)
    for k, (t, bi) in sorted(reps.items()):
        i = (k - 1) * N // max(1, nrep)
        pos, q = cam_at(i, 1.1 if k % 2 else -1.1, 14.0, 20.0)
        put(t, bi, pos, q)
        if k in rads:
            put(*rads[k], P[i])
    nsc = len(scen)
    for k, (t, bi) in sorted(scen.items()):
        if k <= 3:                                                      # intro: around the start line
            i, side, h, back = [(0, 1.8, 10, 30), (N - 8, -1.6, 12, 10), (6, 1.4, 20, -25)][k - 1]
        else:
            i = int((k - 3) * N / (nsc - 3 + 1))
            side, h, back = (2.2 if k % 2 else -2.2), 26.0 + 4 * (k % 3), 30.0
        pos, q = cam_at(i, side, h, back, 30.0)
        put(t, bi, pos, q)
    if not keep_anim:
        # switch the CameraAnim_* animation off: copy the animation words of a static camera tree (they point at the shared 'no animation' data)
        stat = next(t for t in fo.trees if len(t.branches) == 1 and t.branches[0].name == "ReplayCam1")
        for t in fo.trees:
            if any(b.name.startswith("CameraAnim") for b in t.branches):
                for k in list(range(0x1C, 0x48)) + list(range(0x4C, 0x74)):
                    if k % 4 == 0:
                        head[base + t.offset + k:base + t.offset + k + 4] = PFo[stat.offset + k:stat.offset + k + 4]
    log("cameras: %d replay, %d zone centres, %d scenic re-placed%s" % (nrep, len(rads), nsc, "" if keep_anim else " (camera animation switched off)"))


# ------------------------------------------------------------------------------------------------------------------ removing the donor's own track content
def strip_donor_items(head, model, log):
    """item.Forest of the donor holds generic items (Zipper, JumpPad, item box 'Gadgets', Robo03) and the Casino Park ones (CP_Chips, CP_Bumper, flippers,
    CPH_Gate, with their Casino textures).  The Casino ones are cut from the forest's tree table and tag lists (they are the last trees)."""
    fo = next((f for f in model.forests if f.name == "item.Forest"), None)
    if fo is None:
        return
    keep = [t for t in fo.trees if not re.match(r"(CP_|CPH_)", t.branches[0].name)]
    drop = [t for t in fo.trees if re.match(r"(CP_|CPH_)", t.branches[0].name)]
    if not drop or fo.trees[:len(keep)] != keep:
        return                                                          # not the layout of the donor: leave it alone
    base = fo.data_offset
    PFo = bytes(head[base:])
    struct.pack_into(">I", head, base, len(keep))
    gone = {t.hash for t in drop}
    nh, hp = BE(PFo, 0x10), BE(PFo, 0x14)
    for i in range(nh):
        c, p = BE(PFo, hp + 12 * i + 4), BE(PFo, hp + 12 * i + 8)
        hs = [BE(PFo, p + 4 * k) for k in range(c)]
        ks = [h for h in hs if h not in gone]
        struct.pack_into(">I", head, base + hp + 12 * i + 4, len(ks))
        head[base + p:base + p + 4 * c] = struct.pack(">%dI" % c, *(ks + [0] * (c - len(ks))))
    log("removed the Casino Park items from item.Forest: %s" % ", ".join(t.branches[0].name for t in drop))


def neutral_reflection(sif, sig, log):
    """The environment map of the donor (CP_REFLECTION_HARD) shows Casino Park in the karts' reflections: swap it for a plain sky / ground gradient."""
    import os
    import tempfile
    from PIL import Image
    from . import modeltex
    with tempfile.TemporaryDirectory() as d:
        modeltex.export(sif, sig, d, platform="wii")
        pngs = [f for f in os.listdir(os.path.join(d, "textures")) if "REFLECTION" in f.upper()]
        if not pngs:
            return sig
        for f in pngs:
            p = os.path.join(d, "textures", f)
            w, h = Image.open(p).size
            y = np.linspace(0, 1, h)[:, None]
            sky = np.array([120, 170, 235]); hor = np.array([235, 240, 245]); gnd = np.array([110, 140, 95])
            top = sky + (hor - sky) * np.clip(y / 0.5, 0, 1)
            col = np.where(y < 0.5, top, hor + (gnd - hor) * np.clip((y - 0.5) / 0.5, 0, 1))
            img = np.dstack([np.broadcast_to(col, (h, w, 3)), np.full((h, w, 1), 255)]).astype(np.uint8)
            Image.fromarray(img, "RGBA").save(p)
        new, n = modeltex.import_textures(sif, sig, d, platform="wii", force=True)
    log("environment map: CP_REFLECTION_HARD replaced by a neutral sky gradient (%d texture(s))" % n)
    return new


def rename_donor_strings(sif, log):
    """Leftover donor names (textures / meshes / materials of the Casino Park items and track trees that no longer exist) are renamed in place, same length,
    so nothing in the files says Casino Park any more.  Names are looked up by stored hash, not by text, so this does not change what the game loads."""
    import re
    b = bytearray(sif)
    n = 0
    for m in list(re.finditer(rb"(?<![A-Za-z0-9])(CPH_|CP_)", b)):
        k = m.start()
        b[k:m.end()] = b"SST_" if m.group() == b"CPH_" else b"SS_"
        n += 1
    for m in list(re.finditer(rb"(?i)casino", b)):
        b[m.start():m.end()] = b"Sunshn"
        n += 1
    log("renamed %d leftover Casino Park names" % n)
    return bytes(b)


# ------------------------------------------------------------------------------------------------------------------ chunks
def _chunk(tag, body, size2=None):
    pad = (-(16 + len(body))) % 0x80
    data = bytes(body) + b"\0" * pad
    return tag + struct.pack(">III", 16 + len(data), len(body) if size2 is None else size2, 0x44332211) + data


# ------------------------------------------------------------------------------------------------------------------ bundled template
def make_slim_donor(donor_sif, donor_sig, log=print):
    """Reduce a Wii track to what the converter needs as a template: the track forest's display lists are zeroed (except the template primitive's),
    the TRAK / PVD4 / COLI / LOGC bodies are emptied and the .sig is cut where the track forest's GPU data starts."""
    c = MobConv(donor_sif, donor_sig, [], 1.0, 1.0, 256, lambda *a: None)
    fo_o, fo_s = c.wii_fore
    base = fo_o + 16 + c.wfo.data_offset
    ref = bytearray(donor_sif)
    probe = c.holes[0][0]
    assert bytes(ref[base + probe:base + probe + 16]) == bytes(c.F[probe:probe + 16]), "unexpected FORE layout"
    n = 0
    for ptr, size, owner in c.holes:
        if owner != c.prim_tpl_hole:
            ref[base + ptr:base + ptr + size] = bytes(size)
            n += size
    out = bytearray()
    chunks = ps3track._chunks(donor_sif)
    for tag, o, size in chunks:
        if tag in (b"TRAK", b"PVD4", b"COLI", b"LOGC"):
            out += _chunk(tag, b"", 0)
        else:
            out += ref[o:o + size]
    log("template: %d bytes of display lists cleared; sif %d -> %d bytes, sig %d -> %d bytes" % (n, len(donor_sif), len(out), len(donor_sig), c.gpu_off))
    return bytes(out), bytes(donor_sig[:c.gpu_off])


def bundled_template():
    import lzma
    import os
    p = os.path.join(os.path.dirname(__file__), "data", "wii_track_template.xz")
    blob = lzma.decompress(open(p, "rb").read())
    n = struct.unpack_from(">I", blob, 0)[0]
    return blob[4:4 + n], blob[4 + n:]


def logc_from_template(donor_sif, nodes, mode="boxes", log=print):
    """The donor's LOGC re-placed on our track.  (An EMPTY logic chunk crashed the game in the bisect test; the donor's own chunk, untouched, did not.)
    Layout: header (tag, version, 3, offsets 0x48/0x20/0x170, 0x190), section 1 = start position (0x28 bytes), section 0 = trigger gates (0x70 bytes each,
    5 corner points xyz+1), section 2 = objects of 0x50 bytes (hash, id, ..., +0x30 position, +0x40 quaternion); hash 5f13a00f = item boxes (14).
    mode "start": only the start position; "boxes": + the 14 item boxes spread along our racing line; "gates": + the three gates re-placed on our road."""
    import lzma
    import os
    from . import wiitrackdata as WD
    b = bytearray(WD._body(donor_sif, WD._chain(donor_sif), b"LOGC"))
    if len(b) < 0x1000:                                                 # the bundled / slim donors carry an empty LOGC: use the bundled Casino one
        b = bytearray(lzma.decompress(open(os.path.join(os.path.dirname(__file__), "data", "wii_logc_template.xz"), "rb").read()))
    f = lambda o, n=1: struct.unpack_from(">%df" % n, b, o)
    P0 = np.array(nodes[0]["pos"], float)
    F0 = np.array(nodes[0]["fwd"], float)
    F0[1] = 0
    F0 /= np.linalg.norm(F0)
    # donor start: record at 0x30 = position, 0x40 = heading (x, z); donor start line gate sits at its start line (-549.1119, -84.4084, -107.8623), heading (-1, 0)
    old_c = np.array([-549.1119, -84.4084, -107.8623])
    up = f(0x30, 3)[1] - old_c[1]
    struct.pack_into(">3f", b, 0x30, *(P0 + np.array([0, up, 0])))
    struct.pack_into(">2f", b, 0x40, F0[0], F0[2])
    # the three gates (0x70 bytes each, the last one only 0x48): header(8), 4 corner points, 16 bytes of ids, centre of the NEXT gate, heading (x, z).
    # donor gates are rectangles across the road (width 0.94 x road width, height 53.4, centred 19.66 above the road).
    n = len(nodes)
    if mode == "gates":
        idx = [0, int(0.90 * n), int(0.96 * n)]
        cs, ds, ws = [], [], []
        for i in idx:
            nd = nodes[i % n]
            cs.append(np.array(nd["pos"], float) + np.array(nd["up"], float) * up)
            d = np.array(nd["fwd"], float); d[1] = 0; d /= np.linalg.norm(d)
            ds.append(d); ws.append(nd["width"] * 0.94)
        for g in range(3):
            base = 0x48 + 0x70 * g
            C, d, hw = cs[g], ds[g], ws[g]
            R = np.array([-d[2], 0.0, d[0]])
            hh = 26.7
            pts4 = [C - R * hw - [0, hh, 0], C + R * hw - [0, hh, 0], C + R * hw + [0, hh, 0], C - R * hw + [0, hh, 0]]
            for k, p in enumerate(pts4):
                struct.pack_into(">3f", b, base + 8 + 16 * k, *p)
            if g < 2:
                struct.pack_into(">3f", b, base + 0x58, *cs[g + 1])
                struct.pack_into(">2f", b, base + 0x68, d[0], d[2])
        log("LOGC: 3 gates re-placed on the road at 0%%, 90%%, 96%% of the lap")
    if mode in ("boxes", "gates"):
        boxes = [o for o in range(0x190, len(b) - 0x4F, 0x50) if struct.unpack_from(">I", b, o)[0] == 0x5F13A00F]
        n = len(nodes)
        for i, o in enumerate(boxes):
            nd = nodes[int((i + 0.5) * n / len(boxes)) % n]
            p = np.array(nd["pos"], float) + np.array(nd["up"], float) * 1.5
            struct.pack_into(">3f", b, o + 0x30, *p)
            struct.pack_into(">4f", b, o + 0x40, 0.0, 0.0, 0.0, 1.0)
        log("LOGC: %d item boxes spread along the racing line" % len(boxes))
    return bytes(b)


HASH_WALL_WII = 0xD4E6F0F8      # plain vertical wall surface (Seaside Hill and Casino Park). The PC hash 3ABD652C is the DEATH floor under Seaside's track on Wii
HASH_BARRIER = 0x30D13D2D        # the huge invisible boundary walls of the retail Wii tracks (Casino Park, Seaside Hill: flags 0x8000, near-vertical)


def road_barriers(nodes, height=70.0, depth=40.0, margin=1.5):
    """Invisible walls along both road edges (a closed strip of vertical quads, facing the road). Returns (vertices, triangles)."""
    N = len(nodes)
    V, T = [], []
    for side in (+1.0, -1.0):
        pts = []
        for n in nodes:
            f = np.asarray(n["fwd"], float)
            u = np.asarray(n["up"], float)
            lat = np.cross(f, u)
            lat = lat / max(np.linalg.norm(lat), 1e-9)
            pts.append((np.asarray(n["pos"], float) + side * lat * (float(n["width"]) / 2 + margin), np.asarray(n["pos"], float)))
        for i in range(N):
            (a, ca), (b, cb) = pts[i], pts[(i + 1) % N]
            q = [a + [0, -depth, 0], b + [0, -depth, 0], b + [0, height, 0], a + [0, height, 0]]
            k = len(V)
            V.extend(q)
            inward = ((ca + cb) / 2 - (a + b) / 2) * [1, 0, 1]
            for tri in ((0, 1, 2), (0, 2, 3)):
                t = [k + j for j in tri]
                nrm = np.cross(V[t[1]] - V[t[0]], V[t[2]] - V[t[0]])
                if nrm @ inward < 0:
                    t = [t[0], t[2], t[1]]
                T.append(t)
    return np.array(V, float), np.array(T, int)



def edge_barriers(V, W, floor, height=70.0, depth=40.0, inset=0.4, nodes=None, across=0.55, inner=0.3):
    """Invisible walls on the REAL outer edge of the drivable floor: every edge that only one floor triangle uses (and that does not
    lie inside another floor triangle, which would be a seam between two meshes) becomes a vertical quad facing the floor."""
    V = np.asarray(V, float)
    F = np.asarray(W)[floor]
    if nodes is not None and len(nodes) > 3:
        NP_ = np.array([n_["pos"] for n_ in nodes], float)
        TG_ = np.roll(NP_, -1, 0) - np.roll(NP_, 1, 0)
        TG_ = TG_[:, [0, 2]] / np.maximum(np.linalg.norm(TG_[:, [0, 2]], axis=1), 1e-9)[:, None]
    else:
        NP_ = TG_ = None
    cnt = {}
    for ti, t in enumerate(F):
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            k = (min(a, b), max(a, b))
            cnt.setdefault(k, []).append((ti, a, b))
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cen = (A + B + C) / 3
    # xz bounding boxes for the inside-another-triangle test
    lo = np.minimum(np.minimum(A, B), C)[:, [0, 2]]
    hi = np.maximum(np.maximum(A, B), C)[:, [0, 2]]
    Qv, Qt = [], []
    for k, lst in cnt.items():
        if len(lst) != 1:
            continue
        ti, a, b = lst[0]
        nseg = max(1, int(np.ceil(np.linalg.norm((V[b] - V[a]) * [1, 0, 1]) / 6.0)))      # long edges are tested piece by piece (a seam may cover only part of one)
        for sg in range(nseg):
            pa = V[a] + (V[b] - V[a]) * (sg / nseg)
            pb = V[a] + (V[b] - V[a]) * ((sg + 1) / nseg)
            m = (pa + pb) / 2
            if NP_ is not None:                       # an edge running ACROSS the road is a jump gap / ramp end / road end, never a wall (it would block the jump)
                ed = (pb - pa)[[0, 2]]
                ed = ed / max(np.linalg.norm(ed), 1e-9)
                kn = int(((NP_[:, [0, 2]] - m[[0, 2]]) ** 2).sum(1).argmin())
                if abs(float(ed @ TG_[kn])) < across:
                    continue
                if np.linalg.norm(NP_[kn][[0, 2]] - m[[0, 2]]) < inner * float(nodes[kn]["width"]) and abs(NP_[kn][1] - m[1]) < 16.0:
                    continue                          # a crack / hole in the middle of the road, not the edge of it
            # skip seams: the midpoint (nudged outwards) lies inside another floor triangle at about the same height
            e = (pb - pa) * [1, 0, 1]
            out = np.array([e[2], 0, -e[0]])
            out = out / max(np.linalg.norm(out), 1e-9)
            if out @ ((cen[ti] - m) * [1, 0, 1]) > 0:
                out = -out
            q = m + out * 0.6
            near = np.where((lo[:, 0] <= q[0]) & (hi[:, 0] >= q[0]) & (lo[:, 1] <= q[2]) & (hi[:, 1] >= q[2]))[0]
            inside = False
            for j in near:
                if j == ti:
                    continue
                p0, p1, p2 = A[j][[0, 2]], B[j][[0, 2]], C[j][[0, 2]]
                qq = q[[0, 2]]
                d1 = (qq - p1) @ np.array([-(p0 - p1)[1], (p0 - p1)[0]])
                d2 = (qq - p2) @ np.array([-(p1 - p2)[1], (p1 - p2)[0]])
                d3 = (qq - p0) @ np.array([-(p2 - p0)[1], (p2 - p0)[0]])
                if (d1 >= 0 and d2 >= 0 and d3 >= 0) or (d1 <= 0 and d2 <= 0 and d3 <= 0):
                    if abs(cen[j][1] - m[1]) < 6.0:
                        inside = True
                        break
            if inside:
                continue
            a0 = pa - out * inset
            b0 = pb - out * inset
            kk = len(Qv)
            Qv.extend([a0 + [0, -depth, 0], b0 + [0, -depth, 0], b0 + [0, height, 0], a0 + [0, height, 0]])
            for tri in ((0, 1, 2), (0, 2, 3)):
                t = [kk + j for j in tri]
                nrm = np.cross(Qv[t[1]] - Qv[t[0]], Qv[t[2]] - Qv[t[0]])
                if nrm @ (-out) < 0:                  # the wall faces the floor (against `out`)
                    t = [t[0], t[2], t[1]]
                Qt.append(t)
    return np.array(Qv, float).reshape(-1, 3), np.array(Qt, int).reshape(-1, 3)


def fit_nodes_to_floor(nodes, V, W, floor, log=print, max_factor=2.2):
    """Widen / re-centre the racing-line nodes so their edges cover the drivable floor. The mobile road measurement was capped at 1.25 x the median width,
    but plazas and verges are wider, and the game treats a kart outside the node edges as having fallen off the track."""
    from scipy.ndimage import median_filter
    V = np.asarray(V, float)
    F = np.asarray(W)[floor]
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    d0 = (B[:, 2] - C[:, 2]) * (A[:, 0] - C[:, 0]) + (C[:, 0] - B[:, 0]) * (A[:, 2] - C[:, 2])
    ok0 = np.abs(d0) > 1e-9
    dd = np.where(ok0, d0, 1.0)
    lo = np.minimum(np.minimum(A, B), C)
    hi = np.maximum(np.maximum(A, B), C)

    def on_floor(x, z, y):
        m = ok0 & (lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 2] <= z) & (hi[:, 2] >= z)
        if not m.any():
            return False
        l1 = ((B[m, 2] - C[m, 2]) * (x - C[m, 0]) + (C[m, 0] - B[m, 0]) * (z - C[m, 2])) / dd[m]
        l2 = ((C[m, 2] - A[m, 2]) * (x - C[m, 0]) + (A[m, 0] - C[m, 0]) * (z - C[m, 2])) / dd[m]
        l3 = 1 - l1 - l2
        k = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
        if not k.any():
            return False
        yy = (l1 * A[m, 1] + l2 * B[m, 1] + l3 * C[m, 1])[k]
        return bool(np.min(np.abs(yy - y)) < 6.0)

    N = len(nodes)
    med = float(np.median([n["width"] for n in nodes]))
    w_new, shift = np.zeros(N), np.zeros(N)
    for i, n in enumerate(nodes):
        c = np.asarray(n["pos"], float)
        lat = np.asarray(n["e1"], float) - np.asarray(n["e2"], float)
        lat[1] = 0
        lat /= max(np.linalg.norm(lat), 1e-9)
        ext = []
        for sgn in (1.0, -1.0):
            r = 0.0
            t = 1.0
            while t < 4 * med:
                q = c + sgn * lat * t
                if on_floor(q[0], q[2], c[1]):
                    r = t
                elif t > r + 8:
                    break
                t += 1.5
            ext.append(r)
        tot = ext[0] + ext[1]
        w_new[i] = float(np.clip(max(n["width"], tot), n["width"], max_factor * med))
        shift[i] = float(np.clip((ext[0] - ext[1]) / 2, -0.3 * w_new[i], 0.3 * w_new[i])) if tot > n["width"] else 0.0
    w_new = median_filter(w_new, size=5, mode="wrap")
    shift = median_filter(shift, size=5, mode="wrap")
    # tight turns: an edge further from the line than ~0.8 x the turn radius folds the road segments over each other (the kart then falls between
    # two segments and is respawned), so the width is capped by the local radius
    shift = median_filter(shift, size=9, mode="wrap")
    w0 = np.array([n["width"] for n in nodes], float)
    lats = []
    for n in nodes:
        lat = np.asarray(n["e1"], float) - np.asarray(n["e2"], float)
        lat[1] = 0
        lats.append(lat / max(np.linalg.norm(lat), 1e-9))
    lats = np.array(lats)
    base = np.array([np.asarray(n["pos"], float) for n in nodes])
    for _it in range(12):
        sh = np.where(w_new < w0 + 1, 0.0, shift)
        Pxz = (base + lats * sh[:, None])[:, [0, 2]]
        Rs = np.zeros(N)
        for i in range(N):
            a_, b_, c_ = Pxz[i - 1], Pxz[i], Pxz[(i + 1) % N]
            ab, bc = b_ - a_, c_ - b_
            Rs[i] = np.linalg.norm(ab) * np.linalg.norm(bc) * np.linalg.norm(c_ - a_) / (2 * abs(ab[0] * bc[1] - ab[1] * bc[0]) + 1e-9)
        Rm = np.minimum(np.minimum(Rs, np.roll(Rs, 1)), np.roll(Rs, -1))
        cap = np.maximum(1.5 * Rm, 0.0)
        if np.all(w_new <= cap + 1e-6):
            break
        w_new = np.minimum(w_new, cap)
    shift = np.where(w_new < w0 + 1, 0.0, shift)
    grown = 0
    for i, n in enumerate(nodes):
        lat = np.asarray(n["e1"], float) - np.asarray(n["e2"], float)
        lat[1] = 0
        lat /= max(np.linalg.norm(lat), 1e-9)
        c = np.asarray(n["pos"], float) + lat * shift[i]
        y1, y2 = float(n["e1"][1]), float(n["e2"][1])
        n["pos"] = c
        n["e1"] = np.array([*(c + lat * w_new[i] / 2)[[0]], y1, (c + lat * w_new[i] / 2)[2]])
        n["e2"] = np.array([*(c - lat * w_new[i] / 2)[[0]], y2, (c - lat * w_new[i] / 2)[2]])
        if w_new[i] > n["width"] + 1:
            grown += 1
        n["width"] = float(w_new[i])
    log("racing line fitted to the drivable floor: %d of %d nodes widened (width now %.0f..%.0f, was capped at %.0f)" % (grown, N, w_new.min(), w_new.max(), 1.25 * med))
    return nodes


def smooth_ring(centres, window=11, tol=8.0, sigma=2.5, log=print):
    """Clean a closed centre line: nodes thrown sideways by junctions / side streets (further than `tol` from the circular median of their neighbours) are replaced,
    then the ring is lightly Gaussian-smoothed.  Only x and z are touched."""
    from scipy.ndimage import gaussian_filter1d, median_filter
    C = np.array(centres, float)
    h = window // 2
    for _ in range(3):
        med = np.stack([median_filter(C[:, k], size=window, mode="wrap") for k in (0, 2)], 1)
        dev = np.linalg.norm(C[:, [0, 2]] - med, axis=1)
        bad = dev > tol
        if not bad.any():
            break
        C[bad, 0], C[bad, 2] = med[bad, 0], med[bad, 1]
    n_bad = int((np.linalg.norm(np.array(centres, float)[:, [0, 2]] - C[:, [0, 2]], axis=1) > 1e-6).sum())
    for k in (0, 2):
        C[:, k] = gaussian_filter1d(C[:, k], sigma, mode="wrap")
    log("racing line smoothed: %d node(s) moved back onto the line" % n_bad)
    return [c for c in C]


def flip_direction(nodes):
    """Drive the same road the other way round with the SAME start line: node order reversed after the start, fwd negated, edges swapped, dist = distance from the start in the new direction."""
    N = len(nodes)
    L = nodes[-1]["dist"] + float(np.linalg.norm(np.asarray(nodes[0]["pos"]) - np.asarray(nodes[-1]["pos"])))
    out = []
    for k, i in enumerate([0] + list(range(N - 1, 0, -1))):
        n = dict(nodes[i])
        n["fwd"] = -np.asarray(n["fwd"], float)
        if "e1" in n:
            n["e1"], n["e2"] = n["e2"], n["e1"]
        n["dist"] = 0.0 if k == 0 else float(L - nodes[i]["dist"])
        out.append(n)
    return out


def travel_nodes(nodes):
    """build_nodes() gives fwd = the OPPOSITE of the driving direction; the retail v8 TRAK files hold the travel direction everywhere
    (waypoint, cross-section plane, lap objects, start heading)."""
    return [dict(n, fwd=-np.asarray(n["fwd"], float)) for n in nodes]


def mobile_track_data(sif, sig, out, scale=None, mountains=False, reverse=False, checkpoints=7, log=print, grid_ahead=None):
    """Collision / lap data of a MOBILE track .sif/.sig.  The mobile files carry no collision, lap or camera chunks (only FORE + PVD4 visibility data), so these are DERIVED the way
    mobile-to-wii-track derives them: solid-looking materials near the road become the collision mesh, the road is walked to get waypoints and checkpoints.
    Writes the same files as wii-track-data (collision.obj, waypoints.csv, racing_line.obj, lap_objects.csv/.obj) so they can be edited and imported with the track-*-import commands,
    plus materials.csv (which materials were used for collision and why the others were not)."""
    import csv
    import os
    from . import wiitrackdata as WD
    os.makedirs(out, exist_ok=True)
    scene, geom = read_mobile(sif, sig, mountains, log)
    start_xz = None
    r = close_loop(scene, geom, reverse, log)
    if r[0] is not None:
        start_xz, link_tree, (lv, lt, lname) = r
        geom.append((lv, lt, "ASPHALT_link"))
    P = MT.road_points(geom, 40.0)
    coarse, _, _ = MT.walk_centreline(MT.road_points(geom, 150.0), start=start_xz, ds=300.0, reverse=reverse, log=log)
    c0, e0, _ = MT.refine(P, coarse, 400.0)
    wm = float(np.median([np.linalg.norm(e[0] - e[1]) for e in e0]))
    if scale is None:
        scale = TARGET_WIDTH / wm
    log("road width %.0f mobile units -> scale %.4f (output is in Wii track units)" % (wm, scale))
    centres, edges, length = MT.refine(P, coarse, 19.4 / scale)
    centres = [c * scale for c in centres]
    edges = [(a * scale, b * scale) for a, b in edges]
    sgeom = [(Pg * scale, T, n) for Pg, T, n in geom]
    pts = MT.road_points(sgeom, 8.0)
    def _cen(rx):
        return [(Pg[T].mean(1).mean(0)) for Pg, T, n in sgeom if re.search(rx, n or "", re.I) and len(T)]
    st = _cen(r"^SDA_START") or _cen(r"grid") or _cen(r"start")      # the start banner (arch over the checkered strip) is the start line
    start = np.mean(st, axis=0)[[0, 2]] if st else None
    nodes = MT.build_nodes(centres, edges, pts, start)
    width = float(np.median([n["width"] for n in nodes]))
    sv, stt = MT.solid_geometry(sgeom, [n["pos"] for n in nodes], width)
    V, W, _ = colibuild.weld(sv, stt)
    old = trakbuild.EN
    trakbuild.EN = ">"
    try:
        _tn = travel_nodes(nodes)
        trak = trakbuild.build_trak(_tn, checkpoints=checkpoints, objects=trakbuild.wii_objects(_tn, grid_ahead=grid_ahead), travel_fwd=True)
    finally:
        trakbuild.EN = old
    WD.EN = ">"
    WD.write_trak(WD.read_trak(trak), out)
    # collision.obj: one group per default surface (road / wall by slope), like the extractor writes
    A, B, C = (V[W[:, i]].astype(np.float64) for i in range(3))
    nrm = np.cross(B - A, C - A)
    nrm /= np.maximum(np.linalg.norm(nrm, axis=1), 1e-20)[:, None]
    up = nrm[:, 1] > 0.7
    with open(os.path.join(out, "collision.obj"), "w") as f:
        f.write("# collision DERIVED from the mobile track geometry (solid materials within %.1f units of the road): %d vertices, %d triangles\n" % (width * 1.6, len(V), len(W)))
        for v in V:
            f.write("v %.5f %.5f %.5f\n" % tuple(v))
        for h, sel in ((colibuild.HASH_ROAD_WII, up), (HASH_WALL_WII, ~up)):
            f.write("g surface_%08x\n" % h)
            for a, b, c in W[sel] + 1:
                f.write("f %d %d %d\n" % (a, b, c))
    from . import mobiletrack
    from scipy.spatial import cKDTree
    tree = cKDTree(np.array([n["pos"] for n in nodes])[:, [0, 2]])
    with open(os.path.join(out, "materials.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["material", "triangles", "triangles_within_reach_of_road", "used_for_collision", "reason"])
        for Pg, T, n in sgeom:
            nm = n or ""
            near = int((tree.query(Pg[T].mean(1)[:, [0, 2]])[0] < width * 1.6).sum()) if len(T) else 0
            used = bool(len(T)) and not mobiletrack.SKIP.search(nm) and bool(mobiletrack.SOLID.search(nm)) and near > 0
            why = "" if used else ("skipped by name (sky / props / decals)" if mobiletrack.SKIP.search(nm) else "not a solid material name" if not mobiletrack.SOLID.search(nm) else "too far from the road")
            w.writerow([nm, len(T), near, int(used), why])
    log("collision: %d vertices, %d triangles; %d waypoints, lap length %.0f, road width %.1f -> %s" % (len(V), len(W), len(nodes), length * scale, width, out))
    return out


def convert(sif, sig, donor_sif=None, donor_sig=None, scale=None, ratio=0.6, max_tex=256, mountains=False, reverse=False, keep_anim=True,
            checkpoints=7, log=print, place_cams=True, parts=None, strip_items=True, neutral_env=True, logc_mode="gates", barriers=True, flip=False, grid_ahead=None, shade=False, split=False, road_only=False, road_width=None, smooth_line=False, uv_fract=False):
    if donor_sif is None:
        donor_sif, donor_sig = bundled_template()
    scene, geom = read_mobile(sif, sig, mountains, log, road_only)
    log("mobile track: %d meshes, %d primitives" % (len(scene), sum(len(p) for _, p in scene)))
    start_xz = None
    try:
        r = close_loop(scene, geom, reverse, log)
    except MT.TrackError as e:
        raise ValueError(str(e))
    if r[0] is not None:
        start_xz, link_tree, (lv, lt, lname) = r
        scene.append(link_tree)
        geom.append((lv, lt, "ASPHALT_link"))
    P = MT.road_points(geom, 40.0)
    coarse, _, _ = MT.walk_centreline(MT.road_points(geom, 150.0), start=start_xz, ds=300.0, reverse=reverse, log=log)
    c0, e0, _ = MT.refine(P, coarse, 400.0)
    wm = float(np.median([np.linalg.norm(e[0] - e[1]) for e in e0]))
    if scale is None:
        scale = TARGET_WIDTH / wm
    log("road width %.0f mobile units -> scale %.4f" % (wm, scale))
    ds = 19.4
    centres, edges, length = MT.refine(P, coarse, ds / scale)
    centres = [c * scale for c in centres]
    edges = [(a * scale, b * scale) for a, b in edges]
    length *= scale
    sgeom = [(Pg * scale, T, n) for Pg, T, n in geom]
    pts = MT.road_points(sgeom, 8.0)
    def _cen(rx):
        return [(Pg[T].mean(1).mean(0)) for Pg, T, n in sgeom if re.search(rx, n or "", re.I) and len(T)]
    st = _cen(r"^SDA_START") or _cen(r"grid") or _cen(r"start")      # the start banner (arch over the checkered strip) is the start line
    start = np.mean(st, axis=0)[[0, 2]] if st else None
    for Pg, T, n in sgeom:
        if re.search(r"(start|grid)", n or "", re.I) and len(T):
            q = Pg[np.unique(T)]
            log("start mesh %s: x %.1f..%.1f  y %.1f..%.1f  z %.1f..%.1f" % ((n,) + tuple(v for k in range(3) for v in (q[:, k].min(), q[:, k].max()))))
    if smooth_line:
        centres = smooth_ring(centres, log=log)
    nodes = MT.build_nodes(centres, edges, pts, start, force_width=(road_width * scale if road_width else None))
    if flip:
        nodes = flip_direction(nodes)
        log("lap direction flipped (same start line, driven the other way round)")
    _f0 = -np.asarray(nodes[0]["fwd"], float)
    log("start line at x %.0f z %.0f, driving towards %s (travel dir %.2f, %.2f)" % (nodes[0]["pos"][0], nodes[0]["pos"][2], "-z" if _f0[2] < 0 else "+z", _f0[0], _f0[2]))
    log("racing line: %d waypoints, lap length %.0f units, road width %.1f" % (len(nodes), length, np.median([n["width"] for n in nodes])))
    sv, stt = MT.solid_geometry(sgeom, [n["pos"] for n in nodes], float(np.median([n["width"] for n in nodes])))
    V, W, _ = colibuild.weld(sv, stt)
    log("collision: %d vertices, %d triangles" % (len(V), len(W)))
    old = trakbuild.EN, colibuild.EN
    trakbuild.EN = colibuild.EN = ">"
    try:
        _A, _B, _C = (V[W[:, i]].astype(np.float64) for i in range(3))
        _up = np.cross(_B - _A, _C - _A)[:, 1] > 0.7 * np.linalg.norm(np.cross(_B - _A, _C - _A), axis=1)
        _hs = np.where(_up, colibuild.HASH_ROAD_WII, HASH_WALL_WII)
        fit_nodes_to_floor(nodes, V, W, _up, log)
        if barriers:
            bv, bt = edge_barriers(V, W, _up)
            W = np.concatenate([W, bt + len(V)])
            V = np.concatenate([np.asarray(V, float), bv])
            _hs = np.concatenate([_hs, np.full(len(bt), HASH_BARRIER)])
            log("barriers: %d invisible wall triangles along the outer edge of the drivable floor" % len(bt))
        coli = colibuild.build(V, W, hashes=_hs)
        _tn = travel_nodes(nodes)
        trak = trakbuild.build_trak(_tn, checkpoints=checkpoints, objects=trakbuild.wii_objects(_tn, grid_ahead=grid_ahead), travel_fwd=True)
        logc = trakbuild.build_logc() if logc_mode == "empty" else logc_from_template(donor_sif, _tn, logc_mode, log)
    finally:
        trakbuild.EN, colibuild.EN = old
    # the track forest
    if split:       # every primitive becomes its own model (tree) instead of 170 of them sharing one mesh
        scene = [("%s_%d" % (n, i), [p]) for n, prims in scene for i, p in enumerate(prims)]
        log("split into %d separate models" % len(scene))
    c = MobConv(donor_sif, donor_sig, scene, scale, ratio, max_tex, log)
    c.uv_fract = uv_fract
    c.no_shade = not shade          # baked vertex shading made the track dark; plain white vertex colour shows the textures as they are
    c.log = log
    place_cameras_hook = lambda head: place_cameras(head, c.wmodel, nodes, keep_anim, log)
    _fin = c._finish

    def finish():
        c.w.head = bytearray(c.w.head)
        if place_cams:
            place_cameras_hook(c.w.head)
        if strip_items:
            strip_donor_items(c.w.head, c.wmodel, log)
        return _fin()
    c._finish = finish
    fore, newsig = c.run()
    # chunk chain: TRAK RELO FORE RELO COLI RELO LOGC RELO  (the donor's RELO chunks only describe the chunk headers)
    dch = ps3track._chunks(donor_sif)
    relo = {}
    for k, (tag, o, size) in enumerate(dch):
        if tag == b"RELO":
            relo[dch[k - 1][0]] = bytes(donor_sif[o:o + size])
    coli_end = struct.unpack_from(">I", coli, 0x30 + 20)[0] + len(colibuild.NAME)
    if parts is not None:
        parts.update(fore=fore, trak=_chunk(b"TRAK", trak), coli=_chunk(b"COLI", coli, coli_end), logc=_chunk(b"LOGC", logc, len(logc)), relo=relo, sig=newsig)
    out = (_chunk(b"TRAK", trak) + relo[b"TRAK"] + fore + relo[b"FORE"] + _chunk(b"COLI", coli, coli_end) + relo[b"COLI"]
           + _chunk(b"LOGC", logc, len(logc)) + relo[b"LOGC"])
    if neutral_env:
        newsig = neutral_reflection(out, newsig, log)
    if strip_items:
        out = rename_donor_strings(out, log)
    # the new track.Forest is bigger than the donor's and grows over the forest behind it in the file (vehiclelights.Forest, the light rig):
    # put the donor's light rig back, behind everything
    from . import sifcopyforest
    out = sifcopyforest.copy_forests(out, donor_sif, {"vehiclelights.Forest"}, log, replace=True)
    from . import wiiunshare
    out, newsig, _n = wiiunshare.unshare(out, newsig, log)         # the game relocates a material once per primitive: no sharing
    from . import wiigroups
    out, newsig, _n = wiigroups.add_groups(out, newsig, log=log)    # a track forest needs its tree-group list or nothing is drawn
    return out, newsig


# ------------------------------------------------------------------------------------------------------------------ PS3 track -> Wii track without a donor
class Ps3Conv(ps3track.Conv):
    """ps3track.Conv on the bundled slim template (no donor track needed): the template forest is found by name like MobConv does."""

    def __init__(self, ps3_sif, ps3_sig, wii_sif, wii_sig, ratio, max_tex, log, max_trees=None):
        self.log = log
        self.ratio, self.max_tex = ratio, max_tex
        self.ps3_sif = S.load_raw(ps3_sif)
        self.ps3 = S.load(ps3_sif, ps3_sig, platform="ps3")
        self.PD = S.fore_data(self.ps3_sif)
        self.pfo = next(f for f in self.ps3.forests if f.name == "track.Forest")
        self.PF = self.PD[self.pfo.data_offset:]
        wmodel = S.load(wii_sif, wii_sig, platform="wii")
        ch = {t: (o, s) for t, o, s in ps3track._chunks(wii_sif)}
        fo_o, fo_s = ch[b"FORE"]
        self.wii_sif = bytes(wii_sif)
        self.wii_fore = (fo_o, fo_s)
        self.wmodel = wmodel
        self.wfo = next(f for f in wmodel.forests if f.name == "track.Forest")
        self.w = ps3track.WW.Writer(self.wii_sif[fo_o:fo_o + fo_s], wii_sig, data_offset=self.wfo.data_offset)
        self.gpu_off = self.wfo.gpu_offset
        self.w.G = bytearray(wii_sig[:self.gpu_off])
        fi = wmodel.forests.index(self.wfo)
        self.nf = len(wmodel.forests)
        self.after = [wmodel.forests[i].data_offset for i in range(fi + 1, self.nf)]
        self.f4_len = (self.after[0] - self.wfo.data_offset) if self.after else len(self.w.F)
        self.track_index = fi
        self.tail_f = bytes(self.w.F[self.f4_len:])
        del self.w.F[self.f4_len:]
        self.F = self.w.F
        self.prim_tpl_hole = None
        self._holes()
        self.max_trees = max_trees
        self.strings, self.tex_cache, self.mat_cache, self.mesh_cache = {}, {}, {}, {}
        self.new_tex = []
        self.stats = dict(tris_in=0, tris_out=0, prims=0, skipped=0)
        FD = S.fore_data(wii_sif)[self.wfo.data_offset:]
        self.tree_tpl_index = next(i for i, t in enumerate(self.wfo.trees)
                                   if len(t.branches) == 1 and t.branches[0].meshes and BE(FD, t.offset + 0x1C) == 0 and BE(FD, t.offset + 0x4C) == 0)
        self.need_untextured = False
        self._templates()

    class _White:
        offset, name, fmt, width, height, data_offset = -7, "WHITE", 0x85, 8, 8, 0

    def _decode(self, tex):
        if tex is self._White:
            return np.full((8, 8, 4), 255, np.uint8)
        return ps3track.Conv._decode(self, tex)

    def material(self, pm):
        """Untextured primitives use a plain white texture on the opaque template (the bundled template has no untextured material)."""
        r = ps3track.Conv.material(self, pm)
        if r is None:
            if -7 not in self.mat_cache:
                toff, cut = self.texture(self._White)
                tpl = self.mat_opaque
                F = self.F
                tp = BE(F, tpl + 148)
                so_tpl = BE(F, tp)
                off = self.w.alloc_f(b"\0" * (0xA0 + 4 + 0x14), 0x20)
                rec = bytearray(F[tpl:tpl + 0xA0])
                struct.pack_into(">I", rec, 148, off + 0xA0)
                struct.pack_into(">I", rec, 152, self.s("white"))
                F[off:off + 0xA0] = rec
                struct.pack_into(">I", F, off + 0xA0, off + 0xA4)
                slot = bytearray(F[so_tpl:so_tpl + 0x14])
                struct.pack_into(">I", slot, 4, toff)
                F[off + 0xA4:off + 0xA4 + 0x14] = slot
                self.mat_cache[-7] = off
            r = self.mat_cache[-7]
        return r


def ps3_track_to_wii(ps3_sif, ps3_sig, ratio=0.45, max_tex=256, log=print, max_trees=None, donor_sif=None, donor_sig=None, ps3_cameras=False, no_shade=False, split=0, uv_scale=1.0, retail_tex=False, test_checker=False, uv_set="min", uv_bisect=False, uv_lim=480.0, uv_cap=0.0, skip_tex=None):
    """A PS3 track (.sif/.sig) as a Wii track, on the bundled template (no donor track needed).  The PS3 TRAK / PVD4 / COLI / LOGC chunks are kept."""
    if donor_sif is None:
        donor_sif, donor_sig = bundled_template()
    from . import sif as _sifmod
    _sifmod.UV_PICK = uv_set
    _sifmod.UV_TILED34 = True            # PS3 track primitives: the tiled diffuse UV, not the lightmap UV
    c = Ps3Conv(ps3_sif, ps3_sig, donor_sif, donor_sig, ratio, max_tex, log, max_trees)
    c.no_shade = no_shade
    c.max_tris = split
    c.uv_bisect = uv_bisect
    c.uv_cap = uv_cap
    c.skip_tex = {s.strip().upper() for s in (skip_tex or '').split(',') if s.strip()}
    c.uv_lim = uv_lim
    c.uv_scale = uv_scale
    c.retail_tex = retail_tex
    c.test_checker = test_checker
    fore, newsig = c.run()
    order = ps3track._chunks(c.ps3_sif)
    dch = ps3track._chunks(donor_sif)
    fi = next(i for i, x in enumerate(dch) if x[0] == b"FORE")
    _, wo, ws = dch[fi + 1]
    out = bytearray()
    for k, (tag, o, size) in enumerate(order):
        if tag == b"LF 2":
            break
        if tag == b"FORE":
            out += fore
        elif tag == b"RELO" and order[k - 1][0] == b"FORE":
            out += donor_sif[wo:wo + ws]
        else:
            out += c.ps3_sif[o:o + size]
    out = bytes(out)
    from . import sifcopyforest
    out = sifcopyforest.copy_forests(out, donor_sif, {"vehiclelights.Forest"}, log, replace=True)
    from . import wiiunshare, wiigroups
    out, newsig, _n = wiiunshare.unshare(out, newsig, log)
    out, newsig, _n = wiigroups.add_groups(out, newsig, log=log)
    if ps3_cameras:         # the PS3 track's own camera forest (intro / replay / end cameras) instead of the template's
        out = sifcopyforest.copy_forests(out, c.ps3_sif, {"cameras.Forest"}, log, replace=True)
    return out, newsig
