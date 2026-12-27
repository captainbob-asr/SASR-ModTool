"""Build a Wii model (.sif/.sig) from a PC (.zif/.zig) model that has no Wii counterpart.

An existing Wii model of any character (the "donor", e.g. Amy) provides everything that cannot be derived from the PC file: record
templates for trees, meshes, primitives, materials and textures, the shared tables and the car / effect trees.  The donor stays inside
the output file (its data is only appended to), the new character tree, its textures and its materials are added, and the forest's
tables (trees, textures, tag hashes) are rewritten for the PC model's tree hashes.

What is converted from the PC model: the character tree (skeleton, skin, meshes with optional decimation, diffuse textures).
What is taken from the donor: the car and every effect tree (re-labelled with the PC model's tree hashes), TEV / render state.
"""
import struct

import numpy as np

from . import decimate as dec
from . import gx
from . import sifpc
from . import sifwii as W
from . import wiiwrite as WW


def _f(b, o):
    return struct.unpack_from(">I", b, o)[0]


def _box(img, w, h):
    from .modeltex import _box
    return _box(img, w, h)


class Builder:
    def __init__(self, pc_zif, pc_zig, donor_sif, donor_sig, log=None):
        self.log = log or (lambda *a: None)
        self.pc = sifpc.load(pc_zif, pc_zig)
        self.w = WW.Writer(donor_sif, donor_sig)
        self.w.head = bytearray(self.w.head)
        self.F = self.w.F
        self.strings = {}
        self.textures = {}                               # PC texture offset -> Wii texture record offset
        self.materials = {}
        self.new_tex = []
        self.donor = self.w.model.forests[0]
        self._find_templates()

    # -- helpers -------------------------------------------------------------------------------------------------------
    def s(self, text):
        if text not in self.strings:
            self.strings[text] = self.w.alloc_f(text.encode("latin-1", "replace") + b"\0", 4)
        return self.strings[text]

    def pf(self, fmt, off, *v):
        self.w.pf(fmt, off, *v)

    def alloc(self, data, align=0x20):
        return self.w.alloc_f(bytes(data), align)

    def _find_templates(self):
        self.donor_prim = None
        self.donor_tex = None
        self.donor_kind = "amy"
        for t0 in self.donor.trees[:1]:
            for b in t0.branches:
                for me in b.meshes:
                    if me.name.endswith("LOD3_HeadShape") and "tail" not in me.name:
                        for p in me.primitives:
                            if p.material and p.material.name == "Dress_red":
                                self.donor_prim, self.donor_mesh, self.donor_tree = p, me, t0
        if self.donor_prim is None:
            # Mii-style donor: the character is not the first tree. Use the first tree that has a skinned "WiiMii" primitive
            for t0 in self.donor.trees:
                for b in t0.branches:
                    for me in b.meshes:
                        if me.name.endswith("MiiModel_BodyShape") and "LOD_1" in me.name:
                            for p in me.primitives:
                                if self.donor_prim is None and p.material and p.material.name == "WiiMii":
                                    self.donor_prim, self.donor_mesh, self.donor_tree = p, me, t0
                                    self.donor_kind = "mii"
        if self.donor_prim is None:
            raise ValueError("the donor has no skinned character primitive (Amy: Dress_red in LOD3_HeadShape; Mii: WiiMii in MiiModel_BodyShape); use Amy's or the Mii's .sif/.sig")
        tp = _f(self.F, 0xC)
        self.donor_tex = _f(self.F, tp + 4)             # AMY_EYE.TGA record (alpha-less CMPR with the common flags)
        self.donor_tex_offs = [_f(self.F, tp + 4 * i) for i in range(_f(self.F, 8))]

    # -- textures ------------------------------------------------------------------------------------------------------
    def texture(self, tex, max_dim):
        if tex.offset in self.textures:
            return self.textures[tex.offset]
        img = sifpc.decode_texture(self.pc, tex)
        if img is None:
            raise ValueError("texture %s (format 0x%X) cannot be decoded" % (tex.name, tex.fmt))
        img = np.ascontiguousarray(img)
        h, w_ = img.shape[:2]
        while max(w_, h) > max_dim:
            w_, h = max(8, w_ // 2), max(8, h // 2)
        if (w_, h) != img.shape[1::-1]:
            img = _box(img, w_, h)
        levels = []
        lw, lh = w_, h
        cur = img
        while True:
            pw, ph = (lw + 7) // 8 * 8, (lh + 7) // 8 * 8
            lv = np.pad(cur, ((0, ph - lh), (0, pw - lw), (0, 0)), mode="edge") if (pw, ph) != (lw, lh) else cur
            levels.append(gx.encode_cmpr(np.ascontiguousarray(lv)))
            if min(lw, lh) <= 8 or len(levels) >= 8:
                break
            lw, lh = lw // 2, lh // 2
            cur = _box(img, lw, lh)
        data = b"".join(levels)
        gptr = self.w.alloc_g(data)
        rec = bytearray(self.F[self.donor_tex:self.donor_tex + 0x58])
        struct.pack_into(">I", rec, 0, self.s(tex.name))
        struct.pack_into(">HH", rec, 0x0C, w_, h)
        struct.pack_into(">I", rec, 0x10, 0xE)
        struct.pack_into(">I", rec, 0x1C, 5 if len(levels) > 1 else 1)   # GX min filter (retail: 5 = trilinear, 1 = linear without mips), not the level count
        struct.pack_into(">f", rec, 0x28, float(len(levels)))
        struct.pack_into(">I", rec, 0x38, len(data))
        struct.pack_into(">I", rec, 0x48, gptr)
        off = self.alloc(rec, 4)
        self.textures[tex.offset] = off
        self.new_tex.append(off)
        self.log("texture %s -> %dx%d CMPR, %d mips" % (tex.name, w_, h, len(levels)))
        return off

    # -- materials -----------------------------------------------------------------------------------------------------
    def material(self, pm, max_dim):
        if pm.offset in self.materials:
            return self.materials[pm.offset]
        dm = self.donor_prim.material
        diffuse = next((t for fl, t in pm.textures if fl == 0x85), pm.textures[0][1] if pm.textures else None)
        rec = bytearray(self.F[dm.offset:dm.offset + 0xA0])
        s0 = _f(self.F, _f(self.F, dm.offset + 148))
        slot = bytearray(self.F[s0:s0 + 0x14])
        n = 1
        off = self.alloc(b"\0" * (0xA0 + 4 + 0x14), 0x20)
        tp = off + 0xA0
        so = off + 0xA4
        struct.pack_into(">I", rec, 144, n)
        struct.pack_into(">I", rec, 148, tp)
        struct.pack_into(">I", rec, 152, self.s(pm.name))
        self.F[off:off + 0xA0] = rec
        struct.pack_into(">I", self.F, tp, so)
        if diffuse is not None:
            struct.pack_into(">I", slot, 4, self.texture(diffuse, max_dim))
        self.F[so:so + 0x14] = slot
        self.materials[pm.offset] = off
        return off

    # -- primitives ----------------------------------------------------------------------------------------------------
    def clone_primitive(self, material_off):
        dp = self.donor_prim
        F = self.F
        vs = _f(F, dp.offset + 0x110)
        ai = _f(F, vs + 4)
        n = 0
        while F[ai + 16 * n] != 0x0F:
            n += 1
        end = ai + 16 * (n + 1)
        blob = bytearray(F[dp.offset:end])
        new = self.alloc(blob, 0x20)
        d = new - dp.offset
        for fld in (0xA8, 0x110):
            struct.pack_into(">I", self.F, new + fld, _f(F, dp.offset + fld) + d)
        nvs = _f(F, dp.offset + 0x110) + d
        struct.pack_into(">I", self.F, nvs + 4, ai + d)
        struct.pack_into(">I", self.F, new + 0xA0, material_off)
        return new

    # -- skeleton helpers ----------------------------------------------------------------------------------------------
    @staticmethod
    def _quat(q):
        x, y, z, w = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def inverse_binds(self, tree):
        loc = []
        for b in tree.branches:
            M = np.eye(4)
            M[:3, :3] = self._quat(b.rotation) @ np.diag(np.array(b.scale[:3]))
            M[:3, 3] = b.translation[:3]
            loc.append(M)
        world = [None] * len(loc)
        for i, b in enumerate(tree.branches):
            world[i] = loc[i] if b.parent < 0 else world[b.parent] @ loc[i]
        return [np.linalg.inv(m).T.astype(">f4") for m in world]


def _cluster(vectors, counts, limit):
    """Greedy leader clustering of weight vectors under an L1 threshold that grows until <= limit clusters remain."""
    order = np.argsort(-np.asarray(counts))
    for thr in (0.0, 0.02, 0.04, 0.07, 0.1, 0.15, 0.2, 0.3, 0.45, 0.7, 1.1, 2.1):
        reps = []
        assign = np.zeros(len(vectors), np.int64)
        for i in order:
            v = vectors[i]
            best, bd = -1, 1e9
            for j, r in enumerate(reps):
                d = np.abs(vectors[r] - v).sum()
                if d < bd:
                    best, bd = j, d
            if best >= 0 and bd <= thr:
                assign[i] = best
            else:
                reps.append(i)
                assign[i] = len(reps) - 1
        if len(reps) <= limit:
            return reps, assign
    return reps[:limit], np.minimum(assign, limit - 1)


def _gather(B, pc_tree, ratio, keep_alpha, bone_map, report):
    """Decimate every skinned primitive of the PC tree; weights are keyed by target-tree bone index."""
    meshes = [(b, me) for b in pc_tree.branches for me in b.meshes]
    out = []
    tin = tout = 0
    for mi, (b, me) in enumerate(meshes):
        for p in me.primitives:
            if p.positions is None or p.skin is None or p.material is None:
                continue
            if any(t.fmt in (0x87, 0x88) and fl == 0x85 for fl, t in p.material.textures) and not keep_alpha:
                continue
            T = np.asarray(p.indices, np.int64).reshape(-1, 3)
            tin += len(T)
            T2, alive = dec.decimate(p.positions, T, max(8, int(len(T) * ratio)), uv=p.uvs)
            arrs, T3 = dec.compact([p.positions, p.normals, p.uvs, p.skin], T2, alive)
            tout += len(T3)
            names = me.bone_indices
            wts = []
            for sv in arrs[3]:
                d = {}
                for wv, pi in sv:
                    if wv and pi < len(names):
                        tb = bone_map(names[pi])
                        d[tb] = d.get(tb, 0.0) + wv / 255.0
                if not d:
                    d = {bone_map(names[0]) if names else 0: 1.0}
                top = sorted(d.items(), key=lambda kv: -kv[1])[:4]
                tot = sum(x for _, x in top)
                wts.append({k: x / tot for k, x in top})
            out.append(dict(p=p, P=arrs[0], N=arrs[1], UV=None if arrs[2] is None else np.asarray(arrs[2], np.float64) * [1, -1] + [0, 1], T=T3, W=wts))
    report.append("ratio %.2f: triangles %d -> %d" % (ratio, tin, tout))
    return out


def _wkey(wd, pidx):
    return tuple(sorted((pidx[a], round(x, 2)) for a, x in wd.items()))


def build(pc_zif, pc_zig, donor_sif, donor_sig, ratio=0.5, max_tex=256, max_recipes=200, keep_alpha=False, log=None, mode="new",
          amy_materials=False, skip_recipes=False, skip_hide=False, lod0_only=False):
    """Return (new .sif, new .sig, report lines).

    mode "new": add a new character tree with the PC skeleton.
    mode "donor": keep the donor's skeleton / tree (so animations bind unchanged), skin the PC meshes onto the donor's bones by name
                  and swap them into the donor's LOD group.
    mode "container": no geometry at all - only the forest tables are rewritten (to test the container / hashes).
    """
    B = Builder(pc_zif, pc_zig, donor_sif, donor_sig, log)
    report = []
    w = B.w
    F = B.F
    pc_tree = next((t for t in B.pc.forests[0].trees if any(p.skin is not None and p.positions is not None for b in t.branches for me in b.meshes for p in me.primitives)),
                   B.pc.forests[0].trees[0])      # the first tree with skinned meshes (the PC Avatar's character slot is an empty camera tree; its car is tree 1)
    B.pc_tree = pc_tree
    dt = B.donor_tree if B.donor_kind == "amy" else B.donor.trees[0]      # Mii donor: the car tree supplies the tree record template
    if mode == "container":
        struct.pack_into(">I", F, dt.offset + 4, pc_tree.hash)
        struct.pack_into(">I", F, _f(F, _f(F, dt.offset + 0xC)) + 8, pc_tree.hash)
        _forest(B, dt.offset, report)
        o1, o2 = w.finish()
        report.append("container-only build")
        return o1, o2, report
    if mode == "tex":
        for b in pc_tree.branches:
            for me in b.meshes:
                for p in me.primitives:
                    if p.material is not None and p.positions is not None and p.skin is not None:
                        B.material(p.material, max_tex)
        _forest(B, dt.offset, report)
        struct.pack_into(">I", F, dt.offset + 4, pc_tree.hash)
        struct.pack_into(">I", F, _f(F, _f(F, dt.offset + 0xC)) + 8, pc_tree.hash)
        o1, o2 = w.finish()
        report.append("textures-only build")
        return o1, o2, report
    if mode == "donor":
        tgt = dt
        dnames = {}
        for b in dt.branches:
            dnames.setdefault(b.name.split("|")[-1], b.index)
        alias = {"Jaw": "Head", "Nose1": "Head", "LeftEye": "Head", "RightEye": "Head", "LeftToe": "LeftBall", "RightToe": "RightBall",
                 "Banjo_Kazooie": "Root"}
        pcb = pc_tree.branches
        cache = {}

        def bone_map(bi):
            if bi in cache:
                return cache[bi]
            x = bi
            r = None
            while x >= 0:
                n = pcb[x].name.split("|")[-1]
                n = alias.get(n, n)
                if n in dnames:
                    r = dnames[n]
                    break
                x = pcb[x].parent
            cache[bi] = r if r is not None else dnames.get("Root", 0)
            return cache[bi]
    else:
        tgt = pc_tree
        bone_map = lambda bi: bi
    inv = B.inverse_binds(tgt)
    ratios = [ratio, ratio * 0.5, ratio * 0.25] if mode == "donor" else [ratio]
    levels = [_gather(B, pc_tree, r, keep_alpha, bone_map, report) for r in ratios]
    # ---- recipes ---------------------------------------------------------------------------------------------------------
    used_bones = set()
    for lv in levels:
        for d in lv:
            for wd in d["W"]:
                used_bones.update(wd)
    pure = sorted(used_bones)
    pidx = {bn: i for i, bn in enumerate(pure)}
    keys = {}
    for lv in levels:
        for d in lv:
            for wd in d["W"]:
                k = _wkey(wd, pidx)
                keys[k] = keys.get(k, 0) + 1
    klist = list(keys)
    dense = np.zeros((len(klist), len(pure)), np.float32)
    for i, k in enumerate(klist):
        for a, x in k:
            dense[i, a] = x
    single = [i for i, k in enumerate(klist) if len(k) == 1]
    multi = [i for i, k in enumerate(klist) if len(k) > 1]
    reps, assign = _cluster(dense[multi], [keys[klist[i]] for i in multi], max(1, max_recipes - len(pure))) if multi else ([], [])
    blends = [dense[multi[r]] for r in reps]
    rec_of_key = {klist[i]: klist[i][0][0] for i in single}
    for j, i in enumerate(multi):
        rec_of_key[klist[i]] = len(pure) + int(assign[j])
    report.append("skin: %d bones, %d blend recipes (from %d distinct weight sets)" % (len(pure), len(blends), len(klist)))
    recipe_blob = bytearray()
    for bn in pure:
        recipe_blob += struct.pack(">3I4f", 1, (bn << 16) | 0xFFFE, (0x5491 << 16) | 0xB989, 1.0, 0, 0, 0)
    for v in blends:
        ids = [int(i) for i in np.nonzero(v > 1e-4)[0]][:4]
        ws = [float(v[i]) for i in ids]
        tot = sum(ws)
        ws = [x / tot for x in ws]
        a = (ids[0] << 16) | (ids[1] if len(ids) > 1 else 0)
        c = ((ids[2] if len(ids) > 2 else 0x5491) << 16) | (ids[3] if len(ids) > 3 else 0xB989)
        recipe_blob += struct.pack(">3I4f", len(ids), a, c, *(ws + [0.0] * (4 - len(ws))))
    n_rec = len(pure) + len(blends)
    # ---- meshes ----------------------------------------------------------------------------------------------------------
    sphere = struct.unpack_from(">4f", F, B.donor_mesh.offset)
    mesh_names = {}

    def make_mesh(data, name):
        prim_offs = []
        bones = set()
        for d in data:
            p = d["p"]
            mat = B.donor_prim.material.offset if amy_materials else B.material(p.material, max_tex)
            po = B.clone_primitive(mat)
            rec = np.array([rec_of_key[_wkey(wd, pidx)] for wd in d["W"]], np.int64)
            for wd in d["W"]:
                bones.update(wd)
            r = WW.rebuild_primitive(w, po, dict(P=d["P"], N=d["N"], UV=d["UV"], tris=d["T"].reshape(-1), rec=rec), None)
            if not r.ok:
                raise ValueError("primitive %s: %s" % (p.material.name, r.reason))
            prim_offs.append(po)
            report.append("%s/%s: %d triangles, %d vertices" % (name, p.material.name, r.tris, r.verts))
        pal = sorted(bones)
        npal = len(pal)
        pal_b = b"".join(struct.pack(">I", x) for x in pal)
        base = B.alloc(b"\0" * (0x28 + _al(len(pal_b), 16) + npal * 64 + 4 * len(prim_offs)), 0x20)
        pal_off = base + 0x28
        mat_off = pal_off + _al(len(pal_b), 16)
        ptr_off = mat_off + npal * 64
        head = bytearray(0x28)
        struct.pack_into(">4f", head, 0, *sphere)
        struct.pack_into(">II", head, 0x10, len(prim_offs), ptr_off)
        struct.pack_into(">II", head, 0x18, npal, pal_off)
        struct.pack_into(">II", head, 0x20, mat_off, B.s(name))
        F[base:base + 0x28] = head
        F[pal_off:pal_off + len(pal_b)] = pal_b
        for i, bi in enumerate(pal):
            F[mat_off + 64 * i:mat_off + 64 * i + 64] = inv[bi].tobytes()
        for i, po in enumerate(prim_offs):
            struct.pack_into(">I", F, ptr_off + 4 * i, po)
        return base

    rec_hdr = B.alloc(struct.pack(">3I", 0, 1, 0), 4)
    rec_off = B.alloc(bytes(recipe_blob), 8)
    inv_off = B.alloc(b"".join(inv[bn].tobytes() for bn in pure), 0x10)
    if mode == "donor":
        t_off = dt.offset
        lod_meshes = [make_mesh(lv, "BanjoLOD%d" % (i + 1)) for i, lv in enumerate(levels)]
        # swap the meshes into the donor's main LOD group, hide the donor's own eyes / eyelids
        for b in dt.branches:
            bo = _f(F, _f(F, t_off + 0xC) + 4 * b.index)
            n = b.name.split("|")[-1]
            if n == "AmyRoseMain_LOD_Group":
                arr = _f(F, bo + 0x18)
                for k in range(_f(F, bo + 0x14)):
                    struct.pack_into(">I", F, arr + 12 * k + 4, lod_meshes[0 if lod0_only else min(k, len(lod_meshes) - 1)])
                    struct.pack_into(">I", F, arr + 12 * k + 8, 0xFFFF0000)
            elif n in ("BlendShapes", "Lidsopen", "Eyes_lodGroup") and not skip_hide:
                struct.pack_into(">h", F, bo + 6, 0)
        struct.pack_into(">I", F, t_off + 0x48, lod_meshes[0])
        struct.pack_into(">I", F, t_off + 4, pc_tree.hash)
        struct.pack_into(">I", F, _f(F, _f(F, t_off + 0xC)) + 8, pc_tree.hash)
    else:
        mesh_off = {}
        lod = make_mesh(levels[0], next(me for b in pc_tree.branches for me in b.meshes).name.split("|")[-1])
        t_off = B.alloc(bytes(F[dt.offset:dt.offset + 0x74]), 0x20)
        ptrs = B.alloc(b"\0" * (4 * len(pc_tree.branches)), 4)
        for bi, b in enumerate(pc_tree.branches):
            size = 0x18 if b.flags & 8 and not b.flags & 16 else 0x14
            o = B.alloc(b"\0" * size, 4)
            struct.pack_into(">hhhh", F, o, b.parent, b.child, b.sibling, b.flags & ~16)
            struct.pack_into(">II", F, o + 8, b.hash, B.s(b.name.split("|")[-1]))
            if size == 0x18:
                struct.pack_into(">I", F, o + 0x14, lod)
            struct.pack_into(">I", F, ptrs + 4 * bi, o)
        arrs = [B.alloc(b"".join(struct.pack(">4f", *(getattr(b, at) or (0, 0, 0, 1))) for b in pc_tree.branches), 0x10)
                for at in ("translation", "rotation", "scale")]
        struct.pack_into(">II", F, t_off, 0, pc_tree.hash)
        struct.pack_into(">I", F, t_off + 8, len(pc_tree.branches))
        struct.pack_into(">I", F, t_off + 0xC, ptrs)
        struct.pack_into(">3I", F, t_off + 0x10, *arrs)
        struct.pack_into(">I", F, t_off + 0x48, lod)
    if not skip_recipes:
        struct.pack_into(">I", F, t_off + 0x58, rec_hdr)
        struct.pack_into(">I", F, t_off + 0x5C, 0)
        struct.pack_into(">I", F, t_off + 0x60, rec_hdr + 4)
        struct.pack_into(">I", F, t_off + 0x64, n_rec)
        struct.pack_into(">I", F, t_off + 0x68, rec_off)
        struct.pack_into(">I", F, t_off + 0x6C, inv_off)
    _forest(B, t_off, report)
    out_sif, out_sig = w.finish()
    report.append("wrote %d bytes .sif, %d bytes .sig" % (len(out_sif), len(out_sig)))
    return out_sif, out_sig, report


def _al(n, a):
    return (n + a - 1) // a * a


def _forest(B, new_tree0, report):
    """Rewrite the forest's tree table, texture table and tag hash table for the PC model's tree hashes."""
    w, F = B.w, B.F
    pcf = B.pc.forests[0]
    # donor tree hash -> tree record, donor tag table
    ntree, tptr = _f(F, 0), _f(F, 4)
    dtree = {}
    for i in range(ntree):
        o = _f(F, tptr + 4 * i)
        dtree[_f(F, o + 4)] = o
    nh, hp = _f(F, 0x10), _f(F, 0x14)
    dtag = {}
    for i in range(nh):
        h, c, p = _f(F, hp + 12 * i), _f(F, hp + 12 * i + 4), _f(F, hp + 12 * i + 8)
        dtag[h] = [_f(F, p + 4 * k) for k in range(c)]
    # PC tag table
    pD = sifpc._fore(B.pc.sif)
    pF = pD[_f_le(pD, 4 + 8):]
    pnh, php = _f_le(pF, 16), _f_le(pF, 20)
    ptag = []
    for i in range(pnh):
        h, c, p = _f_le(pF, php + 12 * i), _f_le(pF, php + 12 * i + 4), _f_le(pF, php + 12 * i + 8)
        ptag.append((h, [_f_le(pF, p + 4 * k) for k in range(c)]))
    pc_hash = [t.hash for t in pcf.trees]
    assign = {B.pc_tree.hash: new_tree0}
    used = set()
    dobj = {t.hash: t for t in B.donor.trees}
    char_hash = B.donor_tree.hash

    def nmesh(h):
        return sum(len(b.meshes) for b in dobj[h].branches) if h in dobj else 99

    # Mii donor and a PC model with the same number of trees: map the trees by role (car, characters, effects ...) one to one, keeping the donor's own
    # records (relabelled with the PC hashes) so every hash the game looks up finds a tree of the right kind
    if B.donor_kind == "mii" and len(pcf.trees) == len(B.donor.trees) == 16:
        role = {0: 2, 1: 0, 2: 14, 3: 7, 4: 8, 5: 9, 6: 10, 7: 11, 8: 12, 9: 13, 10: 1, 11: 3, 12: 4, 13: 5, 14: 6, 15: 15}
        dlist = [t.hash for t in B.donor.trees]
        for pi, di in role.items():
            ph = pcf.trees[pi].hash
            if ph in assign:
                continue
            o = dtree[dlist[di]]
            struct.pack_into(">I", F, o + 4, ph)
            struct.pack_into(">I", F, _f(F, _f(F, o + 0xC)) + 8, ph)
            assign[ph] = o
    for h, lst in ptag:
        dl = [x for x in dtag.get(h, [])]
        for k, ph in enumerate(lst):
            if ph in assign:
                continue
            cand = None
            if k < len(dl) and dl[k] in dtree and dl[k] not in used and dl[k] != char_hash:
                cand = dl[k]
            if cand is None:
                pool = [x for x in dtree if x not in used and x != char_hash]
                pool.sort(key=nmesh)
                cand = pool[0] if pool else None
            if cand is None:
                report.append("no donor tree left for hash %08x (dropped)" % ph)
                continue
            used.add(cand)
            o = dtree[cand]
            struct.pack_into(">I", F, o + 4, ph)
            b0 = _f(F, _f(F, o + 0xC))
            struct.pack_into(">I", F, b0 + 8, ph)
            assign[ph] = o
    order = [pc_hash[i] for i in range(len(pc_hash)) if pc_hash[i] in assign]
    tt = B.alloc(b"".join(struct.pack(">I", assign[h]) for h in order), 4)
    # tag table
    tags = b""
    blocks = []
    tag_ptrs = []
    for h, lst in ptag:
        lst = [x for x in lst if x in assign]
        blocks.append((h, B.alloc(b"".join(struct.pack(">I", x) for x in lst), 4), len(lst)))
    tgt = B.alloc(b"".join(struct.pack(">3I", h, n, p) for h, p, n in blocks), 4)
    tp = _f(F, 0xC)
    tcount = _f(F, 8)
    old = [_f(F, tp + 4 * i) for i in range(tcount)]
    tex_tab = B.alloc(b"".join(struct.pack(">I", x) for x in old + B.new_tex), 4)
    struct.pack_into(">I", F, 0, len(order))
    struct.pack_into(">I", F, 4, tt)
    struct.pack_into(">I", F, 8, tcount + len(B.new_tex))
    struct.pack_into(">I", F, 0xC, tex_tab)
    struct.pack_into(">I", F, 0x10, len(blocks))
    struct.pack_into(">I", F, 0x14, tgt)
    struct.pack_into(">I", F, 0x1C, tex_tab)
    # forest name / hash in the block header
    name = pcf.name.encode() + b"\0"
    nm = B.alloc(name, 4)
    struct.pack_into(">II", B.w.head, 4, pcf.hash, 0x30 + nm)
    report.append("forest %s: %d trees, %d tag lists" % (pcf.name, len(order), len(blocks)))


def _f_le(b, o):
    return struct.unpack_from("<I", b, o)[0]
