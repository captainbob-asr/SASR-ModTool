"""PC (.zif/.zig) -> Wii (.sif/.sig) geometry conversion.

The Wii model is used as a template: every Wii primitive that has a PC primitive with the same tree / branch / mesh / material
gets its vertex arrays, display lists and bounds replaced by the PC geometry.  Everything else (skeleton, materials, textures,
state blobs, primitives without a PC counterpart) is kept as it is in the template.

Wii primitive record (relative to the primitive):
  +0x10 draw call count   +0x14 vertex count (both for display list 1)
  +0x38 .. +0x97 bounds (unskinned: OBB basis, centre, half extents, sphere)
  +0xF8/+0xFC display list 1 (size, pointer), +0x100/+0x104 display list 2 (position only), +0x110 vertex stream
Display list 1 vertex = [matrix byte, texture matrix byte] (skinned only) + one index per attribute descriptor.
Display list 2 vertex = [matrix byte] (skinned only) + position index (same width) + 0.
Skinned prims address matrices through 10 XF slots: op 0x20 loads a position matrix (recipe id -> slot*12), 0x30 the normal matrix
(slot*12 + 0x78).  A recipe is a 28 byte record in the tree's table: count, bone ids (pure bone = branch index, blends = index into
the pure list) and up to four weights.
"""
import struct

import numpy as np

from . import sif as S
from . import sifwii as W
from . import sifpc

SLOTS = 10


def _align(n, a):
    return (n + a - 1) // a * a


class Recipes:
    """Skin recipe table of one tree (blends of the pure bone matrices)."""

    def __init__(self, F, tree_off, branches):
        self.tree = tree_off
        self.count = W.be32(F, tree_off + 0x64)
        self.ptr = W.be32(F, tree_off + 0x68)
        self.raw = [bytes(F[self.ptr + 28 * i:self.ptr + 28 * i + 28]) for i in range(self.count)]
        self.header = bytes(F[W.be32(F, tree_off + 0x60):][:8]) if W.be32(F, tree_off + 0x60) else b"\0" * 8
        self.names = [b.name.split("|")[-1] for b in branches]
        self.pure = []                                    # branch index per pure entry
        self.pure_of_branch = {}
        self.entries = []                                 # [(pure ids, weights)]
        for i, r in enumerate(self.raw):
            cnt, a, b = struct.unpack_from(">3I", r)
            w = struct.unpack_from(">4f", r, 12)
            ids = [a >> 16, a & 0xFFFF, b >> 16, b & 0xFFFF][:cnt]
            if cnt == 1:
                self.pure_of_branch[ids[0]] = len(self.pure)
                self.pure.append(ids[0])
                self.entries.append(([len(self.pure) - 1], [1.0]))
            else:
                self.entries.append((ids, list(w[:cnt])))
        self.name_to_pure = {}
        for bi, pi in self.pure_of_branch.items():
            self.name_to_pure.setdefault(self.names[bi], pi)
        self.matrix = None
        self.added = 0
        self._cache = {}

    def _build(self):
        m = np.zeros((len(self.entries), len(self.pure)), np.float32)
        for i, (ids, w) in enumerate(self.entries):
            for k, x in zip(ids, w):
                if k < len(self.pure):
                    m[i, k] += x
        self.matrix = m

    def find(self, weights, tol, allow_new):
        """weights: {pure index: weight}.  Returns (recipe id, error)."""
        key = tuple(sorted((k, round(v, 3)) for k, v in weights.items()))
        if key in self._cache:
            return self._cache[key]
        if self.matrix is None or self.matrix.shape[0] != len(self.entries):
            self._build()
        v = np.zeros(len(self.pure), np.float32)
        for k, x in weights.items():
            v[k] = x
        err = np.abs(self.matrix - v).sum(1)
        best = int(err.argmin())
        if err[best] > tol and allow_new and len(weights) > 1:
            top = sorted(weights.items(), key=lambda kv: -kv[1])[:4]
            tot = sum(x for _, x in top)
            ids = [k for k, _ in top]
            w = [x / tot for _, x in top]
            self.entries.append((ids, w))
            self.added += 1
            self.matrix = None
            res = (len(self.entries) - 1, 0.0)
        else:
            res = (best, float(err[best]))
        self._cache[key] = res
        return res

    def record(self, ids, w):
        cnt = len(ids)
        if cnt == 1:
            a, b = (self.pure[ids[0]] << 16) | 0xFFFE, (0x5491 << 16) | 0xB989
        else:
            ii = list(ids) + [0x5491, 0xB989][:0]
            a = (ids[0] << 16) | ids[1]
            i2 = ids[2] if cnt > 2 else 0x5491
            i3 = ids[3] if cnt > 3 else 0xB989
            b = (i2 << 16) | i3
        ww = list(w) + [0.0] * (4 - len(w))
        return struct.pack(">3I4f", cnt, a, b, *ww)


def stripify(tris):
    """Greedy triangle strips.  Returns (strips, single triangles); decoding follows GX strip winding."""
    n = len(tris)
    edge = {}
    for t, (a, b, c) in enumerate(tris):
        for e in ((a, b), (b, c), (c, a)):
            edge.setdefault(e, []).append(t)
    used = [False] * n
    strips, singles = [], []

    def third(t, u, v):
        a, b, c = tris[t]
        if (a, b) == (u, v):
            return c
        if (b, c) == (u, v):
            return a
        return b

    def extend(s, mark):
        while True:
            j = len(s) - 2
            u, v = s[-2], s[-1]
            key = (u, v) if j % 2 == 0 else (v, u)
            nxt = None
            for t in edge.get(key, ()):
                if not used[t] and t not in mark:
                    nxt = t
                    break
            if nxt is None:
                return
            mark.add(nxt)
            s.append(third(nxt, *key))

    for t in range(n):
        if used[t]:
            continue
        a, b, c = tris[t]
        best = None
        for rot in ((a, b, c), (b, c, a), (c, a, b)):
            s = list(rot)
            mark = {t}
            extend(s, mark)
            if best is None or len(s) > len(best[0]):
                best = (s, mark)
        s, mark = best
        for x in mark:
            used[x] = True
        if len(s) == 3:
            singles.append(tuple(s))
        else:
            strips.append(s)
    return strips, singles


class Writer:
    def __init__(self, sif_buf, sig_buf, log=None, data_offset=0x30):
        self.log = log or (lambda *a: None)
        self.sif = bytes(sif_buf)
        base = 0                                    # a track .sif starts with TRAK (+RELO) blocks before its FORE block
        while self.sif[base:base + 4] != b"FORE":
            if base + 16 > len(self.sif) or struct.unpack_from(">I", self.sif, base + 12)[0] != 0x44332211 \
                    or struct.unpack_from(">I", self.sif, base + 4)[0] < 16:
                raise ValueError("Wii .sif has no FORE block")
            base += struct.unpack_from(">I", self.sif, base + 4)[0]
        self.pre = self.sif[:base]
        size, size2, _ = struct.unpack_from(">III", self.sif, base + 4)
        self.size, self.size2 = size, size2
        D = self.sif[base + 16:base + size]
        self.head = D[:data_offset]                 # everything before the forest being edited
        self.F = bytearray(D[data_offset:])
        self.old_len = len(D)
        self.tail = self.sif[base + size:]
        self.G = bytearray(sig_buf)
        self.model = S.load(self.sif, bytes(sig_buf), platform="wii")
        self.recipes = {}

    # -- allocation ------------------------------------------------------------------------------------------------
    def alloc_f(self, data, align=0x20):
        pad = _align(len(self.F), align) - len(self.F)
        self.F.extend(b"\0" * pad)
        off = len(self.F)
        self.F.extend(data)
        return off

    def alloc_g(self, data, align=0x20):
        pad = _align(len(self.G), align) - len(self.G)
        self.G.extend(b"\0" * pad)
        off = len(self.G)
        self.G.extend(data)
        return off

    def pf(self, fmt, off, *v):
        struct.pack_into(fmt, self.F, off, *v)

    def f32(self, off):
        return W.be32(self.F, off)

    # -- output ----------------------------------------------------------------------------------------------------
    def finish(self):
        for rc in self.recipes.values():
            if rc.added:
                data = rc.header + b"".join(rc.record(i, w) for i, w in rc.entries[:rc.count]) \
                    + b"".join(rc.record(i, w) for i, w in rc.entries[rc.count:])
                off = self.alloc_f(data)
                self.pf(">I", rc.tree + 0x60, off)
                self.pf(">I", rc.tree + 0x64, len(rc.entries))
                self.pf(">I", rc.tree + 0x68, off + 8)
        D = bytearray(self.head) + self.F
        grown = len(D) - self.old_len
        size2 = self.size2 + grown
        size = _align(16 + len(D), 0x80)
        D.extend(b"\0" * (size - 16 - len(D)))
        head = b"FORE" + struct.pack(">III", size, size2, 0x44332211)
        return self.pre + head + bytes(D) + self.tail, bytes(self.G)


def _quant_s16(a, frac):
    return np.clip(np.rint(a * (1 << frac)), -32768, 32767).astype(">i2")


def _best_frac(maxabs, lo=0, hi=15):
    f = hi
    while f > lo and maxabs * (1 << f) > 32767:
        f -= 1
    return f


def _pack_array(q, stride, offset):
    n = q.shape[0]
    raw = np.ascontiguousarray(q).view(np.uint8).reshape(n, -1)
    out = np.zeros((n, stride), np.uint8)
    out[:, offset:offset + raw.shape[1]] = raw
    return out.tobytes()


def _unique(q):
    u, inv = np.unique(q, axis=0, return_inverse=True)
    return u, inv.reshape(-1)


class PrimitiveResult:
    def __init__(self):
        self.ok = False
        self.reason = ""
        self.tris = 0
        self.verts = 0


def rebuild_primitive(w, prim_off, g, recipes, tol=0.12, allow_new=True, gpu_off=0):
    """Replace the geometry of the Wii primitive at prim_off.  g = dict(P, N, UV, tris, skin (per vertex recipe weights) )."""
    res = PrimitiveResult()
    F = w.F
    vs = W.be32(F, prim_off + 0x110)
    if not vs:
        res.reason = "no vertex stream"
        return res
    ai = W.be32(F, vs + 4)
    attrs = []
    for j in range(16):
        e = bytes(F[ai + 16 * j:ai + 16 * j + 16])
        if e[0] == 0x0F:
            break
        attrs.append(dict(j=j, usage=e[0], idx=e[1], gxidx=e[2], ncomp=e[5], stype=e[7], stride=e[8], offset=e[9], frac=e[10]))
    usages = [a["usage"] for a in attrs]
    if any(u not in (0, 1, 2, 3, 4, 6, 10, 11) for u in usages):
        res.reason = "unsupported vertex attribute %s" % sorted(set(usages))
        return res
    skinned = 0 in usages
    pos_a = next((a for a in attrs if a["usage"] in (2, 3, 4)), None)
    col_a = next((a for a in attrs if a["usage"] == 10), None)
    nrm_a = next((a for a in attrs if a["usage"] == 6), None)
    uv_as = [a for a in attrs if a["usage"] == 11]
    if pos_a is None:
        res.reason = "no position attribute"
        return res
    P = np.asarray(g["P"], np.float32)
    n = len(P)
    tris = np.asarray(g["tris"], np.int64).reshape(-1, 3)
    if skinned and g.get("rec") is None:
        res.reason = "PC primitive has no skin"
        return res
    if not skinned and g.get("rec") is not None and False:
        pass
    # quantised attribute arrays (each de-duplicated on its own)
    arrays = {}
    if pos_a["stype"] == 3:
        f = _best_frac(float(np.abs(P).max()) if n else 0.0)
        q = _quant_s16(P, f)
        pos_a["new_frac"] = f
    elif pos_a["stype"] == 4:
        q = P.astype(">f4")
        pos_a["new_frac"] = 0
    else:
        res.reason = "unsupported position type"
        return res
    arrays["pos"] = _unique(q)
    N = g.get("N")
    if nrm_a is not None:
        if N is None:
            N = np.tile(np.array([0, 1, 0], np.float32), (n, 1))
        nn = np.asarray(N, np.float32)
        ln = np.linalg.norm(nn, axis=1, keepdims=True)
        ln[ln == 0] = 1
        arrays["nrm"] = _unique(np.clip(np.rint(nn / ln * 64), -127, 127).astype(np.int8))
        nrm_a["new_frac"] = 6
    UV = g.get("UV")
    if uv_as:
        uv = np.zeros((n, 2), np.float32) if UV is None else np.asarray(UV, np.float32)
        fu = _best_frac(float(np.abs(uv).max()) if n else 0.0, hi=9)
        qu = _quant_s16(uv, fu)
        for k, a in enumerate(uv_as):
            arrays["uv%d" % k] = _unique(qu)
            a["new_frac"] = fu
    if col_a is not None:
        C = g.get("C")
        C = np.full((n, 4), 255, np.uint8) if C is None else np.asarray(C, np.uint8).reshape(n, 4)
        arrays["col"] = _unique(C)
        col_a["new_frac"] = 0
    # vertex identity
    cols = [arrays["pos"][1]]
    cols.append(arrays["nrm"][1] if nrm_a is not None else np.zeros(n, np.int64))
    cols.append(arrays["uv0"][1] if uv_as else np.zeros(n, np.int64))
    rec = np.asarray(g["rec"], np.int64) if skinned else np.zeros(n, np.int64)
    cols.append(rec)
    cols.append(arrays["col"][1] if col_a is not None else np.zeros(n, np.int64))
    key = np.stack(cols, 1)
    uk, vinv = _unique(key)
    vinv = vinv.astype(np.int64)
    tri = vinv[tris]
    keep = (tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])
    tri = tri[keep]
    if not len(tri):
        res.reason = "no triangles"
        return res
    # index widths
    widths = {}
    for a in attrs:
        if a["usage"] in (2, 3, 4):
            cnt = len(arrays["pos"][0])
        elif a["usage"] == 10:
            cnt = len(arrays["col"][0])
        elif a["usage"] == 6:
            cnt = len(arrays["nrm"][0])
        elif a["usage"] == 11:
            cnt = len(arrays["uv%d" % uv_as.index(a)][0])
        else:
            continue
        widths[a["j"]] = 1 if cnt <= 256 else 2
        if cnt > 65535:
            res.reason = "too many unique attribute values (%d)" % cnt
            return res

    def vbytes(vid, slot):
        out = bytearray()
        row = uk[vid]
        for a in attrs:
            u = a["usage"]
            if u == 0:
                out.append(slot * 3)
            elif u == 1:
                out.append(0x1E + slot * 3)
            elif u in (2, 3, 4):
                out += int(row[0]).to_bytes(widths[a["j"]], "big")
            elif u == 10:
                out += int(row[4]).to_bytes(widths[a["j"]], "big")
            elif u == 6:
                out += int(row[1]).to_bytes(widths[a["j"]], "big")
            elif u == 11:
                out += int(row[2]).to_bytes(widths[a["j"]], "big")
        return bytes(out)

    pw = widths[pos_a["j"]]

    def vbytes2(vid, slot):
        out = bytearray()
        if skinned:
            out.append(slot * 3)
        out += int(uk[vid][0]).to_bytes(pw, "big")
        out.append(0)
        return bytes(out)

    dl1, dl2 = bytearray(), bytearray()
    ndraw = 0
    nvert = 0

    def draw(kind, verts, slots):
        nonlocal ndraw, nvert
        for dl, fn in ((dl1, vbytes), (dl2, vbytes2)):
            if dl is dl2 and not has_dl2:
                continue
            dl.append(kind)
            dl += struct.pack(">H", len(verts))
            for v in verts:
                dl += fn(v, slots.get(v, 0))
        ndraw += 1
        nvert += len(verts)

    has_dl2 = W.be32(F, prim_off + 0x100) != 0
    if not skinned:
        strips, singles = stripify([tuple(t) for t in tri.tolist()])
        for s in strips:
            draw(0x98, s, {})
        if singles:
            flat = [v for t in singles for v in t]
            draw(0x90, flat, {})
    else:
        order = sorted(range(len(tri)), key=lambda i: tuple(sorted(set(int(uk[v][3]) for v in tri[i]))))
        batches, cur, need = [], [], set()
        for i in order:
            r = set(int(uk[v][3]) for v in tri[i])
            if len(need | r) > SLOTS:
                batches.append((cur, need))
                cur, need = [], set()
            cur.append(i)
            need |= r
        if cur:
            batches.append((cur, need))
        resident = {}                                    # slot -> recipe id
        for idxs, need in batches:
            slot_of = {r: s for s, r in resident.items() if r in need}
            free = [s for s in range(SLOTS) if s not in slot_of.values()]
            for r in sorted(need):
                if r not in slot_of:
                    s = free.pop(0)
                    slot_of[r] = s
                    resident[s] = r
                    for dl, normal in ((dl1, True), (dl2, False)):
                        if dl is dl2 and not has_dl2:
                            continue
                        dl += bytes([0x20]) + struct.pack(">HH", r, 0xB000 | (s * 12))
                        if normal:
                            dl += bytes([0x30]) + struct.pack(">HH", r, 0xB000 | (0x78 + s * 12))
            vslot = {}
            for i in idxs:
                for v in tri[i]:
                    vslot[int(v)] = slot_of[int(uk[v][3])]
            strips, singles = stripify([tuple(tri[i]) for i in idxs])
            for s in strips:
                draw(0x98, s, vslot)
            if singles:
                draw(0x90, [v for t in singles for v in t], vslot)
    for dl in (dl1, dl2):
        dl.extend(b"\0" * (_align(len(dl), 0x20) - len(dl)))
    # write arrays to the .sig
    for a in attrs:
        u = a["usage"]
        if u in (2, 3, 4):
            data, stype = arrays["pos"][0], pos_a["stype"]
        elif u == 10:
            data = arrays["col"][0]
        elif u == 6:
            data = arrays["nrm"][0]
        elif u == 11:
            data = arrays["uv%d" % uv_as.index(a)][0]
        else:
            continue
        ptr = w.alloc_g(_pack_array(data, a["stride"], a["offset"]))
        base = ai + 16 * a["j"]
        w.pf(">B", base + 1, widths[a["j"]])
        w.pf(">B", base + 2, 2 if widths[a["j"]] == 1 else 3)
        w.pf(">B", base + 10, a["new_frac"])
        w.pf(">I", base + 12, ptr - gpu_off)
    off1 = w.alloc_f(bytes(dl1))
    w.pf(">II", prim_off + 0xF8, len(dl1), off1)
    if has_dl2:
        off2 = w.alloc_f(bytes(dl2))
        w.pf(">II", prim_off + 0x100, len(dl2), off2)
    w.pf(">II", prim_off + 0x10, ndraw, nvert)
    if not skinned:
        lo, hi = P.min(0), P.max(0)
        c, h = (lo + hi) / 2, (hi - lo) / 2
        r = float(np.linalg.norm(P - c, axis=1).max())
        vals = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, c[0], c[1], c[2], 1, h[0], h[1], h[2], r, c[0], c[1], c[2], r]
        w.pf(">24f", prim_off + 0x38, *vals)
    res.ok = True
    res.tris = len(tri)
    res.verts = len(uk)
    return res


# -- model level ---------------------------------------------------------------------------------------------------------
def _walk(model):
    """{(tree idx, branch name, branch occurrence, mesh name): [(mesh, branch, tree)]} in file order."""
    out = {}
    for fo in model.forests:
        for ti, t in enumerate(fo.trees):
            occ = {}
            for b in t.branches:
                bn = b.name.split("|")[-1]
                k = occ.get(bn, 0)
                occ[bn] = k + 1
                for me in b.meshes:
                    out.setdefault((ti, bn, k), []).append((me, b, t))
    return out


def _skin_recipes(prim, mesh, pc_tree, rc, tol, allow_new, stats):
    n = len(prim.positions)
    rec = np.zeros(n, np.int64)
    if prim.skin is None:
        return rec
    names = []
    for bi in mesh.bone_indices:
        names.append(pc_tree.branches[bi].name.split("|")[-1] if 0 <= bi < len(pc_tree.branches) else "")
    for i in range(n):
        wts = {}
        for wv, pi in prim.skin[i]:
            if wv == 0 or pi >= len(names):
                continue
            pu = rc.name_to_pure.get(names[pi])
            if pu is None:
                stats["unmapped"] = stats.get("unmapped", 0) + 1
                continue
            wts[pu] = wts.get(pu, 0.0) + wv / 255.0
        if not wts:
            wts = {0: 1.0} if prim.skin[i][0][0] == 0 else {}
            if not wts:
                wts = {0: 1.0}
        tot = sum(wts.values())
        wts = {k: v / tot for k, v in wts.items()}
        rid, err = rc.find(wts, tol, allow_new)
        rec[i] = rid
        stats["err"] = max(stats.get("err", 0.0), err)
    return rec


def convert(zif, zig, sif_buf, sig_buf, lod_shift=0, tol=0.12, allow_new=True, log=None):
    """Return (new .sif, new .sig, report lines)."""
    log = log or (lambda *a: None)
    pc = sifpc.load(zif, zig)
    w = Writer(sif_buf, sig_buf, log)
    pcw = _walk(pc)
    wiiw = _walk(w.model)
    report = []
    done = skipped = 0
    tris_before = tris_after = 0
    wtrees = {}
    for fo in w.model.forests:
        for ti, t in enumerate(fo.trees):
            wtrees[ti] = t
    for key, wl in wiiw.items():
        pl = pcw.get(key)
        if not pl:
            continue
        # PC meshes by name, or by position with an optional LOD shift
        pnames = {m.name.split("|")[-1]: m for m, _, _ in pl}
        for mi, (wm, wb, wt) in enumerate(wl):
            wn = wm.name.split("|")[-1]
            pm = pnames.get(wn) if lod_shift == 0 else None
            if pm is None:
                j = mi + lod_shift
                if 0 <= j < len(pl):
                    pm = pl[j][0]
            if pm is None:
                continue
            pc_tree = pl[0][2]
            rc = w.recipes.get(wt.offset)
            if rc is None:
                rc = w.recipes[wt.offset] = Recipes(w.F, wt.offset, wt.branches)
            usedp = set()
            for wp in wm.primitives:
                if wp.positions is None or wp.material is None:
                    continue
                cand = [(i, pp) for i, pp in enumerate(pm.primitives)
                        if i not in usedp and pp.positions is not None and pp.material is not None
                        and pp.material.name == wp.material.name]
                if not cand:
                    skipped += 1
                    report.append("skip %s/%s: no PC primitive with material %s" % (wn, key[1], wp.material.name))
                    continue
                i, pp = cand[0]
                usedp.add(i)
                stats = {}
                wskin = wp.skin is not None
                if wskin != (pp.skin is not None):
                    skipped += 1
                    report.append("skip %s/%s/%s: skinning differs" % (wn, key[1], wp.material.name))
                    continue
                rec = _skin_recipes(pp, pm, pc_tree, rc, tol, allow_new, stats) if wskin else None
                g = dict(P=pp.positions, N=pp.normals, UV=None if pp.uvs is None else np.asarray(pp.uvs, np.float64) * [1, -1] + [0, 1],
                         tris=pp.indices, rec=rec)       # V is flipped between PC and Wii
                before = len(wp.indices) // 3
                r = rebuild_primitive(w, wp.offset, g, rc, tol, allow_new)
                if r.ok:
                    done += 1
                    tris_before += before
                    tris_after += r.tris
                    report.append("%s/%s/%s: %d -> %d triangles" % (key[1], wn, wp.material.name, before, r.tris))
                else:
                    skipped += 1
                    report.append("skip %s/%s/%s: %s" % (key[1], wn, wp.material.name, r.reason))
    added = sum(rc.added for rc in w.recipes.values())
    out_sif, out_sig = w.finish()
    report.append("converted %d primitives (%d skipped), triangles %d -> %d, new skin blends %d"
                  % (done, skipped, tris_before, tris_after, added))
    return out_sif, out_sig, report
