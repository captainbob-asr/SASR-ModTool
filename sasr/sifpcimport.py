"""Write edited OBJ geometry back into a copy of a PC (Arcade) .zif/.zig model.

Two cases, like sif-import for the Wii:
  * same vertex count and order as the export: only the changed vertices (position / normal / UV) are rewritten in place
  * a differently shaped mesh for an exported object: its primitives are rebuilt from the OBJ (materials decide which primitive
    gets which faces, skin weights come from the nearest vertices of the original mesh, tangents are recomputed)
PC vertices are Direct3D 9 vertex buffers in the .zig (indices are u16), so a rebuilt primitive simply gets new buffers appended
to the .zig and its counts / offsets updated.
"""
import glob
import os
import re
import struct

import numpy as np

from . import sif as S
from . import sifpc
from . import sifwiiimport as WI

u32 = sifpc.u32


class PCFile:
    """A .zif/.zig pair whose forests can grow: new data is appended to the forest (or the .zig) and everything after it moves."""

    def __init__(self, zif, zig):
        self.zif = zif if sifpc.is_pc(zif) else struct.pack("<I", len(zif)) + zif
        self.G = bytearray(zig[4:] if sifpc.is_pc(zig) else zig)
        self.chunks = []
        o = 4
        while o + 16 <= len(self.zif):
            tag = self.zif[o:o + 4]
            size, s2, marker = struct.unpack_from("<III", self.zif, o + 4)
            if marker != 0x44332211 or size < 16:
                break
            self.chunks.append([tag, size, s2, marker, self.zif[o + 16:o + size]])
            o += size
        fc = next((c for c in self.chunks if c[0] == b"FORE"), None)
        if fc is None:
            raise ValueError("no FORE chunk - is this a PC .zif?")
        self.fore = fc
        D = fc[4]
        self.nf = u32(D, 0)
        self.ents = [list(struct.unpack_from("<4I", D, 4 + 16 * i)) for i in range(self.nf)]
        self.head_size = min(e[2] for e in self.ents)
        names_start = min(e[1] for e in self.ents)
        ends = [e[2] for e in self.ents[1:]] + [names_start]
        order = sorted(range(self.nf), key=lambda i: self.ents[i][2])
        self.F = [None] * self.nf
        for k, i in enumerate(order):
            end = self.ents[order[k + 1]][2] if k + 1 < len(order) else names_start
            self.F[i] = bytearray(D[self.ents[i][2]:end])
        self.order = order
        self.names = D[names_start:]
        self.names_start = names_start
        self.head = D[:self.head_size]
        self.new_tex = {}
        self.model = sifpc.load(self.zif, bytes(zig[4:] if sifpc.is_pc(zig) else zig))

    def alloc_f(self, fi, data, align=0x10):
        F = self.F[fi]
        F.extend(b"\0" * ((-len(F)) % align))
        off = len(F)
        F.extend(data)
        return off

    def alloc_g(self, data, align=0x10):
        self.G.extend(b"\0" * ((-len(self.G)) % align))
        off = len(self.G)
        self.G.extend(data)
        return off

    def finish(self):
        pos = self.head_size
        new_doff = {}
        for i in self.order:
            F = self.F[i]
            F.extend(b"\0" * ((-len(F)) % 0x10))
            new_doff[i] = pos
            pos += len(F)
        names_pos = pos
        head = bytearray(self.head)
        struct.pack_into("<I", head, 0, self.nf)
        for i, e in enumerate(self.ents):
            struct.pack_into("<IIII", head, 4 + 16 * i, e[0], e[1] - self.names_start + names_pos, new_doff[i], e[3])
        D = bytes(head) + b"".join(bytes(self.F[i]) for i in self.order) + self.names
        out = bytearray(struct.pack("<I", 0))
        for tag, size, s2, marker, body in self.chunks:
            if tag == b"FORE":
                data = D + b"\0" * ((-(16 + len(D))) % 0x80)
                size_new = 16 + len(data)
                s2_new = s2 - size + size_new
            else:
                data, size_new, s2_new = body, size, s2
            out += tag + struct.pack("<III", size_new, s2_new, marker) + data
        out[0:4] = struct.pack("<I", len(out) - 4)
        return bytes(out), struct.pack("<I", len(self.G)) + bytes(self.G)


# ----------------------------------------------------------------------------------------------------------------------
_SIZE = {1: 8, 2: 12, 3: 16, 4: 4, 5: 4, 8: 4, 15: 4, 16: 8}


def _put(row_view, eo, typ, vals):
    """Write one element for all vertices. row_view: (n, stride) uint8; vals (n, k) float (or uint8 for 5/8)."""
    n = row_view.shape[0]
    if typ == 16:
        h = np.zeros((n, 4), "<f2")
        h[:, :vals.shape[1]] = vals
        row_view[:, eo:eo + 8] = h.view(np.uint8).reshape(n, 8)
    elif typ == 15:
        h = np.ascontiguousarray(vals[:, :2]).astype("<f2")
        row_view[:, eo:eo + 4] = h.view(np.uint8).reshape(n, 4)
    elif typ == 2:
        row_view[:, eo:eo + 12] = np.ascontiguousarray(vals[:, :3]).astype("<f4").view(np.uint8).reshape(n, 12)
    elif typ in (5, 8, 4):
        row_view[:, eo:eo + 4] = np.asarray(vals, np.uint8).reshape(n, 4)


def _tangents(P, N, UV, tris):
    n = len(P)
    t = np.zeros((n, 3))
    b = np.zeros((n, 3))
    for a, b_, c in tris.reshape(-1, 3):
        e1, e2 = P[b_] - P[a], P[c] - P[a]
        d1, d2 = UV[b_] - UV[a], UV[c] - UV[a]
        det = d1[0] * d2[1] - d2[0] * d1[1]
        if abs(det) < 1e-12:
            continue
        r = 1.0 / det
        tv = (e1 * d2[1] - e2 * d1[1]) * r
        bv = (e2 * d1[0] - e1 * d2[0]) * r
        for k in (a, b_, c):
            t[k] += tv
            b[k] += bv
    t = t - N * (N * t).sum(1, keepdims=True)
    ln = np.linalg.norm(t, axis=1, keepdims=True)
    bad = ln[:, 0] < 1e-9
    t[bad] = np.cross(N[bad], [0.0, 1.0, 0.0] if True else None)
    ln = np.linalg.norm(t, axis=1, keepdims=True)
    ln[ln == 0] = 1
    t = t / ln
    sign = np.where((np.cross(N, t) * b).sum(1) < 0, 1.0, -1.0)     # the game stores the opposite sign of the usual convention
    return t, sign


def _bounds(P):
    lo, hi = P.min(0), P.max(0)
    c, h = (lo + hi) / 2, (hi - lo) / 2
    r = float(np.linalg.norm(P - c, axis=1).max())
    return np.array([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, c[0], c[1], c[2], 1, h[0], h[1], h[2], r, c[0], c[1], c[2], r], "<f4")


def rebuild_primitive(pc, fi, prim, P, N, UV, tris, skin=None, keep_bounds=False):
    """Replace the geometry of one PC primitive. skin: (n, 4, 2) uint8 (weight, palette index) or None."""
    src = prim.pc_src
    F = pc.F[fi]
    n = len(P)
    if n > 65535:
        raise ValueError("a primitive needs %d vertices; the PC format allows 65535" % n)
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    stride = src["stride"]
    V = np.zeros((n, stride), np.uint8)
    els = src["els"]
    N = np.asarray(N, np.float64)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    ln[ln == 0] = 1
    N = N / ln
    UV = np.asarray(UV, np.float64)
    Pf = np.asarray(P, np.float64)
    if not src["decl_skinned"]:
        V[:, 0:12] = Pf.astype("<f4").view(np.uint8).reshape(n, 12)
    if (3, 0) in els:
        eo, typ = els[(3, 0)]
        _put(V, eo, typ, np.concatenate([N, np.ones((n, 1))], 1))
    if (6, 0) in els:
        eo, typ = els[(6, 0)]
        t, sg = _tangents(Pf, N, UV, tris)
        _put(V, eo, typ, np.concatenate([t, sg[:, None]], 1))
    if (5, 0) in els:
        eo, typ = els[(5, 0)]
        if typ == 16:
            # second UV set = first one scaled by a per-primitive constant (detail tiling)
            old = prim.uvs
            k = 1.0
            if old is not None and len(old):
                oldv = np.frombuffer(bytes(pc.G[src["vo"]:src["vo"] + src["stride"] * src["vc"]]), np.uint8).reshape(src["vc"], stride)
                h = np.ascontiguousarray(oldv[:, eo:eo + 8]).view("<f2").reshape(-1, 4).astype(np.float64)
                m = np.abs(h[:, 0]) > 0.05
                if m.any():
                    k = float(np.median(h[m, 2] / h[m, 0]))
            _put(V, eo, 16, np.concatenate([UV, UV * k], 1))
        else:
            _put(V, eo, typ, UV)
    if (10, 0) in els:
        eo, typ = els[(10, 0)]
        V[:, eo:eo + 4] = 255
    if (1, 0) in els and (2, 0) in els:
        wo, io = els[(1, 0)][0], els[(2, 0)][0]
        w = np.zeros((n, 4), np.uint8)
        ix = np.zeros((n, 4), np.uint8)
        if skin is not None:
            w, ix = skin[:, :, 0], skin[:, :, 1]
        else:
            w[:, 0] = 255
        V[:, wo:wo + 4] = w
        V[:, io:io + 4] = ix
    vo = pc.alloc_g(V.tobytes())
    io = pc.alloc_g(tris.reshape(-1).astype("<u2").tobytes())
    gpu = pc.model.forests[fi].gpu_offset                  # offsets in the records are relative to the forest's .zig data
    F[src["vs"] + 0x10:src["vs"] + 0x18] = struct.pack("<II", n, vo - gpu)
    F[prim.offset + 0x8C:prim.offset + 0x94] = struct.pack("<II", len(tris) * 3, io - gpu)
    if src["decl_skinned"]:
        pst = src["pstride"]
        arr = np.zeros((n, pst // 4), "<f4")
        arr[:, :3] = Pf
        po = pc.alloc_f(fi, arr.tobytes())
        F[src["vs"] + 0x20:src["vs"] + 0x24] = struct.pack("<I", po)
    # Bounding volumes: the game culls with them, and the originals of many PC models are much larger than the vertices
    # (skinned / animated parts); a tight box made from the new vertices made such models vanish for a moment while their
    # animation moved them.  So the old volume is kept unless the new geometry's sphere is bigger than it.
    if not keep_bounds:
        new = _bounds(Pf)
        old = np.frombuffer(bytes(F[prim.offset:prim.offset + 0x60]), "<f4")
        if not (np.isfinite(old).all() and old[23] >= new[23] and old[23] > 0):
            F[prim.offset:prim.offset + 0x60] = new.tobytes()
    return len(tris)


# ----------------------------------------------------------------------------------------------------------------------
def import_obj(zif_path, zig_path, folder, out_zif, out_zig, all_lods=False, tol=2e-5, log=print, max_tex=1024, keep_normal_maps=False, flip_v=False):
    zif_buf = open(zif_path, "rb").read()
    zig_buf = open(zig_path, "rb").read()
    pc = PCFile(zif_buf, zig_buf)
    model = pc.model
    stem_re = re.compile(r"(?:_forest(\d+))?_tree(\d+)\.obj$", re.I)
    files = sorted(f for f in glob.glob(os.path.join(folder, "*.obj")) if stem_re.search(f))
    if not files:
        raise ValueError("no *_treeNN.obj files in %s" % folder)
    changed = 0
    for path in files:
        mm = stem_re.search(path)
        fi = int(mm.group(1) or 0)
        fo = model.forests[fi]
        ti = int(mm.group(2))
        if ti >= len(fo.trees):
            raise ValueError("%s: no tree %d" % (os.path.basename(path), ti))
        al = all_lods
        groups = S.tree_groups(fo.trees[ti], al)
        objs, GL = WI._parse_obj(path, raw_v=True)          # PC stores V the other way round from Wii
        _sc = os.path.splitext(path)[0] + ".skin.npz"       # optional: own skin weights per OBJ vertex (Big branch ids + weights)
        if os.path.exists(_sc):
            _z = np.load(_sc)
            GL["ext_skin"] = (np.asarray(_z["ids"], np.int64), np.asarray(_z["w"], np.float64))
        by_bidx = {}
        for ob in objs:
            by_bidx.setdefault(ob[0], []).append(ob)
        pairs = []
        for g in groups:
            lst = by_bidx.get(g[1])
            if lst:
                pairs.append((g, lst.pop(0)))
        if not pairs:
            _fb = S.single_object_fallback(fo.trees[ti], objs, log)
            if _fb:
                groups, pairs = _fb
                al = True
        if not pairs:
            raise ValueError("%s: none of its objects match this model: object names must end in the branch number of the exported ones (_2 ...), or the OBJ may hold ONE object, which then replaces the tree's main mesh; otherwise re-export into an empty folder" % os.path.basename(path))
        nedit = 0
        for (gname, bidx, prims), (obidx, oprims) in pairs:
            total = sum(len(p.positions) for p in prims)
            if len(oprims["v"]) != total:
                if oprims["faces"]:
                    o_, G_ = _flip_v_copy(oprims, GL) if flip_v else (oprims, GL)     # flip_v only for the replaced meshes: the others keep their own UVs
                    log(_replace_mesh(pc, fi, fo.trees[ti], bidx, gname, prims, o_, G_, groups, path, al, max_tex, keep_normal_maps))
                    changed += 1
                    continue
                raise ValueError("%s: object %s has %d vertices, expected %d" % (os.path.basename(path), gname, len(oprims["v"]), total))
            pos0 = 0
            G = pc.G
            F = pc.F[fi]
            for p in prims:
                n = len(p.positions)
                op = {k: (v[pos0:pos0 + n] if len(v) == total else []) for k, v in oprims.items()}
                pos0 += n
                src = p.pc_src
                newP = np.asarray(op["v"], np.float64)
                bad = np.where(np.abs(newP - np.asarray(p.positions, np.float64)).max(1) > tol)[0]
                for i in bad:
                    if src["decl_skinned"]:
                        o = src["pos_ptr"] + i * src["pstride"]
                        F[o:o + 12] = newP[i].astype("<f4").tobytes()
                    else:
                        o = src["vo"] + i * src["stride"]
                        G[o:o + 12] = newP[i].astype("<f4").tobytes()
                nedit += len(bad)
                if p.normals is not None and len(op["vn"]) == n and (3, 0) in src["els"]:
                    nv = np.asarray(op["vn"], np.float64)
                    ln = np.linalg.norm(nv, axis=1, keepdims=True)
                    ln[ln == 0] = 1
                    nv = nv / ln
                    on = np.asarray(p.normals, np.float64)
                    lo_ = np.linalg.norm(on, axis=1, keepdims=True)
                    lo_[lo_ == 0] = 1
                    badn = np.where(np.abs(nv - on / lo_).max(1) > 2e-3)[0]
                    eo, typ = src["els"][(3, 0)]
                    for i in badn:
                        o = src["vo"] + i * src["stride"] + eo
                        G[o:o + 6] = nv[i].astype("<f2").tobytes()
                    nedit += len(badn)
                if p.uvs is not None and len(op["vt"]) == n and (5, 0) in src["els"]:
                    uv = np.asarray(op["vt"], np.float64)
                    badu = np.where(np.abs(uv - np.asarray(p.uvs, np.float64)).max(1) > 2e-3)[0]
                    eo, typ = src["els"][(5, 0)]
                    for i in badu:
                        o = src["vo"] + i * src["stride"] + eo
                        old = np.frombuffer(bytes(G[o:o + (8 if typ == 16 else 4)]), "<f2").astype(np.float64)
                        k = 1.0
                        if typ == 16 and abs(old[0]) > 0.05:
                            k = old[2] / old[0]
                        h = np.zeros(4 if typ == 16 else 2, "<f2")
                        h[:2] = uv[i]
                        if typ == 16:
                            h[2:4] = uv[i] * k
                        G[o:o + h.nbytes] = h.tobytes()
                    nedit += len(badu)
        if nedit:
            log("%s: %d vertex value(s) rewritten" % (os.path.basename(path), nedit))
            changed += nedit
    for fi in range(pc.nf):
        _register_textures(pc, fi)
    o1, o2 = pc.finish()
    open(out_zif, "wb").write(o1)
    open(out_zig, "wb").write(o2)
    return changed


# ----------------------------------------------------------------------------------------------------------------------
def _new_texture(pc, fi, png, template, max_tex):
    """Append a DDS (DXT1 or DXT5 as the template texture, with mip maps) and its texture record; returns the record offset."""
    from PIL import Image
    from . import x360pcmodel as X
    F = pc.F[fi]
    tfmt = 0
    gpu = pc.model.forests[fi].gpu_offset
    ddo = u32(F, template + 8) + gpu
    if bytes(pc.G[ddo:ddo + 4]) == b"DDS ":
        tfmt = {b"DXT1": X.FMT_DXT1, b"DXT3": X.FMT_DXT5, b"DXT5": X.FMT_DXT5}.get(bytes(pc.G[ddo + 84:ddo + 88]), X.FMT_DXT1)
    fmt = tfmt or X.FMT_DXT1
    img = np.ascontiguousarray(np.array(Image.open(png).convert("RGBA")))
    if fmt == X.FMT_DXT1 and int(img[..., 3].min()) < 255:
        fmt = X.FMT_DXT5                                       # the picture has transparency: DXT1 would turn it black
    h, w = img.shape[:2]
    while max(w, h) > max_tex:
        w, h = max(4, w // 2), max(4, h // 2)
    w, h = max(4, w // 4 * 4), max(4, h // 4 * 4)
    img = X._box_down(img, w, h)
    if fmt == X.FMT_DXT1:
        img = img.copy()
        img[..., 3] = 255
    levels = []
    lw, lh = w, h
    while True:
        levels.append(X._encode_rgba(np.ascontiguousarray(X._box_down(img, lw, lh) if (lw, lh) != (w, h) else img), fmt))
        if lw == 1 and lh == 1:
            break
        lw, lh = max(1, lw // 2), max(1, lh // 2)
    gofs = pc.alloc_g(X._dds_header(w, h, fmt, len(levels), False) + b"".join(levels))
    name = os.path.basename(png)
    so = pc.alloc_f(fi, name.encode("latin-1", "replace") + b"\0", 4)
    rec = bytearray(F[template:template + 0x10])
    struct.pack_into("<I", rec, 0, so)
    struct.pack_into("<I", rec, 8, gofs - gpu)
    off = pc.alloc_f(fi, bytes(rec), 4)
    pc.new_tex.setdefault(fi, []).append(off)
    return off


def _flat_normal(pc, fi, template):
    """A 4x4 'no bumps' normal map (the game's DXT5 normal-map encoding: RGBA = 255,128,255,128), shared by all new materials."""
    import tempfile
    from PIL import Image
    cache = pc.__dict__.setdefault("flat_norm", {})
    if fi not in cache:
        d = tempfile.mkdtemp()
        path = os.path.join(d, "FLAT_NORMAL.TGA")
        Image.new("RGBA", (4, 4), (255, 128, 255, 128)).save(path, "PNG")
        cache[fi] = _new_texture(pc, fi, path, template, 4)
    return cache[fi]


def _register_textures(pc, fi):
    new = getattr(pc, "new_tex", {}).get(fi)
    if not new:
        return
    F = pc.F[fi]
    cnt, ptr = u32(F, 8), u32(F, 0xC)
    old = [u32(F, ptr + 4 * i) for i in range(cnt)]
    tab = pc.alloc_f(fi, b"".join(struct.pack("<I", x) for x in old + new), 4)
    struct.pack_into("<I", F, 8, cnt + len(new))
    struct.pack_into("<I", F, 0xC, tab)
    if u32(F, 0x1C) == ptr:
        struct.pack_into("<I", F, 0x1C, tab)


def _slot_kinds(pc, fi, mat):
    """The texture-slot kinds (0x85 diffuse, 0x185 normal map, 0x580 cube map, ...) of the material at offset mat, in slot order."""
    F = pc.F[fi]
    if not mat:
        return []
    nt, tp = u32(F, mat + 0x74), u32(F, mat + 0x78)
    return [u32(F, u32(F, tp + 4 * i)) & 0xFFF for i in range(nt)]


def _ref_material(pc, fi, alpha, tan=True):
    """A plain two-map material of the model (diffuse + normal map, no reflection/blend extras) to copy the technique from:
    opaque (skin/gloves) or alpha-drawing (fur). None when the model has none."""
    cache = pc.__dict__.setdefault("ref_mat", {})
    if (fi, alpha, tan) in cache:
        return cache[(fi, alpha, tan)]
    F = pc.F[fi]
    want = 0x76000 if alpha else 0x66000
    found = None
    for t in pc.model.forests[fi].trees:
        for b in t.branches:
            for me in (b.meshes or []):
                for p in me.primitives:
                    m = p.material
                    if not m or u32(F, m.offset + 0x74) != (2 if tan else 1) or u32(F, m.offset + 17 * 4) != want or u32(F, m.offset + 25 * 4) != 0:
                        continue
                    tp = u32(F, m.offset + 0x78)
                    fl = [u32(F, u32(F, tp + 4 * i)) & 0xFFF for i in range(u32(F, m.offset + 0x74))]
                    if fl == ([0x85, 0x185] if tan else [0x85]) and (p.pc_src["els"].get((6, 0)) is not None) == tan:
                        found = m.offset
                        break
                if found:
                    break
            if found:
                break
        if found:
            break
    cache[(fi, alpha, tan)] = found
    return found


TRACK_REF = False        # set by the mobile -> PC track builder: new materials copy a plain track technique (see _track_ref)


def _host_has_tan(pc, fi, mkey):
    """True when the primitives that use material mkey have tangents (element 6) in their vertices."""
    for t in pc.model.forests[fi].trees:
        for b in t.branches:
            for me in (b.meshes or []):
                for p in me.primitives:
                    if p.material and p.material.offset == mkey:
                        return p.pc_src["els"].get((6, 0)) is not None
    return None


def _track_ref(pc, fi, alpha, tan):
    """A plain track material of the model: opaque 0x26000 (alpha: cut-out 0x66000 / word 25 == 1) with only a diffuse map
    (+ a normal map when the vertices have tangents), on a primitive whose layout matches."""
    cache = pc.__dict__.setdefault("track_ref", {})
    key = (fi, alpha, tan)
    if key in cache:
        return cache[key]
    F = pc.F[fi]
    want, w25 = (0x66000, 1) if alpha else (0x26000, 0)
    found = None
    for t in pc.model.forests[fi].trees:
        for b in t.branches:
            for me in (b.meshes or []):
                for p in me.primitives:
                    m = p.material
                    if not m or u32(F, m.offset + 17 * 4) != want or u32(F, m.offset + 25 * 4) != w25:
                        continue
                    if (p.pc_src["els"].get((6, 0)) is not None) != tan or p.pc_src["decl_skinned"]:
                        continue
                    if _slot_kinds(pc, fi, m.offset) == ([0x85, 0x185] if tan else [0x85]):
                        found = m.offset
                        break
                if found:
                    break
            if found:
                break
        if found:
            break
    cache[key] = found
    return found


def _blend_material(pc, fi):
    """A material of the model that is drawn alpha-BLENDED (word 25 == 2, like the pupils): the only kind that shows the
    transparency of a texture without a black box around it."""
    cache = pc.__dict__.setdefault("blend_mat", {})
    if fi in cache:
        return cache[fi]
    F = pc.F[fi]
    found = None
    for t in pc.model.forests[fi].trees:
        for b in t.branches:
            for me in (b.meshes or []):
                for p in me.primitives:
                    m = p.material
                    if m and u32(F, m.offset + 25 * 4) == 2 and u32(F, m.offset + 0x74) >= 1:
                        tp = u32(F, m.offset + 0x78)
                        if u32(F, u32(F, tp)) & 0xFFF == 0x85:
                            found = m.offset
                            break
                if found:
                    break
            if found:
                break
        if found:
            break
    cache[fi] = found
    return found


def _white_texture(pc, fi, template):
    import tempfile
    from PIL import Image
    cache = pc.__dict__.setdefault("white_tex", {})
    if fi not in cache:
        path = os.path.join(tempfile.mkdtemp(), "WHITE.TGA")
        Image.new("RGBA", (4, 4), (255, 255, 255, 255)).save(path, "PNG")
        cache[fi] = _new_texture(pc, fi, path, template, 4)
    return cache[fi]


def _new_material(pc, fi, mkey, png, max_tex, name, flat=True, tex_off=None):
    """Material for a replacement mesh with a new diffuse texture (made from png, or tex_off when it is already in the model).
    The free primitive's own material may be a special one (blended pupils, chrome, reflections, a second mask map...), which
    would make hands vanish or give the mouth the pupil shape: so the record is built from a plain opaque (or, for transparent
    pictures, alpha-drawing) material of the model, with only a diffuse and a flat normal map."""
    from PIL import Image
    F = pc.F[fi]
    alpha = False
    if png and tex_off is None:
        try:
            alpha = int(np.array(Image.open(png).convert("RGBA"))[..., 3].min()) < 255
        except Exception:
            pass
    elif tex_off is not None:
        alpha = _tex_has_alpha(pc, fi, tex_off)
    blend = _blend_material(pc, fi) if (alpha and (png or tex_off) and not TRACK_REF) else None
    # the free primitive's vertex layout decides the shader: a normal-mapped technique needs tangents in the vertices, a layout
    # without them (e.g. Ulala's face) needs a one-map material - the wrong pairing crashes the game
    kinds = _slot_kinds(pc, fi, mkey)
    tan = kinds[1:2] == [0x185]                       # the host primitive's own material has a normal map in slot 1
    if TRACK_REF:
        ht = _host_has_tan(pc, fi, mkey)
        if ht is not None:
            tan = ht
    ref = (_track_ref(pc, fi, alpha, tan) or _track_ref(pc, fi, False, tan)) if (TRACK_REF and (png or tex_off)) else None
    ref = ref or blend or ((_ref_material(pc, fi, alpha, tan) or (_ref_material(pc, fi, False, tan) if alpha else None)) if (png or tex_off) else None)
    src = ref or mkey
    nt, tp = u32(F, src + 0x74), u32(F, src + 0x78)
    slots = [bytearray(F[u32(F, tp + 4 * i):u32(F, tp + 4 * i) + 0x14]) for i in range(nt)]
    diffuse = 0
    for i in range(nt):
        if (struct.unpack_from("<I", slots[i])[0] & 0xFF) == 0x85 or ((struct.unpack_from("<I", slots[i])[0] >> 16) & 0xFF) == 0x02:
            diffuse = i
            break
    # the texture of the free primitive's material is the template for DXT format / record layout
    if u32(F, mkey + 0x74):
        ftemplate = u32(F, u32(F, u32(F, mkey + 0x78)) + 4)
    else:
        ftemplate = u32(F, u32(F, tp + 4 * diffuse) + 4)
    if tex_off:
        struct.pack_into("<I", slots[diffuse], 4, tex_off)         # the texture is already in the model: use it as it is
    elif png:
        cache = pc.__dict__.setdefault("png_tex", {})
        ck = (fi, os.path.abspath(png), max_tex)
        if ck not in cache:
            cache[ck] = _new_texture(pc, fi, png, ftemplate, max_tex)
        struct.pack_into("<I", slots[diffuse], 4, cache[ck])
    if blend:
        for i in range(nt):                  # the blend material's opacity map (0x105) is, in the game's own pupils, the diffuse texture again
            if i != diffuse and struct.unpack_from("<I", slots[i])[0] & 0xFFF == 0x105:
                struct.pack_into("<I", slots[i], 4, struct.unpack_from("<I", slots[diffuse], 4)[0])
    if flat:
        # the other maps of the material (normal map) follow the OLD UV layout; with a new diffuse texture they would
        # light the surface in blotches, so the normal map is replaced by a flat one
        for i in range(nt):
            if i != diffuse and struct.unpack_from("<I", slots[i])[0] & 0xFFF == 0x185:
                struct.pack_into("<I", slots[i], 4, _flat_normal(pc, fi, struct.unpack_from("<I", slots[i], 4)[0]))
    total = 0x80 + 4 * nt + 0x14 * nt
    off = pc.alloc_f(fi, b"\0" * total, 0x10)
    rec = bytearray(F[src:src + 0x80])
    if not ref and alpha and struct.unpack_from("<I", rec, 25 * 4)[0] != 2:
        struct.pack_into("<I", rec, 17 * 4, 0x76000)
        struct.pack_into("<I", rec, 18 * 4, 0xb6086)
        struct.pack_into("<I", rec, 20 * 4, 0x100)
    struct.pack_into("<I", rec, 0x78, off + 0x80)
    struct.pack_into("<I", rec, 0x7C, pc.alloc_f(fi, "".join(c if 32 <= ord(c) < 127 else "_" for c in name).encode("ascii") + b"\0", 4))
    F[off:off + 0x80] = rec
    for i in range(nt):
        so = off + 0x80 + 4 * nt + 0x14 * i
        struct.pack_into("<I", F, off + 0x80 + 4 * i, so)
        F[so:so + 0x14] = slots[i]
    return off


def _tex_has_alpha(pc, fi, tex_off):
    """True when the model's texture record at tex_off is DXT3/DXT5 (it can carry alpha)."""
    gpu = pc.model.forests[fi].gpu_offset
    ddo = u32(pc.F[fi], tex_off + 8) + gpu
    return bytes(pc.G[ddo:ddo + 4]) == b"DDS " and bytes(pc.G[ddo + 84:ddo + 88]) in (b"DXT3", b"DXT5")


def _clone_primitive(pc, fi, mesh, tpl):
    """Append a copy of primitive tpl (own vertex-stream record and material copy, shared declaration) to a mesh."""
    import copy
    F = pc.F[fi]
    prim = bytearray(F[tpl.offset:tpl.offset + 0xA8])
    vs_old = tpl.pc_src["vs"]
    vs = pc.alloc_f(fi, bytes(F[vs_old:vs_old + 0x38]), 0x10)
    mat = _new_material(pc, fi, tpl.material.offset, None, 0, (tpl.material.name or "mat") + "_x")
    struct.pack_into("<III", prim, 0x88, mat, 0, 0)
    struct.pack_into("<I", prim, 0x98, vs)
    off = pc.alloc_f(fi, bytes(prim), 0x10)
    struct.pack_into("<I", F, off + 0x88, mat)
    # mesh primitive table: count +0x10, pointer +0x14
    cnt, ptr = u32(F, mesh.offset + 0x10), u32(F, mesh.offset + 0x14)
    old = [u32(F, ptr + 4 * i) for i in range(cnt)] if not hasattr(mesh, "_pt") else mesh._pt
    mesh._pt = old + [off]
    tab = pc.alloc_f(fi, b"".join(struct.pack("<I", x) for x in mesh._pt), 4)
    struct.pack_into("<II", F, mesh.offset + 0x10, len(mesh._pt), tab)
    new = copy.copy(tpl)
    new.offset = off
    new.pc_src = dict(tpl.pc_src, vs=vs)
    new.material = copy.copy(tpl.material)
    new.material.offset = mat
    mesh.primitives.append(new)
    return new


def _skin_of(mesh):
    P, K = [], []
    for p in mesh.primitives:
        if p.positions is None or not len(p.positions) or p.skin is None:
            continue
        P.append(np.asarray(p.positions, np.float64))
        K.append(np.asarray(p.skin))
    if not P:
        return None, None
    return np.concatenate(P), np.concatenate(K)


_NO_WEIGHT = ("BASE", "BACKA", "Avatar", "SC_NECK")


def _bone_world(tree, full=False):
    W = {}

    def qmat(q):
        x, y, z, w = q
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                         [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                         [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

    def world(i):
        if i in W:
            return W[i]
        b = tree.branches[i]
        M = np.eye(4)
        M[:3, :3] = qmat(b.rotation) * np.array(b.scale[:3])
        M[:3, 3] = b.translation[:3]
        W[i] = (world(b.parent) if b.parent >= 0 else np.eye(4)) @ M
        return W[i]
    if full:
        return [world(i) for i in range(len(tree.branches))]
    return np.array([world(i)[:3, 3] for i in range(len(tree.branches))])


def _skeleton_segments(tree):
    """[(branch index, point a, point b)]: the stretch of body each deforming bone is responsible for."""
    pos = _bone_world(tree)
    nm = [b.name.split("|")[-1] for b in tree.branches]
    ix = {n: i for i, n in enumerate(nm)}

    def deform(i):
        n = nm[i]
        return not (n in _NO_WEIGHT or n.startswith(("LF_PROP", "RT_PROP", "LF_SPECIAL", "RT_SPECIAL")) or "_SC_" in n
                    or n.endswith("_E_SKIN") or n.endswith("_SKIN"))
    segs = []
    for i, b in enumerate(tree.branches):
        if not deform(i):
            continue
        kids = [k for k, c in enumerate(tree.branches) if c.parent == i and deform(k)]
        n = nm[i]
        if n == "Pelvis" and "LF_H" in ix and "RT_H" in ix:
            segs.append((i, pos[ix["LF_H"]], pos[ix["RT_H"]]))
            continue
        if n == "Waist" and "BACKA" in ix:
            segs.append((i, pos[ix["BACKA"]], pos[i]))
            continue
        if n == "Spine" and "Chest" in ix:
            segs.append((i, pos[i], pos[ix["Chest"]]))
            continue
        if n == "Chest" and "Neck" in ix:
            segs.append((i, pos[i], pos[ix["Neck"]]))
            continue
        if n == "Neck" and "HEAD" in ix:
            segs.append((i, pos[i], pos[ix["HEAD"]]))
            continue
        if n == "HEAD":
            segs.append((i, pos[i], pos[i] + np.array([0.0, 0.45, 0.0])))
            continue
        if kids:
            for k in kids:
                segs.append((i, pos[i], pos[k]))
        else:                                              # a leaf (fingertip, toe): continue in the direction of its parent
            d = pos[i] - pos[b.parent] if b.parent >= 0 else np.array([0.0, 0.1, 0.0])
            segs.append((i, pos[i], pos[i] + d * 0.8))
    return segs


def _auto_weights(P, tree, power=4.0):
    """Skin weights from the distance to the bones of the skeleton: (n, 4) branch ids and (n, 4) weights (sum 1)."""
    segs = _skeleton_segments(tree)
    bones = sorted({s[0] for s in segs})
    D = np.full((len(P), len(bones)), 1e9)
    col = {b: k for k, b in enumerate(bones)}
    for b, a, c in segs:
        ab = c - a
        L = float(ab @ ab) or 1e-9
        t = np.clip(((P - a) @ ab) / L, 0.0, 1.0)
        d = np.linalg.norm(P - (a + t[:, None] * ab), axis=1)
        D[:, col[b]] = np.minimum(D[:, col[b]], d)
    order = np.argsort(D, axis=1)[:, :4]
    d = np.take_along_axis(D, order, 1)
    w = 1.0 / (d + 0.02) ** power
    w /= w.sum(1, keepdims=True)
    w[w < 0.04] = 0
    w /= w.sum(1, keepdims=True)
    return np.asarray(bones)[order], w


def _is_bare(mesh, tree):
    """A placeholder mesh (e.g. the Avatar's pink box): no skin weights, material without textures, on a real skeleton."""
    if len(tree.branches) < 20:
        return False
    for p in mesh.primitives:
        if p.positions is None or not len(p.positions):
            continue
        if (1, 0) in p.pc_src["els"] or (p.material and p.material.textures):
            return False
    return bool(mesh.primitives)


def _skin_template(pc, fi):
    """A skinned, normal-mapped primitive of this model to copy the vertex layout / shader material from."""
    best = None
    for t in pc.model.forests[fi].trees:
        for b in t.branches:
            for me in b.meshes:
                for p in me.primitives:
                    if p.positions is None or not len(p.positions) or not p.material:
                        continue
                    els = p.pc_src["els"]
                    if not all(k in els for k in ((3, 0), (6, 0), (5, 0), (1, 0), (2, 0))) or p.pc_src["decl_skinned"]:
                        continue
                    fl = [f & 0xFFF for f, _x in p.material.textures]
                    if 0x85 in fl and 0x185 in fl:
                        if (p.material.flags & 0xFFF) == 0x8A3:
                            return p
                        best = best or p
    return best


def _make_skinned(pc, fi, mesh, tree):
    """Turn a bare placeholder mesh into one that can carry a textured, skinned body: appends a primitive copied from a
    skinned template of the same model; the placeholder quad stays (it is emptied later)."""
    tpl = _skin_template(pc, fi)
    if tpl is None:
        raise ValueError("this model has no skinned, normal-mapped primitive to copy the layout from")
    new = _clone_primitive(pc, fi, mesh, tpl)
    new.positions = np.zeros((3, 3), np.float32)           # placeholders: rebuild_primitive writes the real geometry
    new.normals = new.uvs = new.skin = None
    new.indices = [0, 1, 2]
    return new


def _set_palette(pc, fi, mesh, bones, tree):
    """Bone palette of a mesh: branch indices (+0x18/+0x1C) and one inverse bind matrix per entry (+0x20, row-major, translation
    in the last row = inverse of the bone's bind-pose world matrix, transposed)."""
    F = pc.F[fi]
    ptr = pc.alloc_f(fi, b"".join(struct.pack("<I", b) for b in bones), 4)
    W = _bone_world(tree, full=True)
    mats = b"".join(np.linalg.inv(W[b]).T.astype("<f4").tobytes() for b in bones)
    mptr = pc.alloc_f(fi, mats, 0x10)
    struct.pack_into("<II", F, mesh.offset + 0x18, len(bones), ptr)
    struct.pack_into("<I", F, mesh.offset + 0x20, mptr)
    mesh.bone_indices = list(bones)


def _set_sphere(pc, fi, mesh, P):
    P = np.asarray(P, np.float64)
    c = (P.min(0) + P.max(0)) / 2
    r = float(np.linalg.norm(P - c, axis=1).max()) * 1.05
    struct.pack_into("<4f", pc.F[fi], mesh.offset, c[0], c[1], c[2], r)


def _replace_mesh(pc, fi, tree, bidx, gname, prims, ob, GL, groups, objpath, all_lods=False, max_tex=1024, keep_normal_maps=False):
    # position of this group among the meshes of its branch (LOD meshes of one branch can share the same, truncated, name:
    # compare the primitive lists, not the names, or every LOD after the first would rebuild LOD1 again and stay unchanged)
    gi = next(i for i, g in enumerate(groups) if g[2] is prims)
    occ = sum(1 for g in groups[:gi] if g[1] == bidx)
    mesh = tree.branches[bidx].meshes[occ if all_lods else 0]
    names = WI._mat_names(tree, groups)
    bare = _is_bare(mesh, tree)
    if bare:
        newp = _make_skinned(pc, fi, mesh, tree)
        # the faces belong to the new primitive; the placeholder quad is emptied
        names = {k: newp.material.offset for k in names}
        mesh.primitives = [newp] + [p for p in mesh.primitives if p is not newp]
    oP, oK = _skin_of(mesh)
    allp = [p for p in mesh.primitives if p.positions is not None and len(p.positions)]
    if oP is None:
        oP = np.concatenate([np.asarray(p.positions, np.float64) for p in allp])
    if bare:
        allp = [newp] + [p for p in allp if p is not newp]
    cands = sorted((p for p in allp), key=lambda p: (p.pc_src["decl_skinned"] and p.pc_src["pstride"] > 12, -len(p.positions)))
    free = list(dict.fromkeys(p.material.offset if p.material else 0 for p in cands))
    if bare:
        cands, free = [newp], [newp.material.offset]
    groups_new = {}
    mat_of = {}
    mtl = WI._read_mtl(objpath, keep_missing=True)
    for _k, _v in list(mtl.items()):
        if os.path.exists(_v):
            continue
        _bn = os.path.basename(_v.replace("\\", "/"))
        _hit = None
        for _root, _d, _fs in os.walk(os.path.dirname(os.path.abspath(objpath))):
            if _bn in _fs:
                _hit = os.path.join(_root, _bn)
                break
        if _hit:
            mtl[_k] = _hit
        elif os.path.splitext(_bn)[0].lower() in {t.name.lower().rsplit(".", 1)[0] for t in pc.model.forests[fi].textures.values()}:
            pass                                                # already in the model: used by name
        else:
            print("WARNING: texture %s (material %s) was not found; the material gets a plain grey texture instead - put the PNG "
                "next to the OBJ (or in its textures folder) and import again" % (_bn, _k))
            import tempfile
            from PIL import Image
            _p = os.path.join(tempfile.mkdtemp(), _bn)
            Image.new("RGB", (8, 8), (200, 200, 200)).save(_p, "PNG")
            mtl[_k] = _p
    own = {t.name.lower().rsplit(".", 1)[0] for t in pc.model.forests[fi].textures.values()}
    own_off = {t.name.lower().rsplit(".", 1)[0]: off for off, t in pc.model.forests[fi].textures.items()}
    new_tex = {}
    Fm0 = pc.F[fi]

    def _alpha_png(pth):
        if not pth or not os.path.exists(pth):
            return False
        try:
            from PIL import Image
            return int(np.array(Image.open(pth).convert("RGBA"))[..., 3].min()) < 255
        except Exception:
            return False

    def _blended(k):
        return bool(k) and u32(Fm0, k + 25 * 4) == 2

    def _kinds(k):
        return _slot_kinds(pc, fi, k)

    # transparent textures must go to primitives the game draws in its blended pass (the pupils'): assign those materials first
    order = list(dict.fromkeys(m_ for m_, _c in ob["faces"]))
    order.sort(key=lambda m_: 0 if _alpha_png(mtl.get(m_) or mtl.get(re.sub(r"\.\d+$", "", m_))) else 1)
    for mname in order:
        if mname not in mat_of:
            base = re.sub(r"\.\d+$", "", mname)
            key = names.get(mname, names.get(base))
            matched = key is not None
            if key is None:
                png0 = mtl.get(mname) or mtl.get(base)
                avail = [k for k in free if k not in mat_of.values()]
                if png0:                                       # a textured material needs a primitive with UVs and a texture slot
                    # ... whose first texture slot is a diffuse map: the game ties each primitive's UV sets to the slots of ITS material,
                    # so a diffuse + normal-map material on a primitive that had (say) a normal map in slot 0 compiles a shader with a
                    # missing UV set and the game aborts
                    avail = [k for k in avail if k and u32(pc.F[fi], k + 0x74) > 0 and _kinds(k)[:1] == [0x85] and any(
                        p.material and p.material.offset == k and (5, 0) in p.pc_src["els"] for p in mesh.primitives)]
                want_blend = _alpha_png(png0)
                avail.sort(key=lambda k: (0 if _blended(k) == want_blend else 1, 0 if _kinds(k)[:2] in ([0x85], [0x85, 0x185]) else 1))
                if not avail:                                  # more materials than primitives: add primitives to the mesh
                    def _ok(p):
                        return (not (p.pc_src["decl_skinned"] and p.pc_src["pstride"] > 12)) and (
                            not png0 or ((5, 0) in p.pc_src["els"] and p.material and u32(pc.F[fi], p.material.offset + 0x74) > 0
                                         and _kinds(p.material.offset)[:1] == [0x85]))
                    tpl = next((p for p in cands if _ok(p) and _blended(p.material.offset if p.material else 0) == want_blend), None) or next((p for p in cands if _ok(p)), None) or next(
                        (p for p in cands if not (p.pc_src["decl_skinned"] and p.pc_src["pstride"] > 12)), cands[0])
                    key = _clone_primitive(pc, fi, mesh, tpl).material.offset
                    free.append(key)
                else:
                    key = avail[0]
            mat_of[mname] = key
            png = mtl.get(mname) or mtl.get(base)
            stem = os.path.splitext(os.path.basename(png))[0].lower() if png else None
            if png and stem not in own:
                new_tex[key] = (png, mname, None)
            elif png and not matched:
                # a material of another part (e.g. the model swapped in comes from the same file): its texture is already in the
                # model, but the free slot this mesh was given has a different one -> a new material that uses that texture
                new_tex[key] = (png, mname, own_off[stem])
    for mname, corners in ob["faces"]:
        groups_new.setdefault(mat_of[mname], []).append(corners)
    new_mats = {k: _new_material(pc, fi, k, png, max_tex, nm, tex_off=to) for k, (png, nm, to) in new_tex.items()}
    if not keep_normal_maps:
        # a replacement mesh has its own UV layout: the material's old normal map no longer fits it, so it is flattened
        Fm = pc.F[fi]
        for k in groups_new:
            if k in new_mats or not k:
                continue
            nt_, tp_ = u32(Fm, k + 0x74), u32(Fm, k + 0x78)
            if any(struct.unpack_from("<I", Fm, u32(Fm, tp_ + 4 * i))[0] & 0xFFF == 0x185 for i in range(nt_)):
                new_mats[k] = _new_material(pc, fi, k, None, 0, sifpc.S._cstr(Fm, u32(Fm, k + 0x7C)) + "_flat")
    allP = np.asarray([GL["v"][c[0]] for _m, cs in ob["faces"] for c in cs], np.float64)
    skinned_mesh = oK is not None
    ext = GL.get("ext_skin")
    ext_pal = None
    if ext is not None and skinned_mesh:
        _vi = sorted({c[0] for _m, cs in ob["faces"] for c in cs})
        _ids, _w = ext[0][_vi], ext[1][_vi]
        used = sorted({int(b_) for b_, w_ in zip(_ids.ravel(), _w.ravel()) if w_ > 0})
        _set_palette(pc, fi, mesh, used, tree)
        _set_sphere(pc, fi, mesh, allP)
        ext_pal = {b_: k for k, b_ in enumerate(used)}
    elif skinned_mesh:
        allP_fit = WI._arm_fit(allP, allP, oP)
    done = set()
    summary = []
    for wp in mesh.primitives:
        if wp.positions is None or not len(wp.positions):
            continue
        mkey = wp.material.offset if wp.material else 0
        faces = groups_new.get(mkey) if mkey not in done else None
        done.add(mkey)
        if faces:
            cid, P, N, UV, tris, VI = {}, [], [], [], [], []
            for corners in faces:
                ids = []
                for c in corners:
                    if c not in cid:
                        cid[c] = len(P)
                        VI.append(c[0])
                        P.append(GL["v"][c[0]])
                        UV.append(GL["vt"][c[1]] if c[1] >= 0 and GL["vt"] else [0, 0])
                        N.append(GL["vn"][c[2]] if c[2] >= 0 and GL["vn"] else [0, 1, 0])
                    ids.append(cid[c])
                for i in range(1, len(ids) - 1):
                    tris += [ids[0], ids[i], ids[i + 1]]
            P = np.asarray(P, np.float64)
            if skinned_mesh and ext_pal is None:
                P = WI._arm_fit(P, allP, oP)
        else:
            P = np.asarray([[0, 0, 0], [1e-3, 0, 0], [0, 1e-3, 0]], np.float64)
            N, UV, tris = [[0, 1, 0]] * 3, [[0, 0]] * 3, [0, 1, 2]
        skin = None
        if bare and faces and (1, 0) in wp.pc_src["els"]:
            ids, wts = _auto_weights(P, tree)
            used = sorted({int(b) for b, w in zip(ids.ravel(), wts.ravel()) if w > 0})
            _set_palette(pc, fi, mesh, used, tree)
            _set_sphere(pc, fi, mesh, P)
            pal = {b: k for k, b in enumerate(used)}
            skin = np.zeros((len(P), 4, 2), np.uint8)
            for i in range(len(P)):
                q = [int(round(w * 255)) for w in wts[i]]
                q[int(np.argmax(wts[i]))] += 255 - sum(q)
                for k in range(4):
                    skin[i, k] = (q[k], pal.get(int(ids[i, k]), 0) if wts[i, k] > 0 else 0)
        elif (1, 0) in wp.pc_src["els"] and skinned_mesh and ext_pal is not None and faces:
            skin = np.zeros((len(P), 4, 2), np.uint8)
            for i, vi in enumerate(VI):
                ws = ext[1][vi]
                q = [int(round(x * 255)) for x in ws]
                q[int(np.argmax(ws))] += 255 - sum(q)
                for k in range(4):
                    skin[i, k] = (q[k], ext_pal.get(int(ext[0][vi][k]), 0) if ws[k] > 0 else 0)
        elif (1, 0) in wp.pc_src["els"] and skinned_mesh:
            idx, dist = WI._nearest(P, oP, 3)
            skin = np.zeros((len(P), 4, 2), np.uint8)
            for i in range(len(P)):
                acc = {}
                for j in range(3):
                    wt = 1.0 / (dist[i, j] + 1e-4) ** 2
                    for wv, pi in oK[idx[i, j]]:
                        if wv:
                            acc[int(pi)] = acc.get(int(pi), 0.0) + wt * wv / 255.0
                top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
                tot = sum(x for _, x in top) or 1.0
                ws = [int(round(x / tot * 255)) for _, x in top]
                ws[0] += 255 - sum(ws)
                for k, ((pi, _x), wv) in enumerate(zip(top, ws)):
                    skin[i, k] = (wv, pi)
        nt = rebuild_primitive(pc, fi, wp, P, np.asarray(N), np.asarray(UV), tris, skin)
        if faces and mkey in new_mats:
            struct.pack_into("<I", pc.F[fi], wp.offset + 0x88, new_mats[mkey])
        summary.append("%d tris" % nt if faces else "emptied")
    warn = "" if GL["vt"] else "  WARNING: the OBJ has no UV coordinates (Blender export: tick UV Coordinates and Materials) - the texture cannot be mapped"
    return "%s: rebuilt (%s)%s" % (gname, ", ".join(summary), warn)


def _flip_v_copy(oprims, GL):
    """Copies of an object's data and of the OBJ's global UV list with V -> 1 - V (for meshes that come from outside the game)."""
    GL2 = dict(GL)
    GL2["vt"] = [[u, 1.0 - v] for u, v in GL["vt"]]
    o2 = dict(oprims)
    if "vt" in o2:
        o2["vt"] = [[u, 1.0 - v] for u, v in o2["vt"]]
    return o2, GL2
