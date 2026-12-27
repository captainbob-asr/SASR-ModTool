"""Write edited OBJ geometry back into a copy of an Xbox 360 .zif/.zig (same topology only).

The OBJs come from `sif-export`. Vertex and face counts and order never change; only the positions, normals and UVs of
vertices whose value actually changed are rewritten (everything untouched stays byte-identical), so skinning, LODs and
animations keep working. Rigid primitives store float32 positions in the .zig, skinned ones store half-float positions in the
.zif (precision about 1/1000 at a height of 2), normals are packed 10:10:10, UVs are half floats.
"""
import glob
import os
import re
import struct

import numpy as np

from . import sif as sifmod
from . import sifx360 as X
from .sifwiiimport import _parse_obj as _parse_obj_wii, _fore_base, _mat_names, _nearest


def _parse_obj(path):
    # Xbox 360 models store V flipped relative to Wii (the OBJ's V is the file's V)
    return _parse_obj_wii(path, raw_v=True)

from .sifpcimport import _tangents, _flip_v_copy


def _pack_normal(n, old):
    n = np.asarray(n, np.float64)
    ln = np.linalg.norm(n)
    n = n / (ln or 1.0)
    q = np.clip(np.rint(n * 511.0), -511, 511).astype(np.int64) & 0x3FF
    return (int(old) & 0xC0000000) | int(q[0]) | (int(q[1]) << 10) | (int(q[2]) << 20)


class X360File:
    """A .zif/.zig pair whose forests can grow: new data is appended to a forest (or the .zig), later forests move."""

    def __init__(self, zif, zig):
        self.G = bytearray(zig[4:])
        self.chunks = []
        o = 4
        while o + 16 <= len(zif):
            tag = zif[o:o + 4]
            size, s2, marker = struct.unpack_from(">III", zif, o + 4)
            if marker != 0x44332211 or size < 16:
                break
            self.chunks.append([tag, size, s2, marker, zif[o + 16:o + size]])
            o += size
        fc = next((c for c in self.chunks if c[0] == b"FORE"), None)
        if fc is None:
            raise ValueError("no FORE chunk - is this an Xbox 360 .zif?")
        D = fc[4]
        self.nf = X.be32(D, 0)
        self.ents = [list(struct.unpack_from(">4I", D, 4 + 16 * i)) for i in range(self.nf)]
        self.head_size = min(e[2] for e in self.ents)
        self.names_start = min(e[1] for e in self.ents)
        order = sorted(range(self.nf), key=lambda i: self.ents[i][2])
        self.F = [None] * self.nf
        for k, i in enumerate(order):
            end = self.ents[order[k + 1]][2] if k + 1 < len(order) else self.names_start
            self.F[i] = bytearray(D[self.ents[i][2]:end])
        self.order = order
        self.names = D[self.names_start:]
        self.head = D[:self.head_size]
        self.new_tex = {}
        self.model = sifmod.load(zif, zig, platform="x360")

    def alloc_f(self, fi, data, align=0x10):
        F = self.F[fi]
        F.extend(b"\0" * ((-len(F)) % align))
        off = len(F)
        F.extend(data)
        return off

    def alloc_g(self, data, align=0x20):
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
        head = bytearray(self.head)
        for i, e in enumerate(self.ents):
            struct.pack_into(">IIII", head, 4 + 16 * i, e[0], e[1] - self.names_start + pos, new_doff[i], e[3])
        D = bytes(head) + b"".join(bytes(self.F[i]) for i in self.order) + self.names
        out = bytearray(4)
        for tag, size, s2, marker, body in self.chunks:
            if tag == b"FORE":
                data = D + b"\0" * ((-(16 + len(D))) % 0x80)
                size_new = 16 + len(data)
                s2_new = s2 - size + size_new
            else:
                data, size_new, s2_new = body, size, s2
            out += tag + struct.pack(">III", size_new, s2_new, marker) + data
        out[0:4] = struct.pack(">I", len(out) - 4)
        return bytes(out), struct.pack(">I", len(self.G)) + bytes(self.G)


def _elements(F, src):
    els = X.read_elements(F, X.be32(F, src["vs"]), src["stride"])
    return els if src["inline"] else X._repack(els)


def rebuild_primitive(xf, fi, prim, P, N, UV, tris, skin=None):
    """Replace the geometry of one primitive. skin: (n, 4, 2) uint8 (weight, palette index) or None."""
    src = prim.x360_src
    F = xf.F[fi]
    n = len(P)
    if n > 65535:
        raise ValueError("a primitive needs %d vertices; the format allows 65535" % n)
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    stride = src["stride"]
    V = np.zeros((n, stride), np.uint8)
    N = np.asarray(N, np.float64)
    ln = np.linalg.norm(N, axis=1, keepdims=True)
    ln[ln == 0] = 1
    N = N / ln
    UV = np.asarray(UV, np.float64)
    Pf = np.asarray(P, np.float64)

    def pack3(v, top):
        q = np.clip(np.rint(v * 511.0), -511, 511).astype(np.int64) & 0x3FF
        w = (q[:, 0] | (q[:, 1] << 10) | (q[:, 2] << 20) | (top.astype(np.int64) << 30)).astype(">u4")
        return w.view(np.uint8).reshape(n, 4)
    t = sg = None
    for fmt, use, eo in _elements(F, src):
        if fmt == X.FMT_FLOAT3 and use == 0:
            V[:, eo:eo + 12] = Pf.astype(">f4").view(np.uint8).reshape(n, 12)
        elif fmt == X.FMT_NORMAL:
            V[:, eo:eo + 4] = pack3(N, np.zeros(n))
        elif fmt == X.FMT_TANGENT:
            if t is None:
                t, sg = _tangents(Pf, N, UV, tris)
            V[:, eo:eo + 4] = pack3(t, np.where(sg > 0, 1, 3))
        elif fmt == X.FMT_HALF2 and use == 5:
            V[:, eo:eo + 4] = UV.astype(">f2").view(np.uint8).reshape(n, 4)
        elif fmt == X.FMT_HALF4 and use == 5:
            old = np.frombuffer(bytes(xf.G[src["gpu"] + src["voff"]:src["gpu"] + src["voff"] + src["stride"] * src["count"]]),
                                np.uint8).reshape(src["count"], stride)
            h = np.ascontiguousarray(old[:, eo:eo + 8]).view(">f2").reshape(-1, 4).astype(np.float64)
            m = np.abs(h[:, 0]) > 0.05
            k = float(np.median(h[m, 2] / h[m, 0])) if m.any() else 1.0   # second UV set = first one scaled (detail tiling)
            V[:, eo:eo + 8] = np.concatenate([UV, UV * k], 1).astype(">f2").view(np.uint8).reshape(n, 8)
        elif fmt == X.FMT_UBYTE4N and use == 1:
            w = np.zeros((n, 4), np.uint8)
            if skin is not None:
                w = skin[:, :, 0]
            else:
                w[:, 0] = 255
            V[:, eo:eo + 4] = w
        elif fmt == X.FMT_UBYTE4 and use == 2:
            V[:, eo:eo + 4] = skin[:, :, 1] if skin is not None else 0
        elif fmt not in (X.FMT_FLOAT3,):
            V[:, eo:eo + X.ELEM_SIZE.get(fmt, 4)] = 255
    gpu = xf.model.forests[fi].gpu_offset
    vo = xf.alloc_g(V.tobytes())
    io = xf.alloc_g(tris.reshape(-1).astype(">u2").tobytes())
    vs = src["vs"]
    F[vs + 0xC:vs + 0x14] = struct.pack(">II", n * stride, vo - gpu)
    F[prim.offset + 0x8C:prim.offset + 0x94] = struct.pack(">II", len(tris) * 3, io - gpu)
    if not src["inline"]:
        arr = np.zeros((n, src["pstride"] // 2), ">f2")
        arr[:, :3] = Pf
        arr[:, 3] = 1.0
        F[vs + 0x18:vs + 0x1C] = struct.pack(">I", xf.alloc_f(fi, arr.tobytes()))
    return len(tris)


def _new_texture(xf, fi, png, template, max_tex, flat=False):
    """Append a tiled DXT texture (with mip maps) made from png (or a flat normal map) and its record; returns the record offset.
    template: record offset of an existing texture (format / endian are taken from it)."""
    from PIL import Image
    from . import x360
    F = xf.F[fi]
    gpu = xf.model.forests[fi].gpu_offset
    d1t = struct.unpack_from(">I", F, template + 0x24)[0]
    endian = (d1t >> 6) & 3
    if flat:
        img = np.zeros((32, 32, 4), np.uint8)
        img[...] = (255, 128, 255, 128)           # the game's DXT5 normal-map encoding of "no bumps"
        fmt, name = x360.FMT_DXT5, "FLAT_NORMAL.TGA"
    else:
        img = np.ascontiguousarray(np.array(Image.open(png).convert("RGBA")))
        h, w = img.shape[:2]
        while max(w, h) > max_tex:
            w, h = max(4, w // 2), max(4, h // 2)
        w, h = max(4, w // 4 * 4), max(4, h // 4 * 4)
        if (w, h) != (img.shape[1], img.shape[0]):
            img = np.array(Image.fromarray(img).resize((w, h), Image.LANCZOS))
        has_alpha = bool((img[..., 3] < 250).any())
        fmt = x360.FMT_DXT5 if has_alpha or (d1t & 63) != x360.FMT_DXT1 else x360.FMT_DXT1
        if fmt == x360.FMT_DXT1:
            img = img.copy()
            img[..., 3] = 255
        name = os.path.basename(png)
    h, w = img.shape[:2]
    bpb = 8 if fmt == x360.FMT_DXT1 else 16

    def padded(lw, lh):                                   # tiled surfaces are padded to 32 x 32 blocks
        return ((max(1, lw // 4) + 31) // 32 * 32) * ((max(1, lh // 4) + 31) // 32 * 32) * bpb
    # mip chain as the game's own textures: every level tiled on its own, one after the other, the first one 4 KB aligned
    # after the base level; levels below 32 texels live in the hardware's "mip tail", which is left out (the chain
    # simply ends at the 32 texel level)
    levels = [img]
    while min(levels[-1].shape[0], levels[-1].shape[1]) >= 64 and all(d % 8 == 0 for d in levels[-1].shape[:2]):
        lv = levels[-1].shape[:2]
        levels.append(np.array(Image.fromarray(levels[-1]).resize((lv[1] // 2, lv[0] // 2), Image.BOX)))
    data = bytearray()
    for lv in levels:
        lh_, lw_ = lv.shape[:2]
        blocks, _b = x360.encode_texture(np.ascontiguousarray(lv), fmt, endian)
        buf = bytearray(padded(lw_, lh_))
        x360.tile_into(buf, blocks)
        data += buf
    data = x360.swap_endian(bytes(data), endian).tobytes()
    base_size = padded(w, h)
    gofs = xf.alloc_g(data, 0x1000)
    rec = bytearray(F[template:template + 0x3C])
    struct.pack_into(">I", rec, 0, xf.alloc_f(fi, name.encode("latin-1", "replace") + b"\0", 4))
    struct.pack_into(">I", rec, 0x20, 0x80000002 | (max(1, (w + 31) // 32) << 22))
    struct.pack_into(">I", rec, 0x24, (d1t & ~63) | fmt)
    struct.pack_into(">I", rec, 0x28, (w - 1) | ((h - 1) << 13))
    struct.pack_into(">I", rec, 0x30, (len(levels) - 1) << 6)           # highest mip level
    struct.pack_into(">I", rec, 0x34, ((base_size >> 12) << 12) | 0xA00)   # mip data address in 4 KB pages
    struct.pack_into(">I", rec, 0x38, gofs - gpu)
    off = xf.alloc_f(fi, bytes(rec), 4)
    xf.new_tex.setdefault(fi, []).append(off)
    return off


def _register_textures(xf, fi):
    """The engine only sets up textures that are listed in the forest's texture table (F+8 count, F+0xC pointer, F+0x1C)."""
    new = xf.new_tex.get(fi)
    if not new:
        return
    F = xf.F[fi]
    cnt, ptr = X.be32(F, 8), X.be32(F, 0xC)
    old = [X.be32(F, ptr + 4 * i) for i in range(cnt)]
    tab = xf.alloc_f(fi, b"".join(struct.pack(">I", x) for x in old + new), 4)
    struct.pack_into(">I", F, 8, cnt + len(new))
    struct.pack_into(">I", F, 0xC, tab)
    if X.be32(F, 0x1C) == ptr:
        struct.pack_into(">I", F, 0x1C, tab)


def _new_material(xf, fi, mkey, png, max_tex, name, flat=True):
    """Copy of the material at mkey with a new diffuse texture (from png) and/or a flat normal map."""
    F = xf.F[fi]
    nt, tp = X.be32(F, mkey + 0x74), X.be32(F, mkey + 0x78)
    slots = [bytearray(F[X.be32(F, tp + 4 * i):X.be32(F, tp + 4 * i) + 0x14]) for i in range(nt)]
    kind = [(struct.unpack_from(">I", sl)[0] >> 16) & 0xFF for sl in slots]
    diffuse = kind.index(2) if 2 in kind else 0
    if png:
        cache = xf.__dict__.setdefault("png_tex", {})
        ck = (fi, os.path.abspath(png))
        if ck not in cache:
            cache[ck] = _new_texture(xf, fi, png, struct.unpack_from(">I", slots[diffuse], 4)[0], cache.get("max", 1024))
        struct.pack_into(">I", slots[diffuse], 4, cache[ck])
    if flat:
        # the other maps (normal map) follow the OLD UV layout and would light the new mesh in blotches: flatten
        for i in range(nt):
            if i != diffuse and kind[i] == 6:
                fc = xf.__dict__.setdefault("flat_norm", {})
                if fi not in fc:
                    fc[fi] = _new_texture(xf, fi, None, struct.unpack_from(">I", slots[i], 4)[0], 32, flat=True)
                struct.pack_into(">I", slots[i], 4, fc[fi])
    off = xf.alloc_f(fi, b"\0" * (0x80 + 4 * nt + 0x14 * nt), 0x10)
    rec = bytearray(F[mkey:mkey + 0x80])
    struct.pack_into(">I", rec, 0x78, off + 0x80)
    struct.pack_into(">I", rec, 0x7C, xf.alloc_f(fi, name.encode("latin-1", "replace") + b"\0", 4))
    F[off:off + 0x80] = rec
    for i in range(nt):
        so = off + 0x80 + 4 * nt + 0x14 * i
        struct.pack_into(">I", F, off + 0x80 + 4 * i, so)
        F[so:so + 0x14] = slots[i]
    return off


def _clone_primitive(xf, fi, mesh, tpl):
    """Append a copy of primitive tpl (own vertex-stream record, shared element table) to a mesh."""
    import copy
    F = xf.F[fi]
    prim = bytearray(F[tpl.offset:tpl.offset + 0xB0])
    vs_old = tpl.x360_src["vs"]
    vs = xf.alloc_f(fi, bytes(F[vs_old:vs_old + 0x38]), 0x10)
    mat = _new_material(xf, fi, tpl.material.offset, None, 0, (tpl.material.name or "mat") + "_x", False)
    struct.pack_into(">I", prim, 0x88, mat)
    struct.pack_into(">I", prim, 0x98, vs)
    off = xf.alloc_f(fi, bytes(prim), 0x10)
    cnt, ptr = X.be32(F, mesh.offset + 0x10), X.be32(F, mesh.offset + 0x14)
    old = getattr(mesh, "_pt", None) or [X.be32(F, ptr + 4 * i) for i in range(cnt)]
    mesh._pt = old + [off]
    tab = xf.alloc_f(fi, b"".join(struct.pack(">I", x) for x in mesh._pt), 4)
    struct.pack_into(">II", F, mesh.offset + 0x10, len(mesh._pt), tab)
    new = copy.copy(tpl)
    new.offset = off
    new.x360_src = dict(tpl.x360_src, vs=vs)
    new.material = copy.copy(tpl.material)
    new.material.offset = mat
    mesh.primitives.append(new)
    return new


def _replace_mesh(xf, fi, tree, gname, bidx, prims, ob, GL, groups, objpath, all_lods=False, max_tex=1024,
                  keep_normal_maps=False):
    """Rebuild the exported primitives of one mesh from a differently shaped OBJ object: faces go to the primitive whose
    material they use (a material name the mesh does not have takes the next unused primitive, or a new one), skin weights
    come from the nearest original vertices, new diffuse textures come from the .mtl's map_Kd PNGs."""
    from .sifwiiimport import _read_mtl
    xf.__dict__.setdefault("png_tex", {})["max"] = max_tex
    # position of this group among the meshes of its branch (LOD meshes of one branch can share the same, truncated, name:
    # compare the primitive lists, not the names, or every LOD after the first would rebuild LOD1 again and stay unchanged)
    gi = next(i for i, g in enumerate(groups) if g[2] is prims)
    occ = sum(1 for g in groups[:gi] if g[1] == bidx)
    mesh = tree.branches[bidx].meshes[occ if all_lods else 0]
    names = _mat_names(tree, groups)
    prims = [p for p in prims if p.positions is not None and len(p.positions)]
    oP = np.concatenate([np.asarray(p.positions, np.float64) for p in prims])
    oK = np.concatenate([np.asarray(p.skin) if p.skin is not None else np.zeros((len(p.positions), 4, 2), np.uint8)
                         for p in prims])
    has_skin = any(p.skin is not None for p in prims)
    cands = sorted(prims, key=lambda p: (not p.x360_src["inline"], -len(p.positions)))
    free = list(dict.fromkeys(p.material.offset if p.material else 0 for p in cands))
    mat_of, groups_new, new_tex = {}, {}, {}
    mtl = _read_mtl(objpath)
    own = {t.name.lower().rsplit(".", 1)[0] for t in xf.model.forests[fi].textures.values()}
    order = [m for m in dict.fromkeys(mn for mn, _c in ob["faces"])]
    known = [m for m in order if names.get(m, names.get(re.sub(r"\.\d+$", "", m))) is not None]
    for mname in known + [m for m in order if m not in known]:       # the model's own materials claim their primitives first
        base = re.sub(r"\.\d+$", "", mname)
        key = names.get(mname, names.get(base))
        if key is None:
            avail = [k for k in free if k not in mat_of.values()]
            if avail:
                key = avail[0]
            else:                                                  # more materials than primitives: add primitives
                tpl = next((p for p in cands if p.x360_src["inline"]), cands[0])
                if not tpl.x360_src["inline"]:
                    raise ValueError("%s: cannot add a primitive to %s (only skinned half-float primitives)"
                                     % (os.path.basename(objpath), gname))
                newp = _clone_primitive(xf, fi, mesh, tpl)
                prims.append(newp)
                cands.append(newp)
                key = newp.material.offset
                free.append(key)
            png = mtl.get(mname) or mtl.get(base)
            if png:
                new_tex[key] = (png, mname)
        else:
            png = mtl.get(mname) or mtl.get(base)
            if png and os.path.splitext(os.path.basename(png))[0].lower() not in own:
                new_tex[key] = (png, mname)
        mat_of[mname] = key
    for mname, corners in ob["faces"]:
        groups_new.setdefault(mat_of[mname], []).append(corners)
    new_mats = {k: _new_material(xf, fi, k, png, max_tex, nm, not keep_normal_maps) for k, (png, nm) in new_tex.items()}
    if not keep_normal_maps:
        for k in groups_new:
            if k in new_mats or not k:
                continue
            nt_, tp_ = X.be32(xf.F[fi], k + 0x74), X.be32(xf.F[fi], k + 0x78)
            Fm = xf.F[fi]
            if any(((X.be32(Fm, X.be32(Fm, tp_ + 4 * i)) >> 16) & 0xFF) == 6 for i in range(nt_)):
                new_mats[k] = _new_material(xf, fi, k, None, 0, sifmod._cstr(Fm, X.be32(Fm, k + 0x7C)) + "_flat")
    done = set()
    summary = []
    for wp in prims:
        mkey = wp.material.offset if wp.material else 0
        faces = groups_new.get(mkey) if mkey not in done else None
        done.add(mkey)
        if faces:
            cid, P, N, UV, tris = {}, [], [], [], []
            for corners in faces:
                ids = []
                for c in corners:
                    if c not in cid:
                        cid[c] = len(P)
                        P.append(GL["v"][c[0]])
                        UV.append(GL["vt"][c[1]] if c[1] >= 0 and GL["vt"] else [0, 0])
                        N.append(GL["vn"][c[2]] if c[2] >= 0 and GL["vn"] else [0, 1, 0])
                    ids.append(cid[c])
                for i in range(1, len(ids) - 1):
                    tris += [ids[0], ids[i], ids[i + 1]]
            P = np.asarray(P, np.float64)
        else:
            P = np.asarray([[0, 0, 0], [1e-3, 0, 0], [0, 1e-3, 0]], np.float64)
            N, UV, tris = [[0, 1, 0]] * 3, [[0, 0]] * 3, [0, 1, 2]
        skin = None
        if has_skin and any(f == X.FMT_UBYTE4N for f, _u, _o in _elements(xf.F[fi], wp.x360_src)):
            idx, dist = _nearest(P, oP, 3)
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
                ws = [int(round(x / tot * 255)) for _, x in top] or [255]
                ws[0] += 255 - sum(ws)
                for k, ((pi, _x), wv) in enumerate(zip(top, ws)):
                    skin[i, k] = (wv, pi)
        nt = rebuild_primitive(xf, fi, wp, P, np.asarray(N), np.asarray(UV), tris, skin)
        if faces and mkey in new_mats:
            struct.pack_into(">I", xf.F[fi], wp.offset + 0x88, new_mats[mkey])
        summary.append("%d tris" % nt if faces else "emptied")
    warn = "" if GL["vt"] else "  WARNING: the OBJ has no UV coordinates (Blender export: tick UV Coordinates and Materials)"
    return "%s: rebuilt (%s)%s" % (gname, ", ".join(summary), warn)


def import_obj(zif_path, zig_path, folder, out_zif, out_zig, all_lods=False, tol=2e-4, log=print, max_tex=1024,
               keep_normal_maps=False, flip_v=False):
    zif_buf = open(zif_path, "rb").read()
    zig_buf = open(zig_path, "rb").read()
    model = sifmod.load(zif_buf, zig_buf, platform="x360")
    zif_out, zig_out = bytearray(zif_buf), bytearray(zig_buf)
    base = 4 + _fore_base(zif_buf[4:])                       # the .zif starts with a u32 length prefix
    stem_re = re.compile(r"(?:_forest(\d+))?_tree(\d+)\.obj$", re.I)
    files = sorted(f for f in glob.glob(os.path.join(folder, "*.obj")) if stem_re.search(f))
    if not files:
        raise ValueError("no *_treeNN.obj files in %s" % folder)
    changed = 0
    replace = []
    for path in files:
        mm = stem_re.search(path)
        fo = model.forests[int(mm.group(1) or 0)]
        ti = int(mm.group(2))
        if ti >= len(fo.trees):
            raise ValueError("%s: no tree %d" % (os.path.basename(path), ti))
        groups = sifmod.tree_groups(fo.trees[ti], all_lods)
        objs, _GL = _parse_obj(path)
        by_bidx = {}
        for ob in objs:
            by_bidx.setdefault(ob[0], []).append(ob)
        pairs = []
        for g in groups:
            lst = by_bidx.get(g[1])
            if lst:
                pairs.append((g, lst.pop(0)))
        if not pairs and len(files) == 1:
            _fb = sifmod.single_object_fallback(fo.trees[ti], objs, log)
            if _fb:
                groups, pairs = _fb
                all_lods = True
        if not pairs:
            raise ValueError("%s: none of its objects match this model: object names must end in the branch number of the exported ones (_2 ...), or the OBJ may hold ONE object, which then replaces the tree's main mesh; otherwise re-export into an empty folder"
                             % os.path.basename(path))
        nfile = 0
        for (gname, bidx, prims), (obidx, oprims) in pairs:
            total = sum(len(p.positions) for p in prims)
            if len(oprims["v"]) != total:
                if not oprims["faces"]:
                    raise ValueError("%s: object %s has no faces" % (os.path.basename(path), gname))
                o_, G_ = _flip_v_copy(oprims, _GL) if flip_v else (oprims, _GL)     # flip_v only for the replaced meshes
                replace.append((model.forests.index(fo), fo.trees[ti], gname, bidx, prims, o_, G_, groups, path))
                continue
            pos0 = 0
            for p in prims:
                n = len(p.positions)
                sl = slice(pos0, pos0 + n)
                pos0 += n
                src = getattr(p, "x360_src", None)
                if src is None:
                    raise ValueError("not an Xbox 360 model")
                newp = np.asarray(oprims["v"][sl], np.float64)
                old = np.asarray(p.positions, np.float64)
                gbase = 4 + src["gpu"] + src["voff"]            # the .zig has a u32 length prefix too
                bad = np.where(np.abs(newp - old).max(1) > tol)[0]
                for i in bad:
                    if src["inline"]:
                        o = gbase + i * src["stride"] + (src["pos_at"] or 0)
                        zig_out[o:o + 12] = struct.pack(">3f", *newp[i])
                    else:
                        if np.abs(newp[i]).max() > 60000:
                            raise ValueError("%s: vertex too far out for half-float storage" % os.path.basename(path))
                        o = base + fo.data_offset + src["ppos"] + i * src["pstride"]
                        zif_out[o:o + 6] = np.asarray(newp[i], ">f2").tobytes()
                nfile += len(bad)
                if src["nrm_at"] is not None and p.normals is not None and len(oprims["vn"]) == total:
                    nv = np.asarray(oprims["vn"][sl], np.float64)
                    badn = np.where(np.abs(nv - np.asarray(p.normals, np.float64)).max(1) > 3e-2)[0]
                    for i in badn:
                        o = gbase + i * src["stride"] + src["nrm_at"]
                        w = struct.unpack_from(">I", zig_out, o)[0]
                        struct.pack_into(">I", zig_out, o, _pack_normal(nv[i], w))
                    nfile += len(badn)
                if src["uv_at"] is not None and p.uvs is not None and len(oprims["vt"]) == total:
                    uv = np.asarray(oprims["vt"][sl], np.float64)
                    badu = np.where(np.abs(uv - np.asarray(p.uvs, np.float64)).max(1) > 2e-3)[0]
                    for i in badu:
                        o = gbase + i * src["stride"] + src["uv_at"][0]
                        zig_out[o:o + 4] = np.asarray(uv[i], ">f2").tobytes()
                    nfile += len(badu)
        log("%s: %d attribute value(s) rewritten" % (os.path.basename(path), nfile))
        changed += nfile
    if replace:
        xf = X360File(bytes(zif_out), bytes(zig_out))
        for item in replace:
            log(_replace_mesh(xf, *item, all_lods=all_lods, max_tex=max_tex, keep_normal_maps=keep_normal_maps))
            changed += 1
        for fi in range(xf.nf):
            _register_textures(xf, fi)
        zif_out, zig_out = xf.finish()
    open(out_zif, "wb").write(bytes(zif_out))
    open(out_zig, "wb").write(bytes(zig_out))
    return changed
