"""PS3 model import: write edited OBJ geometry (from sif-export) back into a copy of a PS3 .zif/.zig.

Same vertex count and order as the export: positions (float32 in the .zif), normals (packed 11:11:10, in the .zif or in the
.zig record) and UVs (half floats in the .zig record) are rewritten where they changed; everything else stays, so an untouched
export gives a byte-identical file.

Different vertex count (EXPERIMENTAL, only checked by re-exporting, never in the game): the object's primitives are rebuilt.
Faces go to the primitive whose material they use; every new segment is a copy of an original segment's job table (so palette,
vertex format and constants stay) with new position / skin / normal / UV / index data appended to the files. Indices are written
as an EDGE stream with every triangle spelled out; skin weights come from the nearest vertices of the original segment; the
per-vertex "side stream" in the .zig (format not understood) is copied from the nearest original vertex. A material name the
model does not have takes an unused primitive or a cloned one (copy of a template primitive); its map_Kd PNG becomes a new DXT
texture (registered in the forest's texture table) used by a copy of the template material.

Works on decompressed files; the result is decompressed (use ps3-compress afterwards).
"""
import glob
import os
import re
import struct

import numpy as np

from . import sif as sifmod
from .sifwiiimport import _mat_names, _nearest
from .sifx360import import _parse_obj


def pack_x11y11z10(n):
    """inverse of sif.unpack_x11y11z10 for one unit vector"""
    def comp(v, bits):
        sc = (1 << (bits - 1)) - 1
        q = int(round(max(-1.0, min(1.0, float(v))) * sc))
        return q & ((1 << bits) - 1)
    return comp(n[0], 11) | (comp(n[1], 11) << 11) | (comp(n[2], 10) << 22)


COMPACT_INDICES = True        # False: write every triangle as three explicit indices (the old, simplest stream)


def _strip_inorder(tris):
    """Same coding as the game's own streams: the triangles keep their order and every one that continues the previous
    triangle (cyclic rotation allowed) is written with one index (codes 0-2), else with three (code 3). Re-encoding the
    original streams this way reproduces all 162 of Shadow's byte for byte."""
    items, cur = [], None
    for t in tris:
        f = None
        if cur:
            a, b, c = cur
            for code, (p, q) in ((2, (b, a)), (1, (c, b)), (0, (a, c))):
                for r in (t, (t[1], t[2], t[0]), (t[2], t[0], t[1])):
                    if (r[0], r[1]) == (p, q):
                        f = (code, r, r[2])
                        break
                if f:
                    break
        if f:
            items.append(f)
            cur = f[1]
        else:
            items.append((3, tuple(t), None))
            cur = tuple(t)
    return items


def _strip_order(tris):
    """Triangles [(x,y,z)...] -> list of (code, triangle-as-rotated, new_vertex) following edge-adjacent triangles.
    Code 3 starts a triangle with three explicit indices; codes 0/1/2 add one index to the previous triangle (a,b,c):
    2 -> (b,a,v), 1 -> (c,b,v), 0 -> (a,c,v). Winding is kept (only cyclic rotations are used)."""
    n = len(tris)
    edge = {}                                              # directed edge (p,q) -> triangle ids that contain it
    for t, (x, y, z) in enumerate(tris):
        for p, q in ((x, y), (y, z), (z, x)):
            edge.setdefault((p, q), []).append(t)
    used = [False] * n
    out = []
    nxt_start = 0
    cur = None
    while True:
        if cur is None:
            while nxt_start < n and used[nxt_start]:
                nxt_start += 1
            if nxt_start >= n:
                break
            t = nxt_start
            used[t] = True
            out.append((3, tris[t], None))
            cur = tris[t]
            continue
        a, b, c = cur
        found = None
        # the new triangle must contain the reversed edge of one of the three edges used by the code
        for code, (p, q) in ((2, (a, b)), (1, (b, c)), (0, (c, a))):
            # code 2: (b,a,v) has edge b->a ; code 1: (c,b,v) has edge c->b ; code 0: (a,c,v) has edge a->c
            for t in edge.get((q, p), ()):
                if used[t]:
                    continue
                x, y, z = tris[t]
                for r in ((x, y, z), (y, z, x), (z, x, y)):
                    if (r[0], r[1]) == (q, p):
                        found = (code, t, r)
                        break
                if found:
                    break
            if found:
                break
        if not found:
            cur = None
            continue
        code, t, r = found
        used[t] = True
        out.append((code, r, r[2]))
        cur = r
    return out


def encode_edge_indices(tris, vc, compact=None, keep_order=False):
    """Triangles (flat list of local vertex ids, every id 0..vc-1 used) -> (EDGE index stream, order).
    The stream is the same layout the game's own files use: a "new vertex" bit per index, 2-bit triangle codes and bit-packed
    16-bit-lane-accumulated deltas for re-used vertices. With compact (default COMPACT_INDICES) triangles that share an edge with
    the previous one are written with codes 0-2 (one index instead of three); otherwise every triangle is code 3.
    `order[k]` is the old id of the vertex that becomes id k: the decoder numbers new vertices in order of first use, so the
    vertex arrays have to be written in that order. Triangle order may change in compact mode (the set of triangles and their
    winding do not)."""
    if compact is None:
        compact = COMPACT_INDICES
    tris = [int(i) for i in tris]
    if compact:
        return _encode_edge(tris, vc, True, keep_order)
    return _encode_edge(tris, vc, False)


def _encode_edge(tris, vc, compact, keep_order=False):
    T = [tuple(tris[i:i + 3]) for i in range(0, len(tris) - len(tris) % 3, 3)]
    if compact:
        items = _strip_inorder(T) if keep_order else _strip_order(T)
        codes_l = [c for c, _, _ in items]
        seq_old = []
        for c, r, v in items:
            seq_old += list(r) if c == 3 else [v]
    else:
        codes_l = [3] * len(T)
        seq_old = tris
    return _pack_edge(codes_l, seq_old, vc)


def _pack_edge(codes_l, seq_old, vc):
    """2-bit triangle codes + the index sequence (one entry per index slot; strip codes 0-2 take one) -> (stream, order)."""
    first, order = {}, []
    for i in seq_old:
        if i not in first:
            first[i] = len(order)
            order.append(i)
    if len(order) != vc:
        raise ValueError("encode_edge_indices: %d of %d vertices used" % (len(order), vc))
    want = len(seq_old)
    ooo = want - vc
    nt = len(codes_l)
    control = (want + 7) // 8
    flags = bytearray(control)
    targets = []
    nxt = 0
    for b, i in enumerate(seq_old):
        k = first[i]
        if k == nxt:
            nxt += 1                                            # "new" index: bit stays 0
        else:
            flags[b >> 3] |= 0x80 >> (b & 7)
            targets.append(k)
    sd = []                                                     # signed deltas per 8-lane accumulator
    acc = [0] * 8
    for j, k in enumerate(targets):
        d = (k - acc[j & 7]) & 0xFFFF
        if d >= 0x8000:
            d -= 0x10000
        sd.append(d)
        acc[j & 7] = k
    if sd:
        # like the game's own streams: the deltas are stored as unsigned bpd-bit values with the offset added
        lo, hi = min(min(sd), 0), max(max(sd), 0)
        bpd = max(1, (hi - lo).bit_length())
        off = -lo
    else:
        bpd, off = 0, 0
    codes = bytearray((nt * 2 + 7) // 8)
    for t, c in enumerate(codes_l):
        codes[t // 4] |= c << (6 - 2 * (t & 3))
    bits = 0
    for d in sd:
        bits = (bits << bpd) | ((d + off) & ((1 << bpd) - 1))
    nbits = len(sd) * bpd
    pad = (-nbits) % 8
    dbytes = (bits << pad).to_bytes((nbits + pad) // 8, "big") if sd else b""
    out = struct.pack(">HHHBB", ooo, off, control, bpd, 0) + bytes(flags) + bytes(codes) + dbytes
    out += b"\0" * ((-len(out)) % 16)
    return out, order


def _unit(v):
    v = np.asarray(v, np.float64)
    ln = np.linalg.norm(v)
    return v / ln if ln > 1e-9 else v


def import_obj(zif_path, zig_path, folder, out_zif, out_zig, all_lods=False, tol=1e-5, log=print, force_replace=False, cap=None,
               max_tex=1024, keep_normal_maps=False, **_):
    zif_in = open(zif_path, "rb").read()
    zig_in = open(zig_path, "rb").read()
    model = sifmod.load(zif_in, zig_in, platform="ps3")
    sif_out = bytearray(model.sif)
    sig_out = bytearray(model.sig)
    fore = 0
    while True:                                           # file offset of the FORE data
        tag = bytes(sif_out[fore:fore + 4])
        size = struct.unpack_from(">I", sif_out, fore + 4)[0]
        if tag == b"FORE":
            fore += 16
            break
        if size < 16 or fore + size >= len(sif_out):
            raise ValueError("no FORE chunk")
        fore += size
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
        base = fore + fo.data_offset                       # file offset of the forest's data
        for (gname, bidx, prims), (obidx, oprims) in pairs:
            total = sum(len(p.positions) for p in prims)
            mnames = _mat_names(fo.trees[ti], groups)
            new_mat = any(mnames.get(m, mnames.get(re.sub(r"\.\d+$", "", m))) is None for m, _c in oprims["faces"])
            if len(oprims["v"]) != total or new_mat or (force_replace and oprims["faces"]):
                if not oprims["faces"]:
                    raise ValueError("%s: object %s has no faces" % (os.path.basename(path), gname))
                replace.append((model.forests.index(fo), fo.trees[ti], gname, bidx, prims, oprims, _GL, groups, path))
                continue
            pos0 = uv0 = nn0 = 0                                # UVs / normals are only exported for primitives that have them
            n_uv = sum(len(p.positions) for p in prims if p.uvs is not None)
            n_nn = sum(len(p.positions) for p in prims if p.normals is not None)
            for p in prims:
                n = len(p.positions)
                P_old = np.asarray(p.positions, np.float64)
                N_old = None if p.normals is None else np.asarray(p.normals, np.float64)
                U_old = None if p.uvs is None else np.asarray(p.uvs, np.float64)
                P_new = np.asarray(oprims["v"][pos0:pos0 + n], np.float64)
                N_new = U_new = None
                if p.normals is not None:
                    if len(oprims["vn"]) == n_nn:
                        N_new = np.asarray(oprims["vn"][nn0:nn0 + n], np.float64)
                    nn0 += n
                if p.uvs is not None:
                    if len(oprims["vt"]) == n_uv:
                        U_new = np.asarray(oprims["vt"][uv0:uv0 + n], np.float64)
                    uv0 += n
                pos0 += n
                for (first, vc, _table), info in zip(p.segments, p.seg_info):
                    sl = slice(first, first + vc)
                    for i in np.where(np.abs(P_new[sl] - P_old[sl]).max(1) > tol)[0]:
                        o = base + info["pos"] + 12 * i
                        sif_out[o:o + 12] = struct.pack(">3f", *P_new[sl][i])
                        nfile += 1
                    if N_new is not None and N_old is not None and info["nrm"]:
                        kind, ptr, rec = info["nrm"]
                        for i in np.where(np.abs(N_new[sl] - N_old[sl]).max(1) > 1e-2)[0]:
                            word = pack_x11y11z10(_unit(N_new[sl][i]))
                            if kind == "F":
                                struct.pack_into(">I", sif_out, base + ptr + rec * i, word)
                            else:
                                struct.pack_into(">I", sig_out, ptr + rec * i, word)
                            nfile += 1
                    if U_new is not None and U_old is not None and info["uv"]:
                        gb, rec, at = info["uv"]
                        for i in np.where(np.abs(U_new[sl] - U_old[sl]).max(1) > 2e-3)[0]:
                            o = gb + rec * i + at
                            sig_out[o:o + 4] = np.asarray(U_new[sl][i], ">f2").tobytes()
                            nfile += 1
        log("%s: %d value(s) rewritten" % (os.path.basename(path), nfile))
        changed += nfile
    if replace:
        caps = {}
        for fo in model.forests:
            for t in fo.trees:
                for g in sifmod.tree_groups(t, True):
                    for p in g[2]:
                        for _f, vc, _t in p.segments:
                            caps[p.stride] = max(caps.get(p.stride, 0), vc)
        caps = {k: min(max(v, 600), 2400) for k, v in caps.items()}
        if cap:
            caps = {k: cap for k in caps}
        pf = Ps3File(bytes(sif_out), bytes(sig_out))
        for item in replace:
            log(_replace_mesh(pf, *item, caps, all_lods=all_lods, max_tex=max_tex, keep_normal_maps=keep_normal_maps))
            changed += 1
        for fi in range(pf.nf):
            _register_textures(pf, fi)
        sif_out, sig_out = pf.finish()
    open(out_zif, "wb").write(bytes(sif_out))
    open(out_zig, "wb").write(bytes(sig_out))
    return changed


class Ps3File:
    """A PS3 .zif/.zig pair whose forests can grow: new data is appended to a forest (or to the .zig), later forests move."""

    def __init__(self, zif, zig):
        self.G = bytearray(zig)
        self.chunks = []
        o = 0
        while o + 16 <= len(zif):
            tag = zif[o:o + 4]
            size, s2, marker = struct.unpack_from(">III", zif, o + 4)
            if marker != 0x44332211 or size < 16:
                break
            self.chunks.append([tag, size, s2, marker, zif[o + 16:o + size]])
            o += size
        self.tail = zif[o:]
        fc = next((c for c in self.chunks if c[0] == b"FORE"), None)
        if fc is None:
            raise ValueError("no FORE chunk - is this a PS3 .zif?")
        D = fc[4]
        self.nf = struct.unpack_from(">I", D, 0)[0]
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
        self.model = sifmod.load(zif, zig, platform="ps3")

    def alloc_f(self, fi, data, align=0x10):
        F = self.F[fi]
        F.extend(b"\0" * ((-len(F)) % align))
        off = len(F)
        F.extend(data)
        return off

    def alloc_g(self, data, align=0x10, fi=None):
        """Append to the .zig. Returns the offset as it is stored: with fi, relative to that forest's gpu base
        (entry word 3; 0x17000 for the Shadow prototype's shadow.Forest) - used by the UV records (table +0xEC) and
        the textures; without fi absolute in the .zig - used by the side stream (table +0x14)."""
        self.G.extend(b"\0" * ((-len(self.G)) % align))
        off = len(self.G)
        self.G.extend(data)
        return off - (self.ents[fi][3] if fi is not None else 0)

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
        out = bytearray()
        for tag, size, s2, marker, body in self.chunks:
            if tag == b"FORE":
                data = D + b"\0" * ((-(16 + len(D))) % 0x80)
                size_new = 16 + len(data)
                s2_new = s2 - size + size_new
            else:
                data, size_new, s2_new = body, size, s2
            out += tag + struct.pack(">III", size_new, s2_new, marker) + data
        self.G.extend(b"\0" * ((-len(self.G)) % 0x1000))                 # the originals are 4 KB multiples
        return bytes(out) + self.tail, bytes(self.G)


def _pad16(b):
    return bytes(b) + b"\0" * ((-len(b)) % 16)


def _blend_skin(P, sP, sK, idx, dist):
    skin = np.zeros((len(P), 4, 2), np.uint8)
    for i in range(len(P)):
        acc = {}
        for j in range(idx.shape[1]):
            wt = 1.0 / (dist[i, j] + 1e-4) ** 2
            for wv, pi in sK[idx[i, j]]:
                if wv:
                    acc[int(pi)] = acc.get(int(pi), 0.0) + wt * wv / 255.0
        top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
        tot = sum(x for _, x in top) or 1.0
        ws = [int(round(x / tot * 255)) for _, x in top] or [255]
        ws[0] += 255 - sum(ws)
        for k, ((pi, _x), wv) in enumerate(zip(top, ws)):
            skin[i, k] = (wv, pi)
    return skin


def _build_segment(pf, fi, p, k, P, N, UV, tris, vs_fix=None, keep_order=False):
    """Write one new segment (positions, skin, normals, UV records, indices, side stream) by cloning the table of the original
    segment k of primitive p. Returns the new table (0x100 bytes)."""
    F, G = pf.F[fi], pf.G
    first, svc, table = p.segments[k]
    info = p.seg_info[k]
    nv = len(P)
    sP = np.asarray(p.positions[first:first + svc], np.float64)
    raw, order = encode_edge_indices(tris, nv, keep_order=keep_order)
    P, N, UV = P[order], N[order], UV[order]
    idx, dist = _nearest(P, sP, 3)
    j = idx[:, 0]
    ident = nv == svc and np.abs(P - sP).max() < 1e-9
    if ident:                     # same vertices as the original segment: keep every per-vertex value
        idx = np.tile(np.arange(nv)[:, None], (1, 3))
        dist = np.zeros((nv, 3))
        j = np.arange(nv)
    t = bytearray(F[table:table + 0x100])
    r32 = lambda o: struct.unpack_from(">I", t, o)[0]
    w32 = lambda o, v: struct.pack_into(">I", t, o, v)
    if vs_fix and r32(0xE0) == vs_fix[0]:                              # single-segment primitives point at their own vertex-stream record
        w32(0xE0, vs_fix[1])

    data = _pad16(np.asarray(P, ">f4").tobytes())                      # positions
    ptr = pf.alloc_f(fi, data)
    w32(0x74, ptr)
    if len(data) > 0x4000:                                             # one DMA moves at most 16 KB: the rest is a second block
        w32(0x70, 0x4000)
        w32(0x78, len(data) - 0x4000)
        w32(0x7C, ptr + 0x4000)
    else:
        w32(0x70, len(data))
        w32(0x78, 0)
        w32(0x7C, 0)

    if info["skin"] is not None:                                       # skin: weights blended from the nearest original vertices
        sK = np.asarray(p.skin[first:first + svc])
        data = _pad16((sK.astype(np.uint8) if ident else _blend_skin(P, sP, sK, idx, dist)).tobytes())
        w32(0x60, len(data))
        w32(0x64, pf.alloc_f(fi, data))

    nk = info["nrm"]
    if nk is not None and nk[0] == "F":                                # normals in the .zif
        rec_n = nk[2]
        words = np.zeros((nv, rec_n // 4), np.uint32)
        if rec_n == 12:                                                # words 1-2 (tangent-like) come from the nearest vertex
            src = np.frombuffer(bytes(F[nk[1]:nk[1] + svc * 12]), ">u4").reshape(svc, 3)
            words[:] = src[j]
        words[:, 0] = [pack_x11y11z10(_unit(n)) for n in N]
        data = _pad16(words.astype(">u4").tobytes())
        w32(0x88, len(data))
        w32(0x8C, pf.alloc_f(fi, data))
    elif r32(0x88):
        raise ValueError("unsupported segment layout (normals outside the .zif)")

    cfg = bytes(F[r32(0x34):r32(0x34) + r32(0x30)]) if r32(0x30) else b""   # index stream (+ the config block in front of it)
    ptr = pf.alloc_f(fi, cfg + raw)
    if cfg:
        w32(0x34, ptr)
    w32(0x40, len(raw))
    w32(0x44, ptr + len(cfg))

    if info["uv"] is not None:                                         # UV (and G normal) records in the .zig
        base, rc, at = info["uv"]
        src = np.frombuffer(bytes(G[base:base + rc * svc]), np.uint8).reshape(svc, rc)
        rec = src[j].copy()
        rec[:, at:at + 4] = np.frombuffer(np.asarray(UV, ">f2").tobytes(), np.uint8).reshape(nv, 4)
        if rc >= 8 and at == 0:                                        # UV1: keep the original UV1 / UV0 relation (tiling factor)
            u0 = np.frombuffer(src[:, 0:4].tobytes(), ">f2").astype(np.float64).reshape(svc, 2)
            u1 = np.frombuffer(src[:, 4:8].tobytes(), ">f2").astype(np.float64).reshape(svc, 2)
            den = (u0 ** 2).sum(0)
            kk = (u0 * u1).sum(0) / np.where(den > 1e-9, den, 1.0)
            if den.min() > 1e-6 and np.abs(u1 - u0 * kk).max() < 0.02 * max(1.0, np.abs(u1).max()):
                rec[:, 4:8] = np.frombuffer(np.asarray(UV * kk, ">f2").tobytes(), np.uint8).reshape(nv, 4)
        if nk is not None and nk[0] == "G":
            rec[:, 0:4] = np.frombuffer(np.asarray([pack_x11y11z10(_unit(n)) for n in N], ">u4").tobytes(), np.uint8).reshape(nv, 4)
        w32(0xEC, pf.alloc_g(rec.tobytes(), 0x10, fi))

    sp, ss = r32(0x14), r32(0x1C)                                 # side stream (per-vertex data, layout not fully known)
    groups = (svc + 7) // 8
    if ss and groups and ss % groups == 0 and (ss // groups) % 8 == 0 and sp + ss <= len(G):
        unit = ss // groups
        e = unit // 8
        blk = bytes(G[sp:sp + ss])
        ng = (nv + 7) // 8
        if blk == blk[:unit] * groups:                                 # the "default" pattern: just repeat it
            new = blk[:unit] * ng
        else:
            # the stream is bit-packed per group of 8 vertices (header words + packed deltas), so a group is only meaningful as a
            # whole: every new group takes the complete group of the original vertex nearest to its first vertex
            new = bytearray(ng * unit)
            for g in range(ng):
                s = int(j[min(g * 8, nv - 1)]) // 8
                new[g * unit:(g + 1) * unit] = blk[s * unit:(s + 1) * unit]
            new = bytes(new)
        w32(0x14, pf.alloc_g(new, 0x10))
        w32(0x1C, len(new))
    return bytes(t)


def _rebuild_primitive(pf, fi, p, P, N, UV, tris, cap):
    """Replace the geometry of primitive p: triangles are split over copies of the original segments (nearest original vertex
    decides which one), and over more segments when one would get more than `cap` vertices."""
    P, N, UV = np.asarray(P, np.float64), np.asarray(N, np.float64), np.asarray(UV, np.float64)
    tris = np.asarray(tris, np.int64).reshape(-1, 3)
    oP = np.asarray(p.positions, np.float64)
    near, _d = _nearest(P, oP, 1)
    firsts = [f for f, _v, _t in p.segments]
    seg_of = np.searchsorted(np.asarray(firsts), near[:, 0], side="right") - 1
    tseg = np.array([np.bincount(seg_of[t], minlength=len(firsts)).argmax() for t in tris], np.int64)
    new_tables = []
    total = 0
    for k in range(len(firsts)):
        mine = tris[tseg == k]
        if not len(mine):
            continue
        chunk, used = [], {}
        def flush():
            nonlocal total
            if not chunk:
                return
            ids = list(used)
            loc = {v: i for i, v in enumerate(ids)}
            lt = [loc[v] for t in chunk for v in t]
            new_tables.append(_build_segment(pf, fi, p, k, P[ids], N[ids], UV[ids], lt, getattr(p, "_vs_fix", None)))
            total += len(ids)
        for t in mine:
            add = [int(v) for v in t if int(v) not in used]
            if len(used) + len(set(add)) > cap and chunk:
                flush()
                chunk, used = [], {}
                add = [int(v) for v in t]
            for v in add:
                used[v] = 1
            chunk.append([int(v) for v in t])
        flush()
    if not new_tables:
        raise ValueError("no triangles")
    packed = pf.alloc_f(fi, b"".join(new_tables), 0x100)
    F = pf.F[fi]
    struct.pack_into(">I", F, p.offset + 0x8C, len(new_tables))
    struct.pack_into(">I", F, p.offset + 0x90, packed)
    vs = struct.unpack_from(">I", F, p.offset + 0x98)[0]
    struct.pack_into(">I", F, vs + 8, p.stride * total)
    return len(tris), len(new_tables)


def _new_texture(pf, fi, png, template, max_tex, flat=False):
    """Append a DXT texture (full mip chain) made from png (or a flat normal map) to the .zig plus its record; returns the
    record offset. template: record offset of an existing texture (flags / remap are taken from it)."""
    from PIL import Image
    from . import sp3
    F = pf.F[fi]
    old_fmt = F[template + 4]
    if flat:
        img = np.zeros((32, 32, 4), np.uint8)
        img[...] = (255, 128, 255, 128)                 # the game's DXT5 normal-map encoding of "no bumps"
        fmt, name = 0x88, "FLAT_NORMAL.TGA"
    else:
        img = np.ascontiguousarray(np.array(Image.open(png).convert("RGBA")))
        h, w = img.shape[:2]

        def pow2(v):
            lo = 1 << max(2, int(v).bit_length() - 1)
            return lo if v - lo < 2 * lo - v else 2 * lo
        w, h = min(pow2(w), max_tex), min(pow2(h), max_tex)
        if (w, h) != (img.shape[1], img.shape[0]):
            img = np.array(Image.fromarray(img).resize((w, h), Image.LANCZOS))
        has_alpha = bool((img[..., 3] < 250).any())
        fmt = 0x88 if has_alpha or (old_fmt & 0x9F) != 0x86 else 0x86
        if fmt == 0x86:
            img = img.copy()
            img[..., 3] = 255
        name = os.path.basename(png)
    h, w = img.shape[:2]
    mips = max(w, h).bit_length()
    data = sp3._encode_face(img, dict(fmt=fmt, width=w, height=h, mips=mips))
    rec = bytearray(F[template:template + 0x20])
    struct.pack_into(">I", rec, 0, pf.alloc_f(fi, name.encode("latin-1", "replace") + b"\0", 4))
    rec[4], rec[5], rec[6], rec[7] = fmt, mips, 2, 0
    struct.pack_into(">HH", rec, 0x0C, w, h)
    struct.pack_into(">I", rec, 0x14, 0)
    struct.pack_into(">I", rec, 0x18, 0)
    struct.pack_into(">I", rec, 0x1C, pf.alloc_g(data, 0x100, fi))
    off = pf.alloc_f(fi, bytes(rec), 0x10)
    pf.__dict__.setdefault("new_tex", {}).setdefault(fi, []).append(off)
    return off


def _register_textures(pf, fi):
    """The engine only sets up textures that are listed in the forest's texture table (F+8 count, F+0xC pointer, F+0x1C)."""
    new = pf.__dict__.get("new_tex", {}).get(fi)
    if not new:
        return
    F = pf.F[fi]
    be = lambda o: struct.unpack_from(">I", F, o)[0]
    cnt, ptr = be(8), be(0xC)
    old = [be(ptr + 4 * i) for i in range(cnt)]
    tab = pf.alloc_f(fi, b"".join(struct.pack(">I", x) for x in old + new), 4)
    struct.pack_into(">I", F, 8, cnt + len(new))
    struct.pack_into(">I", F, 0xC, tab)
    if be(0x1C) == ptr:
        struct.pack_into(">I", F, 0x1C, tab)


def _new_material(pf, fi, mkey, png, max_tex, name, flat=True):
    """Copy of the material at mkey (its whole inline block: floats, slot table, slots) with a new diffuse texture (from png)
    and / or a flat normal map. Returns the new material's offset."""
    F = pf.F[fi]
    be = lambda o: struct.unpack_from(">I", F, o)[0]
    nt, tp = be(mkey + 0x70), be(mkey + 0x74)
    slot_ptrs = [be(tp + 4 * i) for i in range(nt)]
    end = max([mkey + 0x7C, tp + 4 * nt] + [so + 0x18 for so in slot_ptrs])
    blob = bytearray(F[mkey:end])
    new = pf.alloc_f(fi, bytes(blob), 0x10)
    delta = new - mkey
    for o in range(0x7C, len(blob), 4):                           # pointers into the block move with it
        v = struct.unpack_from(">I", blob, o)[0]
        if mkey + 0x7C <= v < end and (v & 3) == 0:
            struct.pack_into(">I", F, new + o, v + delta)
    struct.pack_into(">I", F, new + 0x78, pf.alloc_f(fi, name.encode("latin-1", "replace") + b"\0", 4))
    for o in (0x10, 0x2C, 0x3C, 0x74):                            # pointer words of the record itself
        v = be(new + o)
        if mkey + 0x7C <= v < end:
            struct.pack_into(">I", F, new + o, v + delta)
    nslots = [be(new + 0x74) + 4 * i for i in range(nt)]
    spt = [be(a) for a in nslots]
    kind = [(be(so) >> 16) & 0xFF for so in spt]
    diffuse = kind.index(2) if 2 in kind else 0
    if png:
        cache = pf.__dict__.setdefault("png_tex", {})
        ck = (fi, os.path.abspath(png))
        if ck not in cache:
            cache[ck] = _new_texture(pf, fi, png, be(spt[diffuse] + 4), cache.get("max", 1024))
        struct.pack_into(">I", F, spt[diffuse] + 4, cache[ck])
    if flat:
        for i in range(nt):
            if i != diffuse and kind[i] == 6:
                fc = pf.__dict__.setdefault("flat_norm", {})
                if fi not in fc:
                    fc[fi] = _new_texture(pf, fi, None, be(spt[i] + 4), 32, flat=True)
                struct.pack_into(">I", F, spt[i] + 4, fc[fi])
    return new


def _clone_primitive(pf, fi, mesh, tpl):
    """Append a copy of primitive tpl (own vertex-stream record, shared element table, own material copy) to a mesh."""
    import copy
    F = pf.F[fi]
    be = lambda o: struct.unpack_from(">I", F, o)[0]
    prim = bytearray(F[tpl.offset:tpl.offset + 0xB0])
    vs_old = be(tpl.offset + 0x98)
    vs = pf.alloc_f(fi, bytes(F[vs_old:vs_old + 0x44]), 0x10)
    mat = _new_material(pf, fi, tpl.material.offset, None, 0, (tpl.material.name or "mat") + "_x", False)
    struct.pack_into(">I", prim, 0x88, mat)
    struct.pack_into(">I", prim, 0x98, vs)
    off = pf.alloc_f(fi, bytes(prim), 0x10)
    cnt, ptr = be(mesh.offset + 0x10), be(mesh.offset + 0x14)
    old = getattr(mesh, "_pt", None) or [be(ptr + 4 * i) for i in range(cnt)]
    mesh._pt = old + [off]
    tab = pf.alloc_f(fi, b"".join(struct.pack(">I", x) for x in mesh._pt), 4)
    struct.pack_into(">II", F, mesh.offset + 0x10, len(mesh._pt), tab)
    new = copy.copy(tpl)
    new.offset = off
    new._vs_fix = (vs_old, vs)
    new.material = copy.copy(tpl.material)
    new.material.offset = mat
    mesh.primitives.append(new)
    return new


def _replace_mesh(pf, fi, tree, gname, bidx, prims, ob, GL, groups, objpath, cap_by_stride, all_lods=False, max_tex=1024,
                  keep_normal_maps=False):
    """Rebuild the exported primitives of one mesh from a differently shaped OBJ object. Faces go to the primitive whose material
    they use; a material name the model does not have takes the next unused primitive, or a new primitive is added; a PNG
    named by the .mtl's map_Kd that is not one of the model's textures becomes a new texture."""
    from .sifwiiimport import _read_mtl
    pf.__dict__.setdefault("png_tex", {})["max"] = max_tex
    # position of this group among the meshes of its branch (LOD meshes of one branch can share the same, truncated, name:
    # compare the primitive lists, not the names, or every LOD after the first would rebuild LOD1 again and stay unchanged)
    gi = next(i for i, g in enumerate(groups) if g[2] is prims)
    occ = sum(1 for g in groups[:gi] if g[1] == bidx)
    mesh = tree.branches[bidx].meshes[occ if all_lods else 0]
    names = _mat_names(tree, groups)
    prims = [p for p in prims if p.positions is not None and len(p.positions)]
    cands = sorted(prims, key=lambda p: (len(p.segments) != 1, -len(p.positions)))
    free = list(dict.fromkeys(p.material.offset if p.material else 0 for p in cands))
    mat_of, new_tex = {}, {}
    mtl = _read_mtl(objpath)
    own = {t.name.lower().rsplit(".", 1)[0] for t in pf.model.forests[fi].textures.values()}
    order = list(dict.fromkeys(m for m, _c in ob["faces"]))
    known = [m for m in order if names.get(m, names.get(re.sub(r"\.\d+$", "", m))) is not None]
    for mname in known + [m for m in order if m not in known]:       # the model's own materials claim their primitives first
        base = re.sub(r"\.\d+$", "", mname)
        key = names.get(mname, names.get(base))
        png = mtl.get(mname) or mtl.get(base)
        if key is None:
            avail = [k for k in free if k not in mat_of.values()]
            if avail:
                key = avail[0]
            else:                                                  # more materials than primitives: add a primitive
                tpl = cands[0]
                if tpl.material is None:
                    raise ValueError("%s: cannot add a primitive to %s" % (os.path.basename(objpath), gname))
                newp = _clone_primitive(pf, fi, mesh, tpl)
                prims.append(newp)
                cands.append(newp)
                key = newp.material.offset
                free.append(key)
            if png:
                new_tex[key] = (png, mname)
        elif png and os.path.splitext(os.path.basename(png))[0].lower() not in own:
            new_tex[key] = (png, mname)
        mat_of[mname] = key
    by_mat = {}
    for mname, corners in ob["faces"]:
        by_mat.setdefault(mat_of[mname], []).append(corners)
    new_mats = {k: _new_material(pf, fi, k, png, max_tex, nm, not keep_normal_maps) for k, (png, nm) in new_tex.items()}
    if not keep_normal_maps:                                       # the old normal maps follow the old UV layout: flatten
        F = pf.F[fi]
        for k in by_mat:
            if k in new_mats or not k:
                continue
            nt_, tp_ = struct.unpack_from(">II", F, k + 0x70)
            if any(((struct.unpack_from(">I", F, struct.unpack_from(">I", F, tp_ + 4 * i)[0])[0] >> 16) & 0xFF) == 6 for i in range(nt_)):
                new_mats[k] = _new_material(pf, fi, k, None, 0, sifmod._cstr(F, struct.unpack_from(">I", F, k + 0x78)[0]) + "_flat")
    done, summary = set(), []
    for p in prims:
        mkey = p.material.offset if p.material else 0
        faces = by_mat.get(mkey) if mkey not in done else None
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
        else:                                                           # emptied: one degenerate triangle
            o = np.asarray(p.positions[0], np.float64)
            P, N, UV, tris = [o, o, o], [[0, 1, 0]] * 3, [[0, 0]] * 3, [0, 1, 2]
        nt, ns = _rebuild_primitive(pf, fi, p, P, np.asarray(N), np.asarray(UV), tris, cap_by_stride.get(p.stride, 1000))
        if faces and mkey in new_mats:
            struct.pack_into(">I", pf.F[fi], p.offset + 0x88, new_mats[mkey])
        summary.append("%d tris/%d seg" % (nt, ns) if faces else "emptied")
    warn = "" if GL["vt"] else "  WARNING: the OBJ has no UV coordinates (Blender export: tick UV Coordinates and Materials)"
    return "%s: rebuilt (%s)%s" % (gname, ", ".join(summary), warn)
