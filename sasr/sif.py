"""PS3 .sif/.sig ("decompressed .zif/.zig") model reader for Sonic & SEGA All-Stars Racing.

Layout (big endian), following the solved format notes:
  .sif  = CPU part: chunks (FORE ...). The FORE data starts with a forest library:
          u32 count, then per forest (hash, name ptr, DataOffset, GpuOffset).
          Every pointer *inside* a forest is relative to DataOffset.
  .sig  = GPU part (textures, per-vertex normal/UV records).
Forest -> trees -> branches -> mesh -> primitives.  A primitive's packed block (ptr at +0x90) is a table of
8-byte (size, pointer) slots; triangle indices are Sony EDGE compressed (slot 08).
"""
import os
import struct

import numpy as np


def be32(b, o):
    return struct.unpack_from(">I", b, o)[0] if 0 <= o <= len(b) - 4 else 0


def be16(b, o):
    return struct.unpack_from(">H", b, o)[0] if 0 <= o <= len(b) - 2 else 0


def bef(b, o):
    return struct.unpack_from(">f", b, o)[0]


# ----------------------------------------------------------------------------- EDGE indices
def _bits(buf, start, count):
    v = 0
    for i in range(count):
        p = start + i
        bit = (buf[p >> 3] >> (7 - (p & 7))) & 1 if (p >> 3) < len(buf) else 0
        v = (v << 1) | bit
    return v


def decode_edge_indices(raw, vertex_count):
    """Sony EDGE compressed index stream -> list of triangle indices, or None when it does not fit vertex_count."""
    if len(raw) < 8 or vertex_count == 0:
        return None
    ooo, delta_off, control = struct.unpack_from(">HHH", raw, 0)
    bpd = raw[6]
    if control == 0 or bpd > 16 or (bpd == 0 and ooo) or 8 + control > len(raw):
        return None
    want = vertex_count + ooo
    if want > control * 8:
        return None
    two_off = 8 + control
    consumed = 0
    tris = 0
    while True:
        byte = two_off + tris // 4
        if byte >= len(raw):
            return None
        code = (raw[byte] >> (6 - 2 * (tris & 3))) & 3
        consumed += 3 if code == 3 else 1
        if consumed == want:
            tris += 1
            break
        if consumed > want:
            return None
        tris += 1
    n_off = two_off + (tris * 2 + 7) // 8
    n_size = (ooo * bpd + 7) // 8
    if n_off + n_size > len(raw):
        return None
    nbits = raw[n_off:n_off + n_size]
    acc = [0] * 8
    deltas = []
    for i in range(ooo):
        v = _bits(nbits, i * bpd, bpd)
        acc[i & 7] = (v - delta_off + acc[i & 7]) & 0xFFFF
        deltas.append(acc[i & 7])
    seq = []
    nxt = 0
    di = 0
    for b in range(want):
        if (raw[8 + (b >> 3)] >> (7 - (b & 7))) & 1:
            if di >= ooo:
                return None
            seq.append(deltas[di])
            di += 1
        else:
            seq.append(nxt)
            nxt += 1
    if nxt != vertex_count:
        return None
    out = []
    si = 0
    for t in range(tris):
        code = (raw[two_off + t // 4] >> (6 - 2 * (t & 3))) & 3
        if code == 3:
            out += seq[si:si + 3]
            si += 3
            continue
        if len(out) < 3:
            return None
        a, b, c = out[-3:]
        v = seq[si]
        si += 1
        if code == 2:
            out += [b, a, v]
        elif code == 1:
            out += [c, b, v]
        else:
            out += [a, c, v]
    if any(i >= vertex_count for i in out):
        return None
    return out


# ----------------------------------------------------------------------------- vertex attributes
def unpack_x11y11z10(words):
    w = np.asarray(words, dtype=np.uint32)
    def comp(v, bits):
        sign = 1 << (bits - 1)
        v = v.astype(np.int32)
        v = np.where(v & sign, v - (1 << bits), v)
        return np.maximum(v / float(sign - 1), -1.0)
    x = comp(w & 0x7FF, 11)
    y = comp((w >> 11) & 0x7FF, 11)
    z = comp((w >> 22) & 0x3FF, 10)
    n = np.stack([x, y, z], axis=1).astype(np.float32)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1
    return n / ln


def half2(buf):
    """big-endian half2 array (n x 4 bytes) -> n x 2 float32"""
    a = np.frombuffer(buf, dtype=">f2").astype(np.float32)
    return a.reshape(-1, 2)


# ----------------------------------------------------------------------------- model classes
class Primitive:
    def __init__(self):
        self.offset = 0
        self.positions = np.zeros((0, 3), np.float32)
        self.normals = None
        self.uvs = None
        self.skin = None            # (n, 4, 2) uint8: weight, palette index (per segment, see segments)
        self.indices = []
        self.segments = []          # (first_vertex, vertex_count, table_offset)
        self.seg_info = []          # per segment: where positions / skin / normals / UVs live (see _try_segment)
        self.material = None
        self.stride = 0


class Material:
    def __init__(self):
        self.offset = 0
        self.name = ""
        self.flags = 0
        self.floats = []
        self.textures = []          # [(flags, Texture)]

    def color_texture(self):
        for fl, tex in self.textures:
            if (fl >> 16) & 0xFF == 0x02:
                return tex
        return self.textures[0][1] if self.textures else None


class Texture:
    def __init__(self):
        self.plat = "ps3"
        self.offset = 0
        self.name = ""
        self.fmt = 0
        self.mips = 1
        self.width = 0
        self.height = 0
        self.data_offset = 0


class Mesh:
    def __init__(self):
        self.offset = 0
        self.name = ""
        self.primitives = []
        self.bone_indices = []


class Branch:
    def __init__(self):
        self.index = 0
        self.parent = -1
        self.child = -1
        self.sibling = -1
        self.flags = 0
        self.name = ""
        self.hash = 0
        self.meshes = []            # plain mesh, or one per LOD threshold
        self.translation = (0, 0, 0, 1)
        self.rotation = (0, 0, 0, 1)
        self.scale = (1, 1, 1, 1)


class Tree:
    def __init__(self):
        self.offset = 0
        self.hash = 0
        self.branches = []


class Forest:
    def __init__(self):
        self.name = ""
        self.hash = 0
        self.data_offset = 0
        self.gpu_offset = 0
        self.trees = []
        self.textures = {}          # offset -> Texture


class SifModel:
    def __init__(self, sif, sig):
        self.sif = sif
        self.sig = sig
        self.forests = []
        self.log = []


_GCM_DXT = {0x86: ("DXT1", 8), 0x87: ("DXT3", 16), 0x88: ("DXT5", 16)}


def _cstr(buf, o, limit=96):
    if o <= 0 or o >= len(buf):
        return ""
    e = buf.find(b"\0", o, o + limit)
    return buf[o:e if e >= 0 else o + limit].decode("latin-1", "replace")


# ----------------------------------------------------------------------------- loading
def load_raw(buf):
    """Accept a PS3-compressed file, the 'u32 length + data' form, or the raw data."""
    from . import zif
    return zif.ps3_load(buf)


def fore_data(sif):
    """Return the FORE chunk's data (after its 16 byte block header)."""
    o = 0
    while o + 16 <= len(sif):
        tag = sif[o:o + 4]
        size, size2, marker = struct.unpack_from(">III", sif, o + 4)
        if marker != 0x44332211 or size < 16:
            break
        if tag == b"FORE":
            return sif[o + 16:o + size]
        o += size
    raise ValueError("no FORE chunk found - is this a PS3 .zif/.sif?")


def _read_texture(F, off, tex_cache):
    if off in tex_cache:
        return tex_cache[off]
    t = Texture()
    t.offset = off
    t.name = _cstr(F, be32(F, off))
    fmt, mips, dim, cube, remap, w, h, dep, loc, _p, pitch, doff = struct.unpack_from(">BBBBIHHHBBII", F, off + 4)
    t.fmt, t.mips, t.width, t.height = fmt, mips, w, h
    t.data_offset = be32(F, off + 0x1C) + doff
    tex_cache[off] = t
    return t


def _read_material(F, off, tex_cache):
    m = Material()
    m.offset = off
    m.flags = be32(F, off + 4)
    nf = be32(F, off + 0x0C)
    fp = be32(F, off + 0x10)
    if 0 < nf < 64 and fp:
        m.floats = [bef(F, fp + 4 * i) for i in range(nf)]
    nt = be32(F, off + 0x70)
    tp = be32(F, off + 0x74)
    if 0 < nt < 32 and tp:
        for i in range(nt):
            to = be32(F, tp + 4 * i)
            if not to:
                continue
            fl = be32(F, to)
            ro = be32(F, to + 4)
            if ro:
                m.textures.append((fl, _read_texture(F, ro, tex_cache)))
    m.name = _cstr(F, be32(F, off + 0x78))
    return m


UV_TILED34 = False   # stride-34 primitives (20-byte .sig record): the tiled diffuse UV is at rc-8, the last 4 bytes hold a 0..1 lightmap UV
UV_PICK = "min"      # stride-64 primitives with two UV sets: "min" keeps the smoother set (default), "max" the more varying (tiled) one


def _try_segment(F, G, table, gpu_off, vc_hint, stride):
    """Decode one slot table. Returns dict or None."""
    if table + 0x100 > len(F):
        return None
    size14, ptr14 = be32(F, table + 0x70), be32(F, table + 0x74)
    size15, ptr15 = be32(F, table + 0x78), be32(F, table + 0x7C)
    idx_bytes, idx_ptr = be32(F, table + 0x40), be32(F, table + 0x44)
    if size14 == 0 and idx_bytes == 0:
        return None
    total = size14 + (size15 if size15 and ptr15 == ptr14 + size14 else 0)
    if total < 36 or total > 0x200000 or idx_bytes < 8 or idx_bytes > 0x100000:
        return None
    if ptr14 + total > len(F) or idx_ptr + idx_bytes > len(F):
        return None
    raw = F[idx_ptr:idx_ptr + idx_bytes]
    vc = 0
    tris = None
    if vc_hint:
        tris = decode_edge_indices(raw, vc_hint)
        if tris is not None:
            vc = vc_hint
    if tris is None:
        for cand in range(max(3, (total - 15) // 12), (total + 15) // 12 + 2):
            tris = decode_edge_indices(raw, cand)
            if tris is not None:
                vc = cand
                break
    if tris is None or ptr14 + vc * 12 > len(F):
        return None
    pos = np.frombuffer(F, dtype=">f4", count=vc * 3, offset=ptr14).astype(np.float32).reshape(vc, 3)
    if not np.all(np.isfinite(pos)) or np.abs(pos).max() > 1e7:
        return None
    seg = dict(table=table, vc=vc, tris=tris, pos=pos, skin=None, normals=None, uvs=None)
    info = seg["info"] = dict(table=table, vc=vc, pos=ptr14, skin=None, nrm=None, uv=None)
    sb, sp = be32(F, table + 0x60), be32(F, table + 0x64)
    if vc * 8 - 15 <= sb <= vc * 8 + 16 and sp + vc * 8 <= len(F):
        seg["skin"] = np.frombuffer(F, dtype=np.uint8, count=vc * 8, offset=sp).reshape(vc, 4, 2).copy()
        info["skin"] = sp
    nb, npt = be32(F, table + 0x88), be32(F, table + 0x8C)
    slot17 = None
    # 12 bytes per vertex (first word = packed normal) or, for stride-48 layouts, 4 bytes per vertex
    for rec_n in (12, 4):
        if vc * rec_n <= nb <= vc * rec_n + 16 and npt + vc * rec_n <= len(F):
            w = np.frombuffer(F, dtype=">u4", count=vc * rec_n // 4, offset=npt).reshape(vc, rec_n // 4)[:, 0]
            slot17 = unpack_x11y11z10(w)
            info["nrm"] = ("F", npt, rec_n)
            break
    # normal / UV records in the .sig
    # .sig record per vertex: stride - 14 bytes (normal ... UV; the UV half2 is the last 4 bytes). Wide layouts (stride >= 40, skinned /
    # tangent) keep only UV sets there: (stride - 32) / 4 bytes, i.e. 4 bytes for stride 48 and 8 bytes (UV0 + a tiled UV1) for stride 64.
    wide = stride >= 40
    rec = ((stride - 32) // 4 if wide else max(0, stride - 14)) if stride else 0
    rp = be32(F, table + 0xEC)
    base = gpu_off + rp
    if rec >= 4 and rp and base + rec * vc <= len(G):
        # stride-64 primitives keep either UV0 + UV1 (8 bytes per vertex) or just UV0 (4 bytes) in the .sig; nothing in the table says
        # which, so decode both and keep the one whose UVs vary least along the triangle edges.
        cands = [rec, 4] if (wide and rec >= 8) else [rec]
        best = None
        for rc in cands:
            if base + rc * vc > len(G):
                continue
            arr = np.frombuffer(G, dtype=np.uint8, count=rc * vc, offset=base).reshape(vc, rc)
            uv_at = 0 if wide else rc - (8 if (UV_TILED34 and rc == 20) else 4)
            uv = half2(np.ascontiguousarray(arr[:, uv_at:uv_at + 4]).tobytes())
            if UV_TILED34 and rc == 20 and not wide:
                # the tiled set is garbage on some primitives (NaN / half-float overflow): use the 0..1 set there
                uv0 = half2(np.ascontiguousarray(arr[:, rc - 4:rc]).tobytes())
                bad = ~np.isfinite(uv).all(axis=1) | (np.abs(np.nan_to_num(uv, nan=1e9)) > 2000).any(axis=1)
                if bad.mean() > 0.25:
                    uv = uv0
                elif bad.any():
                    uv = np.where(bad[:, None], uv0, uv)
            if len(cands) > 1:
                t = np.asarray(seg["tris"], dtype=np.int64).reshape(-1, 3)
                t = t[(t < vc).all(axis=1)]
                if len(t) == 0 or not np.all(np.isfinite(uv)):
                    score = float("inf")
                else:
                    a, b = uv[t[:, 0]], uv[t[:, 1]]
                    score = float(np.abs(a - b).sum(axis=1).mean())
            else:
                score = 0.0
            if best is None or (score > best[0] if (UV_PICK == "max" and len(cands) > 1) else score < best[0]):
                best = (score, rc, arr, uv)
        if best is not None:
            _, rc, arr, uv = best
            seg["uvs"] = uv
            info["uv"] = (base, rc, 0 if wide else rc - (8 if (UV_TILED34 and rc == 20) else 4))
            if rc >= 8 and not wide and slot17 is None:
                seg["normals"] = unpack_x11y11z10(np.ascontiguousarray(arr[:, 0:4]).view(">u4").reshape(-1))
                info["nrm"] = ("G", base, rc)
    if slot17 is not None:
        seg["normals"] = slot17
    return seg


def _read_texture_x360(F, off, tex_cache, gpu_off):
    if off in tex_cache:
        return tex_cache[off]
    t = Texture()
    t.plat = "x360"
    t.offset = off
    t.name = _cstr(F, be32(F, off))
    d0, d1, d2 = struct.unpack_from(">3I", F, off + 0x20)
    t.fmt, t.endian = d1 & 63, (d1 >> 6) & 3
    t.width, t.height = (d2 & 0x1FFF) + 1, ((d2 >> 13) & 0x1FFF) + 1
    t.data_offset = gpu_off + be32(F, off + 0x38)
    tex_cache[off] = t
    return t


def _read_material_x360(F, off, tex_cache, gpu_off):
    m = Material()
    m.offset = off
    m.flags = be32(F, off + 4)
    nf = be32(F, off + 0x0C)
    fp = be32(F, off + 0x10)
    if 0 < nf < 64 and fp:
        m.floats = [bef(F, fp + 4 * i) for i in range(nf)]
    nt = be32(F, off + 0x74)
    tp = be32(F, off + 0x78)
    if 0 < nt < 32 and tp:
        for i in range(nt):
            to = be32(F, tp + 4 * i)
            if not to:
                continue
            fl = be32(F, to)
            ro = be32(F, to + 4)
            if ro:
                m.textures.append((fl, _read_texture_x360(F, ro, tex_cache, gpu_off)))
    m.name = _cstr(F, be32(F, off + 0x7C))
    return m


def _read_primitive(F, G, off, gpu_off, tex_cache, mat_cache, plat="ps3"):
    if plat == "x360":
        from . import sifx360
        return sifx360.read_primitive(F, G, gpu_off, off, tex_cache, mat_cache, _cstr, Primitive, _read_material_x360)
    if plat == "wii":
        from . import sifwii
        return sifwii.read_primitive(F, G, off + 0, tex_cache, mat_cache, _cstr, Primitive, Material, Texture, gpu_off)
    p = Primitive()
    p.offset = off
    mat = be32(F, off + 0x88)
    if mat:
        if mat not in mat_cache:
            mat_cache[mat] = _read_material(F, mat, tex_cache)
        p.material = mat_cache[mat]
    packed = be32(F, off + 0x90)
    vs = be32(F, off + 0x98)
    stride = be32(F, vs + 4) if vs else 0
    nbytes = be32(F, vs + 8) if vs else 0
    vc_hint = nbytes // stride if stride and 0 < stride < 0x400 else 0
    p.stride = stride
    if not packed:
        return p
    pos, nrm, uvs, skins, idx = [], [], [], [], []
    total = 0
    have_n = have_uv = have_skin = True
    for seg_i in range(256):
        table = packed + seg_i * 0x100
        remaining = vc_hint - total if vc_hint > total else 0
        seg = _try_segment(F, G, table, gpu_off, remaining, stride)
        if seg is None:
            break
        p.segments.append((total, seg["vc"], table))
        p.seg_info.append(seg["info"])
        idx += [i + total for i in seg["tris"]]
        pos.append(seg["pos"])
        have_n &= seg["normals"] is not None
        have_uv &= seg["uvs"] is not None
        have_skin &= seg["skin"] is not None
        nrm.append(seg["normals"])
        uvs.append(seg["uvs"])
        skins.append(seg["skin"])
        total += seg["vc"]
        if vc_hint == 0 or total >= vc_hint:
            break
    if pos:
        p.positions = np.concatenate(pos)
        p.indices = idx
        if have_n:
            p.normals = np.concatenate(nrm)
        if have_uv:
            p.uvs = np.concatenate(uvs)
        if have_skin:
            p.skin = np.concatenate(skins)
    return p


def _read_mesh(F, G, off, gpu_off, tex_cache, mat_cache, plat="ps3"):
    m = Mesh()
    m.offset = off
    pc = be32(F, off + 0x10)
    pp = be32(F, off + 0x14)
    if not 0 < pc < 4096 or not pp:
        return m
    for i in range(pc):
        po = be32(F, pp + 4 * i)
        if po:
            m.primitives.append(_read_primitive(F, G, po, gpu_off, tex_cache, mat_cache, plat))
    nb = be32(F, off + 0x18)
    bp = be32(F, off + 0x1C)
    if 0 < nb < 4096 and bp:
        m.bone_indices = [be32(F, bp + 4 * i) for i in range(nb)]
    m.name = _cstr(F, be32(F, off + 0x24))
    return m


def unwrap_comp(buf):
    """Mobile (iOS/Android) .sif/.sig files are 'COMP', u32 size, zlib stream."""
    if bytes(buf[:4]) == b"COMP":
        import zlib
        return zlib.decompress(bytes(buf[8:]))
    return buf


def load(sif_buf, sig_buf, log=None, platform="auto"):
    """platform: 'ps3', 'wii' or 'auto' (PS3 first; when it finds no geometry the Wii reader is tried)."""
    sif_buf, sig_buf = unwrap_comp(sif_buf), unwrap_comp(sig_buf)
    if platform == "auto":
        from . import sifpc
        if sifpc.is_pc(sif_buf) or sifpc.is_le_fore(sif_buf):
            return sifpc.load(sif_buf, sig_buf, log)
        def count(m):
            return sum(len(p.positions) for fo in m.forests for t in fo.trees for b in t.branches for me in b.meshes
                       for p in me.primitives)

        # Wii files start directly with the FORE chunk (tracks: a TRAK chunk first) (no length prefix), the other platforms have a u32 first
        order = ["wii", "ps3", "x360"] if sif_buf[:4] == b"FORE" or (sif_buf[:4] == b"TRAK" and sif_buf[12:16] == b"\x44\x33\x22\x11") else ["ps3", "x360", "wii"]
        first = None
        last_err = None
        for plat in order:
            try:
                m = load(sif_buf, sig_buf, log, plat)
            except Exception as ex:          # wrong platform guess: structures do not line up
                last_err = ex
                continue
            if first is None:
                first = m
            if count(m):
                return m
        if first is not None:
            return first
        raise last_err

    if platform == "pc":
        from . import sifpc
        return sifpc.load(sif_buf, sig_buf, log)
    if platform == "pc":
        from . import sifpc
        return sifpc.load(sif_buf, sig_buf, log)
    sif = load_raw(sif_buf)
    sig = load_raw(sig_buf)
    D = fore_data(sif)
    model = SifModel(sif, sig)
    n = be32(D, 0)
    for fi in range(n):
        e = 4 + fi * 16
        fo = Forest()
        fo.hash = be32(D, e)
        fo.name = _cstr(D, be32(D, e + 4))
        fo.data_offset = be32(D, e + 8)
        fo.gpu_offset = be32(D, e + 12)
        F = D[fo.data_offset:]
        tex_cache, mat_cache = {}, {}
        tc, tp = be32(F, 0), be32(F, 4)
        for ti in range(tc if tc < 4096 else 0):
            to = be32(F, tp + 4 * ti)
            t = Tree()
            t.offset = to
            t.hash = be32(F, to + 4)
            nb = be32(F, to + 8)
            bp = be32(F, to + 12)
            tr, ro, sc = be32(F, to + 16), be32(F, to + 20), be32(F, to + 24)
            for bi in range(nb if nb < 8192 else 0):
                bo = be32(F, bp + 4 * bi)
                b = Branch()
                b.index = bi
                b.parent, b.child, b.sibling, b.flags = struct.unpack_from(">hhhh", F, bo)
                b.hash = be32(F, bo + 8)
                b.name = _cstr(F, be32(F, bo + 12))
                if tr:
                    b.translation = struct.unpack_from(">4f", F, tr + 16 * bi)
                if ro:
                    b.rotation = struct.unpack_from(">4f", F, ro + 16 * bi)
                if sc:
                    b.scale = struct.unpack_from(">4f", F, sc + 16 * bi)
                if b.flags & 16:                      # LOD branch: inline thresholds
                    cnt = be32(F, bo + 0x14)
                    arr = be32(F, bo + 0x18)
                    for k in range(cnt if cnt < 16 else 0):
                        mo = be32(F, arr + 0xC * k + 4)
                        if mo:
                            b.meshes.append(_read_mesh(F, sig, mo, fo.gpu_offset, tex_cache, mat_cache, platform))
                elif b.flags & 8:
                    mo = be32(F, bo + 0x14)
                    if mo:
                        b.meshes.append(_read_mesh(F, sig, mo, fo.gpu_offset, tex_cache, mat_cache, platform))
                t.branches.append(b)
            fo.trees.append(t)
        fo.textures = tex_cache
        model.forests.append(fo)
    return model


# ----------------------------------------------------------------------------- info
def info_lines(model):
    out = []
    for fo in model.forests:
        out.append("forest %r hash=0x%08x data=0x%x gpu=0x%x trees=%d textures=%d" % (
            fo.name, fo.hash, fo.data_offset, fo.gpu_offset, len(fo.trees), len(fo.textures)))
        for ti, t in enumerate(fo.trees):
            meshes = [m for b in t.branches for m in b.meshes]
            prims = [p for m in meshes for p in m.primitives]
            verts = sum(len(p.positions) for p in prims)
            tris = sum(len(p.indices) // 3 for p in prims)
            bad = sum(1 for p in prims if len(p.positions) == 0)
            out.append("  tree %d (0x%x): %d branches, %d meshes, %d primitives (%d undecoded), %d vertices, %d triangles" % (
                ti, t.offset, len(t.branches), len(meshes), len(prims), bad, verts, tris))
    return out


# ----------------------------------------------------------------------------- export
def _safe(name, default="unnamed"):
    s = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in name.split("|")[-1] or name)
    return s.strip("_") or default


def decode_texture(model, tex):
    """Return an RGBA uint8 array for a DXT1/3/5 texture, or None (unsupported format / outside the .sig)."""
    if getattr(tex, "plat", "ps3") == "wii":
        return _decode_wii_texture(model, tex)
    if getattr(tex, "plat", "ps3") == "pc":
        from . import sifpc
        return sifpc.decode_texture(model, tex)
    if getattr(tex, "plat", "ps3") == "x360":
        return _decode_x360_texture(model, tex)
    if getattr(tex, "plat", "ps3") == "pc":
        from . import sifpc
        return sifpc.decode_texture(model, tex)
    from . import x360, zif, sp3
    base = tex.fmt & 0x9F
    if base not in (0x85, 0x86, 0x87, 0x88) or tex.width < 4 or tex.height < 4:
        return None
    # prototype files: descriptor offsets miss some data in the .sig, see zif.ps3_fix_offsets
    fix = getattr(model, "_ps3_shift", None)
    if fix is None:
        fix = {}
        try:
            for t in zif.ps3_find_textures(bytes(model.sif), model.sig):
                fix[t["desc_offset"]] = t["shift"]
        except Exception:
            pass
        model._ps3_shift = fix
    off = tex.data_offset + fix.get(tex.data_offset, 0)
    tt = dict(fmt=tex.fmt, width=tex.width, height=tex.height, mips=1)
    size = sum(n for _, _, n in sp3._mip_sizes(tt))
    if off + size > len(model.sig):
        return None
    return np.ascontiguousarray(sp3._decode_level(bytes(model.sig[off:off + size]), tex.fmt, tex.width, tex.height))


def _decode_x360_texture(model, tex):
    from . import x360, zif
    if tex.fmt not in zif.FMT_NAME or tex.width < 4 or tex.height < 4:
        return None
    n = zif.base_level_bytes(dict(fmt=tex.fmt, width=tex.width, height=tex.height))
    if tex.data_offset + n > len(model.sig):
        return None
    return np.ascontiguousarray(x360.decode_texture(model.sig[tex.data_offset:tex.data_offset + n], tex.fmt, tex.endian, tex.width, tex.height))


def _decode_wii_texture(model, tex):
    """Base level of a GX texture (CMPR / I4 / RGBA8 supported) as RGBA, or None."""
    from . import gx
    w, h = tex.width, tex.height
    if w < 4 or h < 4:
        return None
    pw, ph = (w + 7) // 8 * 8, (h + 7) // 8 * 8
    try:
        if tex.fmt == 0xE:
            if tex.data_offset + pw * ph // 2 > len(model.sig):
                return None
            return gx.decode_cmpr(model.sig[tex.data_offset:], pw, ph)[:h, :w]
        if tex.fmt == 0x0:
            if tex.data_offset + pw * ph // 2 > len(model.sig):
                return None
            g = gx.decode_i4(model.sig[tex.data_offset:], pw, ph)[:h, :w]
            return np.dstack([g, g, g, np.full_like(g, 255)])
        if tex.fmt == 0x6:
            pw, ph = (w + 3) // 4 * 4, (h + 3) // 4 * 4
            if tex.data_offset + pw * ph * 4 > len(model.sig):
                return None
            return gx.decode_rgba8(model.sig[tex.data_offset:], pw, ph)[:h, :w]
    except ValueError:
        return None
    return None


def _slot(flags):
    return (flags >> 16) & 0xFF


def tree_groups(t, all_lods=False):
    """[(mesh name, branch index, [primitives])] of the drawable meshes of a tree (first LOD of each LOD group by default)."""
    groups = []
    for b in t.branches:
        for m in (b.meshes if all_lods else b.meshes[:1]):
            prims = [p for p in m.primitives if len(p.positions) and p.indices]
            if prims:
                groups.append((m.name or b.name or "mesh%d" % b.index, b.index, prims))
    return groups if all_lods else _best_lods(groups)


def single_object_fallback(tree, objs, log=print):
    """For an OBJ whose object names don't carry the exporter's branch number (a model made from scratch / renamed in Blender): when it holds ONE object
    with faces, it replaces the main mesh of the tree - the branch with the most vertices - in ALL its LODs.  -> (groups, pairs) for the importer, or None."""
    real = [o for o in objs if o[1]["faces"]]
    if len(real) != 1:
        return None
    groups = tree_groups(tree, True)
    if not groups:
        return None
    size = {}
    for g in groups:
        size.setdefault(g[1], 0)
        size[g[1]] = max(size[g[1]], sum(len(p.positions) for p in g[2]))
    main = max(size, key=lambda k: size[k])
    pairs = [(g, (g[1], real[0][1])) for g in groups if g[1] == main]
    log("note: object '%s' carries no branch number: it replaces the main mesh of this tree (branch %d, %d LOD(s)); to target a mesh yourself, name the object like the exported ones (ending _%d)"
        % (real[0][1].get("name", "?"), main, len(pairs), main))
    return groups, pairs


def _best_lods(groups):
    """Meshes that differ only by a LOD number (SKIN_LOD4 / SKIN_LOD5 ...) are alternatives: keep the lowest number of each."""
    import re
    key_of = {}
    best = {}
    lodnum = {}
    for i, (name, bidx, prims) in enumerate(groups):
        tail = "|".join(name.split("|")[-2:])
        m = re.search(r"LOD(\d+)", tail)
        if not m:
            # Wii Mii style: a path component "WiiMii_LOD_4" - the LOD number is the component's, whatever follows it
            parts = name.split("|")
            ci = next((k for k, c in enumerate(parts) if re.search(r"LOD_\d+$", c)), None)
            if ci is None:
                continue
            key = "|".join(parts[:ci] + [re.sub(r"LOD_\d+$", "LOD_#", parts[ci])])
            key_of[i] = key
            lodnum[i] = int(re.search(r"LOD_(\d+)$", parts[ci]).group(1))
            if key not in best or lodnum[i] < best[key]:
                best[key] = lodnum[i]
            continue
        key = re.sub(r"LOD\d+", "LOD#", name)
        key_of[i] = key
        n = int(m.group(1))
        if key not in best or n < best[key]:
            best[key] = n
    keep = []
    for i, g in enumerate(groups):
        if i in key_of:
            if i in lodnum:
                n = lodnum[i]
            else:
                n = int(re.search(r"LOD(\d+)", "|".join(g[0].split("|")[-2:])).group(1))
            if n != best[key_of[i]]:
                continue
        keep.append(g)
    return keep


def export_obj(model, outdir, name, tree=None, all_lods=False, log=None, scale=1.0):
    """Write one OBJ (+MTL, textures/*.png) per tree that has geometry. Returns the list of OBJ paths.

    Positions are exported as stored: the stored vertices are already in model space, so the branch transforms are not applied.
    Only the first LOD of a LOD branch is written unless all_lods is set.
    """
    from PIL import Image
    log = log or (lambda s: None)
    os.makedirs(outdir, exist_ok=True)
    texdir = os.path.join(outdir, "textures")
    tex_png = {}
    tex_alpha = {}

    def texture_file(tex):
        if tex.offset in tex_png:
            return tex_png[tex.offset]
        rgba = decode_texture(model, tex)
        fn = None
        if rgba is not None:
            base = _safe(os.path.splitext(tex.name)[0], "tex%x" % tex.offset)
            fn = "%s.png" % base
            used = set(v for v in tex_png.values() if v)
            k = 1
            while fn in used:
                k += 1
                fn = "%s_%d.png" % (base, k)
            os.makedirs(texdir, exist_ok=True)
            Image.fromarray(rgba, "RGBA").save(os.path.join(texdir, fn))
            tex_alpha[fn] = bool((rgba[..., 3] < 255).any())
        else:
            log("texture %s (format 0x%02x) not exported" % (tex.name, tex.fmt))
        tex_png[tex.offset] = fn
        return fn

    written = []
    for fi, fo in enumerate(model.forests):
        for ti, t in enumerate(fo.trees):
            if tree is not None and ti != tree:
                continue
            groups = tree_groups(t, all_lods)
            if not groups:
                continue
            # further forests get their own file names (they used to overwrite the first forest's tree00 etc.)
            stem = "%s_tree%02d" % (_safe(name), ti) if fi == 0 else "%s_forest%d_tree%02d" % (_safe(name), fi, ti)
            mats = {}
            lines = ["# Sonic & SEGA All-Stars Racing PS3 model export (sasr_modtool)", "mtllib %s.mtl" % stem]
            voff = vtoff = vnoff = 1
            for gname, bidx, prims in groups:
                lines.append("o %s_%d" % (_safe(gname), bidx))
                for p in prims:
                    mt = p.material
                    mkey = mt.offset if mt else 0
                    if mkey not in mats:
                        mats[mkey] = (mt, "%s_%d" % (_safe(mt.name if mt and mt.name else "mat"), len(mats)))
                    lines.append("usemtl %s" % mats[mkey][1])
                    n = len(p.positions)
                    lines += ["v %.6f %.6f %.6f" % tuple(v * scale) for v in np.asarray(p.positions, np.float64)]
                    has_uv = p.uvs is not None
                    has_n = p.normals is not None
                    if has_uv:
                        # PS3, Xbox 360 and PC models store V the other way round from Wii (Xbox 360 / PC verified in the game)
                        keep = not (getattr(p, "wii_src", None) or getattr(p, "flip_v", False))
                        lines += ["vt %.6f %.6f" % (u, v if keep else 1.0 - v) for u, v in p.uvs]
                    if has_n:
                        lines += ["vn %.5f %.5f %.5f" % tuple(v) for v in p.normals]
                    I = np.asarray(p.indices, dtype=np.int64).reshape(-1, 3)
                    for a, b2, c in I:
                        v3 = (a + voff, b2 + voff, c + voff)
                        t3 = (a + vtoff, b2 + vtoff, c + vtoff)
                        n3 = (a + vnoff, b2 + vnoff, c + vnoff)
                        if has_uv and has_n:
                            lines.append("f %d/%d/%d %d/%d/%d %d/%d/%d" % (v3[0], t3[0], n3[0], v3[1], t3[1], n3[1], v3[2], t3[2], n3[2]))
                        elif has_uv:
                            lines.append("f %d/%d %d/%d %d/%d" % (v3[0], t3[0], v3[1], t3[1], v3[2], t3[2]))
                        elif has_n:
                            lines.append("f %d//%d %d//%d %d//%d" % (v3[0], n3[0], v3[1], n3[1], v3[2], n3[2]))
                        else:
                            lines.append("f %d %d %d" % v3)
                    voff += n
                    if has_uv:
                        vtoff += n
                    if has_n:
                        vnoff += n
            with open(os.path.join(outdir, stem + ".obj"), "w") as f:
                f.write("\n".join(lines) + "\n")
            ml = []
            for mt, mname in mats.values():
                ml.append("newmtl %s" % mname)
                col = None
                norm = None
                if mt:
                    for fl, tex in mt.textures:
                        if "*" in tex.name:
                            continue
                        if _slot(fl) == 0x02 and col is None:
                            col = tex
                        elif _slot(fl) == 0x06 and norm is None:
                            norm = tex
                    if col is None:
                        col = next((tx for fl, tx in mt.textures if "*" not in tx.name), None)
                kd = (0.8, 0.8, 0.8)
                ml.append("Ka 1 1 1")
                if col is None and mt and len(mt.floats) >= 5:
                    kd = tuple(min(1.0, max(0.0, x)) for x in mt.floats[2:5])
                ml.append("Kd %.3f %.3f %.3f" % kd)
                if col is not None:
                    fn = texture_file(col)
                    if fn:
                        ml.append("map_Kd textures/%s" % fn)
                        if tex_alpha.get(fn):
                            ml.append("map_d textures/%s" % fn)          # the PNG has transparent parts
                if norm is not None:
                    fn = texture_file(norm)
                    if fn:
                        ml.append("map_Bump textures/%s" % fn)
                ml.append("")
            with open(os.path.join(outdir, stem + ".mtl"), "w") as f:
                f.write("\n".join(ml))
            written.append(os.path.join(outdir, stem + ".obj"))
            log("%s.obj: %d meshes, %d materials" % (stem, len(groups), len(mats)))
    return written
