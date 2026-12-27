"""Wii (GameCube GX) side of the .sif/.sig model reader.

Same forest/tree/branch/mesh hierarchy as PS3, but a primitive holds a GX display list ("stripped indexed display list") whose
vertices are indices into attribute arrays that live in the .sig:
  primitive: +0x10 strips, +0x14 vertices, +0xA0 material, +0xF8/+0xFC display list (size, pointer), +0x110 vertex stream
  vertex stream: +4 -> table of 16 byte attribute descriptors (usage 0xF ends the list):
     usage, index size, GX index type, unit size, sub-unit size, components, GX comp count, GX comp type, stride, offset, frac shift, pad, pointer
  usage 0 matrix index, 1 tex matrix index, 2 / 4 position (S16 fixed point / F32), 6 normal (S8), 10 colour, 11 UV (S16 fixed point)
"""
import struct

import numpy as np

_SIZES = {0: (1, ">u1"), 1: (1, ">i1"), 2: (2, ">u2"), 3: (2, ">i2"), 4: (4, ">f4")}
_GX_NAMES = {0x0: "I4", 0x1: "I8", 0x2: "IA4", 0x3: "IA8", 0x4: "RGB565", 0x5: "RGB5A3", 0x6: "RGBA8", 0xE: "CMPR"}


def be32(b, o):
    return struct.unpack_from(">I", b, o)[0] if 0 <= o <= len(b) - 4 else 0


def be16(b, o):
    return struct.unpack_from(">H", b, o)[0] if 0 <= o <= len(b) - 2 else 0


def read_texture(F, off, tex_cache, cstr, Texture, gpu_off=0):
    """SuRenderTextureResource (Wii): name, WiiTextureInfo (+4), image pointer into the .sig at +0x48."""
    if off in tex_cache:
        return tex_cache[off]
    t = Texture()
    t.offset = off
    t.name = cstr(F, be32(F, off))
    t.plat = "wii"
    t.width, t.height = be16(F, off + 0x0C), be16(F, off + 0x0E)
    t.fmt = be32(F, off + 0x10)
    t.mips = max(1, be32(F, off + 0x1C))
    t.data_offset = gpu_off + be32(F, off + 0x48)
    tex_cache[off] = t
    return t


def read_material(F, off, tex_cache, cstr, Material, Texture, gpu_off=0):
    m = Material()
    m.offset = off
    m.flags = be32(F, off + 124)               # pixel flags
    nt = be32(F, off + 144)
    tp = be32(F, off + 148)
    if 0 < nt < 32 and tp:
        for i in range(nt):
            to = be32(F, tp + 4 * i)
            if not to:
                continue
            fl = be32(F, to)
            ro = be32(F, to + 4)
            if ro:
                m.textures.append((fl, read_texture(F, ro, tex_cache, cstr, Texture, gpu_off)))
    m.name = cstr(F, be32(F, off + 152))
    return m


def _attrs(F, vs, gpu_off=0):
    ai = be32(F, vs + 4)
    out = []
    for j in range(16):
        e = F[ai + 16 * j:ai + 16 * j + 16]
        if len(e) < 16 or e[0] == 0x0F:
            break
        usage, idx_bytes, gxidx, unit, sub, num, dtype, stype, stride, off, frac, _pad = struct.unpack_from(">12B", e)
        out.append(dict(usage=usage, idx_bytes=idx_bytes, gxidx=gxidx, ncomp=num, stype=stype, stride=stride, offset=off,
                        frac=frac, ptr=struct.unpack_from(">I", e, 12)[0] + (gpu_off if usage != 4 else 0), dtype=dtype))
    return out


def _array(G, a, count_hint=None):
    """Whole attribute array as float32 (n, ncomp), or None. Size is limited by the buffer; callers index into it."""
    size, dt = _SIZES.get(a["stype"], (0, None))
    if not size or a["stride"] == 0 or a["ptr"] >= len(G):
        return None
    n = (len(G) - a["ptr"]) // a["stride"]
    n = min(n, 65536)
    raw = np.frombuffer(G, dtype=np.uint8, count=n * a["stride"], offset=a["ptr"]).reshape(n, a["stride"])
    comp = raw[:, a["offset"]:a["offset"] + size * a["ncomp"]]
    arr = np.ascontiguousarray(comp).view(dt).reshape(n, a["ncomp"]).astype(np.float32)
    if a["stype"] != 4 and a["frac"]:
        arr = arr / float(1 << a["frac"])
    return arr


def parse_display_list(dl, attrs):
    """Return a list of (command, [vertex dict]) draw calls and the matrix-slot loads seen before each."""
    vsize = sum(a["idx_bytes"] for a in attrs if a["gxidx"] != 0)
    pos = 0
    n = len(dl)
    slots = {}
    calls = []
    while pos < n:
        op = dl[pos]
        if op == 0x00:
            pos += 1
        elif op in (0x20, 0x28, 0x30, 0x38):
            if pos + 5 > n:
                break
            idx, info = struct.unpack_from(">HH", dl, pos + 1)
            if op == 0x20:                        # indexed load of a position matrix: slot <- palette index
                addr = info & 0xFFF
                slots[addr // 12] = idx
            pos += 5
        elif op in (0x08, 0x61):
            pos += 5
        elif op == 0x10:
            hdr = struct.unpack_from(">I", dl, pos + 1)[0]
            pos += 5 + 4 * (((hdr >> 16) & 0xF) + 1)
        elif op & 0x80:
            kind = op & 0xF8
            if pos + 3 > n:
                break
            cnt = struct.unpack_from(">H", dl, pos + 1)[0]
            pos += 3
            if pos + cnt * vsize > n:
                break
            verts = []
            for v in range(cnt):
                rec = {}
                o = pos + v * vsize
                for a in attrs:
                    if a["gxidx"] == 0:
                        continue
                    if a["idx_bytes"] == 1:
                        rec[a["usage"], a.get("n", 0)] = dl[o]
                    else:
                        rec[a["usage"], a.get("n", 0)] = struct.unpack_from(">H", dl, o)[0]
                    o += a["idx_bytes"]
                verts.append(rec)
            pos += cnt * vsize
            calls.append((kind, verts, dict(slots)))
        else:
            break
    return calls


def _tris(kind, n):
    """Triangle index triples (positions in the vertex list) for a GX primitive type."""
    t = []
    if kind == 0x90:
        t = [(i, i + 1, i + 2) for i in range(0, n - 2, 3)]
    elif kind == 0x98:
        t = [((i, i + 1, i + 2) if i % 2 == 0 else (i + 1, i, i + 2)) for i in range(n - 2)]
    elif kind == 0xA0:
        t = [(0, i, i + 1) for i in range(1, n - 1)]
    elif kind == 0x80:
        for i in range(0, n - 3, 4):
            t += [(i, i + 1, i + 2), (i, i + 2, i + 3)]
    return t


def read_primitive(F, G, off, tex_cache, mat_cache, cstr, Primitive, Material, Texture, gpu_off=0):
    p = Primitive()
    p.offset = off
    mat = be32(F, off + 0xA0)
    if mat:
        if mat not in mat_cache:
            mat_cache[mat] = read_material(F, mat, tex_cache, cstr, Material, Texture, gpu_off)
        p.material = mat_cache[mat]
    dl_size, dl_ptr = be32(F, off + 0xF8), be32(F, off + 0xFC)
    vs = be32(F, off + 0x110)
    if not (dl_size and dl_ptr and vs) or dl_ptr + dl_size > len(F):
        return p
    attrs = _attrs(F, vs, gpu_off)
    if not attrs:
        return p
    seen = {}
    for a in attrs:                               # number repeated usages (second UV set)
        k = a["usage"]
        a["n"] = seen.get(k, 0)
        seen[k] = a["n"] + 1
    # usage 4 = interleaved blend-shape stream (position + morph deltas, stride 72); it lives in the .sif, not the .sig
    arrays = {(a["usage"], a["n"]): _array(F if a["usage"] == 4 else G, a) for a in attrs if a["gxidx"] >= 2}
    pos_key = next(((u, n) for (u, n) in arrays if u in (2, 3, 4)), None)
    if pos_key is None or arrays[pos_key] is None:
        return p
    nrm_key = (6, 0) if arrays.get((6, 0)) is not None else None
    uv_key = (11, 0) if arrays.get((11, 0)) is not None else None
    calls = parse_display_list(F[dl_ptr:dl_ptr + dl_size], attrs)
    index = {}
    pos, nrm, uvs, skin, tri = [], [], [], [], []
    for kind, verts, slots in calls:
        ids = []
        for rec in verts:
            slot = rec.get((0, 0), 0) // 3
            key = (rec[pos_key], rec.get(nrm_key) if nrm_key else None, rec.get(uv_key) if uv_key else None, slots.get(slot, 0xFFFF) if (0, 0) in rec else 0xFFFF)
            vi = index.get(key)
            if vi is None:
                vi = len(pos)
                index[key] = vi
                P = arrays[pos_key]
                pos.append(P[key[0]][:3] if key[0] < len(P) else (0, 0, 0))
                if nrm_key:
                    N = arrays[nrm_key]
                    nrm.append(N[key[1]][:3] if key[1] < len(N) else (0, 0, 1))
                if uv_key:
                    U = arrays[uv_key]
                    uvs.append(U[key[2]][:2] if key[2] < len(U) else (0, 0))
                skin.append(key[3])
            ids.append(vi)
        for a, b, c in _tris(kind, len(ids)):
            if ids[a] != ids[b] and ids[b] != ids[c] and ids[a] != ids[c]:
                tri += [ids[a], ids[b], ids[c]]
    if not pos:
        return p
    P = np.asarray(pos, np.float32)
    if not np.all(np.isfinite(P)) or np.abs(P).max() > 1e6:     # e.g. blend-shape streams in another layout
        return p
    p.positions = P
    p.indices = tri
    if nrm_key:
        n = np.asarray(nrm, np.float32)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        ln[ln == 0] = 1
        p.normals = n / ln
    if uv_key:
        p.uvs = np.asarray(uvs, np.float32)
    if any(s != 0xFFFF for s in skin):
        sk = np.zeros((len(skin), 4, 2), np.uint8)
        for i, s in enumerate(skin):
            if s != 0xFFFF:
                sk[i, 0] = (255, s & 0xFF)
        p.skin = sk
    p.stride = 0
    p.segments = [(0, len(pos), 0)]
    # where every vertex came from, so sifwiiimport can write edited values back
    p.wii_src = dict(keys=list(index), pos=(pos_key[0] == 4, arrays_attr(attrs, pos_key)),
                     nrm=arrays_attr(attrs, nrm_key) if nrm_key else None, uv=arrays_attr(attrs, uv_key) if uv_key else None)
    return p


def arrays_attr(attrs, key):
    return next(a for a in attrs if (a["usage"], a["n"]) == key)
