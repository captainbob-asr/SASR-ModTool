"""Convert an Xbox 360 model (.zif/.zig) to the PC (Arcade) layout.

Both platforms share the same scene graph (forest -> tree -> branch -> mesh -> primitive -> material).  What differs:

  * byte order (big endian -> little endian; 16 bit pairs, byte arrays and strings keep their own rules);
  * the forest header loses the X360-only name table pointer (head is 0x24 instead of 0x28 bytes);
  * vertex data: X360 packs normals/tangents as 10:10:10:2 and keeps a Xenos element list, PC uses half4 normals
    and a Direct3D 9 style declaration; the PC stream record is smaller (0x38 instead of 0x50 bytes);
  * texture records shrink from 0x3C to 0x10 bytes ([name, 0, .zig offset of a DDS, 0]); the textures themselves are
    untiled Xenos DXT surfaces which become ordinary DDS files with a mip chain;
  * animation sets: 16 bit key tables and float pairs are swapped separately and the clip data is re-aligned;
  * the material shader hash differs per platform (a table built from the Banjo-Kazooie pair is used).

The .zig is rebuilt from scratch: per primitive [indices][vertices] (vertices 16 byte aligned) followed by the DDS
textures, exactly like the PC files.
"""
import json
import os
import struct

import numpy as np

from . import x360

K_S4, K_PTR, K_S2, K_RAW, K_HASH, K_SAMP = 0, 1, 2, 3, 4, 5

FMT_DXT1, FMT_DXT3, FMT_DXT5, FMT_8888 = 0x12, 0x13, 0x14, 0x06

D3DT_FLOAT1, D3DT_FLOAT2, D3DT_FLOAT3, D3DT_FLOAT4 = 0, 1, 2, 3
D3DT_UBYTE4, D3DT_UBYTE4N, D3DT_FLOAT16_2, D3DT_FLOAT16_4 = 5, 8, 15, 16

PTR_NAMES = ("tree", "branch", "mesh", "material")


class ConvertError(Exception):
    pass


def _u32(F, o):
    return struct.unpack_from(">I", F, o)[0]


def _u16(F, o):
    return struct.unpack_from(">H", F, o)[0]


def _s32(b):
    a = np.frombuffer(b, np.uint8)
    return a.reshape(-1, 4)[:, ::-1].reshape(-1).tobytes()


def _s16(b):
    a = np.frombuffer(b, np.uint8)
    return a.reshape(-1, 2)[:, ::-1].reshape(-1).tobytes()


def _align(n, a):
    return (n + a - 1) // a * a


REF_HASHES = {}      # material name -> PC shader hash, read from a real PC .zif of the same model (--pc-ref); wins over the built-in table


def pc_material_hashes(zif_bytes, zig_bytes):
    """{material name: shader hash} of every material of a PC .zif/.zig pair."""
    from . import sifpc
    m = sifpc.load(zif_bytes, zig_bytes)
    D = sifpc._fore(zif_bytes if sifpc.is_pc(zif_bytes) else b"\0\0\0\0" + zif_bytes)
    out = {}
    for fo in m.forests:
        F = D[fo.data_offset:]
        for t in fo.trees:
            for b in t.branches:
                for me in b.meshes:
                    for p in me.primitives:
                        if p.material and p.material.name:
                            out[p.material.name] = _u32le(F, p.material.offset + 8)
    return out


def _u32le(b, o):
    return struct.unpack_from("<I", b, o)[0]


def _hash_table():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "x360_pc_shader_hashes.json")
    try:
        with open(p) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"by_name": {}, "by_hash": {}}


# ====================================================================== textures
def _level_dims(w, h, n):
    return max(1, w >> n), max(1, h >> n)


def _tail_start(w, h, nlev):
    """First mip level stored in the packed mip tail (smallest side <= 16 texels)."""
    for l in range(nlev):
        lw, lh = _level_dims(w, h, l)
        if min(lw, lh) <= 16:
            return l
    return nlev


def _untile_level(raw, fmt, endian, lw, lh):
    """One tiled Xenos level -> linear bytes ((blocks high) x (blocks wide) x block bytes)."""
    if fmt == FMT_8888:
        blk, bpb = 1, 4
    else:
        blk, bpb = 4, (8 if fmt == FMT_DXT1 else 16)
    bw, bh = max(1, (lw + blk - 1) // blk), max(1, (lh + blk - 1) // blk)
    sw = x360.swap_endian(raw, endian).tobytes()
    px = x360.untile(sw, bw, bh, bpb)
    return np.ascontiguousarray(px)


def _level_bytes(fmt, lw, lh):
    if fmt == FMT_8888:
        return lw * lh * 4
    return max(1, (lw + 3) // 4) * max(1, (lh + 3) // 4) * (8 if fmt == FMT_DXT1 else 16)


def _decode_blocks(blocks, fmt, lw, lh):
    if fmt == FMT_8888:
        return np.ascontiguousarray(blocks[..., [2, 1, 0, 3]]).reshape(lh, lw, 4)
    return x360.decode_dxt(blocks, fmt)[:lh, :lw]


def _encode_rgba(rgba, fmt):
    from . import ps3stz
    h, w = rgba.shape[:2]
    if fmt == FMT_8888:
        return np.ascontiguousarray(rgba[..., [2, 1, 0, 3]]).tobytes()
    ph, pw = max(4, (h + 3) // 4 * 4), max(4, (w + 3) // 4 * 4)
    if (ph, pw) != (h, w):
        rgba = np.pad(rgba, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
    base = {FMT_DXT1: 0x86, FMT_DXT3: 0x87, FMT_DXT5: 0x88}[fmt]
    return ps3stz.encode_dxt(np.ascontiguousarray(rgba), base)


def _box_down(rgba, lw, lh):
    from PIL import Image
    return np.array(Image.fromarray(np.ascontiguousarray(rgba), "RGBA").resize((lw, lh), Image.BOX))


def _dds_header(w, h, fmt, nlev, cube):
    hd = bytearray(128)
    hd[0:4] = b"DDS "
    if fmt == FMT_8888:
        lin = w * h * 4
        flags = 0xA1007 & ~0x80000 | 0x8
    else:
        lin = _level_bytes(fmt, w, h)
        flags = 0xA1007
    struct.pack_into("<IIIIIII", hd, 4, 124, flags, h, w, lin, 0, nlev)
    if fmt == FMT_8888:
        struct.pack_into("<IIIIIIII", hd, 76, 32, 0x41, 0, 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000)
    else:
        cc = {FMT_DXT1: b"DXT1", FMT_DXT3: b"DXT3", FMT_DXT5: b"DXT5"}[fmt]
        struct.pack_into("<II4s", hd, 76, 32, 4, cc)
    struct.pack_into("<I", hd, 108, 0x401008)
    if cube:
        struct.pack_into("<I", hd, 112, 0xFE00)
    return bytes(hd)


def _tail_levels(tile, fmt, endian, w, h, tail, nlev):
    """Mip levels tail..nlev-1 out of the packed 32x32 block tail tile (DXT only).

    Levels whose smaller side is >= 4 texels sit on the first row (x = block width), smaller ones are stacked in the
    first column with y = 4, 2, 1, ...  (mirrored for textures wider than high)."""
    bpb = 8 if fmt == FMT_DXT1 else 16
    grid = _untile_level(tile, fmt, endian, 128, 128).reshape(32, 32, bpb)
    dims = [_level_dims(w, h, l) for l in range(tail, nlev)]
    sub = [i for i, (lw, lh) in enumerate(dims) if min(lw, lh) < 4]
    out = bytearray()
    flip = w > h
    for i, (lw, lh) in enumerate(dims):
        bw, bh = max(1, (lw + 3) // 4), max(1, (lh + 3) // 4)
        if i in sub:
            k = sub.index(i)
            v = 1 << (len(sub) - 1 - k)
            x, y = (v, 0) if flip else (0, v)
        else:
            x, y = (0, bh) if flip else (bw, 0)
        out += np.ascontiguousarray(grid[y:y + bh, x:x + bw]).tobytes()
    return bytes(out)


def convert_texture(raw, fmt, endian, w, h, cube=False):
    """Tiled Xenos texture (all mips, cube faces back to back) -> DDS file bytes."""
    if fmt not in (FMT_DXT1, FMT_DXT3, FMT_DXT5, FMT_8888):
        raise ConvertError("unsupported Xbox 360 texture format 0x%02X" % fmt)
    nlev = max(w, h).bit_length()
    blk = 1 if fmt == FMT_8888 else 4
    bpb = 4 if fmt == FMT_8888 else (8 if fmt == FMT_DXT1 else 16)
    tail = _tail_start(w, h, nlev)
    # size of every stored surface (blocks padded to 32)
    sizes = []
    for l in range(tail):
        lw, lh = _level_dims(w, h, l)
        sizes.append(_align(max(1, (lw + blk - 1) // blk), 32) * _align(max(1, (lh + blk - 1) // blk), 32) * bpb)
    tail_size = 32 * 32 * bpb if tail < nlev else 0
    face_size = sum(sizes) + tail_size
    faces = 6 if cube else 1
    # cube maps are stored mip-major: every surface (level or tail tile) holds its 6 faces back to back
    surf = sizes + ([tail_size] if tail_size else [])
    surf_stride = [_align(x, 4096) for x in surf]
    surf_base = [sum(surf_stride[i] * 6 for i in range(j)) for j in range(len(surf))]
    out = bytearray(_dds_header(w, h, fmt, nlev, cube))
    for f in range(faces):
        base = f * face_size
        pos = base
        def at(j, n):
            if cube:
                return surf_base[j] + f * surf_stride[j]
            return pos
        last = None
        lw = lh = 0
        for l in range(tail):
            lw, lh = _level_dims(w, h, l)
            pos = at(l, 0)
            blocks = _untile_level(raw[pos:pos + sizes[l]], fmt, endian, lw, lh)
            out += blocks.tobytes()
            pos += sizes[l]
            last = (blocks, lw, lh)
        if tail < nlev:
            pos = at(len(sizes), 0)
            tile = raw[pos:pos + tail_size]
            if fmt != FMT_8888:
                out += _tail_levels(tile, fmt, endian, w, h, tail, nlev)
            else:
                if last is None:
                    lw, lh = _level_dims(w, h, 0)
                    last = (_untile_level(tile, fmt, endian, lw, lh), lw, lh)
                    out += last[0].tobytes()
                    start = 1
                else:
                    start = tail
                img = _decode_blocks(last[0], fmt, last[1], last[2])
                for l in range(start, nlev):
                    dw, dh = _level_dims(w, h, l)
                    out += _encode_rgba(_box_down(img, dw, dh), fmt)
    return bytes(out)


# ====================================================================== vertices
FMT_POS = 0x2A23B9
FMT_NRM = 0x2A2187
FMT_TAN = 0x1A2187
FMT_UV2H = 0x2C235F
FMT_W = 0x1A2086
FMT_I = 0x1A2286
FMT_COL = 0x182886
FMT_F2 = 0x2C23A5
FMT_F4 = 0x1A23B6
FMT_H4 = 0x1A2360          # 16_16_16_16_FLOAT (half4)

X_SIZE = {FMT_POS: 12, FMT_NRM: 4, FMT_TAN: 4, FMT_UV2H: 4, FMT_W: 4, FMT_I: 4, FMT_COL: 4, FMT_F2: 8, FMT_F4: 16, FMT_H4: 8}


def _snorm10(v):
    v = v.astype(np.int64)
    v = np.where(v & 0x200, v - 0x400, v)
    return np.maximum(v / 511.0, -1.0)


def _dec3(words):
    w = words.astype(np.int64)
    n = np.stack([_snorm10(w & 0x3FF), _snorm10((w >> 10) & 0x3FF), _snorm10((w >> 20) & 0x3FF)], 1)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1
    return (n / ln), (w >> 30) & 3


def read_elements(F, ptr):
    """[(fmt, usage)] of an Xbox 360 element table (position first)."""
    out = []
    o = ptr + 4
    for _ in range(16):
        fmt, usage, nxt = struct.unpack_from(">III", F, o)
        out.append((fmt, usage >> 16))
        if nxt == 0x00FF0000:
            break
        o += 12
    else:
        raise ConvertError("unterminated element table")
    return out


def elements_size(n):
    """Bytes of an X360 element table with n entries including the terminator word and its end marker."""
    return 4 + 12 * n + 4


def convert_vertices(raw, stride, elems, count):
    """Returns (PC vertex bytes, PC stride, decl elements [(offset, type, usage)])."""
    a = np.frombuffer(raw, np.uint8, count * stride).reshape(count, stride)
    cols, decl = [], []
    off_in, off_out = 0, 0
    # animated meshes (flags, bunting): the element table still lists the position, but the position is written
    # every frame and is not in the stored buffer (stride = the other elements only; retail PC declares no position either)
    if elems and elems[0][0] == FMT_POS and all(f in X_SIZE for f, _u in elems) and sum(X_SIZE[f] for f, _u in elems) - 12 == stride:
        elems = elems[1:]
        virtual_pos = True
    else:
        virtual_pos = False
    for fmt, usage in elems:
        n = X_SIZE.get(fmt)
        if n is None:
            raise ConvertError("unsupported vertex format 0x%06X" % fmt)
        col = np.ascontiguousarray(a[:, off_in:off_in + n])
        off_in += n
        if fmt == FMT_POS:
            if usage != 0 or off_out != 0:
                raise ConvertError("position must be the first vertex element")
            cols.append(col.reshape(count, 3, 4)[:, :, ::-1].reshape(count, 12))
            off_out += 12
            continue
        if fmt in (FMT_NRM, FMT_TAN):
            v, wbits = _dec3(col.view(">u4").reshape(count))
            h = np.ones((count, 4), np.float32)
            h[:, :3] = v
            if fmt == FMT_TAN:
                h[:, 3] = np.where(wbits >= 2, -1.0, 1.0)
            cols.append(h.astype("<f2").view(np.uint8).reshape(count, 8))
            decl.append((off_out, D3DT_FLOAT16_4, usage))
            off_out += 8
        elif fmt == FMT_UV2H:
            cols.append(col.reshape(count, 2, 2)[:, :, ::-1].reshape(count, 4))
            decl.append((off_out, D3DT_FLOAT16_2, usage))
            off_out += 4
        elif fmt == FMT_COL:                                   # Xbox 360 A8R8G8B8 (big endian) -> PC D3DCOLOR (type 4, little endian BGRA): retail PC models use this type
            cols.append(col[:, ::-1])
            decl.append((off_out, 4, usage))
            off_out += 4
        elif fmt == FMT_W:
            cols.append(col)
            decl.append((off_out, D3DT_UBYTE4N, usage))
            off_out += 4
        elif fmt == FMT_I:
            cols.append(col)
            decl.append((off_out, D3DT_UBYTE4, usage))
            off_out += 4
        elif fmt == FMT_F2:
            cols.append(col.reshape(count, 2, 4)[:, :, ::-1].reshape(count, 8))
            decl.append((off_out, D3DT_FLOAT2, usage))
            off_out += 8
        elif fmt == FMT_F4:
            cols.append(col.reshape(count, 4, 4)[:, :, ::-1].reshape(count, 16))
            decl.append((off_out, D3DT_FLOAT4, usage))
            off_out += 16
        elif fmt == FMT_H4:
            cols.append(col.reshape(count, 4, 2)[:, :, ::-1].reshape(count, 8))
            decl.append((off_out, D3DT_FLOAT16_4, usage))
            off_out += 8
    return np.concatenate(cols, 1).tobytes(), off_out, decl


def decl_bytes(decl):
    out = bytearray(struct.pack("<II", 0, 2))
    for off, typ, usage in decl:
        out += struct.pack("<HHBBBB", 0, off, typ, 0, usage, 0)
    out += struct.pack("<HHBBBB", 0xFF, 0, 0x11, 0, 0, 0)
    return bytes(out)


# ====================================================================== animation clips
def _plausible(w):
    e = (w >> 23) & 0xFF
    return w == 0 or w == 0x80000000 or 0x60 <= e <= 0x9F


def _clip_groups(nib, tab, nbones, ver=6):
    """[(key count n, kind)] per float-pair group in order, and key table words consumed.

    Every set bit of a channel code owns one key table entry [x, n, times...]; bits 0 (9 u16 per key), 1 (12) and
    2 (9) also own a float pair + key data, bit 3 only has the entry.  Nodes beyond the skeleton's branch count
    (extra channels) store 3 u16 per key."""
    t = 0
    groups = []
    for ni, v in enumerate(nib):
        if v >= 16:
            raise ConvertError("unknown animation channel code %d" % v)
        for bit in (1, 2, 4, 8):
            if not v & bit:
                continue
            if t + 2 > len(tab):
                raise ConvertError("animation key table too short")
            n = tab[t + 1]
            t += 2 + n
            if bit != 8:
                groups.append((n, 3 if ni >= nbones else (12 if bit == 2 else 9)))
            elif ver == 4 and ni >= nbones:                    # version 4: the bit 3 channel of an extra node owns float keys too (AllGadgets X360 prototype)
                groups.append((n, 3))
    return groups, t


def _group_u16(n, kind):
    if kind == 9:
        return (9 * n + 4) & ~1
    if kind == 3:
        return (3 * n + 2) & ~1
    return 12 * n + 4


def _group_words(n, kind, ver=6):
    if ver == 4:                                           # version 4 (camera clips): plain float32 keys, no scale / offset pair
        if kind == 7:
            return 7 * n
        return {9: 3, 12: 4, 3: 1}[kind] * (3 * n + 1)
    return 2 + _group_u16(n, kind) // 2


def parse_clip(F, start, end, nbones):
    """Parse one clip header (version 6 = key clip, version 1 = empty placeholder)."""
    h = struct.unpack_from(">6I", F, start)
    if h[2] != nbones or h[0] not in (1, 4, 6):
        raise ConvertError("not an animation clip")
    if h[0] == 1:
        if end is not None and start < h[5] < end:           # a version-1 clip that carries keys: 5 header words + 16-bit key tables up to h[5], 32-bit data after
            return dict(v=1, h=h, start=start, size=end - start, dp=h[5], body=True)
        if h[5] <= start or (end is not None and h[5] != end):
            raise ConvertError("bad placeholder clip")
        return dict(v=1, h=h, start=start, size=h[5] - start)
    nodes = h[2] + h[4]
    nw = (nodes + 7) // 8
    nibw = struct.unpack_from(">%dI" % nw, F, start + 24)
    nib = [(q >> (4 * k)) & 15 for q in nibw for k in range(8)][:nodes]
    tab_off = start + 24 + 4 * nw
    dp = h[5]
    tab_all = struct.unpack_from(">%dH" % ((dp - tab_off) // 2), F, tab_off)
    groups = None
    for pre in range(0, 17 if h[0] == 4 else 1):               # version 4 tables can start with a few extra u16 (AllGadgets X360 prototype: 2 or 6)
        try:
            groups, t = _clip_groups(nib, tab_all[pre:], h[2], h[0])
        except ConvertError:
            continue
        if h[0] == 4:                                          # extra key entries [x, n, times...] after the node entries, 7 float32 per key
            while t + 2 <= len(tab_all) - pre and tab_all[pre + t] and t + 2 + tab_all[pre + t + 1] <= len(tab_all) - pre:
                groups.append((tab_all[pre + t + 1], 7))
                t += 2 + tab_all[pre + t + 1]
        t += pre
        if not any(tab_all[t:]):
            break
        groups = None
    if groups is None:
        if h[0] == 4 and end is not None:                      # layout of this version 4 clip not understood: swap the whole clip word by word (all of its data is 16 / 32 bit)
            return dict(v=4, h=h, nibw=nibw, tab=list(tab_all), groups=[], dp=dp, nib=nib, start=start, bulk=True)
        raise ConvertError("unexpected data after the key table")
    tab = list(tab_all[:t])
    return dict(v=h[0], h=h, nibw=nibw, tab=tab, groups=groups, dp=dp, nib=nib, start=start)


def convert_clip(F, clip, out_start, end):
    """Re-emit one clip little endian starting at out position out_start; returns (bytes, X offset after the data)."""
    h = clip["h"]
    if clip["v"] == 1 and clip.get("body"):
        a, size, dp = clip["start"], clip["size"], clip["dp"]
        head = _s32(F[a:a + 44])
        tab = bytearray(F[a + 44:dp])
        tab[0::2], tab[1::2] = tab[1::2], tab[0::2]                    # 16-bit key tables
        data = _s32(F[dp:a + size])
        body = bytes(head) + bytes(tab) + data
        return body[:20] + struct.pack("<I", out_start + (dp - a)) + body[24:], a + size
    if clip["v"] == 1:
        size = clip["size"]
        body = _s32(F[clip["start"]:clip["start"] + size])
        return body[:20] + struct.pack("<I", out_start + size) + body[24:], clip["start"] + size
    groups = clip["groups"]
    words = sum(_group_words(n, k9, clip["v"]) for n, k9 in groups)
    if clip["v"] == 4 and end is not None and (clip.get("bulk") or clip["dp"] + 4 * words != end):
        clip = dict(clip, bulk=True)
        if len(clip["tab"]) * 2 < clip["dp"] - (clip["start"] + 24 + 4 * len(clip["nibw"])):    # keep the whole table (up to the data)
            tab_all = struct.unpack_from(">%dH" % ((clip["dp"] - (clip["start"] + 24 + 4 * len(clip["nibw"]))) // 2), F, clip["start"] + 24 + 4 * len(clip["nibw"]))
            clip["tab"] = list(tab_all)
        hdr_len = 24 + 4 * len(clip["nibw"]) + 2 * len(clip["tab"])
        new_dp = _align(out_start + hdr_len, 16)
        out = bytearray(struct.pack("<6I", h[0], h[1], h[2], h[3], h[4], new_dp))
        out += struct.pack("<%dI" % len(clip["nibw"]), *clip["nibw"])
        out += struct.pack("<%dH" % len(clip["tab"]), *clip["tab"])
        out += b"\0" * (new_dp - out_start - len(out))
        out += _s32(F[clip["dp"]:end])
        return bytes(out), end
    if end is not None and clip["dp"] + 4 * words != end:
        raise ConvertError("animation clip at 0x%X does not tile its data (%d words)" % (clip["start"], words))
    hdr_len = 24 + 4 * len(clip["nibw"]) + 2 * len(clip["tab"])
    new_dp = _align(out_start + hdr_len, 16)
    out = bytearray()
    out += struct.pack("<6I", h[0], h[1], h[2], h[3], h[4], new_dp)
    out += struct.pack("<%dI" % len(clip["nibw"]), *clip["nibw"])
    out += struct.pack("<%dH" % len(clip["tab"]), *clip["tab"])
    out += b"\0" * (new_dp - out_start - len(out))
    pos = clip["dp"]
    for n, k9 in groups:
        if clip["v"] == 4:
            nw = _group_words(n, k9, 4)
            out += _s32(F[pos:pos + 4 * nw])
            pos += 4 * nw
            continue
        out += _s32(F[pos:pos + 8])
        pos += 8
        nu = _group_u16(n, k9)
        out += _s16(F[pos:pos + nu * 2])
        pos += nu * 2
    return bytes(out), pos


# ====================================================================== forest conversion
# materials whose Xbox 360 version carries extra words the PC retail version does not (found by diffing retail PC Banjo): zero them
_MAT_ZERO = {"lambert2:d1099d12": (0x4C, 0x58)}


class _Forest:
    def __init__(self, F, G, gpu_base, hashes, log):
        self.F = F
        self.G = G
        self.base = gpu_base
        self.hashes = hashes
        self.log = log or (lambda s: None)
        self.kind = bytearray(len(F) // 4)
        self.strict = set()
        self.override = {}
        self.plan = []          # (xstart, xend, tag, payload)
        self.prims = {}         # prim offset -> info
        self.prim_order = []
        self.texrecs = []
        self.clip_sets = []
        self.warnings = []

    # -------------------------------------------------- marking helpers
    def ptr(self, o):
        self.kind[o // 4] = K_PTR

    def kset(self, o, k):
        self.kind[o // 4] = k

    def string(self, p):
        if not p or p >= len(self.F):
            return
        end = self.F.index(b"\0", p) + 1
        for w in range(p // 4, _align(end, 4) // 4):
            self.kind[w] = K_RAW

    def tag_table(self, tgt):
        """[count, count x (hash, hash, pointer)]: retarget the entry pointers (bone / tree property tables)."""
        F = self.F
        if not tgt or tgt % 4 or tgt + 4 > len(F):
            return False
        n = _u32(F, tgt)
        if not 0 < n < 256 or tgt + 4 + 12 * n > len(F):
            return False
        for k in range(n):
            self.ptr(tgt + 4 + 12 * k + 8)
        return True

    # -------------------------------------------------- scene walk
    def walk(self):
        F = self.F
        ntrees, tp, ntex, xp, ntags, gp = struct.unpack_from(">6I", F, 0)
        for i in (1, 3, 5, 7):
            self.ptr(i * 4)
        extra = _u32(F, 0x24)
        if extra and extra + 24 <= len(F):
            self.plan.append((extra, extra + 24, "drop", None))
        self.plan.append((0x24, 0x28, "drop", None))
        for i in range(ntrees):
            self.ptr(tp + 4 * i)
        for i in range(ntex):
            self.ptr(xp + 4 * i)
        for i in range(ntags):
            self.ptr(gp + 12 * i + 8)
        seen_mat = set()
        for i in range(ntrees):
            t = _u32(F, tp + 4 * i)
            nb, bp = _u32(F, t + 8), _u32(F, t + 12)
            for o in (0xC, 0x10, 0x14, 0x18, 0x24, 0x2C, 0x34, 0x3C, 0x44, 0x48, 0x50, 0x58, 0x60):
                self.ptr(t + o)
            tgt = _u32(F, t)
            if tgt and tgt % 4 == 0 and tgt + 4 <= len(F):      # word 0: pointer to a table [count, count x (hash, hash, pointer)]
                cnt0 = _u32(F, tgt)
                if 0 < cnt0 < 256 and tgt + 4 + 12 * cnt0 <= len(F):
                    self.ptr(t)
                    for k in range(cnt0):
                        self.ptr(tgt + 4 + 12 * k + 8)
            for o in (0x24, 0x2C, 0x34, 0x3C, 0x44):   # per-tree "cells" holding one pointer to a record (locator / light data): retarget that pointer too
                c = _u32(F, t + o)
                if c and c % 4 == 0 and c + 4 <= len(F):
                    v = _u32(F, c)
                    if v >= 0x100 and v % 4 == 0 and v + 4 <= len(F):
                        self.ptr(c)
            for o in (0x10, 0x14, 0x18):             # bind-pose translation / rotation / scale arrays: the game loads them with aligned SSE reads
                if _u32(F, t + o):
                    self.strict.add(_u32(F, t + o))
            for bi in range(nb):
                self.ptr(bp + 4 * bi)
                bo = _u32(F, bp + 4 * bi)
                fl = struct.unpack_from(">h", F, bo + 6)[0]
                self.kset(bo, K_S2)
                self.kset(bo + 4, K_S2)
                self.ptr(bo + 0xC)
                self.string(_u32(F, bo + 0xC))
                self.ptr(bo + 0x10)
                self.tag_table(_u32(F, bo + 0x10))
                metas = []
                if fl & 16:
                    self.ptr(bo + 0x18)
                    cnt, arr = _u32(F, bo + 0x14), _u32(F, bo + 0x18)
                    self.strict.add(arr)
                    for k in range(cnt):
                        self.ptr(arr + 12 * k + 4)
                        self.kset(arr + 12 * k + 8, K_S2)
                        metas.append(_u32(F, arr + 12 * k + 4))
                elif fl & 8:
                    self.ptr(bo + 0x14)
                    metas = [_u32(F, bo + 0x14)]
                for mo in metas:
                    if mo:
                        self.walk_mesh(mo, seen_mat)
            cnt, p = _u32(F, t + 0x4C), _u32(F, t + 0x50)
            if cnt and p:
                self.walk_clips(t, nb, cnt, p)
            # the record in the tree's +0x3C cell (an effect / light record) refers through its +0xE0 word to a texture slot whose first
            # word is a sampler word (Xbox 360 0x50020000 -> PC 0x85): converted like the sampler words of a material's slots
            if _u32(F, t + 0x38) and _u32(F, t + 0x3C):
                cc = _u32(F, t + 0x3C)
                rec = _u32(F, cc) if cc + 4 <= len(F) else 0
                if rec and rec % 4 == 0 and rec + 0xE4 <= len(F):
                    slot = _u32(F, rec + 0xE0)
                    if slot and slot % 4 == 0 and slot + 0x14 <= len(F) and self.kind[slot // 4] == K_S4 and _u32(F, slot) & 0xFFFF == 0:
                        self.kset(slot, K_SAMP)
            # a tree without meshes (locator / light / effect records): its records between the tree and its +0x44 cell hold
            # pointers the walk does not know field by field; every still unclassified aligned word that points forward inside
            # the forest is one (floats, hashes and small flags never fall in that range)
            c44 = _u32(F, t + 0x44)
            if t < c44 <= t + 0x2000 and c44 <= len(F) - 4:
                lo = max([e for (a, e, _tag, _pl) in self.plan if t <= a < c44 and e <= c44] + [t + 0x40])
                for o in range(_align(lo, 4), c44, 4):
                    v = _u32(F, o)
                    if self.kind[o // 4] == K_S4 and t <= v < len(F) and v % 4 == 0:
                        if any(F[v:v + 16]):
                            self.ptr(o)
                        else:                                   # a value that points at zeros is a raw byte field (e.g. 00 00 0A 00), copied as is
                            self.kset(o, K_RAW)
        # texture records
        for i in range(ntex):
            ro = _u32(F, xp + 4 * i)
            self.texrecs.append(ro)
            self.plan.append((ro, ro + 0x3C, "texrec", ro))
            self.string(_u32(F, ro))

    def walk_mesh(self, mo, seen_mat):
        F = self.F
        for o in (0x14, 0x1C, 0x20, 0x24):
            self.ptr(mo + o)
        self.string(_u32(F, mo + 0x24))
        pc, pp = _u32(F, mo + 0x10), _u32(F, mo + 0x14)
        self.strict.update((mo, pp))
        nb2, bp2 = _u32(F, mo + 0x18), _u32(F, mo + 0x1C)
        for k in range(pc):
            self.ptr(pp + 4 * k)
            po = _u32(F, pp + 4 * k)
            if po not in self.prims:
                self.walk_prim(po, seen_mat)

    def walk_prim(self, po, seen_mat):
        F = self.F
        mat = _u32(F, po + 0x88)
        vs = _u32(F, po + 0x98)
        el = _u32(F, po + 0xAC)
        elems = read_elements(F, el)
        eend = el + elements_size(len(elems))
        stream_end = mat if mat == eend + 4 else eend
        info = dict(po=po, vs=vs, el=el, elems=elems, mat=mat, block=(vs, stream_end))
        self.prims[po] = info
        self.strict.add(po)
        self.prim_order.append(po)
        self.plan.append((po, po + 0xAC, "prim", info))
        self.plan.append((vs, stream_end, "stream", info))
        if mat and mat not in seen_mat:
            seen_mat.add(mat)
            self.walk_material(mat)

    def walk_material(self, m):
        F = self.F
        for o in (0x10, 0x2C, 0x34, 0x38, 0x3C, 0x40, 0x78, 0x7C):
            self.ptr(m + o)
        if F[m + 0x50:m + 0x54] == b"\x00\x01\x02\x03":              # Xbox 360 'identity' sampler map: PC materials keep 00 01 00 00 (selects the plain shader variant)
            self.kset(m + 0x50, K_HASH)
            self.override[m + 0x50] = 0x100
        else:
            self.kset(m + 0x50, K_RAW)
        self.kset(m + 0x68, K_RAW)
        self.string(_u32(F, m + 0x7C))
        name = F[_u32(F, m + 0x7C):].split(b"\0")[0].decode("latin1") if _u32(F, m + 0x7C) else ""
        old = _u32(F, m + 8)
        new = ("%08x" % REF_HASHES[name]) if name in REF_HASHES else (self.hashes["by_name"].get("%s:%08x" % (name, old)) or self.hashes["by_hash"].get("%08x" % old))
        if new is None:
            self.warnings.append("no PC shader hash known for material %r (0x%08X): kept the Xbox 360 value" % (name, old))
            new = "%08x" % old
        self.kset(m + 8, K_HASH)
        self.override[m + 8] = int(new, 16)
        for o in _MAT_ZERO.get("%s:%08x" % (name, old), ()):       # Xbox 360-only extra words that the retail PC material leaves at 0
            self.kset(m + o, K_HASH)
            self.override[m + o] = 0
        if not _u32(F, m + 4) & 0x2000000:                      # PC materials carry 0x2000000 in the flag word (some Xbox 360 ones lack it)
            self.kset(m + 4, K_HASH)
            self.override[m + 4] = _u32(F, m + 4) | 0x2000000
        nt, tp = _u32(F, m + 0x74), _u32(F, m + 0x78)
        for i in range(nt):
            self.ptr(tp + 4 * i)
            to = _u32(F, tp + 4 * i)
            self.ptr(to + 4)
            self.kset(to, K_SAMP)
            if self.kind[(to + 0x14) // 4] != K_PTR:             # (a 0x14-byte slot can be followed directly by another record, e.g. a tree's pointer cell)
                self.kset(to + 0x14, K_SAMP)

    def walk_clips(self, t, nbones, cnt, p):
        F = self.F
        try:
            entries = [struct.unpack_from(">3I", F, p + 12 * k) for k in range(cnt)]
            starts = [e[0] for e in entries]
            if sorted(starts) != starts or len(set(starts)) != cnt:
                raise ConvertError("clip table not sorted")
            clips = []
            for k, s in enumerate(starts):
                nxt = starts[k + 1] if k + 1 < cnt else None
                clips.append((s, nxt, parse_clip(F, s, nxt, nbones)))
        except (ConvertError, struct.error):
            self.warnings.append("tree at 0x%X: list at 0x%X is not an animation clip table (copied as plain data)" % (t, p))
            return
        for k in range(cnt):
            self.ptr(p + 12 * k)
            self.ptr(p + 12 * k + 4)
            self.string(entries[k][1])
        self.clip_sets.append(clips)
        # extent of the whole clip area (the last clip ends where its groups end)
        last_start, _, last = clips[-1]
        if last["v"] == 1:
            end = last_start + last["size"]
        else:
            total = 0
            for (n, k9) in last["groups"]:
                total += _group_words(n, k9, last["v"])
            end = last["dp"] + 4 * total
        self.plan.append((starts[0], end, "clips", clips))

    # -------------------------------------------------- GPU data
    def build_gpu(self):
        F, G, base = self.F, self.G, self.base
        out = bytearray()
        ibs, vbs = {}, {}
        for po in self.prim_order:
            info = self.prims[po]
            ic, iptr = _u32(F, po + 0x8C), _u32(F, po + 0x90)
            vs = info["vs"]
            stride, nbytes, voff = _u32(F, vs + 8), _u32(F, vs + 0xC), _u32(F, vs + 0x10)
            count = nbytes // stride
            ix = np.frombuffer(bytes(G[base + iptr:base + iptr + ic * 2]), ">u2")
            if len(ix) and ix.max() >= count:                      # a few Xbox 360 primitives store an index count far past their real indices (Banjo lambert2: 41040 for 2052): cut at the first out-of-range index
                ic = int(np.argmax(ix >= count)) // 3 * 3
                self.warnings.append("primitive 0x%X: index count cut to %d (indices ran past the vertex buffer)" % (po, ic))
            info["ic"] = ic
            key = (iptr, ic)
            if key not in ibs:
                ibs[key] = len(out)
                out += _s16(bytes(G[base + iptr:base + iptr + ic * 2]))
            info["ib"] = ibs[key]
            vkey = (voff, nbytes, tuple(info["elems"]))
            if vkey not in vbs:
                out += b"\0" * (_align(len(out), 16) - len(out))
                vb, st, decl = convert_vertices(bytes(G[base + voff:base + voff + nbytes]), stride, info["elems"], count)
                vbs[vkey] = (len(out), st, decl, count)
                out += vb
            info["vb"], info["stride"], info["decl"], info["count"] = vbs[vkey]
        self.tex_off = {}
        for ro in self.texrecs:
            d0, d1, d2, d3, d4, d5 = struct.unpack_from(">6I", F, ro + 0x20)
            fmt, endian = d1 & 63, (d1 >> 6) & 3
            w, h = (d2 & 0x1FFF) + 1, ((d2 >> 13) & 0x1FFF) + 1
            cube = ((d5 >> 9) & 3) == 3
            off = _u32(F, ro + 0x38)
            nlev = max(w, h).bit_length()
            tail = _tail_start(w, h, nlev)
            blk = 1 if fmt == FMT_8888 else 4
            bpb = 4 if fmt == FMT_8888 else (8 if fmt == FMT_DXT1 else 16)
            tot = 0
            for l in range(tail):
                lw, lh = _level_dims(w, h, l)
                tot += _align(max(1, (lw + blk - 1) // blk), 32) * _align(max(1, (lh + blk - 1) // blk), 32) * bpb
            if tail < nlev:
                tot += 32 * 32 * bpb
            if cube:
                tot = 0
                for l in range(tail):
                    lw, lh = _level_dims(w, h, l)
                    tot += _align(_align(max(1, (lw + blk - 1) // blk), 32) * _align(max(1, (lh + blk - 1) // blk), 32) * bpb, 4096) * 6
                if tail < nlev:
                    tot += _align(32 * 32 * bpb, 4096) * 6
            raw = bytes(G[base + off:base + off + tot])
            if len(raw) < tot:
                raise ConvertError("texture data runs past the end of the .zig")
            self.tex_off[ro] = len(out)
            out += convert_texture(raw, fmt, endian, w, h, cube)
        return bytes(out)

    # -------------------------------------------------- emission
    def emit(self):
        base_w = list(self.warnings)
        out = self._emit()
        for _ in range(3):                       # aligned structures that lost their alignment: pad in front of them and emit again
            lost = [v for v in self.lost if v not in self.strict]
            if not lost:
                break
            self.strict.update(lost)
            self.warnings[:] = base_w
            out = self._emit()
        return out

    def _emit(self):
        F = self.F
        plan = sorted(self.plan, key=lambda p: (p[0], p[1]))
        for a, b in zip(plan, plan[1:]):
            if b[0] < a[1]:
                raise ConvertError("overlapping structures at 0x%X / 0x%X (%s/%s)" % (a[0], b[0], a[2], b[2]))
        out = bytearray()
        xmap = np.full(len(F) // 4 + 1, -1, np.int64)
        fix = []                                  # (out pos, X target)
        self.xmap, self.fix = xmap, fix

        # X offsets that are 16-byte aligned and pointed to: keep them 16-byte aligned in the output by resizing
        # the zero padding in front of them (the game uses SIMD loads on animation data etc.)
        al = set()
        for i, kk in enumerate(self.kind):
            if kk == K_PTR and i * 4 + 4 <= len(F):
                v = _u32(F, i * 4)
                if v % 16 == 0 and 0 < v < len(F):
                    al.add(v)

        def word_range(a, b):
            o = a
            while o < b:
                if self.kind[o // 4] in (K_S4, K_RAW, K_SAMP) and F[o:o + 4] == b"\0\0\0\0" and o not in al:
                    e = o
                    while e < b and self.kind[e // 4] in (K_S4, K_RAW, K_SAMP) and F[e:e + 4] == b"\0\0\0\0" and e not in al:
                        e += 4
                    if (e in al and e < b) or (e == b and b in al):
                        run = e - o
                        n = (-len(out)) % 16
                        for q in range(o, e, 4):
                            xmap[q // 4] = len(out)
                        out.extend(b"\0" * n)
                        o = e
                        continue
                if True:
                    o_ = o
                    o += 4
                    word(o_)

        def word(o):
            if True:
                if o in self.strict and len(out) % 16:
                    out.extend(b"\0" * (-len(out) % 16))
                k = self.kind[o // 4]
                xmap[o // 4] = len(out)
                w = F[o:o + 4]
                if k == K_S4:
                    out.extend(w[::-1])
                elif k == K_PTR:
                    v = struct.unpack(">I", w)[0]
                    fix.append((len(out), v))
                    out.extend(b"\0\0\0\0")
                elif k == K_S2:
                    out.extend(w[1::-1] + w[3:1:-1])
                elif k == K_HASH:
                    out.extend(struct.pack("<I", self.override[o]))
                elif k == K_SAMP:
                    v = struct.unpack(">I", w)[0]
                    if v & 0xFFFF == 0:
                        out.extend(struct.pack("<I", (((v >> 16) & 0xFF) << 6) | ((v >> 28) & 0xF)))
                    elif v % 4 == 0 and 0x1000 < v < len(F):
                        fix.append((len(out), v))
                        out.extend(b"\0\0\0\0")
                    else:
                        out.extend(w[::-1])
                else:
                    out.extend(w)

        pos = 0
        for a, b, tag, payload in plan:
            if a > pos:
                word_range(pos, a)
            if a in self.strict and len(out) % 16:
                out.extend(b"\0" * (-len(out) % 16))
            if tag == "drop":
                for o in range(a, b, 4):
                    xmap[o // 4] = len(out)
            elif tag == "texrec":
                xmap[a // 4] = len(out)
                fix.append((len(out), _u32(F, a)))
                out.extend(struct.pack("<IIII", 0, 0, self.tex_off[payload], 0))
            elif tag == "stream":
                info = payload
                xmap[a // 4] = len(out)
                start = len(out)
                decl_pos = start + 0x38
                xmap[info["el"] // 4] = decl_pos
                flags = _u32(F, info["vs"] + 0x3C)
                out.extend(struct.pack("<IIIIIIIIIIIIII", decl_pos, 0, 0, info["stride"], info["count"], info["vb"],
                                       0, 0, 0, flags, 0, 0, 0, 0))
                out.extend(decl_bytes(info["decl"]))
            elif tag == "prim":
                info = payload
                xmap[a // 4] = len(out)
                p = a
                out.extend(_s32(F[p:p + 0x60]))
                out.extend(F[p + 0x60:p + 0x80])
                out.extend(_s32(F[p + 0x80:p + 0x88]))
                fix.append((len(out), _u32(F, p + 0x88)))
                out.extend(b"\0\0\0\0")
                out.extend(struct.pack("<I", info["ic"]))
                out.extend(struct.pack("<I", info["ib"]))
                out.extend(_s32(F[p + 0x94:p + 0x98]))
                fix.append((len(out), _u32(F, p + 0x98)))
                out.extend(b"\0\0\0\0")
                out.extend(_s32(F[p + 0x9C:p + 0xA4]))
                out.extend(F[p + 0xA4:p + 0xA8])
            elif tag == "clips":
                clips = payload
                for k, (s, nxt, cl) in enumerate(clips):
                    xmap[s // 4] = len(out)
                    data, endpos = convert_clip(F, cl, len(out), nxt)
                    out.extend(data)
                    if nxt is not None and endpos != nxt:
                        raise ConvertError("clip %d does not end at the next clip" % k)
            pos = b
        if pos < len(F):
            word_range(pos, len(F))
        xmap[len(F) // 4] = len(out)
        bad = []
        for o, v in fix:
            if v == 0:
                continue
            if v % 4 or v // 4 >= len(xmap) or xmap[v // 4] < 0:
                bad.append(v)
                continue
            struct.pack_into("<I", out, o, int(xmap[v // 4]))
        lost = sorted(v for v in al if v // 4 < len(xmap) and xmap[v // 4] >= 0 and int(xmap[v // 4]) % 16)
        self.lost = lost
        if lost:
            self.warnings.append("%d 16-byte aligned structures lost their alignment (first at X360 0x%X): the game may crash on aligned SSE loads" % (len(lost), lost[0]))
        if bad:
            self.warnings.append("%d pointers could not be re-targeted (first: 0x%X)" % (len(bad), bad[0]))
        return bytes(out)


# ====================================================================== container
def _chunks(buf):
    """[(tag, size, size2, marker, body)] of an Xbox 360 .zif/.zig style file (after the u32 length)."""
    out = []
    o = 4
    while o + 16 <= len(buf):
        tag = buf[o:o + 4]
        size, s2, marker = struct.unpack_from(">III", buf, o + 4)
        if marker != 0x44332211 or size < 16:
            break
        out.append((tag, size, s2, marker, buf[o + 16:o + size]))
        o += size
    return out


def _convert_small_chunk(tag, body):
    if tag in (b"RELO",):
        out = bytearray(body[:4])
        for o in range(4, len(body) - 7, 8):
            out += _s16(body[o:o + 4]) + _s32(body[o + 4:o + 8])
        out += body[4 + (len(body) - 4) // 8 * 8:]
        return bytes(out)
    return _s32(body[:len(body) // 4 * 4]) + body[len(body) // 4 * 4:]


def convert(zif, zig, log=None, small=None):
    """Xbox 360 (.zif, .zig) bytes -> PC (.zif, .zig) bytes.

    A track .zif has TRAK / COLI / LOGC chunks around the FORE; small = {tag: f(body) -> (new_body, new_size2 or None)} converts those
    (default: swap every 32 bit word)."""
    log = log or (lambda s: None)
    if struct.unpack(">I", zif[:4])[0] != len(zif) - 4:
        zif = struct.pack(">I", len(zif)) + zif
    G = zig[4:] if struct.unpack(">I", zig[:4])[0] == len(zig) - 4 else zig
    chunks = _chunks(zif)
    fi = next((i for i, c in enumerate(chunks) if c[0] == b"FORE"), None)
    if fi is None:
        raise ConvertError("no FORE chunk - is this an Xbox 360 .zif?")
    if small is None and any(c[0] == b"TRAK" for c in chunks):
        from . import x360track                                  # a track: TRAK / COLI / LOGC are converted field by field
        small = {b"TRAK": x360track.convert_trak, b"COLI": x360track.convert_coli, b"LOGC": x360track.convert_logc}
        log("track detected: converting TRAK, COLI and LOGC as well")
    D = chunks[fi][4]
    nf = _u32(D, 0)
    ents = [struct.unpack_from(">4I", D, 4 + 16 * i) for i in range(nf)]
    hashes = _hash_table()
    headsize = 0x30
    ends = [e[2] for e in ents[1:]] + [min(e[1] for e in ents)]
    warnings = []
    new_F, new_G = [], bytearray()
    gpu_bases = []
    for i, (h, nameptr, doff, goff) in enumerate(ents):
        F = D[doff:ends[i]]
        fo = _Forest(F, G, goff, hashes, log)
        log("forest %d: walking" % i)
        fo.walk()
        gpu = fo.build_gpu()
        out = fo.emit()
        warnings += fo.warnings
        new_F.append(out + b"\0" * (_align(len(out), 0x1000) - len(out)))
        new_G += b"\0" * (_align(len(new_G), 0x1000) - len(new_G))
        gpu_bases.append(len(new_G))
        new_G += gpu
        log("forest %d: %d bytes data, %d bytes gpu" % (i, len(out), len(gpu)))
    new_G += b"\0" * (_align(len(new_G), 0x1000) - len(new_G))
    # directory + names
    head = bytearray(struct.pack("<I", nf))
    names = bytearray()
    names_pos = headsize + sum(len(f) for f in new_F)
    for i, (h, nameptr, doff, goff) in enumerate(ents):
        nm = D[nameptr:D.index(b"\0", nameptr) + 1]
        head += struct.pack("<IIII", h, names_pos + len(names), headsize + sum(len(f) for f in new_F[:i]), gpu_bases[i])
        names += nm
    head = bytes(head).ljust(headsize, b"\0")
    tail_old = D[min(e[1] for e in ents):]
    names = bytes(names).ljust(len(tail_old), b"\0")
    newD = head + b"".join(new_F) + names
    body = bytearray()
    body += struct.pack("<I", 0)
    for tag, size, s2, marker, b in chunks:
        if tag == b"FORE":
            data = newD
            size_new = 16 + len(data)
            s2_new = s2 - size + size_new
        elif small and tag in small:
            data, sz2 = small[tag](b)
            data = bytes(data) + b"\0" * ((-(16 + len(data))) % 0x80)
            size_new, s2_new = 16 + len(data), (s2 if sz2 is None else sz2)
        else:
            data = _convert_small_chunk(tag, b)
            size_new, s2_new = size, s2
        body += tag + struct.pack("<III", size_new, s2_new, marker) + data
    body[0:4] = struct.pack("<I", len(body) - 4)
    zig_out = struct.pack("<I", len(new_G)) + bytes(new_G)
    return bytes(body), zig_out, warnings
