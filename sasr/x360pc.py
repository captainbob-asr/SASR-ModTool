"""Convert an Xbox 360 .stz (big-endian blocks + tiled GPU textures) to a PC .stz (little-endian, DDS textures inline).

The two platforms use the same block layouts, so everything except PTEX is converted in place field by field
(same sizes, same offsets):
  * 32-bit words are byte-swapped;  16-bit pairs (counts/kinds, FONT glyph data, ...) are swapped per half;
  * 4-character tags, RGBA byte groups and string data are copied untouched.
PTEX is rebuilt: the sprite table is kept, the Xenos atlases are untiled into DDS files stored inside the block.
"""
import struct
import zlib

import numpy as np

from . import stz, x360

PC_MARKER = b"\x11\x22\x33\x44"


class ConvertError(Exception):
    pass


def _s32(b):
    a = np.frombuffer(b, np.uint8)
    return a[:len(a) // 4 * 4].reshape(-1, 4)[:, ::-1].reshape(-1).tobytes() + b[len(a) // 4 * 4:]


def _s16(b):
    a = np.frombuffer(b, np.uint8)
    return a[:len(a) // 2 * 2].reshape(-1, 2)[:, ::-1].reshape(-1).tobytes() + b[len(a) // 2 * 2:]


def _words(b, kinds):
    """Convert a run of 4-byte words; kinds[i % len(kinds)] is '4' (swap32), '2' (two u16) or 'b' (raw bytes) or 'h' (one u16 followed by two raw bytes)."""
    out = bytearray(len(b))
    for i in range(0, len(b) - 3, 4):
        k = kinds[(i // 4) % len(kinds)]
        w = b[i:i + 4]
        out[i:i + 4] = w if k == "b" else (_s16(w) if k == "2" else (w[1::-1] + w[2:4] if k == "h" else w[::-1]))
    out[len(b) // 4 * 4:] = b[len(b) // 4 * 4:]
    return bytes(out)


def _hdr(tag, size, size2):
    return tag + struct.pack("<II", size, size2) + PC_MARKER


# ------------------------------------------------------------------ simple blocks
def conv_scne(body):
    return _s32(body)


def conv_text(body):
    n = struct.unpack(">I", body[8:12])[0]
    offs = [struct.unpack(">I", body[12 + 8 * k + 4:12 + 8 * k + 8])[0] for k in range(n)]
    start = min(offs) if offs else len(body)
    return _s32(body[:start]) + body[start:]


def conv_kfrm(body):
    n = struct.unpack(">I", body[:4])[0]
    out = bytearray(body)
    out[:4] = struct.pack("<I", n)
    ents = []
    for k in range(n):
        o = 4 + 20 * k
        h, off, cnt, kind = struct.unpack(">IIHH", body[o:o + 12])
        ents.append((off, cnt, kind))
        out[o:o + 20] = struct.pack("<IIHH", h, off, cnt, kind) + _s32(body[o + 12:o + 20])
    for off, cnt, kind in ents:
        if kind == 0:      # 40-byte keyframe: ... colour bytes at word 2, u16 pair at word 7
            rs, kinds = 40, ["4", "4", "b", "4", "4", "4", "4", "2", "4", "4"]
        elif kind == 2:    # 56-byte keyframe: same start, four byte-groups at the end
            rs, kinds = 56, ["4", "4", "b", "4", "4", "4", "4", "2", "4", "4", "b", "b", "b", "b"]
        else:
            raise ConvertError("unknown keyframe record kind %d" % kind)
        seg = body[off:off + cnt * rs]
        out[off:off + len(seg)] = _words(seg, kinds)
    return bytes(out)


def conv_objs(body):
    n = struct.unpack(">I", body[8:12])[0]
    out = bytearray(body)
    objs = []
    for k in range(n):
        o = 12 + 16 * k
        h, tag, off, z = struct.unpack(">I4sII", body[o:o + 16])
        objs.append((off, tag))
        out[o:o + 16] = struct.pack("<I", h) + tag + struct.pack("<II", off, z)
    out[0:12] = _s32(body[0:12])
    so = sorted(set(o for o, _ in objs))
    nxt = dict(zip(so, so[1:] + [len(body)]))
    tags = {}
    for off, tag in objs:
        tags.setdefault(off, tag)
    for off in so:
        seg = body[off:nxt[off]]
        if tags[off] == b"TEXT":
            kinds = ["4"] * 10 + ["h"] + ["4"] * 6          # word 10: u16 + two single-byte flags (wrap / alignment)
            res = _words(seg, kinds)
        else:
            res = _s32(seg)
        out[off:off + len(res)] = res
    _unify_text_styles(out, so, tags)
    return bytes(out)


def _unify_text_styles(out, offsets, tags, min_group=6, share=0.6):
    """Prototype quirk: a few text objects that show the same string as many others (e.g. the second layer of the mission
    name on the front card in fe_missions) carry the style words (10, 11) of other text; the PC game then draws that
    text a second time at the wrong size on top of the first.  Objects that disagree with a clear majority of the
    objects using the same string hash get the majority's style words."""
    groups = {}
    for off in offsets:
        if tags[off] == b"TEXT" and off + 68 <= len(out):
            w = struct.unpack_from("<17I", out, off)
            groups.setdefault(w[1], []).append((off, (w[10], w[11])))
    fixed = 0
    for h, lst in groups.items():
        if len(lst) < min_group:
            continue
        cnt = {}
        for _, st in lst:
            cnt[st] = cnt.get(st, 0) + 1
        st, c = max(cnt.items(), key=lambda kv: kv[1])
        if c < share * len(lst):
            continue
        for off, s2 in lst:
            if s2 != st:
                struct.pack_into("<II", out, off + 40, *st)
                fixed += 1
    return fixed


def conv_font(body):
    n = struct.unpack(">I", body[8:12])[0]
    out = bytearray(body)
    out[0:12] = _s32(body[0:12])
    recs = []
    for k in range(n):
        o = 12 + 32 * k
        r = struct.unpack(">IHHIIIIff", body[o:o + 32])
        recs.append(r)
        out[o:o + 32] = struct.pack("<IHHIIIIff", *r)
    # per font: rec[1] glyphs of 24 bytes (hash, 5 x u16 pairs) at rec[3]; rec[2] kerning pairs of 8 bytes
    # (u32 key = first<<16|second, s32 amount) at rec[4].  Using the counts keeps this correct when tables interleave.
    done = set()
    for r in recs:
        a, cnt = r[3], r[1]
        if (a, cnt) not in done and cnt:
            done.add((a, cnt))
            for o in range(a, a + 24 * cnt, 24):
                out[o:o + 24] = _s32(body[o:o + 4]) + _s16(body[o + 4:o + 24])
        a, cnt = r[4], r[2]
        if (a, cnt) not in done and cnt:
            done.add((a, cnt))
            for o in range(a, a + 8 * cnt, 8):
                out[o:o + 8] = _s32(body[o:o + 4]) + _s32(body[o + 4:o + 8])
    return bytes(out)


def conv_relo(rel):
    """RELO block: header + target tag + (u16 kind, u16 0, u32 offset) entries."""
    tag, sz, sz2 = rel[:4], *struct.unpack(">II", rel[4:12])
    out = bytearray(rel)
    out[4:16] = struct.pack("<II", sz, sz2) + PC_MARKER
    n = (len(rel) - 20) // 8
    for k in range(n):
        o = 20 + 8 * k
        kind, z, off = struct.unpack(">HHI", rel[o:o + 8])
        out[o:o + 8] = struct.pack("<HHI", kind, z, off)
    return bytes(out)


# ------------------------------------------------------------------ PTEX
def dds_header(w, h, kind, size):
    """Same headers the PC files use (DDS magic, flags 0x1007, linear size, A8R8G8B8 or DXT)."""
    hd = bytearray(128)
    hd[0:4] = b"DDS "
    struct.pack_into("<IIIII", hd, 4, 124, 0x1007, h, w, size)
    pf = 76
    if kind == "argb":
        struct.pack_into("<IIIIIIII", hd, pf, 32, 0x41, 0, 32, 0xFF0000, 0xFF00, 0xFF, 0xFF000000)
        struct.pack_into("<I", hd, 108, 0x1002)
    else:
        struct.pack_into("<II4sIIIII", hd, pf, 32, 4, kind.encode(), 32, 0xFF0000, 0xFF00, 0xFF, 0)
        struct.pack_into("<I", hd, 108, 0x1000)
    return bytes(hd)


def atlas_to_dds(pt, k, gpu):
    off, fmt, en, w, h = pt.atlases[k]
    if fmt == x360.FMT_8888:
        sw = x360.swap_endian(gpu[off:off + w * h * 4], en).tobytes()
        px = x360.untile(sw, w, h, 4)
        data = np.ascontiguousarray(px).tobytes()
        return dds_header(w, h, "argb", len(data)) + data
    if fmt in (x360.FMT_DXT1, x360.FMT_DXT3, x360.FMT_DXT5):
        bpb = 8 if fmt == x360.FMT_DXT1 else 16
        size = w * h // 16 * bpb
        sw = x360.swap_endian(gpu[off:off + size], en).tobytes()
        blocks = x360.untile(sw, w // 4, h // 4, bpb)
        data = np.ascontiguousarray(blocks).tobytes()
        name = {x360.FMT_DXT1: "DXT1", x360.FMT_DXT3: "DXT3", x360.FMT_DXT5: "DXT5"}[fmt]
        return dds_header(w, h, name, len(data)) + data
    raise ConvertError("unsupported Xbox 360 texture format 0x%02X" % fmt)


def conv_ptex(body, gpu):
    pt = x360.X360Ptex(b"PTEX" + b"\0" * 12 + body)   # X360Ptex expects the 16 byte block header in front
    ns, na = pt.count, pt.natlas
    tab = 0x1C + 40 * ns - 0x10                           # table offset as stored (relative to byte 0x10)
    blobs = [atlas_to_dds(pt, k, gpu) for k in range(na)]
    out = bytearray()
    out += struct.pack("<III", ns, na, tab)
    for k in range(ns):
        o = 0x0C + 40 * k
        h = body[o:o + 4]
        out += struct.pack("<I", struct.unpack(">I", h)[0])
        out += _s32(body[o + 4:o + 36])
        out += struct.pack("<I", struct.unpack(">I", body[o + 36:o + 40])[0])
    assert len(out) == tab
    pos = tab + 8 * na
    pairs = bytearray()
    for b in blobs:
        pairs += struct.pack("<II", pos, len(b))
        pos += len(b)
    out += pairs
    for b in blobs:
        out += b
    return bytes(out), tab, na


def conv_ptex_relo(tab, na):
    ents = [8] + [tab + 8 * k for k in range(na)]
    body = b"PTEX" + b"".join(struct.pack("<HHI", 1, 0, o) for o in ents) + b"\0" * 8
    size2 = len(body)
    size = (size2 + 16 + 63) // 64 * 64
    return _hdr(b"RELO", size, size2) + body + b"\0" * (size - 16 - size2)


# ------------------------------------------------------------------ optional hash renaming
def apply_rename(kind, body, rename):
    """Replace object hashes (32-bit words) in a converted OBJS/KFRM body and re-sort its directory.

    Useful when the PC build names an element differently from the Xbox 360 build (the game finds elements by hash).
    """
    a = np.frombuffer(body, np.uint8).copy()
    w = a[:len(a) // 4 * 4].view("<u4")
    for old, new in rename.items():
        w[w == old] = new
    body = bytearray(a.tobytes())
    if kind == "OBJS":
        n = struct.unpack("<I", body[8:12])[0]
        ents = sorted((bytes(body[12 + 16 * k:28 + 16 * k]) for k in range(n)), key=lambda e: e[:4][::-1])
        body[12:12 + 16 * n] = b"".join(ents)
    else:
        n = struct.unpack("<I", body[:4])[0]
        ents = sorted((bytes(body[4 + 20 * k:24 + 20 * k]) for k in range(n)), key=lambda e: e[:4][::-1])
        body[4:4 + 20 * n] = b"".join(ents)
    return bytes(body)


# ------------------------------------------------------------------ whole file
def convert(buf, rename=None):
    f = stz.StzFile.parse(buf)
    if not f.blocks_ok or not f.slot_raw[5]:
        if f.slot_raw[2] and f.slot_raw[0]:
            raise ConvertError("this is the X360 DLC / loading-screen layout (PTEX in slot 0, textures in slot 2): "
                               "images can be viewed, extracted and replaced, but conversion to PC .stz is not supported for it yet")
        raise ConvertError("not an Xbox 360 .stz with a texture slot")
    gpu = f.slot_raw[5]
    data, relo = [], []
    for b in f.blocks:
        body = b.data[16:]
        size2 = struct.unpack(">I", b.data[8:12])[0]
        if b.tag == b"PTEX".decode():
            nb, tab, na = conv_ptex(body, gpu)
            size2 = len(nb)
            size = (size2 + 16 + 63) // 64 * 64
            data.append(_hdr(b"PTEX", size, size2) + nb + b"\0" * (size - 16 - size2))
            relo.append(conv_ptex_relo(tab, na))
            continue
        fn = {"KFRM": conv_kfrm, "OBJS": conv_objs, "SCNE": conv_scne, "FONT": conv_font, "TEXT": conv_text}.get(b.tag)
        if fn is None:
            raise ConvertError("unsupported block %s" % b.tag)
        size = struct.unpack(">I", b.data[4:8])[0]
        nb = fn(body)
        if rename and b.tag in ("OBJS", "KFRM"):
            nb = apply_rename(b.tag, nb, rename)
        data.append(_hdr(b.tag.encode(), size, size2) + nb)
        relo.append(conv_relo(b.reloc) if b.reloc else b"")
    s3 = b"".join(data)
    s4 = b"".join(relo)
    c3, c4 = zlib.compress(s3, 9), zlib.compress(s4, 9) if s4 else b""
    out = bytearray(0x48)
    words = [0x48, 0, 0] * 3
    cur = 0x48
    out += c3
    words += [cur, len(s3), len(c3)]
    cur += len(c3)
    pad = (-cur) % 8
    out += b"\0" * pad
    cur += pad
    words += [cur, len(s4), len(c4)]
    out += c4
    cur += len(c4)
    pad = (-cur) % 8
    out += b"\0" * pad
    cur += pad
    words += [cur, 0, 0]
    out[:0x48] = struct.pack("<18I", *words)
    return bytes(out)
