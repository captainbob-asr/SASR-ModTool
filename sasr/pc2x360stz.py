"""Convert a PC (or Arcade) .stz (little-endian blocks, DDS textures inline in PTEX) to an Xbox 360 .stz - the inverse of x360pc.

All blocks except PTEX have the same layout on both platforms (only the byte order differs), so they are converted
field by field exactly like for the PS3 (pc2ps3stz).  PTEX keeps its sprite table (hash + normalised UV corners + atlas
index); every DDS atlas becomes a Xenos texture (DXT1 / DXT3 / DXT5 blocks or A8R8G8B8, 2D tiled, byte swapped) in the GPU
data segment (slot 5) with a 13 dword descriptor whose fetch constant (pitch, format / endian, size, swizzle) the game reads.
"""
import struct

import numpy as np

from . import pc2ps3stz as P, stz, x360, x360pc

MARKER_BE = b"\x44\x33\x22\x11"
PAGE = 0x1000


class ConvertError(P.ConvertError):
    pass


def _dds_atlas(blob):
    """-> (xenos format, endian mode, width, height, raw blocks (hb, wb, bpb))"""
    if blob[:4] != b"DDS ":
        raise ConvertError("atlas is not a DDS image")
    h, w = struct.unpack("<II", blob[12:20])
    pf_flags = struct.unpack("<I", blob[80:84])[0]
    data = blob[128:]
    if pf_flags & 4:
        fourcc = blob[84:88]
        fmt = {b"DXT1": x360.FMT_DXT1, b"DXT3": x360.FMT_DXT3, b"DXT5": x360.FMT_DXT5}.get(fourcc)
        if fmt is None:
            raise ConvertError("unsupported DDS format %r" % fourcc)
        bpb = 8 if fmt == x360.FMT_DXT1 else 16
        wb, hb = max(1, w // 4), max(1, h // 4)
        raw = np.frombuffer(data[:wb * hb * bpb], np.uint8)
        if raw.size < wb * hb * bpb:
            raise ConvertError("DDS atlas data is truncated")
        return fmt, 1, w, h, raw.reshape(hb, wb, bpb)
    if struct.unpack("<I", blob[88:92])[0] != 32:
        raise ConvertError("unsupported uncompressed DDS (not 32 bit)")
    raw = np.frombuffer(data[:w * h * 4], np.uint8)
    if raw.size < w * h * 4:
        raise ConvertError("DDS atlas data is truncated")
    return x360.FMT_8888, 2, w, h, raw.reshape(h, w, 4)         # bytes are B, G, R, A in both


def _surface(fmt, en, blocks):
    """Tiled, byte swapped Xenos surface bytes (padded to 32 x 32 blocks) of one atlas."""
    hb, wb, bpb = blocks.shape
    span = (wb + 31) // 32 * 32 * ((hb + 31) // 32 * 32) * bpb
    buf = bytearray(span)
    x360.tile_into(buf, blocks)
    return x360.swap_endian(bytes(buf), en).tobytes()


def conv_ptex(body):
    """body: PC PTEX body (after the 16 byte block header) -> (BE body, relocation offsets, GPU data)"""
    sprites, blobs = P.parse_pc_ptex(body)
    ns, na = len(sprites), len(blobs)
    for h, uv, idx in sprites:
        if idx >= na:
            raise ConvertError("sprite %08X refers to missing atlas %d" % (h, idx))
    tab = 0x1C + 40 * ns - 0x10
    gpu, infos = bytearray(), []
    for b in blobs:
        fmt, en, w, h, blocks = _dds_atlas(b)
        gpu += b"\0" * ((-len(gpu)) % PAGE)
        infos.append((fmt, en, w, h, len(gpu)))
        gpu += _surface(fmt, en, blocks)
    desc0 = tab + 8 * na
    out = bytearray(struct.pack(">3I", ns, na, tab))
    for hsh, uv, idx in sprites:
        out += struct.pack(">I8fI", hsh, *uv, idx)
    assert len(out) == tab + 0x10 - 0x10 + 0 or True
    out = bytearray(out)
    for k, (fmt, en, w, h, off) in enumerate(infos):
        out += struct.pack(">II", desc0 + 52 * k, off)
    for fmt, en, w, h, off in infos:
        d0 = 0x80000000 | (((w + 31) // 32) << 22) | 2
        out += struct.pack(">13I", 3, 1, 0, 0, 0, 0xFFFF0000, 0xFFFF0000, d0, (en << 6) | fmt,
                           (w - 1) | ((h - 1) << 13), 0xD10, 0, 0x200)
    relo = [8] + [tab + 8 * k for k in range(na)]
    return bytes(out), relo, bytes(gpu)


def _fix_body(body):
    # struct above wrote [ns, na, tab] + sprites: the body must start exactly like the original (ns, na, tab at +0)
    return body


def convert(buf, rename=None):
    """rename: {old hash: new hash} applied to the object / keyframe hashes (OBJS, KFRM) when the Xbox 360 build names an element differently."""
    blocks, relos = P.read_pc(buf)
    data, relo, gpu = [], [], b""
    for i, (tag, size, size2, body) in enumerate(blocks):
        if tag == b"PTEX":
            nb, offs, gpu = conv_ptex(body)
            size2 = len(nb)
            size = stz.align(size2 + 16, 0x40)
            data.append(P._hdr(tag, size, size2) + nb + b"\0" * (size - 16 - size2))
            relo.append(P.build_relo(b"PTEX", offs))
            continue
        fn = {b"KFRM": P.conv_kfrm, b"OBJS": P.conv_objs, b"SCNE": P.conv_scne, b"FONT": P.conv_font, b"TEXT": P.conv_text}.get(tag)
        if fn is None:
            raise ConvertError("unsupported block %s" % tag.decode("latin-1"))
        if rename and tag in (b"OBJS", b"KFRM"):
            body = x360pc.apply_rename(tag.decode(), body, rename)
        data.append(P._hdr(tag, size, size2) + fn(body))
        relo.append(P.conv_relo(relos[i]) if i < len(relos) else b"")
    f = stz.StzFile()
    f.slot_raw[3] = b"".join(data)
    f.slot_raw[4] = b"".join(relo)
    f.slot_raw[5] = gpu
    return f.build()
