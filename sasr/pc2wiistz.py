"""PC / Arcade HUD .stz -> Wii HUD .stz (experimental, template based).

The animation blocks (KFRM, OBJS, SCNE, TEXT) have the same layout on both platforms, only the byte order differs, so they are converted
word by word (pc2ps3stz).  What a Wii file needs that the PC one does not carry:
  * PTEX   one texture per sprite (CMPR colour + I4 alpha, like the retail Wii files) at half the PC resolution, cut out of the PC atlases
  * FONT   the Wii glyph tables: the FONT block (and its relocation table) of a Wii .stz of the same language is kept, and the font hashes
           of the text objects are mapped to it (learnt from the objects both files share)
  * SCNE   the screen size 853.33 x 480 instead of 1280 x 720
The result is the Arcade layout (rows, PTS column ...) in a Wii container.  `template` is a Wii .stz of the same screen / language.
"""
import struct

import numpy as np
from PIL import Image

from . import pc2ps3stz, pcstz, stz, stzanim

SCALE = 0.5           # Wii textures are half the size of the PC ones
WII_W, WII_H = 853.3333129882812, 480.0


class ConvertError(Exception):
    pass


def _font_map(pc_nodes, wii_nodes):
    """PC font hash -> Wii font hash, from the text objects both files have."""
    votes = {}
    for h, a in pc_nodes.items():
        b = wii_nodes.get(h)
        if b is not None and a.tag == b"TEXT" and b.tag == b"TEXT":
            votes.setdefault(a.words[0], {}).setdefault(b.words[0], 0)
            votes[a.words[0]][b.words[0]] += 1
    return {k: max(v.items(), key=lambda kv: kv[1])[0] for k, v in votes.items()}


def _sprite_rgba(a, h, size=None):
    """size: (w, h) of the template's own texture with this hash - the Wii file keeps its size (the PC image is resampled to it)."""
    im = a.sprite_image(h)
    if im is None:
        return None
    w, hh = size or (max(1, int(np.ceil(im.width * SCALE))), max(1, int(np.ceil(im.height * SCALE))))
    if (w, hh) != im.size:
        im = im.resize((w, hh), Image.LANCZOS)
    return np.ascontiguousarray(np.array(im.convert("RGBA"), np.uint8))


def build_ptex(sprites, template_block, keep=(), tsize=None):
    tsize = tsize or {}
    """sprites: [(hash, rgba array)]; keep: [(hash, fmt, w, h, pw, ph, pixel bytes, size field)] copied unchanged (the Wii font glyph textures)
    -> (PTEX block content incl. 16 byte header, list of relocation offsets)."""
    sprites = [x if len(x) == 3 else (x[0], x[1], 2) for x in sprites] + [None] * len(keep)
    head0 = bytes(template_block.data[16:0x1C])
    ents, pix = [], bytearray()
    first = 12 + 0x20 * len(sprites)
    first += (-(first + 16)) % 32            # Wii texture data must start on a 32 byte boundary (offset + 16 = address in the block)
    e0 = stz.TexEntry()
    for item in sprites[:len(sprites) - len(keep)]:
        h, rgba, fmt = item
        hh, w = rgba.shape[:2]
        pw, ph = e0.padded_for(fmt, w, hh)
        px = stz.PtexBlock.encode_pixels(fmt, rgba, pw, ph)
        off = first + len(pix)               # offsets are relative to the end of the 16 byte header, like the retail files
        pix += px
        ents.append(struct.pack(">IIHHHHIffI", h, fmt, w, hh, pw, ph, off, w / float(pw), hh / float(ph), len(px) // 2 if fmt in (1, 2) else tsize.get(h, len(px))))
    for h, fmt, w, hh, pw, ph, px, size in keep:
        off = first + len(pix)
        pix += px
        ents.append(struct.pack(">IIHHHHIffI", h, fmt, w, hh, pw, ph, off, w / float(pw), hh / float(ph), size))
    body = bytearray(head0)
    struct.pack_into(">I", body, 8, len(sprites))
    for e in ents:
        body += e
    body += bytes(first - len(body))
    body += pix
    body += bytes((-(len(body) + 16)) % 32)
    offs = [0x1C + 0x20 * k for k in range(len(sprites))]
    return bytes(body), offs


def convert(pc_buf, wii_template_buf, log=None):
    """Return Wii .stz bytes."""
    log = log or (lambda s: None)
    a = stzanim.AnimStz.open_bytes(pc_buf)
    tmpl_a = stzanim.AnimStz.open_bytes(wii_template_buf)
    if tmpl_a.platform != "Wii":
        raise ConvertError("the template is not a Wii .stz (%s)" % tmpl_a.platform)
    blocks, relos = pc2ps3stz.read_pc(pc_buf)
    tags = [b[0] for b in blocks]
    for need in (b"KFRM", b"OBJS", b"SCNE", b"PTEX"):         # TEXT is optional (image-only screens such as ShoppingImageTest have none)
        if need not in tags:
            raise ConvertError("the PC file has no %s block" % need.decode())
    fmap = _font_map(a.nodes, tmpl_a.nodes)
    fonts = {n.words[0] for n in a.nodes.values() if n.tag == b"TEXT"}
    lost = sorted(fonts - set(fmap))
    fallback = max(set(fmap.values()), key=list(fmap.values()).count) if fmap else None
    if lost:
        log("%d font hash(es) have no Wii counterpart (%s): the most used Wii font is used for them" % (len(lost), ", ".join("%08X" % x for x in lost)))
    wii = stz.StzFile.parse(wii_template_buf)
    by_tag = {b.tag: b for b in wii.blocks}
    pcb = {tag: (size, size2, body, relos[i] if i < len(relos) else b"") for i, (tag, size, size2, body) in enumerate(blocks)}

    def put(tag, content_body, pc_relo):
        b = by_tag[tag]
        b.set_content(b.data[:16] + content_body)
        if pc_relo:
            b.reloc = pc2ps3stz.conv_relo(pc_relo)

    # OBJS: map the font hashes, then big endian
    objs = bytearray(pcb[b"OBJS"][2])
    n = struct.unpack_from("<I", objs, 8)[0]
    for k in range(n):
        h, tag, off, _z = struct.unpack_from("<I4sII", objs, 12 + 16 * k)
        if tag == b"TEXT":
            f = struct.unpack_from("<I", objs, off)[0]
            struct.pack_into("<I", objs, off, fmap.get(f, fallback if fallback is not None else f))
    be = bytearray(pc2ps3stz.conv_objs(bytes(objs)))
    for k in range(n):                      # TEXT word 10: only the first u16 is byte swapped on the Wii (the two flag bytes keep their order)
        h, tag, off, _z = struct.unpack_from("<I4sII", objs, 12 + 16 * k)
        if tag == b"TEXT":
            be[off + 42:off + 44] = objs[off + 42:off + 44]
    put("OBJS", bytes(be), pcb[b"OBJS"][3])
    put("KFRM", pc2ps3stz.conv_kfrm(pcb[b"KFRM"][2]), pcb[b"KFRM"][3])
    scne = bytearray(pc2ps3stz.conv_scne(pcb[b"SCNE"][2]))
    for k in range(struct.unpack_from(">I", scne, 0)[0]):
        o = 4 + 24 * k
        w, h = struct.unpack_from(">ff", scne, o + 16)
        if abs(w - 1280.0) < 1 and abs(h - 720.0) < 1:
            struct.pack_into(">ff", scne, o + 16, WII_W, WII_H)
    put("SCNE", bytes(scne), pcb[b"SCNE"][3])
    if b"TEXT" in pcb and "TEXT" in by_tag:
        put("TEXT", pc2ps3stz.conv_text(pcb[b"TEXT"][2]), pcb[b"TEXT"][3])
    # PTEX: the sprites the objects use (all of them, the atlas sprites are cheap at this size)
    tpt = stz.PtexBlock(by_tag["PTEX"])
    tex = {e.hash: e for e in tpt.entries}
    sprites = []
    for h in sorted(a.sprites):
        e = tex.get(h)                       # a texture the Wii file already has keeps its size and format
        px = _sprite_rgba(a, h, (e.w, e.h) if e is not None else None)
        if px is not None:
            sprites.append((h, px, e.fmt if e is not None and e.fmt in (0, 1, 2, 3) else 2))
    # the template's own textures that the PC file has no sprite for (the Wii font glyph sheets ...) stay
    have = {h for h, _, _ in sprites}
    keep = []
    for e in tpt.entries:
        if e.hash not in have:
            keep.append((e.hash, e.fmt, e.w, e.h, e.pw, e.ph, bytes(e.pixels), e.size))
    log("%d Wii textures of the template kept (fonts etc.)" % len(keep))
    body, offs = build_ptex(sprites, by_tag["PTEX"], keep, {h: e.size for h, e in tex.items()})
    b = by_tag["PTEX"]
    b.set_content(b.data[:16] + body)
    b.reloc = pc2ps3stz.build_relo(b"PTEX", offs)
    log("%d sprites -> Wii textures, %d text objects, %d keyframe entries" % (len(sprites), sum(1 for x in a.nodes.values() if x.tag == b"TEXT"), len(a.kfrm_dir)))
    wii.mark_dirty()
    return wii.build()
