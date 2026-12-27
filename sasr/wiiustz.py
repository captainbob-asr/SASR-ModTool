"""Wii U .stz support (Sonic & All-Stars Racing Transformed, Wii U).

Same Sumo container as the other consoles (6 zlib slots, big-endian blocks).  The PTEX block lists the sprites and
three GX2 surface descriptors; the pixel data lives in slot 5 as Wii U GX2 *tiled* surfaces (de/swizzled here with
the vendored addrlib, GPL-3.0, from aboood40091/GTX-Extractor).
"""
import os
import re
import struct

import numpy as np
from PIL import Image

from . import sp3, ps3stz
from . import addrlib_gx2 as A

TEX_SLOT = 5
FMT_NAMES = {0x1A: "RGBA8", 0x31: "BC1/DXT1", 0x32: "BC2/DXT3", 0x33: "BC3/DXT5"}


class WiiUStzError(Exception):
    pass


class Tex:
    pass


def _ptex_block(f):
    for b in f.blocks:
        if b.tag == "PTEX":
            return b
    raise WiiUStzError("no PTEX block")


def parse_ptex(d, texsize=None):
    ns, nt = struct.unpack(">II", d[0x10:0x18])
    sprites, o = [], 0x18
    for _ in range(ns):
        ref, h = struct.unpack(">II", d[o:o + 8])
        sprites.append((ref, h, struct.unpack(">8f", d[o + 8:o + 40])))
        o += 40
    base = 0x18 + 40 * ns
    texs = []
    for k in range(nt):
        dp, doff = struct.unpack(">II", d[base + 4 + 8 * k:base + 12 + 8 * k])
        p = dp + 0x10
        t = Tex()
        t.index, t.desc, t.off = k, p, doff
        # Sumo stores most GX2Surface fields little-endian; width, height and format are big-endian.
        t.dim = struct.unpack("<I", d[p:p + 4])[0]
        t.w, t.h = struct.unpack(">II", d[p + 4:p + 12])
        t.mips = struct.unpack("<I", d[p + 0x10:p + 0x14])[0]
        t.fmt = struct.unpack(">I", d[p + 0x14:p + 0x18])[0]
        t.aa = struct.unpack("<I", d[p + 0x18:p + 0x1C])[0]
        t.use = struct.unpack("<I", d[p + 0x1C:p + 0x20])[0]
        t.size = struct.unpack("<I", d[p + 0x20:p + 0x24])[0]
        t.tile = struct.unpack("<I", d[p + 0x30:p + 0x34])[0]
        t.swizzle = struct.unpack("<I", d[p + 0x34:p + 0x38])[0]
        if t.fmt not in FMT_NAMES or not (1 <= t.w <= 8192 and 1 <= t.h <= 8192) or t.tile > 16:
            raise WiiUStzError("texture %d: not a Wii U GX2 surface" % k)
        if texsize is not None and t.off + t.size > texsize:
            raise WiiUStzError("texture %d lies outside the data slot" % k)
        texs.append(t)
    return sprites, texs, base


def is_wiiu(f):
    if not f.blocks_ok or not f.slot_raw[TEX_SLOT]:
        return False
    try:
        parse_ptex(_ptex_block(f).data, len(f.slot_raw[TEX_SLOT]))
        return True
    except Exception:
        return False


def _info(t):
    return A.getSurfaceInfo(t.fmt, t.w, t.h, 1, t.dim, t.tile, t.aa, 0)


def decode(f, t):
    so = _info(t)
    data = f.slot_raw[TEX_SLOT][t.off:t.off + t.size]
    lin = A.deswizzle(t.w, t.h, 1, t.fmt, t.aa, t.use, t.tile, t.swizzle, so.pitch, so.bpp, 0, 0, data)
    if t.fmt == 0x1A:
        return np.frombuffer(lin, np.uint8).reshape(t.h, t.w, 4).copy()
    bpb = 8 if t.fmt == 0x31 else 16
    kind = {0x31: sp3.x360.FMT_DXT1, 0x32: sp3.x360.FMT_DXT3, 0x33: sp3.x360.FMT_DXT5}[t.fmt]
    bw, bh = (t.w + 3) // 4, (t.h + 3) // 4
    blocks = np.frombuffer(lin[:bw * bh * bpb], np.uint8).reshape(bh, bw, bpb)
    return sp3.x360.decode_dxt(blocks, kind)[:t.h, :t.w]


def encode(t, rgba):
    h, w = rgba.shape[:2]
    if (w, h) != (t.w, t.h):
        raise WiiUStzError("texture %d must stay %dx%d (got %dx%d)" % (t.index, t.w, t.h, w, h))
    if t.fmt == 0x1A:
        lin = np.ascontiguousarray(rgba).tobytes()
    else:
        lin = ps3stz.encode_dxt(rgba, {0x31: 0x86, 0x32: 0x87, 0x33: 0x88}[t.fmt])
    so = _info(t)
    tiled = A.swizzle(t.w, t.h, 1, t.fmt, t.aa, t.use, t.tile, t.swizzle, so.pitch, so.bpp, 0, 0,
                      lin + b"\0" * (so.surfSize - len(lin)) if so.surfSize > len(lin) else lin)
    return tiled[:t.size].ljust(t.size, b"\0")


def info_lines(f):
    sprites, texs, _ = parse_ptex(_ptex_block(f).data, len(f.slot_raw[TEX_SLOT]))
    out = ["Wii U .stz: %d textures, %d sprites" % (len(texs), len(sprites))]
    for t in texs:
        out.append("  tex %d  %dx%d  %s  tile mode %d  mips %d  @0x%X (%d bytes)" % (
            t.index, t.w, t.h, FMT_NAMES[t.fmt], t.tile, t.mips, t.off, t.size))
    for i, b in enumerate(f.blocks):
        out.append("  block %d  %s  %d bytes" % (i, b.tag, len(b.data)))
    return out


# ------------------------------------------------------------------ strings
def _esc(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r").replace("\t", "\\t")


def _unesc(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            n = s[i + 1]
            out.append({"n": "\n", "r": "\r", "t": "\t", "\\": "\\"}.get(n, "\\" + n))
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _wiiu_text_class():
    from .stz import TextBlock

    class WiiUText(TextBlock):
        # Wii U TEXT: header word 0x20 gives the start of the (hash, string offset) pairs, relative to 0x10
        def __init__(self, block, encoding="utf-8"):
            self.ENTRY0 = struct.unpack(">I", block.data[0x20:0x24])[0] + 0x10
            super().__init__(block, encoding)

    return WiiUText


def _text_blocks(f, encoding="utf-8"):
    cls = _wiiu_text_class()
    return [(i, cls(b, encoding)) for i, b in enumerate(f.blocks) if b.tag == "TEXT"]


def export_strings(f):
    lines = ["# index<TAB>hash<TAB>text   (\\n = line break).  Edit the text only; keep index and hash."]
    for _, tb in _text_blocks(f):
        for k in range(tb.count):
            lines.append("%d\t%08X\t%s" % (k, tb.hashes[k], _esc(tb.strings[k])))
    return "\n".join(lines) + "\n"


def import_strings(f, path):
    tbs = _text_blocks(f)
    if not tbs:
        return 0
    tb = tbs[0][1]
    changed = 0
    with open(path, encoding="utf-8", errors="surrogateescape", newline="") as fh:
        for line in fh.read().split("\n"):
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r").split("\t", 2)
            if len(parts) < 3:
                continue
            k = int(parts[0])
            if k >= tb.count or int(parts[1], 16) != tb.hashes[k]:
                continue
            s = _unesc(parts[2])
            if s != tb.strings[k]:
                tb.strings[k] = s
                changed += 1
    if changed:
        tb.rebuild()
        f.mark_dirty()
    return changed


# ------------------------------------------------------------------ extract / import
def extract(f, outdir, sprites_too=True, log=None):
    log = log or (lambda s: None)
    sprites, texs, base = parse_ptex(_ptex_block(f).data, len(f.slot_raw[TEX_SLOT]))
    os.makedirs(os.path.join(outdir, "textures"), exist_ok=True)
    imgs = {}
    for t in texs:
        log("decoding texture %d (%dx%d %s)" % (t.index, t.w, t.h, FMT_NAMES[t.fmt]))
        imgs[t.index] = decode(f, t)
        Image.fromarray(imgs[t.index], "RGBA").save(os.path.join(outdir, "textures", "tex%03d.png" % t.index))
    ref2tex = {(base + 4 + 8 * t.index) - 0x10: t.index for t in texs}
    lines = ["# sprite hash, atlas index, x0 y0 x1 y1 (pixels)"]
    n = 0
    for i, (ref, h, pts) in enumerate(sprites):
        ti = ref2tex.get(ref)
        xs, ys = pts[0::2], pts[1::2]
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        lines.append("%08X\t%s\t%g %g %g %g" % (h, ti, x0, y0, x1, y1))
        if sprites_too and ti is not None and x1 > x0 and y1 > y0:
            im = imgs[ti]
            cx0, cy0 = max(0, int(round(x0))), max(0, int(round(y0)))
            cx1, cy1 = min(im.shape[1], int(round(x1)) + 1), min(im.shape[0], int(round(y1)) + 1)
            if cx1 > cx0 and cy1 > cy0:
                os.makedirs(os.path.join(outdir, "sprites"), exist_ok=True)
                Image.fromarray(np.ascontiguousarray(im[cy0:cy1, cx0:cx1]), "RGBA").save(
                    os.path.join(outdir, "sprites", "%03d_%08X_tex%s.png" % (i, h, ti)))
                n += 1
    with open(os.path.join(outdir, "sprites.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    tbs = _text_blocks(f)
    if tbs:
        from . import ops
        with open(os.path.join(outdir, "strings.txt"), "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
            fh.write(ops.dump_strings([t for _, t in tbs]))
    bdir = os.path.join(outdir, "blocks")
    os.makedirs(bdir, exist_ok=True)
    for i, b in enumerate(f.blocks):
        with open(os.path.join(bdir, "%02d_%s.bin" % (i, b.tag)), "wb") as fh:
            fh.write(b.data)
        if b.reloc:
            with open(os.path.join(bdir, "%02d_%s.reloc" % (i, b.tag)), "wb") as fh:
                fh.write(b.reloc)
    return len(texs), n


def import_textures(f, folder, log=None):
    log = log or (lambda s: None)
    sprites, texs, _ = parse_ptex(_ptex_block(f).data, len(f.slot_raw[TEX_SLOT]))
    raw = bytearray(f.slot_raw[TEX_SLOT])
    done = 0
    for name in sorted(os.listdir(folder)):
        m = re.match(r"^tex(\d+)\.png$", name, re.I)
        if not m:
            continue
        k = int(m.group(1))
        if k >= len(texs):
            log("no texture %d" % k)
            continue
        t = texs[k]
        img = np.array(Image.open(os.path.join(folder, name)).convert("RGBA"))
        if img.shape[:2] == (t.h, t.w) and np.array_equal(img, decode(f, t)):
            continue
        log("encoding texture %d" % k)
        raw[t.off:t.off + t.size] = encode(t, img)
        done += 1
    if done:
        f.slot_raw[TEX_SLOT] = bytes(raw)
        f.slot_dirty[TEX_SLOT] = True
    return done


def import_blocks(f, folder):
    """Replace whole blocks from NN_TAG.bin files (only files that differ from the current block)."""
    done = 0
    for name in sorted(os.listdir(folder)):
        m = re.match(r"^(\d+)_([A-Z0-9]{4})\.bin$", name)
        if not m:
            continue
        i = int(m.group(1))
        if i >= len(f.blocks) or f.blocks[i].tag != m.group(2):
            continue
        data = open(os.path.join(folder, name), "rb").read()
        if data != f.blocks[i].data:
            f.blocks[i].set_content(data)
            done += 1
    if done:
        f.mark_dirty()
    return done
