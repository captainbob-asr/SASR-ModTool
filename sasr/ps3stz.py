"""PS3 .stz support: texture atlases (RSX/GCM descriptors) + sprite rectangles, extract and re-import."""
import os
import re
import struct

import numpy as np
from PIL import Image

from . import sp3, gx

DATA_SLOT, RELO_SLOT, TEX_SLOT = 3, 4, 5


class Ps3StzError(Exception):
    pass


def is_ps3(f):
    """True when the .stz looks like a PS3 one (PTEX block with a GCM descriptor table + texture slot 5)."""
    if not f.blocks_ok or not f.slot_raw[TEX_SLOT]:
        return False
    for b in f.blocks:
        if b.tag == "PTEX" and b.data[0xC:0x10] == b"\x44\x33\x22\x11":
            try:
                parse_ptex(b.data, len(f.slot_raw[TEX_SLOT]))
                return True
            except Exception:
                return False
    return False


class Tex:
    pass


def parse_ptex(d, texsize=None):
    ns, nt = struct.unpack(">II", d[0x10:0x18])
    sprites = []
    o = 0x18
    for _ in range(ns):
        ref, h = struct.unpack(">II", d[o:o + 8])
        pts = struct.unpack(">8f", d[o + 8:o + 40])
        sprites.append((ref, h, pts))
        o += 40
    # sprite refs (relative to 0x10) point at a (descriptor ptr, data offset) pair of the table after the sprites
    texs = []
    base = 0x18 + 40 * ns
    for k in range(nt):
        dp, doff = struct.unpack(">II", d[base + 4 + 8 * k:base + 12 + 8 * k])
        p = dp + 0x10
        fmt, remap, wh, dep, pitch, _x = struct.unpack(">6I", d[p:p + 24])
        t = Tex()
        t.index, t.desc, t.off = k, p, doff
        t.fmt = fmt >> 24
        t.mips = (fmt >> 16) & 0xFF
        t.remap = remap
        t.w, t.h = wh >> 16, wh & 0xFFFF
        t.pitch = pitch
        t.size = tex_size(t.fmt, t.w, t.h)
        if texsize is not None and t.off + t.size > texsize:
            raise Ps3StzError("texture %d outside the data slot" % k)
        texs.append(t)
    return sprites, texs, base


def tex_size(fmt, w, h):
    b = fmt & 0x9F
    if b == 0x86:
        return max(1, w // 4) * max(1, h // 4) * 8
    if b in (0x87, 0x88):
        return max(1, w // 4) * max(1, h // 4) * 16
    if b == 0x85:
        return w * h * 4
    raise Ps3StzError("unsupported texture format 0x%02X" % fmt)


def _ptex(f):
    for b in f.blocks:
        if b.tag == "PTEX" and b.data[0xC:0x10] == b"\x44\x33\x22\x11":
            return b
    raise Ps3StzError("no PS3 PTEX block")


def decode(f, t):
    return sp3._decode_level(f.slot_raw[TEX_SLOT][t.off:t.off + t.size], t.fmt, t.w, t.h)


# ------------------------------------------------------------------ DXT encoders (little-endian, as the RSX stores them)
def _blocks(rgba):
    h, w = rgba.shape[:2]
    return rgba.reshape(h // 4, 4, w // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4).astype(np.int32)


def _color_blocks(t):
    nb = t.shape[0]
    rgb = t[..., :3]
    mask = np.ones(t.shape[:2], bool)
    p0, p1 = gx._pca_endpoints(rgb, mask)
    lo, hi = rgb.min(1), rgb.max(1)
    best = None
    for a, b in ((p0, p1), (hi, lo)):
        e0 = gx._to565(np.rint(a).astype(np.int32))
        e1 = gx._to565(np.rint(b).astype(np.int32))
        e0, e1 = np.maximum(e0, e1), np.minimum(e0, e1)
        same = e0 == e1
        # equal endpoints would switch to 3-colour mode; nudge them apart unless the block is flat
        e0 = np.where(same & (e0 < 0xFFFF), e0 + 1, e0)
        e1 = np.where(same & (e0 == 0xFFFF) & (e1 > 0), e1 - 1, e1)
        pal, _ = gx._palette(e0, e1)
        d = ((rgb[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)
        idx = d.argmin(-1)
        err = np.take_along_axis(d, idx[..., None], 2)[..., 0].sum(1)
        if best is None:
            best = (e0, e1, idx, err)
        else:
            m = err < best[3]
            best = (np.where(m, e0, best[0]), np.where(m, e1, best[1]), np.where(m[:, None], idx, best[2]), np.where(m, err, best[3]))
    e0, e1, idx, _ = best
    out = np.zeros((nb, 8), np.uint8)
    out[:, 0], out[:, 1] = e0 & 255, e0 >> 8
    out[:, 2], out[:, 3] = e1 & 255, e1 >> 8
    bits = np.zeros(nb, np.uint32)
    for i in range(16):
        bits |= idx[:, i].astype(np.uint32) << np.uint32(2 * i)
    out[:, 4:8] = bits.astype("<u4").view(np.uint8).reshape(nb, 4)
    return out


def encode_dxt(rgba, base):
    h, w = rgba.shape[:2]
    if w % 4 or h % 4:
        raise Ps3StzError("DXT textures need width/height multiples of 4")
    t = _blocks(rgba)
    col = _color_blocks(t)
    if base == 0x86:
        return col.tobytes()
    a = t[..., 3]
    if base == 0x87:
        n = ((a + 8) // 17).clip(0, 15).astype(np.uint8)
        al = (n[:, 0::2] | (n[:, 1::2] << 4)).astype(np.uint8)
    else:  # DXT5: 8 alpha levels between min and max
        a0 = a.max(1)
        a1 = a.min(1)
        pal = np.stack([a0, a1] + [((7 - i) * a0 + i * a1) // 7 for i in range(1, 7)], 1)
        idx = np.abs(a[:, :, None] - pal[:, None, :]).argmin(-1).astype(np.uint64)
        bits = np.zeros(a.shape[0], np.uint64)
        for i in range(16):
            bits |= idx[:, i] << np.uint64(3 * i)
        al = np.zeros((a.shape[0], 8), np.uint8)
        al[:, 0], al[:, 1] = a0, a1
        for i in range(6):
            al[:, 2 + i] = ((bits >> np.uint64(8 * i)) & np.uint64(255)).astype(np.uint8)
    return np.concatenate([al, col], 1).tobytes()


def encode(t, rgba):
    h, w = rgba.shape[:2]
    if (w, h) != (t.w, t.h):
        raise Ps3StzError("texture %d must stay %dx%d (got %dx%d)" % (t.index, t.w, t.h, w, h))
    b = t.fmt & 0x9F
    if b == 0x85:
        px = np.ascontiguousarray(rgba[:, :, [3, 0, 1, 2]]).reshape(-1, 4)
        if not (t.fmt & 0x20):
            inv = np.argsort(sp3._morton(w, h).reshape(-1))
            px = px[inv]
        return px.tobytes()
    return encode_dxt(rgba, b)


# ------------------------------------------------------------------ extract / import
FMT_NAMES = {0x85: "ARGB8", 0x86: "DXT1", 0x87: "DXT3", 0x88: "DXT5"}


def info_lines(f):
    sprites, texs, _ = parse_ptex(_ptex(f).data, len(f.slot_raw[TEX_SLOT]))
    lines = ["%d textures, %d sprites" % (len(texs), len(sprites))]
    for t in texs:
        lines.append("  tex %3d  %4dx%-4d  %s%s  @0x%X" % (t.index, t.w, t.h, FMT_NAMES.get(t.fmt & 0x9F, "?"), " (linear)" if t.fmt & 0x20 else "", t.off))
    return lines


def extract(f, outdir, sprites_too=True, log=None):
    from . import ops
    d = _ptex(f).data
    sprites, texs, base = parse_ptex(d, len(f.slot_raw[TEX_SLOT]))
    os.makedirs(os.path.join(outdir, "textures"), exist_ok=True)
    imgs = {}
    for t in texs:
        img = decode(f, t)
        imgs[t.index] = img
        Image.fromarray(img, "RGBA").save(os.path.join(outdir, "textures", "tex%03d.png" % t.index))
    # sprite list: which atlas each sprite lives on + its pixel rectangle
    ref2tex = {}
    for t in texs:
        ref2tex[(base + 4 + 8 * t.index) - 0x10] = t.index
    lines = ["# sprite hash, atlas index, x0 y0 x1 y1 (pixels)"]
    sdir = os.path.join(outdir, "sprites")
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
                os.makedirs(sdir, exist_ok=True)
                Image.fromarray(np.ascontiguousarray(im[cy0:cy1, cx0:cx1]), "RGBA").save(os.path.join(sdir, "%03d_%08X_tex%s.png" % (i, h, ti)))
                n += 1
    with open(os.path.join(outdir, "sprites.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    # strings + raw blocks, same as the other platforms
    try:
        ptex, text = ops.open_stz_objects(f)
    except Exception:
        text = []
    if text:
        with open(os.path.join(outdir, "strings.txt"), "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
            fh.write(ops.dump_strings([t for _, t in text]))
    bdir = os.path.join(outdir, "blocks")
    os.makedirs(bdir, exist_ok=True)
    for i, b in enumerate(f.blocks):
        with open(os.path.join(bdir, "%02d_%s.bin" % (i, b.tag)), "wb") as fh:
            fh.write(b.data)
    return len(texs), n


def import_textures(f, folder, log=None):
    """Replace atlases from texNNN.png files in 'folder'. Unchanged images are skipped. Returns the count replaced."""
    sprites, texs, _ = parse_ptex(_ptex(f).data, len(f.slot_raw[TEX_SLOT]))
    raw = bytearray(f.slot_raw[TEX_SLOT])
    done = 0
    for name in sorted(os.listdir(folder)):
        m = re.match(r"^tex(\d+)\.png$", name, re.I)
        if not m:
            continue
        k = int(m.group(1))
        if k >= len(texs):
            if log:
                log("no texture %d" % k)
            continue
        t = texs[k]
        img = np.array(Image.open(os.path.join(folder, name)).convert("RGBA"))
        if img.shape[:2] == (t.h, t.w) and np.array_equal(img, decode(f, t)):
            continue
        raw[t.off:t.off + t.size] = encode(t, img)
        done += 1
    if done:
        f.slot_raw[TEX_SLOT] = bytes(raw)
        f.slot_dirty[TEX_SLOT] = True
    return done
