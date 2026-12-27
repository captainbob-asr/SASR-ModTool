"""Character-bio .stz template builder (PC and Wii).

Reads the donor character-bio files (Sonic, Tails, Amy, ... in English), takes the white capital letters / symbols from the
characters the modder listed, and writes a template whose three fonts (label, value, name) contain a complete character set
(A-Z, a-z, 0-9, punctuation), plus placeholder text and a placeholder portrait.
"""
import glob
import os
import struct
from collections import Counter

import numpy as np
from PIL import Image, ImageDraw

from . import pcstz, stz

NAMES = ["aiai", "amy", "bdjoe", "beat", "hotd", "knuckles", "shadow", "sonic", "tails", "ulala"]
PRIORITY = ["sonic", "tails", "amy", "shadow", "aiai", "beat", "hotd", "knuckles", "bdjoe", "ulala"]
USER = {}


def _u(name, chars):
    for c in chars:
        USER.setdefault(ord(c), name)


_u("sonic", 'ACDEGHILNORSTUV,-16789()“”')
_u("tails", 'FMPX&"')
_u("amy", "B3")
_u("shadow", "W02")
_u("aiai", "Z:!")
_u("beat", "J")
_u("hotd", "X")
_u("knuckles", "4’/")
_u("ulala", "5")
_u("bdjoe", "?'")

PLACEHOLDER = {
    "RUNNING, ADVENTURE AND CHILI DOGS": "LIKES GO HERE",
    "SONIC THE HEDGEHOG (1991)": "FIRST GAME (YEAR)",
    "SUPERSONIC RUNNING SPEED": "SKILL GOES HERE",
    "SUPER SONIC": "ALL-STAR MOVE NAME",
    "SONIC": "NAME",
    "SONIC THE HEDGEHOG": "FULL NAME",
    "SPEED STAR": "VEHICLE NAME",
    "HEDGEHOG": "SPECIES",
}
ALPHABET = ("ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz 0123456789 "
            "“QUOTES” (BRACKETS) COMMA, DASH- AMP& COLON: !? ’ ' /")
BIO = ("Write the character biography here. " + ALPHABET + "\n\nSecond paragraph of the biography.")


# ---------------------------------------------------------------- font records
def _font_records(body, be=False):
    e = ">" if be else "<"
    nf = struct.unpack(e + "I", body[8:12])[0]
    out = []
    for k in range(nf):
        h, c1, c2, a1, a2, z, sz, sx, sy = struct.unpack(e + "IHHIIIIff", body[12 + 32 * k:44 + 32 * k])
        gl = []
        for i in range(c1):
            t = body[a1 + 24 * i:a1 + 24 * i + 24]
            sp = struct.unpack(e + "I", t[:4])[0]
            v = struct.unpack(e + "10h", t[4:24])
            gl.append((sp,) + v)
        pr = [struct.unpack(e + "Ii", body[a2 + 8 * i:a2 + 8 * i + 8]) for i in range(c2)]
        out.append(dict(hash=h, size=sz, glyphs=gl, pairs=pr, sx=sx, sy=sy))
    return out


def _pack_fonts(fonts, hdr_extra, be=False):
    """fonts: [dict(hash,size,sx,sy,glyphs=[(sprite,code,x,y,w,h,xo,adv,yo,one,z)], pairs=[(key,val)])] -> FONT body bytes."""
    e = ">" if be else "<"
    n = len(fonts)
    head = bytearray(struct.pack(e + "II", 0, 0) + struct.pack(e + "I", n))
    pos = 12 + 32 * n
    blobs = []
    for fo in fonts:
        pos = (pos + 15) // 16 * 16
        g = b"".join(struct.pack(e + "I10h", *t) for t in fo["glyphs"])
        a1 = pos
        pos += len(g)
        pos = (pos + 15) // 16 * 16
        a2 = pos
        p = b"".join(struct.pack(e + "Ii", *t) for t in fo["pairs"])
        pos += len(p)
        head += struct.pack(e + "IHHIIIIff", fo["hash"], len(fo["glyphs"]), len(fo["pairs"]), a1, a2, 0, fo["size"], fo["sx"], fo["sy"])
        blobs.append((a1, g, a2, p))
    out = bytearray(head)
    for a1, g, a2, p in blobs:
        out += b"\0" * (a1 - len(out)) + g
        out += b"\0" * (a2 - len(out)) + p
    return bytes(out)


# ---------------------------------------------------------------- donor loading
def _find(folder, name, wii):
    pat = "[Cc]haracter[Bb]io_%s_EN.stz" % name
    for root in (folder, os.path.join(folder, "Wii" if wii else "PC")):
        for p in glob.glob(os.path.join(root, pat)):
            return p
    for p in glob.glob(os.path.join(folder, "**", pat), recursive=True):
        return p
    return None


def load_pc_donors(folder):
    lib = {}
    base = None
    for n in NAMES:
        p = _find(folder, n, False)
        if not p:
            continue
        f = pcstz.PcStz.parse_container(open(p, "rb").read())
        sprites, blobs = f.atlases()
        imgs = [f.decode_dds(b) for b in blobs]
        spr = {h: (uv, i) for h, uv, i in sprites}
        fonts = _font_records(f.block(b"FONT")[3])
        res = {}
        for fo in fonts:
            g = {}
            for (sp, code, x, y, w, h, xo, adv, yo, one, z) in fo["glyphs"]:
                uv, ai = spr[sp]
                im = imgs[ai]
                H, W = im.shape[:2]
                x0, y0, _, _ = pcstz.sprite_rect(uv, W, H)
                x0, y0 = int(round(x0)), int(round(y0))
                g[code] = dict(img=im[y0 + y:y0 + y + h, x0 + x:x0 + x + w].copy(), xo=xo, adv=adv, yo=yo, w=w, h=h, one=one, z=z)
            res[fo["size"]] = dict(hash=fo["hash"], glyphs=g, pairs=fo["pairs"], sx=fo["sx"], sy=fo["sy"], sprite=fo["glyphs"][0][0])
        lib[n] = res
        if n == "sonic":
            base = f
    return lib, base


def load_wii_donors(folder):
    lib = {}
    base = None
    for n in NAMES:
        p = _find(folder, n, True)
        if not p:
            continue
        f = stz.StzFile.parse(open(p, "rb").read())
        pt = stz.PtexBlock([b for b in f.blocks if b.tag == "PTEX"][0])
        idx = {e.hash: i for i, e in enumerate(pt.entries)}
        imgs = {h: pt.decode(i) for h, i in idx.items()}
        fb = [b for b in f.blocks if b.tag == "FONT"][0]
        fonts = _font_records(bytes(fb.data)[16:], be=True)
        res = {}
        for fo in fonts:
            g = {}
            for (sp, code, x, y, w, h, xo, adv, yo, one, z) in fo["glyphs"]:
                im = imgs[sp]
                g[code] = dict(img=im[y:y + h, x:x + w].copy(), xo=xo, adv=adv, yo=yo, w=w, h=h, one=one, z=z)
            res[fo["size"]] = dict(hash=fo["hash"], glyphs=g, pairs=fo["pairs"], sx=fo["sx"], sy=fo["sy"], sprite=fo["glyphs"][0][0])
        lib[n] = res
        if n == "sonic":
            base = f
    return lib, base


# ---------------------------------------------------------------- glyph set
def make_q(o):
    """Q = the O glyph plus a tail at the lower right (same fill / outline colours)."""
    from scipy.ndimage import binary_dilation
    img = o["img"]
    h, w = img.shape[:2]
    a = img[..., 3] > 128
    rgb = img[..., :3].astype(int)
    lum = rgb.sum(2)
    bright = a & (lum >= np.percentile(lum[a], 50))
    fill = np.median(rgb[bright], axis=0)
    outl = np.median(rgb[a & (lum <= np.percentile(lum[a], 10))], axis=0)
    ex = max(3, h // 7)
    W2, H2 = w + 2, h + ex
    big = np.zeros((H2, W2, 4), np.uint8)
    big[:h, 1:1 + w] = img
    x0, y0 = 1 + w * 0.55, h * 0.62
    x1, y1 = 1 + w * 0.93, H2 - 2
    t = max(3.0, w * 0.24)
    m = Image.new("L", (W2, H2), 0)
    ImageDraw.Draw(m).polygon([(x0, y0), (x0 + t, y0), (x1 + t * 0.35, y1), (x1 - t * 0.65, y1)], fill=255)
    tail = np.array(m) > 128
    ring = binary_dilation(tail, iterations=1) & ~tail
    full = np.zeros((H2, W2), bool)
    full[:h, 1:1 + w] = a
    out = big.copy()
    out[ring & ~full] = (*[int(v) for v in outl], 255)
    out[tail] = (*[int(v) for v in fill], 255)
    return dict(img=out, xo=o["xo"] - 1, adv=o["adv"], yo=o["yo"], w=W2, h=H2, one=o.get("one", 1), z=o.get("z", 0))


def build_styles(lib):
    sizes = sorted(set().union(*[set(lib[n]) for n in lib]))
    res = {}
    for size in sizes:
        have = [n for n in PRIORITY if n in lib and size in lib[n]]
        codes = set().union(*[set(lib[n][size]["glyphs"]) for n in have])
        glyphs, src = {}, {}
        for c in sorted(codes):
            order = ([USER[c]] if c in USER and USER[c] in have and c in lib[USER[c]][size]["glyphs"] else []) + \
                    [n for n in have if c in lib[n][size]["glyphs"]]
            glyphs[c] = lib[order[0]][size]["glyphs"][c]
            src[c] = order[0]
        if ord("Q") not in glyphs and ord("O") in glyphs:
            glyphs[ord("Q")] = make_q(glyphs[ord("O")])
            src[ord("Q")] = "made from O"
        votes = {}
        for n in have:
            for k, v in lib[n][size]["pairs"]:
                votes.setdefault(k, Counter())[v] += 1
        pairs = {k: c.most_common(1)[0][0] for k, c in votes.items()
                 if (k >> 16) in glyphs and (k & 0xFFFF) in glyphs}
        ref = lib[have[0]][size]
        res[size] = dict(glyphs=glyphs, pairs=pairs, src=src, sx=ref["sx"], sy=ref["sy"], hash=ref["hash"], sprite=ref["sprite"])
    return res


def pack_strip(glyphs, width, gap=4):
    """Shelf-pack glyph images into a strip `width` wide; every cell starts on a multiple of 4. Returns (rgba, {code: (x, y)})."""
    order = sorted(glyphs, key=lambda c: (-glyphs[c]["h"], c))
    pos = {}
    x = y = rowh = 0
    for c in order:
        g = glyphs[c]
        w, h = g["w"], g["h"]
        if w == 0 or h == 0:
            pos[c] = (0, 0)
            continue
        if x + w > width:
            x = 0
            y += (rowh + gap + 3) // 4 * 4
            rowh = 0
        pos[c] = (x, y)
        x += (w + gap + 3) // 4 * 4
        rowh = max(rowh, h)
    H = (y + rowh + 3) // 4 * 4
    out = np.zeros((max(H, 4), width, 4), np.uint8)
    for c, (px, py) in pos.items():
        g = glyphs[c]
        if g["w"] and g["h"]:
            out[py:py + g["h"], px:px + g["w"]] = g["img"]
    return out, pos


def _fonts_from_styles(styles, layout, be=False):
    """layout: {size: (sprite hash, {code: (x, y)})}"""
    fonts = []
    for size, st in sorted(styles.items(), key=lambda kv: kv[1]["hash"] if be else kv[0]):
        sp, pos = layout[size]
        gl = []
        for c in sorted(st["glyphs"], key=lambda c: (c != -1, c)) if False else sorted(st["glyphs"]):
            g = st["glyphs"][c]
            x, y = pos[c]
            gl.append((sp, c, x, y, g["w"], g["h"], g["xo"], g["adv"], g["yo"], g.get("one", 1 if g["w"] else 0), g.get("z", 0)))
        fonts.append(dict(hash=st["hash"], size=size, sx=st["sx"], sy=st["sy"], glyphs=gl,
                          pairs=sorted(st["pairs"].items(), key=lambda kv: kv[0])))
    return fonts


def placeholder_portrait(w, h, label="PORTRAIT"):
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    s = w / 322.0
    body = (150, 160, 185, 255)
    d.ellipse([w * .30, h * .12, w * .70, h * .12 + w * .40], fill=body)
    d.rounded_rectangle([w * .22, h * .12 + w * .38, w * .78, h * .80], radius=int(30 * s), fill=body)
    from scipy.ndimage import binary_dilation
    a = np.array(im)
    m = a[..., 3] > 0
    ring = binary_dilation(m, iterations=max(3, int(5 * s))) & ~m
    a[ring] = (255, 255, 255, 255)
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    d.text((w * .5, h * .46), label + "\n%dx%d" % (w, h), fill=(40, 50, 80, 255), anchor="mm", align="center")
    return np.array(im)


def _replace_strings(tb):
    for i, s in enumerate(tb.strings):
        if s in PLACEHOLDER:
            tb.strings[i] = PLACEHOLDER[s]
        elif len(s) > 120:
            tb.strings[i] = BIO


# ---------------------------------------------------------------- PC
def build_pc(folder, out_path, log=print):
    lib, base = load_pc_donors(folder)
    if base is None:
        raise ValueError("characterbio_sonic_EN.stz (PC) not found in %s" % folder)
    styles = build_styles(lib)
    f = base
    sprites, blobs = f.atlases()
    big = max(range(len(blobs)), key=lambda i: f.decode_dds(blobs[i]).shape[0] * f.decode_dds(blobs[i]).shape[1])
    atlas = f.decode_dds(blobs[big]).copy()
    H, W = atlas.shape[:2]
    fontsp = {st["sprite"] for st in styles.values()}
    # clear the old font strips (every sprite used by the fonts), then pack the complete sets below the card art
    spmap = {h: (uv, i) for h, uv, i in sprites}
    top = 0
    for h, (uv, i) in spmap.items():
        if h not in fontsp and i == big:
            top = max(top, int(np.ceil(max(uv[1::2]) * H)))
    top = (top + 3) // 4 * 4
    # the strips sit below the big card; the small fonts sit under the card too
    y0 = max(top, (int(min(min(spmap[h][0][1::2]) for h in fontsp) * H)) // 4 * 4)
    atlas[y0:, :] = 0
    y = y0
    layout, newsp = {}, []
    for size, st in sorted(styles.items()):
        strip, pos = pack_strip(st["glyphs"], W)
        if y + strip.shape[0] > H:
            raise ValueError("glyphs do not fit the atlas")
        atlas[y:y + strip.shape[0]] = strip
        used_w = max(pos[c][0] + st["glyphs"][c]["w"] for c in pos)
        used_w = (used_w + 3) // 4 * 4
        uv = (0.0, y / H, used_w / W, y / H, used_w / W, (y + strip.shape[0]) / H, 0.0, (y + strip.shape[0]) / H)
        newsp.append((st["sprite"], uv, big))
        layout[size] = (st["sprite"], pos)
        log("  font %2d: %d glyphs, strip %dx%d at y=%d" % (size, len(st["glyphs"]), used_w, strip.shape[0], y))
        y += (strip.shape[0] + 7) // 8 * 8
    f.replace_atlas(big, atlas)
    f.merge_sprites(newsp, retarget=True)
    fonts = _fonts_from_styles(styles, layout)
    fb = f.block(b"FONT")
    content = _pack_fonts(fonts, None)
    n = len(content)
    size = (n + 16 + 63) // 64 * 64
    fb[1], fb[2] = size, n
    fb[3] = content + b"\0" * (size - 16 - n)
    # portrait (the sprite that is neither a font strip nor the card)
    sprites, blobs = f.atlases()
    for h, uv, i in sprites:
        if h in fontsp:
            continue
        im = f.decode_dds(blobs[i])
        Hh, Ww = im.shape[:2]
        if i != big and i != None:
            x0, y0_, x1, y1 = pcstz.sprite_rect(uv, Ww, Hh)
            x0, y0_, x1, y1 = int(round(x0)), int(round(y0_)), int(round(x1)), int(round(y1))
            im = im.copy()
            im[:] = 0
            ph = placeholder_portrait(x1 - x0, y1 - y0_)
            im[y0_:y1, x0:x1] = ph
            f.replace_atlas(i, im)
    n_txt = 0
    for entry, tb in f.text_blocks():
        _replace_strings(tb)
        tb.rebuild()
        f.commit_text(entry, tb)
        n_txt += 1
    open(out_path, "wb").write(f.build())
    log("wrote %s" % out_path)
    return styles


# ---------------------------------------------------------------- Wii
def build_wii(folder, out_path, log=print):
    lib, base = load_wii_donors(folder)
    if base is None:
        raise ValueError("Characterbio_sonic_EN.stz (Wii) not found in %s" % folder)
    styles = build_styles(lib)
    f = base
    pblk = [b for b in f.blocks if b.tag == "PTEX"][0]
    pt = stz.PtexBlock(pblk)
    idx = {e.hash: i for i, e in enumerate(pt.entries)}
    layout = {}
    fontsp = set()
    for size, st in sorted(styles.items()):
        strip, pos = pack_strip(st["glyphs"], 1024)
        used_w = (max(pos[c][0] + st["glyphs"][c]["w"] for c in pos) + 3) // 4 * 4
        strip = strip[:, :max(used_w, 8)]
        pt.replace(idx[st["sprite"]], strip)
        layout[size] = (st["sprite"], pos)
        fontsp.add(st["sprite"])
        log("  font %2d: %d glyphs, texture %dx%d" % (size, len(st["glyphs"]), strip.shape[1], strip.shape[0]))
    # placeholder portrait: the tall sprite (not a font strip, not the wide card)
    cand = [i for i, e in enumerate(pt.entries) if e.hash not in fontsp and e.h > e.w]
    for i in cand:
        e = pt.entries[i]
        pt.replace(i, placeholder_portrait(e.w, e.h))
    pt.rebuild()
    fonts = _fonts_from_styles(styles, layout, be=True)
    fb = [b for b in f.blocks if b.tag == "FONT"][0]
    content = _pack_fonts(fonts, None, be=True)
    fb.set_content(bytes(fb.data[:16]) + content)
    for b in f.blocks:
        if b.tag == "TEXT":
            tb = stz.TextBlock(b)
            _replace_strings(tb)
            tb.rebuild()
    f.mark_dirty()
    out = f.build()
    open(out_path, "wb").write(out)
    log("wrote %s" % out_path)
    return styles
