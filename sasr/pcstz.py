"""PC (little-endian) .stz files: unpack textures/strings/blocks and import edited ones back.

PC layout: 0x48 byte little-endian header, six zlib slots; slot 3 = tagged blocks (marker bytes 11 22 33 44),
slot 4 = their RELO tables.  The PTEX block holds the sprite table and every atlas as a complete DDS image
(A8R8G8B8, DXT1, DXT3 or DXT5).  Editing keeps every block byte-identical except the ones that were changed.
"""
import io
import os
import re
import struct
import zlib

import numpy as np
from PIL import Image

from . import ps3stz, stz, x360pc, pc2ps3stz

PC_MARKER = b"\x11\x22\x33\x44"


class PcStzError(Exception):
    pass


def is_pc(buf):
    if len(buf) < 0x48 + 16:
        return False
    try:
        w = struct.unpack("<18I", buf[:0x48])
        off, usize, csize = w[9:12]
        if not csize or off + csize > len(buf):
            return False
        head = zlib.decompressobj().decompress(buf[off:off + csize], 32)
        return head[12:16] == PC_MARKER and head[:4].isalpha()
    except Exception:
        return False


class PcStz:
    def __init__(self):
        self.blocks = []     # [tag(bytes), size, size2, body(bytes), relo(bytes or b"")]
        self.slot5 = b""

    @staticmethod
    def parse_container(buf):
        if not is_pc(buf):
            raise PcStzError("not a little-endian PC/Arcade .stz")
        blocks, relos = pc2ps3stz.read_pc(buf)
        f = PcStz()
        for i, (tag, size, size2, body) in enumerate(blocks):
            f.blocks.append([tag, size, size2, body, relos[i] if i < len(relos) else b""])
        return f

    @staticmethod
    def parse(buf):
        """PC/Arcade file, or (pixel data in slot 5) an Android/iOS file."""
        from . import iosstz
        if iosstz.is_ios(buf):
            return iosstz.IosStz.parse(buf)
        return PcStz.parse_container(buf)

    def decode_blob(self, blob):
        return self.decode_dds(blob)

    def blob_info(self, blob):
        h, w = struct.unpack("<II", blob[12:20])
        pf = struct.unpack("<I", blob[80:84])[0]
        return w, h, blob[84:88].decode("latin-1") if pf & 4 else "ARGB8"

    def block(self, tag):
        for b in self.blocks:
            if b[0] == tag:
                return b
        return None

    # ---------------------------------------------------------------- build
    def build(self):
        s3 = b"".join(t + struct.pack("<II", size, size2) + PC_MARKER + body for t, size, size2, body, _ in self.blocks)
        s4 = b"".join(b[4] for b in self.blocks)
        c3 = zlib.compress(s3, 9)
        c4 = zlib.compress(s4, 9) if s4 else b""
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

    # ---------------------------------------------------------------- textures
    def atlases(self):
        pt = self.block(b"PTEX")
        if not pt:
            return [], []
        return pc2ps3stz.parse_pc_ptex(pt[3])

    def _atlas_table(self):
        body = self.block(b"PTEX")[3]
        ns, na, tab = struct.unpack("<III", body[:12])
        return [struct.unpack("<II", body[tab + 8 * k:tab + 8 * k + 8]) for k in range(na)]

    @staticmethod
    def decode_dds(blob):
        return np.array(Image.open(io.BytesIO(blob)).convert("RGBA"))

    @staticmethod
    def encode_dds(blob, rgba):
        """Return a DDS blob with the same header as 'blob' but new pixels."""
        h, w = struct.unpack("<II", blob[12:20])
        if rgba.shape[:2] != (h, w):
            raise PcStzError("image must stay %dx%d (got %dx%d)" % (w, h, rgba.shape[1], rgba.shape[0]))
        pf = struct.unpack("<I", blob[80:84])[0]
        if pf & 4:
            base = {b"DXT1": 0x86, b"DXT3": 0x87, b"DXT5": 0x88}.get(blob[84:88])
            if base is None:
                raise PcStzError("unsupported DDS format %r" % blob[84:88])
            data = ps3stz.encode_dxt(rgba, base)
        else:
            data = np.ascontiguousarray(rgba[:, :, [2, 1, 0, 3]]).tobytes()
        if len(data) != len(blob) - 128:
            raise PcStzError("encoded size mismatch")
        return blob[:128] + data

    def replace_atlas(self, k, rgba):
        pt = self.block(b"PTEX")
        tab = self._atlas_table()
        pos, ln = tab[k]
        blob = pt[3][pos:pos + ln]
        new = self.encode_dds(blob, rgba)
        pt[3] = pt[3][:pos] + new + pt[3][pos + ln:]

    # ---------------------------------------------------------------- adding atlases / sprites
    def _ptex_rebuild(self, sprites, blobs):
        """Rewrite the PTEX block from a sprite list [(hash, uv8, atlas)] and DDS blobs (same layout the game's files use:
        header, sprites, (offset, size) table, blobs; relocation entries for the table pointers)."""
        e = self.block(b"PTEX")
        if e is None or getattr(self, "ios", False):
            raise PcStzError("only PC / Arcade .stz files have an atlas table that can be extended")
        ns, na = len(sprites), len(blobs)
        tab = 12 + 40 * ns
        out = bytearray(struct.pack("<III", ns, na, tab))
        for h, uv, i in sprites:
            out += struct.pack("<I8fI", h, *uv, i)
        pos = tab + 8 * na
        pairs = bytearray()
        for b in blobs:
            pairs += struct.pack("<II", pos, len(b))
            pos += len(b)
        out += pairs
        for b in blobs:
            out += b
        n = len(out)
        size = (n + 16 + 63) // 64 * 64
        e[1], e[2] = size, n
        e[3] = bytes(out) + b"\0" * (size - 16 - n)
        e[4] = x360pc.conv_ptex_relo(tab, na)

    def add_atlas(self, rgba, kind="DXT3"):
        """Append a new atlas texture (RGBA uint8 array, sides multiples of 4) and return its index."""
        h, w = rgba.shape[:2]
        if w % 4 or h % 4:
            raise PcStzError("the image sides must be multiples of 4 (got %dx%d)" % (w, h))
        base = {"DXT1": 0x86, "DXT3": 0x87, "DXT5": 0x88}.get(kind)
        if base is None:
            raise PcStzError("format must be DXT1, DXT3 or DXT5")
        data = ps3stz.encode_dxt(np.ascontiguousarray(rgba, dtype=np.uint8), base)
        sprites, blobs = self.atlases()
        hd = bytearray(x360pc.dds_header(w, h, kind, len(data)))
        struct.pack_into("<I", hd, 104, 0xFF000000)          # alpha mask, as the game's own DXT atlases have it
        blobs.append(bytes(hd) + data)
        self._ptex_rebuild(sprites, blobs)
        return len(blobs) - 1

    def merge_sprites(self, new, retarget=True):
        """Add sprite entries [(hash, uv8, atlas)]; a hash that already exists is re-pointed when retarget is true, else kept.
        The table stays sorted by hash (the game looks sprites up by hash). Returns (added, retargeted)."""
        sprites, blobs = self.atlases()
        cur = {h: (h, uv, i) for h, uv, i in sprites}
        added = moved = 0
        for h, uv, i in new:
            if h in cur:
                if retarget:
                    cur[h] = (h, tuple(uv), i)
                    moved += 1
            else:
                cur[h] = (h, tuple(uv), i)
                added += 1
        self._ptex_rebuild([cur[h] for h in sorted(cur)], blobs)
        return added, moved

    # ---------------------------------------------------------------- strings
    def text_blocks(self, encoding="utf-8"):
        """Return [(block entry, TextBlock)] with the TEXT block temporarily in big-endian form."""
        res = []
        for b in self.blocks:
            if b[0] == b"TEXT":
                be_body = pc2ps3stz.conv_text(b[3])
                blk = stz.Block(b"TEXT" + struct.pack(">II", b[1], b[2]) + b"\x44\x33\x22\x11" + be_body)
                res.append((b, stz.TextBlock(blk, encoding)))
        return res

    def commit_text(self, entry, tb):
        d = tb.block.data
        size, size2 = struct.unpack(">II", d[4:12])
        entry[1], entry[2] = size, size2
        entry[3] = x360pc.conv_text(d[16:])


def unify_text_styles(f):
    """Apply x360pc's text-style clean-up to a parsed PC .stz (see x360pc._unify_text_styles).  Returns the number of fixed objects."""
    n = 0
    for b in f.blocks:
        if b[0] == b"OBJS":
            body = bytearray(b[3])
            cnt = struct.unpack_from("<I", body, 8)[0]
            ents = [struct.unpack_from("<I4sII", body, 12 + 16 * i) for i in range(cnt)]
            so = sorted(set(o for _, _, o, _ in ents))
            tags = {}
            for _, t, o, _ in ents:
                tags.setdefault(o, t)
            k = x360pc._unify_text_styles(body, so, tags)
            if k:
                b[3] = bytes(body)
                n += k
    return n


# ====================================================================== extract / import
def donor_sprites(donor, donor_atlas, rgba):
    """Sprites of atlas `donor_atlas` of the PC .stz `donor` whose rectangle (in the image `rgba`) contains visible pixels:
    [(hash, uv8)]. The image is expected to use the same layout as that donor atlas (only the buttons kept)."""
    H, W = rgba.shape[:2]
    out = []
    for h, uv, idx in donor.atlases()[0]:
        if idx != donor_atlas:
            continue
        us, vs = uv[0::2], uv[1::2]
        x0, x1 = max(0, int(min(us) * W)), min(W, int(round(max(us) * W)))
        y0, y1 = max(0, int(min(vs) * H)), min(H, int(round(max(vs) * H)))
        if x1 > x0 and y1 > y0 and (rgba[y0:y1, x0:x1, 3] > 16).any():
            out.append((h, tuple(uv)))
    return out


def sprite_rect(uv, w, h):
    us, vs = uv[0::2], uv[1::2]
    x0, x1 = min(us) * w, max(us) * w
    y0, y1 = min(vs) * h, max(vs) * h
    return x0, y0, x1, y1


def extract(f, outdir, sprites_too=True, log=None):
    from . import ops
    sprites, blobs = f.atlases()
    tdir = os.path.join(outdir, "textures")
    os.makedirs(tdir, exist_ok=True)
    imgs = []
    for k, blob in enumerate(blobs):
        im = f.decode_blob(blob)
        imgs.append(im)
        Image.fromarray(im, "RGBA").save(os.path.join(tdir, "tex%03d.png" % k))
    lines = ["# sprite hash, atlas index, x0 y0 x1 y1 (pixels)"]
    sdir = os.path.join(outdir, "sprites")
    n = 0
    for i, (h, uv, idx) in enumerate(sprites):
        if idx >= len(imgs):
            continue
        im = imgs[idx]
        H, W = im.shape[:2]
        x0, y0, x1, y1 = sprite_rect(uv, W, H)
        lines.append("%08X\t%d\t%g %g %g %g" % (h, idx, x0, y0, x1, y1))
        cx0, cy0, cx1, cy1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
        if sprites_too and cx1 > cx0 and cy1 > cy0:
            os.makedirs(sdir, exist_ok=True)
            Image.fromarray(np.ascontiguousarray(im[cy0:cy1, cx0:cx1]), "RGBA").save(
                os.path.join(sdir, "%03d_%08X_tex%d.png" % (i, h, idx)))
            n += 1
    with open(os.path.join(outdir, "sprites.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    text = f.text_blocks()
    if text:
        with open(os.path.join(outdir, "strings.txt"), "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
            fh.write(ops.dump_strings([t for _, t in text]))
    bdir = os.path.join(outdir, "blocks")
    os.makedirs(bdir, exist_ok=True)
    for i, b in enumerate(f.blocks):
        with open(os.path.join(bdir, "%02d_%s.bin" % (i, b[0].decode("latin-1"))), "wb") as fh:
            fh.write(b[0] + struct.pack("<II", b[1], b[2]) + PC_MARKER + b[3])
    return len(blobs), n


def import_textures(f, folder, log=None):
    """Replace atlases from texNNN.png files (unchanged images are skipped). Returns the number replaced."""
    if os.path.isdir(os.path.join(folder, "textures")):
        folder = os.path.join(folder, "textures")
    _, blobs = f.atlases()
    done = 0
    for name in sorted(os.listdir(folder)):
        m = re.match(r"^tex(\d+)\.png$", name, re.I)
        if not m:
            continue
        k = int(m.group(1))
        if k >= len(blobs):
            if log:
                log("no texture %d" % k)
            continue
        img = np.array(Image.open(os.path.join(folder, name)).convert("RGBA"))
        if np.array_equal(img, f.decode_blob(blobs[k])):
            continue
        f.replace_atlas(k, img)
        done += 1
        if log:
            log("replaced texture %d" % k)
    return done


def import_strings(f, path):
    from . import ops
    mapping = ops.load_strings(path)
    n = 0
    for entry, tb in f.text_blocks():
        c = ops.apply_strings([tb], mapping)
        if c:
            f.commit_text(entry, tb)
            n += c
    return n


def info_lines(f):
    sprites, blobs = f.atlases()
    lines = ["%s .stz: %d blocks, %d atlases, %d sprites" % ("Android/iOS" if getattr(f, "ios", False) else "PC", len(f.blocks), len(blobs), len(sprites))]
    for k, b in enumerate(blobs):
        w, h, fmt = f.blob_info(b)
        lines.append("  tex %3d  %4dx%-4d  %s" % (k, w, h, fmt))
    return lines
