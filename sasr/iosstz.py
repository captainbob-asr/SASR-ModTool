"""Android / iOS .stz files.

Same little-endian container as the PC version (six zlib slots, blocks tagged 11 22 33 44) but the PTEX block holds no DDS images:
the pixels are in slot 5 as ETC1 (4 bits per pixel).  ETC1 has no alpha, so textures come in pairs: texture 2k is the colour,
texture 2k+1 carries the alpha in its green channel.  One *atlas* here is such a pair.  Sprites refer to the colour texture's index.

PTEX body: [ntex, nsprites], ntex x 32 bytes [0, w, h, format(4 = ETC1), 2, offset in slot 5, 0, 0],
nsprites x 56 bytes [hash, 8 uv floats, texture index, 16 bytes padding].
"""
import struct
import zlib

import numpy as np

from . import etc1, pcstz, pc2ps3stz, stz, x360pc

FORMAT_ETC1 = 4


class _IosText(stz.TextBlock):
    """TEXT block of the Android/iOS files: [0, 0, count, hash table offset, entry table offset, ...], so the (hash, offset)
    entries do not start at 0x1C like on the other platforms."""

    def __init__(self, block, encoding="utf-8"):
        self.ENTRY0 = struct.unpack(">I", block.data[0x20:0x24])[0] + 0x10
        super().__init__(block, encoding)


def _text_start(body, fmt):
    n = struct.unpack(fmt + "I", body[8:12])[0]
    e0 = struct.unpack(fmt + "I", body[16:20])[0]
    offs = [struct.unpack(fmt + "I", body[e0 + 8 * k + 4:e0 + 8 * k + 8])[0] for k in range(n)]
    return min(offs) if offs else len(body)


def _inflate(buf, off, csize):
    """Slot 5 as (pixel data, trailing bytes).  The sizes in the file header are not always right (some files declare a
    compressed size that is too small or too large), so the zlib stream is simply read to its end."""
    if not csize or off >= len(buf):
        return b"", b""
    do = zlib.decompressobj()
    out = do.decompress(buf[off:])
    if not do.eof:
        raise pcstz.PcStzError("slot 5 is truncated")
    return out, do.unused_data


class IosStz(pcstz.PcStz):
    def __init__(self):
        super().__init__()
        self.slot5 = b""
        self.tail = b""      # bytes after the zlib stream of slot 5 (kept as they are)
        self.ios = True

    @staticmethod
    def parse(buf):
        base = pcstz.PcStz.parse_container(buf)
        f = IosStz()
        f.blocks = base.blocks
        w = struct.unpack("<18I", buf[:0x48])
        f.slot5, f.tail = _inflate(buf, w[15], w[17])
        return f

    # ---------------------------------------------------------------- PTEX
    def _ptex(self):
        pt = self.block(b"PTEX")
        if not pt:
            raise pcstz.PcStzError("no PTEX block")
        body = pt[3]
        nt, ns = struct.unpack("<II", body[:8])
        texs = [struct.unpack("<8I", body[8 + 32 * k:40 + 32 * k]) for k in range(nt)]
        so = 8 + 32 * nt
        sprites = []
        for k in range(ns):
            o = so + 56 * k
            h = struct.unpack("<I", body[o:o + 4])[0]
            uv = struct.unpack("<8f", body[o + 4:o + 36])
            idx = struct.unpack("<I", body[o + 36:o + 40])[0]
            sprites.append((h, uv, idx))
        return texs, sprites

    def atlases(self):
        texs, sprites = self._ptex()
        blobs = []
        for k in range(0, len(texs) - 1, 2):
            c, a = texs[k], texs[k + 1]
            if c[3] != FORMAT_ETC1 or a[3] != FORMAT_ETC1:
                raise pcstz.PcStzError("unsupported texture format %d (only ETC1 is known)" % c[3])
            blobs.append(dict(k=k, w=c[1], h=c[2], colour=c[5], alpha=a[5]))
        return [(h, uv, idx // 2) for h, uv, idx in sprites], blobs

    @staticmethod
    def _plane(data, off, w, h):
        return etc1.decode(data[off:off + w * h // 2], w, h)

    def decode_blob(self, blob):
        w, h = blob["w"], blob["h"]
        rgb = self._plane(self.slot5, blob["colour"], w, h)
        al = self._plane(self.slot5, blob["alpha"], w, h)[:, :, 1]
        return np.dstack([rgb, al])

    def blob_info(self, blob):
        return blob["w"], blob["h"], "ETC1+A"

    def replace_atlas(self, k, rgba):
        sprites, blobs = self.atlases()
        b = blobs[k]
        w, h = b["w"], b["h"]
        if rgba.shape[:2] != (h, w):
            raise pcstz.PcStzError("image must stay %dx%d (got %dx%d)" % (w, h, rgba.shape[1], rgba.shape[0]))
        old = self.decode_blob(b)
        s5 = bytearray(self.slot5)
        if not np.array_equal(old[:, :, :3], rgba[:, :, :3]):
            s5[b["colour"]:b["colour"] + w * h // 2] = etc1.encode(np.ascontiguousarray(rgba[:, :, :3]))
        if not np.array_equal(old[:, :, 3], rgba[:, :, 3]):
            plane = np.zeros((h, w, 3), np.uint8)
            plane[:, :, 1] = rgba[:, :, 3]
            s5[b["alpha"]:b["alpha"] + w * h // 2] = etc1.encode(plane)
        self.slot5 = bytes(s5)

    # ---------------------------------------------------------------- strings
    def text_blocks(self, encoding="utf-8"):
        res = []
        for b in self.blocks:
            if b[0] == b"TEXT":
                body = b[3]
                start = _text_start(body, "<")
                be = x360pc._s32(body[:start]) + body[start:]
                blk = stz.Block(b"TEXT" + struct.pack(">II", b[1], b[2]) + b"\x44\x33\x22\x11" + be)
                res.append((b, _IosText(blk, encoding)))
        return res

    def commit_text(self, entry, tb):
        d = tb.block.data
        size, size2 = struct.unpack(">II", d[4:12])
        entry[1], entry[2] = size, size2
        body = d[16:]
        start = _text_start(body, ">")
        entry[3] = x360pc._s32(body[:start]) + body[start:]

    # ---------------------------------------------------------------- build
    def build(self):
        s3 = b"".join(t + struct.pack("<II", size, size2) + pcstz.PC_MARKER + body for t, size, size2, body, _ in self.blocks)
        s4 = b"".join(b[4] for b in self.blocks)
        out = bytearray(0x48)
        words = [0x48, 0, 0] * 3
        for raw in (s3, s4, self.slot5):
            comp = zlib.compress(raw, 9) if raw else b""
            pad = (-(len(out) - 0x48)) % 0x40
            out += b"\0" * pad
            words += [len(out), len(raw), len(comp)]
            out += comp
            if raw is self.slot5:
                out += self.tail
        out[:0x48] = struct.pack("<18I", *words)
        return bytes(out)


def is_ios(buf):
    try:
        if not pcstz.is_pc(buf):
            return False
        w = struct.unpack("<18I", buf[:0x48])
        return bool(w[17]) and w[15] < len(buf)
    except Exception:
        return False
