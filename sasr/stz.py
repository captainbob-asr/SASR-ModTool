"""Sumo .stz container (Wii): zlib-compressed segments holding tagged, relocatable blocks."""
import struct
import zlib
import numpy as np

from . import gx

MARKER = 0x44332211
HDR_SIZE = 0x48
NUM_SLOTS = 6
DATA_SLOT = 3
RELO_SLOT = 4


def align(v, a):
    return (v + a - 1) // a * a


class StzError(Exception):
    pass


# ====================================================================== blocks
class Block:
    """One tagged block. .data includes its 16-byte header and trailing padding."""

    def __init__(self, data, reloc=None):
        self.data = bytes(data)
        self.reloc = None if reloc is None else bytes(reloc)

    @property
    def tag(self):
        return self.data[:4].decode("latin-1")

    @property
    def size2(self):
        return struct.unpack(">I", self.data[8:12])[0]

    def set_content(self, content):
        """Replace the whole block (header + payload). Fixes the size fields and padding."""
        content = bytes(content)
        if len(content) < 16:
            raise StzError("Block too small")
        total = align(len(content), 0x40)
        hdr = content[:4] + struct.pack(">III", total, len(content) - 0x10, MARKER)
        self.data = hdr + content[16:] + b"\0" * (total - len(content))

    def reloc_entries(self):
        """Return (tag, [(type, offset), ...]) from the RELO block, or (None, [])."""
        if not self.reloc:
            return None, []
        r = self.reloc
        rt = struct.unpack(">I", r[8:12])[0]
        body = r[16:16 + rt]
        tag = body[:4].decode("latin-1")
        out = []
        pos = 4
        while pos + 8 <= len(body):
            t, off = struct.unpack(">II", body[pos:pos + 8])
            if t == 0:
                break
            out.append((t, off))
            pos += 8
        return tag, out

    def set_reloc_entries(self, tag, entries):
        body = tag.encode("latin-1")[:4].ljust(4, b"\0")
        for t, off in entries:
            body += struct.pack(">II", t, off)
        body += b"\0" * 8
        total = align(16 + len(body), 0x40)
        hdr = b"RELO" + struct.pack(">III", total, len(body), MARKER)
        self.reloc = hdr + body + b"\0" * (total - 16 - len(body))


def _split_blocks(raw, expect_tag=None):
    out = []
    o = 0
    while o + 16 <= len(raw):
        tag = raw[o:o + 4]
        size, size2, marker = struct.unpack(">III", raw[o + 4:o + 16])
        if marker != MARKER or size < 16 or o + size > len(raw):
            if any(raw[o:]):
                raise StzError("Unrecognised data at 0x%x" % o)
            break
        out.append(raw[o:o + size])
        o += size
    return out


# ====================================================================== textures
FMT_NAMES = {0: "CMPR", 1: "CMPR", 2: "CMPR", 3: "RGBA8"}


class TexEntry:
    __slots__ = ("hash", "fmt", "w", "h", "pw", "ph", "off", "u", "v", "size", "pixels")

    def padded_for(self, fmt, w, h):
        if fmt in (0, 1):
            return align(w, 8), align(h, 8)
        if fmt == 2:
            return align(w, 16), align(h, 8)
        if fmt == 3:
            return align(w, 4), align(h, 4)
        raise StzError("Unsupported texture format %d" % fmt)

    @property
    def supported(self):
        return self.fmt in FMT_NAMES

    @property
    def format_name(self):
        return FMT_NAMES.get(self.fmt, "unknown (%d)" % self.fmt)


def pixel_len(fmt, pw, ph):
    if fmt == 2:
        return pw * ph  # 4bpp CMPR + 4bpp I4
    if fmt == 3:
        return pw * ph * 4
    return None


class PtexBlock:
    """View/editor for a 'PTEX' texture block."""

    ENTRY0 = 0x1C
    ESIZE = 0x20

    def __init__(self, block):
        self.block = block
        d = block.data
        if d[:4] != b"PTEX":
            raise StzError("Not a PTEX block")
        self.count = struct.unpack(">I", d[0x18:0x1C])[0]
        self.entries = []
        for k in range(self.count):
            o = self.ENTRY0 + self.ESIZE * k
            h, fmt, w, hh, pw, ph, off, u, v, size = struct.unpack(">IIHHHHIffI", d[o:o + 0x20])
            e = TexEntry()
            e.hash, e.fmt, e.w, e.h, e.pw, e.ph, e.off, e.u, e.v, e.size = h, fmt, w, hh, pw, ph, off, u, v, size
            self.entries.append(e)
        # pixel byte ranges: from sorted offsets
        order = sorted(range(self.count), key=lambda i: self.entries[i].off)
        end_data = struct.unpack(">I", d[8:12])[0] + 0x10  # size2 + header
        for n, i in enumerate(order):
            e = self.entries[i]
            nxt = self.entries[order[n + 1]].off + 0x10 if n + 1 < len(order) else None
            ln = pixel_len(e.fmt, e.pw, e.ph)
            if ln is None:
                ln = (nxt if nxt is not None else end_data) - (e.off + 0x10)
            e.pixels = d[e.off + 0x10:e.off + 0x10 + ln]

    # ---- decode / encode
    def decode(self, i):
        e = self.entries[i]
        if not e.supported:
            raise StzError("Texture format %d is not supported for preview" % e.fmt)
        if e.fmt == 1:      # CMPR colour plane + CMPR plane whose green channel is the alpha
            half = len(e.pixels) // 2
            col = gx.decode_cmpr(e.pixels[:half], e.pw, e.ph)
            al = gx.decode_cmpr(e.pixels[half:2 * half], e.pw, e.ph)[..., 1]
            col[..., 3] = al
            img = col
        elif e.fmt == 0:      # plain CMPR, no alpha plane (the stored area may be padded with zeros after the image)
            img = gx.decode_cmpr(e.pixels[:e.pw * e.ph // 2], e.pw, e.ph)
            img[..., 3] = 255
        elif e.fmt == 2:
            half = len(e.pixels) // 2
            col = gx.decode_cmpr(e.pixels[:half], e.pw, e.ph)
            al = gx.decode_i4(e.pixels[half:], e.pw, e.ph)
            col[..., 3] = (col[..., 3].astype(np.uint16) * al // 255).astype(np.uint8)
            img = col
        else:
            img = gx.decode_rgba8(e.pixels, e.pw, e.ph)
        return np.ascontiguousarray(img[:e.h, :e.w])

    @staticmethod
    def encode_pixels(fmt, rgba, pw, ph):
        h, w = rgba.shape[:2]
        pad = np.pad(rgba, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
        if fmt == 1:
            rgb = bleed(pad)
            cmp_in = rgb.copy()
            cmp_in[..., 3] = 255
            al = np.zeros_like(cmp_in)
            al[..., 1] = pad[..., 3]
            al[..., 3] = 255
            return gx.encode_cmpr(cmp_in) + gx.encode_cmpr(al)
        if fmt == 0:
            cmp_in = pad.copy()
            cmp_in[..., 3] = 255
            return gx.encode_cmpr(cmp_in)
        if fmt == 2:
            rgb = bleed(pad)
            cmp_in = rgb.copy()
            cmp_in[..., 3] = 255
            return gx.encode_cmpr(cmp_in) + gx.encode_i4(pad[..., 3])
        if fmt == 3:
            return gx.encode_rgba8(pad)
        raise StzError("Unsupported texture format %d" % fmt)

    def replace(self, i, rgba):
        """Replace texture i with an RGBA uint8 (h, w, 4) array. Dimensions may change."""
        e = self.entries[i]
        if not e.supported:
            raise StzError("Texture format %d cannot be re-encoded" % e.fmt)
        h, w = rgba.shape[:2]
        if w < 1 or h < 1 or w > 1024 or h > 1024:
            raise StzError("Texture size must be between 1 and 1024 pixels")
        pw, ph = e.padded_for(e.fmt, w, h)
        e.pixels = self.encode_pixels(e.fmt, rgba, pw, ph)
        e.w, e.h, e.pw, e.ph = w, h, pw, ph
        e.u = w / float(pw)
        e.v = h / float(ph)
        if e.fmt in (1, 2):
            e.size = len(e.pixels) // 2

    def rebuild(self):
        """Write entries/pixels back into the block (re-laying out pixel data if sizes changed)."""
        d = bytearray(self.block.data)
        first = min(e.off for e in self.entries) + 0x10 if self.entries else len(d)
        order = sorted(range(self.count), key=lambda i: self.entries[i].off)
        head = bytearray(d[:first])
        pix = bytearray()
        for i in order:
            e = self.entries[i]
            e.off = first - 0x10 + len(pix)
            pix += e.pixels
        for k, e in enumerate(self.entries):
            o = self.ENTRY0 + self.ESIZE * k
            head[o:o + 0x20] = struct.pack(">IIHHHHIffI", e.hash, e.fmt, e.w, e.h, e.pw, e.ph, e.off, e.u, e.v, e.size)
        self.block.set_content(bytes(head) + bytes(pix))


def bleed(rgba, iterations=8):
    """Spread colour of visible pixels into fully transparent ones (avoids dark fringes)."""
    a = rgba[..., 3]
    if (a > 0).all():
        return rgba[..., :]
    out = rgba.copy()
    known = a > 0
    for _ in range(iterations):
        if known.all():
            break
        acc = np.zeros(out.shape[:2] + (3,), dtype=np.int32)
        cnt = np.zeros(out.shape[:2], dtype=np.int32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sk = np.roll(known, (dy, dx), (0, 1))
            sc = np.roll(out[..., :3], (dy, dx), (0, 1)).astype(np.int32)
            acc += sc * sk[..., None]
            cnt += sk
        fill = (~known) & (cnt > 0)
        out[..., :3][fill] = (acc[fill] // cnt[fill, None]).astype(np.uint8)
        known = known | fill
    return out


# ====================================================================== text
def _guess_decode(b, enc):
    return b.decode(enc, errors="surrogateescape")


class TextBlock:
    """View/editor for a 'TEXT' localisation block (hash -> NUL terminated string)."""

    ENTRY0 = 0x1C

    def __init__(self, block, encoding="utf-8"):
        d = block.data
        if d[:4] != b"TEXT":
            raise StzError("Not a TEXT block")
        self.block = block
        self.encoding = encoding
        self.count = struct.unpack(">I", d[0x18:0x1C])[0]
        self.hashes = []
        self.offsets = []
        self.strings = []
        for k in range(self.count):
            h, off = struct.unpack(">II", d[self.ENTRY0 + 8 * k:self.ENTRY0 + 8 * k + 8])
            end = d.index(b"\0", off + 0x10)
            self.hashes.append(h)
            self.offsets.append(off)
            self.strings.append(_guess_decode(d[off + 0x10:end], encoding))
        self.start = min(self.offsets) if self.offsets else 0

    def rebuild(self):
        d = self.block.data
        head = bytearray(d[:self.start + 0x10])
        order = sorted(range(self.count), key=lambda i: (self.offsets[i], i))
        body = bytearray()
        new_off = {}
        last_key = None
        last_off = None
        for i in order:
            key = (self.offsets[i], self.strings[i])
            if key == last_key:
                new_off[i] = last_off
                continue
            last_key = key
            last_off = self.start + len(body)
            new_off[i] = last_off
            body += self.strings[i].encode(self.encoding, errors="surrogateescape") + b"\0"
        for i in range(self.count):
            o = self.ENTRY0 + 8 * i
            head[o:o + 8] = struct.pack(">II", self.hashes[i], new_off[i])
            self.offsets[i] = new_off[i]
        self.block.set_content(bytes(head) + bytes(body))


# ====================================================================== container
class StzFile:
    def __init__(self):
        self.slot_raw = [b""] * NUM_SLOTS
        self.slot_comp = [b""] * NUM_SLOTS
        self.slot_dirty = [False] * NUM_SLOTS
        self.slot_stored_raw = [False] * NUM_SLOTS
        self.blocks = []
        self.blocks_ok = False
        self.trailer = b""
        self.warnings = []

    @staticmethod
    def parse(buf):
        if len(buf) < HDR_SIZE:
            raise StzError("File too small to be an .stz")
        f = StzFile()
        words = struct.unpack(">18I", buf[:HDR_SIZE])
        for i in range(NUM_SLOTS):
            off, usize, csize = words[3 * i:3 * i + 3]
            if csize:
                comp = buf[off:off + csize]
                if len(comp) != csize:
                    raise StzError("Slot %d extends past end of file" % i)
                try:
                    raw = zlib.decompress(comp)
                except zlib.error as ex:
                    raise StzError("Slot %d is not valid zlib data: %s" % (i, ex))
                if len(raw) != usize:
                    f.warnings.append("Slot %d size mismatch (%d vs %d)" % (i, len(raw), usize))
                f.slot_raw[i] = raw
                f.slot_comp[i] = comp
            elif usize:
                f.slot_raw[i] = buf[off:off + usize]
                f.slot_stored_raw[i] = True
        f.original_size = len(buf)
        f._try_blocks()
        return f

    def _try_blocks(self):
        try:
            data = _split_blocks(self.slot_raw[DATA_SLOT])
            relo = _split_blocks(self.slot_raw[RELO_SLOT]) if self.slot_raw[RELO_SLOT] else []
        except StzError as ex:
            self.warnings.append("Block parsing failed: %s" % ex)
            self.blocks_ok = False
            return
        if not data:
            self.blocks_ok = False
            return
        if relo and len(relo) != len(data):
            self.warnings.append("Data/relocation block counts differ (%d vs %d)" % (len(data), len(relo)))
        self.blocks = []
        for i, d in enumerate(data):
            r = relo[i] if i < len(relo) else None
            if r is not None and r[:4] != b"RELO":
                r = None
            self.blocks.append(Block(d, r))
        self.blocks_ok = True

    def mark_dirty(self):
        self.slot_dirty[DATA_SLOT] = True
        self.slot_dirty[RELO_SLOT] = True

    def _flush_blocks(self):
        if not self.blocks_ok or not (self.slot_dirty[DATA_SLOT] or self.slot_dirty[RELO_SLOT]):
            return
        self.slot_raw[DATA_SLOT] = b"".join(b.data for b in self.blocks)
        if any(b.reloc for b in self.blocks):
            self.slot_raw[RELO_SLOT] = b"".join(b.reloc for b in self.blocks if b.reloc)

    def build(self, level=9):
        self._flush_blocks()
        comps = []
        for i in range(NUM_SLOTS):
            raw = self.slot_raw[i]
            if not raw:
                comps.append(b"")
            elif self.slot_stored_raw[i]:
                comps.append(raw)
            elif self.slot_dirty[i] or not self.slot_comp[i]:
                comps.append(zlib.compress(raw, level))
            else:
                comps.append(self.slot_comp[i])
        out = bytearray(HDR_SIZE)
        words = []
        cur = HDR_SIZE
        for i in range(NUM_SLOTS):
            raw, comp = self.slot_raw[i], comps[i]
            if not raw:
                words += [cur, 0, 0]
                continue
            words += [cur, len(raw), 0 if self.slot_stored_raw[i] else len(comp)]
            out += comp
            pad = align(len(comp), 0x40) - len(comp)
            out += b"\0" * pad
            cur += len(comp) + pad
        # the final slot offset in the original file points past the last used segment (not padded)
        out[:HDR_SIZE] = struct.pack(">18I", *words)
        out += b"\0" * (align(len(out), 0x20) - len(out))
        return bytes(out)

    # convenience
    def textures(self):
        res = []
        for i, b in enumerate(self.blocks):
            if b.tag == "PTEX":
                res.append((i, b))
        return res
