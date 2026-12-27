"""Mobile .star files (menu / UI packs of the mobile releases: global, carousel, carousel_ingame, challenges, char_sel).

Container (little endian):
  0x00  'STAr', 4 version bytes (02 07 1e 01)
  0x08  u32 table end (= 0x10 + 4 * (n + 1)), u32 0xB6 (unknown)
  0x10  n + 1 u32: file offset of every entry; bit 31 set = entry is a gzip stream; the last value is the file size
  then n id bytes, the language list ("EN US FR IT GE SP" as NUL separated strings), then the entries.
  Compressed entry = u32 uncompressed size, one byte (0), gzip stream.  Stored entry = the raw block.
Entries (30 in every file seen so far):
   0 INFO (scene / keyframes / objects of the shared part)       1 RELO (its relocation table)
   2, 4..8   PTEX + FONT + TEXT of the six languages (file order: EN, FR, DE, IT, ES, US-EN) - "set A"
   9 INFO again                                                    10..15 the same bundles with 3 textures each - "set B"
  16 GPUC pixels of the INFO's own texture, 17..22 GPUC pixels of set A languages, 23 GPUC of the second INFO, 24..29 set B.
GPUC = 32 byte header ['GPUC', 1, 0, 0x12001, padded w|h, real w|h, byte size, 0] + raw RGBA8 rows (real width, last rows may be cut).
PTEX = [ntex, nsprites], ntex x 24 bytes [0, w, h, 32, 1, offset into the GPUC data], sprites.
TEXT = hash/offset entries from +0x1C (as in the PC .stz), strings at offset + 0x10.
"""
import struct
import zlib

import numpy as np

LANGS = ["EN", "FR", "DE", "IT", "ES", "US"]
SET_A = [2, 4, 5, 6, 7, 8]
SET_B = [10, 11, 12, 13, 14, 15]
GPUC_A = [17, 18, 19, 20, 21, 22]
GPUC_B = [24, 25, 26, 27, 28, 29]
SIZE2_ADJ = 0


class StarError(Exception):
    pass


def escape(s):
    return s.replace("\\", "\\\\").replace("\n", "\\n").replace("\r", "\\r")


def _detect_width(chunk, wmax):
    """Row width (<= wmax) of a raw RGBA8 image whose width is not stored: the one with the smoothest rows (best effort)."""
    raw = np.frombuffer(chunk, np.uint8)
    best, base = (1e18, wmax), None
    for w in range(max(16, wmax * 2 // 5), wmax + 1):
        h = len(raw) // (4 * w)
        if h < 8:
            continue
        a = raw[:h * w * 4].reshape(h, w, 4).astype(np.int16)
        d = float(np.abs(a[1:] - a[:-1]).mean())
        if w == wmax:
            base = d
        if d < best[0]:
            best = (d, w)
    # keep the nominal width unless another width is clearly smoother (the nominal one is right for most images)
    return best[1] if base is None or best[0] < 0.6 * base else wmax


class StarFile:
    def __init__(self, buf):
        if buf[:4] != b"STAr":
            raise StarError("not a .star file")
        self.head_end = struct.unpack_from("<I", buf, 8)[0]
        n = (self.head_end - 0x10) // 4 - 1
        tab = struct.unpack_from("<%dI" % (n + 1), buf, 0x10)
        self.prefix = bytes(buf[:tab[0] & 0x7FFFFFFF])          # header, id bytes, language list (kept as is)
        self.ids = list(buf[self.head_end:self.head_end + n])
        self.entries = []
        for i in range(n):
            s, e = tab[i] & 0x7FFFFFFF, tab[i + 1] & 0x7FFFFFFF
            raw = buf[s:e]
            comp = bool(tab[i] & 0x80000000)
            if comp:
                data = zlib.decompressobj(31).decompress(raw[5:])
            else:
                data = bytes(raw)
            self.entries.append(dict(comp=comp, data=data, head=raw[4:5] if comp else b"", name=data[:4].decode("latin-1")))

    @classmethod
    def load(cls, path):
        return cls(open(path, "rb").read())

    def build(self):
        out = bytearray(self.prefix)
        offs = []
        for en in self.entries:
            offs.append(len(out) | (0x80000000 if en["comp"] else 0))
            if en["comp"]:
                co = zlib.compressobj(9, zlib.DEFLATED, 31)
                z = co.compress(en["data"]) + co.flush()
                out += struct.pack("<I", len(en["data"])) + (en["head"] or b"\0") + z
            else:
                out += en["data"]
        offs.append(len(out))
        out[0x10:0x10 + 4 * len(offs)] = struct.pack("<%dI" % len(offs), *offs)
        return bytes(out)

    # ---- objects inside a block ------------------------------------------------------------------------------------------------
    @staticmethod
    def objects(b):
        """[(tag, offset, size)] of the 11 22 33 44 tagged objects of a block."""
        res, o = [], 0
        while o + 16 <= len(b) and b[o + 12:o + 16] == b"\x11\x22\x33\x44":
            size = struct.unpack_from("<I", b, o + 4)[0]
            res.append((b[o:o + 4].decode("latin-1"), o, size))
            if size < 16:
                break
            o += size
        return res

    def strings(self, i):
        """[(hash, text)] of the TEXT object of entry i."""
        b = self.entries[i]["data"]
        for tag, o, size in self.objects(b):
            if tag == "TEXT":
                t = b[o:o + size]
                n = struct.unpack_from("<I", t, 0x18)[0]
                res = []
                for k in range(n):
                    h, off = struct.unpack_from("<II", t, 0x1C + 8 * k)
                    res.append((h, t[off + 16:t.index(b"\0", off + 16)].decode("utf-8", "replace")))
                return res
        return []

    def set_strings(self, i, texts):
        """Replace the texts of entry i's TEXT object (same count, same order); the object is rebuilt with the new lengths."""
        b = self.entries[i]["data"]
        for tag, o, size in self.objects(b):
            if tag == "TEXT":
                t = bytearray(b[o:o + size])
                n = struct.unpack_from("<I", t, 0x18)[0]
                if len(texts) != n:
                    raise StarError("expected %d strings, got %d" % (n, len(texts)))
                start = min(struct.unpack_from("<I", t, 0x1C + 8 * k + 4)[0] for k in range(n))
                head = bytearray(t[:start + 16])
                body, pos = bytearray(), {}
                for k, s in enumerate(texts):
                    raw = s.encode("utf-8")
                    if raw not in pos:
                        pos[raw] = start + len(body)
                        body += raw + b"\0"
                    struct.pack_into("<I", head, 0x1C + 8 * k + 4, pos[raw])
                used = len(head) + len(body)
                new = bytearray(bytes(head) + bytes(body))
                new += b"\0" * (-len(new) % 0x40)
                struct.pack_into("<II", new, 4, len(new), used - 0x10 + SIZE2_ADJ)
                rest = b[o + size:]
                self.entries[i]["data"] = b[:o] + bytes(new) + rest
                return
        raise StarError("entry %d has no TEXT object" % i)

    # ---- textures --------------------------------------------------------------------------------------------------------------
    def textures(self, ptex_entry, gpuc_entry, ptex_off=None):
        """[(w, h, rgba ndarray)] of the textures listed in the PTEX object of ptex_entry, taken from the GPUC entry."""
        return [t[:3] for t in self.textures_ex(ptex_entry, gpuc_entry, ptex_off)]

    GAP = 24      # the pixel data holds the textures back to back, each one after the first preceded by 24 bytes

    def _sprite_extents(self, b, ptex_off, n, tex):
        """{texture index: (max x, max y) in pixels} over the sprite rectangles of the PTEX object (14 words each: id, 4 x u/v, texture, 4 pad)."""
        ns = struct.unpack_from("<I", b, ptex_off + 20)[0]
        so = ptex_off + 24 + 24 * n
        ext = {}
        if ns > 4096 or so + 56 * ns > len(b):
            return ext
        for i in range(ns):
            r = struct.unpack_from("<14I", b, so + 56 * i)
            k = r[9]
            if k >= n:
                continue
            f = struct.unpack_from("<8f", b, so + 56 * i + 4)
            if not all(-0.01 <= x <= 1.01 for x in f):
                continue
            e = ext.setdefault(k, [0.0, 0.0])
            e[0] = max(e[0], max(f[0::2]) * tex[k][0])
            e[1] = max(e[1], max(f[1::2]) * tex[k][1])
        return ext

    def textures_ex(self, ptex_entry, gpuc_entry, ptex_off=None):
        """Like textures(), but (w, h, rgba, byte offset in the GPUC pixel data).

        The pixel data is NOT laid out like the PTEX table says: every image is stored cropped to the area its sprites use (+2 px),
        the images follow each other directly, and every image after the first has 24 bytes in front of it.  The first image's real size is
        in the GPUC header; the others are taken from the sprite rectangles (checked against the data size) or, as a last resort, solved
        from the bytes that are left."""
        b = self.entries[ptex_entry]["data"]
        if ptex_off is None:
            ptex_off = next(o for tag, o, _s in self.objects(b) if tag == "PTEX")
        g = self.entries[gpuc_entry]["data"]
        if g[:4] != b"GPUC":
            raise StarError("entry %d is not a GPUC block" % gpuc_entry)
        pix = g[32:]
        rw, rh = struct.unpack_from("<HH", g, 20)
        n = struct.unpack_from("<I", b, ptex_off + 16)[0]
        tex = []
        for k in range(n):
            _z, w, h, _bpp, _m, _off = struct.unpack_from("<6I", b, ptex_off + 24 + 24 * k)
            tex.append((w, h))
        if not n:
            return []
        sizes = [None] * n
        if 0 < rw <= tex[0][0] and 0 < rh <= tex[0][1] and rw * rh * 4 <= len(pix):
            sizes[0] = (rw, rh)
        else:
            sizes[0] = tex[0]
        ext = self._sprite_extents(b, ptex_off, n, tex)
        est = [sizes[0]] + [(min(tex[k][0], int(-(-ext[k][0] // 1)) + 2), min(tex[k][1], int(-(-ext[k][1] // 1)) + 2)) if k in ext else None for k in range(1, n)]
        need = len(pix) - self.GAP * (n - 1)

        def total(sz):
            return sum(s[0] * s[1] * 4 for s in sz)
        if None not in est and 0 <= need - total(est) < 64:
            sizes = est
        else:
            sizes = self._solve_sizes(pix, n, tex, est, need)
        res = []
        off = 0
        for k in range(n):
            if k:
                off += self.GAP
            w, h = sizes[k]
            avail = max(0, len(pix) - off)
            hh = min(h, avail // (w * 4)) if w else 0
            if hh <= 0:
                break
            a = np.frombuffer(pix, np.uint8, count=hh * w * 4, offset=off).reshape(hh, w, 4).copy()
            res.append((w, hh, a, off))
            off += w * h * 4
        return res

    def _solve_sizes(self, pix, n, tex, est, need):
        """The sprite estimates do not add up to the data size: find the single image whose size fixes the sum (the smoothest rows win);
        images without an estimate get their padded size."""
        est = list(est)
        for k in range(n):
            if est[k] is None:
                est[k] = tex[k]
        known = lambda skip: sum(s[0] * s[1] * 4 for i, s in enumerate(est) if i != skip)   # noqa: E731
        best = None
        for j in range(1, n):
            left = need - known(j)
            if left <= 0 or left % 4:
                continue
            px = left // 4
            off = sum(s[0] * s[1] * 4 + self.GAP for s in est[:j]) - 0 + 0
            off = sum(s[0] * s[1] * 4 for s in est[:j]) + self.GAP * j
            for w in range(max(8, tex[j][0] // 3), tex[j][0] + 1):
                if px % w:
                    continue
                h = px // w
                if not 4 <= h <= tex[j][1]:
                    continue
                if off + w * h * 4 > len(pix):
                    continue
                a = np.frombuffer(pix, np.uint8, count=w * h * 4, offset=off).reshape(h, w, 4).astype(np.int16)
                sc = float(np.abs(a[1:] - a[:-1]).mean()) if h > 1 else 1e9
                if best is None or sc < best[0]:
                    best = (sc, j, (w, h))
        if best:
            est[best[1]] = best[2]
        return est

    def write_pixels(self, gpuc_entry, off, rgba):
        """Write an RGBA image over the pixels at off (same size as it was decoded; the block never grows)."""
        g = bytearray(self.entries[gpuc_entry]["data"])
        raw = np.ascontiguousarray(rgba, np.uint8).tobytes()
        end = min(32 + off + len(raw), len(g))
        g[32 + off:end] = raw[:end - 32 - off]
        self.entries[gpuc_entry]["data"] = bytes(g)

    def replace_texture(self, ptex_entry, gpuc_entry, k, rgba, ptex_off=None):
        """Overwrite texture k with an (h, w, 4) uint8 array of the size texture k has in the file (see textures_ex)."""
        tex = self.textures_ex(ptex_entry, gpuc_entry, ptex_off)
        if k >= len(tex):
            raise StarError("texture %d does not exist" % k)
        w, h, _a, off = tex[k]
        rgba = np.ascontiguousarray(rgba, np.uint8)
        if rgba.shape != (h, w, 4):
            raise StarError("texture %d must be %d x %d, RGBA" % (k, w, h))
        self.write_pixels(gpuc_entry, off, rgba)

    def parts(self):
        """[(label, ptex entry, gpuc entry, ptex object offset or None)] of all texture sets."""
        res = [("shared1", 0, 16, 0x40), ("shared2", 9, 23, 0x40)]
        for tag, es, gs in (("A", SET_A, GPUC_A), ("B", SET_B, GPUC_B)):
            for lang, e, g in zip(LANGS, es, gs):
                res.append(("%s_%s" % (tag, lang), e, g, None))
        return res


def extract(path, outdir, log=print):
    sf = StarFile.load(path)
    extract_sf(sf, outdir, log, path)
    return sf


def extract_sf(sf, outdir, log=print, path="file.star"):
    import os
    from PIL import Image
    os.makedirs(outdir, exist_ok=True)
    nt = ns = 0
    for label, pe, ge, po in sf.parts():
        try:
            tex = sf.textures(pe, ge, po)
        except Exception as ex:                                   # noqa: BLE001
            log("  %s: no textures (%s)" % (label, ex))
            continue
        for k, (w, h, a) in enumerate(tex):
            Image.fromarray(a).save(os.path.join(outdir, "%s_tex%d.png" % (label, k)))
            nt += 1
        if label[0] in "AB" and label[1] == "_":
            st = sf.strings(pe)
            if st:
                with open(os.path.join(outdir, "strings_%s.txt" % label), "w", encoding="utf-8") as f:
                    for n, (h, s) in enumerate(st):
                        f.write("%d\t%08X\t%s\n" % (n, h, escape(s)))
                ns += 1
    log("%s: %d entries, %d textures, %d string tables -> %s" % (os.path.basename(path), len(sf.entries), nt, ns, outdir))
    return nt, ns


def unescape(s):
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            out.append({"n": "\n", "r": "\r", "\\": "\\"}.get(s[i + 1], s[i + 1]))
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def import_strings(path, label, txt_path, out_path, log=print):
    """Write a copy of the .star whose strings of one language table (label like A_EN / B_FR) come from an edited strings_<label>.txt
    (lines: index TAB hash TAB text, as written by extract)."""
    sf = StarFile.load(path)
    ent = {"%s_%s" % (t, l): e for t, es in (("A", SET_A), ("B", SET_B)) for l, e in zip(LANGS, es)}
    if label not in ent:
        raise StarError("unknown table %r (use one of: %s)" % (label, ", ".join(sorted(ent))))
    old = sf.strings(ent[label])
    new = [s for _h, s in old]
    for line in open(txt_path, encoding="utf-8").read().split("\n"):
        if not line.strip():
            continue
        p = line.split("\t", 2)
        if len(p) != 3 or not p[0].isdigit() or int(p[0]) >= len(new):
            raise StarError("bad line: %r" % line[:60])
        new[int(p[0])] = unescape(p[2])
    sf.set_strings(ent[label], new)
    open(out_path, "wb").write(sf.build())
    log("%d of %d strings changed in %s -> %s" % (sum(a != b for a, (_h, b) in zip(new, old)), len(new), label, out_path))


class StarText:
    """TEXT table of one language, shaped like stz.TextBlock for the GUI (hashes / strings / rebuild)."""

    def __init__(self, entry, label, pairs):
        self.entry, self.label = entry, label
        self.hashes = [h for h, _s in pairs]
        self.strings = [t for _h, t in pairs]
        self.count = len(pairs)

    def rebuild(self):
        pass


def text_tables(sf):
    """{label: StarText} for the twelve language tables (A_EN ... B_US)."""
    res = {}
    for t, es in (("A", SET_A), ("B", SET_B)):
        for lang, e in zip(LANGS, es):
            pairs = sf.strings(e)
            if pairs:
                res["%s_%s" % (t, lang)] = StarText(e, "%s_%s" % (t, lang), pairs)
    return res
