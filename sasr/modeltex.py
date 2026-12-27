"""Texture export / re-import for the model files of Sonic & SEGA All-Stars Racing.

    PC (Arcade) .zif/.zig      textures are DDS images inside the .zig
    Xbox 360    .zif/.zig      Xenos tiled textures, described by fetch constants in the .zif
    PS3         .zif/.zig      GCM textures (DXT linear / ARGB8), described in the .zif
    Wii         .sif/.sig      GX textures (CMPR, I4, RGBA8), described in the .sif

Export writes one PNG per texture (base level) into <out>/textures.  Import re-encodes every PNG that
differs from the exported original (same size and format, new mip chain, box filter) *in place*:
only the GPU-data file (.zig / .sig) changes, its size stays identical and the info file is untouched.
"""
import os
import re
import struct

import numpy as np
from PIL import Image

from . import gx, sp3, x360, zif as zifmod


class ModelTexError(Exception):
    pass


FMT_LABEL = {0x85: "ARGB8", 0x86: "DXT1", 0x87: "DXT3", 0x88: "DXT5"}


# ----------------------------------------------------------------------------- helpers
def _box(img, w, h):
    if img.shape[1] == w and img.shape[0] == h:
        return img
    return np.array(Image.fromarray(img, "RGBA").resize((w, h), Image.BOX))


def _is_le_prefixed(b):
    return len(b) >= 8 and struct.unpack("<I", b[:4])[0] == len(b) - 4


def _is_be_prefixed(b):
    return len(b) >= 8 and struct.unpack(">I", b[:4])[0] == len(b) - 4


def detect_platform(zif_buf, zig_buf, ext=".zif"):
    """'wii' for .sif/.sig, otherwise 'pc' (LE length prefix), 'x360' (BE prefix + Xenos entries) or 'ps3'."""
    if ext.lower() in (".sif", ".sig"):
        from . import sifpc
        return "mobile" if sifpc.is_le_fore(zif_buf) else "wii"
    if _is_le_prefixed(zig_buf) or _is_le_prefixed(zif_buf):
        return "pc"
    if _is_be_prefixed(zif_buf) and zifmod.find_textures(zif_buf):
        return "x360"
    return "ps3"


# ----------------------------------------------------------------------------- X360 tiling
def tile(blocks, bytes_per_block, size):
    """Inverse of x360.untile: (h, w, bpb) uint8 blocks -> tiled byte string of `size` bytes."""
    hb, wb = blocks.shape[:2]
    pw, ph = (wb + 31) // 32 * 32, (hb + 31) // 32 * 32
    log2 = bytes_per_block.bit_length() - 1
    off = x360._tiled_offsets(pw, ph, log2)[:hb, :wb]
    out = np.zeros(size, np.uint8)
    idx = off[..., None] + np.arange(bytes_per_block)[None, None, :]
    out[idx] = blocks
    return out


def x360_encode_level(rgba, fmt, endian, size):
    h, w = rgba.shape[:2]
    if fmt == x360.FMT_8888:
        px = np.ascontiguousarray(rgba[..., [2, 1, 0, 3]])
        data = tile(px, 4, size)
    else:
        from . import ps3stz
        base = {x360.FMT_DXT1: 0x86, x360.FMT_DXT3: 0x87, x360.FMT_DXT5: 0x88}[fmt]
        bpb = 8 if base == 0x86 else 16
        raw = np.frombuffer(ps3stz.encode_dxt(np.ascontiguousarray(rgba), base), np.uint8).reshape(h // 4, w // 4, bpb)
        data = tile(raw, bpb, size)
    return x360.swap_endian(data.tobytes(), endian).tobytes()   # the endian swaps are involutions


# ----------------------------------------------------------------------------- per-platform readers
# Each reader returns (entries, gpu) where gpu is a bytearray holding the editable GPU data and every
# entry is a dict: label, width, height, mips, name, decode() -> RGBA|None, encode(rgba) -> bytes|None,
# offset (into gpu), note (why it is read-only, or None)

def _pc(zif_buf, zig_buf):
    zig = bytearray(zig_buf)
    prefix = 4 if _is_le_prefixed(zig_buf) else 0
    entries = []
    for t in zifmod.pc_textures(zif_buf, zig_buf):
        e = dict(label=FMT_LABEL[t["fmt"]], width=t["width"], height=t["height"], mips=t["mips"], name="",
                 offset=t["zig_offset"] + 128 + prefix, note=None)
        if t["cube"]:
            e["note"] = "cube map"
        e["size"] = len(t["data"])
        e["_t"] = t
        entries.append(e)
    for e in entries:
        t = e.pop("_t")
        e["decode"] = (lambda t=t: np.ascontiguousarray(sp3._decode_level(t["data"], t["fmt"], t["width"], t["height"])))
        e["encode"] = (lambda img, t=t: sp3._encode_face(img, t))
    return entries, zig


def _ps3(zif_buf, zig_buf):
    raw = zifmod.ps3_load(zif_buf)
    gpu = bytearray(zifmod.ps3_load(zig_buf))
    entries = []
    for t in zifmod.ps3_find_textures(raw, gpu):
        base = t["fmt"] & 0x9F
        tt = dict(fmt=t["fmt"], width=t["width"], height=t["height"], mips=t["mips"])
        size = sum(n for _, _, n in sp3._mip_sizes(tt))
        e = dict(label=FMT_LABEL.get(base, "0x%02x" % t["fmt"]), width=t["width"], height=t["height"], mips=t["mips"], name="",
                 offset=t["offset"], size=size, note=None)
        if t["entry"] + 0x1C <= len(raw) and raw[t["entry"] + 3]:
            e["note"] = "cube map"
        elif t["offset"] + size > len(gpu):
            e["note"] = "data outside the .zig"
        e["decode"] = (lambda e=e, tt=tt: np.ascontiguousarray(sp3._decode_level(bytes(gpu[e["offset"]:e["offset"] + e["size"]]), tt["fmt"], tt["width"], tt["height"])))
        e["encode"] = (lambda img, tt=tt: sp3._encode_face(img, tt))
        entries.append(e)
    return entries, gpu


def _x360_levels(t, mips):
    """[(w, h, offset, size)] of the mip levels whose layout is known (contiguous, 32-block aligned)."""
    out = []
    w, h = t["width"], t["height"]
    off = 0
    for l in range(mips):
        lw, lh = max(1, w >> l), max(1, h >> l)
        if l and min(lw, lh) < 32:
            break
        size = zifmod.base_level_bytes(dict(fmt=t["fmt"], width=lw, height=lh))
        out.append((lw, lh, off, size))
        off += size
    return out


def _x360(zif_buf, zig_buf):
    gpu = bytearray(zig_buf)
    prefix = 4 if _is_be_prefixed(zig_buf) else 0
    entries = []
    for t in zifmod.find_textures(zif_buf):
        d4 = struct.unpack(">I", zif_buf[t["entry"] + 44:t["entry"] + 48])[0]
        mips = ((d4 >> 6) & 15) + 1
        name = zifmod.FMT_NAME.get(t["fmt"], "0x%02x" % t["fmt"])
        o = t["offset"] + prefix
        base = zifmod.base_level_bytes(t)
        e = dict(label=name, width=t["width"], height=t["height"], mips=mips, name="", offset=o, size=base, note=None)
        if t["fmt"] not in zifmod.FMT_NAME:
            e["note"] = "unsupported format"
        elif o + base > len(gpu):
            e["note"] = "data outside the .zig"
        else:
            if mips > 1 and t["mip_offset"] != base:
                levels = _x360_levels(t, 1)      # unusual mip layout: only the base level is rewritten
            else:
                levels = _x360_levels(t, mips)
            levels = [lv for lv in levels if o + lv[2] + lv[3] <= len(gpu)]
            e["levels"] = levels
            e["decode"] = (lambda t=t, o=o, base=base: np.ascontiguousarray(
                x360.decode_texture(bytes(gpu[o:o + base]), t["fmt"], t["endian"], t["width"], t["height"])))

            def enc(img, t=t, levels=levels):
                out = bytearray()
                for lw, lh, off, size in levels:
                    out += x360_encode_level(_box(img, lw, lh), t["fmt"], t["endian"], size)
                return bytes(out)
            e["encode"] = enc
        entries.append(e)
    return entries, gpu


_WII_NAMES = {0x0: "I4", 0xE: "CMPR", 0x6: "RGBA8"}


def _wii_level_size(fmt, w, h):
    if fmt == 0x6:
        return (w + 3) // 4 * 4 * ((h + 3) // 4 * 4) * 4
    return (w + 7) // 8 * 8 * ((h + 7) // 8 * 8) // 2


def _wii(sif_buf, sig_buf):
    from . import sif as sifmod
    model = sifmod.load(sif_buf, sig_buf, platform="wii")
    gpu = bytearray(model.sig)
    seen = {}
    for fo in model.forests:
        for t in fo.textures.values():
            seen.setdefault(t.data_offset, t)
    entries = []
    for off, t in sorted(seen.items()):
        name = _WII_NAMES.get(t.fmt, "0x%X" % t.fmt)
        levels = []
        pos = 0
        for l in range(t.mips):
            lw, lh = max(1, t.width >> l), max(1, t.height >> l)
            n = _wii_level_size(t.fmt, lw, lh)
            levels.append((lw, lh, pos, n))
            pos += n
        e = dict(label=name, width=t.width, height=t.height, mips=t.mips, name=os.path.splitext(t.name)[0], offset=off, size=pos, note=None)
        if t.fmt not in _WII_NAMES:
            e["note"] = "unsupported format %s" % name
        elif t.width < 8 or t.height < 8:
            e["note"] = "too small"
        elif off + pos > len(gpu):
            e["note"] = "data outside the .sig"
        else:
            e["decode"] = (lambda t=t: sifmod._decode_wii_texture(model, t))

            def enc(img, t=t, levels=levels):
                out = bytearray()
                for lw, lh, _, n in levels:
                    lv = _box(img, lw, lh)
                    if t.fmt == 0x6:
                        pw, ph = (lw + 3) // 4 * 4, (lh + 3) // 4 * 4
                        lv = np.pad(lv, ((0, ph - lh), (0, pw - lw), (0, 0)), mode="edge")
                        d = gx.encode_rgba8(np.ascontiguousarray(lv))
                    else:
                        pw, ph = (lw + 7) // 8 * 8, (lh + 7) // 8 * 8
                        lv = np.pad(lv, ((0, ph - lh), (0, pw - lw), (0, 0)), mode="edge")
                        if t.fmt == 0xE:
                            d = gx.encode_cmpr(np.ascontiguousarray(lv))
                        else:
                            g = (lv[..., 0].astype(np.int32) * 77 + lv[..., 1] * 150 + lv[..., 2] * 29) >> 8
                            d = gx.encode_i4(g.astype(np.uint8))
                    if len(d) != n:
                        raise ModelTexError("internal size mismatch on mip %d" % l)
                    out += d
                return bytes(out)
            e["encode"] = enc
        entries.append(e)
    return entries, gpu


def _mobile(sif_buf, sig_buf):
    """Mobile (iOS / Android) .sif/.sig: the textures are DDS files (DXT1/3/5 or uncompressed RGBA8) inside the .sig."""
    from . import sifpc
    model = sifpc.load(sif_buf, sig_buf)
    gpu = bytearray(model.sig)
    seen = {}
    for fo in model.forests:
        for t in fo.textures.values():
            seen.setdefault(t.data_offset, t)
    entries = []
    for off, t in sorted(seen.items()):
        if not t.fmt:
            continue
        label = {0x86: "DXT1", 0x87: "DXT3", 0x88: "DXT5", 0x99: "RGBA8"}[t.fmt]
        levels, pos = [], 0
        for l in range(t.mips):
            lw, lh = max(1, t.width >> l), max(1, t.height >> l)
            if t.fmt == 0x99:
                n = lw * lh * 4
            else:
                n = max(1, lw // 4) * max(1, lh // 4) * (8 if t.fmt == 0x86 else 16)
            levels.append((lw, lh, n))
            pos += n
        base = off + 128
        e = dict(label=label, width=t.width, height=t.height, mips=t.mips, name=os.path.splitext(t.name)[0], offset=base, size=pos, note=None)
        if getattr(t, "cube", False):
            e["note"] = "cube map"
        elif t.width < 4 or t.height < 4:
            e["note"] = "too small"
        elif base + pos > len(gpu):
            e["note"] = "data outside the .sig"
        else:
            e["decode"] = (lambda t=t: sifpc.decode_texture(model, t))

            def enc(img, t=t, levels=levels):
                out = bytearray()
                for lw, lh, n in levels:
                    lv = np.ascontiguousarray(_box(img, lw, lh))
                    if t.fmt == 0x99:
                        d = lv.tobytes()
                    else:
                        d = sp3._encode_level(lv, t.fmt)
                    if len(d) != n:
                        raise ModelTexError("internal size mismatch (%d, expected %d)" % (len(d), n))
                    out += d
                return bytes(out)
            e["encode"] = enc
        entries.append(e)
    return entries, gpu


def load(zif_buf, zig_buf, platform="auto", ext=".zif"):
    """Return (platform, entries, gpu_bytearray)."""
    if platform == "auto":
        platform = detect_platform(zif_buf, zig_buf, ext)
    fn = {"pc": _pc, "x360": _x360, "ps3": _ps3, "wii": _wii, "mobile": _mobile}.get(platform)
    if not fn:
        raise ModelTexError("unknown platform %r (use pc, x360, ps3 or wii)" % platform)
    entries, gpu = fn(zif_buf, zig_buf)
    return platform, entries, gpu


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", s).strip("_")


def png_name(i, e):
    return "%02d_%s%dx%d_%s.png" % (i, (_safe(e["name"]) + "_") if e["name"] else "", e["width"], e["height"], e["label"])


def info_lines(entries, platform):
    lines = ["%s: %d textures" % (platform, len(entries))]
    for i, e in enumerate(entries):
        lines.append("  tex %2d  %4dx%-4d  %-5s  mips %-2d  @0x%X%s%s" % (i, e["width"], e["height"], e["label"], e["mips"], e["offset"],
                     ("  " + e["name"]) if e["name"] else "", ("  [read-only: %s]" % e["note"]) if e["note"] else ""))
    return lines


# ----------------------------------------------------------------------------- export / import
def export(zif_buf, zig_buf, outdir, platform="auto", ext=".zif", log=None):
    """Write textures/*.png and manifest.txt. Returns the number of PNGs written."""
    platform, entries, gpu = load(zif_buf, zig_buf, platform, ext)
    os.makedirs(os.path.join(outdir, "textures"), exist_ok=True)
    n = 0
    for i, e in enumerate(entries):
        if "decode" not in e or e["note"] in ("data outside the .zig", "data outside the .sig"):
            if log:
                log("skipped texture %d (%s)" % (i, e["note"] or "no data"))
            continue
        try:
            img = e["decode"]()
        except Exception as ex:      # unreadable data: keep going with the others
            if log:
                log("skipped texture %d (%s)" % (i, ex))
            continue
        if img is None:
            if log:
                log("skipped texture %d" % i)
            continue
        Image.fromarray(np.ascontiguousarray(img), "RGBA").save(os.path.join(outdir, "textures", png_name(i, e)))
        n += 1
    with open(os.path.join(outdir, "manifest.txt"), "w") as f:
        f.write("\n".join(info_lines(entries, platform)) + "\n")
    return n


def import_textures(zif_buf, zig_buf, folder, platform="auto", ext=".zif", force=False, log=None):
    """Re-encode the changed PNGs of `folder` (or folder/textures). Returns (new_gpu_bytes, replaced_count)."""
    platform, entries, gpu = load(zif_buf, zig_buf, platform, ext)
    sub = os.path.join(folder, "textures")
    src = sub if os.path.isdir(sub) else folder
    files = {}
    for fn in sorted(os.listdir(src)):
        m = re.match(r"^(\d+)_.*\.png$", fn, re.I)
        if m:
            files[int(m.group(1))] = os.path.join(src, fn)
    replaced = 0
    for i, path in sorted(files.items()):
        if i >= len(entries):
            if log:
                log("ignored %s: no texture %d" % (os.path.basename(path), i))
            continue
        e = entries[i]
        if "encode" not in e or e["note"]:
            if log:
                log("skipped texture %d (%s)" % (i, e["note"] or "unsupported"))
            continue
        img = np.array(Image.open(path).convert("RGBA"))
        if img.shape[1] != e["width"] or img.shape[0] != e["height"]:
            raise ModelTexError("%s must stay %dx%d (got %dx%d)" % (os.path.basename(path), e["width"], e["height"], img.shape[1], img.shape[0]))
        if not force:
            old = e["decode"]()
            if old is not None and np.array_equal(old, img):
                continue
        data = e["encode"](img)
        if len(data) > e["size"] and platform != "x360":
            raise ModelTexError("texture %d: encoded data (%d bytes) does not fit (%d bytes)" % (i, len(data), e["size"]))
        o = e["offset"]
        gpu[o:o + len(data)] = data
        replaced += 1
        if log:
            log("replaced texture %d (%dx%d %s, %d mips)" % (i, e["width"], e["height"], e["label"], e["mips"]))
    return bytes(gpu), replaced


def _read(p):
    with open(p, "rb") as f:
        return f.read()


def import_files(info_path, gpu_path, folder, out_path, platform="auto", force=False, log=None):
    """File-level import: writes the patched GPU file (.zig / .sig) to out_path in the same container form
    as the input (a compressed PS3 .zig stays compressed).  Returns the number of replaced textures."""
    from . import ps3z
    ext = os.path.splitext(info_path)[1]
    zif_buf, zig_buf = _read(info_path), _read(gpu_path)
    plat = detect_platform(zif_buf, zig_buf, ext) if platform == "auto" else platform
    new, n = import_textures(zif_buf, zig_buf, folder, plat, ext, force, log)
    if plat == "ps3":
        raw = zifmod.ps3_load(zig_buf)
        if raw is zig_buf or raw == zig_buf:
            pass                                            # raw data
        elif raw == zig_buf[4:] and _is_be_prefixed(zig_buf):
            new = ps3z.with_length_prefix(new)              # 'u32 length + data'
        else:
            new = ps3z.compress(new)                        # compressed container
    if n or out_path != gpu_path:
        with open(out_path, "wb") as f:
            f.write(new if n else zig_buf)
    return n
