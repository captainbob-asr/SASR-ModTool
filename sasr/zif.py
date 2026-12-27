"""Xbox 360 .zif (info) + .zig (GPU data) pairs, as used for Sonic & SEGA All-Stars Racing characters.

.zif : u32 length, then tagged blocks (tag, size, size2, 0x44332211): FORE (main data), RELO, LOGC, TRAL ...
.zig : u32 length, then raw GPU data (index/vertex buffers and tiled textures).
Texture entries inside FORE are 15 dwords:
  [3][1][0][0][0][0xffff0000][0xffff0000] + 6-dword Xenos fetch constant + [data offset into .zig][pointer]
"""
import os
import re
import struct

import numpy as np
from PIL import Image

from . import x360

MARKER = 0x44332211
_SIG = struct.pack(">7I", 3, 1, 0, 0, 0, 0xFFFF0000, 0xFFFF0000)


def read_blocks(zif):
    """Return [(offset, tag, size, size2)] for the blocks of a .zif."""
    total = struct.unpack(">I", zif[:4])[0]
    out = []
    o = 4
    while o + 16 <= len(zif):
        tag = zif[o:o + 4]
        size, size2, marker = struct.unpack(">III", zif[o + 4:o + 16])
        if marker != MARKER or size < 16 or o + size > len(zif):
            break
        out.append((o, tag.decode("latin-1"), size, size2))
        o += size
    return out


def find_textures(zif):
    """Return list of dicts for every texture entry found."""
    res = []
    prev = -1
    group = 0
    second_base = struct.unpack(">I", zif[0x34:0x38])[0]  # FORE header: start of the second texture group
    for m in re.finditer(re.escape(_SIG), zif):
        o = m.start()
        w = struct.unpack(">15I", zif[o:o + 60]) if o + 60 <= len(zif) else None
        if not w:
            continue
        d0, d1, d2 = w[7:10]
        fmt, endian = d1 & 63, (d1 >> 6) & 3
        W, H = (d2 & 0x1FFF) + 1, ((d2 >> 13) & 0x1FFF) + 1
        if w[13] < prev and group == 0:
            group = 1  # offsets restart: second group is relative to second_base
        prev = w[13]
        res.append(dict(group=group, entry=o, fmt=fmt, endian=endian, width=W, height=H, offset=w[13] + (second_base if group else 0), rel_offset=w[13],
                        pitch=((d0 >> 22) & 0x1FF) * 32, tiled=d0 >> 31, mip_offset=(w[12] >> 12) << 12))
    return res


FMT_NAME = {0x06: "A8R8G8B8", 0x12: "DXT1", 0x13: "DXT3", 0x14: "DXT5"}


def base_level_bytes(t):
    fmt, W, H = t["fmt"], t["width"], t["height"]
    if fmt == x360.FMT_8888:
        return ((W + 31) // 32 * 32) * ((H + 31) // 32 * 32) * 4
    bpb = 8 if fmt == x360.FMT_DXT1 else 16
    return ((W // 4 + 31) // 32 * 32) * ((H // 4 + 31) // 32 * 32) * bpb


def extract(zif_bytes, zig_bytes, outdir, log=None):
    """Write blocks/, textures/*.png and manifest.txt. Returns number of textures written."""
    gpu = zig_bytes[4:]
    os.makedirs(os.path.join(outdir, "blocks"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "textures"), exist_ok=True)
    for o, tag, size, size2 in read_blocks(zif_bytes):
        with open(os.path.join(outdir, "blocks", "%06x_%s.bin" % (o, tag)), "wb") as f:
            f.write(zif_bytes[o:o + size])
    lines = ["# index  format  size  zig_offset  zif_entry_offset"]
    n = 0
    for i, t in enumerate(find_textures(zif_bytes)):
        name = FMT_NAME.get(t["fmt"], "0x%02x" % t["fmt"])
        lines.append("%02d  %s  %dx%d  0x%x  0x%x" % (i, name, t["width"], t["height"], t["offset"], t["entry"]))
        if t["fmt"] not in FMT_NAME or t["offset"] + base_level_bytes(t) > len(gpu):
            if log:
                log("skipped texture %d (%s, offset 0x%x)" % (i, name, t["offset"]))
            continue
        data = gpu[t["offset"]:t["offset"] + base_level_bytes(t)]
        img = x360.decode_texture(data, t["fmt"], t["endian"], t["width"], t["height"])
        Image.fromarray(np.ascontiguousarray(img), "RGBA").save(
            os.path.join(outdir, "textures", "%02d_%dx%d_%s.png" % (i, t["width"], t["height"], name)))
        n += 1
    with open(os.path.join(outdir, "manifest.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return n


# ------------------------------------------------------------------ PS3
_GCM_DXT = {0x86: (x360.FMT_DXT1, 8, "DXT1"), 0x87: (x360.FMT_DXT3, 16, "DXT3"), 0x88: (x360.FMT_DXT5, 16, "DXT5")}


def ps3_load(buf):
    """Accept a PS3 compressed file, a raw decompressed one, or the 'u32 length + data' form; return raw data."""
    from . import ps3z
    if buf[:4] in (b"FORE",):
        return buf
    if len(buf) >= 8 and struct.unpack(">I", buf[:4])[0] == len(buf) - 4:
        return buf[4:]
    try:
        return ps3z.decompress(buf)
    except ps3z.Ps3zError:
        return buf          # not compressed: raw decompressed data (e.g. a .zig)


def ps3_find_textures(zif, gpu=None):
    """Find GCM texture descriptors: 24-byte CellGcmTexture + [u32 data offset into .zig][u32 pointer].

    With gpu (the decompressed .zig) the data offsets are checked against the pixel data and corrected
    (see ps3_fix_offsets): in the PS3 prototype files many descriptors point 0x17000 bytes before their data."""
    res = []
    pow2 = {1 << i for i in range(2, 13)}
    for o in range(0, len(zif) - 32, 4):
        f, mip, dim, cube, remap, w, h, dep, loc, _pad, pitch, off = struct.unpack(">BBBBIHHHBBII", zif[o:o + 24])
        if (f & 0x9F) in (0x85, 0x86, 0x87, 0x88) and 1 <= mip <= 13 and dim == 2 and cube in (0, 1) \
                and w in pow2 and h in pow2 and dep == 1 and loc in (0, 1) and remap == 0xAAE4:
            res.append(dict(entry=o, fmt=f, mips=mip, cube=cube, width=w, height=h,
                            offset=struct.unpack(">I", zif[o + 0x18:o + 0x1C])[0]))
    if gpu is not None:
        ps3_fix_offsets(res, gpu)
    return res


_DXT_KIND = {0x86: (x360.FMT_DXT1, 8), 0x87: (x360.FMT_DXT3, 16), 0x88: (x360.FMT_DXT5, 16)}


def _ps3_cost(gpu, off, t, rows=8):
    """Roughness (mean neighbour difference) of a few block rows of the top mip at 'off', taken at 1/4, 1/2 and
    3/4 of the height.  Real images are smooth (small); misplaced data is noise (large).  Windows without
    contrast (flat fill) say nothing and are ignored; 999 when no window has any contrast."""
    kind, bpb = _DXT_KIND[t["fmt"] & 0x9F]
    bw, bh = t["width"] // 4, t["height"] // 4
    vals = []
    for q in (1, 2, 3):
        n = min(rows, bh)
        r0 = min(bh - n, max(0, bh * q // 4 - n // 2))
        a = off + r0 * bw * bpb
        if off < 0 or a + n * bw * bpb > len(gpu):
            return 999.0
        blocks = np.frombuffer(gpu[a:a + n * bw * bpb], dtype=np.uint8).reshape(n, bw, bpb).copy()
        img = x360.decode_dxt(blocks, kind)[..., :3].astype(np.int32)
        if img.std() < 12:
            continue
        vals.append(float(np.abs(np.diff(img, axis=0)).mean() + np.abs(np.diff(img, axis=1)).mean()))
    return sum(vals) / len(vals) if vals else 999.0


def _ps3_mipcost(gpu, off, t, n=8):
    """How well mip 1 (which follows mip 0 directly) matches a 2x down-scale of mip 0 around 1/4, 1/2, 3/4 of the
    height.  Unlike the roughness this is sensitive to a start that is off by whole rows; 999 when unusable."""
    kind, bpb = _DXT_KIND[t["fmt"] & 0x9F]
    bw, bh = t["width"] // 4, t["height"] // 4
    if t["mips"] < 2 or bw < 4 or bh < 4:
        return 999.0
    o1 = off + bw * bh * bpb
    w1 = max(1, t["width"] // 2) // 4
    vals = []
    for q in (1, 2, 3):
        r0 = max(0, bh * q // 4 - n // 2) // 2 * 2
        if r0 + n > bh:
            continue
        a0, a1 = off + r0 * bw * bpb, o1 + (r0 // 2) * w1 * bpb
        if off < 0 or a0 + n * bw * bpb > len(gpu) or a1 + (n // 2) * w1 * bpb > len(gpu):
            return 999.0
        m0 = x360.decode_dxt(np.frombuffer(gpu[a0:a0 + n * bw * bpb], np.uint8).reshape(n, bw, bpb).copy(), kind)[..., :3].astype(np.float32)
        m1 = x360.decode_dxt(np.frombuffer(gpu[a1:a1 + (n // 2) * w1 * bpb], np.uint8).reshape(n // 2, w1, bpb).copy(), kind)[..., :3].astype(np.float32)
        d0 = m0.reshape(m0.shape[0] // 2, 2, m0.shape[1] // 2, 2, 3).mean(axis=(1, 3))
        if d0.std() < 12 or d0.shape != m1.shape:
            continue
        vals.append(float(np.abs(d0 - m1).mean()))
    return sum(vals) / len(vals) if vals else 999.0


def _flat(gpu, off, t):
    """True when the top mip at 'off' has no contrast at all in any of the sample windows (nothing to judge)."""
    return _ps3_cost(gpu, off, t) == 999.0 and _ps3_mipcost(gpu, off, t) == 999.0


def ps3_fix_offsets(texs, gpu, log=None):
    """Correct the data offsets of PS3 texture descriptors in place (adds t['shift'], t['desc_offset']).

    The prototype .zig files hold some data (0x17000 bytes in the Shadow prototype) that the descriptor offsets
    do not count, so the textures after it sit at 'offset + shift'.  Misplaced data looks like noise, so the
    shifts are found from the pixel data: the shift that turns the most big textures into smooth images wins
    (a wrong shift lands on other textures' data for one or two of them at most), then the next one for the
    textures it left over; each texture finally takes the candidate that fits it best.  Flat textures can't
    tell and keep the shift of the texture before them."""
    GOOD = 12.0
    for t in texs:
        t["desc_offset"] = t["offset"]
        t["shift"] = 0
    dxt = [t for t in texs if (t["fmt"] & 0x9F) in _DXT_KIND and not t.get("cube")]
    if not dxt:
        return texs
    c0 = {id(t): _ps3_cost(gpu, t["offset"], t) for t in dxt}
    if all(c <= GOOD or c == 999.0 for c in c0.values()):
        return texs                                                    # descriptors already fit the data
    big = sorted([t for t in dxt if t["width"] >= 128 and t["height"] >= 128],
                 key=lambda t: -t["width"] * t["height"])[:6]
    grid = list(range(-0x100000, 0x300001, 0x1000))
    cost = {id(t): {s: _ps3_cost(gpu, t["offset"] + s, t, rows=4) for s in grid} for t in big}
    cands, left = [], list(big)
    for _ in range(4):
        if not left:
            break
        cnt = {s: sum(1 for t in left if cost[id(t)][s] < GOOD) for s in grid}
        sbest = max(grid, key=lambda s: (cnt[s], -abs(s)))
        if cnt[sbest] < (2 if len(big) > 2 else 1):
            break
        shift = sbest
        hit = [t for t in left if cost[id(t)][sbest] < GOOD]
        # a start that is off by some rows still looks smooth; the mip chain pins it down
        sc = []
        for sh in range(sbest - 0x2000, sbest + 0x2001, 0x80):
            m = [_ps3_mipcost(gpu, t["offset"] + sh, t) for t in left]
            m = [x for x in m if x != 999.0]
            if m:
                sc.append((sum(m) / len(m), sh))
        if sc:
            shift = min(sc)[1]
        cands.append(shift)
        left = [t for t in left if cost[id(t)][sbest] >= GOOD]
    if log:
        log("PS3 texture data shifts: %s" % ", ".join("0x%x" % s for s in cands))
    if not cands:
        return texs
    if 0 not in cands:
        cands.append(0)
    # extra data only ever adds up, so the shift never decreases from one texture to the next: pick the best
    # non-decreasing path (a change costs a little; evidence-free textures cost nothing).
    cands = sorted(cands)
    INF = float("inf")
    emit = []
    for t in texs:
        row = []
        for sh in cands:
            if (t["fmt"] & 0x9F) not in _DXT_KIND:
                row.append(0.0)
                continue
            o = t["desc_offset"] + sh
            m, r = _ps3_mipcost(gpu, o, t), _ps3_cost(gpu, o, t)
            if m != 999.0:
                row.append(m)                               # strongest evidence: the mip chain lines up
            elif r != 999.0 and r <= GOOD:
                row.append(6.0 + r)                         # only smoothness
            else:
                row.append(0.0 if all(_flat(gpu, t["desc_offset"] + c, t) for c in cands) else 20.0)
        emit.append(row)
    n, k = len(texs), len(cands)
    dp = [[INF] * k for _ in range(n)]
    back = [[0] * k for _ in range(n)]
    for j in range(k):
        dp[0][j] = emit[0][j]
    for i in range(1, n):
        for j in range(k):
            for jp in range(j + 1):
                c = dp[i - 1][jp] + (3.0 if jp != j else 0.0)
                if c < dp[i][j]:
                    dp[i][j], back[i][j] = c, jp
            dp[i][j] += emit[i][j]
    j = min(range(k), key=lambda x: dp[n - 1][x])
    for i in range(n - 1, -1, -1):
        texs[i]["shift"] = cands[j]
        texs[i]["offset"] = texs[i]["desc_offset"] + cands[j]
        j = back[i][j]
    return texs


def ps3_extract(zif_buf, zig_buf, outdir, log=None):
    """Extract base-level PNGs of every DXT texture of a PS3 .zif/.zig pair. Returns count."""
    zif_raw, gpu = ps3_load(zif_buf), ps3_load(zig_buf)
    os.makedirs(os.path.join(outdir, "textures"), exist_ok=True)
    lines = ["# index  format  size  mips  zig_offset  zif_entry_offset"]
    n = 0
    for i, t in enumerate(ps3_find_textures(zif_raw, gpu)):
        info = _GCM_DXT.get(t["fmt"])
        name = info[2] if info else "0x%02x" % t["fmt"]
        lines.append("%02d  %s  %dx%d  %d  0x%x  0x%x" % (i, name, t["width"], t["height"], t["mips"], t["offset"], t["entry"]))
        if not info:
            if log:
                log("skipped texture %d: format 0x%02x (not DXT) is not supported yet" % (i, t["fmt"]))
            continue
        kind, bpb, _ = info
        size = (t["width"] // 4) * (t["height"] // 4) * bpb
        if t["offset"] + size > len(gpu):
            if log:
                log("skipped texture %d: data outside .zig" % i)
            continue
        blocks = np.frombuffer(gpu[t["offset"]:t["offset"] + size], dtype=np.uint8).reshape(t["height"] // 4, t["width"] // 4, bpb)
        img = x360.decode_dxt(blocks, kind)
        Image.fromarray(np.ascontiguousarray(img), "RGBA").save(
            os.path.join(outdir, "textures", "%02d_%dx%d_%s.png" % (i, t["width"], t["height"], name)))
        n += 1
    with open(os.path.join(outdir, "manifest.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return n


# ------------------------------------------------------------------ PC -> PS3 textures
def _le_load(buf):
    """PC (little-endian) .zif/.zig: 'u32 length + data' (or already raw)."""
    if len(buf) >= 4 and struct.unpack("<I", buf[:4])[0] == len(buf) - 4:
        return buf[4:]
    return buf


_DDS_FOURCC = {b"DXT1": 0x86, b"DXT3": 0x87, b"DXT5": 0x88}
_BLOCK = {0x86: 8, 0x87: 16, 0x88: 16}


def pc_textures(zif_pc, zig_pc):
    """Return the PC textures as dicts (fmt = GCM format code, width, height, mips, cube, data = raw payload
    in the PC/DDS order: face-major, each face a full mip chain).  Textures are stored in the .zig as
    complete DDS files; the .zif holds a table of 16-byte entries (name ptr, 0, .zig offset, 0)."""
    zif, zig = _le_load(zif_pc), _le_load(zig_pc)
    offs = [m.start() for m in re.finditer(b"DDS ", zig)]
    res = []
    for o in offs:
        if zig[o + 4:o + 8] != struct.pack("<I", 124):
            continue
        h = zig[o:o + 128]
        H, W, _, _, mips = struct.unpack("<5I", h[12:32])
        caps2 = struct.unpack("<I", h[112:116])[0]
        cube = 1 if caps2 & 0x200 else 0
        fcc = h[84:88]
        if fcc not in _DDS_FOURCC:
            raise ValueError("PC texture at 0x%x uses unsupported pixel format %r (only DXT1/3/5 so far)" % (o - 0, fcc))
        fmt = _DDS_FOURCC[fcc]
        mips = max(1, mips)
        face = sum(max(1, (max(1, W >> l) + 3) // 4) * max(1, (max(1, H >> l) + 3) // 4) * _BLOCK[fmt] for l in range(mips))
        n = face * (6 if cube else 1)
        res.append(dict(fmt=fmt, width=W, height=H, mips=mips, cube=cube, face=face, data=zig[o + 128:o + 128 + n], zig_offset=o))
    return res


def _align(n, a):
    return (n + a - 1) // a * a


def pc_to_ps3_textures(ps3_zif_buf, ps3_zig_buf, pc_zif_buf, pc_zig_buf, log=None):
    """Replace the textures of a PS3 .zif/.zig pair with the textures of a PC pair.
    Returns (new_zif_raw, new_zig_raw) (decompressed, no length prefix)."""
    zif = bytearray(ps3_load(ps3_zif_buf))
    zig = ps3_load(ps3_zig_buf)
    from . import sp3
    slots = ps3_find_textures(bytes(zif), zig)
    pcs = pc_textures(pc_zif_buf, pc_zig_buf)
    if len(slots) != len(pcs):
        raise ValueError("the PS3 file has %d textures but the PC file has %d; the counts must match "
                         "(adding or removing texture slots is not supported yet)" % (len(slots), len(pcs)))

    def old_size(s):
        n = sum(x[2] for x in sp3._mip_sizes(dict(fmt=s["fmt"], width=s["width"], height=s["height"], mips=s["mips"])))
        return _align(n * (6 if zif[s["entry"] + 3] else 1), 0x80)

    # Retail layout: the textures are the whole tail of the .zig, so it can be rebuilt from the first texture on.
    # Prototype layout: other data (vertex buffers...) sits between the textures and the descriptors carry a
    # shift; rebuilding would move that data and the game freezes.  Then every texture is written in place when
    # it fits its old slot, otherwise appended at the end, and nothing else moves.
    order = sorted(slots, key=lambda x: x["offset"])
    tail_only = all(s["shift"] == 0 for s in slots) and all(
        order[i]["offset"] + old_size(order[i]) >= order[i + 1]["offset"] for i in range(len(order) - 1))
    if not tail_only:
        out = bytearray(zig)
        for s, t in zip(slots, pcs):
            e = s["entry"]
            n_faces = 6 if t["cube"] else 1
            blob = bytearray()
            for f in range(n_faces):
                blob += t["data"][f * t["face"]:(f + 1) * t["face"]] if t["cube"] else t["data"]
                blob += b"\0" * (_align(len(blob), 0x80) - len(blob))
            if len(blob) <= old_size(s) and bool(t["cube"]) == bool(zif[e + 3]):
                off = s["offset"]
                out[off:off + len(blob)] = blob
                field = s["desc_offset"]
            else:
                out += b"\0" * (_align(len(out), 0x80) - len(out))
                off = len(out)
                out += blob
                field = off - s["shift"]
            zif[e] = _DDS_FOURCC_TO_GCM(t["fmt"], zif[e])
            zif[e + 1] = t["mips"]
            zif[e + 3] = t["cube"]
            struct.pack_into(">HH", zif, e + 8, t["width"], t["height"])
            struct.pack_into(">I", zif, e + 0x18, field)
            if log:
                log("texture %dx%d fmt 0x%02x mips %d -> 0x%x (%s)" % (t["width"], t["height"], t["fmt"], t["mips"], off,
                                                                  "in place" if field == s["desc_offset"] else "appended"))
        out += b"\0" * (_align(len(out), 0x10000) - len(out))
        return bytes(zif), bytes(out)
    start = min(s["offset"] for s in slots)
    out = bytearray(zig[:start])
    for s, t in zip(slots, pcs):
        e = s["entry"]
        out += b"\0" * (_align(len(out), 0x80) - len(out))
        off = len(out)
        if t["cube"]:
            for f in range(6):
                out += t["data"][f * t["face"]:(f + 1) * t["face"]]
                out += b"\0" * (_align(len(out), 0x80) - len(out))
        else:
            out += t["data"]
        old_fmt = zif[e]
        zif[e] = _DDS_FOURCC_TO_GCM(t["fmt"], old_fmt)
        zif[e + 1] = t["mips"]
        zif[e + 3] = t["cube"]
        struct.pack_into(">HH", zif, e + 8, t["width"], t["height"])
        struct.pack_into(">I", zif, e + 0x18, off)
        if log:
            log("texture %dx%d fmt 0x%02x mips %d%s -> 0x%x" % (t["width"], t["height"], t["fmt"], t["mips"], " cube" if t["cube"] else "", off))
    out += b"\0" * (_align(len(out), 0x10000) - len(out))
    return bytes(zif), bytes(out)


def _DDS_FOURCC_TO_GCM(fmt, old):
    return fmt | (old & 0x60)
