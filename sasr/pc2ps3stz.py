"""Convert a PC (or Arcade) .stz (little-endian blocks, DDS textures inline in PTEX) to a PS3 .stz.

The inverse of x360pc:  all blocks except PTEX use the same layouts on both platforms, so they are converted
field by field (swap the 32-bit words / 16-bit pairs, keep tags, colour bytes and string data).
PTEX is rebuilt in the PS3 layout: sprites become (ref, hash, 4 corners in *pixels*), every atlas gets a
GCM texture descriptor and its pixels go into the separate texture slot (slot 5) as linear DXT / ARGB8.
"""
import struct
import zlib

import numpy as np

from . import stz, x360pc
from .x360pc import _s16, _s32, _words, ConvertError

MARKER_BE = b"\x44\x33\x22\x11"
PC_MARKER = b"\x11\x22\x33\x44"
TEX_ALIGN = 0x80
REMAP = 0xAAE4


def _hdr(tag, size, size2):
    return tag + struct.pack(">II", size, size2) + MARKER_BE


# ------------------------------------------------------------------ simple blocks (LE -> BE)
def conv_scne(body):
    return _s32(body)


def conv_text(body):
    n = struct.unpack("<I", body[8:12])[0]
    offs = [struct.unpack("<I", body[12 + 8 * k + 4:12 + 8 * k + 8])[0] for k in range(n)]
    start = min(offs) if offs else len(body)
    return _s32(body[:start]) + body[start:]


def conv_kfrm(body):
    n = struct.unpack("<I", body[:4])[0]
    out = bytearray(body)
    out[:4] = struct.pack(">I", n)
    ents = []
    for k in range(n):
        o = 4 + 20 * k
        h, off, cnt, kind = struct.unpack("<IIHH", body[o:o + 12])
        ents.append((off, cnt, kind))
        out[o:o + 20] = struct.pack(">IIHH", h, off, cnt, kind) + _s32(body[o + 12:o + 20])
    for off, cnt, kind in ents:
        if kind == 0:
            rs, kinds = 40, ["4", "4", "b", "4", "4", "4", "4", "2", "4", "4"]
        elif kind == 2:
            rs, kinds = 56, ["4", "4", "b", "4", "4", "4", "4", "2", "4", "4", "b", "b", "b", "b"]
        else:
            raise ConvertError("unknown keyframe record kind %d" % kind)
        seg = body[off:off + cnt * rs]
        out[off:off + len(seg)] = _words(seg, kinds)
    return bytes(out)


def conv_objs(body):
    n = struct.unpack("<I", body[8:12])[0]
    out = bytearray(body)
    objs = []
    for k in range(n):
        o = 12 + 16 * k
        h, tag, off, z = struct.unpack("<I4sII", body[o:o + 16])
        objs.append((off, tag))
        out[o:o + 16] = struct.pack(">I", h) + tag + struct.pack(">II", off, z)
    out[0:12] = _s32(body[0:12])
    so = sorted(set(o for o, _ in objs))
    nxt = dict(zip(so, so[1:] + [len(body)]))
    tags = {}
    for off, tag in objs:
        tags.setdefault(off, tag)
    for off in so:
        seg = body[off:nxt[off]]
        if tags[off] == b"TEXT":
            res = _words(seg, ["4"] * 10 + ["2"] + ["4"] * 6)
        else:
            res = _s32(seg)
        out[off:off + len(res)] = res
    return bytes(out)


def conv_font(body):
    n = struct.unpack("<I", body[8:12])[0]
    out = bytearray(body)
    out[0:12] = _s32(body[0:12])
    recs = []
    for k in range(n):
        o = 12 + 32 * k
        r = struct.unpack("<IHHIIIIff", body[o:o + 32])
        recs.append(r)
        out[o:o + 32] = struct.pack(">IHHIIIIff", *r)
    done = set()
    for r in recs:
        a, cnt = r[3], r[1]
        if (a, cnt) not in done and cnt:
            done.add((a, cnt))
            for o in range(a, a + 24 * cnt, 24):
                out[o:o + 24] = _s32(body[o:o + 4]) + _s16(body[o + 4:o + 24])
        a, cnt = r[4], r[2]
        if (a, cnt) not in done and cnt:
            done.add((a, cnt))
            for o in range(a, a + 8 * cnt, 8):
                out[o:o + 8] = _s32(body[o:o + 4]) + _s32(body[o + 4:o + 8])
    return bytes(out)


def conv_relo(rel):
    sz, sz2 = struct.unpack("<II", rel[4:12])
    out = bytearray(rel)
    out[4:16] = struct.pack(">II", sz, sz2) + MARKER_BE
    for k in range((len(rel) - 20) // 8):
        o = 20 + 8 * k
        kind, z, off = struct.unpack("<HHI", rel[o:o + 8])
        out[o:o + 8] = struct.pack(">HHI", kind, z, off)
    return bytes(out)


# ------------------------------------------------------------------ PTEX
def parse_pc_ptex(body):
    """body = block data after the 16-byte header.  Returns (sprites, dds_blobs)."""
    ns, na, tab = struct.unpack("<III", body[:12])
    sprites = []
    for k in range(ns):
        o = 12 + 40 * k
        h = struct.unpack("<I", body[o:o + 4])[0]
        uv = struct.unpack("<8f", body[o + 4:o + 36])
        idx = struct.unpack("<I", body[o + 36:o + 40])[0]
        sprites.append((h, uv, idx))
    blobs = []
    for k in range(na):
        pos, ln = struct.unpack("<II", body[tab + 8 * k:tab + 8 * k + 8])
        blobs.append(body[pos:pos + ln])
    return sprites, blobs


def dds_to_gcm(blob):
    """Return (gcm format byte, width, height, pitch, raw pixel bytes) for a PC DDS atlas."""
    if blob[:4] != b"DDS ":
        raise ConvertError("atlas is not a DDS image")
    h, w = struct.unpack("<II", blob[12:20])
    pf_flags = struct.unpack("<I", blob[80:84])[0]
    fourcc = blob[84:88]
    data = blob[128:]
    if pf_flags & 4:
        fmt = {b"DXT1": 0xC6, b"DXT3": 0xC7, b"DXT5": 0xC8}.get(fourcc)
        if fmt is None:
            raise ConvertError("unsupported DDS format %r" % fourcc)
        size = max(1, w // 4) * max(1, h // 4) * (8 if fmt == 0xC6 else 16)
        return fmt, w, h, 0, data[:size]
    bits = struct.unpack("<I", blob[88:92])[0]
    if bits != 32:
        raise ConvertError("unsupported uncompressed DDS (%d bpp)" % bits)
    px = np.frombuffer(data[:w * h * 4], np.uint8).reshape(-1, 4)[:, ::-1]   # B,G,R,A -> A,R,G,B
    return 0xE5, w, h, w * 4, np.ascontiguousarray(px).tobytes()


def build_ptex(sprites, texs):
    """sprites: [(hash, [8 pixel coords], atlas index)] sorted by hash; texs: [(gcm fmt, w, h, pitch, raw bytes)].
    Returns (block body, relocation offsets, texture slot bytes)."""
    ns, nt = len(sprites), len(texs)
    tex_data, infos = bytearray(), []
    for fmt, w, h, pitch, raw in texs:
        tex_data += b"\0" * ((-len(tex_data)) % TEX_ALIGN)
        infos.append((fmt, w, h, pitch, len(tex_data)))
        tex_data += raw
    base = 0x18 + 40 * ns                    # offset inside the block *including* its 16-byte header
    pair0 = base - 12                        # body-relative address of the first (descriptor ptr, data offset) pair
    desc0 = base + 4 + 8 * nt - 0x10         # body-relative address of the first descriptor
    out = bytearray()
    out += struct.pack(">II", ns, nt)
    for h, pts, idx in sprites:
        out += struct.pack(">II8f", pair0 + 8 * idx, h, *pts)
    out += struct.pack(">I", desc0 - 0x18)
    for k, (fmt, w, h, pitch, off) in enumerate(infos):
        out += struct.pack(">II", desc0 + 24 * k, off)
    for fmt, w, h, pitch, off in infos:
        out += struct.pack(">6I", (fmt << 24) | (1 << 16) | (2 << 8), REMAP, (w << 16) | h, 0x00010000, pitch, 0)
    relo = [8] + [pair0 + 8 * k for k in range(nt)] + [8 + 40 * j for j in range(1, ns + 1)]
    return bytes(out), relo, bytes(tex_data)


def conv_ptex(body):
    sprites, blobs = parse_pc_ptex(body)
    texs = []
    for b in blobs:
        fmt, w, h, pitch, raw = dds_to_gcm(b)
        texs.append((fmt, w, h, pitch, raw))
    out = []
    for h, uv, idx in sprites:
        if idx >= len(texs):
            raise ConvertError("sprite %08X refers to missing atlas %d" % (h, idx))
        W, H = texs[idx][1], texs[idx][2]
        us, vs = uv[0::2], uv[1::2]
        umax, vmax = max(us), max(vs)
        pts = []
        for u, v in zip(us, vs):
            x = int(round(u * W)) - (1 if u == umax and umax > min(us) else 0)
            y = int(round(v * H)) - (1 if v == vmax and vmax > min(vs) else 0)
            pts += [float(x), float(y)]
        out.append((h, pts, idx))
    return build_ptex(out, texs)


def build_relo(tag, offsets):
    body = tag + b"".join(struct.pack(">II", 65536, o) for o in offsets) + b"\0" * 8
    size = stz.align(16 + len(body), 0x40)
    return _hdr(b"RELO", size, len(body)) + body + b"\0" * (size - 16 - len(body))


# ------------------------------------------------------------------ container
def read_pc(buf):
    """Return (list of (tag, size, size2, body, relo_bytes_or_None), slot3_raw, slot4_raw)."""
    if len(buf) < 0x48:
        raise ConvertError("file too small")
    w = struct.unpack("<18I", buf[:0x48])
    slots = []
    for i in range(6):
        off, usize, csize = w[3 * i:3 * i + 3]
        if i == 5:
            slots.append(b"")     # pixel data of Android/iOS files, read by iosstz
        elif csize:
            slots.append(zlib.decompress(buf[off:off + csize]))
        elif usize:
            slots.append(buf[off:off + usize])
        else:
            slots.append(b"")
    if not slots[3] or slots[3][12:16] != PC_MARKER:
        raise ConvertError("not a little-endian PC/Arcade .stz")
    blocks, o = [], 0
    d = slots[3]
    while o + 16 <= len(d):
        tag = d[o:o + 4]
        size, size2 = struct.unpack("<II", d[o + 4:o + 12])
        if d[o + 12:o + 16] != PC_MARKER or size < 16:
            break
        blocks.append((tag, size, size2, d[o + 16:o + size]))
        o += size
    relos, o, r = [], 0, slots[4]
    while o + 16 <= len(r):
        size, size2 = struct.unpack("<II", r[o + 4:o + 12])
        if r[o + 12:o + 16] != PC_MARKER or size < 16:
            break
        relos.append(r[o:o + size])
        o += size
    return blocks, relos


def convert(buf):
    blocks, relos = read_pc(buf)
    data, relo, tex = [], [], b""
    for i, (tag, size, size2, body) in enumerate(blocks):
        if tag == b"PTEX":
            nb, offs, tex = conv_ptex(body)
            size2 = len(nb)
            size = stz.align(size2 + 16, 0x40)
            data.append(_hdr(tag, size, size2) + nb + b"\0" * (size - 16 - size2))
            relo.append(build_relo(b"PTEX", offs))
            continue
        fn = {b"KFRM": conv_kfrm, b"OBJS": conv_objs, b"SCNE": conv_scne, b"FONT": conv_font, b"TEXT": conv_text}.get(tag)
        if fn is None:
            raise ConvertError("unsupported block %s" % tag.decode("latin-1"))
        data.append(_hdr(tag, size, size2) + fn(body))
        relo.append(conv_relo(relos[i]) if i < len(relos) else b"")
    f = stz.StzFile()
    f.slot_raw[3] = b"".join(data)
    f.slot_raw[4] = b"".join(relo)
    f.slot_raw[5] = tex
    return f.build()


# ------------------------------------------------------------------ backfill from a reference PS3 .stz
def _objs_parse(d):
    n = struct.unpack(">I", d[8:12])[0]
    ents = [list(struct.unpack(">I4sII", d[12 + 16 * k:28 + 16 * k])) for k in range(n)]
    return n, ents


def _crop_dxt(raw, w, h, fmt, x0, y0, x1, y1):
    """Block-aligned crop of linear DXT data; returns (bytes, cw, ch, ox, oy) where ox/oy is the pixel origin of the crop."""
    bpb = 8 if fmt == 0xC6 else 16
    bx0, by0 = x0 // 4, y0 // 4
    bx1, by1 = x1 // 4 + 1, y1 // 4 + 1
    rows = []
    for by in range(by0, by1):
        o = (by * (w // 4) + bx0) * bpb
        rows.append(raw[o:o + (bx1 - bx0) * bpb])
    return b"".join(rows), (bx1 - bx0) * 4, (by1 - by0) * 4, bx0 * 4, by0 * 4


def backfill(buf, ref_buf, log=None):
    """Add the TXTR image objects (+ keyframes, sprites) that a reference PS3 .stz has but 'buf' lacks.

    The PS3 game looks elements up by hash, so a converted file that lacks elements the console build
    always carries can crash while loading.  Only simple pointer-free TXTR objects are copied; their sprites
    are cut out of the reference atlases (block aligned, lossless) into one small extra atlas.
    """
    from . import ps3stz
    f = stz.StzFile.parse(buf)
    r = stz.StzFile.parse(ref_buf)
    if not (ps3stz.is_ps3(f) and ps3stz.is_ps3(r)):
        raise ConvertError("both files must be PS3 .stz files")
    fb = {b.tag: b for b in f.blocks}
    rb = {b.tag: b for b in r.blocks}
    for t in ("OBJS", "KFRM", "PTEX"):
        if t not in fb or t not in rb:
            raise ConvertError("missing %s block" % t)
    # ---- what is missing
    fd, rd = fb["OBJS"].data[16:], rb["OBJS"].data[16:]
    fn, fe = _objs_parse(fd)
    rn, re_ = _objs_parse(rd)
    have = {e[0] for e in fe}
    rso = sorted(set(e[2] for e in re_)) + [len(rd)]
    rnext = dict(zip(rso, rso[1:]))
    missing = [e for e in re_ if e[0] not in have]
    new = []
    for h, tag, off, z in missing:
        seg = rd[off:rnext[off]]
        if tag != b"TXTR" or len(seg) != 60:
            if log:
                log("skipped %08X (%s)" % (h, tag.decode("latin-1")))
            continue
        new.append((h, tag, z, seg))
    if not new:
        return buf
    m = len(new)
    # ---- sprites needed
    fsp, ftex, fbase = ps3stz.parse_ptex(ps3stz._ptex(f).data, len(f.slot_raw[5]))
    rsp, rtex, rbase = ps3stz.parse_ptex(ps3stz._ptex(r).data, len(r.slot_raw[5]))
    have_sp = {h for _, h, _ in fsp}
    rsp_by = {h: (ref, pts) for ref, h, pts in rsp}
    need = []
    for h, tag, z, seg in new:
        sh = struct.unpack(">I", seg[:4])[0]
        if sh not in have_sp and sh not in need:
            if sh not in rsp_by:
                raise ConvertError("reference sprite %08X not found" % sh)
            need.append(sh)
    # ---- extra atlas holding cropped sprites (DXT only)
    crops, x = [], 0
    for sh in need:
        ref, pts = rsp_by[sh]
        t = rtex[(ref - (rbase - 12)) // 8]
        if (t.fmt & 0x9F) not in (0x86, 0x87, 0x88):
            raise ConvertError("reference sprite %08X is not on a DXT atlas" % sh)
        xs, ys = pts[0::2], pts[1::2]
        raw = r.slot_raw[5][t.off:t.off + t.size]
        c, cw, ch, ox, oy = _crop_dxt(raw, t.w, t.h, t.fmt & 0x9F | 0x40, int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
        crops.append((sh, c, cw, ch, ox, oy, pts, t.fmt))
    fmts = {c[7] & 0x9F for c in crops}
    if len(fmts) > 1:
        raise ConvertError("mixed DXT formats in the reference sprites")
    fmt = crops[0][7] if crops else 0xC7
    bpb = 8 if (fmt & 0x9F) == 0x86 else 16
    W = sum(c[2] for c in crops)
    H = max(c[3] for c in crops)
    W, H = (W + 3) // 4 * 4, (H + 3) // 4 * 4
    atlas = bytearray(b"\0" * ((W // 4) * (H // 4) * bpb))
    new_sprites, x = [], 0
    for sh, c, cw, ch, ox, oy, pts, _ in crops:
        for by in range(ch // 4):
            o = (by * (W // 4) + x // 4) * bpb
            atlas[o:o + (cw // 4) * bpb] = c[by * (cw // 4) * bpb:(by + 1) * (cw // 4) * bpb]
        dx, dy = x - ox, -oy
        npts = [p + (dx if i % 2 == 0 else dy) for i, p in enumerate(pts)]
        new_sprites.append((sh, npts))
        x += cw
    # ---- PTEX
    sprites = [(h, list(pts), (ref - (fbase - 12)) // 8) for ref, h, pts in fsp]
    texs = [(t.fmt, t.w, t.h, t.pitch, f.slot_raw[5][t.off:t.off + t.size]) for t in ftex]
    if crops:
        texs.append((fmt, W, H, 0, bytes(atlas)))
        for sh, npts in new_sprites:
            sprites.append((sh, npts, len(texs) - 1))
    sprites.sort(key=lambda s: s[0])
    pbody, prel, tex = build_ptex(sprites, texs)
    # ---- OBJS
    n2 = fn + m
    S = 16 * m
    dir_end_old = 12 + 16 * fn
    old_body = fd[:fb["OBJS"].size2]
    segs = old_body[dir_end_old:]
    tail = bytearray()
    entries = [(h, t, o + S, z) for h, t, o, z in fe]
    for h, tag, z, seg in new:
        tail += b"\0" * ((-len(segs) - len(tail)) % 4)
        entries.append((h, tag, 12 + 16 * n2 + len(segs) + len(tail), z))
        tail += seg
    entries.sort(key=lambda e: e[0])
    body = bytearray(struct.pack(">III", 0, 0, n2))
    for h, t, o, z in entries:
        body += struct.pack(">I4sII", h, t, o, z)
    body += segs + tail
    tag_, ents = fb["OBJS"].reloc_entries()
    rel = [12 + 16 * i + 8 for i in range(n2)]
    for _, o in ents:
        if o >= dir_end_old:
            rel.append(o + S)
            w = struct.unpack(">I", body[o + S:o + S + 4])[0]
            body[o + S:o + S + 4] = struct.pack(">I", w + S)
    obj_body, obj_rel = bytes(body), sorted(rel)
    # ---- KFRM
    kd = fb["KFRM"].data[16:]
    kn = struct.unpack(">I", kd[:4])[0]
    kold = kd[:fb["KFRM"].size2]
    kents = [list(struct.unpack(">IIHH", kd[4 + 20 * i:16 + 20 * i])) + [kd[16 + 20 * i:24 + 20 * i]] for i in range(kn)]
    rkd = rb["KFRM"].data[16:]
    rkn = struct.unpack(">I", rkd[:4])[0]
    rk = {}
    for i in range(rkn):
        h, off, cnt, kind = struct.unpack(">IIHH", rkd[4 + 20 * i:16 + 20 * i])
        rk[h] = (off, cnt, kind, rkd[16 + 20 * i:24 + 20 * i])
    _, kents_rel = fb["KFRM"].reloc_entries()
    if len(kents_rel) != kn:
        raise ConvertError("KFRM block has pointers outside its directory")
    KS = 20 * m
    ksegs = kold[4 + 20 * kn:]
    ktail = bytearray()
    kall = [[h, o + KS, c, k, x] for h, o, c, k, x in kents]
    for h, tag, z, seg in new:
        if h not in rk:
            raise ConvertError("reference has no keyframes for %08X" % h)
        off, cnt, kind, extra = rk[h]
        rs = {0: 40, 2: 56}[kind]
        ktail += b"\0" * ((-len(ksegs) - len(ktail)) % 4)
        kall.append([h, 4 + 20 * (kn + m) + len(ksegs) + len(ktail), cnt, kind, extra])
        ktail += rkd[off:off + cnt * rs]
    kall.sort(key=lambda e: e[0])
    kbody = bytearray(struct.pack(">I", kn + m))
    for h, o, c, k, x in kall:
        kbody += struct.pack(">IIHH", h, o, c, k) + x
    kbody += ksegs + ktail
    krel = [4 + 20 * i + 4 for i in range(kn + m)]
    # ---- reassemble
    data, relo = [], []
    for b in f.blocks:
        if b.tag == "PTEX":
            nb, rl, size2 = pbody, prel, len(pbody)
        elif b.tag == "OBJS":
            nb, rl, size2 = obj_body, obj_rel, len(obj_body)
        elif b.tag == "KFRM":
            nb, rl, size2 = bytes(kbody), krel, len(kbody)
        else:
            data.append(b.data)
            relo.append(b.reloc or b"")
            continue
        size = stz.align(size2 + 16, 0x40)
        data.append(_hdr(b.tag.encode(), size, size2) + nb + b"\0" * (size - 16 - size2))
        relo.append(build_relo(b.tag.encode(), rl))
    g = stz.StzFile()
    g.slot_raw[3] = b"".join(data)
    g.slot_raw[4] = b"".join(relo)
    g.slot_raw[5] = tex
    if log:
        log("added %d objects, %d sprites (%d bytes of new atlas)" % (m, len(need), len(atlas)))
    return g.build()


def rename_fonts(buf, ren):
    """Rename font hashes {old: new} in a PS3 .stz (FONT records are re-sorted; OBJS references are rewritten)."""
    f = stz.StzFile.parse(buf)
    for b in f.blocks:
        d = bytearray(b.data)
        if b.tag == "OBJS":
            for i in range(16, len(d) - 3, 4):
                w = struct.unpack(">I", d[i:i + 4])[0]
                if w in ren:
                    d[i:i + 4] = struct.pack(">I", ren[w])
        elif b.tag == "FONT":
            n = struct.unpack(">I", d[24:28])[0]
            recs = []
            for k in range(n):
                r = bytes(d[28 + 32 * k:60 + 32 * k])
                h = struct.unpack(">I", r[:4])[0]
                recs.append(struct.pack(">I", ren.get(h, h)) + r[4:])
            recs.sort(key=lambda r: r[:4])
            d[28:28 + 32 * n] = b"".join(recs)
        b.data = bytes(d)
    f.mark_dirty()
    return f.build()
