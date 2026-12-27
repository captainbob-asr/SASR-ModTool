"""Xbox 360 (Xenos) texture helpers: untiling, endian swap, A8R8G8B8 and DXT1/3/5 decoding."""
import numpy as np

FMT_8888 = 0x06
FMT_DXT1 = 0x12
FMT_DXT3 = 0x13
FMT_DXT5 = 0x14


def swap_endian(raw, mode):
    a = np.frombuffer(raw, dtype=np.uint8)
    if mode == 1:       # 8in16
        return a.reshape(-1, 2)[:, ::-1].reshape(-1)
    if mode == 2:       # 8in32
        return a.reshape(-1, 4)[:, ::-1].reshape(-1)
    if mode == 3:       # 16in32
        return a.reshape(-1, 2, 2)[:, ::-1, :].reshape(-1)
    return a


def _tiled_offsets(wb, hb, log2_bpb):
    """Byte offsets of every (x, y) block in a Xenos 2D-tiled surface (wb/hb already 32-aligned).

    This is the standard XGAddress2DTiledOffset algorithm (result in texels/blocks, scaled back to bytes).
    """
    bpp = log2_bpb
    y = np.arange(hb, dtype=np.int64)[:, None]
    x = np.arange(wb, dtype=np.int64)[None, :]
    macro = ((x >> 5) + (y >> 5) * (wb >> 5)) << (bpp + 7)
    micro = ((x & 7) + ((y & 6) << 2)) << bpp
    off = macro + ((micro & ~15) << 1) + (micro & 15) + ((y & 8) << (3 + bpp)) + ((y & 1) << 4)
    res = ((off & ~511) << 3) + ((off & 448) << 2) + (off & 63) + ((y & 16) << 7) + \
        (((((y & 8) >> 2) + (x >> 3)) & 3) << 6)
    return res  # byte offset


def untile(data, width_blocks, height_blocks, bytes_per_block):
    """Return (height_blocks, width_blocks, bytes_per_block) uint8 from tiled data."""
    wb = (width_blocks + 31) // 32 * 32
    hb = (height_blocks + 31) // 32 * 32
    log2 = bytes_per_block.bit_length() - 1
    off = _tiled_offsets(wb, hb, log2)[:height_blocks, :width_blocks]
    arr = np.frombuffer(data, dtype=np.uint8)
    idx = off[..., None] + np.arange(bytes_per_block)[None, None, :]
    return arr[idx]


def _rgb565_le(c):
    c = c.astype(np.uint16)
    r = (c >> 11) & 31
    g = (c >> 5) & 63
    b = c & 31
    return np.stack([(r << 3) | (r >> 2), (g << 2) | (g >> 4), (b << 3) | (b >> 2)], -1).astype(np.int32)


def _dxt_color(blocks):
    """blocks (h, w, 8) little-endian DXT1 colour part -> RGB (h*4, w*4, 3)."""
    h, w = blocks.shape[:2]
    c0 = blocks[..., 0].astype(np.uint16) | (blocks[..., 1].astype(np.uint16) << 8)
    c1 = blocks[..., 2].astype(np.uint16) | (blocks[..., 3].astype(np.uint16) << 8)
    p0, p1 = _rgb565_le(c0), _rgb565_le(c1)
    four = (c0 > c1)[..., None]
    pal = np.zeros((h, w, 4, 3), np.int32)
    pal[:, :, 0], pal[:, :, 1] = p0, p1
    pal[:, :, 2] = np.where(four, (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, :, 3] = np.where(four, (p0 + 2 * p1) // 3, 0)
    bits = blocks[..., 4:8].astype(np.uint32)
    word = bits[..., 0] | (bits[..., 1] << 8) | (bits[..., 2] << 16) | (bits[..., 3] << 24)
    sh = (np.arange(16, dtype=np.uint32) * 2)
    idx = ((word[..., None] >> sh) & 3).astype(np.intp)  # h,w,16 (row-major px)
    px = np.take_along_axis(pal, idx[..., None], 2)  # h,w,16,3
    px = px.reshape(h, w, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(h * 4, w * 4, 3)
    return px.astype(np.uint8)


def decode_dxt(blocks, kind):
    """blocks (h, w, 16) (or 8 for DXT1), already little-endian -> RGBA (h*4, w*4, 4)."""
    h, w = blocks.shape[:2]
    if kind == FMT_DXT1:
        rgb = _dxt_color(blocks)
        return np.dstack([rgb, np.full(rgb.shape[:2], 255, np.uint8)])
    rgb = _dxt_color(blocks[..., 8:16])
    ab = blocks[..., :8].astype(np.uint32)
    if kind == FMT_DXT3:
        nib = np.stack([ab & 15, ab >> 4], -1).reshape(h, w, 16)  # 4 bits per px, low nibble first
        a = (nib * 17).astype(np.uint8)
    else:  # DXT5
        a0 = ab[..., 0].astype(np.int32)
        a1 = ab[..., 1].astype(np.int32)
        pal = np.zeros((h, w, 8), np.int32)
        pal[..., 0], pal[..., 1] = a0, a1
        for i in range(1, 7):
            pal[..., 1 + i] = np.where(a0 > a1, ((7 - i) * a0 + i * a1) // 7, 0)
        for i in range(1, 5):
            v = ((5 - i) * a0 + i * a1) // 5
            pal[..., 1 + i] = np.where(a0 > a1, pal[..., 1 + i], v)
        pal[..., 6] = np.where(a0 > a1, pal[..., 6], 0)
        pal[..., 7] = np.where(a0 > a1, pal[..., 7], 255)
        bits = np.zeros((h, w), np.uint64)
        for i in range(6):
            bits |= ab[..., 2 + i].astype(np.uint64) << np.uint64(8 * i)
        idx = ((bits[..., None] >> (np.arange(16, dtype=np.uint64) * np.uint64(3))) & np.uint64(7)).astype(np.intp)
        a = np.take_along_axis(pal, idx, 2).astype(np.uint8)
    a = a.reshape(h, w, 4, 4).transpose(0, 2, 1, 3).reshape(h * 4, w * 4)
    return np.dstack([rgb, a])


def decode_texture(data, fmt, endian, width, height):
    """Decode one tiled Xenos 2D texture to RGBA uint8 (height, width, 4)."""
    sw = swap_endian(data, endian).tobytes()
    if fmt == FMT_8888:
        px = untile(sw, width, height, 4)  # bytes after swap: B G R A (A8R8G8B8)
        return np.ascontiguousarray(px[..., [2, 1, 0, 3]])
    if fmt in (FMT_DXT1, FMT_DXT3, FMT_DXT5):
        bpb = 8 if fmt == FMT_DXT1 else 16
        blocks = untile(sw, width // 4, height // 4, bpb)
        return decode_dxt(blocks, fmt)
    raise ValueError("unsupported Xbox 360 texture format 0x%02x" % fmt)


# ------------------------------------------------------------------ SASR Xbox 360 PTEX block
import struct as _struct


class X360Ptex:
    """Xbox 360 'PTEX' block: sprite table (hash + UV quad + atlas index) and atlas fetch constants.

    Block layout (offsets relative to byte 0x10 of the block):
      +0x00 u32 sprite count, +0x04 u32 atlas count, +0x08 u32 offset of atlas table
      +0x0c sprites[count]: hash u32, 4 x (u, v) f32 (UV corners), atlas index u32   (40 bytes each)
      atlas table[n]: (descriptor pointer u32, byte offset into the GPU data segment u32)
      descriptor: 13 dwords; dwords 7..12 are the Xenos texture fetch constant
                  (pitch/tiled, format+endian, width-1 | height-1 << 13, swizzle ...)
    """

    def __init__(self, block_data):
        b = block_data
        if b[:4] != b"PTEX":
            raise ValueError("not a PTEX block")
        self.count, self.natlas, tab = _struct.unpack(">3I", b[0x10:0x1C])
        self.sprites = []
        for k in range(self.count):
            o = 0x1C + 40 * k
            h = _struct.unpack(">I", b[o:o + 4])[0]
            uv = _struct.unpack(">8f", b[o + 4:o + 36])
            idx = _struct.unpack(">I", b[o + 36:o + 40])[0]
            self.sprites.append((h, uv, idx))
        self.atlases = []  # (offset, fmt, endian, width, height)
        for k in range(self.natlas):
            ptr, off = _struct.unpack(">II", b[0x10 + tab + 8 * k:0x10 + tab + 8 * k + 8])
            w = _struct.unpack(">13I", b[0x10 + ptr:0x10 + ptr + 52])
            d0, d1, d2 = w[7], w[8], w[9]
            self.atlases.append((off, d1 & 0x3F, (d1 >> 6) & 3, (d2 & 0x1FFF) + 1, ((d2 >> 13) & 0x1FFF) + 1))

    def decode_atlas(self, k, gpu_data):
        off, fmt, en, w, h = self.atlases[k]
        # tiled surfaces are padded to 32x32 blocks, so a small texture (e.g. 64x64 DXT5) addresses more bytes than w*h:
        # hand over everything from the atlas start up to the padded span (bounded by the data)
        bpb = 4 if fmt == FMT_8888 else (8 if fmt == FMT_DXT1 else 16)
        bw, bh = (w, h) if fmt == FMT_8888 else (w // 4, h // 4)
        span = (bw + 31) // 32 * 32 * ((bh + 31) // 32 * 32) * bpb
        data = bytes(gpu_data[off:off + span])
        if len(data) < span:
            data += b"\0" * (span - len(data))
        return decode_texture(data, fmt, en, w, h)

    def sprite_rect(self, n, atlas_size):
        h, uv, idx = self.sprites[n]
        W, H = atlas_size
        us, vs = uv[0::2], uv[1::2]
        return (int(round(min(us) * W)), int(round(min(vs) * H)), int(round(max(us) * W)), int(round(max(vs) * H)))


def tile_into(buf, blocks):
    """Inverse of untile: write (height_blocks, width_blocks, bytes_per_block) uint8 into the tiled byte buffer 'buf'
    (bytearray, modified in place; the padding bytes of the surface are left as they were)."""
    hb_, wb_, bpb = blocks.shape
    wb = (wb_ + 31) // 32 * 32
    hb = (hb_ + 31) // 32 * 32
    off = _tiled_offsets(wb, hb, bpb.bit_length() - 1)[:hb_, :wb_]
    idx = off[..., None] + np.arange(bpb)[None, None, :]
    if int(idx.max()) >= len(buf):
        raise ValueError("the atlas does not fit its place in the GPU data")
    out = np.frombuffer(bytes(buf), dtype=np.uint8).copy()
    out[idx] = blocks
    buf[:] = out.tobytes()


def encode_texture(rgba, fmt, endian):
    """RGBA uint8 (h, w, 4) -> raw Xenos bytes (to be tiled, see tile_into) for one atlas."""
    h, w = rgba.shape[:2]
    if fmt == FMT_8888:
        px = np.ascontiguousarray(rgba[..., [2, 1, 0, 3]]).reshape(h, w, 4)
        return px, 4
    from . import ps3stz
    base = {FMT_DXT1: 0x86, FMT_DXT3: 0x87, FMT_DXT5: 0x88}[fmt]
    bpb = 8 if fmt == FMT_DXT1 else 16
    raw = np.frombuffer(ps3stz.encode_dxt(rgba, base), np.uint8)
    return raw.reshape(h // 4, w // 4, bpb), bpb


def _write_atlas(gpu, pt, k, img):
    """Encode img into atlas k of the (bytearray) GPU data segment."""
    off, fmt, en, w, h = pt.atlases[k]
    blocks, bpb = encode_texture(img, fmt, en)
    size = w * h * 4 if fmt == FMT_8888 else (w * h // 2 if fmt == FMT_DXT1 else w * h)
    # tiled surfaces are padded to 32 blocks: work on a copy of the whole span, swapped to the natural byte order
    span = max(size, int(_tiled_offsets((blocks.shape[1] + 31) // 32 * 32, (blocks.shape[0] + 31) // 32 * 32,
                                        bpb.bit_length() - 1).max()) + bpb)
    span = min(span, len(gpu) - off)
    cur = bytearray(swap_endian(bytes(gpu[off:off + span]), en).tobytes())
    tile_into(cur, blocks)
    gpu[off:off + span] = swap_endian(bytes(cur), en).tobytes()



def locate(stz_file):
    """-> (PTEX block data, GPU slot index) for either X360 .stz layout, or (None, None).
    Retail: PTEX in the block slot (3), GPU data in slot 5.  DLC / loading files: INFO+PTEX+SCNE in slot 0, GPU data in slot 2."""
    from . import stz as _stz
    sr = stz_file.slot_raw
    blk = next((b for b in stz_file.blocks if b.tag == "PTEX"), None)
    if blk is not None and len(sr) > 5 and sr[5]:
        return blk.data, 5
    for bs, gs in ((0, 2), (3, 5), (3, 2)):
        if len(sr) > max(bs, gs) and sr[bs] and sr[gs]:
            try:
                for b in _stz._split_blocks(sr[bs]):
                    if b[:4] == b"PTEX":
                        return bytes(b), gs
            except Exception:
                pass
    return None, None


def replace_atlas(stz_file, k, img):
    """Replace atlas k (same size) of an Xbox 360 .stz from an RGBA array."""
    pdata, gs = locate(stz_file)
    pt = X360Ptex(pdata)
    off, fmt, en, w, h = pt.atlases[k]
    if img.shape[:2] != (h, w):
        raise ValueError("atlas %d must stay %dx%d (got %dx%d)" % (k, w, h, img.shape[1], img.shape[0]))
    gpu = bytearray(stz_file.slot_raw[gs])
    _write_atlas(gpu, pt, k, img)
    stz_file.slot_raw[gs] = bytes(gpu)
    stz_file.slot_dirty[gs] = True


def import_atlases(stz_file, folder, log=None):
    """Replace atlases from atlases/NN.png (or NN.png) in 'folder' (written by extract_stz). Same size only.
    Unchanged images are skipped. Returns the number replaced."""
    import os
    import re
    from PIL import Image
    pdata, gs = locate(stz_file)
    pt = X360Ptex(pdata)
    gpu = bytearray(stz_file.slot_raw[gs])
    sub = os.path.join(folder, "atlases")
    d = sub if os.path.isdir(sub) else folder
    done = 0
    for name in sorted(os.listdir(d)):
        m = re.match(r"^(\d+)\.png$", name, re.I)
        if not m:
            continue
        k = int(m.group(1))
        if k >= pt.natlas:
            if log:
                log("no atlas %d" % k)
            continue
        off, fmt, en, w, h = pt.atlases[k]
        img = np.array(Image.open(os.path.join(d, name)).convert("RGBA"))
        if img.shape[:2] != (h, w):
            raise ValueError("atlas %d must stay %dx%d (got %dx%d)" % (k, w, h, img.shape[1], img.shape[0]))
        if np.array_equal(img, pt.decode_atlas(k, bytes(gpu))):
            continue
        _write_atlas(gpu, pt, k, img)
        done += 1
    if done:
        stz_file.slot_raw[gs] = bytes(gpu)
        stz_file.slot_dirty[gs] = True
    return done


def is_x360(stz_file):
    """True for an Xbox 360 .stz: its PTEX block lists Xenos texture fetch constants that point into the GPU data segment."""
    try:
        pdata, gs = locate(stz_file)
        if pdata is None:
            return False
        gpu = stz_file.slot_raw[gs]
        pt = X360Ptex(pdata)
        if not pt.natlas or pt.natlas > 512 or pt.count > 100000:
            return False
        for off, fmt, en, w, h in pt.atlases:
            if fmt not in (FMT_8888, FMT_DXT1, FMT_DXT3, FMT_DXT5) or not (4 <= w <= 8192 and 4 <= h <= 8192) or off >= len(gpu):
                return False
        return True
    except Exception:
        return False


def extract_stz(stz_file, outdir, log=None):
    """Write atlases (atlases/NN.png) and cropped sprites (sprites/NNN_HASH.png) of a 360 .stz."""
    import os
    from PIL import Image
    pdata, gs = locate(stz_file)
    pt = X360Ptex(pdata)
    gpu = stz_file.slot_raw[gs]
    os.makedirs(os.path.join(outdir, "atlases"), exist_ok=True)
    os.makedirs(os.path.join(outdir, "sprites"), exist_ok=True)
    imgs = []
    for k in range(pt.natlas):
        a = pt.decode_atlas(k, gpu)
        imgs.append(a)
        Image.fromarray(a, "RGBA").save(os.path.join(outdir, "atlases", "%02d.png" % k))
    n = 0
    for i, (h, uv, idx) in enumerate(pt.sprites):
        a = imgs[idx]
        x0, y0, x1, y1 = pt.sprite_rect(i, (a.shape[1], a.shape[0]))
        if x1 > x0 and y1 > y0:
            Image.fromarray(np.ascontiguousarray(a[y0:y1, x0:x1]), "RGBA").save(
                os.path.join(outdir, "sprites", "%03d_%08X.png" % (i, h)))
            n += 1
    return pt.natlas, n
