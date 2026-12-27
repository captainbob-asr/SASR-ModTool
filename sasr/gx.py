"""GameCube / Wii GX texture codecs (numpy). Only the formats used by SASR."""
import numpy as np


def _rgb565(v):
    v = v.astype(np.uint16)
    r = ((v >> 11) & 31).astype(np.uint16)
    g = ((v >> 5) & 63).astype(np.uint16)
    b = (v & 31).astype(np.uint16)
    r = (r << 3) | (r >> 2)
    g = (g << 2) | (g >> 4)
    b = (b << 3) | (b >> 2)
    return np.stack([r, g, b], -1).astype(np.uint8)


def decode_cmpr(data, pw, ph):
    """CMPR (DXT1-like) -> RGBA uint8 array (ph, pw, 4)."""
    bx, by = pw // 8, ph // 8
    n = bx * by
    raw = np.frombuffer(data, dtype=np.uint8, count=n * 32).reshape(n, 4, 8)
    c0 = (raw[:, :, 0].astype(np.uint16) << 8) | raw[:, :, 1]
    c1 = (raw[:, :, 2].astype(np.uint16) << 8) | raw[:, :, 3]
    p0 = _rgb565(c0).astype(np.int32)
    p1 = _rgb565(c1).astype(np.int32)
    four = (c0 > c1)[..., None]
    pal = np.zeros((n, 4, 4, 4), dtype=np.int32)  # block, sub, color idx, rgba
    pal[:, :, 0, :3] = p0
    pal[:, :, 1, :3] = p1
    pal[:, :, 2, :3] = np.where(four, (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, :, 3, :3] = np.where(four, (p0 + 2 * p1) // 3, 0)
    pal[:, :, :3, 3] = 255
    pal[:, :, 3, 3] = np.where(four[..., 0], 255, 0)
    idx = raw[:, :, 4:8]  # (n,4,4 rows)
    sh = np.array([6, 4, 2, 0], dtype=np.uint8)
    pix = (idx[..., None] >> sh) & 3  # n,4sub,4row,4col
    out = np.take_along_axis(pal, pix.reshape(n, 4, 16)[..., None].astype(np.intp), axis=2)
    out = out.reshape(n, 4, 4, 4, 4)  # n, sub, row, col, rgba
    # sub index: 0 TL 1 TR 2 BL 3 BR
    out = out.reshape(n, 2, 2, 4, 4, 4).transpose(0, 1, 3, 2, 4, 5).reshape(n, 8, 8, 4)
    out = out.reshape(by, bx, 8, 8, 4).transpose(0, 2, 1, 3, 4).reshape(ph, pw, 4)
    return out.astype(np.uint8)


def decode_i4(data, pw, ph):
    bx, by = pw // 8, ph // 8
    raw = np.frombuffer(data, dtype=np.uint8, count=bx * by * 32)
    nib = np.stack([raw >> 4, raw & 15], -1).reshape(by, bx, 8, 8)
    return (nib.transpose(0, 2, 1, 3).reshape(ph, pw) * 17).astype(np.uint8)


def decode_rgba8(data, pw, ph):
    bx, by = pw // 4, ph // 4
    raw = np.frombuffer(data, dtype=np.uint8, count=bx * by * 64).reshape(by, bx, 2, 16, 2)
    a = raw[:, :, 0, :, 0]
    r = raw[:, :, 0, :, 1]
    g = raw[:, :, 1, :, 0]
    b = raw[:, :, 1, :, 1]
    img = np.stack([r, g, b, a], -1).reshape(by, bx, 4, 4, 4)
    return img.transpose(0, 2, 1, 3, 4).reshape(ph, pw, 4).astype(np.uint8)


# ---------------------------------------------------------------- encoders
def _to565(rgb):
    r = rgb[..., 0].astype(np.int32)
    g = rgb[..., 1].astype(np.int32)
    b = rgb[..., 2].astype(np.int32)
    return ((r * 31 + 127) // 255 << 11) | ((g * 63 + 127) // 255 << 5) | ((b * 31 + 127) // 255)


def _palette(e0, e1):
    """565 endpoints (nb,) -> palette (nb,4,3) int32 and 4-colour flag."""
    p0 = _rgb565(e0).astype(np.int32)
    p1 = _rgb565(e1).astype(np.int32)
    four = e0 > e1
    pal = np.zeros((e0.shape[0], 4, 3), dtype=np.int32)
    pal[:, 0] = p0
    pal[:, 1] = p1
    pal[:, 2] = np.where(four[:, None], (2 * p0 + p1) // 3, (p0 + p1) // 2)
    pal[:, 3] = np.where(four[:, None], (p0 + 2 * p1) // 3, 0)
    return pal, four


def _assign(rgb, trans, e0, e1):
    pal, four = _palette(e0, e1)
    d = ((rgb[:, :, None, :] - pal[:, None, :, :]) ** 2).sum(-1)  # nb,16,4
    ncol = np.where(four, 4, 3)
    d = np.where(np.arange(4)[None, None, :] < ncol[:, None, None], d, 1 << 30)
    idx = d.argmin(-1)
    idx = np.where(trans & (~four)[:, None], 3, idx)
    err = np.take_along_axis(d, np.minimum(idx, 3)[..., None], 2)[..., 0]
    err = np.where(trans, 0, err).sum(1)
    return idx, err, four


def _order(a, b, anyt):
    """Order two 565 endpoints for 4-colour (c0>c1) or 3-colour/transparent (c0<=c1) mode."""
    hi = np.maximum(a, b)
    lo = np.minimum(a, b)
    return np.where(anyt, lo, hi), np.where(anyt, hi, lo)


def _pca_endpoints(rgb, mask):
    w = mask.astype(np.float64)
    cnt = np.maximum(w.sum(1), 1.0)
    f = rgb.astype(np.float64)
    mean = (f * w[..., None]).sum(1) / cnt[:, None]
    dlt = (f - mean[:, None, :]) * w[..., None]
    cov = np.einsum("nip,niq->npq", dlt, dlt)
    hi = np.where(mask[..., None], f, 0).max(1)
    lo = np.where(mask[..., None], f, 255).min(1)
    axis = hi - lo
    axis = np.where((np.abs(axis).sum(1) < 1e-6)[:, None], 1.0, axis)
    for _ in range(5):
        axis = np.einsum("npq,nq->np", cov, axis)
        nrm = np.linalg.norm(axis, axis=1, keepdims=True)
        axis = np.where(nrm < 1e-9, 1.0, axis / np.maximum(nrm, 1e-9))
    t = np.einsum("nip,np->ni", dlt, axis)
    tmax = np.where(mask, t, -1e9).max(1)
    tmin = np.where(mask, t, 1e9).min(1)
    tmax = np.where(mask.any(1), tmax, 0)
    tmin = np.where(mask.any(1), tmin, 0)
    p0 = np.clip(mean + axis * tmax[:, None], 0, 255)
    p1 = np.clip(mean + axis * tmin[:, None], 0, 255)
    return p0, p1


def _refine(rgb, mask, idx, p0, p1):
    """Least-squares endpoint refinement for 4-colour blocks given the index assignment."""
    alpha = np.array([1.0, 0.0, 2.0 / 3.0, 1.0 / 3.0])[idx] * mask
    beta = np.where(mask, 1.0 - np.array([1.0, 0.0, 2.0 / 3.0, 1.0 / 3.0])[idx], 0.0)
    f = rgb.astype(np.float64)
    aa = (alpha * alpha).sum(1)
    bb = (beta * beta).sum(1)
    ab = (alpha * beta).sum(1)
    ax = (alpha[..., None] * f).sum(1)
    bx = (beta[..., None] * f).sum(1)
    det = aa * bb - ab * ab
    good = det > 1e-6
    sd = np.where(good, det, 1.0)
    n0 = (bb[:, None] * ax - ab[:, None] * bx) / sd[:, None]
    n1 = (aa[:, None] * bx - ab[:, None] * ax) / sd[:, None]
    n0 = np.clip(np.where(good[:, None], n0, p0), 0, 255)
    n1 = np.clip(np.where(good[:, None], n1, p1), 0, 255)
    return n0, n1


def encode_cmpr(rgba):
    """RGBA (ph,pw,4), dims multiples of 8 -> CMPR bytes (DXT1-style, PCA + LS endpoint fit)."""
    ph, pw = rgba.shape[:2]
    bx, by = pw // 8, ph // 8
    t = rgba.reshape(by, 8, bx, 8, 4).transpose(0, 2, 1, 3, 4).reshape(by * bx, 2, 4, 2, 4, 4)
    t = t.transpose(0, 1, 3, 2, 4, 5).reshape(-1, 16, 4).astype(np.int32)  # sub-blocks: TL,TR,BL,BR
    nb = t.shape[0]
    rgb = t[..., :3]
    trans = t[..., 3] < 128
    mask = ~trans
    anyt = trans.any(1)

    def to565(p):
        return _to565(np.rint(p).astype(np.int32))

    cands = []
    # candidate 1: inset bounding box
    lo = np.where(mask[..., None], rgb, 255).min(1)
    hi = np.where(mask[..., None], rgb, 0).max(1)
    nomask = ~mask.any(1)
    lo = np.where(nomask[:, None], 0, lo)
    hi = np.where(nomask[:, None], 0, hi)
    inset = (hi - lo) // 16
    cands.append(_order(to565(hi - inset), to565(lo + inset), anyt))
    # candidate 2: PCA axis, then two LS refinement passes
    p0, p1 = _pca_endpoints(rgb, mask)
    e0, e1 = _order(to565(p0), to565(p1), anyt)
    cands.append((e0, e1))
    for _ in range(2):
        idx, err, four = _assign(rgb, trans, e0, e1)
        # idx 0 -> p0 (=e0 colour) when e0 is c0; refinement assumes 4-colour layout
        n0, n1 = _refine(rgb, mask, idx, p0, p1)
        p0, p1 = np.where(four[:, None], n0, p0), np.where(four[:, None], n1, p1)
        e0, e1 = _order(to565(p0), to565(p1), anyt)
        cands.append((e0, e1))
    best_idx = best_err = best_e = None
    for e0, e1 in cands:
        idx, err, four = _assign(rgb, trans, e0, e1)
        if best_err is None:
            best_idx, best_err, best_e = idx, err, (e0, e1)
        else:
            better = err < best_err
            best_idx = np.where(better[:, None], idx, best_idx)
            best_err = np.where(better, err, best_err)
            best_e = (np.where(better, e0, best_e[0]), np.where(better, e1, best_e[1]))
    e0, e1 = best_e
    idx = best_idx.reshape(nb, 4, 4).astype(np.uint8)
    packed = (idx[..., 0] << 6) | (idx[..., 1] << 4) | (idx[..., 2] << 2) | idx[..., 3]
    out = np.zeros((nb, 8), dtype=np.uint8)
    out[:, 0] = e0 >> 8
    out[:, 1] = e0 & 255
    out[:, 2] = e1 >> 8
    out[:, 3] = e1 & 255
    out[:, 4:8] = packed
    return out.reshape(-1).tobytes()


def encode_i4(gray):
    ph, pw = gray.shape
    bx, by = pw // 8, ph // 8
    v = ((gray.astype(np.int32) + 8) // 17).clip(0, 15).astype(np.uint8)
    t = v.reshape(by, 8, bx, 8).transpose(0, 2, 1, 3).reshape(-1, 8, 8)
    flat = t.reshape(-1, 2)
    return ((flat[:, 0] << 4) | flat[:, 1]).astype(np.uint8).tobytes()


def encode_rgba8(rgba):
    ph, pw = rgba.shape[:2]
    bx, by = pw // 4, ph // 4
    t = rgba.reshape(by, 4, bx, 4, 4).transpose(0, 2, 1, 3, 4).reshape(by, bx, 16, 4)
    out = np.zeros((by, bx, 2, 16, 2), dtype=np.uint8)
    out[:, :, 0, :, 0] = t[..., 3]
    out[:, :, 0, :, 1] = t[..., 0]
    out[:, :, 1, :, 0] = t[..., 1]
    out[:, :, 1, :, 1] = t[..., 2]
    return out.tobytes()
