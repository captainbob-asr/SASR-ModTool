"""ETC1 decoder / encoder (4 bits per pixel, 4x4 blocks of 8 bytes, big-endian block words)."""
import numpy as np

_MODS = np.array([[2, 8, -2, -8], [5, 17, -5, -17], [9, 29, -9, -29], [13, 42, -13, -42],
                  [18, 60, -18, -60], [24, 80, -24, -80], [33, 106, -33, -106], [47, 183, -47, -183]], np.int32)


def _ext5(v):
    return (v << 3) | (v >> 2)


def _ext4(v):
    return (v << 4) | v


def decode(data, w, h, column_major=False):
    nbx, nby = (w + 3) // 4, (h + 3) // 4
    n = nbx * nby
    b = np.frombuffer(data[:n * 8], np.uint8).reshape(n, 8).astype(np.int32)
    hdr = b[:, 3]
    diff = (hdr >> 1) & 1
    flip = hdr & 1
    cw1, cw2 = (hdr >> 5) & 7, (hdr >> 2) & 7
    r1, g1, b1 = b[:, 0] >> 3, b[:, 1] >> 3, b[:, 2] >> 3
    dr, dg, db = [((x & 7) - ((x & 4) << 1)) for x in (b[:, 0], b[:, 1], b[:, 2])]
    r2d, g2d, b2d = np.clip(r1 + dr, 0, 31), np.clip(g1 + dg, 0, 31), np.clip(b1 + db, 0, 31)
    c1 = np.where(diff[:, None] == 1, np.stack([_ext5(r1), _ext5(g1), _ext5(b1)], 1),
                  np.stack([_ext4(b[:, 0] >> 4), _ext4(b[:, 1] >> 4), _ext4(b[:, 2] >> 4)], 1))
    c2 = np.where(diff[:, None] == 1, np.stack([_ext5(r2d), _ext5(g2d), _ext5(b2d)], 1),
                  np.stack([_ext4(b[:, 0] & 15), _ext4(b[:, 1] & 15), _ext4(b[:, 2] & 15)], 1))
    msb = (b[:, 4] << 8) | b[:, 5]
    lsb = (b[:, 6] << 8) | b[:, 7]
    out = np.zeros((n, 16, 3), np.int32)           # pixel index = x*4+y (ETC column order)
    for p in range(16):
        x, y = p // 4, p % 4
        idx = (((msb >> p) & 1) << 1) | ((lsb >> p) & 1)
        sub2 = np.where(flip == 1, y >= 2, x >= 2)
        cw = np.where(sub2, cw2, cw1)
        mod = _MODS[cw, idx]
        col = np.where(sub2[:, None], c2, c1)
        out[:, p] = np.clip(col + mod[:, None], 0, 255)
    img = np.zeros((nby * 4, nbx * 4, 3), np.uint8)
    bi = np.arange(n)
    if column_major:
        bx, by = bi // nby, bi % nby
    else:
        bx, by = bi % nbx, bi // nbx
    for p in range(16):
        x, y = p // 4, p % 4
        img[by * 4 + y, bx * 4 + x] = out[:, p]
    return img[:h, :w]


def _best_cw(colour, px):
    """colour (n,3) int, px (n,8,3) -> (error (n), codeword (n), selectors (n,8))."""
    n = len(colour)
    cand = np.clip(colour[:, None, None, :] + _MODS[None, :, :, None], 0, 255)          # n, 8cw, 4mod, 3
    d = cand[:, None, :, :, :] - px[:, :, None, None, :]                                 # n, 8px, 8cw, 4mod, 3
    e = (d * d).sum(-1)                                                                  # n, 8px, 8cw, 4mod
    em = e.min(-1)                                                                       # n, 8px, 8cw
    tot = em.sum(1)                                                                      # n, 8cw
    cw = tot.argmin(1)
    err = tot[np.arange(n), cw]
    sel = e[np.arange(n), :, cw, :].argmin(-1)                                           # n, 8px
    return err, cw, sel


def encode(img):
    """RGB uint8 (h, w, 3) -> ETC1 data (row-major blocks)."""
    h, w = img.shape[:2]
    if h % 4 or w % 4:
        raise ValueError("size must be a multiple of 4")
    nbx, nby = w // 4, h // 4
    n = nbx * nby
    X = img.reshape(nby, 4, nbx, 4, 3).transpose(0, 2, 3, 1, 4).reshape(n, 16, 3).astype(np.int32)   # p = x*4+y
    best_err = np.full(n, 1 << 60, np.int64)
    out = np.zeros((n, 8), np.uint8)
    xs, ys = np.arange(16) // 4, np.arange(16) % 4
    for flip in (0, 1):
        sub2 = (ys >= 2) if flip else (xs >= 2)
        idx1, idx2 = np.nonzero(~sub2)[0], np.nonzero(sub2)[0]
        p1, p2 = X[:, idx1], X[:, idx2]
        m1, m2 = p1.mean(1), p2.mean(1)
        for diff in (1, 0):
            if diff:
                a, b = np.rint(m1 / 255 * 31).astype(np.int32), np.rint(m2 / 255 * 31).astype(np.int32)
                b = np.clip(b, a - 4, a + 3)
                b = np.clip(b, 0, 31)
                a = np.clip(a, 0, 31)
                c1, c2 = _ext5(a), _ext5(b)
            else:
                a, b = np.rint(m1 / 255 * 15).astype(np.int32), np.rint(m2 / 255 * 15).astype(np.int32)
                c1, c2 = _ext4(a), _ext4(b)
            e1, cw1, s1 = _best_cw(c1, p1)
            e2, cw2, s2 = _best_cw(c2, p2)
            err = (e1 + e2).astype(np.int64)
            better = err < best_err
            if not better.any():
                continue
            sel = np.zeros((n, 16), np.int32)
            sel[:, idx1], sel[:, idx2] = s1, s2
            msb = np.zeros(n, np.int32)
            lsb = np.zeros(n, np.int32)
            for p in range(16):
                msb |= ((sel[:, p] >> 1) & 1) << p
                lsb |= (sel[:, p] & 1) << p
            blk = np.zeros((n, 8), np.int32)
            for c in range(3):
                if diff:
                    d = (b[:, c] - a[:, c]) & 7
                    blk[:, c] = (a[:, c] << 3) | d
                else:
                    blk[:, c] = (a[:, c] << 4) | b[:, c]
            blk[:, 3] = (cw1 << 5) | (cw2 << 2) | (diff << 1) | flip
            blk[:, 4], blk[:, 5], blk[:, 6], blk[:, 7] = msb >> 8, msb & 255, lsb >> 8, lsb & 255
            out[better] = blk[better].astype(np.uint8)
            best_err[better] = err[better]
    return out.tobytes()
