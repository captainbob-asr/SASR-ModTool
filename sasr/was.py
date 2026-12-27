"""Sumo "iSWS" .was audio container (Wii): interleaved Nintendo DSP-ADPCM channels."""
import struct
import numpy as np

MAGIC = b"iSWS"
DSP_HDR = 0x60
FIRST_CH_HDR = 0x20


def _clamp16(v):
    return -32768 if v < -32768 else (32767 if v > 32767 else v)


_SN = [i if i < 8 else i - 16 for i in range(16)]


# ------------------------------------------------------------------ decode
def decode_dsp(data, coefs, nsamples, hist1=0, hist2=0, progress=None):
    """Decode raw DSP-ADPCM bytes to an int16 numpy array."""
    out = [0] * (((nsamples + 13) // 14) * 14)
    nframes = (nsamples + 13) // 14
    h1, h2 = hist1, hist2
    sn = _SN
    pos = 0
    n = len(data)
    o = 0
    for f in range(nframes):
        if pos >= n:
            break
        hdr = data[pos]
        pos += 1
        k = (hdr >> 4) & 7
        scale = 1 << (hdr & 15)
        c1 = coefs[2 * k]
        c2 = coefs[2 * k + 1]
        for j in range(7):
            if pos >= n:
                b = 0
            else:
                b = data[pos]
                pos += 1
            s = (((sn[b >> 4] * scale) << 11) + 1024 + c1 * h1 + c2 * h2) >> 11
            if s > 32767:
                s = 32767
            elif s < -32768:
                s = -32768
            out[o] = s
            h2 = h1
            h1 = s
            s = (((sn[b & 15] * scale) << 11) + 1024 + c1 * h1 + c2 * h2) >> 11
            if s > 32767:
                s = 32767
            elif s < -32768:
                s = -32768
            out[o + 1] = s
            h2 = h1
            h1 = s
            o += 2
        if progress and (f & 0x3FFF) == 0:
            progress(f / float(nframes))
    return np.array(out[:nsamples], dtype=np.int16)


# ------------------------------------------------------------------ encode
def calc_coefs(x):
    """Estimate 8 order-2 predictor pairs (int16, scaled by 2048) for int16 samples."""
    N = len(x)
    nf = max(1, (N + 13) // 14)
    xf = np.zeros(2 + nf * 14, dtype=np.float64)
    xf[2:2 + N] = x
    idx = np.arange(nf)[:, None] * 14 + np.arange(16)[None, :]
    w = xf[idx]
    cur, p1, p2 = w[:, 2:], w[:, 1:15], w[:, 0:14]
    r11 = (p1 * p1).sum(1)
    r22 = (p2 * p2).sum(1)
    r12 = (p1 * p2).sum(1)
    b1 = (cur * p1).sum(1)
    b2 = (cur * p2).sum(1)
    e0 = (cur * cur).sum(1)
    reg = 1e-4 * (r11 + r22) + 1.0
    r11r = r11 + reg
    r22r = r22 + reg
    det = r11r * r22r - r12 * r12
    a1 = (b1 * r22r - b2 * r12) / det
    a2 = (b2 * r11r - b1 * r12) / det
    a1 = np.clip(a1, -1.99, 1.99)
    a2 = np.clip(a2, -0.99, 0.99)
    # initial clusters: equal-count groups ordered by a1
    order = np.argsort(a1)
    groups = np.array_split(order, 8)
    A = np.zeros((8, 2))

    def solve(sel):
        R11, R12, R22 = r11[sel].sum(), r12[sel].sum(), r22[sel].sum()
        B1, B2 = b1[sel].sum(), b2[sel].sum()
        rg = 1e-4 * (R11 + R22) + 1.0
        R11 += rg
        R22 += rg
        d = R11 * R22 - R12 * R12
        return (np.clip((B1 * R22 - B2 * R12) / d, -1.99, 1.99),
                np.clip((B2 * R11 - B1 * R12) / d, -0.99, 0.99))

    for i, g in enumerate(groups):
        A[i] = solve(g) if len(g) else (0.0, 0.0)
    for _ in range(12):
        Q = np.round(A * 2048) / 2048.0
        err = (e0[:, None] - 2 * (Q[None, :, 0] * b1[:, None] + Q[None, :, 1] * b2[:, None])
               + Q[None, :, 0] ** 2 * r11[:, None] + 2 * Q[None, :, 0] * Q[None, :, 1] * r12[:, None]
               + Q[None, :, 1] ** 2 * r22[:, None])
        asg = err.argmin(1)
        changed = False
        for k in range(8):
            sel = asg == k
            if sel.any():
                na = np.array(solve(sel))
                if np.abs(na - A[k]).max() > 1e-6:
                    changed = True
                A[k] = na
        if not changed:
            break
    c = np.round(A * 2048).astype(np.int32)
    c = np.clip(c, -32768, 32767)
    return [int(v) for v in c.reshape(-1)]


def _choose_predictors(x, coefs):
    """Open-loop choice of predictor index per frame -> (idx array, max residual array)."""
    N = len(x)
    nf = max(1, (N + 13) // 14)
    xf = np.zeros(2 + nf * 14, dtype=np.float64)
    xf[2:2 + N] = x
    idx = np.arange(nf)[:, None] * 14 + np.arange(16)[None, :]
    w = xf[idx]
    cur, p1, p2 = w[:, 2:], w[:, 1:15], w[:, 0:14]
    best = np.full(nf, np.inf)
    bk = np.zeros(nf, dtype=np.int64)
    bmax = np.zeros(nf)
    for k in range(8):
        pred = (coefs[2 * k] * p1 + coefs[2 * k + 1] * p2) / 2048.0
        res = cur - pred
        m = np.abs(res).max(1)
        score = m + 1e-9 * (res * res).sum(1)
        better = score < best
        best = np.where(better, score, best)
        bk = np.where(better, k, bk)
        bmax = np.where(better, m, bmax)
    return bk, bmax


def encode_dsp(x, coefs=None, progress=None):
    """Encode int16 samples -> (adpcm bytes, coefs, initial ps). Output length follows DSP nibble rules."""
    x = np.asarray(x, dtype=np.int16)
    N = len(x)
    if coefs is None:
        coefs = calc_coefs(x)
    nf = max(1, (N + 13) // 14)
    bk, bmax = _choose_predictors(x, coefs)
    xs = np.zeros(nf * 14, dtype=np.int64)
    xs[:N] = x
    xl = xs.tolist()
    bkl = bk.tolist()
    bml = bmax.tolist()
    out = bytearray()
    h1 = h2 = 0
    for f in range(nf):
        k = bkl[f]
        c1 = coefs[2 * k]
        c2 = coefs[2 * k + 1]
        m = bml[f]
        s = 0
        while s < 15 and m > 7.49 * (1 << s):
            s += 1
        base_i = f * 14
        while True:
            S = 1 << s
            half = S >> 1
            a1, a2 = h1, h2
            nibs = []
            ok = True
            for i in range(14):
                base = (c1 * a1 + c2 * a2 + 1024) >> 11
                nb = (xl[base_i + i] - base + half) // S
                if nb > 7 or nb < -8:
                    ok = False
                    break
                d = nb * S + base
                if d > 32767:
                    d = 32767
                elif d < -32768:
                    d = -32768
                nibs.append(nb & 15)
                a2 = a1
                a1 = d
            if ok or s >= 15:
                if not ok:  # clip at max scale
                    pass
                break
            s += 1
        if not ok:
            # re-run clamped at max scale
            S = 1 << s
            half = S >> 1
            a1, a2 = h1, h2
            nibs = []
            for i in range(14):
                base = (c1 * a1 + c2 * a2 + 1024) >> 11
                nb = (xl[base_i + i] - base + half) // S
                nb = max(-8, min(7, nb))
                d = _clamp16(nb * S + base)
                nibs.append(nb & 15)
                a2 = a1
                a1 = d
        h1, h2 = a1, a2
        out.append((k << 4) | s)
        for i in range(0, 14, 2):
            out.append((nibs[i] << 4) | nibs[i + 1])
        if progress and (f & 0x3FFF) == 0:
            progress(f / float(nf))
    rem = N % 14
    if rem:
        total = (nf - 1) * 8 + 1 + (rem + 1) // 2
        del out[total:]
    return bytes(out), coefs, out[0] if out else 0


def nibble_count(nsamples):
    rem = nsamples % 14
    return (nsamples // 14) * 16 + ((rem + 2) if rem else 0)


# ------------------------------------------------------------------ container
class WasChannel:
    def __init__(self):
        self.coefs = [0] * 16
        self.gain = 0
        self.ps = 0
        self.hist1 = 0
        self.hist2 = 0
        self.loop_ps = 0
        self.loop_hist1 = 0
        self.loop_hist2 = 0
        self.data = b""
        self.header_tail = b"\0" * 0x16


class WasFile:
    def __init__(self):
        self.field04 = 0x18
        self.field0c = 0x48
        self.interleave = 0x8000
        self.reserved = b"\0" * 8
        self.sample_count = 0
        self.sample_rate = 24000
        self.loop_flag = 0
        self.fmt = 0
        self.loop_start = 2
        self.loop_end = 0
        self.cur_addr = 2
        self.channels = []

    # -- info
    @property
    def num_channels(self):
        return len(self.channels)

    @property
    def duration(self):
        return self.sample_count / float(self.sample_rate or 1)

    @staticmethod
    def parse(buf):
        if buf[:4] != MAGIC:
            raise ValueError("Not an iSWS .was file")
        w = WasFile()
        f04, nch, f0c, il, bpc = struct.unpack(">5I", buf[4:24])
        if nch < 1 or nch > 16 or il == 0:
            raise ValueError("Unsupported .was header (channels=%d interleave=%d)" % (nch, il))
        w.field04, w.field0c, w.interleave = f04, f0c, il
        w.reserved = buf[24:32]
        for i in range(nch):
            o = FIRST_CH_HDR + DSP_HDR * i
            h = buf[o:o + DSP_HDR]
            if len(h) < DSP_HDR:
                raise ValueError("File truncated in channel header")
            ns, nn, sr, lf, fm, ls, le, ca = struct.unpack(">3I2H3I", h[:0x1c])
            ch = WasChannel()
            ch.coefs = list(struct.unpack(">16h", h[0x1c:0x3c]))
            ch.gain, ch.ps = struct.unpack(">2H", h[0x3c:0x40])
            ch.hist1, ch.hist2 = struct.unpack(">2h", h[0x40:0x44])
            ch.loop_ps = struct.unpack(">H", h[0x44:0x46])[0]
            ch.loop_hist1, ch.loop_hist2 = struct.unpack(">2h", h[0x46:0x4a])
            ch.header_tail = h[0x4a:]
            if i == 0:
                w.sample_count, w.sample_rate = ns, sr
                w.loop_flag, w.fmt = lf, fm
                w.loop_start, w.loop_end, w.cur_addr = ls, le, ca
            w.channels.append(ch)
        pos = FIRST_CH_HDR + DSP_HDR * nch
        got = [bytearray() for _ in range(nch)]
        nblocks = (bpc + il - 1) // il
        for b in range(nblocks):
            take = min(il, bpc - b * il)
            for c in range(nch):
                got[c] += buf[pos:pos + take]
                pos += il
        for c in range(nch):
            w.channels[c].data = bytes(got[c])
        return w

    def build(self):
        nch = len(self.channels)
        bpc = max(len(c.data) for c in self.channels)
        il = self.interleave
        out = bytearray()
        out += MAGIC + struct.pack(">5I", self.field04, nch, self.field0c, il, bpc) + self.reserved
        nn = nibble_count(self.sample_count)
        for ch in self.channels:
            h = struct.pack(">3I2H3I", self.sample_count, nn, self.sample_rate, self.loop_flag, self.fmt,
                            self.loop_start, self.loop_end, self.cur_addr)
            h += struct.pack(">16h", *ch.coefs)
            h += struct.pack(">2H2h", ch.gain, ch.ps, ch.hist1, ch.hist2)
            h += struct.pack(">H2h", ch.loop_ps, ch.loop_hist1, ch.loop_hist2)
            h += ch.header_tail
            assert len(h) == DSP_HDR, len(h)
            out += h
        nblocks = (bpc + il - 1) // il
        for b in range(nblocks):
            for ch in self.channels:
                chunk = ch.data[b * il:(b + 1) * il]
                out += chunk + b"\0" * (il - len(chunk))
        return bytes(out)

    # -- audio
    def decode_pcm(self, progress=None):
        """Return int16 array (n, channels)."""
        cols = []
        for i, ch in enumerate(self.channels):
            cb = (lambda p, i=i: progress((i + p) / len(self.channels))) if progress else None
            cols.append(decode_dsp(ch.data, ch.coefs, self.sample_count, ch.hist1, ch.hist2, cb))
        return np.stack(cols, 1)

    @staticmethod
    def from_pcm(pcm, sample_rate, template=None, progress=None):
        """Encode int16 (n, ch) to a new WasFile. 'template' supplies unknown header fields."""
        pcm = np.asarray(pcm, dtype=np.int16)
        if pcm.ndim == 1:
            pcm = pcm[:, None]
        n, nch = pcm.shape
        w = WasFile()
        if template is not None:
            w.field04, w.field0c = template.field04, template.field0c
            w.interleave = template.interleave
            w.reserved = template.reserved
            w.fmt = template.fmt
        w.sample_count = n
        w.sample_rate = int(sample_rate)
        w.loop_flag = 0
        w.loop_start = 2
        w.cur_addr = 2
        w.loop_end = max(0, nibble_count(n) - 1)
        for c in range(nch):
            cb = (lambda p, c=c: progress((c + p) / nch)) if progress else None
            data, coefs, ps0 = encode_dsp(pcm[:, c], progress=cb)
            ch = WasChannel()
            ch.coefs = coefs
            ch.data = data
            ch.ps = data[0] if data else 0
            w.channels.append(ch)
        # Header fields 0x04/0x0C derived from the stream (hypothesis from MUSIC_MAIN_MENU:
        # 0x04 = rate/1000, 0x0C = number of full interleave blocks per channel)
        w.field04 = max(1, int(sample_rate) // 1000)
        w.field0c = (len(w.channels[0].data) // w.interleave) if w.channels else 0
        return w
