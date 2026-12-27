"""Minimal WAV reader/writer (PCM 8/16/24/32, float32/64, WAVE_FORMAT_EXTENSIBLE) + resampler."""
import struct
import numpy as np


def read_wav(path_or_bytes):
    """Return (samples int16 array shape (n, ch), sample_rate)."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        b = bytes(path_or_bytes)
    else:
        with open(path_or_bytes, "rb") as f:
            b = f.read()
    if b[:4] != b"RIFF" or b[8:12] != b"WAVE":
        raise ValueError("Not a RIFF/WAVE file")
    pos = 12
    fmt = None
    data = None
    while pos + 8 <= len(b):
        cid = b[pos:pos + 4]
        size = struct.unpack("<I", b[pos + 4:pos + 8])[0]
        body = b[pos + 8:pos + 8 + size]
        if cid == b"fmt ":
            fmt = body
        elif cid == b"data":
            data = body
            if fmt is not None:
                break
        pos += 8 + size + (size & 1)
    if fmt is None or data is None:
        raise ValueError("WAV file is missing fmt or data chunk")
    tag, ch, sr, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
    if tag == 0xFFFE and len(fmt) >= 26:
        tag = struct.unpack("<H", fmt[24:26])[0]
    if ch < 1:
        raise ValueError("Invalid channel count")
    if tag == 1:
        if bits == 8:
            a = (np.frombuffer(data, dtype=np.uint8).astype(np.int32) - 128) << 8
        elif bits == 16:
            n = len(data) // 2
            a = np.frombuffer(data, dtype="<i2", count=n).astype(np.int32)
        elif bits == 24:
            n = len(data) // 3
            r = np.frombuffer(data, dtype=np.uint8, count=n * 3).reshape(-1, 3).astype(np.int32)
            v = r[:, 0] | (r[:, 1] << 8) | (r[:, 2] << 16)
            v = np.where(v >= 1 << 23, v - (1 << 24), v)
            a = v >> 8
        elif bits == 32:
            n = len(data) // 4
            a = np.frombuffer(data, dtype="<i4", count=n).astype(np.int64) >> 16
        else:
            raise ValueError("Unsupported PCM bit depth: %d" % bits)
        a = a.astype(np.int32)
    elif tag == 3:
        dt = "<f4" if bits == 32 else "<f8"
        f = np.frombuffer(data, dtype=dt, count=len(data) // (bits // 8)).astype(np.float64)
        a = np.clip(np.round(f * 32768.0), -32768, 32767).astype(np.int32)
    else:
        raise ValueError("Unsupported WAV format tag 0x%04x (need PCM or float)" % tag)
    n = (len(a) // ch) * ch
    a = a[:n].reshape(-1, ch)
    return np.clip(a, -32768, 32767).astype(np.int16), sr


def write_wav(path, pcm, sr):
    """pcm: int16 array (n, ch)."""
    pcm = np.asarray(pcm, dtype="<i2")
    if pcm.ndim == 1:
        pcm = pcm[:, None]
    ch = pcm.shape[1]
    raw = pcm.tobytes()
    hdr = b"RIFF" + struct.pack("<I", 36 + len(raw)) + b"WAVE"
    hdr += b"fmt " + struct.pack("<IHHIIHH", 16, 1, ch, sr, sr * ch * 2, ch * 2, 16)
    hdr += b"data" + struct.pack("<I", len(raw))
    if hasattr(path, "write"):
        path.write(hdr + raw)
    else:
        with open(path, "wb") as f:
            f.write(hdr)
            f.write(raw)


def wav_bytes(pcm, sr):
    import io
    bio = io.BytesIO()
    write_wav(bio, pcm, sr)
    return bio.getvalue()


def resample(pcm, sr_in, sr_out):
    """Band-limited (FFT) resampling of an int16 (n, ch) array."""
    if sr_in == sr_out or len(pcm) == 0:
        return pcm
    n_in = pcm.shape[0]
    n_out = max(1, int(round(n_in * sr_out / float(sr_in))))
    out = np.empty((n_out, pcm.shape[1]), dtype=np.int16)
    for c in range(pcm.shape[1]):
        x = pcm[:, c].astype(np.float64)
        spec = np.fft.rfft(x)
        m = n_out // 2 + 1
        if m <= len(spec):
            new = spec[:m].copy()
            if n_out % 2 == 0:
                new[-1] = new[-1].real
        else:
            new = np.zeros(m, dtype=complex)
            new[:len(spec)] = spec
        y = np.fft.irfft(new, n_out) * (n_out / float(n_in))
        out[:, c] = np.clip(np.round(y), -32768, 32767).astype(np.int16)
    return out
