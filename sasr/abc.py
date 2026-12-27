"""'.abc' sound banks: several complete audio streams stored back to back.

* Wii   : mono Nintendo DSP-ADPCM streams (0x60 byte DSP header + ADPCM), each starting on a 0x100 boundary.
* X360  : complete XMA2 RIFF files ('RIFF'/'WAVE', fmt tag 0x166), each starting on a 0x800 boundary.
* PC    : complete Microsoft-ADPCM WAVE files ('RIFF'/'WAVE', fmt tag 0x0002, mono), each starting on a 0x40 boundary.
* PS3   : Sony MSF streams ('MSF\\x02' header, ATRAC3), each starting on a 0x40 boundary.
unpack() splits the bank into its streams (+ WAV previews); pack() puts them back together, re-encoding a stream
only when its WAV was edited.
"""
import re
import hashlib
import json
import os
import struct

import numpy as np

from . import was, wavio, msa


class AbcError(Exception):
    pass


LAST_NOTE = ""
EXT = {"wii": "dsp", "x360": "xma", "pc": "adpcm"}      # extension of the raw stream files written by unpack()


def _align(n, a):
    return (n + a - 1) // a * a


def _xma_end(buf, pos):
    """End offset of the XMA RIFF that starts at pos (end of its 'data' chunk), or None if it is not one."""
    if buf[pos:pos + 4] != b"RIFF" or buf[pos + 8:pos + 12] != b"WAVE":
        return None
    o = pos + 12
    fmt = None
    while o + 8 <= len(buf):
        tag, cs = buf[o:o + 4], struct.unpack_from("<I", buf, o + 4)[0]
        if tag == b"fmt ":
            fmt = struct.unpack_from("<H", buf, o + 8)[0]
        elif tag == b"data":
            return o + 8 + cs if fmt in (0x165, 0x166) and o + 8 + cs <= len(buf) else None
        o += 8 + cs + (cs & 1)
    return None


def _pc_end(buf, pos):
    """End offset of the MS-ADPCM WAVE that starts at pos = end of its 'data' chunk, or None if it is not one.
    (The RIFF size field is not used: in these files it leaves out the 'pada' chunk.)"""
    if buf[pos:pos + 4] != b"RIFF" or buf[pos + 8:pos + 12] != b"WAVE":
        return None
    o = pos + 12
    tag = None
    while o + 8 <= len(buf):
        t, cs = buf[o:o + 4], struct.unpack_from("<I", buf, o + 4)[0]
        if t == b"fmt ":
            tag = struct.unpack_from("<H", buf, o + 8)[0]
        elif t == b"data":
            return o + 8 + cs if tag == 2 and o + 8 + cs <= len(buf) else None
        elif t == b"RIFF":
            return None
        o += 8 + cs + (cs & 1)
    return None


def detect(buf):
    if buf[:4] == b"RIFF" and _xma_end(buf, 0):
        return "x360"
    if buf[:4] == b"RIFF" and _pc_end(buf, 0):
        return "pc"
    if buf[:4] == b"MSF\x02":
        return "ps3"
    if len(buf) >= 0x60:
        samples, nibbles, rate = struct.unpack(">3I", buf[:12])
        if 0 < samples and nibbles >= samples // 14 * 16 and 4000 <= rate <= 96000 and buf[0x10:0x14] == b"\0\0\0\2":
            return "wii"
    raise AbcError("not a recognised .abc (not Wii DSP, PC MS-ADPCM, PS3 MSF or Xbox 360 XMA)")


def split(buf):
    """Return (platform, [(offset, size)])  - size excludes the padding before the next stream."""
    plat = detect(buf)
    out = []
    pos = 0
    if plat == "x360":
        while pos + 12 <= len(buf):
            end = _xma_end(buf, pos)
            if end is None:
                break
            out.append((pos, end - pos))
            pos = _align(end, 0x800)
    elif plat == "pc":
        while pos + 12 <= len(buf):
            end = _pc_end(buf, pos)
            if end is None:
                break
            out.append((pos, end - pos))
            pos = _align(end, 0x40)
            if buf[pos:pos + 4] != b"RIFF":               # not on the usual 0x40 grid: skip the zero padding
                q = end
                while q < len(buf) and buf[q] == 0:
                    q += 1
                pos = q
    elif plat == "ps3":
        while pos + 0x40 <= len(buf) and buf[pos:pos + 4] == b"MSF\x02":
            size = 0x40 + struct.unpack(">I", buf[pos + 12:pos + 16])[0]
            out.append((pos, size))
            pos = _align(pos + size, 0x40)
    else:
        while pos + 0x60 <= len(buf):
            samples, nibbles, rate = struct.unpack(">3I", buf[pos:pos + 12])
            if not (samples and 4000 <= rate <= 96000):
                break
            size = 0x60 + (nibbles + 1) // 2
            out.append((pos, size))
            pos = _align(pos + size, 0x100)
    if not out:
        raise AbcError("no streams found")
    return plat, out


# ------------------------------------------------------------------ decoding
def _dsp_pcm(s):
    samples, nibbles, rate = struct.unpack(">3I", s[:12])
    coefs = list(struct.unpack(">16h", s[0x1C:0x3C]))
    h1, h2 = struct.unpack(">hh", s[0x40:0x44])
    return was.decode_dsp(s[0x60:], coefs, samples, h1, h2), rate


def stream_pcm(plat, s):
    """-> (int16 array (n, ch), rate)"""
    if plat == "wii":
        pcm, rate = _dsp_pcm(s)
        return pcm[:, None], rate
    if plat == "x360":
        return _xma_pcm(s)
    if plat == "pc":
        return _pc_pcm(s)
    return msa.msa_to_pcm(s)


def _xma_pcm(data):
    """Decode an XMA2 RIFF with ffmpeg."""
    import subprocess
    import tempfile
    ff = msa._find("ffmpeg")
    with tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "in.xma"), os.path.join(td, "out.wav")
        with open(src, "wb") as f:
            f.write(data)
        kw = {"creationflags": 0x08000000} if os.name == "nt" else {}
        r = subprocess.run([ff, "-v", "error", "-y", "-i", src, "-c:a", "pcm_s16le", dst], stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, **kw)
        if r.returncode or not os.path.exists(dst):
            raise AbcError("ffmpeg could not decode the XMA stream: " + r.stdout.decode("utf-8", "replace")[:200])
        return wavio.read_wav(dst)


# ------------------------------------------------------------------ PC: Microsoft ADPCM (WAVE tag 2)
_MS_ADAPT = np.array([230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230], np.int64)
_MS_COEF = np.array([(256, 0), (512, -256), (0, 0), (192, 64), (240, 0), (460, -208), (392, -232)], np.int64)


def _div256(x):
    """x / 256 truncated toward zero (as ffmpeg and the Windows codec do)."""
    return np.where(x >= 0, x >> 8, -((-x) >> 8))


def _pc_parts(s):
    """-> (chunks [(tag, bytes)], fmt dict) of one MS-ADPCM WAVE file."""
    chunks = []
    o, fmt = 12, None
    while o + 8 <= len(s):
        tag, cs = s[o:o + 4], struct.unpack_from("<I", s, o + 4)[0]
        body = s[o + 8:o + 8 + cs]
        chunks.append((tag, body))
        if tag == b"fmt ":
            ftag, ch, rate, _avg, align, _bits, cb = struct.unpack_from("<HHIIHHH", body, 0)
            spb = struct.unpack_from("<H", body, 18)[0]
            ncoef = struct.unpack_from("<H", body, 20)[0]
            coefs = np.array(struct.unpack_from("<%dh" % (2 * ncoef), body, 22), np.int64).reshape(-1, 2)
            fmt = dict(tag=ftag, ch=ch, rate=rate, align=align, spb=spb, coefs=coefs)
        o += 8 + cs + (cs & 1)
    if fmt is None or fmt["tag"] != 2:
        raise AbcError("not an MS-ADPCM WAVE stream")
    return chunks, fmt


def _ms_decode(data, fmt):
    """MS-ADPCM mono blocks -> int16 (n,).  Vectorised over blocks."""
    if fmt["ch"] != 1:
        raise AbcError("only mono MS-ADPCM streams are supported (this one has %d channels)" % fmt["ch"])
    al, spb, coefs = fmt["align"], fmt["spb"], fmt["coefs"]
    nb = len(data) // al
    B = np.frombuffer(data[:nb * al], np.uint8).reshape(nb, al)
    pred = B[:, 0].astype(np.int64)
    pred = np.minimum(pred, len(coefs) - 1)
    c1, c2 = coefs[pred, 0], coefs[pred, 1]
    delta = B[:, 1:3].copy().view("<i2")[:, 0].astype(np.int64)
    s1 = B[:, 3:5].copy().view("<i2")[:, 0].astype(np.int64)
    s2 = B[:, 5:7].copy().view("<i2")[:, 0].astype(np.int64)
    out = np.zeros((nb, spb), np.int64)
    out[:, 0], out[:, 1] = s2, s1
    nib = np.empty((nb, (al - 7) * 2), np.int64)
    nib[:, 0::2] = B[:, 7:] >> 4
    nib[:, 1::2] = B[:, 7:] & 15
    for k in range(spb - 2):
        n = nib[:, k]
        sn = np.where(n >= 8, n - 16, n)
        p = _div256(s1 * c1 + s2 * c2)
        v = np.clip(p + sn * delta, -32768, 32767)
        out[:, k + 2] = v
        s2, s1 = s1, v
        delta = np.maximum((_MS_ADAPT[n] * delta) >> 8, 16)
    return out.reshape(-1).astype(np.int16)


def _ms_encode(pcm, fmt):
    """int16 (n,) -> MS-ADPCM mono blocks (bytes).  Per block the predictor with the smallest error is chosen."""
    al, spb, coefs = fmt["align"], fmt["spb"], fmt["coefs"]
    n = len(pcm)
    nb = max(1, (n + spb - 1) // spb)
    x = np.zeros(nb * spb, np.int64)
    x[:n] = pcm
    X = x.reshape(nb, spb)
    best_err = np.full(nb, np.inf)
    best = np.zeros((nb, al), np.uint8)
    for pi in range(len(coefs)):
        c1, c2 = int(coefs[pi, 0]), int(coefs[pi, 1])
        for d0 in (0, 1):
            s2, s1 = X[:, 0].copy(), X[:, 1].copy()
            if d0:
                est = np.abs(X[:, 2] - _div256(s1 * c1 + s2 * c2)) // 4
                delta = np.maximum(est, 16)
            else:
                delta = np.full(nb, 16, np.int64)
            hdr_delta = delta.copy()
            err = np.zeros(nb)
            nibs = np.zeros((nb, spb - 2), np.int64)
            for k in range(spb - 2):
                p = _div256(s1 * c1 + s2 * c2)
                q = np.clip(np.round((X[:, k + 2] - p) / delta.astype(np.float64)), -8, 7).astype(np.int64)
                v = np.clip(p + q * delta, -32768, 32767)
                err += (v - X[:, k + 2]).astype(np.float64) ** 2
                nibs[:, k] = q & 15
                s2, s1 = s1, v
                delta = np.maximum((_MS_ADAPT[q & 15] * delta) >> 8, 16)
            sel = err < best_err
            if not sel.any():
                continue
            blk = np.zeros((nb, al), np.uint8)
            blk[:, 0] = pi
            blk[:, 1:3] = np.clip(hdr_delta, -32768, 32767).astype("<i2").view(np.uint8).reshape(nb, 2)
            blk[:, 3:5] = X[:, 1].astype("<i2").view(np.uint8).reshape(nb, 2)
            blk[:, 5:7] = X[:, 0].astype("<i2").view(np.uint8).reshape(nb, 2)
            blk[:, 7:] = ((nibs[:, 0::2] << 4) | nibs[:, 1::2]).astype(np.uint8)
            best[sel] = blk[sel]
            best_err[sel] = err[sel]
    return best.tobytes(), nb * spb


def _pc_trim(s, max_bytes):
    """Shorten a PC stream so it fits max_bytes: cut the end (with a short fade-out) and re-encode.  -> (stream, seconds cut)"""
    chunks, fmt = _pc_parts(s)
    data = next(b for t, b in chunks if t == b"data")
    over = len(s) - len(data)               # everything that is not ADPCM blocks (headers, other chunks)
    blocks = (max_bytes - over) // fmt["align"]
    if blocks < 1:
        raise AbcError("the slot is too small to hold any audio")
    pcm = _ms_decode(data, fmt)
    keep = min(len(pcm), blocks * fmt["spb"])
    pcm = pcm[:keep].astype(np.float64)
    nf = min(keep, int(fmt["rate"] * 0.008))
    pcm[keep - nf:] *= np.linspace(1.0, 0.0, nf)
    out = _pc_encode(np.round(pcm).astype(np.int16), fmt["rate"], s)
    if len(out) > max_bytes:
        raise AbcError("could not fit the stream into its slot")
    return out, (len(data) // fmt["align"] * fmt["spb"] - keep) / float(fmt["rate"])


def _pc_pcm(s):
    chunks, fmt = _pc_parts(s)
    data = next(b for t, b in chunks if t == b"data")
    return _ms_decode(data, fmt)[:, None], fmt["rate"]


def _pc_encode(pcm, rate, template, max_bytes=None, min_rate=16000):
    """Encode mono PCM as a PC MS-ADPCM stream with the template's header.  With max_bytes the stream must not be longer
    than that: if needed the sample rate is LOWERED (the whole sound is kept, only the highest frequencies go) down to
    min_rate, and only then is the end cut.  The note about what was done is left in LAST_NOTE."""
    global LAST_NOTE
    LAST_NOTE = ""
    chunks, fmt = _pc_parts(template)
    pcm = np.asarray(pcm)
    if pcm.ndim == 2:
        pcm = pcm.astype(np.int32).mean(1) if pcm.shape[1] > 1 else pcm[:, 0]
    pcm = np.clip(pcm, -32768, 32767).astype(np.int16)
    if len(pcm) < 2:
        raise AbcError("the WAV is too short")
    tdata = next(b for t, b in chunks if t == b"data")
    old_n = len(tdata) // fmt["align"] * fmt["spb"]
    overhead = len(template) - len(tdata)
    out_rate = fmt["rate"]
    duration = len(pcm) / float(rate)
    if max_bytes is not None:
        max_blocks = (max_bytes - overhead) // fmt["align"]
        if max_blocks < 1:
            raise AbcError("the slot is too small to hold any audio")
        allowed = max_blocks * fmt["spb"]
        need = -(-int(round(duration * out_rate)) // fmt["spb"]) * fmt["spb"]
        if need > allowed:
            out_rate = max(min_rate, int(allowed / duration * 0.998))
            LAST_NOTE = "sample rate lowered from %d to %d Hz to fit the slot (%d bytes)" % (fmt["rate"], out_rate, max_bytes)
    if rate != out_rate:
        pcm = wavio.resample(pcm[:, None], rate, out_rate)[:, 0]
    if max_bytes is not None and len(pcm) > allowed:
        cut = len(pcm) - allowed
        pcm = pcm[:allowed].astype(np.float64)
        nf = min(len(pcm), int(out_rate * 0.008))
        pcm[len(pcm) - nf:] *= np.linspace(1.0, 0.0, nf)
        pcm = np.round(pcm).astype(np.int16)
        LAST_NOTE += (" and " if LAST_NOTE else "") + "%.3f s cut off the end" % (cut / float(out_rate))
    data, padded = _ms_encode(pcm, fmt)
    out = bytearray()
    for tag, body in chunks:
        if tag == b"fmt ":
            body = bytearray(body)
            struct.pack_into("<I", body, 4, out_rate)
            struct.pack_into("<I", body, 8, int(round(out_rate * fmt["align"] / float(fmt["spb"]))))
            body = bytes(body)
        elif tag == b"data":
            body = data
        elif tag == b"smpl" and len(body) >= 36 + 24:
            body = bytearray(body)
            if out_rate != fmt["rate"]:
                struct.pack_into("<I", body, 8, int(round(1e9 / out_rate)))        # sample period in ns
            if struct.unpack_from("<I", body, 28)[0]:
                end = struct.unpack_from("<I", body, 36 + 12)[0]
                if end >= old_n - 1 or end >= len(pcm):       # loop covered the whole stream: follow the new length
                    struct.pack_into("<I", body, 36 + 12, len(pcm) - 1)
            body = bytes(body)
        out += tag + struct.pack("<I", len(body)) + body + (b"\0" if len(body) & 1 else b"")
    # keep the original file's RIFF size convention (it omits the 'pada' chunk)
    quirk = (len(template) - 8) - struct.unpack_from("<I", template, 4)[0]
    return b"RIFF" + struct.pack("<I", len(out) + 4 - quirk) + b"WAVE" + bytes(out)


def _dsp_encode(pcm, rate, template):
    pcm = np.asarray(pcm)
    if pcm.ndim == 2:
        pcm = pcm.astype(np.int32).mean(1) if pcm.shape[1] > 1 else pcm[:, 0]
    pcm = np.clip(pcm, -32768, 32767).astype(np.int16)
    data, coefs, ps = was.encode_dsp(pcm)
    n = len(pcm)
    nib = was.nibble_count(n)
    h = bytearray(template[:0x60])
    struct.pack_into(">3I", h, 0, n, nib, rate)
    struct.pack_into(">I", h, 0x14, nib - 1)
    struct.pack_into(">16h", h, 0x1C, *coefs)
    struct.pack_into(">H", h, 0x3E, ps)
    struct.pack_into(">hh", h, 0x40, 0, 0)
    return bytes(h) + data[:(nib + 1) // 2]


def encode_stream(plat, pcm, rate, template, max_bytes=None):
    if plat == "wii":
        return _dsp_encode(pcm, rate, template)
    if plat == "x360":
        raise AbcError("Xbox 360 XMA audio cannot be encoded by this tool. Encode your sound with Microsoft's xmaencode.exe "
                       "(XMA2 RIFF) and put that file over the stream_NN.xma of the unpacked folder instead of editing the .wav")
    if plat == "pc":
        return _pc_encode(pcm, rate, template, max_bytes)
    return msa.pcm_to_msa(pcm, rate, template=template)


# ------------------------------------------------------------------ unpack / pack
def _sha(b):
    return hashlib.sha1(b).hexdigest()


def unpack(buf, outdir, wavs=True, log=None):
    plat, streams = split(buf)
    os.makedirs(outdir, exist_ok=True)
    ext = EXT.get(plat, "msf")
    man = {"platform": plat, "size": len(buf), "streams": []}
    for i, (off, size) in enumerate(streams):
        s = buf[off:off + size]
        name = "stream_%02d" % i
        with open(os.path.join(outdir, name + "." + ext), "wb") as f:
            f.write(s)
        ent = {"name": name, "offset": off, "size": size, "sha1": _sha(s)}
        if wavs:
            try:
                pcm, rate = stream_pcm(plat, s)
                wp = os.path.join(outdir, name + ".wav")
                wavio.write_wav(wp, pcm, rate)
                with open(wp, "rb") as f:
                    ent["wav_sha1"] = _sha(f.read())
            except Exception as ex:      # e.g. ffmpeg missing: the raw stream is still written
                if log:
                    log("%s: no WAV preview (%s)" % (name, ex))
        man["streams"].append(ent)
    with open(os.path.join(outdir, "abc.json"), "w") as f:
        json.dump(man, f, indent=1)
    return len(streams)


def stream_info(plat, s):
    """Short description of one stream for lists."""
    try:
        if plat == "wii":
            samples, nibbles, rate = struct.unpack(">3I", s[:12])
            return "%d Hz, mono, %.2f s" % (rate, samples / float(rate))
        if plat == "pc":
            _c, f = _pc_parts(s)
            return "%d Hz, mono, %.2f s (MS ADPCM)" % (f["rate"], len(next(b for t, b in _c if t == b"data")) // f["align"] * f["spb"] / float(f["rate"]))
        if plat == "x360":
            o = 12
            while o + 8 <= len(s):
                tag, cs = s[o:o + 4], struct.unpack_from("<I", s, o + 4)[0]
                if tag == b"fmt ":
                    ch, rate = struct.unpack_from("<HI", s, o + 10)
                    return "%d Hz, %d ch (XMA2)" % (rate, ch)
                o += 8 + cs + (cs & 1)
        if plat == "ps3":
            return "MSF / ATRAC3"
    except Exception:
        pass
    return ""


def load(buf):
    """-> (manifest, [stream bytes]) of a bank in memory (the same data unpack() writes to a folder)."""
    plat, streams = split(buf)
    man = {"platform": plat, "size": len(buf), "streams": []}
    data = []
    for i, (off, size) in enumerate(streams):
        s = bytes(buf[off:off + size])
        man["streams"].append({"name": "stream_%02d" % i, "offset": off, "size": size, "sha1": _sha(s)})
        data.append(s)
    return man, data


def _verify(out, man, streams):
    """The rebuilt bank must split back into exactly the same streams; otherwise refuse to hand out a broken file."""
    try:
        _p, found = split(out)
    except AbcError:
        found = []
    if len(found) != len(streams) or any(out[o:o + n] != bytes(st) for (o, n), st in zip(found, streams)):
        raise AbcError("the rebuilt bank does not split back into its %d streams (found %d). Not written. "
                       "One of the streams is probably not valid for this platform." % (len(streams), len(found)))


def assemble(man, streams, compact=False, log=None, grow=False, fit=False):
    """Put streams (list of bytes, same order as man['streams']) into a bank.  See pack() for 'compact' and 'grow'."""
    plat = man["platform"]
    align = {"wii": 0x100, "x360": 0x800}.get(plat, 0x40)     # PC / PS3: 0x40
    ents = man["streams"]
    out = bytearray()
    moved = []
    streams = list(streams)
    for i, (ent, s) in enumerate(zip(ents, streams)):
        if fit and not compact and not grow and len(s) > _slot(man, i):
            slot = _slot(man, i)
            if plat != "pc":
                raise AbcError("%s needs %d bytes but its original slot is %d bytes: make the audio shorter / lower the sample rate"
                               % (ent["name"], len(s), slot))
            s, cut = _pc_trim(s, slot)
            streams[i] = s
            if log:
                log("%s: %.3f s cut off its end to keep the stream at its original offset" % (ent["name"], cut))
        if compact:
            out += b"\0" * (_align(len(out), align) - len(out))
        elif fit and not grow:
            pos = ent["offset"]                    # offsets and file size never change
            out += b"\0" * (pos - len(out))
        elif grow:
            pos = max(ent["offset"], _align(len(out), align))
            if pos != ent["offset"]:
                moved.append(ent["name"])
            out += b"\0" * (pos - len(out))
        else:
            slot = _slot(man, i)
            if len(s) > slot:
                raise AbcError("%s needs %d bytes but its original slot is %d bytes: make the audio shorter / lower the "
                               "sample rate, or allow longer streams (later streams then move)" % (ent["name"], len(s), slot))
            out += b"\0" * (ent["offset"] - len(out))
        out += s
        if compact:
            out += b"\0" * (_align(len(out), align) - len(out))
    if grow and not compact:
        out += b"\0" * (_align(len(out), align) - len(out))
        out += b"\0" * (man["size"] - len(out))
        if moved and log:
            log("longer streams: %d later stream(s) moved (%s...)" % (len(moved), ", ".join(moved[:3])))
    elif fit and not compact:
        out += b"\0" * (man["size"] - len(out))
    elif not compact:
        out += b"\0" * (man["size"] - len(out))
    out = bytes(out)
    _verify(out, man, streams)
    return out


def pack(folder, log=None, compact=False, grow=False, fit=False):
    """Rebuild the bank.  By default every stream stays at its ORIGINAL offset and the file keeps its original size
    (the game most likely refers to sounds by offset), so a stream must fit its original slot.
    fit=True keeps EVERY stream at its original offset (the game finds streams by offset): a stream longer than its slot gets
    its end trimmed (short fade-out, reported in the log).  The file keeps its size: the game reads a bank at its original size,
    so even the last stream must fit (a longer one is played with garbage at its end).
    grow=True lets a stream be longer than its slot: it keeps its offset and the streams after it move back just as far
    as needed (the file gets longer); everything before it stays where it was.
    compact=True packs the streams back to back instead (offsets/size change)."""
    with open(os.path.join(folder, "abc.json")) as f:
        man = json.load(f)
    plat = man["platform"]
    ext = EXT.get(plat, "msf")
    streams = []
    for i, ent in enumerate(man["streams"]):
        rawp = os.path.join(folder, ent["name"] + "." + ext)
        wavp = os.path.join(folder, ent["name"] + ".wav")
        with open(rawp, "rb") as f:
            s = f.read()
        if plat == "x360" and _xma_end(s, 0) is None:
            raise AbcError("%s is not an XMA2 RIFF file" % os.path.basename(rawp))
        if plat == "pc" and _pc_end(s, 0) is None:
            raise AbcError("%s is not an MS-ADPCM WAVE file" % os.path.basename(rawp))
        if os.path.exists(wavp) and ent.get("wav_sha1"):
            with open(wavp, "rb") as f:
                wb = f.read()
            if _sha(wb) != ent["wav_sha1"]:      # WAV edited -> re-encode it
                pcm, rate = wavio.read_wav(wavp)
                lim = _slot(man, i) if (fit and not grow and not compact and plat == "pc") else None
                s = encode_stream(plat, pcm, rate, s, lim)
                if log:
                    log("%s: re-encoded from WAV (%d bytes, slot %d)%s" % (ent["name"], len(s), _slot(man, i), (" - " + LAST_NOTE) if LAST_NOTE else ""))
        streams.append(s)
    return assemble(man, streams, compact, log, grow, fit)


def _slot(man, i):
    ents = man["streams"]
    end = ents[i + 1]["offset"] if i + 1 < len(ents) else man["size"]
    return end - ents[i]["offset"]


# ------------------------------------------------------------------ conversion to the PC format
def _pc_template():
    """An empty PC stream with the header the retail PC banks use (fmt, smpl with one whole-stream loop, 'pada', data)."""
    fmt = bytes.fromhex("0200010080bb0000e88000001600040020002000070000010000000200ff00000000c0004000"
                        "f0000000cc0130ff880118ff")
    smpl = bytearray(60)
    struct.pack_into("<I", smpl, 8, 20833)
    struct.pack_into("<I", smpl, 12, 60)
    struct.pack_into("<I", smpl, 28, 1)
    struct.pack_into("<I", smpl, 36 + 20, 1)
    pada = b"p" * 38
    body = b"WAVE"
    for tag, b in ((b"fmt ", fmt), (b"smpl", bytes(smpl)), (b"pada", pada), (b"data", b"")):
        body += tag + struct.pack("<I", len(b)) + b
    # RIFF size leaves out the 'pada' chunk (8 + 38 bytes), like the retail files
    return b"RIFF" + struct.pack("<I", len(body) - 46) + body


def convert_to_pc(buf, log=None, layout=None, only=None, mapping=None):
    """Convert a Wii / PS3 / Xbox 360 .abc to a PC .abc: every stream is decoded and re-encoded as mono MS-ADPCM
    (same sample rate, same stream order), streams on a 0x40 grid.  Stereo streams are mixed down to mono."""
    plat, ents = split(buf)
    if plat == "pc":
        raise AbcError("this is already a PC .abc")
    if layout is not None:
        return _convert_into_layout(plat, buf, ents, layout, log, only, mapping)
    tpl = _pc_template()
    out = bytearray()
    for i, (o, n) in enumerate(ents):
        pcm, rate = stream_pcm(plat, buf[o:o + n])
        if pcm.shape[1] > 1:
            if log:
                log("stream %d has %d channels: mixed down to mono" % (i, pcm.shape[1]))
        s = _pc_encode(pcm, rate, tpl, min_rate=4000)
        out += s
        out += b"\0" * (_align(len(out), 0x40) - len(out))
        if log:
            log("stream %d: %s -> %s" % (i, stream_info(plat, buf[o:o + n]), stream_info("pc", s)))
    return bytes(out)


def _convert_into_layout(plat, buf, ents, layout, log, only=None, mapping=None):
    """Convert into the layout of a retail PC bank: stream i goes to the offset and slot of the retail stream i, the file
    keeps the retail size (the game refers to sounds by offset and reads a bank at its original size).  A stream that is
    longer than its retail slot gets a lower sample rate."""
    lp, lents = split(layout)
    if lp != "pc":
        raise AbcError("the layout file is not a PC .abc")
    man = {"platform": "pc", "size": len(layout), "streams": [{"name": "stream_%02d" % i, "offset": o, "size": n}
                                                              for i, (o, n) in enumerate(lents)]}
    if log and len(ents) != len(lents):
        log("WARNING: the source has %d streams but the retail PC bank has %d; matching by index" % (len(ents), len(lents)))
    streams = []
    for i, (o, n) in enumerate(lents):
        tpl = layout[o:o + n]
        src = i if mapping is None else mapping.get(i)
        if src is None or src >= len(ents) or (only is not None and i not in only):
            streams.append(tpl)                       # not converted: keep the retail PC stream
            continue
        so, sn = ents[src]
        pcm, rate = stream_pcm(plat, buf[so:so + sn])
        s = _pc_encode(pcm, rate, tpl, max_bytes=n, min_rate=4000)   # never longer than the retail stream: the bank XML lists its length
        if log:
            log("stream %d: %s -> %s (retail stream was %d bytes)" % (i, stream_info(plat, buf[so:so + sn]), stream_info("pc", s), n))
        streams.append(s)
    return assemble(man, streams, log=log, fit=True)


def mapping_from_xml(src_buf, src_xml, retail_buf, retail_xml):
    """{retail stream index: source stream index} for the sounds (CD_... names) that both bank XMLs list."""
    import re
    def table(buf, xml):
        _plat, ents = split(buf)
        by_off = {o: i for i, (o, _n) in enumerate(ents)}
        out = {}
        for name, loc in re.findall(r'<channel_data name="([^"]+)"[^>]*?location="(\d+)"', xml):
            if int(loc) in by_off:
                out[name] = by_off[int(loc)]
        return out
    a, b = table(src_buf, src_xml), table(retail_buf, retail_xml)
    return {b[n]: a[n] for n in b if n in a}


# ------------------------------------------------------------------ bank .xml (is_audioscene) for PC banks
_CH_RE = re.compile(r"<channel_data\b[^>]*>")


def make_xml(abc_buf, xml_text):
    """Return xml_text with the bank size and every <channel_data> location / length rewritten from the streams of the PC .abc `abc_buf`
    (the i-th <channel_data> is the i-th stream).  Everything else in the file (names, volumes, ...) is kept byte for byte.
    Returns (new_text, changes) where changes lists the entries that moved or changed length."""
    plat, st = split(abc_buf)
    if plat != "pc":
        raise AbcError("the bank .xml is only generated for PC .abc files")
    tags = _CH_RE.findall(xml_text)
    if len(tags) != len(st):
        raise AbcError("the .xml lists %d sounds but the .abc holds %d streams" % (len(tags), len(st)))
    changes = []
    it = iter(range(len(st)))

    def fix(m):
        i = next(it)
        tag = m.group(0)
        off, size = st[i]
        old = (int(re.search(r'location="(\d+)"', tag).group(1)), int(re.search(r'length="(\d+)"', tag).group(1)))
        if old != (off, size):
            name = re.search(r'name="([^"]*)"', tag)
            changes.append((i, name.group(1) if name else "?", old, (off, size)))
        tag = re.sub(r'location="\d+"', 'location="%d"' % off, tag, count=1)
        return re.sub(r'length="\d+"', 'length="%d"' % size, tag, count=1)

    out = _CH_RE.sub(fix, xml_text)
    out, n = re.subn(r'(<bank_data\b[^>]*?\bsize=")\d+(")', lambda m: m.group(1) + str(len(abc_buf)) + m.group(2), out, count=1)
    if not n:
        raise AbcError("no <bank_data ... size=...> in the .xml")
    return out, changes


def read_xml_text(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return f.read()
