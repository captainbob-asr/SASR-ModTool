"""Wwise .wem (RIFF/RIFX, codec 0xFFFF = Wwise Vorbis) -> Ogg Vorbis -> WAV.

A Python port of the packet/setup rebuilding done by ww2ogg (Adam Gashlin, BSD licence, see data/WW2OGG_LICENSE.txt),
restricted to what the PS3 Sonic & SEGA All-Stars Racing streams use: external (library) codebooks, stripped setup
header, 2-byte or 6-byte packet headers, modified packets.  Granule positions are computed (no revorb needed).
WAV output decodes the rebuilt Ogg with ffmpeg.
"""
import os
import struct
import subprocess
import tempfile
import zlib

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CODEBOOKS = {"aotuv": "packed_codebooks_aoTuV_603.bin", "standard": "packed_codebooks.bin"}


class WemError(Exception):
    pass


def ilog(x):
    return x.bit_length() if x > 0 else 0


# ------------------------------------------------------------------ bit IO (Vorbis: LSB first)
class BitReader:
    def __init__(self, data):
        self.d = data
        self.pos = 0  # bit position

    def read(self, n):
        v = 0
        for i in range(n):
            byte = self.d[self.pos >> 3] if (self.pos >> 3) < len(self.d) else 0
            if (self.pos >> 3) >= len(self.d):
                raise WemError("ran out of bits")
            v |= ((byte >> (self.pos & 7)) & 1) << i
            self.pos += 1
        return v


class BitWriter:
    def __init__(self):
        self.out = bytearray()
        self.acc = 0
        self.nb = 0

    def write(self, v, n):
        self.acc |= (v & ((1 << n) - 1)) << self.nb
        self.nb += n
        while self.nb >= 8:
            self.out.append(self.acc & 255)
            self.acc >>= 8
            self.nb -= 8

    def flush(self):
        if self.nb:
            self.out.append(self.acc & 255)
            self.acc = 0
            self.nb = 0
        b = bytes(self.out)
        self.out = bytearray()
        return b


_CRC = []
for _i in range(256):
    _r = _i << 24
    for _ in range(8):
        _r = ((_r << 1) ^ 0x04C11DB7) & 0xFFFFFFFF if _r & 0x80000000 else (_r << 1) & 0xFFFFFFFF
    _CRC.append(_r)


def _crc(data):
    c = 0
    for b in data:
        c = ((c << 8) & 0xFFFFFFFF) ^ _CRC[((c >> 24) & 255) ^ b]
    return c


class OggWriter:
    def __init__(self, serial=0x77656D):
        self.serial = serial
        self.seq = 0
        self.out = bytearray()

    def packet(self, data, granule, first=False, last=False):
        """One packet per page (continued over several pages when > 255 segments)."""
        segs = []
        n = len(data)
        while n >= 255:
            segs.append(255)
            n -= 255
        segs.append(n)
        pos = 0
        cont = False
        while segs:
            chunk, segs = segs[:255], segs[255:]
            nbytes = sum(chunk)
            done = not segs
            flags = (1 if cont else 0) | (2 if first and not cont else 0) | (4 if last and done else 0)
            gr = granule if done else 0xFFFFFFFFFFFFFFFF
            hdr = b"OggS" + struct.pack("<BBQIII", 0, flags, gr, self.serial, self.seq, 0) + bytes([len(chunk)]) + bytes(chunk)
            page = hdr + data[pos:pos + nbytes]
            crc = _crc(page)
            page = page[:22] + struct.pack("<I", crc) + page[26:]
            self.out += page
            self.seq += 1
            pos += nbytes
            cont = True


# ------------------------------------------------------------------ codebook library
class CodebookLibrary:
    def __init__(self, path):
        d = open(path, "rb").read()
        off_off = struct.unpack("<I", d[-4:])[0]
        n = (len(d) - off_off) // 4
        self.data = d[:off_off]
        self.offsets = list(struct.unpack("<%dI" % n, d[off_off:off_off + 4 * n]))

    def get(self, i):
        if i < 0 or i >= len(self.offsets) - 1:
            raise WemError("invalid codebook id %d" % i)
        return self.data[self.offsets[i]:self.offsets[i + 1]]


def _quantvals(entries, dims):
    bits = ilog(entries)
    vals = entries >> ((bits - 1) * (dims - 1) // dims)
    while True:
        acc = acc1 = 1
        for _ in range(dims):
            acc *= vals
            acc1 *= vals + 1
        if acc <= entries < acc1:
            return vals
        if acc > entries:
            vals -= 1
        else:
            vals += 1


def _rebuild_codebook(cb, bw):
    br = BitReader(cb)
    dims = br.read(4)
    entries = br.read(14)
    bw.write(0x564342, 24)
    bw.write(dims, 16)
    bw.write(entries, 24)
    ordered = br.read(1)
    bw.write(ordered, 1)
    if ordered:
        init = br.read(5)
        bw.write(init, 5)
        cur = 0
        while cur < entries:
            num = br.read(ilog(entries - cur))
            bw.write(num, ilog(entries - cur))
            cur += num
        if cur > entries:
            raise WemError("codebook entry overflow")
    else:
        cll = br.read(3)
        sparse = br.read(1)
        if cll == 0 or cll > 5:
            raise WemError("nonsense codeword length")
        bw.write(sparse, 1)
        for _ in range(entries):
            present = 1
            if sparse:
                present = br.read(1)
                bw.write(present, 1)
            if present:
                bw.write(br.read(cll), 5)
    lt = br.read(1)
    bw.write(lt, 4)
    if lt == 1:
        mn, mx = br.read(32), br.read(32)
        vl = br.read(4)
        seq = br.read(1)
        bw.write(mn, 32)
        bw.write(mx, 32)
        bw.write(vl, 4)
        bw.write(seq, 1)
        for _ in range(_quantvals(entries, dims)):
            bw.write(br.read(vl + 1), vl + 1)
    elif lt != 0:
        raise WemError("invalid codebook lookup type")


# ------------------------------------------------------------------ RIFF parsing
class Wem:
    pass


def parse(buf):
    if buf[:4] == b"RIFX":
        e = ">"
    elif buf[:4] == b"RIFF":
        e = "<"
    else:
        raise WemError("not a RIFF/RIFX file")
    w = Wem()
    w.e = e
    chunks = {}
    pos = 12
    while pos + 8 <= len(buf):
        tag = buf[pos:pos + 4]
        size = struct.unpack(e + "I", buf[pos + 4:pos + 8])[0]
        chunks[tag] = (pos + 8, size)
        pos += 8 + size
        if tag == b"data":
            break
    if b"fmt " not in chunks or b"data" not in chunks:
        raise WemError("missing fmt/data chunk")
    fo, fs = chunks[b"fmt "]
    w.data_off, w.data_size = chunks[b"data"]
    w.data_size = min(w.data_size, len(buf) - w.data_off)
    tag = struct.unpack(e + "H", buf[fo:fo + 2])[0]
    w.codec = tag
    w.channels, w.rate, w.avg = struct.unpack(e + "HII", buf[fo + 2:fo + 12])
    w.fmt_size = fs
    if tag != 0xFFFF:
        raise WemError("not Wwise Vorbis (codec 0x%04X)" % tag)
    if b"vorb" in chunks:
        vo, vs = chunks[b"vorb"]
    elif fs == 0x42:
        vo, vs = fo + 0x18, -1
    else:
        raise WemError("unsupported fmt size 0x%X" % fs)
    if vs in (0x28, 0x2C):
        raise WemError("old Wwise Vorbis header (0x%X) is not supported" % vs)
    w.sample_count = struct.unpack(e + "I", buf[vo:vo + 4])[0]
    if vs in (-1, 0x2A):
        w.no_granule = True
        mod_signal = struct.unpack(e + "I", buf[vo + 4:vo + 8])[0]
        w.mod_packets = mod_signal not in (0x4A, 0x4B, 0x69, 0x70)
        so, fa = struct.unpack(e + "II", buf[vo + 0x10:vo + 0x18])
        bo = vo + 0x28
    else:
        w.no_granule = False
        w.mod_packets = False
        so, fa = struct.unpack(e + "II", buf[vo + 0x18:vo + 0x20])
        bo = vo + 0x30
    w.setup_off, w.first_audio = so, fa
    w.bs0, w.bs1 = buf[bo], buf[bo + 1]
    w.loop = None
    if b"smpl" in chunks:
        so_, ss_ = chunks[b"smpl"]
        if struct.unpack(e + "I", buf[so_ + 0x1C:so_ + 0x20])[0] == 1:
            ls, le = struct.unpack(e + "II", buf[so_ + 0x2C:so_ + 0x34])
            w.loop = (ls, (w.sample_count if le == 0 else le + 1))
    return w


def _packets(buf, w):
    """Yield (payload_start, size) for every packet from the setup packet on."""
    hs = 2 if w.no_granule else 6
    pos = w.data_off + w.setup_off
    end = w.data_off + w.data_size
    while pos + hs <= end:
        size = struct.unpack(w.e + "H", buf[pos:pos + 2])[0]
        yield pos + hs, size
        pos += hs + size


def to_ogg(buf, codebooks="aotuv", trace=None):
    w = parse(buf)
    lib = CodebookLibrary(os.path.join(DATA, CODEBOOKS[codebooks]))
    og = OggWriter()
    # identification
    bw = BitWriter()
    bw.write(1, 8)
    for ch in b"vorbis":
        bw.write(ch, 8)
    bw.write(0, 32)
    bw.write(w.channels, 8)
    bw.write(w.rate, 32)
    bw.write(0, 32)
    bw.write(w.avg * 8, 32)
    bw.write(0, 32)
    bw.write(w.bs0, 4)
    bw.write(w.bs1, 4)
    bw.write(1, 1)
    og.packet(bw.flush(), 0, first=True)
    # comment
    bw = BitWriter()
    bw.write(3, 8)
    for ch in b"vorbis":
        bw.write(ch, 8)
    vendor = b"converted from Audiokinetic Wwise by sasr wem.py (port of ww2ogg)"
    bw.write(len(vendor), 32)
    for ch in vendor:
        bw.write(ch, 8)
    comments = []
    if w.loop:
        comments = [b"LoopStart=%d" % w.loop[0], b"LoopEnd=%d" % w.loop[1]]
    bw.write(len(comments), 32)
    for c in comments:
        bw.write(len(c), 32)
        for ch in c:
            bw.write(ch, 8)
    bw.write(1, 1)
    og.packet(bw.flush(), 0)
    # setup
    pkts = list(_packets(buf, w))
    s_start, s_size = pkts[0]
    br = BitReader(buf[s_start:s_start + s_size])
    bw = BitWriter()
    bw.write(5, 8)
    for ch in b"vorbis":
        bw.write(ch, 8)
    cc1 = br.read(8)
    ccount = cc1 + 1
    bw.write(cc1, 8)
    for _ in range(ccount):
        cid = br.read(10)
        _rebuild_codebook(lib.get(cid), bw)
    bw.write(0, 6)
    bw.write(0, 16)
    fc1 = br.read(6)
    fcount = fc1 + 1
    bw.write(fc1, 6)
    for _ in range(fcount):
        bw.write(1, 16)
        parts = br.read(5)
        bw.write(parts, 5)
        cls = []
        for _ in range(parts):
            c = br.read(4)
            bw.write(c, 4)
            cls.append(c)
        maxc = max(cls) if cls else 0
        dims = {}
        for j in range(maxc + 1):
            d1 = br.read(3)
            bw.write(d1, 3)
            dims[j] = d1 + 1
            sub = br.read(2)
            bw.write(sub, 2)
            if sub:
                mb = br.read(8)
                bw.write(mb, 8)
                if mb >= ccount:
                    raise WemError("invalid floor1 masterbook")
            for _k in range(1 << sub):
                sb = br.read(8)
                bw.write(sb, 8)
                if sb - 1 >= ccount:
                    raise WemError("invalid floor1 subclass book")
        mult = br.read(2)
        bw.write(mult, 2)
        rb = br.read(4)
        bw.write(rb, 4)
        for j in range(parts):
            for _k in range(dims[cls[j]]):
                bw.write(br.read(rb), rb)
    rc1 = br.read(6)
    rcount = rc1 + 1
    bw.write(rc1, 6)
    for _ in range(rcount):
        rtype = br.read(2)
        bw.write(rtype, 16)
        if rtype > 2:
            raise WemError("invalid residue type")
        beg, end_, psz = br.read(24), br.read(24), br.read(24)
        ncl1 = br.read(6)
        cbk = br.read(8)
        bw.write(beg, 24)
        bw.write(end_, 24)
        bw.write(psz, 24)
        bw.write(ncl1, 6)
        bw.write(cbk, 8)
        if cbk >= ccount:
            raise WemError("invalid residue classbook")
        casc = []
        for _j in range(ncl1 + 1):
            hi = 0
            lo = br.read(3)
            bw.write(lo, 3)
            flag = br.read(1)
            bw.write(flag, 1)
            if flag:
                hi = br.read(5)
                bw.write(hi, 5)
            casc.append(hi * 8 + lo)
        for j in range(ncl1 + 1):
            for k in range(8):
                if casc[j] & (1 << k):
                    rbk = br.read(8)
                    bw.write(rbk, 8)
                    if rbk >= ccount:
                        raise WemError("invalid residue book")
    mc1 = br.read(6)
    mcount = mc1 + 1
    bw.write(mc1, 6)
    for _ in range(mcount):
        bw.write(0, 16)
        sf = br.read(1)
        bw.write(sf, 1)
        submaps = 1
        if sf:
            s1 = br.read(4)
            submaps = s1 + 1
            bw.write(s1, 4)
        sp = br.read(1)
        bw.write(sp, 1)
        if sp:
            cs1 = br.read(8)
            bw.write(cs1, 8)
            nb = ilog(w.channels - 1)
            for _j in range(cs1 + 1):
                mag, ang = br.read(nb), br.read(nb)
                bw.write(mag, nb)
                bw.write(ang, nb)
                if ang == mag or mag >= w.channels or ang >= w.channels:
                    raise WemError("invalid coupling")
        res = br.read(2)
        bw.write(res, 2)
        if res:
            raise WemError("mapping reserved field nonzero")
        if submaps > 1:
            for _j in range(w.channels):
                mux = br.read(4)
                bw.write(mux, 4)
                if mux >= submaps:
                    raise WemError("mapping_mux >= submaps")
        for _j in range(submaps):
            bw.write(br.read(8), 8)
            fl = br.read(8)
            bw.write(fl, 8)
            rs = br.read(8)
            bw.write(rs, 8)
            if fl >= fcount or rs >= rcount:
                raise WemError("invalid floor/residue mapping")
    md1 = br.read(6)
    modes = md1 + 1
    bw.write(md1, 6)
    mode_bits = ilog(modes - 1)
    blockflag = []
    for _ in range(modes):
        bf = br.read(1)
        bw.write(bf, 1)
        blockflag.append(bf)
        bw.write(0, 16)
        bw.write(0, 16)
        mp = br.read(8)
        bw.write(mp, 8)
        if mp >= mcount:
            raise WemError("invalid mode mapping")
    bw.write(1, 1)
    og.packet(bw.flush(), 0)
    if (br.pos + 7) // 8 != s_size:
        raise WemError("setup packet not fully consumed (wrong codebook set?)")
    # audio
    audio = pkts[1:]
    blocks = (1 << w.bs0, 1 << w.bs1)
    prev_flag = 0
    samples = 0
    prev_bs = None
    total = len(audio)
    for idx, (st, size) in enumerate(audio):
        data = buf[st:st + size]
        if size == 0:
            continue
        if w.mod_packets:
            r = BitReader(data[:1])
            mode = r.read(mode_bits)
            rem = r.read(8 - mode_bits)
            pw = BitWriter()
            pw.write(0, 1)
            pw.write(mode, mode_bits)
            if blockflag[mode]:
                nxt = 0
                if idx + 1 < total and audio[idx + 1][1] > 0:
                    nm = BitReader(buf[audio[idx + 1][0]:audio[idx + 1][0] + 1]).read(mode_bits)
                    nxt = blockflag[nm]
                pw.write(prev_flag, 1)
                pw.write(nxt, 1)
            prev_flag = blockflag[mode]
            pw.write(rem, 8 - mode_bits)
            for b in data[1:]:
                pw.write(b, 8)
            pdata = pw.flush()
        else:
            pdata = data
            mode = (data[0] >> 1) & ((1 << mode_bits) - 1)
        bs = blocks[blockflag[mode]]
        adv = (prev_bs + bs) // 4 if prev_bs is not None else 0
        if trace is not None:
            trace.append((size + (2 if w.no_granule else 6), adv))
        if prev_bs is not None:
            samples += adv
        prev_bs = bs
        last = idx == total - 1
        g = min(samples, w.sample_count) if last else samples
        og.packet(pdata, g, last=last)
    return bytes(og.out), w


def ogg_to_wav_bytes(ogg, ffmpeg="ffmpeg"):
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "a.ogg"), os.path.join(td, "a.wav")
        open(a, "wb").write(ogg)
        r = subprocess.run([ffmpeg, "-v", "error", "-y", "-i", a, "-c:a", "pcm_s16le", b], capture_output=True)
        if r.returncode != 0 or not os.path.exists(b):
            raise WemError("ffmpeg failed: " + r.stderr.decode("latin-1", "replace")[:300])
        return open(b, "rb").read()


def wem_to_ogg(path, out, codebooks="aotuv"):
    ogg, w = to_ogg(open(path, "rb").read(), codebooks)
    open(out, "wb").write(ogg)
    return w


def wem_to_wav(path, out, codebooks="aotuv", ffmpeg="ffmpeg"):
    ogg, w = to_ogg(open(path, "rb").read(), codebooks)
    open(out, "wb").write(ogg_to_wav_bytes(ogg, ffmpeg))
    return w


# ------------------------------------------------------------------ WAV -> PCM .wem (big-endian, EXPERIMENTAL)
def pcm_wem_bytes(pcm, rate):
    """RIFX/WAVE with plain 16-bit big-endian PCM (Wwise codec 'PCM').  pcm: int16 array (n, ch)."""
    import numpy as np
    pcm = np.asarray(pcm, dtype=">i2")
    if pcm.ndim == 1:
        pcm = pcm[:, None]
    ch = pcm.shape[1]
    raw = pcm.tobytes()
    fmt = struct.pack(">HHIIHH", 1, ch, rate, rate * ch * 2, ch * 2, 16)
    body = b"WAVE" + b"fmt " + struct.pack(">I", len(fmt)) + fmt + b"data" + struct.pack(">I", len(raw)) + raw
    return b"RIFX" + struct.pack(">I", len(body)) + body


def wav_to_wem(wav_path, out, rate=None):
    from . import wavio
    pcm, sr = wavio.read_wav(wav_path)
    if rate and rate != sr:
        pcm = wavio.resample(pcm, sr, rate)
        sr = rate
    data = pcm_wem_bytes(pcm, sr)
    with open(out, "wb") as fh:
        fh.write(data)
    return sr, pcm.shape[1], len(pcm)


def info(buf):
    w = parse(buf)
    return "RIF%s Wwise Vorbis  %d ch  %d Hz  %d samples (%.2f s)  %s packets%s" % (
        "X" if w.e == ">" else "F", w.channels, w.rate, w.sample_count, w.sample_count / float(w.rate),
        "modified" if w.mod_packets else "standard",
        (("  loop %d-%d" % w.loop) if w.loop else "") + (
            "  seek table %d entries" % (w.setup_off // 4) if w.no_granule and w.setup_off else
            ("  NO seek table (the PS3 game files have one - see wem-seektable)" if w.no_granule else "")))


# ------------------------------------------------------------------ RIFF <-> RIFX (PC <-> PS3) byte order
def swap_endian(buf, to):
    """Convert a Wwise Vorbis .wem between little-endian RIFF (PC) and big-endian RIFX (PS3/X360).
    Only the container fields change (chunk headers, fmt/vorb fields, seek table, packet sizes); the Vorbis packet
    payloads are bit streams and are copied untouched.  Handles the single-fmt (0x42) layout this game uses."""
    src = ">" if buf[:4] == b"RIFX" else "<" if buf[:4] == b"RIFF" else None
    if src is None:
        raise WemError("not a RIFF/RIFX file")
    dst = ">" if to == "be" else "<"
    if src == dst:
        return bytes(buf)
    w = parse(buf)
    if w.fmt_size != 0x42:
        raise WemError("only the 0x42-byte Wwise fmt layout is supported (this file has 0x%X)" % w.fmt_size)
    out = bytearray(b"RIFX" if dst == ">" else b"RIFF")
    out += b"\0\0\0\0" + b"WAVE"
    pos = 12
    while pos + 8 <= len(buf):
        tag = bytes(buf[pos:pos + 4])
        size = struct.unpack(src + "I", buf[pos + 4:pos + 8])[0]
        body = bytes(buf[pos + 8:pos + 8 + size])
        if tag == b"fmt ":
            f = struct.unpack(src + "HHIIHHHHI", body[:24])
            nb = struct.pack(dst + "HHIIHHHHI", *f)
            v = struct.unpack(src + "10I", body[24:64])
            nb += struct.pack(dst + "10I", *v) + body[64:]
        elif tag == b"data":
            so = w.setup_off
            nb = bytearray()
            if so % 2:
                raise WemError("odd seek table size")
            nb += struct.pack(dst + "%dH" % (so // 2), *struct.unpack(src + "%dH" % (so // 2), body[:so]))
            p = so
            while p + 2 <= len(body):
                n = struct.unpack(src + "H", body[p:p + 2])[0]
                nb += struct.pack(dst + "H", n) + body[p + 2:p + 2 + n]
                p += 2 + n
            if p != len(body):
                nb += body[p:]
            nb = bytes(nb)
        elif tag in (b"smpl", b"cue "):
            n4 = len(body) // 4
            nb = struct.pack(dst + "%dI" % n4, *struct.unpack(src + "%dI" % n4, body[:4 * n4])) + body[4 * n4:]
        else:
            nb = body
        out += tag + struct.pack(dst + "I", len(nb)) + nb
        if len(nb) & 1:
            out += b"\0"
        pos += 8 + size + (size & 1)
        if tag == b"data":
            break
    out[4:8] = struct.pack(dst + "I", len(out) - 8)
    return bytes(out)


# ------------------------------------------------------------------ seek table
def _vorb_offset(buf, w):
    """Offset of the vorbis header inside the 0x42 byte fmt chunk (the layout the PS3 files use)."""
    pos = 12
    e = w.e
    while pos + 8 <= len(buf):
        tag = buf[pos:pos + 4]
        size = struct.unpack(e + "I", buf[pos + 4:pos + 8])[0]
        if tag == b"fmt ":
            return pos + 8 + 0x18, pos + 8, size
        pos += 8 + size
    raise WemError("no fmt chunk")


def build_seek_table(buf, w=None, granularity=1024):
    """Seek table in the PS3 Wwise layout: one (samples, bytes) u16 pair per seek point.

    A point is emitted at the start of the first packet after which at least `granularity` samples have been decoded
    since the previous point; bytes are counted from the start of the setup packet (reverse engineered; it reproduces
    the table of the original game files exactly)."""
    w = w or parse(buf)
    tr = []
    to_ogg(buf, trace=tr)
    setup_size = w.first_audio - w.setup_off
    pos = setup_size
    gran = 0
    last_g = last_b = 0
    out = bytearray()
    for sz, adv in tr:
        start = pos
        pos += sz
        gran += adv
        if gran - last_g >= granularity:
            out += struct.pack(w.e + "HH", gran - last_g, start - last_b)
            last_g, last_b = gran, start
    return bytes(out)


def add_seek_table(buf, granularity=1024, force=False):
    """Insert (or rebuild with force) the seek table that Wwise on PC leaves out when the seek table setting is off."""
    w = parse(buf)
    if not w.no_granule or b"RIFX" != buf[:4] and b"RIFF" != buf[:4]:
        raise WemError("unsupported file")
    e = w.e
    if w.setup_off and not force:
        raise WemError("this file already has a seek table (use force to rebuild it)")
    if w.setup_off:
        buf = buf[:w.data_off] + buf[w.data_off + w.setup_off:]
        buf = _patch(buf, w, -w.setup_off, e)
        w = parse(buf)
    table = build_seek_table(buf, w, granularity)
    out = buf[:w.data_off] + table + buf[w.data_off:]
    return _patch(out, w, len(table), e, set_setup=len(table))


def _patch(buf, w, delta, e, set_setup=None):
    b = bytearray(buf)
    vo, fo, fs = _vorb_offset(buf, w)
    struct.pack_into(e + "I", b, 4, struct.unpack_from(e + "I", b, 4)[0] + delta)
    struct.pack_into(e + "I", b, w.data_off - 4, w.data_size + delta)
    if set_setup is not None:
        struct.pack_into(e + "I", b, vo + 0x10, set_setup)
    else:
        struct.pack_into(e + "I", b, vo + 0x10, 0)
    struct.pack_into(e + "I", b, vo + 0x14, w.first_audio + delta)
    return bytes(b)
