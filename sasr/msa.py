"""PS3 .msa (Sony MSF container, ATRAC3) <-> WAV.

MSF header (big-endian, 0x40 bytes):
  'MSF' + version byte ('\\x02'), codec, channels, data size, sample rate, flags, rest 0xFF.
Codecs: 0 PCM BE, 1 PCM LE, 3 PSX ADPCM, 4/5/6 ATRAC3 at 66 / 105 / 132 kbps
(frame = 192 / 304 / 384 bytes for stereo, split evenly between channels).

Decoding and encoding use two external programs (neither can be reimplemented
quickly): ffmpeg (decoder) and atracdenc (ATRAC3 encoder,
https://github.com/dcherednik/atracdenc).  They are looked up in the folder
given by $SASR_BIN, the tool's own folder, and PATH.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

from . import wavio

MAGIC = b"MSF\x02"
ATRAC3_CODECS = {4: ("66 kbps", 64), 5: ("105 kbps", 102), 6: ("132 kbps", 128)}
# atracdenc picks the first table entry whose bitrate is >= the request (kbit*1024),
# the requests above land exactly on 66150 / 104738 / 132300 bit/s.
FRAME_BYTES = {4: 192, 5: 304, 6: 384}      # stereo frame size
ENC_DELAY = 1162                            # decoder output lags the input by this many samples
DEFAULT_CODEC = 5


class MsaError(Exception):
    pass


def _find(name):
    exe = name + (".exe" if os.name == "nt" else "")
    dirs = []
    if os.environ.get("SASR_BIN"):
        dirs.append(os.environ["SASR_BIN"])
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    dirs += [root, os.path.join(root, "bin"), os.path.dirname(os.path.abspath(sys.argv[0]))]
    for d in dirs:
        p = os.path.join(d, exe)
        if os.path.isfile(p):
            return p
    p = shutil.which(name)
    if p:
        return p
    raise MsaError("%s was not found. Put %s next to sasr_modtool.py (or in a 'bin' folder, or on PATH)." % (name, exe))


class MsaHeader:
    def __init__(self, data):
        if len(data) < 0x40 or data[:4] != MAGIC:
            raise MsaError("not an MSF (.msa) file")
        self.codec, self.channels, self.data_size, self.rate, self.flags = struct.unpack(">5I", data[4:24])
        self.raw = bytes(data[:0x40])

    @property
    def codec_name(self):
        return {0: "PCM BE", 1: "PCM LE", 3: "PSX ADPCM", 4: "ATRAC3 66kbps", 5: "ATRAC3 105kbps",
                6: "ATRAC3 132kbps"}.get(self.codec, "codec %d" % self.codec)

    @property
    def duration(self):
        fb = FRAME_BYTES.get(self.codec)
        if fb and self.channels:
            return self.data_size // (fb * self.channels // 2) * 1024 / float(self.rate)
        return 0.0


def info(data):
    h = MsaHeader(data)
    lines = ["codec      : %d (%s)" % (h.codec, h.codec_name), "channels   : %d" % h.channels,
             "sample rate: %d Hz" % h.rate, "data bytes  : %d" % h.data_size,
             "flags      : 0x%x" % h.flags]
    if h.duration:
        lines.append("duration   : %.2f s" % h.duration)
    return "\n".join(lines)


def _run(cmd):
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = 0x08000000   # CREATE_NO_WINDOW
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
    if r.returncode:
        raise MsaError("%s failed:\n%s" % (os.path.basename(cmd[0]), r.stdout.decode("utf-8", "replace")[-800:]))
    return r.stdout


def _help(exe):
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = 0x08000000
    try:
        r = subprocess.run([exe, "-h"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **kw)
        return r.stdout.decode("utf-8", "replace")
    except OSError:
        return ""


def msa_to_pcm(data):
    """Return (int16 array (n, ch), rate)."""
    MsaHeader(data)
    ff = _find("ffmpeg")
    with tempfile.TemporaryDirectory() as td:
        src, dst = os.path.join(td, "in.msa"), os.path.join(td, "out.wav")
        with open(src, "wb") as f:
            f.write(data)
        _run([ff, "-v", "error", "-y", "-i", src, "-c:a", "pcm_s16le", dst])
        return wavio.read_wav(dst)


def _match_channels(pcm, nch):
    if pcm.shape[1] == nch:
        return pcm
    if nch == 1:
        return np.clip(pcm.astype(np.int32).mean(1, keepdims=True), -32768, 32767).astype(np.int16)
    if pcm.shape[1] == 1:
        return np.repeat(pcm, nch, axis=1)
    return pcm[:, :nch]


def pcm_to_msa(pcm, rate, template=None, codec=None, out_rate=None):
    """Encode int16 (n, ch) to MSF bytes.  'template' = bytes of an original .msa
    (codec, channel count, rate and flags are reused)."""
    pcm = np.asarray(pcm, dtype=np.int16)
    if pcm.ndim == 1:
        pcm = pcm[:, None]
    th = MsaHeader(template) if template else None
    if codec is None:
        codec = th.codec if th and th.codec in ATRAC3_CODECS else DEFAULT_CODEC
    if codec not in ATRAC3_CODECS:
        raise MsaError("only ATRAC3 codecs 4/5/6 can be written (got %d)" % codec)
    nch = th.channels if th else min(pcm.shape[1], 2)
    pcm = _match_channels(pcm, nch)
    target = out_rate or (th.rate if th else (rate if rate in (44100, 48000) else 48000))
    if target != rate:
        pcm = wavio.resample(pcm, rate, target)
    # The encoder's output is polarity-inverted compared to Sony's decoders and delayed by
    # ENC_DELAY samples: compensate so the decoded audio lines up with the input.
    x = -pcm.astype(np.int32)
    x = np.clip(x, -32768, 32767).astype(np.int16)
    x = np.concatenate([x[ENC_DELAY:], np.zeros((ENC_DELAY + 2048, nch), np.int16)], 0)
    enc = _find("atracdenc")
    with tempfile.TemporaryDirectory() as td:
        wav, out = os.path.join(td, "in.wav"), os.path.join(td, "out.at3")
        wavio.write_wav(wav, x, 44100)       # atracdenc only accepts 44.1 kHz; the stream is rate-agnostic
        help_txt = _help(enc)
        cmd = [enc, "-e", "atrac3", "-i", wav, "-o", out]
        if "--container" in help_txt:
            cmd += ["--container", "riff"]    # older builds pick RIFF from the .at3 extension
        if "--bitrate" in help_txt:
            cmd += ["--bitrate", str(ATRAC3_CODECS[codec][1])]
        elif codec != 6:
            raise MsaError("This atracdenc build has no --bitrate option, so it can only make 132 kbps (codec 6) "
                           "files. Use a newer atracdenc build (the original is 105 kbps / codec 5), "
                           "or pass --codec 6.")
        _run(cmd)
        with open(out, "rb") as f:
            r = f.read()
    i = r.find(b"data")
    if i < 0:
        raise MsaError("encoder produced no data chunk")
    n = struct.unpack("<I", r[i + 4:i + 8])[0]
    body = r[i + 8:i + 8 + n]
    fb = FRAME_BYTES[codec] * nch // 2
    need = -(-pcm.shape[0] // 1024) * fb       # frames covering the (delay-compensated) input
    body = body[:min(len(body), need) // fb * fb]
    if th:
        hdr = bytearray(th.raw)
    else:
        hdr = bytearray(b"\xff" * 0x40)
        hdr[0:4] = MAGIC
        struct.pack_into(">5I", hdr, 4, codec, nch, 0, target, 0)
    struct.pack_into(">I", hdr, 4, codec)
    struct.pack_into(">I", hdr, 8, nch)
    struct.pack_into(">I", hdr, 0x0c, len(body))
    struct.pack_into(">I", hdr, 0x10, target)
    return bytes(hdr) + body


def wav_to_msa(wav_path, template=None, codec=None, out_rate=None):
    pcm, sr = wavio.read_wav(wav_path)
    return pcm_to_msa(pcm, sr, template=template, codec=codec, out_rate=out_rate)
