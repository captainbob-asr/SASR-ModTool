"""High-level operations shared by the GUI and the command line."""
import os
import re
import numpy as np
from PIL import Image

from . import stz, was, wavio


# ---------------------------------------------------------------- strings <-> text file
def escape_text(s):
    return s.replace("\\", "\\\\").replace("\r", "\\r").replace("\n", "\\n").replace("\t", "\\t")


def unescape_text(s):
    out = []
    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\" and i + 1 < len(s):
            n = s[i + 1]
            out.append({"n": "\n", "r": "\r", "t": "\t", "\\": "\\"}.get(n, "\\" + n))
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def dump_strings(text_blocks):
    lines = ["# SASR text export: <hash hex> <TAB> <text>  (\\n = line break). Edit the text, keep the hash."]
    for tb in text_blocks:
        for h, s in zip(tb.hashes, tb.strings):
            lines.append("%08X\t%s" % (h, escape_text(s)))
    return "\n".join(lines) + "\n"


def load_strings(path):
    """Return {hash: text} from a file written by dump_strings."""
    res = {}
    with open(path, "r", encoding="utf-8", errors="surrogateescape", newline="") as f:
        for line in f.read().splitlines():
            if not line or line.startswith("#"):
                continue
            m = re.match(r"^([0-9A-Fa-f]{1,8})\t(.*)$", line)
            if m:
                res[int(m.group(1), 16)] = unescape_text(m.group(2))
    return res


def apply_strings(text_blocks, mapping):
    n = 0
    for tb in text_blocks:
        changed = False
        for i, h in enumerate(tb.hashes):
            if h in mapping and tb.strings[i] != mapping[h]:
                tb.strings[i] = mapping[h]
                n += 1
                changed = True
        if changed:
            tb.rebuild()
    return n


# ---------------------------------------------------------------- STZ helpers
def open_stz_objects(f, encoding="utf-8"):
    """Return (list of (block_index, PtexBlock), list of (block_index, TextBlock))."""
    ptex, text = [], []
    from . import wiiustz
    wiiu = bool(f.slot_raw[5]) and wiiustz.is_wiiu(f)
    for i, b in enumerate(f.blocks):
        try:
            if wiiu and b.tag == "TEXT":
                text.append((i, wiiustz._wiiu_text_class()(b, encoding)))
                continue
            if b.tag == "PTEX":
                if b.data[0xC:0x10] == b"\x44\x33\x22\x11" and f.slot_raw[5]:
                    continue  # PS3 texture table: handled by ps3stz
                ptex.append((i, stz.PtexBlock(b)))
            elif b.tag == "TEXT":
                text.append((i, stz.TextBlock(b, encoding)))
        except Exception:
            continue
    return ptex, text


def texture_to_image(pt, i):
    return Image.fromarray(pt.decode(i), "RGBA")


def tex_filename(n, entry):
    return "%03d_%08X.png" % (n, entry.hash)


def extract_all(f, outdir, encoding="utf-8", log=None):
    from . import ps3stz, wiiustz, x360
    if ps3stz.is_ps3(f):
        n, _ = ps3stz.extract(f, outdir)
        return n
    if wiiustz.is_wiiu(f):
        n, _ = wiiustz.extract(f, outdir, log=log)
        return n
    if x360.is_x360(f):
        n, _ = x360.extract_stz(f, outdir, log=log)
        _dump_x360_extras(f, outdir, encoding)
        return n
    os.makedirs(outdir, exist_ok=True)
    ptex, text = open_stz_objects(f, encoding)
    count = 0
    n = 0
    tdir = os.path.join(outdir, "textures")
    for _, pt in ptex:
        os.makedirs(tdir, exist_ok=True)
        for i, e in enumerate(pt.entries):
            if e.supported:
                texture_to_image(pt, i).save(os.path.join(tdir, tex_filename(n, e)))
                count += 1
            elif log:
                log("skipped texture %d (unsupported format %d)" % (n, e.fmt))
            n += 1
    if text:
        with open(os.path.join(outdir, "strings.txt"), "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
            fh.write(dump_strings([t for _, t in text]))
    bdir = os.path.join(outdir, "blocks")
    os.makedirs(bdir, exist_ok=True)
    for i, b in enumerate(f.blocks):
        with open(os.path.join(bdir, "%02d_%s.bin" % (i, b.tag)), "wb") as fh:
            fh.write(b.data)
        if b.reloc:
            with open(os.path.join(bdir, "%02d_%s.reloc" % (i, b.tag)), "wb") as fh:
                fh.write(b.reloc)
    return count


def _dump_x360_extras(f, outdir, encoding="utf-8"):
    """Strings (if the TEXT block can be read) and the raw blocks, like the other platforms."""
    try:
        _ptex, text = open_stz_objects(f, encoding)
        if text:
            with open(os.path.join(outdir, "strings.txt"), "w", encoding="utf-8", errors="surrogateescape", newline="") as fh:
                fh.write(dump_strings([t for _, t in text]))
    except Exception:
        pass
    bdir = os.path.join(outdir, "blocks")
    os.makedirs(bdir, exist_ok=True)
    for i, b in enumerate(f.blocks):
        with open(os.path.join(bdir, "%02d_%s.bin" % (i, b.tag)), "wb") as fh:
            fh.write(b.data)


def import_texture_dir(f, folder, encoding="utf-8", log=None):
    """Replace textures using PNGs in 'folder' named like '012_ABCDEF01.png' (matched by hash, else index).
    PS3 .stz files use texNNN.png instead."""
    from . import ps3stz, wiiustz, x360
    if x360.is_x360(f):
        return x360.import_atlases(f, folder, log)
    if ps3stz.is_ps3(f):
        return ps3stz.import_textures(f, os.path.join(folder, "textures") if os.path.isdir(os.path.join(folder, "textures")) else folder, log)
    if wiiustz.is_wiiu(f):
        return wiiustz.import_textures(f, os.path.join(folder, "textures") if os.path.isdir(os.path.join(folder, "textures")) else folder, log)
    ptex, _ = open_stz_objects(f, encoding)
    refs = []
    for _, pt in ptex:
        for i, e in enumerate(pt.entries):
            refs.append((pt, i, e))
    by_hash = {}
    for pt, i, e in refs:
        by_hash.setdefault(e.hash, []).append((pt, i))
    done = 0
    touched = set()
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith(".png"):
            continue
        m = re.match(r"^(\d+)_([0-9A-Fa-f]{8})\.png$", name)
        target = None
        if m:
            h = int(m.group(2), 16)
            if h in by_hash:
                target = by_hash[h][0]
            elif int(m.group(1)) < len(refs):
                target = (refs[int(m.group(1))][0], refs[int(m.group(1))][1])
        else:
            m2 = re.search(r"([0-9A-Fa-f]{8})", name)
            if m2 and int(m2.group(1), 16) in by_hash:
                target = by_hash[int(m2.group(1), 16)][0]
        if target is None:
            if log:
                log("no matching texture for %s" % name)
            continue
        pt, i = target
        img = np.array(Image.open(os.path.join(folder, name)).convert("RGBA"))
        e = pt.entries[i]
        if e.supported and img.shape[:2] == (e.h, e.w) and np.array_equal(img, pt.decode(i)):
            continue  # unchanged export: keep the original pixel data untouched
        pt.replace(i, img)
        touched.add(id(pt))
        done += 1
    for pt, _, _ in refs:
        if id(pt) in touched:
            pt.rebuild()
            touched.discard(id(pt))
    if done:
        f.mark_dirty()
    return done


# ---------------------------------------------------------------- audio helpers
def pcm_match_channels(pcm, nch):
    if pcm.shape[1] == nch:
        return pcm
    if nch == 1:
        return np.clip(pcm.astype(np.int32).mean(1, keepdims=True), -32768, 32767).astype(np.int16)
    if pcm.shape[1] == 1:
        return np.repeat(pcm, nch, axis=1)
    if pcm.shape[1] > nch:
        return pcm[:, :nch]
    pad = np.repeat(pcm[:, -1:], nch - pcm.shape[1], axis=1)
    return np.concatenate([pcm, pad], 1)


WAS_DEFAULT_RATE = 24000        # the Wii game's music / sound rate


def wav_to_was(wav_path, template=None, channels=None, rate=None, progress=None, keep_rate=False):
    """Encode a WAV file to a WasFile. 'template' (WasFile) provides header fields, channel count and rate.
    Without an explicit rate (and without keep_rate) the WAV is resampled to 24000 Hz, whatever its own rate is."""
    pcm, sr = wavio.read_wav(wav_path)
    nch = channels or (template.num_channels if template else pcm.shape[1])
    pcm = pcm_match_channels(pcm, nch)
    target = rate or (sr if keep_rate else WAS_DEFAULT_RATE)
    if target != sr:
        pcm = wavio.resample(pcm, sr, target)
    return was.WasFile.from_pcm(pcm, target, template=template, progress=progress)


def collect_wavs(inputs):
    """Expand a list of files/folders into a sorted list of .wav paths."""
    out = []
    for p in inputs:
        if os.path.isdir(p):
            for n in sorted(os.listdir(p)):
                if n.lower().endswith(".wav"):
                    out.append(os.path.join(p, n))
        else:
            out.append(p)
    return out


def _find_template(template_dir, base, ext):
    if not template_dir or not os.path.isdir(template_dir):
        return None
    want = (base + ext).lower()
    for n in os.listdir(template_dir):
        if n.lower() == want:
            return os.path.join(template_dir, n)
    return None


def batch_wav_export(wavs, outdir, fmt="was", template_dir=None, template=None, rate=None,
                     codec=None, lowercase=False, keep_rate=False, progress=None):
    """Convert many WAVs to .was (Wii) or .msa (PS3).

    fmt: 'was', 'msa' or 'both'. Templates are looked up by file name in
    template_dir (e.g. MUSIC_BH_ENDING.wav -> MUSIC_BH_ENDING.was), falling back
    to the single 'template' path when its extension matches the target format.
    Returns (written_paths, errors, notes).
    """
    from . import msa
    os.makedirs(outdir, exist_ok=True)
    fmts = ["was", "msa"] if fmt == "both" else [fmt]
    written, errors, notes = [], [], []
    total = len(wavs) * len(fmts)
    n = 0
    for wav in wavs:
        base = os.path.splitext(os.path.basename(wav))[0]
        for f in fmts:
            n += 1
            if progress:
                progress(n, total, "%s.%s" % (base, f))
            try:
                tpath = _find_template(template_dir, base, "." + f)
                if not tpath and template and (template.lower().endswith("." + f) or fmt != "both"):
                    tpath = template
                name = base.lower() if lowercase else base
                out = os.path.join(outdir, name + "." + f)
                if f == "was":
                    tpl = None
                    if tpath:
                        with open(tpath, "rb") as fh:
                            tpl = was.WasFile.parse(fh.read())
                    r = rate
                    if r is None and tpl is not None and not keep_rate:
                        r = tpl.sample_rate
                    data = wav_to_was(wav, template=tpl, rate=r, keep_rate=keep_rate).build()
                else:
                    tb = None
                    if tpath:
                        with open(tpath, "rb") as fh:
                            tb = fh.read()
                    data = msa.wav_to_msa(wav, template=tb, codec=codec, out_rate=rate)
                with open(out, "wb") as fh:
                    fh.write(data)
                written.append(out)
                if not tpath:
                    notes.append("%s.%s" % (base, f))
            except Exception as ex:
                errors.append("%s.%s: %s" % (base, f, ex))
    return written, errors, notes
