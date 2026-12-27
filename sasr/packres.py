"""Android/mobile Sonic & SEGA All-Stars Racing 'packres.png' (really a resource pack, not an image).

Layout (little endian):
    u32 unknown (kept as is), u16 0, u16 file count
    per file: name (NUL-terminated), u32 size | 0x80000000, u32 size
    then the files back to back, in table order, no padding (the sizes add up to the file size minus the header).
"""
import os
import struct

CHUNK = 4 * 1024 * 1024


class PackError(Exception):
    pass


def read_table(fh):
    fh.seek(0)
    head = fh.read(8)
    if len(head) < 8:
        raise PackError("file too small")
    magic, zero, count = struct.unpack("<IHH", head)
    if not 0 < count < 20000:
        raise PackError("not a packres file (file count %d)" % count)
    buf = fh.read(count * 160 + 4096)
    ents, o = [], 0
    for _ in range(count):
        e = buf.find(b"\0", o)
        if e < 0 or e - o > 255 or e + 9 > len(buf):
            raise PackError("table is damaged")
        name = buf[o:e].decode("latin1")
        a, b = struct.unpack_from("<II", buf, e + 1)
        if (a & 0x7FFFFFFF) != b:
            raise PackError("entry %r: the two size fields differ (%#x / %#x); compressed entries are not supported" % (name, a, b))
        ents.append([name, b, 0])
        o = e + 9
    pos = 8 + o
    for ent in ents:
        ent[2] = pos
        pos += ent[1]
    return [tuple(x) for x in ents], pos


def info(path):
    with open(path, "rb") as fh:
        ents, end = read_table(fh)
    size = os.path.getsize(path)
    lines = ["%d files; data ends at %d, file size %d%s" % (len(ents), end, size, "" if end <= size else "  (FILE IS TRUNCATED)")]
    lines += ["%12d  %12d  %s" % (off, sz, n) for n, sz, off in ents]
    return lines


def extract(path, outdir, only=None, log=print):
    """only: list of substrings; only entries whose name contains one of them are written."""
    n = 0
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        ents, _ = read_table(fh)
        for name, sz, off in ents:
            if only and not any(s.lower() in name.lower() for s in only):
                continue
            if off + sz > size:
                log("skipped (file cut short): %s" % name)
                continue
            parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".", "..")]
            dest = os.path.join(outdir, *parts)
            os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
            fh.seek(off)
            left = sz
            with open(dest, "wb") as out:
                while left:
                    b = fh.read(min(CHUNK, left))
                    if not b:
                        break
                    out.write(b)
                    left -= len(b)
            n += 1
            log("%s (%d bytes)" % (name, sz))
    return n


def extract_exact(path, outdir, name):
    """Extract the one entry called exactly 'name'; returns 1 or 0."""
    n = 0
    with open(path, "rb") as fh:
        ents, _ = read_table(fh)
    for nm, sz, off in ents:
        if nm == name:
            n = _one(path, outdir, nm, sz, off)
    return n


def _one(path, outdir, name, sz, off):
    if off + sz > os.path.getsize(path):
        return 0
    parts = [p for p in name.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    dest = os.path.join(outdir, *parts)
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    with open(path, "rb") as fh, open(dest, "wb") as out:
        fh.seek(off)
        left = sz
        while left:
            b = fh.read(min(CHUNK, left))
            if not b:
                break
            out.write(b)
            left -= len(b)
    return 1


def _folder_files(folder):
    out = {}
    for root, _, files in os.walk(folder):
        for f in files:
            full = os.path.join(root, f)
            out[os.path.relpath(full, folder).replace(os.sep, "/")] = full
    return out


def pack(folder, out_path, original=None, log=print):
    """Build a packres from the files in `folder` (paths as extract() wrote them).
    original: the packres they came from. Its entry order and header word are kept, files missing from the folder are copied
    from it unchanged and files only in the folder are appended; without it the files are sorted by name.
    Returns (entries, bytes written)."""
    files = _folder_files(folder)
    lower = {k.lower(): k for k in files}
    plan = []            # (name, source path, offset in source or None, size)
    magic = 0
    src_fh = None
    try:
        used = set()
        if original:
            src_fh = open(original, "rb")
            ents, _ = read_table(src_fh)
            src_fh.seek(0)
            magic = struct.unpack("<I", src_fh.read(4))[0]
            osize = os.path.getsize(original)
            for name, sz, off in ents:
                k = name.replace("\\", "/")
                key = k if k in files else lower.get(k.lower())
                if key is not None:
                    used.add(key)
                    plan.append((name, files[key], None, os.path.getsize(files[key])))
                else:
                    if off + sz > osize:
                        raise PackError("%s is missing from the folder and the original is cut short" % name)
                    plan.append((name, original, off, sz))
        for k in sorted(files, key=str.lower):
            if k not in used:
                plan.append((k, files[k], None, os.path.getsize(files[k])))
        if not 0 < len(plan) < 65536:
            raise PackError("nothing to pack" if not plan else "too many files (%d)" % len(plan))
        for name, _, _, sz in plan:
            if sz >= 0x80000000:
                raise PackError("%s is too big (%d bytes)" % (name, sz))
        head = bytearray(struct.pack("<IHH", magic, 0, len(plan)))
        for name, _, _, sz in plan:
            head += name.encode("latin1") + b"\0" + struct.pack("<II", sz | 0x80000000, sz)
        total = len(head)
        with open(out_path, "wb") as out:
            out.write(head)
            for name, path, off, sz in plan:
                with open(path, "rb") as fh:
                    if off:
                        fh.seek(off)
                    left = sz
                    while left:
                        b = fh.read(min(CHUNK, left))
                        if not b:
                            raise PackError("%s ended early" % name)
                        out.write(b)
                        left -= len(b)
                total += sz
        replaced = sum(1 for p in plan if p[2] is None)
        log("%d files (%d from the folder, %d kept from the original), %d bytes" % (len(plan), replaced, len(plan) - replaced, total))
        return len(plan), total
    finally:
        if src_fh:
            src_fh.close()
