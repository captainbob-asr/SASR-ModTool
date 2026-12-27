"""Wwise audio packs (.pck, magic 'AKPK') as used by the PS3 Sonic & SEGA All-Stars Racing releases
(soundbanks.pck, streamsENG.pck, streamsMulti.pck ...).

Layout (this game: big-endian):
  'AKPK', u32 header_size (not counting the first 8 bytes), u32 version (1),
  u32 folders_size, u32 banks_size, u32 sounds_size, u32 externals_size
  folders : u32 count, count x (u32 name_offset, u32 folder_id), then the names (ASCII or UTF-16)
  banks   : u32 count, count x 20 bytes (id, block_size, size, start_block, folder_id)  -> .bnk soundbanks
  sounds  : same table                                                                  -> streamed .wem files
  externals: u32 count, count x 24 bytes (u64 id, block_size, size, start_block, folder_id)
Data offset = start_block * block_size.  Everything is streamed from disk, so 1+ GB packs are fine.
"""
import json
import os
import re
import struct

COPY = 1 << 20


class AkpkError(Exception):
    pass


def _endian(head):
    if head[:4] != b"AKPK":
        raise AkpkError("not an AKPK (.pck) file")
    hs_be = struct.unpack(">I", head[4:8])[0]
    hs_le = struct.unpack("<I", head[4:8])[0]
    return ">" if hs_be < 0x1000000 and (hs_be <= hs_le or hs_le > 0x1000000) else "<"


def _read_names(sec, e, count):
    names = {}
    for i in range(count):
        no, fid = struct.unpack(e + "II", sec[4 + 8 * i:12 + 8 * i])
        raw = sec[no:]
        if raw[:2] != b"" and len(raw) >= 4 and raw[1:2] == b"\0" and raw[0:1] != b"\0":      # UTF-16LE
            end = 0
            while end + 1 < len(raw) and raw[end:end + 2] != b"\0\0":
                end += 2
            nm = raw[:end].decode("utf-16-le", "replace")
        elif len(raw) >= 4 and raw[0:1] == b"\0" and raw[1:2] != b"\0":                       # UTF-16BE
            end = 0
            while end + 1 < len(raw) and raw[end:end + 2] != b"\0\0":
                end += 2
            nm = raw[:end].decode("utf-16-be", "replace")
        else:
            nm = raw.split(b"\0")[0].decode("latin-1")
        names[fid] = nm
    return names


class Entry:
    __slots__ = ("kind", "id", "block", "size", "start", "folder", "offset")

    @property
    def end(self):
        return self.offset + self.size


def parse(path):
    """Return (endian, header_bytes, folders{id: name}, [Entry...]) reading only the header."""
    with open(path, "rb") as f:
        head = f.read(0x1C)
        e = _endian(head)
        hsize, ver, fs, bs, ss, xs = struct.unpack(e + "IIIIII", head[4:28])
        if hsize > 0x4000000 or fs + bs + ss + xs + 0x18 > hsize + 0x20:
            raise AkpkError("implausible header (size %d)" % hsize)
        f.seek(0)
        hdr = f.read(hsize + 8)
    if len(hdr) < hsize + 8:
        raise AkpkError("file is shorter than its header")
    pos = 0x1C
    secs = {}
    for name, size in (("folders", fs), ("banks", bs), ("sounds", ss), ("externals", xs)):
        secs[name] = hdr[pos:pos + size]
        pos += size
    fcount = struct.unpack(e + "I", secs["folders"][:4])[0] if fs >= 4 else 0
    folders = _read_names(secs["folders"], e, fcount) if fcount else {}
    ents = []
    for kind in ("banks", "sounds", "externals"):
        sec = secs[kind]
        if len(sec) < 4:
            continue
        n = struct.unpack(e + "I", sec[:4])[0]
        esz = 24 if kind == "externals" else 20
        if 4 + n * esz > len(sec):
            raise AkpkError("%s table is truncated" % kind)
        for i in range(n):
            o = 4 + i * esz
            x = Entry()
            x.kind = kind
            if kind == "externals":
                x.id, x.block, x.size, x.start, x.folder = struct.unpack(e + "QIIII", sec[o:o + esz])
            else:
                x.id, x.block, x.size, x.start, x.folder = struct.unpack(e + "IIIII", sec[o:o + esz])
            x.offset = x.start * x.block
            ents.append(x)
    return e, hdr, folders, ents


def _ext(b):
    if b[:4] == b"BKHD":
        return ".bnk"
    if b[:4] in (b"RIFF", b"RIFX"):
        return ".wem"
    return ".bin"


def _bank_name(b):
    """Name from the bank's STID chunk, when it has one (big-endian or little-endian banks)."""
    if b[:4] != b"BKHD":
        return ""
    for e in (">", "<"):
        pos = 0
        while pos + 8 <= len(b):
            tag = b[pos:pos + 4]
            size = struct.unpack(e + "I", b[pos + 4:pos + 8])[0]
            if tag == b"STID" and size >= 13:
                body = b[pos + 8:pos + 8 + size]
                n = struct.unpack(e + "I", body[4:8])[0]
                if n >= 1 and len(body) > 13:
                    ln = body[12]
                    return re.sub(r"[^A-Za-z0-9_.-]", "_", body[13:13 + ln].decode("latin-1"))
                return ""
            if size > len(b):
                break
            pos += 8 + size
    return ""


def info(path):
    e, hdr, folders, ents = parse(path)
    fsz = os.path.getsize(path)
    lines = ["AKPK  %s-endian  header %d bytes  file %d bytes" % ("big" if e == ">" else "little", len(hdr), fsz)]
    for fid, nm in sorted(folders.items()):
        lines.append("folder %d: %s" % (fid, nm))
    for kind in ("banks", "sounds", "externals"):
        k = [x for x in ents if x.kind == kind]
        if k:
            lines.append("%s: %d entries, %d bytes" % (kind, len(k), sum(x.size for x in k)))
    bad = [x for x in ents if x.end > fsz]
    if bad:
        lines.append("WARNING: %d entries run past the end of the file (truncated copy?)" % len(bad))
    return "\n".join(lines)


def unpack(path, outdir, log=None, name_banks=True):
    e, hdr, folders, ents = parse(path)
    fsz = os.path.getsize(path)
    os.makedirs(outdir, exist_ok=True)
    manifest = {"endian": e, "folders": {str(k): v for k, v in folders.items()},
                "header_size": len(hdr), "entries": []}
    done = skipped = 0
    with open(path, "rb") as f:
        for x in ents:
            if x.end > fsz:
                skipped += 1
                continue
            sub = folders.get(x.folder, "") or ""
            sub = re.sub(r"[^A-Za-z0-9_ ().-]", "_", sub)
            d = os.path.join(outdir, x.kind, sub) if sub else os.path.join(outdir, x.kind)
            os.makedirs(d, exist_ok=True)
            f.seek(x.offset)
            first = f.read(min(x.size, 1 << 16)) if x.size else b""
            nm = _bank_name(first) if (name_banks and x.kind == "banks") else ""
            fname = ("%d" % x.id) + ("_" + nm if nm else "") + _ext(first)
            with open(os.path.join(d, fname), "wb") as out:
                out.write(first)
                left = x.size - len(first)
                while left > 0:
                    chunk = f.read(min(COPY, left))
                    if not chunk:
                        raise AkpkError("unexpected end of file")
                    out.write(chunk)
                    left -= len(chunk)
            manifest["entries"].append({"kind": x.kind, "id": x.id, "folder": x.folder, "block": x.block,
                                        "file": os.path.relpath(os.path.join(d, fname), outdir).replace("\\", "/")})
            done += 1
            if log and done % 200 == 0:
                log("%d / %d" % (done, len(ents)))
    with open(os.path.join(outdir, "akpk.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)
    if skipped and log:
        log("skipped %d entries beyond the end of the file" % skipped)
    return done


def _align(v, a):
    return (v + a - 1) // a * a


def pack(folder, out_path, log=None):
    """Rebuild a .pck from a folder made by unpack() (keeps order, ids, folders and block sizes)."""
    with open(os.path.join(folder, "akpk.json")) as fh:
        m = json.load(fh)
    e = m["endian"]
    folders = {int(k): v for k, v in m["folders"].items()}
    ents = m["entries"]
    # folder section
    names_blob = b""
    rows = []
    base = 4 + 8 * len(folders)
    for fid in sorted(folders):
        nm = folders[fid]
        rows.append((base + len(names_blob), fid))
        names_blob += nm.encode("latin-1") + b"\0"
    fsec = struct.pack(e + "I", len(folders)) + b"".join(struct.pack(e + "II", a, b) for a, b in rows) + names_blob
    fsec += b"\0" * (_align(len(fsec), 4) - len(fsec))
    # tables (sizes known up front; offsets assigned below)
    by_kind = {k: [x for x in ents if x["kind"] == k] for k in ("banks", "sounds", "externals")}

    def tsize(k):
        esz = 24 if k == "externals" else 20
        return 4 + esz * len(by_kind[k]) if by_kind[k] or k != "externals" else 4

    hsize = 0x14 + len(fsec) + sum(tsize(k) for k in by_kind)
    pos = hsize + 8
    sizes = {}
    for x in ents:
        p = os.path.join(folder, x["file"])
        x["_size"] = os.path.getsize(p)
    layout = []
    for kind in ("banks", "sounds", "externals"):
        for x in by_kind[kind]:
            blk = x["block"]
            pos = _align(pos, blk)
            layout.append((x, pos))
            pos += x["_size"]
    off = {id(x): p for x, p in layout}
    secs = []
    for kind in ("banks", "sounds", "externals"):
        lst = by_kind[kind]
        body = struct.pack(e + "I", len(lst))
        for x in lst:
            if kind == "externals":
                body += struct.pack(e + "QIIII", x["id"], x["block"], x["_size"], off[id(x)] // x["block"], x["folder"])
            else:
                body += struct.pack(e + "IIIII", x["id"], x["block"], x["_size"], off[id(x)] // x["block"], x["folder"])
        secs.append(body)
    head = b"AKPK" + struct.pack(e + "IIIIII", hsize, 1, len(fsec), len(secs[0]), len(secs[1]), len(secs[2]))
    head += fsec + b"".join(secs)
    with open(out_path, "wb") as out:
        out.write(head)
        for x, p in layout:
            if out.tell() < p:
                out.write(b"\0" * (p - out.tell()))
            with open(os.path.join(folder, x["file"]), "rb") as src:
                while True:
                    c = src.read(COPY)
                    if not c:
                        break
                    out.write(c)
    return len(ents)
