"""Copy a whole forest (e.g. the light rig `vehiclelights.Forest`) from one Wii track/model .sif into another.

The FORE chunk starts with a forest library: u32 count, then 16 byte entries [hash, name ptr, data offset, gpu offset]; the forests'
data follows, the library's name strings sit at the very end.  Everything inside a forest is addressed relative to the forest's own
start, so a forest without geometry (lights, empty trees) can be moved as one block.  Only the two pointer slots of each entry
(name, data offset) are listed in the FORE's relocation chunk.
"""
import struct

from . import sif as sifmod
from . import sifwiiimport as I


def _chain(sif):
    o, res = 0, []
    while o + 16 <= len(sif):
        tag = sif[o:o + 4]
        size, size2, mk = struct.unpack_from(">III", sif, o + 4)
        if mk != 0x44332211 or size < 16:
            break
        res.append((tag, o, size, size2))
        o += size
    return res


def _forests(D):
    n = struct.unpack_from(">I", D, 0)[0]
    ents = []
    for i in range(n):
        h, nm, doff, goff = struct.unpack_from(">IIII", D, 4 + 16 * i)
        name = D[nm:D.index(b"\0", nm)].decode("latin-1")
        ents.append(dict(hash=h, name_ptr=nm, doff=doff, goff=goff, name=name))
    bounds = sorted({e["doff"] for e in ents} | {e["name_ptr"] for e in ents} | {len(D)})
    for e in ents:
        e["end"] = next(b for b in bounds if b > e["doff"])
    return ents


def copy_forests(sif_buf, donor_buf, names, log=print, replace=False):
    """Return a new .sif with the named forests of donor_buf appended to sif_buf's forest library."""
    sif_buf, donor_buf = bytes(sif_buf), bytes(donor_buf)
    ch = _chain(sif_buf)
    fi = next(i for i, c in enumerate(ch) if c[0] == b"FORE")
    ri = fi + 1
    if ri >= len(ch) or ch[ri][0] != b"RELO" or sif_buf[ch[ri][1] + 16:ch[ri][1] + 20] != b"FORE":
        raise ValueError("the FORE chunk has no relocation chunk after it")
    _t, fo, fsize, fsize2 = ch[fi]
    D = bytearray(sif_buf[fo + 16:fo + fsize])
    dch = _chain(donor_buf)
    dfo = next(c for c in dch if c[0] == b"FORE")
    DD = donor_buf[dfo[1] + 16:dfo[1] + dfo[2]]
    have = {e["name"] for e in _forests(bytes(D))}
    todo, repl = [], []
    for e in _forests(DD):
        if e["name"] in names:
            if e["name"] in have:
                if replace:
                    repl.append(e)
                else:
                    log("%s: already present, skipped (use --replace to overwrite it)" % e["name"])
            else:
                todo.append(e)
    missing = set(names) - {e["name"] for e in _forests(DD)}
    if missing:
        raise ValueError("the donor has no forest named %s (it has: %s)" % (", ".join(sorted(missing)), ", ".join(e["name"] for e in _forests(DD))))
    if not todo and not repl:
        return sif_buf
    ents = _forests(bytes(D))
    for e in repl:                                      # the entry keeps its slot and name; it points at the donor's data, appended
        mine = next(x for x in ents if x["name"] == e["name"])
        while len(D) % 0x20:
            D.append(0)
        doff = len(D)
        D += DD[e["doff"]:e["end"]]
        ent = next(4 + 16 * i for i, x in enumerate(ents) if x["name"] == e["name"])
        struct.pack_into(">I", D, ent + 8, doff)
        log("replaced forest %s (%d -> %d bytes)" % (e["name"], mine["end"] - mine["doff"], e["end"] - e["doff"]))
    if not todo:
        todo = []
    n = len(ents)
    first_data = min(e["doff"] for e in ents)
    need = 4 + 16 * (n + len(todo))
    if need > first_data:                               # library full: open a gap behind it (a multiple of 0x20 keeps the alignment)
        delta = (need - first_data + 0x1F) // 0x20 * 0x20
        D[first_data:first_data] = b"\0" * delta
        for i in range(n):
            e = ents[i]
            struct.pack_into(">I", D, 4 + 16 * i + 4, e["name_ptr"] + delta)
            struct.pack_into(">I", D, 4 + 16 * i + 8, e["doff"] + delta)
            e["name_ptr"] += delta
            e["doff"] += delta
            e["end"] += delta
        first_data += delta
        log("forest library had no free slot: made room (%d bytes)" % delta)
    new_slots = []
    for k, e in enumerate(todo):
        while len(D) % 0x20:
            D.append(0)
        doff = len(D)
        D += DD[e["doff"]:e["end"]]
        while len(D) % 4:
            D.append(0)
        nm = len(D)
        D += e["name"].encode("latin-1") + b"\0"
        ent = 4 + 16 * (n + k)
        struct.pack_into(">IIII", D, ent, e["hash"], nm, doff, e["goff"])
        new_slots += [ent + 4, ent + 8]
        log("added forest %s (%d bytes)" % (e["name"], e["end"] - e["doff"]))
    struct.pack_into(">I", D, 0, n + len(todo))
    # FORE chunk
    while len(D) % 4:
        D.append(0)
    size = (16 + len(D) + 0x7F) // 0x80 * 0x80
    D += b"\0" * (size - 16 - len(D))
    new_fore = b"FORE" + struct.pack(">III", size, fsize2 + (len(D) - (fsize - 16)), 0x44332211) + bytes(D)
    # relocation chunk: (0x10000, offset) pairs after the tag
    _t, ro, rsize, rsize2 = ch[ri]
    R = bytearray(sif_buf[ro:ro + rsize])
    pairs = []
    p = 20
    while p + 8 <= len(R) and struct.unpack_from(">I", R, p)[0] == 0x10000:
        pairs.append(struct.unpack_from(">I", R, p + 4)[0])
        p += 8
    pairs += new_slots
    if 20 + 8 * len(pairs) > rsize:
        raise ValueError("relocation chunk is full")
    for i, off in enumerate(pairs):
        struct.pack_into(">II", R, 20 + 8 * i, 0x10000, off)
    struct.pack_into(">I", R, 8, 0xC + 8 * len(pairs))
    out = sif_buf[:fo] + new_fore + bytes(R) + sif_buf[ro + rsize:]
    return out


def run(sif_path, donor_sif, out_sif, names, log=print, replace=False):
    out = copy_forests(open(sif_path, "rb").read(), open(donor_sif, "rb").read(), names, log, replace)
    open(out_sif, "wb").write(out)
    return out


def remove_forests(sif_buf, names, log=print):
    """Return a new .sif without the named forests (e.g. cameras.Forest: the game then uses its default camera).  The library entries behind
    them move up; their data stays in the file as unused space."""
    sif_buf = bytes(sif_buf)
    ch = _chain(sif_buf)
    fi = next(i for i, c in enumerate(ch) if c[0] == b"FORE")
    ri = fi + 1
    if ri >= len(ch) or ch[ri][0] != b"RELO":
        raise ValueError("the FORE chunk has no relocation chunk after it")
    _t, fo, fsize, fsize2 = ch[fi]
    D = bytearray(sif_buf[fo + 16:fo + fsize])
    ents = _forests(bytes(D))
    keep = [i for i, e in enumerate(ents) if e["name"] not in names]
    gone = [e["name"] for e in ents if e["name"] in names]
    if not gone:
        log("none of those forests is in the file")
        return sif_buf
    raw = [bytes(D[4 + 16 * i:4 + 16 * i + 16]) for i in range(len(ents))]
    for k, i in enumerate(keep):
        D[4 + 16 * k:4 + 16 * k + 16] = raw[i]
    n = len(ents)
    D[4 + 16 * len(keep):4 + 16 * n] = b"\0" * (16 * (n - len(keep)))
    struct.pack_into(">I", D, 0, len(keep))
    drop = set()
    for k in range(len(keep), n):
        drop |= {4 + 16 * k + 4, 4 + 16 * k + 8}
    _t, ro, rsize, rsize2 = ch[ri]
    R = bytearray(sif_buf[ro:ro + rsize])
    pairs, p = [], 20
    while p + 8 <= len(R) and struct.unpack_from(">I", R, p)[0] == 0x10000:
        pairs.append(struct.unpack_from(">I", R, p + 4)[0])
        p += 8
    # after the shift only the first len(keep) entries are live: their slots must stay listed, the vacated ones go
    pairs = [o for o in pairs if o not in drop]
    R[20:20 + 8 * (len(pairs) + len(drop))] = b"\0" * (8 * (len(pairs) + len(drop)))
    for i, off in enumerate(pairs):
        struct.pack_into(">II", R, 20 + 8 * i, 0x10000, off)
    struct.pack_into(">I", R, 8, 0xC + 8 * len(pairs))
    new_fore = sif_buf[fo:fo + 16] + bytes(D)
    log("removed forest(s): %s" % ", ".join(gone))
    return sif_buf[:fo] + new_fore + bytes(R) + sif_buf[ro + rsize:]
