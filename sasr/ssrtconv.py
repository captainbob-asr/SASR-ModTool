"""Convert a big-endian SSRT data file (Xbox 360 / PS3 / Wii, e.g. MissionParams.dat) to the little-endian PC layout.

The file keeps its byte layout (sheet headers, row tables, rows, then the string pool in between and at the end); every 32-bit word of
the structured parts is byte-swapped and the string pool is copied as it is.  Rows may differ between the platforms: with a PC reference
file of the same sheets, fields that only the PC rows have (e.g. MissionParams.TournamentParams 0x244EC398) are added to every row, filled
with the reference's value (a string value is looked up in the string pool, or appended to it).  Offsets are remapped for the
bytes that this inserts.
"""
import collections
import struct

from . import ssrt

T_STRING = 0xB7459825
ROW_HEAD = 0x48
FIELD = 12


class SsrtConvError(Exception):
    pass


def _cstr(raw, o):
    return bytes(raw[o:o + 200].split(b"\0", 1)[0])


def convert(proto, reference=None, log=print):
    proto = bytes(proto)
    src = ssrt.Ssrt(proto)
    if src.e != ">":
        raise SsrtConvError("the input is not a big-endian SSRT file")
    ref = ssrt.Ssrt(bytes(reference)) if reference is not None else None
    if ref is not None and ref.e != "<":
        raise SsrtConvError("the reference is not a little-endian (PC) SSRT file")

    # ---- which fields to add, per sheet hash: (name_hash, type_hash, {row hash: value}, default)
    extras = {}
    if ref is not None:
        rsheets = {s.hash: s for s in ref.sheets}
        for sh in src.sheets:
            rs = rsheets.get(sh.hash)
            if rs is None or not rs.rows or not sh.rows:
                continue
            have = {f.name_hash for f in sh.rows[0].fields}
            lst = []
            for f in rs.rows[0].fields:
                if f.name_hash in have:
                    continue
                vals = {}
                for r in rs.rows:
                    g = r.get(f.name_hash)
                    if g is not None:
                        vals[r.hash] = _cstr(ref.data, g.value) if g.type_hash == T_STRING else g.value
                default = collections.Counter(vals.values()).most_common(1)[0][0] if vals else (b"" if f.type_hash == T_STRING else 0)
                lst.append((f.name_hash, f.type_hash, vals, default))
                log("sheet %s: adding field 0x%08X (%d value(s), default %r)" % (sh.name, f.name_hash, len(vals), default))
            if lst:
                extras[sh.hash] = lst
    # ---- pieces of the structured parts, in file order
    pieces = [("file", 0, 8 + 4 * len(src.sheets))]
    for si, sh in enumerate(src.sheets):
        so = struct.unpack(">I", proto[8 + 4 * si:12 + 4 * si])[0]
        pieces.append(("sheet", so, 0x48 + 4 * len(sh.rows), si))
        for r in sh.rows:
            pieces.append(("row", r.pos, ROW_HEAD + FIELD * len(r.fields), si, r))
    pieces.sort(key=lambda p: p[1])
    for a, b in zip(pieces, pieces[1:]):
        if a[1] + a[2] > b[1]:
            raise SsrtConvError("overlapping structures at 0x%X" % b[1])
    # ---- new layout: gaps are raw bytes; rows of extended sheets grow
    def grow(p):
        return FIELD * len(extras.get(src.sheets[p[3]].hash, [])) if p[0] == "row" else 0
    segs = []                                   # (old_start, old_end, new_start)
    new = 0
    pos = 0
    out_plan = []
    for p in pieces:
        if p[1] > pos:
            out_plan.append(("raw", pos, p[1]))
            segs.append((pos, p[1], new)); new += p[1] - pos
        size = p[2] + grow(p)
        out_plan.append(("piece", p))
        segs.append((p[1], p[1] + p[2], new)); new += size
        pos = p[1] + p[2]
    # string pool tail (kept raw); strings we have to append go before the end marker
    end = len(proto)
    marker = proto[-4:] == b"\xde\xad\xbe\xef"
    tail_end = end - 4 if marker else end
    if tail_end > pos:
        out_plan.append(("raw", pos, tail_end))
        segs.append((pos, tail_end, new)); new += tail_end - pos
        pos = tail_end
    pool = {}
    for sh in src.sheets:
        for r in sh.rows:
            for f in r.fields:
                if f.type_hash == T_STRING and f.value not in pool.values():
                    pool.setdefault(_cstr(proto, f.value), f.value)
    appended = bytearray()
    new_strings = {}

    def remap(o):
        for a, b, n in segs:
            if a <= o < b:
                return n + (o - a)
        if o == end:
            return new
        raise SsrtConvError("offset 0x%X is outside the known regions" % o)

    def string_ptr(s):
        if s in pool:
            return remap(pool[s])
        if s not in new_strings:
            new_strings[s] = new + len(appended)
            appended.extend(s + b"\0")
            appended.extend(b"\0" * ((-len(appended)) % 4))
        return new_strings[s]
    out = bytearray()
    W = lambda *v: out.extend(struct.pack("<%dI" % len(v), *[x & 0xFFFFFFFF for x in v]))
    for item in out_plan:
        if item[0] == "raw":
            out.extend(proto[item[1]:item[2]])
            continue
        p = item[1]
        if p[0] == "file":
            W(*struct.unpack(">%dI" % (p[2] // 4), proto[:p[2]]))
            out[0:4] = proto[0:4]                       # magic stays 'SSRT'
            for si in range(len(src.sheets)):
                struct.pack_into("<I", out, 8 + 4 * si, remap(struct.unpack(">I", proto[8 + 4 * si:12 + 4 * si])[0]))
        elif p[0] == "sheet":
            sh = src.sheets[p[3]]
            o = p[1]
            W(sh.hash)
            out.extend(proto[o + 4:o + 0x44])
            W(len(sh.rows), *[remap(r.pos) for r in sh.rows])
        else:
            r = p[4]
            ex = extras.get(src.sheets[p[3]].hash, [])
            fields = [(f.name_hash, f.type_hash, f.value) for f in r.fields]
            for nh, th, vals, default in ex:
                v = vals.get(r.hash, default)
                fields.append((nh, th, string_ptr(v) if th == T_STRING else v))
            fields.sort(key=lambda t: t[0])
            W(len(fields), r.hash)
            out.extend(proto[r.pos + 8:r.pos + 0x48])
            have = {f.name_hash: f for f in r.fields}
            for nh, th, v in fields:
                if nh in have and have[nh].type_hash == th and v == have[nh].value:
                    v = remap(v) if th == T_STRING else v
                W(nh, th, v)
    assert len(out) == new, (len(out), new)
    out.extend(appended)
    if marker:
        out.extend(struct.pack("<I", 0xDEADBEEF))
    return bytes(out)
