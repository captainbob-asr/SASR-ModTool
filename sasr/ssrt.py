"""Sumo 'SSRT' data sheets (Shopping.dat, RacerParams.dat, ...): big-endian tables of rows of (field hash, type hash, value).

Layout:  'SSRT', u32 sheet count, u32 sheet offsets[count], then per sheet (hash, 64-byte name, u32 row count, u32 row offsets[count])
and rows:  u32 field count, u32 row hash, 64-byte name, field count x (u32 field hash, u32 type hash, u32 value).
Values are raw 32-bit words (ints, floats, flags or string/array offsets depending on the type hash).
"""
import struct


class SsrtError(Exception):
    pass


class Field:
    __slots__ = ("pos", "name_hash", "type_hash", "value")

    def __init__(self, pos, nh, th, v):
        self.pos, self.name_hash, self.type_hash, self.value = pos, nh, th, v


class Row:
    def __init__(self, pos, hash_, name, fields):
        self.pos, self.hash, self.name, self.fields = pos, hash_, name, fields

    def get(self, name_hash):
        for f in self.fields:
            if f.name_hash == name_hash:
                return f
        return None


class Sheet:
    def __init__(self, hash_, name, rows):
        self.hash, self.name, self.rows = hash_, name, rows


def _cstr(b):
    return b.split(b"\0", 1)[0].decode("latin-1")


class Ssrt:
    def __init__(self, data):
        self.data = bytearray(data)
        d = self.data
        if d[:4] != b"SSRT":
            raise SsrtError("not an SSRT sheet file")
        self.e = ">" if struct.unpack(">I", d[4:8])[0] < 0x10000 else "<"     # X360/PS3/Wii are big endian, the PC files little endian
        e = self.e
        nsheets = struct.unpack(e + "I", d[4:8])[0]
        sheet_offs = struct.unpack(e + "%dI" % nsheets, d[8:8 + 4 * nsheets])
        self.sheets = []
        for o in sheet_offs:
            h = struct.unpack(e + "I", d[o:o + 4])[0]
            name = _cstr(d[o + 4:o + 0x44])
            nrows = struct.unpack(e + "I", d[o + 0x44:o + 0x48])[0]
            offs = struct.unpack(e + "%dI" % nrows, d[o + 0x48:o + 0x48 + 4 * nrows])
            rows = []
            for ro in offs:
                nf, rh = struct.unpack(e + "II", d[ro:ro + 8])
                rname = _cstr(d[ro + 8:ro + 0x48])
                fields = []
                for k in range(nf):
                    p = ro + 0x48 + 12 * k
                    fh, th, v = struct.unpack(e + "III", d[p:p + 12])
                    fields.append(Field(p, fh, th, v))
                rows.append(Row(ro, rh, rname, fields))
            self.sheets.append(Sheet(h, name, rows))

    def set_value(self, field, value):
        struct.pack_into(self.e + "I", self.data, field.pos + 8, value & 0xFFFFFFFF)
        field.value = value & 0xFFFFFFFF

    def tobytes(self):
        return bytes(self.data)


# ------------------------------------------------------------------ platform-gated entries
F_PLATFORM_HASH = 0x874FA16E      # Shopping: platform tag as a hash ('ALL' = 0x47D91339, 'X360' = 0x165DC739, 'WII' = 0x6868CC18)
F_PRICE = 0xC0CA0AFC             # Shopping: price
F_BIO = 0xDCB42EF9               # Shopping: string offset of the item's bio / track / music name
F_PLATFORM_STR = 0xA5595C75      # RacerParams.Settings: string offset of 'ALL' / 'X360' / 'WII'
HASH_ALL = 0x47D91339
SHOP_CHARACTERS = ("characterbio_avatar", "characterbio_mii", "characterbio_banjokazooie", "characterbio_ryo_forklift")


def _cstr_at(d, o):
    try:
        return d[o:d.index(b"\0", o)].decode("latin-1")
    except ValueError:
        return None


def shop_unhide(data, names=SHOP_CHARACTERS, price=None):
    """Give the named Shopping rows the platform tag 'ALL' (so every platform lists them); optionally set a price.
    Returns (new bytes, [row names changed])."""
    s = Ssrt(data)
    changed = []
    for sh in s.sheets:
        for r in sh.rows:
            bio = r.get(F_BIO)
            plat = r.get(F_PLATFORM_HASH)
            if not bio or not plat:
                continue
            if _cstr_at(s.data, bio.value) in names:
                if plat.value != HASH_ALL:
                    s.set_value(plat, HASH_ALL)
                    changed.append(_cstr_at(s.data, bio.value))
                if price is not None:
                    pf = r.get(F_PRICE)
                    if pf is not None:
                        s.set_value(pf, price)
    return s.tobytes(), changed


def racers_unhide(data, names=("Avatar", "Mii", "Banjo")):
    """Set the platform string of the named racers (RacerParams 'Settings' sheet) to 'ALL'."""
    s = Ssrt(data)
    sheet = s.sheets[0]
    all_ptr = None
    for r in sheet.rows:
        f = r.get(F_PLATFORM_STR)
        if f is not None and _cstr_at(s.data, f.value) == "ALL":
            all_ptr = f.value
            break
    if all_ptr is None:
        raise SsrtError("no 'ALL' platform string found")
    changed = []
    for r in sheet.rows:
        f = r.get(F_PLATFORM_STR)
        if r.name in names and f is not None and f.value != all_ptr:
            s.set_value(f, all_ptr)
            changed.append(r.name)
    return s.tobytes(), changed


# ------------------------------------------------------------------ adding rows
def _find_sheet(s, name):
    for sh in s.sheets:
        if sh.name.lower() == name.lower():
            return sh
    raise SsrtError("no sheet '%s' (have: %s)" % (name, ", ".join(x.name for x in s.sheets)))


def add_rows(data, sheet, donor, new_names, sets=None, names=None):
    """Clone the row `donor` of `sheet` once per entry of `new_names` (row name -> row hash = lookup2(name)).
    sets: {field name or '0xHASH': value}; strings get appended to the string pool, numbers are written as int / float by the field's type.
    The sheet block (header + row offset table) is rewritten at the end of the file, so nothing existing has to move."""
    from .ssrtjson import lookup2, T_STRING, T_FLOAT
    s = Ssrt(data)
    e = s.e
    sh = _find_sheet(s, sheet)
    src = next((r for r in sh.rows if r.name.lower() == donor.lower()), None)
    if src is None:
        raise SsrtError("no row '%s' in %s (have: %s)" % (donor, sh.name, ", ".join(r.name for r in sh.rows)))
    rev = {v.lower(): k for k, v in (names or {}).items()}
    d = bytearray(data)
    trailer = b""
    if d[-4:] == b"\xde\xad\xbe\xef":
        trailer = bytes(d[-4:])
        del d[-4:]
    pool = {}
    def add_str(t):
        if t in pool:
            return pool[t]
        b = t.encode("latin-1") + b"\0"
        o = d.find(b)
        if o < 0 or (o > 0 and d[o - 1] != 0):
            o = len(d)
            d.extend(b)
        pool[t] = o
        return o
    have = {r.hash for r in sh.rows}
    new_pos = []
    for nn in new_names:
        h = lookup2(nn)
        if h in have:
            raise SsrtError("row '%s' already exists in %s" % (nn, sh.name))
        have.add(h)
        while len(d) % 4:
            d.append(0)
        pos = len(d)
        d.extend(data[src.pos:src.pos + 0x48 + 12 * len(src.fields)])
        struct.pack_into(e + "I", d, pos + 4, h)
        d[pos + 8:pos + 0x48] = nn.encode("latin-1")[:63].ljust(0x40, b"\0")
        for k, f in enumerate(src.fields):
            p = pos + 0x48 + 12 * k
            nh = f.name_hash
            for key, val in (sets or {}).items():
                kh = int(key, 16) if key.lower().startswith("0x") else rev.get(key.lower())
                if kh is None:
                    raise SsrtError("unknown field name '%s' (use 0xHASH)" % key)
                if kh != nh:
                    continue
                if f.type_hash == T_STRING:
                    v = add_str(str(val).replace("{name}", nn))
                elif f.type_hash == T_FLOAT:
                    v = struct.unpack(e + "I", struct.pack(e + "f", float(val)))[0]
                else:
                    v = int(str(val), 0) & 0xFFFFFFFF
                struct.pack_into(e + "I", d, p + 8, v)
        new_pos.append(pos)
    while len(d) % 4:
        d.append(0)
    # rewritten sheet block
    old = struct.unpack(e + "I", data[8 + 4 * s.sheets.index(sh):12 + 4 * s.sheets.index(sh)])[0]
    rows = [r.pos for r in sh.rows] + new_pos
    blk = bytearray(data[old:old + 0x44]) + struct.pack(e + "I", len(rows)) + struct.pack(e + "%dI" % len(rows), *rows)
    nb = len(d)
    d.extend(blk)
    struct.pack_into(e + "I", d, 8 + 4 * s.sheets.index(sh), nb)
    d.extend(trailer)
    return bytes(d)
