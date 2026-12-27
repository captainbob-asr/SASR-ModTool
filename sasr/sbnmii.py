"""FrontEndScripts.sbn ("smospkg2" package of compiled "smosbinB" scripts): read / rebuild, and put the Wii's Mii
character into the Xbox 360 scripts (Mii takes the slot of the Avatar).

Package layout (all big endian):
  0x00  "smospkg2", u32 0x20, u32 count (59), 16 bytes
  0x20  count x 0x20-byte records: +0 rel ptr to the package start, +4 rel ptr (from its own address) to the script,
        +0x18 name hash, +0x1C rel ptr to the name; then a 8 byte record whose +4 points to the last script
  then the names, then the scripts ("smosbinB" blobs, each padded to 4 bytes).
Script header (from +8): u32 length, 0x50 (code), A, B, C, 0, 0x20, hash, x, P1, 2, P2, 0, 16 byte hash ...
  B..C: (code offset, name hash) function table (+ one trailing offset at C-4); P1: two string offsets; A/B/C/P1/P2 are
  offsets inside the script, so an edit in the middle of the code has to shift them (and the function offsets behind it).
"""
import re
import struct

MAGIC = b"smosbinB"


def u32(b, o):
    return struct.unpack_from(">I", b, o)[0]


def p32(b, o, v):
    struct.pack_into(">I", b, o, v & 0xFFFFFFFF)


class Sbn:
    def __init__(self, data):
        d = bytes(data)
        if d[:8] != b"smospkg2":
            raise ValueError("not a smospkg2 .sbn file")
        self.count = u32(d, 12)
        marks = [m.start() for m in re.finditer(MAGIC, d)]
        if len(marks) != self.count:
            raise ValueError("expected %d scripts, found %d" % (self.count, len(marks)))
        self.pre = d[:marks[0]]
        self.blobs = [bytearray(d[m:(marks[i + 1] if i + 1 < len(marks) else len(d))]) for i, m in enumerate(marks)]
        names, p = [], 0x20 + 0x20 * self.count + 8
        while len(names) < self.count + 1:
            e = d.index(b"\0", p)
            names.append(d[p:e].decode("latin-1"))
            p = e + 1
        self.names = names[1:]           # names[0] is the package name

    def blob(self, name):
        return self.blobs[self.names.index(name)]

    def build(self):
        pre = bytearray(self.pre)
        marks, pos = [], len(pre)
        for b in self.blobs:
            marks.append(pos)
            pos += len(b)
        for j in range(1, self.count):                       # record j points to script j-1
            p32(pre, 0x24 + 0x20 * j, marks[j - 1] - (0x24 + 0x20 * j))
        # record 0 is the package root: it points into script 0 (+0x24)
        p32(pre, 0x24, marks[0])
        p32(pre, 0x24 + 0x20 * self.count, marks[-1] - (0x24 + 0x20 * self.count))
        return bytes(pre) + b"".join(bytes(b) for b in self.blobs)


def splice(blob, pos, old_len, new):
    """Replace blob[pos:pos+old_len] by `new` and fix the script header / function table / string offsets."""
    d = len(new) - old_len
    blob[pos:pos + old_len] = new
    if d == 0:
        return
    used = u32(blob, 8)                                    # unpadded length
    p32(blob, 8, used + d)
    A, B, C, P1, P2 = (u32(blob, 8 + 4 * i) for i in (2, 3, 4, 9, 11))
    D = u32(blob, 8 + 4 * 5)                               # header word 7: offset just after C (0 if unused)
    for i, v in ((2, A), (3, B), (4, C), (5, D), (9, P1), (11, P2)):
        if v > pos and v:
            p32(blob, 8 + 4 * i, v + d)
    B2, C2, P12 = (B + d if B > pos else B), (C + d if C > pos else C), (P1 + d if P1 > pos else P1)
    for o in [B2 + 8 * i for i in range((C2 - B2) // 8)] + [C2 - 4, P12, P12 + 4]:
        v = u32(blob, o)
        if v > pos:
            p32(blob, o, v + d)
    # keep the script padded to 4 bytes
    used += d
    want = (used + 3) & ~3
    cur = len(blob)
    if cur > want:
        del blob[want:]
    elif cur < want:
        blob.extend(b"\0" * (want - cur))


def _find1(b, pat, start=0):
    i = b.find(pat, start)
    if i < 0:
        raise ValueError("pattern not found: %r" % pat[:24])
    return i


# Avatar -> Mii (hashes seen in the Xbox 360 scripts and their counterparts in the Wii scripts)
HASH_MAP = {
    "0168afab": "d7bc0c4a",     # CHARACTER_AVATAR -> CHARACTER_MII
    "39e52f59": "40ea3af7",
    "c7cb259f": "792c5367",
    "e191b496": "0f8446b5",
    "2f8e7043": "9fd6a6c1",
}
SCRIPTS = ("fe_charselscreen", "fe_leaderboards", "fe_license_records", "fe_network_game", "fe_trackselect")


def mii_for_avatar(x360_data, wii_data, log=print):
    X, W = Sbn(x360_data), Sbn(wii_data)
    n = 0
    # character select: the whole "\MiiSelect.zif" block of the Wii replaces the "\Avatar.zif" block
    cs = X.blob("fe_charselscreen")
    wcs = W.blob("fe_charselscreen")
    ws = _find1(wcs, b"\x31\x04\\MiiSelect.zif\x00")
    we = _find1(wcs, b"\x31\x04\\SonicAttract.zif", ws)
    xs = _find1(cs, b"\x31\x04\\Avatar.zif\x00")
    xe = _find1(cs, b"\x31\x04\\SonicAttract.zif", xs)
    new_block = bytes(wcs[ws:we])
    # highest position first so earlier positions stay valid: the character list item, then the block
    edits = []                                            # (script, pos, old_len, new bytes)
    for name in SCRIPTS:
        b = X.blob(name)
        for old, new in HASH_MAP.items():
            for m in re.finditer(re.escape(b"\x02" + bytes.fromhex(old)), bytes(b)):
                if name == "fe_charselscreen" and xs <= m.start() < xe:
                    continue                              # inside the replaced block
                edits.append((name, m.start(), 5, b"\x02" + bytes.fromhex(new)))
    lb = X.blob("fe_leaderboards")
    s = _find1(lb, b"CHARACTER_AVATAR\0")
    edits.append(("fe_leaderboards", s, 17, b"CHARACTER_MII\0"))
    edits.append(("fe_charselscreen", xs, xe - xs, new_block))
    for name, pos, ol, new in sorted(edits, key=lambda e: e[1], reverse=True):
        splice(X.blob(name), pos, ol, new)
        n += 1
    log("%d edit(s) in %s" % (n, ", ".join(SCRIPTS)))
    return X.build()


def add_game_bridge_character(data, name="ryoforklift", after="character_ryo", log=print):
    """Add `character_<name>` to the racer-hash -> "character_x" table of the fe_game_bridge script (Wii / Xbox 360 / PS3,
    big endian).  The table is a run of  02 <racer name hash> 04 "<string>" 00  items closed by  22 09 00000000 <argc>
    where argc is the number of values on the stack (2 per item), so the new item adds 2 to argc."""
    import sys
    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    S = Sbn(data)
    b = S.blob("fe_game_bridge")
    full = "character_" + name
    if b.find(full.encode() + b"\0") >= 0:
        raise ValueError("%s is already in fe_game_bridge" % full)
    h = lookup2(name.lower())                             # the table uses the lower-case racer name (e.g. "ryobike" -> 1d1675fb)
    item = b"\x02" + struct.pack(">I", h) + b"\x04" + full.encode() + b"\0"
    p = _find1(b, b"\x04" + after.encode() + b"\0")
    p += len(after) + 2                                    # behind the item that is in front of the new one
    end = _find1(b, b"\x22\x09\x00\x00\x00\x00", p)
    argc_at = end + 6
    n_items = len(re.findall(rb"\x02....\x04character_", bytes(b[:end]))) - len(re.findall(rb"\x02....\x04character_", bytes(b[:p])) ) \
        + len(re.findall(rb"\x02....\x04character_", bytes(b[:p])))
    argc = b[argc_at]
    items_in_table = len(re.findall(rb"\x02....\x04character_[a-z]+\x00", bytes(b[_find1(b, b"\x04character_aiai\0") - 5:end])))
    if argc != 2 * items_in_table:
        raise ValueError("unexpected table layout (argc %d, %d items)" % (argc, items_in_table))
    b[argc_at] = argc + 2
    splice(b, p, 0, item)
    log("added %s (racer hash %08x) to fe_game_bridge; table now has %d items" % (full, h, items_in_table + 1))
    return S.build()


def lookup2(s, seed=0x04C11DB7):
    """Bob Jenkins' lookup2 hash the game uses for names (upper-case)."""
    k = s.encode("latin-1")
    M = 0xFFFFFFFF
    a = b = 0x9E3779B9
    c = seed
    n = len(k)
    i = 0

    def mix(a, b, c):
        a = (a - b - c) & M; a ^= c >> 13
        b = (b - c - a) & M; b ^= (a << 8) & M
        c = (c - a - b) & M; c ^= b >> 13
        a = (a - b - c) & M; a ^= c >> 12
        b = (b - c - a) & M; b ^= (a << 16) & M
        c = (c - a - b) & M; c ^= b >> 5
        a = (a - b - c) & M; a ^= c >> 3
        b = (b - c - a) & M; b ^= (a << 10) & M
        c = (c - a - b) & M; c ^= b >> 15
        return a, b, c
    while n - i >= 12:
        a = (a + int.from_bytes(k[i:i + 4], "little")) & M
        b = (b + int.from_bytes(k[i + 4:i + 8], "little")) & M
        c = (c + int.from_bytes(k[i + 8:i + 12], "little")) & M
        a, b, c = mix(a, b, c)
        i += 12
    c = (c + len(k)) & M
    r = k[i:]
    ln = len(r)
    if ln > 10: c = (c + (r[10] << 24)) & M
    if ln > 9: c = (c + (r[9] << 16)) & M
    if ln > 8: c = (c + (r[8] << 8)) & M
    if ln > 7: b = (b + (r[7] << 24)) & M
    if ln > 6: b = (b + (r[6] << 16)) & M
    if ln > 5: b = (b + (r[5] << 8)) & M
    if ln > 4: b = (b + r[4]) & M
    if ln > 3: a = (a + (r[3] << 24)) & M
    if ln > 2: a = (a + (r[2] << 16)) & M
    if ln > 1: a = (a + (r[1] << 8)) & M
    if ln > 0: a = (a + r[0]) & M
    a, b, c = mix(a, b, c)
    return c


# ---------------------------------------------------------------------------------------------- unpack / pack
def script_info(name, blob, names=None):
    """Readable summary of one compiled script: source path, function table (offset, name hash), the string constants and the hashes it pushes."""
    b = bytes(blob)
    A, B, C = u32(b, 0x10), u32(b, 0x14), u32(b, 0x18)
    out = ["script %s  (%d bytes, code 0x50..0x%X)" % (name, len(b), A)]
    m = re.search(rb"[A-Za-z]:\\[ -~]+?\.smos", b)
    if m:
        out.append("source: " + m.group(0).decode("latin-1"))
    out.append("")
    out.append("functions (code offset from 0x50, name hash):")
    for o in range(B, C, 8):
        off, h = u32(b, o), u32(b, o + 4)
        if h:
            out.append("  +0x%04X  %08X  %s" % (off, h, (names or {}).get(h, "")))
    out.append("")
    out.append("string constants (file offset: text):")
    for mm in re.finditer(rb"[\x04\x31\x04]([ -~\n\t\\]{3,200}?)\x00", b[0x50:A]):
        out.append("  0x%04X: %r" % (0x50 + mm.start() + 1, mm.group(1).decode("latin-1")))
    out.append("")
    hs = {}
    for mm in re.finditer(rb"\x02(....)", b[0x50:A], re.S):
        h = u32(mm.group(1), 0)
        if names and h in names:
            hs[h] = names[h]
    if hs:
        out.append("known hashes pushed by the code:")
        for h, n in sorted(hs.items(), key=lambda x: x[1]):
            out.append("  %08X  %s" % (h, n))
    return "\n".join(out) + "\n"


def unpack(data, out_dir, names=None, log=print):
    import os
    S = Sbn(data)
    os.makedirs(out_dir, exist_ok=True)
    for n, b in zip(S.names, S.blobs):
        with open(os.path.join(out_dir, n + ".smosbin"), "wb") as fh:
            fh.write(bytes(b))
        with open(os.path.join(out_dir, n + ".txt"), "w", encoding="utf-8") as fh:
            fh.write(script_info(n, b, names))
    with open(os.path.join(out_dir, "_package.txt"), "w") as fh:
        fh.write("\n".join(S.names) + "\n")
    log("%d script(s) written to %s" % (len(S.names), out_dir))


def pack(base_data, in_dir, log=print):
    """Rebuild the package from `base_data` (the original .sbn: header, names) with the scripts of `in_dir` (<name>.smosbin) that exist there."""
    import os
    S = Sbn(base_data)
    n = 0
    for i, name in enumerate(S.names):
        p = os.path.join(in_dir, name + ".smosbin")
        if os.path.exists(p):
            nb = open(p, "rb").read()
            if nb[:8] != MAGIC:
                raise ValueError("%s is not a compiled script" % p)
            if bytes(S.blobs[i]) != nb:
                S.blobs[i] = bytearray(nb)
                n += 1
    log("%d script(s) replaced" % n)
    return S.build()
