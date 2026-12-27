"""Little endian (PC) FrontEndScripts.sbn: "smospkg2" package of "smosbinL" scripts.  Read, edit one script, rebuild.

Same layout as the big endian packages (sbnmii) except for the byte order and that several 0x20-byte records may point at the same
script (the PC package has 59 records but 57 scripts).  Record j (1..count) holds at +4 a pointer relative to its own address (+4) to its
script; record 0 holds an absolute pointer to the first script.  Rebuilding recomputes every pointer from the script positions."""
import re
import struct

MAGIC = b"smosbinL"


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def p32(b, o, v):
    struct.pack_into("<I", b, o, v & 0xFFFFFFFF)


class Sbn:
    def __init__(self, data):
        d = bytes(data)
        if d[:8] != b"smospkg2":
            raise ValueError("not a smospkg2 .sbn file")
        self.count = u32(d, 12)
        marks = [m.start() for m in re.finditer(MAGIC, d)]
        self.pre = bytearray(d[:marks[0]])
        self.blobs = [bytearray(d[m:(marks[i + 1] if i + 1 < len(marks) else len(d))]) for i, m in enumerate(marks)]
        self.rec = {}                                   # record index -> script index
        for j in range(1, self.count + 1):
            o = 0x20 + 0x20 * j
            t = (o + 4 + u32(d, o + 4)) & 0xFFFFFFFF
            self.rec[j] = marks.index(t)
        names, p = [], 0x20 + 0x20 * (self.count + 1) + 8
        while len(names) < self.count + 1:
            e = d.index(b"\0", p)
            names.append(d[p:e].decode("latin-1"))
            p = e + 1
        self.names = names[1:]
        self.marks0 = marks

    def index(self, name):
        return self.rec[self.names.index(name) + 1]

    def blob(self, name):
        return self.blobs[self.index(name)]

    def build(self):
        pre = bytearray(self.pre)
        marks, pos = [], len(pre)
        for b in self.blobs:
            marks.append(pos)
            pos += len(b)
        p32(pre, 0x24, marks[0])
        for j, k in self.rec.items():
            o = 0x20 + 0x20 * j
            p32(pre, o + 4, marks[k] - (o + 4))
        return bytes(pre) + b"".join(bytes(b) for b in self.blobs)


def splice(blob, pos, old_len, new):
    """Replace blob[pos:pos+old_len] by `new` and fix the script header / function table / string offsets (as sbnmii.splice)."""
    d = len(new) - old_len
    blob[pos:pos + old_len] = new
    if d == 0:
        return
    used = u32(blob, 8)
    p32(blob, 8, used + d)
    A, B, C, P1, P2 = (u32(blob, 8 + 4 * i) for i in (2, 3, 4, 9, 11))
    D = u32(blob, 8 + 4 * 5)
    for i, v in ((2, A), (3, B), (4, C), (5, D), (9, P1), (11, P2)):
        if v > pos and v:
            p32(blob, 8 + 4 * i, v + d)
    B2, C2, P12 = (B + d if B > pos else B), (C + d if C > pos else C), (P1 + d if P1 > pos else P1)
    for o in [B2 + 8 * i for i in range((C2 - B2) // 8)] + [C2 - 4, P12, P12 + 4]:
        v = u32(blob, o)
        if v > pos:
            p32(blob, o, v + d)
    used += d
    want = (used + 3) & ~3
    cur = len(blob)
    if cur > want:
        del blob[want:]
    elif cur < want:
        blob.extend(b"\0" * (want - cur))
