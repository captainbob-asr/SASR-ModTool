"""Debug command-line options of the game executables (Wii main.dol, PC .exe).

The executable has a table of 16-byte entries  [variable name "cmdline_*", type, option "-xxx", help text]  (pointers, same byte order as the
platform).  Type 0 = string value, 1 = integer, 2 = float, 3 = flag / no value (the parser at 0x80048840 in the Wii prototype dispatches on it).
This lists them, e.g. `-unlock`, `-miss_unlock`, `-mode`, `-num_laps`.  Reading only; nothing is patched.
"""
import struct

_TYPES = {0: "string", 1: "integer", 2: "float", 3: "flag"}


def _sections(b):
    """[(file offset, virtual address, size)] and the byte order ('>' for DOL, '<' for PE)."""
    if b[:2] == b"MZ":
        pe = struct.unpack_from("<I", b, 0x3C)[0]
        n = struct.unpack_from("<H", b, pe + 6)[0]
        osz = struct.unpack_from("<H", b, pe + 20)[0]
        base = struct.unpack_from("<I", b, pe + 24 + 28)[0]
        secs = []
        for i in range(n):
            o = pe + 24 + osz + 40 * i
            vs, va, rs, ro = struct.unpack_from("<4I", b, o + 8)
            secs.append((ro, base + va, min(vs, rs) if vs else rs))
        return secs, "<"
    secs = []
    for i in range(18):
        off, addr, size = (struct.unpack_from(">I", b, k + 4 * i)[0] for k in (0, 0x48, 0x90))
        if size:
            secs.append((off, addr, size))
    return secs, ">"


def list_options(b):
    """[(option, variable, type name, help)] in table order."""
    secs, e = _sections(b)

    def a2o(a):
        for off, ad, sz in secs:
            if ad <= a < ad + sz:
                return off + a - ad
        return None

    def cstr(a):
        o = a2o(a)
        if o is None:
            return None
        end = b.find(b"\0", o)
        s = b[o:end]
        return s.decode("latin1") if 0 < len(s) < 300 and all(32 <= c < 127 for c in s) else None

    out = []
    seen = set()
    for off, ad, sz in secs:
        for p in range(off, off + sz - 15, 4):
            w = struct.unpack_from(e + "4I", b, p)
            if w[1] > 3 or not (w[0] and w[2] and w[3]):
                continue
            v = cstr(w[0])
            if not v or not v.startswith("cmdline_"):
                continue
            o, h = cstr(w[2]), cstr(w[3])
            if o and o.startswith("-") and h is not None and p not in seen:
                seen.add(p)
                out.append((o, v, _TYPES[w[1]], h))
    return out


def dump(path, log=print):
    b = open(path, "rb").read()
    opts = list_options(b)
    for o, v, t, h in opts:
        log("%-22s %-8s %-26s %s" % (o, t, v, h))
    log("%d options" % len(opts))
    return opts
