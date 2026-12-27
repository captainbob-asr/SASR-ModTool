"""Xbox 360 track .zif/.zig -> PC track .zif/.zig.

A track .zif is a chain of chunks TRAK, RELO, FORE, RELO, COLI, RELO, LOGC, RELO.  The FORE (scene) and the .zig are converted by x360pcmodel;
the other chunks have the same layout on both platforms (see trakbuild.py / colibuild.py), only the byte order differs, so they are converted
field by field and nothing is rebuilt: the racing line, every route, the checkpoints, the collision octree and the logic records stay exactly as they
were.

  TRAK  every 32 bit word is swapped except the 0x40 byte waypoint name and the colour bytes of each node
  COLI  header, vertices (float4), planes, triangles (u16 x4 + u32 hash), octree nodes (u16, u16, u32, 8 x u16), reference list (u16)
  LOGC  32 bit words
"""
import struct

import numpy as np

from . import colibuild, trakbuild, x360pcmodel


class ConvertError(x360pcmodel.ConvertError):
    pass


def _swap32(b):
    n = len(b) // 4 * 4
    return np.frombuffer(b, ">u4", n // 4).astype("<u4").tobytes() + bytes(b[n:])


def _swap16(b):
    n = len(b) // 2 * 2
    return np.frombuffer(b, ">u2", n // 2).astype("<u2").tobytes() + bytes(b[n:])


# ----------------------------------------------------------------------------------------------------------------------- TRAK
def convert_trak(body):
    u = lambda o: struct.unpack_from(">I", body, o)[0]
    if len(body) < 0x100 or u(0) != trakbuild.TAG:
        raise ConvertError("the TRAK chunk is not a big endian track chunk (tag 0x%08X)" % u(0))
    if u(4) != 8:
        raise ConvertError("TRAK version %d: only version 8 (retail layout) can be converted" % u(4))
    n, p_nodes = u(0x18), u(0x44)
    if not 0 < n < 10000 or p_nodes + trakbuild.NODE_SZ * n > len(body):
        raise ConvertError("the TRAK node table is out of range")
    out = bytearray(_swap32(body))
    for i in range(n):                               # byte arrays keep their order
        o = p_nodes + trakbuild.NODE_SZ * i
        out[o + 0x30:o + 0x70] = body[o + 0x30:o + 0x70]
        out[o + 0x98:o + 0xA8] = body[o + 0x98:o + 0xA8]
    return bytes(out), None


# ----------------------------------------------------------------------------------------------------------------------- COLI
def convert_coli(body):
    u = lambda o: struct.unpack_from(">I", body, o)[0]
    if len(body) < 0x50 or u(0) != colibuild.TAG:
        raise ConvertError("the COLI chunk is not a big endian collision chunk (tag 0x%08X)" % u(0))
    nv, nt, nn, nl = u(8), u(12), u(16), u(20)
    offs = [u(0x30 + 4 * i) for i in range(6)]
    if offs != sorted(offs) or offs[5] > len(body):
        raise ConvertError("the COLI section table is out of range")
    out = bytearray(body)
    out[0:0x50] = _swap32(body[0:0x50])
    a, b, c, d, e, f = offs
    out[a:b] = _swap32(body[a:b])                                    # vertices (float4)
    tri = np.frombuffer(body, np.dtype([("v", ">u2", 4), ("h", ">u4")]), nt, b)
    t = np.zeros(nt, np.dtype([("v", "<u2", 4), ("h", "<u4")]))
    t["v"], t["h"] = tri["v"], tri["h"]
    out[b:b + 12 * nt] = t.tobytes()
    out[c:d] = _swap32(body[c:d])                                    # planes
    node = np.frombuffer(body, np.dtype([("n", ">u4"), ("f", ">u4"), ("c", ">u2", 8)]), nn, d)   # u32 leaf count (not two u16)
    m = np.zeros(nn, np.dtype([("n", "<u4"), ("f", "<u4"), ("c", "<u2", 8)]))
    for k in ("n", "f", "c"):
        m[k] = node[k]
    out[d:d + 24 * nn] = m.tobytes()
    out[e:e + 2 * nl] = _swap16(body[e:e + 2 * nl])                  # triangle references
    size2 = struct.unpack_from("<I", out, 0x30 + 20)[0] + len(colibuild.NAME)
    return bytes(out), size2


# ----------------------------------------------------------------------------------------------------------------------- LOGC
def convert_logc(body):
    if len(body) < 0x20 or struct.unpack_from(">I", body, 0)[0] != 0xE4895444:
        raise ConvertError("the LOGC chunk is not a big endian logic chunk")
    return _swap32(body), None


def convert(zif, zig, log=None):
    """Xbox 360 track (.zif, .zig) bytes -> PC (.zif, .zig) bytes + warnings."""
    log = log or (lambda s: None)
    small = {b"TRAK": convert_trak, b"COLI": convert_coli, b"LOGC": convert_logc}
    zi, zg, warnings = x360pcmodel.convert(zif, zig, log=log, small=small)
    return zi, zg, warnings


# ----------------------------------------------------------------------------------------------------------------------- forests
def _pc_forests(D):
    n = struct.unpack_from("<I", D, 0)[0]
    ents = []
    for i in range(n):
        h, nm, doff, goff = struct.unpack_from("<IIII", D, 4 + 16 * i)
        ents.append(dict(hash=h, name=D[nm:D.index(b"\0", nm)].decode("latin-1"), doff=doff, goff=goff))
    bounds = sorted({e["doff"] for e in ents} | {struct.unpack_from("<I", D, 4 + 16 * i + 4)[0] for i in range(n)} | {len(D)})
    for e in ents:
        e["end"] = next(b for b in bounds if b > e["doff"])
    return ents


def _pc_chunks(b):
    o, out = 4, []
    while o + 16 <= len(b):
        tag = bytes(b[o:o + 4])
        size, s2, mk = struct.unpack_from("<III", b, o + 4)
        if mk != 0x44332211 or size < 16:
            break
        out.append([tag, s2, bytes(b[o + 16:o + size])])
        o += size
    return out


def add_forests(zif, zig, donor_zif, donor_zig, names, log=None, replace=False):
    """PC track .zif/.zig: append the named forests (e.g. 'item.Forest', 'vehiclelights.Forest') of another PC track to its forest library.
    The forest data is addressed relative to its own start and its GPU data relative to its own .zig offset, so each forest moves as a block."""
    log = log or (lambda s: None)
    ch = _pc_chunks(zif)
    fi = next(i for i, c in enumerate(ch) if c[0] == b"FORE")
    D = ch[fi][2]
    dD = next(c[2] for c in _pc_chunks(donor_zif) if c[0] == b"FORE")
    have = _pc_forests(D)
    don = _pc_forests(dD)
    missing = set(names) - {e["name"] for e in don}
    if missing:
        raise ConvertError("the donor has no forest named %s (it has: %s)" % (", ".join(sorted(missing)), ", ".join(e["name"] for e in don)))
    G = bytearray(zig[4:] if struct.unpack_from("<I", zig, 0)[0] == len(zig) - 4 else zig)
    dG = donor_zig[4:] if struct.unpack_from("<I", donor_zig, 0)[0] == len(donor_zig) - 4 else donor_zig
    blocks = []                                           # (hash, name, data, goff)
    for e in have:
        if replace and e["name"] in names:                # replaced forests: the old data stays in the .zig unused
            continue
        blocks.append((e["hash"], e["name"], D[e["doff"]:e["end"]], e["goff"]))
    have = [e for e in have if not (replace and e["name"] in names)]
    gpu_starts = sorted({e["goff"] for e in don if e["goff"]} | {len(dG)})
    for e in don:
        if e["name"] not in names or any(h["name"] == e["name"] for h in have):
            continue
        goff = 0
        # a forest whose GPU data starts at 0 only owns it when it is the first library entry (item.Forest); the light rig has none
        owns = e["goff"] > 0 or (e is don[0] and (replace or any(x["goff"] > 0 for x in don)))
        if owns:
            end = next(g for g in gpu_starts if g > e["goff"])
            while len(G) % 0x1000:
                G.append(0)
            goff = len(G)
            G += dG[e["goff"]:end]
        blocks.append((e["hash"], e["name"], dD[e["doff"]:e["end"]], goff))
        log("added forest %s (%d bytes, %d bytes of GPU data)" % (e["name"], e["end"] - e["doff"], (len(G) - goff) if goff else 0))
    n = len(blocks)
    head = max(0x30, (4 + 16 * n + 0xF) // 0x10 * 0x10)
    if n == 3:
        head = 0x40
    out = bytearray(head)
    struct.pack_into("<I", out, 0, n)
    offs = []
    for _h, _nm, data, _g in blocks:
        while len(out) % 0x10:
            out.append(0)
        offs.append(len(out))
        out += data
    names_pos = []
    for _h, nm, _d, _g in blocks:
        names_pos.append(len(out))
        out += nm.encode("latin-1") + b"\0"
    for i, (h, nm, _d, g) in enumerate(blocks):
        struct.pack_into("<IIII", out, 4 + 16 * i, h, names_pos[i], offs[i], g)
    while len(G) % 0x1000:
        G.append(0)
    size_old = len(D)
    ch[fi][2] = bytes(out) + b"\0" * ((-(16 + len(out))) % 0x80)
    ch[fi][1] += len(out) - size_old
    ri = fi + 1                                           # the relocation chunk after the FORE: one (1, offset) pair per name / data slot
    if ri < len(ch) and ch[ri][0] == b"RELO":
        R = bytearray(ch[ri][2])
        pairs = [(1, 4 + 16 * i + 4) for i in range(n)] + [(1, 4 + 16 * i + 8) for i in range(n)]
        pairs.sort(key=lambda p: p[1])
        R[4:4 + 8 * len(pairs)] = b"".join(struct.pack("<II", a, b) for a, b in pairs)
        ch[ri][1] = 4 + 8 * len(pairs) + 8
        ch[ri][2] = bytes(R)
    body = bytearray(4)
    for tag, s2, data in ch:
        body += tag + struct.pack("<III", 16 + len(data), s2, 0x44332211) + data
    body[0:4] = struct.pack("<I", len(body) - 4)
    return bytes(body), struct.pack("<I", len(G)) + bytes(G)


def x360_forest_to_pc(zif, zig, name, log=None):
    """Convert ONE forest (e.g. 'cameras.Forest') of an Xbox 360 track .zif/.zig to a minimal PC (.zif, .zig) pair that only holds it
    (to be used as the donor of add_forests)."""
    chunks = x360pcmodel._chunks(zif)
    D = next(c[4] for c in chunks if c[0] == b"FORE")
    nf = struct.unpack_from(">I", D, 0)[0]
    ents = [struct.unpack_from(">4I", D, 4 + 16 * i) for i in range(nf)]
    ends = [e[2] for e in ents[1:]] + [min(e[1] for e in ents)]
    for (h, nm, doff, goff), end in zip(ents, ends):
        if D[nm:D.index(b"\0", nm)].decode("latin-1") != name:
            continue
        head = struct.pack(">I", 1) + struct.pack(">4I", h, 0x30 + (end - doff), 0x30, goff)
        head = head.ljust(0x30, b"\0")
        F = D[doff:end]
        data = head + F + name.encode("latin-1") + b"\0"
        data = data + b"\0" * ((-(16 + len(data))) % 0x80)
        body = struct.pack(">I", 0) + b"FORE" + struct.pack(">III", 16 + len(data), 16 + len(data), 0x44332211) + data
        body = struct.pack(">I", len(body) - 4) + body[4:]
        zi, zg, warn = x360pcmodel.convert(body, zig, log=log)
        return zi, zg, warn
    raise ConvertError("the track has no forest named %s" % name)
