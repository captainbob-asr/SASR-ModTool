"""Reader for the Sonic & SEGA All-Stars Racing (PC) `.tso` mission-object files found unnamed in Resource/TSOData.xpac.

Layout (little endian), worked out from the game's exe and sample files:
    header   5 x u16 : 203, number of group records G, number of object records N, ?, ?
    groups   G x 0x30 bytes starting at offset 4 (the first 6 padding bytes are overwritten by the header):
                +0x0c u32 id (hash), +0x1c f32 5.0, +0x2c f32 (a size / distance); the ids are hashes that Groups.txt does not resolve
    objects  N x 0x50 bytes starting at 4 + 0x30*G + 0x0c:
                +0x00 u32 group-name hash   (Groups.txt)
                +0x04 f32
                +0x08 u32 forest hash       ("item.Forest")
                +0x0c u32 item-name hash    (ItemDefaults.txt, left column)
                +0x10 u32 script-name hash  (ItemDefaults.txt, right column)
                +0x14 .. +0x2f  flags (a u32 at +0x1c is 2 on some objects)
                +0x30 f32 x, y, z, w(0 or 1)  position
                +0x40 f32 x, y, z, w          rotation quaternion
    tail     whatever follows (a short table of 16-byte float3 entries; not decoded)
Names are hashed with Bob Jenkins' lookup2 (golden ratio 0x9e3779b9, initial value 0x04C11DB7), case sensitive: the function at 0x4947e0 in the exe.
"""
import json
import lzma
import os
import re
import struct

M = 0xFFFFFFFF


def _mix(a, b, c):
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


def name_hash(s, init=0x04C11DB7):
    k = s.encode() if isinstance(s, str) else bytes(s)
    a = b = 0x9E3779B9
    c = init
    n = len(k)
    i = 0
    while n - i >= 12:
        a = (a + struct.unpack_from("<I", k, i)[0]) & M
        b = (b + struct.unpack_from("<I", k, i + 4)[0]) & M
        c = (c + struct.unpack_from("<I", k, i + 8)[0]) & M
        a, b, c = _mix(a, b, c)
        i += 12
    c = (c + n) & M
    for j, ch in enumerate(k[i:]):
        if j < 4:
            a = (a + (ch << (8 * j))) & M
        elif j < 8:
            b = (b + (ch << (8 * (j - 4)))) & M
        else:
            c = (c + (ch << (8 * (j - 7)))) & M
    a, b, c = _mix(a, b, c)
    return c


_NAMES = None


def load_names(extra=()):
    """hash -> name, from the bundled word list (the exe's identifiers, Groups.txt, ItemDefaults.txt) plus any extra words / files."""
    global _NAMES
    if _NAMES is None:
        p = os.path.join(os.path.dirname(__file__), "data", "tso_names.xz")
        words = lzma.decompress(open(p, "rb").read()).decode().split("\n")
        _NAMES = {}
        for w in words:
            _NAMES.setdefault(name_hash(w), w)
    out = dict(_NAMES)
    for e in extra:
        if os.path.isfile(e):
            toks = re.findall(r"[A-Za-z_<][A-Za-z0-9_.<>]*", open(e, errors="ignore").read())
        else:
            toks = [e]
        for w in toks:
            out.setdefault(name_hash(w), w)
    return out


def parse(data):
    e = "<"
    hd = struct.unpack_from("<5H", data, 0)
    if hd[0] != 203:
        hb = struct.unpack_from(">5H", data, 0)
        if hb[0] != 203:
            raise ValueError("not a TSO file (first word is %d, expected 203)" % hd[0])
        e, hd = ">", hb          # Xbox 360 files: same layout, big endian (field layout assumed identical, untested)
    G, N = hd[1], hd[2]
    groups = []
    for k in range(G):
        o = 4 + 0x30 * k
        groups.append({"id": struct.unpack_from(e + "I", data, o + 0x0C)[0], "f1c": struct.unpack_from(e + "f", data, o + 0x1C)[0], "f2c": struct.unpack_from(e + "f", data, o + 0x2C)[0]})
    base = 4 + 0x30 * G + 0x0C
    objs = []
    for k in range(N):
        o = base + 0x50 * k
        if o + 0x50 > len(data):
            raise ValueError("file ends inside object %d" % k)
        g, f4, fo, it, sc = struct.unpack_from(e + "5I", data, o)
        objs.append({"group": g, "f04": f4, "forest": fo, "item": it, "script": sc,
                     "flags": list(struct.unpack_from(e + "6I", data, o + 0x14)),
                     "pos": list(struct.unpack_from(e + "4f", data, o + 0x30)), "rot": list(struct.unpack_from(e + "4f", data, o + 0x40))})
    tail = data[base + 0x50 * N - 0x0C + 0x0C:]
    return {"header": list(hd), "groups": groups, "objects": objs, "tail": tail}


def dump(path, as_json=False, names_extra=(), out=print):
    t = parse(open(path, "rb").read())
    H = load_names(names_extra)
    nm = lambda h: H.get(h, "%08x" % h)
    if as_json:
        j = {"header": t["header"],
             "groups": [{"id": "%08x" % g["id"], "name": H.get(g["id"]), "f1c": g["f1c"], "f2c": g["f2c"]} for g in t["groups"]],
             "objects": [{"group": nm(o["group"]), "item": nm(o["item"]), "script": nm(o["script"]), "pos": o["pos"][:3], "rot": o["rot"], "flags": o["flags"]} for o in t["objects"]],
             "tail_hex": t["tail"].hex()}
        out(json.dumps(j, indent=1))
        return
    out("header %s: %d group records, %d objects, tail %d bytes" % (t["header"], len(t["groups"]), len(t["objects"]), len(t["tail"])))
    out("-- groups (an id with no name is a hash that is not in the name lists yet)")
    for g in t["groups"]:
        out("  %-28s %8.2f %8.2f" % (nm(g["id"]), g["f1c"], g["f2c"]))
    out("-- objects: group | item | script | x y z | rotation x y z w")
    for o in t["objects"]:
        out("  %-26s %-28s %-30s % 9.1f % 9.1f % 9.1f  % .3f % .3f % .3f % .3f" % ((nm(o["group"]), nm(o["item"]), nm(o["script"])) + tuple(o["pos"][:3]) + tuple(o["rot"])))
