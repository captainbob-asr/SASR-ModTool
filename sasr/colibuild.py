"""Build / read the PC track collision chunk (COLI).

Layout of the COLI body (all little endian), reverse engineered from Samba_Easy_4p.zif:

  0x00 tag 0x38FCF864, 0x04 version 0x00010002, 0x08 vertex count, 0x0C triangle count, 0x10 octree node count,
  0x14 triangle-reference count, 0x18..0x2F bounds (min xyz, max xyz), 0x30 six section offsets
  sections: vertices (float4, w = 1) | triangles (12 bytes: u16 a, u16 b, u16 c, u16 flags, u32 surface hash)
            | triangle planes (float4: normal, 0) | octree nodes (24 bytes) | triangle reference lists (u16) | name block 'track.CollisionData'
  octree node: u16 count (leaf: number of triangles, inner: 0), u16 0, u32 first (offset into the reference list),
               8 x u16 child node index (bit0 = +x, bit1 = +y, bit2 = +z half of the parent cell, 0 = empty child).
  Nodes are numbered in pre-order, the root is node 0 and covers the bounds. A cell holds exactly the triangles whose
  bounding box overlaps it; a cell is split while it holds more than 50 triangles (max depth 8).
  flags 0x8001 = floor-like triangle, 0x8000 = wall; the surface hash selects the surface type (road, wall, ...).
"""
import struct

EN = "<"          # byte order of the chunk bodies ("<" PC, ">" Wii; set by wiitrackbuild)

import numpy as np

TAG = 0x38FCF864
VERSION = 0x00010002
MAX_LEAF = 50
MAX_DEPTH = 8                # PC Samba_Easy_4p never reaches 6; Wii CasinoPark_Hard reaches 8
FLOOR_FLAG, WALL_FLAG = 0x8001, 0x8000
HASH_ROAD, HASH_WALL = 0xB6496F4C, 0x3ABD652C        # most common floor / wall surface hashes of Samba_Easy_4p
HASH_ROAD_WII = 0x0C49F755                           # most common floor surface of the Wii template track (CasinoPark_Hard); HASH_ROAD is a Samba (PC) one
NAME = b"track.CollisionData"


def default_surfaces(old):
    """(floor hash, wall hash) most used by the ORIGINAL collision of the track being edited (old = a read_coli / parse dict), so new triangles get a
    surface type that track already has; None if it has none."""
    road = wall = None
    best = {}
    for h, f in zip(np.asarray(old["hashes"]).tolist(), np.asarray(old["flags"]).tolist()):
        best[(f == WALL_FLAG, h)] = best.get((f == WALL_FLAG, h), 0) + 1
    for is_wall, k in ((False, "road"), (True, "wall")):
        c = [(n, h) for (w, h), n in best.items() if w == is_wall]
        if c:
            h = max(c)[1]
            road, wall = (h, wall) if not is_wall else (road, h)
    return road, wall


def weld(positions, tris, digits=4):
    """Merge identical vertices; returns (verts Nx3 float32, tris Mx3 int, kept-triangle index list)."""
    P = np.asarray(positions, np.float64)
    T = np.asarray(tris, np.int64).reshape(-1, 3)
    key = np.round(P, digits)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    V = P[first].astype(np.float32)
    W = inv[T]
    ok = (W[:, 0] != W[:, 1]) & (W[:, 1] != W[:, 2]) & (W[:, 0] != W[:, 2])
    return V, W[ok], np.where(ok)[0]


def _octree(tlo, thi, lo, hi, leaf=None):
    leaf = leaf or MAX_LEAF
    nodes, lists = [], []

    def rec(idx, lo, hi, d):
        ov = idx[((tlo[idx] <= hi) & (thi[idx] >= lo)).all(1)]
        if len(ov) == 0:
            return 0
        me = len(nodes)
        nodes.append(None)
        first = len(lists)
        if len(ov) <= leaf or d >= MAX_DEPTH:
            lists.extend(ov.tolist())
            if len(lists) > 4000000 or len(nodes) > 400000:
                raise MemoryError("octree too large")
            nodes[me] = (len(ov), first, [0] * 8)
            return me
        m = (lo + hi) / 2
        ch = []
        for k in range(8):
            a, b = lo.copy(), hi.copy()
            for ax in range(3):
                if k >> ax & 1:
                    a[ax] = m[ax]
                else:
                    b[ax] = m[ax]
            ch.append(rec(ov, a, b, d + 1))
        nodes[me] = (0, first, ch)
        return me

    rec(np.arange(len(tlo)), lo, hi, 0)
    return nodes, lists


def build(verts, tris, flags=None, hashes=None, bounds=None):
    """verts Nx3, tris Mx3 (index < 65536). flags / hashes optional per-triangle arrays; by default triangles facing up
    (normal.y > 0.7) are floor / road and the others wall."""
    V = np.asarray(verts, np.float32).reshape(-1, 3)
    T = np.asarray(tris, np.int64).reshape(-1, 3)
    if len(V) > 65535:
        raise ValueError("collision mesh has more than 65535 vertices (%d)" % len(V))
    A, B, C = (V[T[:, i]].astype(np.float64) for i in range(3))
    n = np.cross(B - A, C - A)
    ln = np.linalg.norm(n, axis=1)
    n = n / np.maximum(ln, 1e-20)[:, None]
    if flags is None:
        flags = np.where(n[:, 1] > 0.7, FLOOR_FLAG, WALL_FLAG)
    if hashes is None:
        hashes = np.where(n[:, 1] > 0.7, HASH_ROAD, HASH_WALL)
    tv = V[T].astype(np.float64)
    tlo, thi = tv.min(1), tv.max(1)
    if bounds is None:
        lo, hi = V.min(0).astype(np.float64), V.max(0).astype(np.float64)
    else:
        lo, hi = np.asarray(bounds[0], np.float64), np.asarray(bounds[1], np.float64)
    leaf = MAX_LEAF
    while True:
        try:
            nodes, lists = _octree(tlo, thi, lo, hi, leaf)
            if len(nodes) <= 65535:
                break
        except MemoryError:
            pass
        leaf *= 2                      # the child indices are 16 bit: fewer, larger leaves for very big collision meshes
    vb = np.concatenate([V, np.ones((len(V), 1), np.float32)], 1).astype(EN + "f4").tobytes()
    tb = bytearray()
    for i in range(len(T)):
        tb += struct.pack(EN + "HHHHI", T[i, 0], T[i, 1], T[i, 2], int(flags[i]), int(hashes[i]) & 0xFFFFFFFF)
    pb = np.concatenate([n.astype(np.float32), np.zeros((len(T), 1), np.float32)], 1).astype(EN + "f4").tobytes()
    nb = bytearray()
    for cnt, first, ch in nodes:
        nb += struct.pack(EN + "II8H", cnt, first, *ch)          # u32 count, u32 first (a u16 pair would put the count in the wrong half on big endian)
    lb = np.asarray(lists, EN + "u2").tobytes()
    # every section starts on a 16 byte boundary (the original files pad them; the planes are float4 and are read with aligned loads)
    offs, pos, blocks = [], 0x50, []
    for blk in (vb, bytes(tb), pb, bytes(nb), lb):
        blk = blk + b"\0" * ((-len(blk)) % 16)
        offs.append(pos)
        blocks.append(blk)
        pos += len(blk)
    offs.append(pos)
    vb, tb, pb, nb, lb = blocks
    name = NAME.ljust(0x30, b"\0")
    head = struct.pack(EN + "II4I6f6I", TAG, VERSION, len(V), len(T), len(nodes), len(lists), *lo.astype("f4"), *hi.astype("f4"), *offs)
    head = head.ljust(0x50, b"\0")
    return head + vb + tb + pb + nb + lb + name


def parse(body):
    """Returns dict(verts, tris, flags, hashes, planes, nodes) from a COLI body."""
    u = lambda o: struct.unpack_from(EN + "I", body, o)[0]
    nv, nt, nn, nl = u(8), u(12), u(16), u(20)
    offs = [u(0x30 + 4 * i) for i in range(6)]
    V = np.frombuffer(body, EN + "f4", nv * 4, offs[0]).reshape(-1, 4)[:, :3]
    R = np.frombuffer(body, EN + "u4", nt * 3, offs[1]).reshape(-1, 3)
    tri = np.stack([R[:, 0] & 0xFFFF, R[:, 0] >> 16, R[:, 1] & 0xFFFF], 1)
    return dict(verts=V, tris=tri, flags=R[:, 1] >> 16, hashes=R[:, 2], planes=np.frombuffer(body, EN + "f4", nt * 4, offs[2]).reshape(-1, 4),
                nodes=np.frombuffer(body, EN + "u2", nn * 12, offs[3]).reshape(-1, 12), lists=np.frombuffer(body, EN + "u2", nl, offs[4]),
                bounds=np.frombuffer(body, EN + "f4", 6, 0x18))


def read_obj(path):
    """Positions and triangles (fan-triangulated) of an OBJ file."""
    P, T = [], []
    for line in open(path, encoding="utf-8", errors="replace"):
        w = line.split()
        if not w:
            continue
        if w[0] == "v":
            P.append([float(x) for x in w[1:4]])
        elif w[0] == "f":
            ix = [int(t.split("/")[0]) for t in w[1:]]
            ix = [i - 1 if i > 0 else len(P) + i for i in ix]
            for k in range(1, len(ix) - 1):
                T.append([ix[0], ix[k], ix[k + 1]])
    return np.array(P, np.float64).reshape(-1, 3), np.array(T, np.int64).reshape(-1, 3)


def write_obj(path, d):
    with open(path, "w") as f:
        for v in d["verts"]:
            f.write("v %.6f %.6f %.6f\n" % tuple(v))
        for t, fl in zip(d["tris"], d["flags"]):
            f.write("f %d %d %d\n" % (t[0] + 1, t[1] + 1, t[2] + 1))


def _chunks(zif):
    o, out = 4, []
    while o + 16 <= len(zif):
        tag = bytes(zif[o:o + 4])
        size, s2, marker = struct.unpack_from(EN + "III", zif, o + 4)
        if marker != 0x44332211 or size < 16:
            break
        out.append((tag, size, s2, marker, bytes(zif[o + 16:o + size])))
        o += size
    return out


def find_coli(zif):
    for tag, _, _, _, body in _chunks(zif):
        if tag == b"COLI":
            return body
    return None


def replace_coli(zif, body):
    """Return the PC .zif with its COLI chunk replaced by a new COLI body (from build())."""
    out = bytearray(4)
    found = False
    for tag, size, s2, marker, data in _chunks(zif):
        if tag == b"COLI":
            found = True
            end = struct.unpack_from(EN + "I", body, 0x30 + 20)[0] + len(NAME)
            data = body + b"\0" * ((-(16 + len(body))) % 0x80)
            size, s2 = 16 + len(data), end
        out += tag + struct.pack(EN + "III", size, s2, marker) + data
    if not found:
        raise ValueError("this .zif has no COLI chunk - is it a PC track?")
    out[0:4] = struct.pack(EN + "I", len(out) - 4)
    return bytes(out)
