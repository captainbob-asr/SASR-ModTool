"""Build the PC track chunks TRAK (waypoint graph, racing line, checkpoints) and LOGC (item boxes / boost pads).

Reverse engineered from Samba_Easy_4p.zif. Offsets are relative to the chunk body.  TRAK body layout:

  0x00   header: tag 0x19FC0419, 8, ... N (node count) at +0x18, 1, C count at +0x20, ptrs +0x44 nodes / +0x48 racing line / +0x4C objects,
         +0x64 total length, +0x68 min y, +0x6C min x, +0x70 min z, +0x74 max x, +0x78 max z, +0x80 max y, hash/constants (copied)
  nodes  N x 0xB0: position, forward, up (vec4, w = 0), 0x40 byte name, +0x70 distance along the lap, 0x00111001, 1, 1,
         +0x80 pointer to the neighbour window, +0x84 pointer to the cross-section record, +0x90 pointer to an attached object (or 0), +0x94 its count,
         +0x9C..0xA4 = 0xFF
  cross-section records N x 0x110: forward, left edge, right edge, two inner points (at 'fr' and '1-fr' of the width), forward,
         dot(forward, centre), fr, 1-fr, node offset, next node offset, speed hint, width, 6, ptr to the 6 sample points across the road, 0, ptr to end,
         1, 0, 6 sample points, then (B pointer, index of this node in the racing line)
  neighbour table: 16 byte entries (pointer to a cross-section record, or an object)
  racing line: 0x20 byte header (N, pointer to the entries, 1, 0xF, lap length) + N x 0x40 (two points, 4 floats, link to a cross-section record,
         speed hint, three floats) ordered by distance
  objects: C x 0x60 (position, forward, up, type flags, width, node offset, sub index, distance, 0, 0.65): type 1 = start line, 0x11 = checkpoint.
"""
import math
import struct

EN = "<"          # byte order of the chunk bodies ("<" PC, ">" Wii; set by wiitrackbuild)

import numpy as np

TAG = 0x19FC0419
HASH = 0x72A0994B
NODE_SZ, SEG_SZ, RL_SZ, OBJ_SZ = 0xB0, 0x110, 0x40, 0x60
NODE0 = 0xE0
LANE = 9.0                     # the inner points sit this far from each edge


def _v4(v):
    return struct.pack(EN + "4f", float(v[0]), float(v[1]), float(v[2]), 0.0)


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else v


# starting grid of the Wii tracks (measured on RouletteTest): 4 rows 15 units apart, the first 16 units behind the start line, two cars per row, staggered;
# lateral offsets in units, positive = left (cross(up, forward)), kept inside the road
GRID_BACK = (16.0, 31.0, 46.0, 61.0)
GRID_LAT = ((13.8, -3.9), (5.3, -12.2), (13.8, -3.9), (5.3, -12.2))


def _at_distance(nodes, L, d):
    """position / forward / up / width / nearest node index at lap distance d (the nodes are in lap order, closed loop)."""
    D = np.array([n["dist"] for n in nodes] + [L])
    d = d % L
    i = int(np.clip(np.searchsorted(D, d, side="right") - 1, 0, len(nodes) - 1))
    a, b = nodes[i], nodes[(i + 1) % len(nodes)]
    t = (d - D[i]) / max(D[i + 1] - D[i], 1e-9)
    lerp = lambda k: (1 - t) * np.asarray(a[k], np.float64) + t * np.asarray(b[k], np.float64)
    return lerp("pos"), _unit(lerp("fwd")), _unit(lerp("up")), float(a["width"]), (i if t < 0.5 else (i + 1) % len(nodes))


def wii_objects(nodes, cp_fracs=(0.195, 0.602, 0.856), grid_ahead=None, grid_extra=0.0):
    """Lap trigger objects the way the Wii tracks have them: the start line (kind 1), checkpoints (kind 3, sub = 1.. in driving order) and
    the 8 starting grid slots (kind 4, sub 1 = pole position). Returns dicts with node, kind, sub, pos, fwd, up, width, dist."""
    L = nodes[-1]["dist"] + float(np.linalg.norm(np.asarray(nodes[0]["pos"]) - np.asarray(nodes[-1]["pos"])))
    out = [dict(node=0, kind=1, sub=0, pos=np.asarray(nodes[0]["pos"], float), fwd=_unit(np.asarray(nodes[0]["fwd"], float)),
                up=_unit(np.asarray(nodes[0]["up"], float)), width=0.75 * float(nodes[0]["width"]), dist=0.0)]
    for k, fr in enumerate(sorted(cp_fracs)):
        pos, fwd, up, w, j = _at_distance(nodes, L, fr * L)
        out.append(dict(node=j, kind=3, sub=k + 1, pos=np.asarray(nodes[j]["pos"], float), fwd=_unit(np.asarray(nodes[j]["fwd"], float)),
                        up=_unit(np.asarray(nodes[j]["up"], float)), width=0.75 * float(nodes[j]["width"]), dist=float(nodes[j]["dist"])))
    sub = 1
    for r in range(4):
        gd = L - GRID_BACK[r] - grid_extra if grid_ahead is None else grid_ahead + GRID_BACK[3] - GRID_BACK[r]     # grid_ahead: the grid starts AFTER the line (first lap = one full circuit)
        pos, fwd, up, w, j = _at_distance(nodes, L, gd)
        side = _unit(np.cross(up, fwd))
        for lat in GRID_LAT[r]:
            out.append(dict(node=j, kind=4, sub=sub, pos=pos + side * float(np.clip(lat, -(w / 2 - 1), w / 2 - 1)), fwd=fwd, up=up, width=0.75 * w, dist=float(gd % L)))
            sub += 1
    # a node's attachment slot holds 3 pointers: spill the rest to the neighbouring node behind it
    cnt = {}
    for o in out:
        while cnt.get(o["node"], 0) >= 3:
            o["node"] = (o["node"] - 1) % len(nodes)
        cnt[o["node"]] = cnt.get(o["node"], 0) + 1
    return out


def build_trak(nodes, checkpoints=7, speed=20.0, objects=None, total_length=None, travel_fwd=False):
    """nodes: list of dicts (in lap order, nodes[0] = start line): pos, fwd, up, width (road width), dist.
    Returns the TRAK body."""
    N = len(nodes)
    seg0 = NODE0 + NODE_SZ * N
    tab0 = seg0 + SEG_SZ * N
    rl0 = tab0 + 16 * 3 * N
    obj0 = rl0 + 0x20 + RL_SZ * N
    # objects: start line + evenly spaced checkpoints
    if objects is None:
        ob = [dict(node=0, kind=1, sub=0)]
        for k in range(1, checkpoints + 1):
            ob.append(dict(node=k * N // (checkpoints + 1), kind=0x11, sub=0))
    else:
        ob = objects
    n_obj = len(ob)
    attached = {}
    for j, o in enumerate(ob):
        attached.setdefault(o["node"], []).append(j)
    total = obj0 + OBJ_SZ * n_obj
    t = bytearray(total)
    length = nodes[-1]["dist"] + (nodes[0]["pos"] - nodes[-1]["pos"]).__abs__().sum() * 0 + np.linalg.norm(np.asarray(nodes[0]["pos"]) - np.asarray(nodes[-1]["pos"]))
    P = np.array([n["pos"] for n in nodes], np.float64)
    E = []
    for n in nodes:
        fwd, up = _unit(np.asarray(n["fwd"], np.float64)), _unit(np.asarray(n["up"], np.float64))
        lat = _unit(np.cross(fwd, up))
        c = np.asarray(n["pos"], np.float64)
        w = float(n["width"])
        if "e1" in n:                                  # real road edges (left = +cross(forward, up) side)
            E.append((np.asarray(n["e1"], np.float64), np.asarray(n["e2"], np.float64)))
        else:
            E.append((c + lat * w / 2, c - lat * w / 2))
    Ea = np.array([e for pair in E for e in pair]).reshape(-1, 2, 3)
    mn, mx = Ea.reshape(-1, 3).min(0), Ea.reshape(-1, 3).max(0)
    # ---- header
    struct.pack_into(EN + "II", t, 0, TAG, 8)
    struct.pack_into(EN + "IIII", t, 0x18, N, 1, n_obj, 0)
    struct.pack_into(EN + "III", t, 0x44, NODE0, rl0, obj0)
    struct.pack_into(EN + "f6f", t, 0x64, total_length if total_length else length + 2 * (length / N), mn[1], mn[0], mn[2], mx[0], mx[2], 0.0)
    struct.pack_into(EN + "f", t, 0x80, mx[1])
    for o in (0x84, 0x94, 0xA4):
        struct.pack_into(EN + "I", t, o, HASH)
    # ---- nodes, cross-sections, neighbour table
    seg_ptr = lambda i: seg0 + SEG_SZ * i
    for i, n in enumerate(nodes):
        fwd, up = _unit(np.asarray(n["fwd"], np.float64)), _unit(np.asarray(n["up"], np.float64))
        c = np.asarray(n["pos"], np.float64)
        e1, e2 = E[i]
        w = float(np.linalg.norm(e1 - e2))
        o = NODE0 + NODE_SZ * i
        t[o:o + 0x10] = _v4(c)
        t[o + 0x10:o + 0x20] = _v4(fwd if (i == 0 or travel_fwd) else -fwd)     # older (v6/v7 based) pipeline: the travel direction reversed for the waypoints
        t[o + 0x20:o + 0x30] = _v4(up)
        name = ("ExtraStartLineWaypoint" if i == 0 else "waypoint_0_%d" % (N - i)).encode()
        t[o + 0x30:o + 0x30 + len(name)] = name
        win = tab0 + 48 * i
        struct.pack_into(EN + "fIIIII", t, o + 0x70, n["dist"], 0x00111001, 1, 1, win, seg_ptr(i))
        if i in attached:
            struct.pack_into(EN + "II", t, o + 0x90, win + 0x10, len(attached[i]))
        t[o + 0x98:o + 0xA8] = b"\0\0\0\0" + b"\xff\0\0\0" * 3            # colour bytes: the same byte order on every platform
        prv, nxt = (i - 1) % N, (i + 1) % N
        cen = obj0 + OBJ_SZ * attached[i][0] if i in attached else seg_ptr(i)
        for k, v in enumerate((seg_ptr(prv), cen, seg_ptr(nxt))):
            struct.pack_into(EN + "I", t, win + 16 * k, v)
        for m, j in enumerate(attached.get(i, [])[1:4]):
            struct.pack_into(EN + "I", t, win + 0x10 + 4 * (m + 1), obj0 + OBJ_SZ * j)
        # cross-section record
        s = seg_ptr(i)
        fr = min(0.5, LANE / w)
        p2 = e2 + (e1 - e2) * fr
        p3 = e2 + (e1 - e2) * (1 - fr)
        t[s:s + 0x10] = _v4(fwd)
        for k, v in enumerate((e1, e2, p2, p3)):
            t[s + 0x10 + 16 * k:s + 0x20 + 16 * k] = _v4(v)
        t[s + 0x50:s + 0x60] = _v4(fwd)
        struct.pack_into(EN + "f", t, s + 0x60, float(np.dot(fwd, c)))
        struct.pack_into(EN + "ffII", t, s + 0x70, fr, 1 - fr, NODE0 + NODE_SZ * i, NODE0 + NODE_SZ * nxt)
        struct.pack_into(EN + "ffII", t, s + 0x80, speed, w, 6, s + 0xA0)
        struct.pack_into(EN + "IIII", t, s + 0x90, 0, s + 0x100, 1, 0)
        for k in range(6):
            t[s + 0xA0 + 16 * k:s + 0xB0 + 16 * k] = _v4(e2 + (e1 - e2) * (k / 5.0))
        struct.pack_into(EN + "II", t, s + 0x100, rl0, i)
    # ---- racing line (the nodes are already in lap order)
    struct.pack_into(EN + "IIIIf", t, rl0, N, rl0 + 0x20, 1, 0xF, length)
    for i, n in enumerate(nodes):
        o = rl0 + 0x20 + RL_SZ * i
        fwd, up = _unit(np.asarray(n["fwd"], np.float64)), _unit(np.asarray(n["up"], np.float64))
        lat = _unit(np.cross(fwd, up))
        c = np.asarray(n["pos"], np.float64)
        t[o:o + 0x10] = _v4(c + lat * 3.1 if travel_fwd else c - lat * 3.1)
        t[o + 0x10:o + 0x20] = _v4(c)
        struct.pack_into(EN + "ffIf", t, o + 0x20, 0.6, 0.51, seg_ptr(i), speed)
        struct.pack_into(EN + "ffff", t, o + 0x30, 0.0, float(up[0]), 0.987, 0.0)
    # ---- objects
    for j, ob_j in enumerate(ob):
        i, typ = ob_j["node"], ob_j["kind"]
        n = nodes[i]
        o = obj0 + OBJ_SZ * j
        fwd, up = _unit(np.asarray(ob_j.get("fwd", n["fwd"]), np.float64)), _unit(np.asarray(ob_j.get("up", n["up"]), np.float64))
        t[o:o + 0x10] = _v4(ob_j.get("pos", n["pos"]))
        t[o + 0x10:o + 0x20] = _v4(fwd)
        t[o + 0x20:o + 0x30] = _v4(up)
        w = ob_j["width"] if "width" in ob_j else 0.75 * float(n["width"])
        struct.pack_into(EN + "IfIIfIf", t, o + 0x30, typ, w, NODE0 + NODE_SZ * i, ob_j.get("sub", 0), ob_j.get("dist", n["dist"]), 0, 0.65)
    return bytes(t)


def build_logc():
    """An empty logic chunk (no item boxes / boost pads), like the one of a character model."""
    return struct.pack(EN + "II", 0xE4895444, 0x00010002) + struct.pack(EN + "II", 0, 0) + struct.pack(EN + "III", 0x20, 0x20, 0x20) + b"\0" * 0x30


def read_nodes(body):
    """Parse a TRAK body back into node dicts (for checking / inspection)."""
    u = lambda o: struct.unpack_from(EN + "I", body, o)[0]
    f = lambda o: struct.unpack_from(EN + "f", body, o)[0]
    N = u(0x18)
    out = []
    for i in range(N):
        o = NODE0 + NODE_SZ * i
        s = u(o + 0x84)
        e1 = np.array(struct.unpack_from(EN + "3f", body, s + 0x10))
        e2 = np.array(struct.unpack_from(EN + "3f", body, s + 0x20))
        out.append(dict(pos=np.array(struct.unpack_from(EN + "3f", body, o)), fwd=np.array(struct.unpack_from(EN + "3f", body, o + 0x10)),
                        up=np.array(struct.unpack_from(EN + "3f", body, o + 0x20)), dist=f(o + 0x70), width=float(np.linalg.norm(e1 - e2)),
                        name=bytes(body[o + 0x30:o + 0x50]).split(b"\0")[0].decode()))
    return out
