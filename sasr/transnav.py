"""Transformed (PC) navigation file (.navpc): waypoint graph, racing lines, track markers.

KSIF container: chunks [type, chunk size, data size, 0x44332211] + data; the navigation chunk is 'TRAK' (0x4B415254).  Inside the data all pointers
are offsets from the start of the data.  Layout after SlLib's Navigation / NavWaypoint / NavWaypointLink / NavRacingLine(Seg) / NavTrackMarker (version 9):
  header: name hash, version, remapped, counts (verts, normals, tris, waypoints, racing lines, markers, traffic x3, errors, spatial groups, starts, pad),
          pointers (verts, normals, tris, waypoints, racing lines, markers, ..., spatial groups, starts), total track distance, lowest, bounds ...
  waypoint 0xB0: pos, dir, up (float3 + pad), name[0x40], track dist 0x70, flags 0x74, n to 0x78, n from 0x7C, to-link pointer array 0x80, from-link array 0x84
  link 0xA0: normal, right, left, limit left/right, plane, scalars, from ptr 0x78, to ptr 0x7C, length 0x80, width 0x84, cross section, racing line refs
  racing line 0x20: segment count, segment array, looping, permissions (0x8 plane, 0x10 car, 0x20 boat), length, base time; segment 0x40: line point, safe point, ..., link ptr 0x28
  track marker 0x60: pos, dir, up, type 0x30 (2 checkpoint, 3 start line, 5 grid), radius, waypoint ptr, value, track dist, linked marker, flags (0x8 plane, 0x10 car, 0x20 boat), text
"""
import struct

import numpy as np

TAG_NAV = 0x4B415254


class NavError(Exception):
    pass


def chunks(d):
    o, out = 0, {}
    while o + 16 <= len(d):
        t, size, used, mark = struct.unpack_from("<4I", d, o)
        if mark != 0x44332211 or size < 16:
            break
        out.setdefault(t, d[o + 16:o + 16 + used])
        o += size
    return out


def _f3(b, o):
    return np.array(struct.unpack_from("<3f", b, o), float)


def parse(d):
    ch = chunks(d)
    if TAG_NAV not in ch:
        raise NavError("no navigation chunk in this file")
    b = ch[TAG_NAV]
    u = lambda o: struct.unpack_from("<I", b, o)[0]
    ver = u(4)
    if ver < 9:
        raise NavError("navigation version %d is not supported (need 9)" % ver)
    nwp, nrl, nmk = u(0x18), u(0x1C), u(0x20)
    nsg, nst = u(0x34), u(0x38)
    pwp, prl, pmk, pst = u(0x4C), u(0x50), u(0x54), u(0x6C)
    nav = dict(version=ver, total=struct.unpack_from("<f", b, 0x70)[0], bounds=struct.unpack_from("<4f", b, 0x74))
    W = []
    index = {pwp + i * 0xB0: i for i in range(nwp)}
    for i in range(nwp):
        o = pwp + i * 0xB0
        W.append(dict(i=i, pos=_f3(b, o), dir=_f3(b, o + 16), up=_f3(b, o + 32), name=b[o + 0x30:o + 0x70].split(b"\0")[0].decode("latin-1"),
                      dist=struct.unpack_from("<f", b, o + 0x70)[0], flags=u(o + 0x74), perm=u(o + 0x9C), nto=u(o + 0x78), nfrom=u(o + 0x7C),
                      pto=u(o + 0x80), pfrom=u(o + 0x84), to=[], frm=[]))
    links = {}

    def link(a):
        if a not in links:
            links[a] = dict(addr=a, fr=index.get(u(a + 0x78)), to=index.get(u(a + 0x7C)), length=struct.unpack_from("<f", b, a + 0x80)[0],
                            width=struct.unpack_from("<f", b, a + 0x84)[0], left=_f3(b, a + 0x20), right=_f3(b, a + 0x10), normal=_f3(b, a),
                            nrl=u(a + 0x98), prl=u(a + 0x94), rls=[])
            L = links[a]
            for k in range(L["nrl"]):
                rp, si = struct.unpack_from("<2I", b, L["prl"] + k * 0x10)
                L["rls"].append((rp, si))
        return links[a]
    for w in W:
        for k in range(w["nfrom"]):
            w["frm"].append(link(w["pfrom"] + k * 0xA0))
        for k in range(w["nto"]):
            w["to"].append(link(u(w["pto"] + 4 * k)))
    R = []
    for i in range(nrl):
        o = prl + i * 0x20
        n, p = u(o), u(o + 4)
        segs = []
        for k in range(n):
            s = p + k * 0x40
            lk = u(s + 0x28)
            segs.append(dict(line=_f3(b, s), safe=_f3(b, s + 16), link=links.get(lk), lk=lk, speed=struct.unpack_from("<f", b, s + 0x2C)[0]))
        R.append(dict(i=i, addr=o, segs=segs, looping=bool(u(o + 8)), perm=u(o + 0xC), length=struct.unpack_from("<f", b, o + 0x10)[0]))
    M = []
    for i in range(nmk):
        o = pmk + i * 0x60
        wp = index.get(u(o + 0x38))
        M.append(dict(i=i, pos=_f3(b, o), dir=_f3(b, o + 16), up=_f3(b, o + 32), type=u(o + 0x30), radius=struct.unpack_from("<f", b, o + 0x34)[0], wp=wp,
                      value=u(o + 0x3C), dist=struct.unpack_from("<f", b, o + 0x40)[0], flags=u(o + 0x4C), text=b[o + 0x50:o + 0x60].split(b"\0")[0].decode("latin-1")))
    nav.update(waypoints=W, links=list(links.values()), lines=R, markers=M, starts=nst)
    return nav
