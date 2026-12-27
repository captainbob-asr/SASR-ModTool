"""Mobile track -> complete PC track: converted render geometry + generated collision (COLI), waypoint / racing line data (TRAK) and an
empty LOGC chunk.  The road is found through its asphalt materials; the racing line is walked along the road ribbon.
"""
import re
import struct

import numpy as np

from . import colibuild, mobile2pc, trakbuild

ROAD = re.compile(r"^(asphalt|brickrd)", re.I)
SOLID = re.compile(r"(asphalt|brickrd|verge|grass|sand|wall|fence|curb|kerb|tile|wood|rim|pink|ter0|soil|stand|build|bricktrim|door|window|disc|seg|tower|hash|amnky|speaker|topdr|adish|awind|^mat$)", re.I)
SKIP = re.compile(r"(sky|ballon|balloon|tree|cactus|lamp|flag|cloud|rope|star|shd|shadow|monk|sign|colr|backdrop|background|exit|arrow|grid)", re.I)


class TrackError(Exception):
    pass


def road_points(geom, step=None):
    """Points on the asphalt surface: the vertices plus a barycentric sampling of large triangles (step = sample spacing)."""
    P = []
    for V, T, name in geom:
        if not (ROAD.match(name or "") and len(T)):
            continue
        P.append(V[np.unique(T)])
        if step:
            tv = V[T]
            e = np.maximum(np.linalg.norm(tv[:, 1] - tv[:, 0], axis=1), np.linalg.norm(tv[:, 2] - tv[:, 0], axis=1))
            for k in np.where(e > step * 1.5)[0]:
                n = int(min(40, np.ceil(e[k] / step)))
                for i in range(1, n):
                    for j in range(0, n - i):
                        a, b = i / n, j / n
                        P.append((tv[k, 0] * (1 - a - b) + tv[k, 1] * a + tv[k, 2] * b)[None])
    if not P:
        raise TrackError("no asphalt road found in the mobile model")
    return np.concatenate(P)


def walk_centreline(P, start=None, reverse=False, ds=19.4, log=print, open_end=False, bridge=0):
    """Walk along the road ribbon (points P) from a start; returns centre points, widths, edge points (all N x 3 / N)."""
    P = np.asarray(P, np.float64)
    XZ = P[:, [0, 2]]
    from scipy.spatial import cKDTree
    tree = cKDTree(XZ)
    # road half width estimate: median distance from a point to the farthest point within a small radius
    if start is None:
        start = XZ[np.argmin(XZ[:, 0] + 0.001 * XZ[:, 1])]
    # initial heading: principal direction of the local points
    def local_axis(c, r):
        idx = tree.query_ball_point(c, r)
        Q = XZ[idx] - XZ[idx].mean(0)
        w, v = np.linalg.eigh(Q.T @ Q)
        return v[:, 1], XZ[idx].mean(0), len(idx)
    r0 = ds * 6
    d, c, n = local_axis(np.asarray(start), r0)
    if reverse:
        d = -d
    centres, edges = [], []
    last, hiw = None, 0.0
    c = np.asarray(c, np.float64)
    Y = P[:, 1]
    cy = float(np.median(Y[tree.query_ball_point(c, r0)])) if len(tree.query_ball_point(c, r0)) else float(Y[0])      # height of the road we are following
    ytol = ds * 1.2
    path_len = 0.0
    first = None
    lost = 0
    for step in range(int(1e5)):
        lat = np.array([-d[1], d[0]])
        # points in a slab ahead of c; widen the search over gaps in the road mesh
        sel = None
        for grow in (1.0, 2.0, 3.5, 6.0):
            idx = tree.query_ball_point(c, ds * 2.5 * grow)
            Q = XZ[idx]
            rel = Q - c
            ahead = rel @ d
            sel = (np.abs(ahead) < ds * 0.75 * grow) & (np.abs(Y[idx] - cy) < ytol * grow)       # same level only: other roads pass over / under
            if sel.sum() >= 4:
                break
        lost = lost + 1 if sel.sum() < 4 else 0
        if lost >= 3 and bridge:                        # a gap in the asphalt (plaza, tunnel, bridge deck of another material): jump to the road beyond it
            rel_all = XZ - c
            dist = np.linalg.norm(rel_all, axis=1)
            cosang = (rel_all @ d) / np.maximum(dist, 1e-9)
            ok = (dist > ds * 2.5) & (dist < ds * bridge) & (cosang > 0.75) & (np.abs(Y - cy) < ds * bridge * 0.25)
            if ok.any():
                near_ids = np.where(ok)[0]
                near_ids = near_ids[np.argsort(dist[near_ids])[:6]]
                tgt = XZ[near_ids].mean(0)
                if lost > 1:
                    del centres[-(lost - 1):], edges[-(lost - 1):]
                c = tgt - (tgt - c) / np.linalg.norm(tgt - c) * ds * 0.5
                d = (tgt - c) / np.linalg.norm(tgt - c)
                lost = 0
                continue
        if open_end and lost >= 3:                      # the road ends here (open course): drop the guessed steps and stop
            del centres[-(lost - 1):], edges[-(lost - 1):]
            break
        if sel.sum() < 4:
            if last is None:
                raise TrackError("lost the road at step %d (%.0f units)" % (step, path_len))
            lo, hi = last                               # gap in the mesh: keep going straight with the last width
            cc = c + lat * (lo + hi) / 2
            pts = None
        else:
            L = rel[sel] @ lat
            order = np.argsort(L)
            Ls_all = L[order]
            gaps = np.where(np.diff(Ls_all) > max(ds * 0.5, 1e-9))[0]
            starts = np.r_[0, gaps + 1]
            ends = np.r_[gaps, len(Ls_all) - 1]
            # the cluster of points that contains (or is nearest to) the expected road centre
            best = min(range(len(starts)), key=lambda k: 0 if Ls_all[starts[k]] <= 0 <= Ls_all[ends[k]] else min(abs(Ls_all[starts[k]]), abs(Ls_all[ends[k]])))
            keep = np.zeros(len(L), bool)
            keep[order[starts[best]:ends[best] + 1]] = True
            Ls = L[keep]
            lo, hi = Ls.min(), Ls.max()
            if last is not None and hi - lo < (last[1] - last[0]) * 0.5:     # too few points: use the previous width around the new centre
                m = (lo + hi) / 2
                lo, hi = m - (last[1] - last[0]) / 2, m + (last[1] - last[0]) / 2
            ids = np.where(sel)[0][keep]
            pts = P[np.array(idx)[ids]]
            cc = c + lat * (lo + hi) / 2
        last = (lo, hi)
        hiw = hi - lo
        e1 = c + lat * hi
        e2 = c + lat * lo
        if pts is not None:
            y1 = pts[np.argmax(L[keep]), 1]
            y2 = pts[np.argmin(L[keep]), 1]
            ym = pts[:, 1].mean()
            cy = 0.5 * cy + 0.5 * ym
        else:
            y1 = y2 = ym = centres[-1][1] if centres else 0.0
        centres.append(np.array([cc[0], ym, cc[1]]))
        edges.append((np.array([e1[0], y1, e1[1]]), np.array([e2[0], y2, e2[1]]), lo, hi))
        # advance, smoothing the heading
        nxt = cc + d * ds
        # re-centre the next position laterally using the next slab on the next iteration
        dn = nxt - c
        dn /= np.linalg.norm(dn)
        d = d * 0.6 + dn * 0.4
        d /= np.linalg.norm(d)
        c = nxt
        path_len += ds
        if first is None:
            first = cc.copy()
        elif step > 20 and np.linalg.norm(cc - first) < ds * 1.5 and path_len > ds * 40:
            break
    return centres, edges, path_len


def refine(P, centres, ds):
    """Smooth the coarse centre line with a periodic spline, resample it every ds and measure the road edges across it.
    Returns (centres, edges as (e1, e2) pairs, lap length) in the units of P."""
    from scipy.interpolate import splprep, splev
    from scipy.spatial import cKDTree
    C = np.array(centres)
    C = np.vstack([C, C[:1]])
    tck, _ = splprep([C[:, 0], C[:, 1], C[:, 2]], s=len(C) * (ds * 0.5) ** 2, per=True)
    u = np.linspace(0, 1, 20000)
    X = np.array(splev(u, tck)).T
    seg = np.linalg.norm(np.diff(X, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(seg)]
    length = float(arc[-1])
    n = max(8, int(round(length / ds)))
    t = np.linspace(0, length, n, endpoint=False)
    U = np.interp(t, arc, u)
    Q = np.array(splev(U, tck)).T
    D = np.array(splev(U, tck, der=1)).T
    D[:, 1] = 0
    D /= np.linalg.norm(D, axis=1)[:, None]
    tree = cKDTree(P[:, [0, 2]])
    out = []
    last = None
    for i in range(n):
        c, d = Q[i], D[i]
        lat = np.array([-d[2], 0.0, d[0]])
        R = (last[1] - last[0]) * 1.0 + ds * 2 if last else ds * 6
        idx = tree.query_ball_point(c[[0, 2]], max(R, ds * 3))
        rel = P[idx] - c
        sel = (np.abs(rel @ d) < ds * 0.6) & (np.abs(rel[:, 1]) < ds * 1.2)
        if sel.sum() < 3:
            lo, hi = last if last else (-ds, ds)
            out.append((c, lo, hi, c[1]))
            continue
        L = rel[sel] @ lat
        o = np.argsort(L)
        Ls = L[o]
        gaps = np.where(np.diff(Ls) > ds * 0.6)[0]
        st = np.r_[0, gaps + 1]
        en = np.r_[gaps, len(Ls) - 1]
        k = min(range(len(st)), key=lambda j: 0 if Ls[st[j]] <= 0 <= Ls[en[j]] else min(abs(Ls[st[j]]), abs(Ls[en[j]])))
        lo, hi = Ls[st[k]], Ls[en[k]]
        if last and hi - lo < (last[1] - last[0]) * 0.5:
            m = (lo + hi) / 2
            lo, hi = m - (last[1] - last[0]) / 2, m + (last[1] - last[0]) / 2
        last = (lo, hi)
        out.append((c, lo, hi, float(P[np.array(idx)[sel]][:, 1].mean())))
    centres2, edges2 = [], []
    for (c, lo, hi, y), d in zip(out, D):
        lat = np.array([-d[2], 0.0, d[0]])
        m = c + lat * (lo + hi) / 2
        m[1] = y
        centres2.append(m)
        e1 = c + lat * hi
        e2 = c + lat * lo
        e1[1] = e2[1] = y
        edges2.append((e1, e2))
    return centres2, edges2, length


def build_nodes(centres, edges, surface=None, start_xz=None, force_width=None, clip=(0.7, 1.25)):
    """Nodes in lap order (nodes[0] = start line) with smoothed road widths; surface = road points for the edge heights."""
    from scipy.ndimage import median_filter
    C = np.array(centres)
    N = len(C)
    E1 = np.array([e[0] for e in edges])
    E2 = np.array([e[1] for e in edges])
    # lateral centre (from the measured edges) and a smoothed width
    M = (E1 + E2) / 2
    w = np.linalg.norm(E1 - E2, axis=1)
    if force_width:                                         # the edge measurement failed (plazas next to the road): trust the centre line
        M = C.copy()
        w = np.full(N, float(force_width))
    med = float(np.median(w))
    w = np.clip(median_filter(w, size=7, mode="wrap"), clip[0] * med, clip[1] * med)
    if start_xz is not None:
        k = int(np.argmin(np.linalg.norm(M[:, [0, 2]] - np.asarray(start_xz)[None], axis=1)))
        M, E1, E2, w = (np.roll(a, -k, axis=0) for a in (M, E1, E2, w))
    from scipy.spatial import cKDTree
    tree = cKDTree(surface[:, [0, 2]]) if surface is not None else None
    nodes = []
    dist = 0.0
    for i in range(N):
        fw = M[(i + 1) % N] - M[i - 1]
        fw[1] = 0.0
        fw /= np.linalg.norm(fw)
        lat = np.array([-fw[2], 0.0, fw[0]])               # cross(forward, +y) for a flat road
        c = M[i]
        e1 = c + lat * w[i] / 2
        e2 = c - lat * w[i] / 2
        if tree is not None:
            for e in (e1, e2, c):
                e[1] = float(surface[tree.query(e[[0, 2]])[1], 1])
        fwd3 = M[(i + 1) % N] - M[i - 1]
        fwd3 /= np.linalg.norm(fwd3)
        lat3 = (e1 - e2) / np.linalg.norm(e1 - e2)
        up = np.cross(lat3, fwd3)
        if up[1] < 0:
            up = -up
        up /= np.linalg.norm(up)
        fwd3 = np.cross(up, lat3) * -1
        nodes.append(dict(pos=c, fwd=fwd3, up=up, width=float(w[i]), dist=dist, e1=e1, e2=e2))
        dist += float(np.linalg.norm(M[(i + 1) % N] - M[i]))
    return nodes


def solid_geometry(geom, centreline, width, solid=None, skip=None):
    """Triangles used for collision: solid-looking materials near the road."""
    from scipy.spatial import cKDTree
    tree = cKDTree(np.asarray(centreline)[:, [0, 2]])
    V, T = [], []
    off = 0
    for P, Tr, name in geom:
        nm = name or ""
        if not len(Tr) or (skip or SKIP).search(nm) or not (solid or SOLID).search(nm):
            continue
        cen = P[Tr].mean(1)
        d, _ = tree.query(cen[:, [0, 2]])
        for k in range(3):                      # big faces (houses): a triangle counts when ANY corner is near the road, not only its centre
            dk, _ = tree.query(P[Tr[:, k]][:, [0, 2]])
            d = np.minimum(d, dk)
        ok = d < width * 1.6
        if not ok.any():
            continue
        V.append(P)
        T.append(Tr[ok] + off)
        off += len(P)
    if not V:
        raise TrackError("no solid geometry near the road")
    return np.concatenate(V), np.concatenate(T)


def convert_track(sif, sig, donor_zif, donor_zig, scale=None, reverse=False, log=print, max_tex=1024, checkpoints=7):
    geom = []
    mobile2pc.convert(sif, sig, donor_zif, donor_zig, log=lambda *a: None, max_tex=max_tex, scale=1.0, collect=geom)
    P = road_points(geom, 40.0)
    coarse, _, _ = walk_centreline(road_points(geom, 150.0), ds=300.0, reverse=reverse, log=log)
    c0, e0, L0 = refine(P, coarse, 400.0)
    wm = float(np.median([np.linalg.norm(e[0] - e[1]) for e in e0]))
    if scale is None:
        scale = 35.0 / wm
    log("road width %.0f mobile units -> scale %.4f" % (wm, scale))
    ds = 19.4
    centres, edges, length = refine(P, coarse, ds / scale)
    # scale everything into PC units
    centres = [c * scale for c in centres]
    edges = [(a * scale, b * scale) for a, b in edges]
    length *= scale
    geom = []
    zif, zig = mobile2pc.convert(sif, sig, donor_zif, donor_zig, log=log, max_tex=max_tex, scale=scale, collect=geom)
    pts = road_points(geom, 8.0)
    st = [(P_[T_].mean(1).mean(0)) for P_, T_, n in geom if re.search(r"(start|grid)", n or "", re.I) and len(T_)]
    start = np.mean(st, axis=0)[[0, 2]] if st else None
    nodes = build_nodes(centres, edges, pts, start)
    log("racing line: %d waypoints, lap length %.0f units, road width %.1f" % (len(nodes), length, np.median([n["width"] for n in nodes])))
    sv, st_ = solid_geometry(geom, [n["pos"] for n in nodes], float(np.median([n["width"] for n in nodes])))
    V, W, _ = colibuild.weld(sv, st_)
    log("collision: %d vertices, %d triangles" % (len(V), len(W)))
    coli = colibuild.build(V, W)
    trak = trakbuild.build_trak(nodes, checkpoints=checkpoints)
    logc = trakbuild.build_logc()
    return compose(zif, trak, coli, logc), zig


# chunk 'RELO' bodies of the reference track (they only describe the header pointers of each chunk)
_RELO = {
    b"TRAK": (12, b"TRAK"),
    b"COLI": (0x3C, b"COLI" + b"".join(struct.pack("<II", 1, o) for o in (0x30, 0x34, 0x38, 0x3C, 0x40, 0x44))),
    b"LOGC": (0x24, b"LOGC" + b"".join(struct.pack("<II", 1, o) for o in (0x10, 0x14, 0x18))),
}


def _chunk(tag, body, used=None):
    pad = (-(16 + len(body))) % 0x80
    data = body + b"\0" * pad
    return tag + struct.pack("<III", 16 + len(data), len(body) if used is None else used, 0x44332211) + data


def _relo(tag):
    s2, body = _RELO[tag]
    return _chunk(b"RELO", body, s2)


def compose(zif, trak, coli, logc):
    """Put TRAK / COLI / LOGC around the FORE chunk of a converted track."""
    o = 4
    fore = None
    while o + 16 <= len(zif):
        tag = zif[o:o + 4]
        size, s2, marker = struct.unpack_from("<III", zif, o + 4)
        if marker != 0x44332211 or size < 16:
            break
        if tag == b"FORE":
            fore = zif[o:o + size]
            relo = zif[o + size:o + size + struct.unpack_from("<I", zif, o + size + 4)[0]]
            break
        o += size
    if fore is None:
        raise TrackError("converted model has no FORE chunk")
    coli_end = struct.unpack_from("<I", coli, 0x30 + 20)[0] + len(colibuild.NAME)
    out = (_chunk(b"TRAK", trak) + _relo(b"TRAK") + fore + relo + _chunk(b"COLI", coli, coli_end) + _relo(b"COLI")
           + _chunk(b"LOGC", logc, len(logc)) + _relo(b"LOGC"))
    return struct.pack("<I", len(out)) + out
