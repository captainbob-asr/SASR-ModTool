"""Mesh decimation (quadric error half-edge collapses) that keeps UV seams, borders and skin weights intact.

Vertices are the split vertices of a primitive (position + normal + UV + skin).  Only edges whose two end points are not shared with
any differently attributed vertex (no seam / border) are collapsed; the surviving end point keeps its own attributes, so UVs, normals
and bone weights are never blended.
"""
import heapq

import numpy as np


def _plane_quadrics(P, T):
    a, b, c = P[T[:, 0]], P[T[:, 1]], P[T[:, 2]]
    n = np.cross(b - a, c - a)
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-12
    n[ok] /= ln[ok, None]
    n[~ok] = 0
    d = -np.einsum("ij,ij->i", n, a)
    p = np.concatenate([n, d[:, None]], 1)
    w = ln * 0.5
    return p[:, :, None] * p[:, None, :] * w[:, None, None]


def decimate(P, T, target_tris, protect=None, uv=None, skin_key=None, max_cost=None):
    """Return (new triangle array, kept vertex mask).  P (n,3) positions, T (m,3) triangles.

    protect: optional bool array (n) of vertices that must not move or vanish.
    uv: (n,2) optional, used to prefer collapses between vertices with similar UVs.
    skin_key: (n,) optional integer key; edges between different keys are not collapsed.
    """
    P = np.asarray(P, np.float64)
    T = np.asarray(T, np.int64).reshape(-1, 3).copy()
    n = len(P)
    if len(T) <= target_tris:
        return T, np.ones(n, bool)
    Qt = _plane_quadrics(P, T)
    Q = np.zeros((n, 4, 4))
    for k in range(3):
        np.add.at(Q, T[:, k], Qt)
    # seam / border detection
    key = {}
    for i, p in enumerate(np.round(P, 5).tolist()):
        key.setdefault(tuple(p), []).append(i)
    locked = np.zeros(n, bool)
    for grp in key.values():
        if len(grp) > 1:
            for i in grp:
                locked[i] = True
    edge_count = {}
    for t in T.tolist():
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            e = (a, b) if a < b else (b, a)
            edge_count[e] = edge_count.get(e, 0) + 1
    for (a, b), c in edge_count.items():
        if c != 2:
            locked[a] = locked[b] = True
    if protect is not None:
        locked |= np.asarray(protect, bool)
    alive_t = np.ones(len(T), bool)
    vt = [set() for _ in range(n)]
    for i, t in enumerate(T.tolist()):
        for v in t:
            vt[v].add(i)
    alive_v = np.ones(n, bool)
    nbr = [set() for _ in range(n)]
    for t in T.tolist():
        for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0])):
            nbr[a].add(b)
            nbr[b].add(a)
    uvs = None if uv is None else np.asarray(uv, np.float64)
    sk = None if skin_key is None else np.asarray(skin_key)
    scale = float(np.linalg.norm(P.max(0) - P.min(0))) or 1.0

    def cost(u, v):
        """Cost of removing u by moving it into v."""
        if locked[u] or (sk is not None and sk[u] != sk[v]):
            return None
        q = Q[u] + Q[v]
        h = np.append(P[v], 1.0)
        c = float(h @ q @ h)
        if uvs is not None:
            c += float(np.linalg.norm(uvs[u] - uvs[v])) * scale * scale * 1e-4
        return max(c, 0.0)

    def flips(u, v):
        for ti in vt[u]:
            if not alive_t[ti] or v in T[ti]:
                continue
            t = T[ti]
            a, b, c = P[t]
            n0 = np.cross(b - a, c - a)
            t2 = np.where(t == u, v, t)
            a, b, c = P[t2]
            n1 = np.cross(b - a, c - a)
            l0, l1 = np.linalg.norm(n0), np.linalg.norm(n1)
            if l0 > 1e-14 and (l1 < 1e-14 or np.dot(n0, n1) / (l0 * l1) < 0.3):
                return True
        return False

    heap = []
    ver = np.zeros(n, np.int64)
    for u in range(n):
        for v in nbr[u]:
            c = cost(u, v)
            if c is not None:
                heapq.heappush(heap, (c, u, v, ver[u], ver[v]))
    tris = int(alive_t.sum())
    while tris > target_tris and heap:
        c, u, v, vu, vv = heapq.heappop(heap)
        if not alive_v[u] or not alive_v[v] or ver[u] != vu or ver[v] != vv:
            continue
        if max_cost is not None and c > max_cost:
            break
        if flips(u, v):
            continue
        # collapse u -> v
        for ti in list(vt[u]):
            if not alive_t[ti]:
                continue
            if v in T[ti]:
                alive_t[ti] = False
                tris -= 1
                for x in T[ti]:
                    vt[x].discard(ti)
            else:
                T[ti] = np.where(T[ti] == u, v, T[ti])
                vt[v].add(ti)
        vt[u].clear()
        alive_v[u] = False
        Q[v] += Q[u]
        for x in nbr[u]:
            nbr[x].discard(u)
            if x != v:
                nbr[x].add(v)
                nbr[v].add(x)
        nbr[u].clear()
        ver[v] += 1
        for x in list(nbr[v]):
            ver[x] += 0
            for a, b in ((v, x), (x, v)):
                cc = cost(a, b)
                if cc is not None:
                    heapq.heappush(heap, (cc, a, b, ver[a], ver[b]))
    return T[alive_t], alive_v


def compact(P_arrays, T, alive):
    """Drop unused vertices; returns (list of compacted arrays, remapped triangles)."""
    used = np.zeros(len(alive), bool)
    used[T.reshape(-1)] = True
    remap = -np.ones(len(alive), np.int64)
    remap[used] = np.arange(int(used.sum()))
    return [a[used] for a in P_arrays], remap[T]
