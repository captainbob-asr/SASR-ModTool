"""Generated UVs for meshes whose file stores none (all-zero UVs, e.g. the Transformed avatar body).

The game never textures these (they are vertex coloured), so there are no 'real' UVs to export.  So that the OBJ opens in Blender
with a usable UV map, a box projection is generated: each triangle is projected along the axis its normal points along, scaled
by the segment's largest extent into 0..1.  The UVs are per triangle corner (separate `vt` lines), so no vertices are split.
"""
import numpy as np


def box_uv(P, tris):
    """P (n,3) positions, tris (m,3) vertex indices (0-based) -> (m,3,2) float32 UV per triangle corner."""
    P = np.asarray(P, np.float64)
    t = np.asarray(tris, np.int64).reshape(-1, 3)
    if not len(t):
        return np.zeros((0, 3, 2), np.float32)
    a, b, c = P[t[:, 0]], P[t[:, 1]], P[t[:, 2]]
    n = np.abs(np.cross(b - a, c - a))
    ax = np.argmax(n, axis=1)
    lo = P.min(0)
    ext = max(float((P.max(0) - lo).max()), 1e-9)
    pairs = np.array([[1, 2], [0, 2], [0, 1]])
    out = np.zeros((len(t), 3, 2), np.float32)
    rows = np.arange(len(t))
    for corner in range(3):
        pt = P[t[:, corner]]
        out[:, corner, 0] = (pt[rows, pairs[ax, 0]] - lo[pairs[ax, 0]]) / ext
        out[:, corner, 1] = (pt[rows, pairs[ax, 1]] - lo[pairs[ax, 1]]) / ext
    return out
