"""Skeletons of Sonic & All-Stars Racing Transformed (Wii U) .cpu.swu packages -> glTF.

A skeleton record (type 0x00B85A11) holds a 'SKEL' chunk: bone count, an u16 parent array (0xFFFF = root), one 4x4 world bind
matrix per bone (row vectors, translation in the last row) and the bone names as consecutive NUL terminated strings.
Animation records (type 0x0A8F3129, 'ANIM' chunk: bones, frames, 30 fps) use a bit-packed compressed stream that is not
decoded yet.
"""
import json
import os
import re
import struct

import numpy as np

from . import animexport as AE
from . import swu

SKELETON = 0x00B85A11


class Bone:
    pass


def _quat(R):
    m = R
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, s / 4]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [s / 4, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, s / 4, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, s / 4, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q, np.float64)
    return q / np.linalg.norm(q)


def parse_skeleton(d):
    """d = record bytes -> list of Bone (local TRS derived from the world bind matrices) or None."""
    k = d.find(b"SKEL")
    if k < 0:
        return None
    n = struct.unpack_from(">I", d, k + 0x0C)[0]
    if not 1 <= n <= 1024:
        return None
    # parents: u16 array of n entries, first 0xFFFF, every other entry < n
    par = None
    for o in range(k + 0x10, min(len(d) - 2 * n, k + 0x400), 2):
        a = np.frombuffer(d[o:o + 2 * n], ">u2").astype(np.int64)
        if a[0] == 0xFFFF and np.all((a[1:] < n) | (a[1:] == 0xFFFF)) and np.all(a[1:] != np.arange(1, n)):
            par = np.where(a == 0xFFFF, -1, a)
            break
    # world matrices: n x 16 floats, last column (0,0,0,1)
    M = None
    for o in range(k + 0x10, len(d) - 64 * n, 4):
        a = np.frombuffer(d[o:o + 64 * n], ">f4").reshape(n, 4, 4)
        if np.all(np.isfinite(a)) and np.abs(a[:, :, 3] - [0, 0, 0, 1]).max() < 1e-5 and np.abs(a).max() < 1e5:
            r = a[:, :3, :3].astype(np.float64)
            det = np.abs(np.linalg.det(r))
            if np.all(det > 1e-3):
                M = a.astype(np.float64)
                break
    if par is None or M is None:
        return None
    # names: n consecutive NUL terminated printable strings
    names = None
    for m in re.finditer(rb"[A-Za-z0-9_+\-.:|# ]{3,}\x00", d[k:]):
        parts = d[k + m.start():].split(b"\0")[:n]
        if len(parts) == n and all(p and re.fullmatch(rb"[ -~]+", p) for p in parts):
            names = [p.decode() for p in parts]
            break
    bones = []
    for i in range(n):
        W = M[i]
        if par[i] >= 0:
            L = W @ np.linalg.inv(M[par[i]])
        else:
            L = W
        sc = np.linalg.norm(L[:3, :3], axis=1)
        R = (L[:3, :3] / sc[:, None]).T                    # row vectors -> column convention
        b = Bone()
        b.index, b.parent = i, int(par[i])
        b.name = names[i] if names else "bone%d" % i
        b.t = L[3, :3].astype(np.float32)
        b.r = _quat(R).astype(np.float32)
        b.s = sc.astype(np.float32)
        bones.append(b)
    return bones


def export(cpu_path, gpu_path, outdir, log=print):
    cpu = open(cpu_path, "rb").read()
    gpu = open(gpu_path, "rb").read() if gpu_path and os.path.exists(gpu_path) else b""
    pk = swu.Package(cpu, gpu)                        # .cpu.swu (Wii U) and .cpu.sp3 (PS3) share the record layout
    os.makedirs(outdir, exist_ok=True)
    out = []
    for r in pk.of_type(SKELETON):
        try:
            bones = parse_skeleton(pk.data(r))
        except Exception as ex:
            log("skeleton %d: %s" % (r["index"], ex))
            continue
        if not bones:
            continue
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", bones[0].name)[:60] or "skeleton"
        g = AE.to_gltf(bones, [], name=name)
        fn = os.path.join(outdir, "%02d_%s.gltf" % (r["index"], name))
        with open(fn, "w") as f:
            json.dump(g, f)
        out.append(fn)
        log("%s: %d bones" % (os.path.basename(fn), len(bones)))
    n_anim = len([r for r in pk.records if r["flag"] == 0x22 and r["hash"] == 0x0A8F3129])
    if n_anim:
        log("%d animation records found; their compressed key streams are not decoded yet" % n_anim)
    return out
