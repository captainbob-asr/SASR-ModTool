"""Re-import edited OBJ models into a mobile (iOS / Android) .sif/.sig racer or object file.

Works on the OBJ files that `sif-export` writes for these files (<name>_treeNN.obj, objects named <mesh>_<branch>):
  * same vertex count as the export: positions, normals and UVs that changed are written back IN PLACE
    (static meshes: the .sig vertex buffer; skinned meshes: position / normal in the .sif, UV in the .sig; skin weights stay as they are);
  * a different vertex count: a STATIC mesh made of ONE primitive is rebuilt from the OBJ faces (new vertex + index buffers are appended
    to the .sig and the primitive's records are pointed at them). Skinned meshes must keep their vertex count.
"""
import glob
import os
import re
import struct

import numpy as np

from . import sif as S
from . import sifpc
from .sifwiiimport import _parse_obj


def _align(b, n=16):
    while len(b) % n:
        b.append(0)


def _rebuild_static(sig, F_patch, base, p, faces, GL):
    """Append new vertex / index data for static primitive p; returns a log line."""
    src = p.mob_src
    stride, uvo = src["stride"], src["uvo"]
    verts, tris, index = [], [], {}
    if not faces:                                          # this primitive got no faces: leave one degenerate triangle
        faces = [("", [(0, -1, -1)] * 3)]
    for _mat, corners in faces:
        ids = []
        for (vi, ti, ni) in corners:
            key = (vi, ti if uvo is not None else -1, ni)
            k = index.get(key)
            if k is None:
                k = len(verts)
                index[key] = k
                verts.append(key)
            ids.append(k)
        for j in range(1, len(ids) - 1):
            tris += [ids[0], ids[j], ids[j + 1]]
    if not 0 < len(verts) < 65536:
        raise ValueError("a mesh needs 1..65535 vertices (got %d)" % len(verts))
    old = np.frombuffer(bytes(sig), np.uint8, count=stride * src["vc"], offset=src["vo"]).reshape(src["vc"], stride)
    col = old[:, 24:28][0].tobytes() if stride in (28, 36) and len(old) else b"\xff\xff\xff\xff"
    buf = np.zeros((len(verts), stride), np.uint8)
    P, N, U = GL["v"], GL["vn"], GL["vt"]
    for k, (vi, ti, ni) in enumerate(verts):
        buf[k, 0:12] = np.asarray(P[vi], "<f4").view(np.uint8)
        n = np.asarray(N[ni] if ni >= 0 and ni < len(N) else (0, 0, 1), np.float64)
        n = n / (np.linalg.norm(n) or 1)
        buf[k, 12:24] = n.astype("<f4").view(np.uint8)
        if stride in (28, 36):
            buf[k, 24:28] = np.frombuffer(col, np.uint8)
        if uvo is not None:
            u = U[ti] if 0 <= ti < len(U) else (0.0, 0.0)
            buf[k, uvo:uvo + 8] = np.asarray(u, "<f4").view(np.uint8)
    gpu = src["gpu"]
    _align(sig)
    vo = len(sig)
    sig += buf.tobytes()
    _align(sig)
    io = len(sig)
    sig += np.asarray(tris, "<u2").tobytes()
    _align(sig)
    vs = base + src["vs"]
    struct.pack_into("<I", F_patch, vs + 0x0C, len(verts))
    struct.pack_into("<I", F_patch, vs + 0x10, vo - gpu)
    struct.pack_into("<I", F_patch, base + p.offset + 0x8C, len(tris))
    struct.pack_into("<I", F_patch, base + p.offset + 0x90, io - gpu)
    return "%d vertices, %d triangles" % (len(verts), len(tris) // 3)


def _mat_key(name):
    return re.sub(r"\.\d+$", "", re.sub(r"_\d+$", "", re.sub(r"\.\d+$", "", name or "")))


def _split_faces(prims, faces, fname, gname):
    """Give every primitive of a mesh the faces that use its material (by name, as the exporter wrote them)."""
    if len(prims) == 1:
        return [faces]
    keys = [re.sub(r"[^A-Za-z0-9_.-]+", "_", (q.material.name if q.material and q.material.name else "mat")).strip("_") for q in prims]
    if len(set(keys)) != len(keys):
        raise ValueError("%s: %s has several primitives with the same material name (%s): the faces cannot be told apart, keep the vertex count"
                         % (fname, gname, keys[0]))
    out = [[] for _ in prims]
    for f in faces:
        k = _mat_key(f[0])
        hit = [i for i, key in enumerate(keys) if key == k or key == f[0]]
        if not hit:
            raise ValueError("%s: %s uses material %r which the mesh does not have (%s)" % (fname, gname, f[0], ", ".join(keys)))
        out[hit[0]].append(f)
    return out


def import_obj(sif_path, sig_path, folder, out_sif, out_sig, all_lods=False, tol=2e-5, log=print):
    sif_buf = open(sif_path, "rb").read()
    sig_buf = open(sig_path, "rb").read()
    model = sifpc.load(sif_buf, sig_buf)
    prefixed = sifpc.is_pc(sif_buf)
    zif = bytearray(sif_buf if prefixed else b"\0\0\0\0" + sif_buf)
    sig = bytearray(sig_buf[4:] if sifpc.is_pc(sig_buf) else sig_buf)
    sig_prefix = sig_buf[:4] if sifpc.is_pc(sig_buf) else b""
    o = 4
    while True:                                           # FORE chunk start, as sifpc._fore finds it
        tag = bytes(zif[o:o + 4])
        size, _, marker = struct.unpack_from("<III", zif, o + 4)
        if marker != 0x44332211 or size < 16:
            raise ValueError("no FORE chunk")
        if tag == b"FORE":
            break
        o += size
    dbase = o + 16
    stem_re = re.compile(r"(?:_forest(\d+))?_tree(\d+)\.obj$", re.I)
    files = sorted(f for f in glob.glob(os.path.join(folder, "*.obj")) if stem_re.search(f))
    if not files:
        raise ValueError("no *_treeNN.obj files in %s" % folder)
    changed = 0
    for path in files:
        mm = stem_re.search(path)
        fo = model.forests[int(mm.group(1) or 0)]
        ti = int(mm.group(2))
        if ti >= len(fo.trees):
            raise ValueError("%s: no tree %d" % (os.path.basename(path), ti))
        base = dbase + fo.data_offset                      # F[ptr] = zif[base + ptr]
        groups = S.tree_groups(fo.trees[ti], all_lods)
        objs, GL = _parse_obj(path)                        # V flipped back (the exporter writes 1 - v for these files)
        by_bidx = {}
        for ob in objs:
            by_bidx.setdefault(ob[0], []).append(ob)
        pairs = []
        for g in groups:
            lst = by_bidx.get(g[1])
            if lst:
                pairs.append((g, lst.pop(0)))
        if not pairs:
            _fb = S.single_object_fallback(fo.trees[ti], objs, log)
            if _fb:
                groups, pairs = _fb
        if not pairs:
            raise ValueError("%s: none of its objects match this model (object names must end in the branch number of the exported ones)" % os.path.basename(path))
        nedit = 0
        for (gname, bidx, prims), (obidx, oprims) in pairs:
            total = sum(len(p.positions) for p in prims)
            if len(oprims["v"]) != total:
                if all(q.mob_src["kind"] == "static" for q in prims) and oprims["faces"]:
                    split = _split_faces(prims, oprims["faces"], os.path.basename(path), gname)
                    for q, fc in zip(prims, split):
                        log("%s: %s" % (gname, _rebuild_static(sig, zif, base, q, fc, GL)))
                    changed += 1
                    continue
                raise ValueError("%s: object %s has %d vertices, expected %d. Only static meshes can change their vertex count (skinned ones must keep it)"
                                 % (os.path.basename(path), gname, len(oprims["v"]), total))
            pos0 = 0
            for p in prims:
                n = len(p.positions)
                op = {k: (v[pos0:pos0 + n] if len(v) == total else []) for k, v in oprims.items()}
                pos0 += n
                s = getattr(p, "mob_src", None)
                if s is None:
                    raise ValueError("not a mobile model")
                newP = np.asarray(op["v"], np.float64)
                for i in np.where(np.abs(newP - np.asarray(p.positions, np.float64)).max(1) > tol)[0]:
                    if s["kind"] == "skin":
                        zo = base + s["a"] + 32 * i
                        zif[zo:zo + 12] = newP[i].astype("<f4").tobytes()
                    else:
                        so = s["vo"] + i * s["stride"]
                        sig[so:so + 12] = newP[i].astype("<f4").tobytes()
                    nedit += 1
                if p.normals is not None and len(op["vn"]) == n:
                    nv = np.asarray(op["vn"], np.float64)
                    ln = np.linalg.norm(nv, axis=1, keepdims=True)
                    ln[ln == 0] = 1
                    nv = nv / ln
                    on = np.asarray(p.normals, np.float64)
                    lo = np.linalg.norm(on, axis=1, keepdims=True)
                    lo[lo == 0] = 1
                    for i in np.where(np.abs(nv - on / lo).max(1) > 2e-3)[0]:
                        if s["kind"] == "skin":
                            zo = base + s["a"] + 32 * i + 16
                            zif[zo:zo + 12] = nv[i].astype("<f4").tobytes()
                        else:
                            so = s["vo"] + i * s["stride"] + 12
                            sig[so:so + 12] = nv[i].astype("<f4").tobytes()
                        nedit += 1
                if p.uvs is not None and len(op["vt"]) == n and s["uvo"] is not None:
                    uv = np.asarray(op["vt"], np.float64)
                    for i in np.where(np.abs(uv - np.asarray(p.uvs, np.float64)).max(1) > 2e-4)[0]:
                        so = s["vo"] + i * s["stride"] + s["uvo"]
                        sig[so:so + 8] = uv[i].astype("<f4").tobytes()
                        nedit += 1
        if nedit:
            log("%s: %d vertex value(s) rewritten" % (os.path.basename(path), nedit))
            changed += nedit
    open(out_sif, "wb").write(bytes(zif if prefixed else zif[4:]))
    open(out_sig, "wb").write(sig_prefix + bytes(sig))
    return changed
