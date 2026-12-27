"""Skeletons of Sonic & All-Stars Racing Transformed PC .cpu.spc files -> .glb (and a text list).

A skeleton record has tag 0x00B85A11 and a 'SKEL' block at record offset 0x50:
    [0] 'SKEL' [1] size [2] counts (low 16 = bones, high 16 = extra entries) [3] bone count [4] extra count
    [5..8] offsets (relative to the field's own address): s16 parent indices (-1 = root), extra pair table,
           local transforms (48 bytes per bone: quaternion xyzw, position xyz + 1, scale xyz + 1), per-entry floats.
The bone names (null terminated) sit at the end of the record, after a table of string offsets; the first `bone count` names are the bones.
Bind pose = the local transforms; inverse bind matrices are computed from them (the file's own matrix block uses another convention).
"""
import json
import os
import re
import struct

import numpy as np

TAG_SKEL = 0x00B85A11
_IDENT = re.compile(rb"^[A-Za-z_][A-Za-z0-9_|.:\- ]*$")


def _records(cpu):
    o = 0
    while o + 12 <= len(cpu):
        tag, ver, size = struct.unpack_from("<3I", cpu, o)
        if size < 16 or o + size > len(cpu):
            break
        yield o, tag, size
        o += size


def find_skeletons(cpu):
    out = []
    for o, tag, size in _records(cpu):
        if tag != TAG_SKEL or cpu[o + 0x50:o + 0x54] != b"LEKS":
            continue
        w = struct.unpack_from("<12I", cpu, o + 0x50)
        n = w[3]
        if not 0 < n < 512:
            continue
        # offsets are relative to the address of the offset field itself
        par_o = o + 0x64 + w[5]
        tr_o = o + 0x6C + w[7]
        parents = list(struct.unpack_from("<%dh" % n, cpu, par_o))
        loc = np.array(struct.unpack_from("<%df" % (12 * n), cpu, tr_o), np.float32).reshape(n, 12)
        # names: null separated identifiers behind the offset tables - take the first position where `n` of them follow each other
        j0 = struct.unpack_from("<I", cpu, o + 0x3C)[0]
        names = []
        for j in range(j0, size - 2):
            if not (cpu[o + j - 1] == 0 and 64 < cpu[o + j] < 123):
                continue
            cand = cpu[o + j:o + size].split(b"\0")[:n]
            if len(cand) == n and all(c and _IDENT.match(c) for c in cand):
                names = [c.decode("latin1") for c in cand]
                break
        names += ["bone%d" % k for k in range(len(names), n)]
        out.append(dict(offset=o, hash=struct.unpack_from("<I", cpu, o + 0x20)[0], parents=parents, local=loc, names=names))
    return out


def _qmat(q):
    x, y, z, w = [float(v) for v in q]
    n = (x * x + y * y + z * z + w * w) ** 0.5 or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def world_matrices(sk):
    W = [None] * len(sk["parents"])

    def get(i, depth=0):
        if W[i] is None:
            f = sk["local"][i]
            M = np.eye(4)
            M[:3, :3] = _qmat(f[0:4]) * np.array(f[8:11])
            M[:3, 3] = f[4:7]
            p = sk["parents"][i]
            W[i] = M if p < 0 or p >= len(W) or depth > 512 else get(p, depth + 1) @ M
        return W[i]
    for i in range(len(W)):
        get(i)
    return W


def to_glb(sk, path):
    n = len(sk["parents"])
    W = world_matrices(sk)
    ibm = np.stack([np.linalg.inv(m).T for m in W]).astype(np.float32)     # glTF matrices are column major
    kids = [[] for _ in range(n)]
    roots = []
    for i, p in enumerate(sk["parents"]):
        (kids[p] if 0 <= p < n else roots).append(i)
    nodes = []
    for i in range(n):
        f = sk["local"][i]
        nd = {"name": sk["names"][i], "translation": [float(v) for v in f[4:7]], "rotation": [float(v) for v in f[0:4]],
              "scale": [float(v) for v in f[8:11]]}
        if kids[i]:
            nd["children"] = kids[i]
        nodes.append(nd)
    blob = ibm.tobytes()
    gltf = {"asset": {"version": "2.0", "generator": "sasr_modtool spc-skeleton"},
            "scene": 0, "scenes": [{"nodes": roots, "name": "skeleton"}], "nodes": nodes,
            "skins": [{"name": "skeleton", "joints": list(range(n)), "inverseBindMatrices": 0}],
            "buffers": [{"byteLength": len(blob)}],
            "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(blob)}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": n, "type": "MAT4"}]}
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    data = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js \
        + struct.pack("<II", len(blob), 0x004E4942) + blob
    with open(path, "wb") as fh:
        fh.write(data)


def extract(cpu_path, out_dir, log=print):
    cpu = open(cpu_path, "rb").read()
    sks = find_skeletons(cpu)
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(cpu_path).split(".")[0]
    files = []
    for k, sk in enumerate(sks):
        root = next((sk["names"][i] for i, p in enumerate(sk["parents"]) if p < 0), "skel")
        fn = os.path.join(out_dir, "%s_skeleton%d_%08x_%s.glb" % (base, k, sk["hash"], root))
        to_glb(sk, fn)
        with open(fn[:-4] + ".txt", "w") as fh:
            for i, nm in enumerate(sk["names"]):
                fh.write("%3d  parent %3d  %s\n" % (i, sk["parents"][i], nm))
        log("%s: %d bones" % (os.path.basename(fn), len(sk["parents"])))
        files.append(fn)
    return files


# ---------------------------------------------------------------------------------------------------- skinned mesh

def _palettes(rec, W):
    """Per-segment bone palettes of a model record: [(segment number, [skeleton bone index per local skin index], matches, count)].

    The model record ends with one block per segment: `count` 4x4 inverse bind matrices (row vector convention = inv(world).T)
    followed by `count` u16 skeleton bone indices (padded to 16 bytes).  `count` is the 2nd word of the 0x0018000b descriptors
    that sit in front of the blocks.  The first block is found by looking for the first matrix that equals an inverse bind matrix."""
    u = lambda o: struct.unpack_from("<I", rec, o)[0]
    ents = [a for a in range(0x40, len(rec) - 24, 4) if u(a) == 0x0018000B and 0 < u(a + 4) < 256 and u(a + 8) < 0x100000 and u(a + 12) < 0x100000]
    if not ents:
        return []
    counts = [u(a + 4) for a in ents]
    inv = np.stack([np.linalg.inv(m).T for m in W]).reshape(len(W), 16)
    pos = None
    for off in range(ents[-1] + 24, len(rec) - 64, 4):
        m = np.frombuffer(rec, "<f4", 16, off).astype(np.float64)
        if np.isfinite(m).all() and np.abs(m).max() < 1e4 and np.abs(inv - m).max(1).min() < 2e-3:
            pos = off
            break
    if pos is None:
        return []
    out = []
    for k, c in enumerate(counts):
        if pos + c * 64 + c * 2 > len(rec):
            break
        lst = [int(v) for v in np.frombuffer(rec, "<u2", c, pos + c * 64)]
        ok = 0
        for j, b in enumerate(lst):
            if b < len(W):
                m = np.frombuffer(rec, "<f4", 16, pos + j * 64).astype(np.float64)
                ok += int(np.abs(inv[b] - m).max() < 5e-2)
        out.append((k, lst, ok, c))
        pos += c * 64 + (c * 2 + 15) // 16 * 16
    return out


def _segment_meshes(cpu, gpu, o, size):
    """[(segment number, positions, uv, indices, skin weights, skin indices, material hash)] of a model record (same decoding as spc.export_obj)."""
    from . import spc
    rec = cpu[o:o + size]
    u = lambda x: struct.unpack_from("<I", rec, x)[0]
    descs = spc._descs(rec)
    segs = spc._segments(rec, descs)
    al = spc._allocs(cpu)
    goff, alloc = al[o]
    hashes = spc._mat_hashes(rec)
    res = []
    for k, s in enumerate(segs):
        ip, iv = next(((p, v) for p, v in descs.items() if v[2] == s["idx"] and v[1] in (2, 4)), (None, None))
        if iv is None:
            continue
        starts = sorted({x["first"] for x in segs if x["idx"] == s["idx"]} | {iv[0]})
        end = starts[starts.index(s["first"]) + 1] if s["first"] in starts and starts.index(s["first"]) + 1 < len(starts) else iv[0]
        ind = np.frombuffer(gpu, "<u2" if iv[1] == 2 else "<u4", end - s["first"], goff + iv[3] + s["first"] * iv[1]).astype(np.int64)
        if len(ind) < 3:
            continue
        pv = descs[s["pos"]]
        vc = int(ind.max()) + 1
        if s["base"] + vc > pv[0]:
            continue
        P = np.ascontiguousarray(spc._stream(rec, gpu, goff, alloc, pv, s["base"], s["base"] + vc)[:, :12]).view("<f4").reshape(vc, 3)
        UV = np.zeros((vc, 2), np.float32)
        uvd = descs.get(s["uv"]) if s.get("uv") else None
        if uvd is not None and uvd[1] in (4, 8):
            UB = spc._stream(rec, gpu, goff, alloc, uvd, s["base"], s["base"] + vc)
            UV = np.ascontiguousarray(UB[:, 4:8] if uvd[1] == 8 else UB).view("<f2").reshape(vc, 2).astype(np.float32)
        S = s["w5"] + 0x20
        nv = u(S + 0x24)
        if nv < vc or s["w11"] + 0x20 + nv * 16 > len(rec) or s["w12"] + 0x20 + nv * 16 > len(rec):
            continue
        Wt = np.frombuffer(rec, "<f4", nv * 4, s["w11"] + 0x20).reshape(-1, 4)[:vc].copy()
        Ix = np.frombuffer(rec, "<u4", nv * 4, s["w12"] + 0x20).reshape(-1, 4)[:vc].copy()
        h = hashes[s["mat"]] if s["mat"] < len(hashes) else None
        res.append((k, P, UV, ind, Wt, Ix, h))
    return res


def skinned_glb(cpu, gpu, o, size, sk, path, tex_dir=None, log=print):
    """Skinned .glb of one model record + skeleton `sk`. Returns False when the record has no usable skin/palette data."""
    from . import spc
    n = len(sk["parents"])
    W = world_matrices(sk)
    pals = _palettes(cpu[o:o + size], W)
    meshes = _segment_meshes(cpu, gpu, o, size)
    if not pals or not meshes:
        return False
    mats = spc._materials(cpu)
    ibm = np.stack([np.linalg.inv(m).T for m in W]).astype(np.float32)
    kids = [[] for _ in range(n)]
    roots = []
    for i, p in enumerate(sk["parents"]):
        (kids[p] if 0 <= p < n else roots).append(i)
    nodes = []
    for i in range(n):
        f = sk["local"][i]
        nd = {"name": sk["names"][i], "translation": [float(v) for v in f[4:7]], "rotation": [float(v) for v in f[0:4]], "scale": [float(v) for v in f[8:11]]}
        if kids[i]:
            nd["children"] = kids[i]
        nodes.append(nd)
    blob = bytearray()
    views, accs, images, textures, materials, prims = [], [], [], [], [], []

    def add(data, target=None):
        blob.extend(b"\0" * (-len(blob) % 4))
        v = {"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)}
        if target:
            v["target"] = target
        views.append(v)
        blob.extend(data)
        return len(views) - 1

    def acc(data, ctype, typ, count, minmax=None, target=None):
        a = {"bufferView": add(data, target), "componentType": ctype, "count": count, "type": typ}
        if minmax:
            a["min"], a["max"] = minmax
        accs.append(a)
        return len(accs) - 1

    ibm_acc = acc(ibm.tobytes(), 5126, "MAT4", n)
    matidx = {}
    for k, P, UV, ind, Wt, Ix, h in meshes:
        lst = pals[k][1] if k < len(pals) else []
        J = np.zeros(Ix.shape, np.uint16)
        for c in range(4):
            for r in range(len(Ix)):
                if Wt[r, c] > 0 and Ix[r, c] < len(lst):
                    J[r, c] = lst[Ix[r, c]]
        Wn = Wt.copy()
        s = Wn.sum(1, keepdims=True)
        Wn = np.where(s > 0, Wn / np.where(s > 0, s, 1), np.float32([1, 0, 0, 0]))
        tri = ind[: len(ind) // 3 * 3].reshape(-1, 3)
        tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
        if h not in matidx:
            tx = mats.get(h, (None, []))[0] if h else None
            m = {"name": "mat_%08x" % h if h else "mat", "doubleSided": True, "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 1.0}}
            png = os.path.join(tex_dir, spc._safe(tx) + ".png") if tx and tex_dir else None
            if png and os.path.exists(png):
                images.append({"bufferView": add(open(png, "rb").read()), "mimeType": "image/png", "name": tx})
                textures.append({"source": len(images) - 1})
                m["pbrMetallicRoughness"]["baseColorTexture"] = {"index": len(textures) - 1}
            materials.append(m)
            matidx[h] = len(materials) - 1
        pa = acc(P.astype("<f4").tobytes(), 5126, "VEC3", len(P), [P.min(0).tolist(), P.max(0).tolist()], 34962)
        ta = acc(UV.astype("<f4").tobytes(), 5126, "VEC2", len(P), None, 34962)
        ja = acc(J.tobytes(), 5123, "VEC4", len(P), None, 34962)
        wa = acc(Wn.astype("<f4").tobytes(), 5126, "VEC4", len(P), None, 34962)
        ia = acc(tri.astype("<u4").tobytes(), 5125, "SCALAR", tri.size, None, 34963)
        prims.append({"attributes": {"POSITION": pa, "TEXCOORD_0": ta, "JOINTS_0": ja, "WEIGHTS_0": wa}, "indices": ia, "material": matidx[h]})
    nodes.append({"name": "mesh", "mesh": 0, "skin": 0})
    gltf = {"asset": {"version": "2.0", "generator": "sasr_modtool spc-skeleton"}, "scene": 0,
            "scenes": [{"nodes": roots + [n]}], "nodes": nodes,
            "skins": [{"name": "skeleton", "joints": list(range(n)), "inverseBindMatrices": ibm_acc, "skeleton": roots[0] if roots else 0}],
            "meshes": [{"name": "mesh", "primitives": prims}], "materials": materials,
            "buffers": [{"byteLength": len(blob)}], "bufferViews": views, "accessors": accs}
    if images:
        gltf["images"], gltf["textures"] = images, textures
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    blob.extend(b"\0" * (-len(blob) % 4))
    data = struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(blob)) + struct.pack("<II", len(js), 0x4E4F534A) + js \
        + struct.pack("<II", len(blob), 0x004E4942) + bytes(blob)
    with open(path, "wb") as fh:
        fh.write(data)
    log("  palettes: %s" % ", ".join("%d/%d" % (p[2], p[3]) for p in pals))
    return True


def extract_skinned(cpu_path, gpu_path, out_dir, log=print):
    """One skinned .glb per model record that has a skin (weights + palettes) and a matching skeleton. Returns the files written."""
    import tempfile
    from . import spc
    cpu, gpu = open(cpu_path, "rb").read(), open(gpu_path, "rb").read()
    sks = [s for s in find_skeletons(cpu) if len(s["parents"]) > 1]
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.basename(cpu_path).split(".")[0]
    tmp = tempfile.mkdtemp(prefix="spc_tex_")
    spc.export_textures(cpu, gpu, tmp, lambda *a: None)
    files = []
    for o, tag, size in spc.records(cpu):
        if tag != spc.TAG_MODEL:
            continue
        best = None
        for sk in sks:
            pals = _palettes(cpu[o:o + size], world_matrices(sk))
            sc = sum(p[2] for p in pals)
            if pals and (best is None or sc > best[0]):
                best = (sc, sk)
        if best is None or best[0] == 0:
            continue
        fn = os.path.join(out_dir, "%s_skinned_%x.glb" % (base, o))
        if skinned_glb(cpu, gpu, o, size, best[1], fn, tmp, log):
            log("%s: skeleton %08x (%d bones)" % (os.path.basename(fn), best[1]["hash"], len(best[1]["parents"])))
            files.append(fn)
    return files
