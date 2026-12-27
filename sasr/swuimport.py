"""Wii U (.cpu.swu / .gpu.swu) model re-import.

replace_geometry() rewrites the vertex / index data of one model record from lists of triangle meshes ("groups", one per primitive of
the model).  The record's CPU data keeps its size and layout (primitive / vertex declaration / material objects stay), only the
vertex counts, buffer offsets, index ranges, bounds boxes and the record's GPU size change; the GPU region is rebuilt and the
.gpu.swu is re-laid out behind it.

Vertex layout written (as in the original avatar mesh): stream 0 = position (float4, w = 1), stream 1 = normal (float4, w = 1) and
tangent (float4), stream 2 = colour (RGBA8) + UV (half2).  Index buffer = 16-bit big endian, local to the primitive.

EXPERIMENTAL: checked by decoding the result again, never in the game.  The data in front of the vertex buffers (the 61-entry
tables and the per-primitive blocks of the avatar mesh) is left untouched.
"""
import os
import re
import struct

import numpy as np

from . import fbxread, swu

ALIGN = 0x100


def _up(n, a=ALIGN):
    return (n + a - 1) // a * a


def tangents(P, N, UV, tris):
    """per-vertex tangent (xyz, w = handedness) from UV derivatives; zero tangent where the UVs are degenerate."""
    T = np.zeros_like(P, np.float64)
    B = np.zeros_like(P, np.float64)
    p0, p1, p2 = P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]]
    u0, u1, u2 = UV[tris[:, 0]], UV[tris[:, 1]], UV[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0
    d1, d2 = u1 - u0, u2 - u0
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) > 1e-12
    r = np.where(ok, 1.0 / np.where(ok, det, 1), 0.0)[:, None]
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * r
    b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * r
    for k in range(3):
        np.add.at(T, tris[:, k], t)
        np.add.at(B, tris[:, k], b)
    T = T - N * (T * N).sum(1, keepdims=True)
    ln = np.linalg.norm(T, axis=1, keepdims=True)
    T = np.where(ln > 1e-9, T / np.maximum(ln, 1e-12), 0)
    w = np.where((np.cross(N, T) * B).sum(1) < 0, -1.0, 1.0)
    return np.concatenate([T, w[:, None]], 1).astype(np.float32)


def replace_geometry(pkg, rec, groups, log=print, zero_tangent=False):
    """pkg: swu.Package, rec: model record, groups: list of dict(pos (n,3), nrm (n,3), uv (n,2), col (n,4) 0..1, tris (m,3)).
    -> (new cpu bytes, new gpu bytes).  The number of groups is made equal to the model's number of primitives."""
    m = pkg.model(rec)
    prims = m.prims
    if not prims:
        raise swu.SwuError("model has no primitives")
    k = len(prims)
    groups = list(groups)
    while len(groups) > k:                                   # surplus groups are merged into the last primitive
        a, b = groups[-2], groups[-1]
        groups[-2:] = [dict(pos=np.concatenate([a["pos"], b["pos"]]), nrm=np.concatenate([a["nrm"], b["nrm"]]),
                            uv=np.concatenate([a["uv"], b["uv"]]), col=np.concatenate([a["col"], b["col"]]),
                            tris=np.concatenate([a["tris"], b["tris"] + len(a["pos"])]))]
    while len(groups) < k:                                   # missing ones: one degenerate triangle
        z = np.zeros((3, 3), np.float32)
        groups.append(dict(pos=z, nrm=z + [0, 1, 0], uv=np.zeros((3, 2), np.float32), col=np.ones((3, 4), np.float32),
                           tris=np.array([[0, 1, 2]])))
    for g in groups:
        if len(g["pos"]) > 65535:
            raise swu.SwuError("a primitive has more than 65535 vertices (%d)" % len(g["pos"]))
    p0 = prims[0]
    sets = {tuple(b["obj"] for b in p["streams"]) + (p["ib"]["obj"],) for p in prims}
    if len(sets) != 1:
        raise swu.SwuError("this model keeps its primitives in %d separate vertex buffer sets; only models with one set can be replaced "
                           "(the avatar mesh, the skeleton, the rc_avatar* and the missile models)" % len(sets))
    vb = p0["streams"]
    attrs = m.attributes(p0["decl"])
    for a in attrs:
        if a["sem"] not in (0, 1, 2, 3, 4) or a["stream"] >= len(vb):
            raise swu.SwuError("vertex attribute (semantic %d) not supported by the importer" % a["sem"])
    ib = p0["ib"]

    P = np.concatenate([g["pos"] for g in groups]).astype(np.float32)
    nv = len(P)
    bufs = [np.zeros((nv, b["stride"]), np.uint8) for b in vb]
    idx_all, vstarts, istarts, bounds = [], [], [], []
    v = 0
    for g in groups:
        n = len(g["pos"])
        N = np.asarray(g["nrm"], np.float64)
        N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        if zero_tangent:
            tan = np.tile(np.array([0, 0, 0, -1], np.float32), (n, 1))
        else:
            tan = tangents(np.asarray(g["pos"], np.float64), N, np.asarray(g["uv"], np.float64), g["tris"])
        col = np.clip(np.rint(np.asarray(g["col"]) * 255), 0, 255).astype(np.uint8)
        for a in attrs:
            sem, fmt, nc, st, off = a["sem"], a["fmt"], a["ncomp"], a["stream"], a["offset"]
            if sem == 0:
                val = np.ones((n, nc), np.float64)
                val[:, :min(nc, 3)] = np.asarray(g["pos"], np.float64)[:, :min(nc, 3)]
            elif sem == 1:
                val = np.ones((n, nc), np.float64)
                val[:, :min(nc, 3)] = N[:, :min(nc, 3)]
            elif sem == 4:
                val = np.zeros((n, nc), np.float64)
                val[:, :min(nc, 4)] = tan[:, :min(nc, 4)]
            elif sem == 2:
                val = col[:, :nc]
            else:
                val = np.zeros((n, nc), np.float64)
                val[:, :min(nc, 2)] = np.asarray(g["uv"], np.float64)[:, :min(nc, 2)]
            if sem == 2:
                raw = np.ascontiguousarray(val.astype(np.uint8))
            elif fmt == 5:
                raw = np.frombuffer(np.ascontiguousarray(val.astype(">f4")).tobytes(), np.uint8).reshape(n, nc * 4)
            elif fmt == 4:
                raw = np.frombuffer(np.ascontiguousarray(val.astype(">f2")).tobytes(), np.uint8).reshape(n, nc * 2)
            else:
                raise swu.SwuError("attribute format %d not supported by the importer" % fmt)
            bufs[st][v:v + n, off:off + raw.shape[1]] = raw
        vstarts.append(v)
        flat = np.asarray(g["tris"], np.int64).reshape(-1)
        if idx_all:                                                    # the game starts every primitive's indices on a multiple of 16
            pad = -sum(len(i) for i in idx_all) % 16
            if pad:
                idx_all[-1] = np.concatenate([idx_all[-1], np.zeros(pad, np.int64)])
        istarts.append(sum(len(i) for i in idx_all))
        idx_all.append(flat)
        lo, hi = np.asarray(g["pos"])[:, :3].min(0), np.asarray(g["pos"])[:, :3].max(0)
        bounds.append(np.concatenate([(lo + hi) / 2, (hi - lo) / 2]).astype(np.float32))
        v += n
    ibuf = np.concatenate(idx_all).astype(">u2")

    # ---- GPU region ------------------------------------------------------------------------------------------------------------
    old_gpu = bytes(pkg.gpu[rec["gpu"]:rec["gpu"] + rec["gsize"]])
    first = min([b["off"] for b in vb] + [ib["off"]])
    region = bytearray(old_gpu[:first])
    offs = []
    for arr in bufs + [ibuf]:
        region.extend(b"\0" * (_up(len(region)) - len(region)))
        offs.append(len(region))
        region.extend(arr.tobytes())
    region.extend(b"\0" * (_up(len(region)) - len(region)))
    new_gsize = len(region)

    # ---- CPU record ------------------------------------------------------------------------------------------------------------
    cpu = bytearray(pkg.cpu)
    base = rec["off"]

    def put(o, val):
        struct.pack_into(">I", cpu, base + o, val & 0xFFFFFFFF)

    for bf, cnt, off in [(b, nv, o) for b, o in zip(vb, offs)] + [(ib, len(ibuf), offs[-1])]:
        put(bf["obj"] + 0xC, cnt)
        put(bf["obj"] + 0x18, off)
    for p, g, vs, is_, bd, ix in zip(prims, groups, vstarts, istarts, bounds, idx_all):
        put(p["rec"], vs)
        put(p["rec"] + 4, is_)
        mo = p["mesh"]
        for j in range(6):
            struct.pack_into(">f", cpu, base + mo + 4 * j, float(bd[j]))
        put(mo + 0x1C, len(g["tris"]) * 3)
        oldn = p["nvert"]
        for o in range(0x24, 0x40, 4):                                 # the vertex count sits at different words in different primitives
            if struct.unpack_from(">I", cpu, base + mo + o)[0] == oldn:
                put(mo + o, len(g["pos"]))
    delta = new_gsize - rec["gsize"]
    put(0x10, new_gsize)
    put(0x14, struct.unpack_from(">I", cpu, base + 0x14)[0] + delta)
    new_gpu = bytes(pkg.gpu[:rec["gpu"]]) + bytes(region) + bytes(pkg.gpu[rec["gpu"] + rec["gsize"]:])
    log("%s: %d primitives, %d vertices, %d indices, GPU data %d -> %d bytes" % (
        m.name.split("|")[-1], k, nv, len(ibuf), rec["gsize"], new_gsize))
    return bytes(cpu), new_gpu


# ---------------------------------------------------------------------------------------------------------------------------------
def _sample(img, uv):
    """bilinear, wrapped sampling of an RGBA uint8 image; uv in FBX convention (v up)."""
    h, w = img.shape[:2]
    x = (uv[:, 0] % 1.0) * w - 0.5
    y = ((1.0 - uv[:, 1]) % 1.0) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    g = lambda xx, yy: img[yy % h, xx % w].astype(np.float32) / 255.0
    return (g(x0, y0) * (1 - fx) * (1 - fy) + g(x0 + 1, y0) * fx * (1 - fy) + g(x0, y0 + 1) * (1 - fx) * fy + g(x0 + 1, y0 + 1) * fx * fy)


DEFAULT_SPLIT = (("body",), ("shoes",), ("trousers",), ("shirt",), ())      # () = everything else


def groups_from_fbx(path, nprims, split=DEFAULT_SPLIT, fit=None, log=print, alpha_cut=0.3):
    """Bake an FBX (bind pose, world space) to vertex-coloured groups.  Colours are sampled from each material's diffuse texture
    (looked up next to the FBX); triangles whose texture is transparent are dropped.  split: tuples of mesh-name keywords, one per
    primitive, the last () takes the rest.  fit: (min xyz, max xyz) of the model being replaced -> the FBX is scaled uniformly to the
    same height and centred on x / z."""
    from PIL import Image
    folder = os.path.dirname(os.path.abspath(path))
    sc = fbxread.Scene(open(path, "rb").read())
    imgs = {}

    def tex(fn):
        if fn not in imgs:
            p = os.path.join(folder, fn)
            imgs[fn] = np.array(Image.open(p).convert("RGBA")) if os.path.exists(p) else None
        return imgs[fn]

    meshes = sc.meshes()
    allp = np.concatenate([m["pos"] for m in meshes])
    lo, hi = allp.min(0), allp.max(0)
    s, shift = 1.0, np.zeros(3)
    if fit is not None:
        flo, fhi = np.asarray(fit[0], float), np.asarray(fit[1], float)
        s = (fhi[1] - flo[1]) / max(hi[1] - lo[1], 1e-9)
        shift = np.array([(flo[0] + fhi[0]) / 2 - s * (lo[0] + hi[0]) / 2, flo[1] - s * lo[1], (flo[2] + fhi[2]) / 2 - s * (lo[2] + hi[2]) / 2])
        log("FBX %.3f x %.3f x %.3f scaled by %.4f to height %.3f" % (*(hi - lo), s, fhi[1] - flo[1]))
    out = [[] for _ in range(nprims)]
    for m in meshes:
        key = m["name"].lower()
        gi = nprims - 1
        for i, kws in enumerate(split[:nprims]):
            if kws and any(kw in key for kw in kws):
                gi = i
                break
        tris, corners = m["tris"], m["tris"].reshape(-1)
        vi = m["vidx"][corners]
        nrm = m["normal"][corners] if m["normal"] is not None else np.zeros((len(corners), 3))
        uv = m["uv"][corners] if m["uv"] is not None else np.zeros((len(corners), 2))
        col = np.ones((len(corners), 4), np.float32)
        for mi, mat in enumerate(m["materials"]):
            sel = np.repeat(m["polymat"][m["tri_poly"]] == mi, 3)
            if not sel.any():
                continue
            tx = sc.material_textures(mat)
            fn = tx.get("DiffuseColor") or (next(iter(tx.values())) if tx else None)
            img = tex(fn) if fn else None
            if img is not None:
                col[sel] = _sample(img, uv[sel])
        keep = (col.reshape(-1, 3, 4)[:, :, 3].max(1) >= alpha_cut)
        P = m["pos"][vi] * s + shift
        # weld identical corners
        key_arr = np.concatenate([np.rint(P * 1e5), np.rint(nrm * 1e3), np.rint(uv * 1e4)], 1).astype(np.int64)
        uniq, first, inv = np.unique(key_arr, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        T = inv.reshape(-1, 3)[keep]
        used = np.unique(T)
        remap = np.zeros(len(uniq), np.int64)
        remap[used] = np.arange(len(used))
        sel_v = first[used]
        out[gi].append(dict(pos=P[sel_v], nrm=nrm[sel_v], uv=uv[sel_v], col=col[sel_v], tris=remap[T]))
        log("  %-34s -> primitive %d: %d vertices, %d triangles%s" % (m["name"][:34], gi, len(used), len(T),
                                                                       "" if keep.all() else " (%d transparent dropped)" % int((~keep).sum())))
    groups = []
    for parts in out:
        if not parts:
            z = np.zeros((3, 3), np.float32)
            groups.append(dict(pos=z, nrm=z + [0, 1, 0], uv=np.zeros((3, 2), np.float32), col=np.ones((3, 4), np.float32), tris=np.array([[0, 1, 2]])))
            continue
        v0 = 0
        g = dict(pos=[], nrm=[], uv=[], col=[], tris=[])
        for p in parts:
            for kx in ("pos", "nrm", "uv", "col"):
                g[kx].append(p[kx])
            g["tris"].append(p["tris"] + v0)
            v0 += len(p["pos"])
        groups.append({kx: np.concatenate(v) for kx, v in g.items()})
    return groups


def import_fbx(cpu_path, gpu_path, fbx_path, model="avatarmesh", out_prefix=None, fit=True, log=print):
    pkg = swu.Package(open(cpu_path, "rb").read(), open(gpu_path, "rb").read())
    recs = [r for r in pkg.of_type(swu.MODEL) if pkg.name(r).split("|")[-1].replace(".model", "").endswith(model)]
    if len(recs) != 1:
        raise swu.SwuError("model %r matches %d records" % (model, len(recs)))
    rec = recs[0]
    m = pkg.model(rec)
    old = np.concatenate([m.read(p)["pos"][:, :3] for p in m.prims])
    groups = groups_from_fbx(fbx_path, len(m.prims), fit=(old.min(0), old.max(0)) if fit else None, log=log)
    cpu, gpu = replace_geometry(pkg, rec, groups, log=log, zero_tangent=True)
    out_prefix = out_prefix or cpu_path[:-len(".cpu.swu")] if cpu_path.endswith(".cpu.swu") else cpu_path
    oc, og = out_prefix + "_new.cpu.swu", out_prefix + "_new.gpu.swu"
    open(oc, "wb").write(cpu)
    open(og, "wb").write(gpu)
    # verify: parse again and decode the model
    p2 = swu.Package(cpu, gpu)
    r2 = [r for r in p2.of_type(swu.MODEL) if p2.name(r) == pkg.name(rec)][0]
    m2 = p2.model(r2)
    tot = 0
    for p in m2.prims:
        d = m2.read(p)
        assert d["tri"].max() < p["nvert"], "index out of range"
        tot += len(d["tri"])
    log("re-read OK: %d primitives, %d triangles -> %s, %s" % (len(m2.prims), tot, os.path.basename(oc), os.path.basename(og)))
    return oc, og


# ---------------------------------------------------------------------------------------------------------------------------------
# OBJ re-import
def _read_mtl(path):
    """{material name: diffuse texture path} from a .mtl (map_Kd)."""
    out = {}
    if not os.path.exists(path):
        return out
    cur = None
    for line in open(path, errors="replace"):
        t = line.strip().split(None, 1)
        if len(t) < 2:
            continue
        if t[0] == "newmtl":
            cur = t[1].strip()
        elif t[0] == "map_Kd" and cur:
            out[cur] = os.path.normpath(os.path.join(os.path.dirname(path), t[1].strip().split()[-1].replace("\\", "/")))
    return out


DEFAULT_OBJ_MAP = {"body": 0, "shoes": 1, "trousers": 2, "shirt": 3, "*": 4}        # as for the FBX import


def parse_map(text):
    """'body=0, shoes=prim1, shirt=2' -> {'body': 0, 'shoes': 1, 'shirt': 2} (keys are matched as parts of object / material names)."""
    out = {}
    for item in re.split(r"[,;]", text or ""):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError("mapping item %r: use name=primN" % item.strip())
        k, v = item.split("=", 1)
        m = re.fullmatch(r"\s*(?:prim)?(\d+)\s*", v)
        if not m:
            raise ValueError("mapping item %r: the target must be a primitive number (0, 1, prim2...)" % item.strip())
        out[k.strip().lower()] = int(m.group(1))
    return out


def groups_from_obj(path, nprims, old=None, log=print, alpha_cut=0.3, mapping=None):
    """Read an OBJ written by swu-extract (or edited in Blender and exported again) into one group per primitive.

    Objects / groups named prim0, prim1... go to that primitive (anything else is numbered in order of appearance; groups beyond the
    model's primitive count are merged into the last one).  Faces may be triangles, quads or n-gons.  Vertex colours, in this order:
    r g b after the xyz of a "v" line, else the diffuse texture of the face's material (mtl map_Kd, sampled with the UVs), else the colour of
    the nearest vertex of the model being replaced (old = list of dict(pos, col) per primitive), else white."""
    from PIL import Image
    folder = os.path.dirname(os.path.abspath(path))
    V, VC, VT, VN = [], [], [], []
    parts = []                                       # [(name, [(face corner tuples, material)])]
    mtllib, mats = {}, {}
    cur = None

    def start(name):
        nonlocal cur
        cur = (name, [])
        parts.append(cur)

    for line in open(path, errors="replace"):
        t = line.split()
        if not t or t[0].startswith("#"):
            continue
        k = t[0]
        if k == "v":
            V.append([float(x) for x in t[1:4]])
            VC.append([float(x) for x in t[4:7]] if len(t) >= 7 else None)
        elif k == "vt":
            VT.append([float(t[1]), float(t[2]) if len(t) > 2 else 0.0])
        elif k == "vn":
            VN.append([float(x) for x in t[1:4]])
        elif k in ("g", "o"):
            start(t[1] if len(t) > 1 else "prim%d" % len(parts))
        elif k == "mtllib" and len(t) > 1:
            mtllib.update(_read_mtl(os.path.join(folder, " ".join(t[1:]))))
        elif k == "usemtl" and len(t) > 1:
            mats["cur"] = t[1]
        elif k == "f":
            if cur is None:
                start("prim0")
            idx = []
            for c in t[1:]:
                a = (c.split("/") + ["", ""])[:3]
                vi = int(a[0])
                vi = vi - 1 if vi > 0 else len(V) + vi
                ti = (int(a[1]) - 1 if int(a[1]) > 0 else len(VT) + int(a[1])) if a[1] else -1
                ni = (int(a[2]) - 1 if int(a[2]) > 0 else len(VN) + int(a[2])) if a[2] else -1
                idx.append((vi, ti, ni))
            for j in range(1, len(idx) - 1):
                cur[1].append(((idx[0], idx[j], idx[j + 1]), mats.get("cur")))
    if not V or not parts:
        raise ValueError("%s has no geometry" % os.path.basename(path))
    log("  OBJ objects/groups: %s" % ", ".join("%s (%d faces)" % (n, len(f)) for n, f in parts if f))
    log("  OBJ materials: %s" % (", ".join(sorted({m for _n, f in parts for _t, m in f if m})) or "none"))
    if not mapping and nprims == 5 and not any(re.match(r"prim\d+", n) for n, f in parts if f):
        mapping = dict(DEFAULT_OBJ_MAP)
        log("  no prim0..prim4 names and no --map: using the avatar default %s" % ", ".join("%s=%d" % kv for kv in mapping.items()))
    if mapping:
        regrouped = {}
        for name, faces in parts:
            for tri, mat in faces:
                tgt = None
                for key, pi in mapping.items():                  # a part name wins over a material name
                    if key != "*" and key in name.lower():
                        tgt = pi
                        break
                if tgt is None and mat:
                    for key, pi in mapping.items():
                        if key != "*" and key in mat.lower():
                            tgt = pi
                            break
                if tgt is None and "*" in mapping:                  # everything else
                    tgt = mapping["*"]
                regrouped.setdefault("prim%d" % tgt if tgt is not None else name, []).append((tri, mat))
        parts = list(regrouped.items())
    V = np.array(V, np.float64)
    VT = np.array(VT, np.float64).reshape(-1, 2) if VT else np.zeros((0, 2))
    VN = np.array(VN, np.float64).reshape(-1, 3) if VN else np.zeros((0, 3))
    has_vc = all(c is not None for c in VC)
    VCa = np.array(VC, np.float64) if has_vc else None
    imgs = {}
    ncorner = sum(3 * len(f) for _n, f in parts)
    used_vt = {ti for _n, f in parts for tri, _m in f for (_v, ti, _n2) in tri if ti >= 0}
    # swu-extract gives models without UVs (the avatar body) one generated UV per triangle corner; those carry no information: the
    # corners are welded by position and normal again, the UVs are dropped and no texture is sampled
    first = open(path, errors="replace").readline()
    box_uv = bool(used_vt) and len(used_vt) >= 0.9 * ncorner and first.startswith("#") and ".model" in first      # only for swu-extract's own files
    if box_uv:
        log("  the OBJ's UVs are one per triangle corner (generated box projection): ignored, vertices welded by position")

    def tex(fn):
        if fn not in imgs:
            imgs[fn] = np.array(Image.open(fn).convert("RGBA")) if fn and os.path.exists(fn) else None
        return imgs[fn]

    slot = {}
    nxt = 0
    for name, faces in parts:
        if not faces:
            continue
        m = re.match(r"prim(\d+)", name)
        if m:
            slot[name] = int(m.group(1))
        else:
            while nxt in slot.values():
                nxt += 1
            slot[name] = nxt
    out = [[] for _ in range(nprims)]
    for name, faces in parts:
        if not faces:
            continue
        gi = min(slot[name], nprims - 1)
        corners = {}
        pos, nrm, uv, col, tris = [], [], [], [], []
        for (tri, mat) in faces:
            row = []
            for (vi, ti, ni) in tri:
                key = (vi, -1 if box_uv else ti, ni, mat if not box_uv else None)
                if key not in corners:
                    corners[key] = len(pos)
                    pos.append(V[vi])
                    nrm.append(VN[ni] if ni >= 0 and ni < len(VN) else np.array([0.0, 1.0, 0.0]))
                    uv.append([VT[ti][0], 1.0 - VT[ti][1]] if (0 <= ti < len(VT) and not box_uv) else [0.0, 0.0])
                    c = None
                    if has_vc:
                        c = np.append(VCa[vi], 1.0)
                    col.append(c)
                row.append(corners[key])
            tris.append(row)
        pos, nrm, uv = np.array(pos), np.array(nrm), np.array(uv)
        tris = np.array(tris, np.int64)
        colors = np.ones((len(pos), 4), np.float32)
        need = np.array([c is None for c in col])
        for i, c in enumerate(col):
            if c is not None:
                colors[i] = c
        if need.any():
            for (vi, ti, ni, mat), i in corners.items():
                if not need[i]:
                    continue
                img = tex(mtllib.get(mat)) if mat else None
                if img is not None:
                    colors[i] = _sample(img, uv[i:i + 1])[0]
                    need[i] = False
        if need.any() and old is not None and gi < len(old) and len(old[gi]["pos"]):
            op, oc = old[gi]["pos"][:, :3], old[gi]["col"]
            q = pos[need]
            for s0 in range(0, len(q), 512):
                d = ((q[s0:s0 + 512, None, :] - op[None, :, :]) ** 2).sum(2)
                colors[np.flatnonzero(need)[s0:s0 + 512]] = oc[d.argmin(1)]
            need[:] = False
        keep = colors[tris].reshape(len(tris), 3, 4)[:, :, 3].max(1) >= alpha_cut
        if not keep.all():
            log("  %s: %d transparent triangles dropped" % (name, int((~keep).sum())))
        tris = tris[keep]
        degenerate = (tris[:, 0] == tris[:, 1]) | (tris[:, 1] == tris[:, 2]) | (tris[:, 0] == tris[:, 2])
        tris = tris[~degenerate]
        if not len(tris):
            continue
        used = np.unique(tris)
        remap = np.zeros(len(pos), np.int64)
        remap[used] = np.arange(len(used))
        out[gi].append(dict(pos=pos[used], nrm=nrm[used], uv=uv[used], col=colors[used], tris=remap[tris]))
        log("  %-20s -> primitive %d: %d vertices, %d triangles" % (name[:20], gi, len(used), len(tris)))
    groups = []
    for parts_ in out:
        if not parts_:
            z = np.zeros((3, 3), np.float32)
            groups.append(dict(pos=z, nrm=z + [0, 1, 0], uv=np.zeros((3, 2), np.float32), col=np.ones((3, 4), np.float32), tris=np.array([[0, 1, 2]])))
            continue
        v0 = 0
        g = dict(pos=[], nrm=[], uv=[], col=[], tris=[])
        for p in parts_:
            for kx in ("pos", "nrm", "uv", "col"):
                g[kx].append(p[kx])
            g["tris"].append(p["tris"] + v0)
            v0 += len(p["pos"])
        groups.append({kx: np.concatenate(v) for kx, v in g.items()})
    return groups


def _find_model(pkg, model):
    key = model.lower()
    exact = [r for r in pkg.of_type(swu.MODEL) if swu._safe(pkg.name(r).split("|")[-1].replace(".model", "")).lower() == swu._safe(key).lower()]
    recs = exact or [r for r in pkg.of_type(swu.MODEL) if pkg.name(r).split("|")[-1].replace(".model", "").lower().endswith(key)]
    if len(recs) != 1:
        names = sorted({pkg.name(r).split("|")[-1].replace(".model", "")[-40:] for r in pkg.of_type(swu.MODEL)})
        raise swu.SwuError("model %r matches %d records (models: %s)" % (model, len(recs), ", ".join(names)))
    return recs[0]


def import_obj(cpu_path, gpu_path, obj_path, model=None, out_prefix=None, fit=False, log=print, mapping=None):
    """Replace a model of a Wii U .cpu.swu/.gpu.swu pair with an (edited) OBJ -> <out>_new.cpu.swu / <out>_new.gpu.swu.
    model: part of the model name; default = the OBJ's file name (as written by swu-extract), else the avatar mesh."""
    pkg = swu.Package(open(cpu_path, "rb").read(), open(gpu_path, "rb").read())
    stem = os.path.splitext(os.path.basename(obj_path))[0]
    if model is None:
        try:
            rec = _find_model(pkg, stem)
        except swu.SwuError:
            rec = _find_model(pkg, "avatarmesh")
    else:
        rec = _find_model(pkg, model)
    m = pkg.model(rec)
    old = []
    for p in m.prims:
        d = m.read(p)
        old.append(dict(pos=d["pos"], col=d["colour"] if d["colour"] is not None else np.ones((len(d["pos"]), 4), np.float32)))
    log("replacing %s (%d primitives) with %s" % (m.name.split("|")[-1], len(m.prims), os.path.basename(obj_path)))
    if isinstance(mapping, str):
        mapping = parse_map(mapping)
    groups = groups_from_obj(obj_path, len(m.prims), old=old, log=log, mapping=mapping)
    if fit:
        allo = np.concatenate([o["pos"][:, :3] for o in old])
        allg = np.concatenate([g["pos"] for g in groups])
        lo, hi, flo, fhi = allg.min(0), allg.max(0), allo.min(0), allo.max(0)
        s = (fhi[1] - flo[1]) / max(hi[1] - lo[1], 1e-9)
        shift = np.array([(flo[0] + fhi[0]) / 2 - s * (lo[0] + hi[0]) / 2, flo[1] - s * lo[1], (flo[2] + fhi[2]) / 2 - s * (lo[2] + hi[2]) / 2])
        for g in groups:
            g["pos"] = g["pos"] * s + shift
        log("scaled by %.4f to the old model's height" % s)
    cpu, gpu = replace_geometry(pkg, rec, groups, log=log, zero_tangent=True)
    out_prefix = out_prefix or (cpu_path[:-len(".cpu.swu")] if cpu_path.endswith(".cpu.swu") else cpu_path)
    oc, og = out_prefix + "_new.cpu.swu", out_prefix + "_new.gpu.swu"
    open(oc, "wb").write(cpu)
    open(og, "wb").write(gpu)
    p2 = swu.Package(cpu, gpu)
    r2 = [r for r in p2.of_type(swu.MODEL) if p2.name(r) == pkg.name(rec)][0]
    m2 = p2.model(r2)
    tot = 0
    for p in m2.prims:
        d = m2.read(p)
        assert d["tri"].max() < p["nvert"], "index out of range"
        tot += len(d["tri"])
    log("re-read OK: %d primitives, %d triangles -> %s, %s" % (len(m2.prims), tot, os.path.basename(oc), os.path.basename(og)))
    return oc, og
