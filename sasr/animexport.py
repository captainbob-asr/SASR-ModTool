"""Skeleton + animation clip export for .zif / .sif model files (PC, Xbox 360, PS3, Wii).

All platforms share the tree/branch layout:
  tree +0x08 branch count, +0x0C branch pointer table, +0x10 / +0x14 / +0x18 rest pose arrays (translation xyz+1,
  rotation quaternion xyzw, scale xyz+1; one entry of 4 floats per branch), +0x4C clip count, +0x50 clip table
  (entries: clip pointer, name pointer, hash).
  branch: int16 parent, first child, next sibling, flags; hash; name pointer @0xC.

Clip header: version, duration (frames), branch count, 0, extra node count, data pointer; then 4 bit channel codes per node
(1 translation, 2 rotation, 4 scale, 8 event list), then per channel a key table entry [end time, n, n segment end times].
The data pointer leads to one group per translation/rotation/scale channel: two floats (offset, range) followed by
3n+1 values per component set stored as  P0, out0, in1, P1, out1, in2, ... Pn  (cubic Hermite segments, tangents in
value units per segment).  Values are  offset + raw / max * range  with u16 raw (version 6) or u8 raw (Wii version 9).
Extra nodes (index >= branch count) are single scalar channels.
"""
import base64
import json
import math
import os
import struct

import numpy as np


class AnimError(Exception):
    pass


def _chunk_fore(buf):
    """-> (FORE data, endian char, offset of the FORE data inside buf)"""
    if buf[:4] == b"FORE":
        o, e = 0, ">"
    else:
        o = 4
        e = "<" if struct.unpack_from("<I", buf, o + 12)[0] == 0x44332211 else ">"
    while o + 16 <= len(buf):
        tag = buf[o:o + 4]
        size, _s2, marker = struct.unpack_from(e + "III", buf, o + 4)
        if marker != 0x44332211 or size < 16:
            break
        if tag == b"FORE":
            return buf[o + 16:o + size], e, o + 16
        o += size
    raise AnimError("no FORE chunk - is this a .zif / .sif?")


def _u32(F, o, e):
    return struct.unpack_from(e + "I", F, o)[0]


def _cstr(F, o):
    if not 0 < o < len(F):
        return ""
    return F[o:F.index(b"\0", o)].decode("latin1")


def forests(buf):
    """[(name, F, endian, offset of F inside the file)] for every forest in the file."""
    D, e, dbase = _chunk_fore(buf)
    nf = _u32(D, 0, e)
    out = []
    ents = [struct.unpack_from(e + "4I", D, 4 + 16 * i) for i in range(nf)]
    ends = [x[2] for x in ents[1:]] + [min(x[1] for x in ents)]
    for i, (h, nameptr, doff, goff) in enumerate(ents):
        out.append((_cstr(D, nameptr), D[doff:ends[i]], e, dbase + doff))
    return out


class Bone:
    pass


def skeleton(F, e, tree):
    nb, bp = _u32(F, tree + 8, e), _u32(F, tree + 12, e)
    rest = [np.frombuffer(F[_u32(F, tree + o, e):_u32(F, tree + o, e) + 16 * nb], e + "f4").reshape(nb, 4)
            for o in (0x10, 0x14, 0x18)]
    bones = []
    for i in range(nb):
        bo = _u32(F, bp + 4 * i, e)
        par, child, sib, flags = struct.unpack_from(e + "4h", F, bo)
        b = Bone()
        b.index, b.parent, b.child, b.sibling, b.flags = i, par, child, sib, flags
        b.name = _cstr(F, _u32(F, bo + 0xC, e))
        b.hash = _u32(F, bo + 8, e)
        b.t, b.r, b.s = rest[0][i, :3].copy(), rest[1][i].copy(), rest[2][i, :3].copy()
        bones.append(b)
    return bones


# ---------------------------------------------------------------------------------------------- clips
def _gsize(item, kind, n):
    if item == 2:
        return 8 + 2 * {9: (9 * n + 4) & ~1, 12: 12 * n + 4, 3: (3 * n + 2) & ~1}[kind]
    return {9: (8 + 9 * n + 3 + 3) & ~3, 12: 8 + 12 * n + 4, 3: (8 + 3 * n + 1 + 3) & ~3}[kind]


def decode_clip(F, e, start, nbones):
    """-> dict(duration, channels {node: {'T'|'R'|'S'|'X'|'E': ...}}, end offset)"""
    h = struct.unpack_from(e + "6I", F, start)
    ver = h[0]
    if ver == 1:
        return dict(duration=0, channels={}, end=h[5], placeholder=True, version=1)
    if ver not in (6, 9) or h[2] != nbones:
        raise AnimError("not an animation clip (version %d)" % ver)
    item = 2 if ver == 6 else 1
    nodes = h[2] + h[4]
    nw = (nodes + 7) // 8
    nibw = struct.unpack_from(e + "%dI" % nw, F, start + 24)
    nib = [(q >> (4 * k)) & 15 for q in nibw for k in range(8)][:nodes]
    tab_off = start + 24 + 4 * nw
    dp = h[5]
    tab = struct.unpack_from(e + "%dH" % ((dp - tab_off) // 2), F, tab_off)
    pos = 0
    ents = []
    for ni, v in enumerate(nib):
        for bit in (1, 2, 4, 8):
            if v & bit:
                if pos + 2 > len(tab):
                    raise AnimError("key table too short")
                n = tab[pos + 1]
                ents.append((ni, bit, tab[pos], n, list(tab[pos + 2:pos + 2 + n])))
                pos += 2 + n
    dt = (e + "u2") if item == 2 else "u1"
    top = 65535.0 if item == 2 else 255.0
    o = dp
    ch = {}
    groups = {}
    for ni, bit, x, n, times in ents:
        if bit == 8:
            ch.setdefault(ni, {})["E"] = times
            ch[ni]["Ex"] = x
            continue
        kind = 3 if ni >= nbones else (12 if bit == 2 else 9)
        comps = {12: 4, 9: 3, 3: 1}[kind]
        off, rng = struct.unpack_from(e + "2f", F, o)
        cnt = comps * (3 * n + 1)
        raw = np.frombuffer(F[o + 8:o + 8 + cnt * item], dt).astype(np.float64) / top
        val = (off + raw * rng).reshape(3 * n + 1, comps)
        key = {1: "T", 2: "R", 4: "S"}[bit] if kind != 3 else "X"
        ch.setdefault(ni, {})[key] = dict(times=[0] + times, p=val[0::3], m0=val[1::3], m1=val[2::3], x=x, bit=bit)
        groups[(ni, key)] = dict(pos=o, item=item, comps=comps, n=n, off=off, rng=rng,
                                 raw=raw.reshape(3 * n + 1, comps) * top)
        o += _gsize(item, kind, n)
    return dict(duration=h[1], channels=ch, end=o, placeholder=False, version=ver, groups=groups)


def sample(curve, t):
    ts = curve["times"]
    if t <= ts[0]:
        return curve["p"][0]
    if t >= ts[-1]:
        return curve["p"][-1]
    i = 1
    while ts[i] < t:
        i += 1
    t0, t1 = ts[i - 1], ts[i]
    s = (t - t0) / float(t1 - t0) if t1 > t0 else 1.0
    s2, s3 = s * s, s * s * s
    return ((2 * s3 - 3 * s2 + 1) * curve["p"][i - 1] + (s3 - 2 * s2 + s) * curve["m0"][i - 1]
            + (-2 * s3 + 3 * s2) * curve["p"][i] + (s3 - s2) * curve["m1"][i - 1])


def clip_table(F, e, tree):
    cnt, p = _u32(F, tree + 0x4C, e), _u32(F, tree + 0x50, e)
    out = []
    for k in range(cnt):
        out.append((_cstr(F, _u32(F, p + 12 * k + 4, e)), _u32(F, p + 12 * k, e)))
    return out


def trees_with_clips(F, e):
    nt, tp = _u32(F, 0, e), _u32(F, 4, e)
    out = []
    for i in range(nt):
        t = _u32(F, tp + 4 * i, e)
        if _u32(F, t + 0x4C, e):
            out.append((i, t))
    return out


def decode_tree(F, e, tree, log=None):
    bones = skeleton(F, e, tree)
    table = clip_table(F, e, tree)
    clips, errors = [], []
    for name, off in table:
        try:
            c = decode_clip(F, e, off, len(bones))
        except (AnimError, struct.error, ValueError) as ex:
            errors.append("%s: %s" % (name, ex))
            continue
        c["name"] = name
        clips.append(c)
    return bones, clips, errors


# ---------------------------------------------------------------------------------------------- output
def _norm_quat(q):
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    n[n == 0] = 1
    return q / n


def _frames(duration):
    return list(range(0, int(duration) + 1))


def to_gltf(bones, clips, fps=30.0, name="skeleton"):
    nodes = []
    for b in bones:
        r = _norm_quat(b.r.astype(np.float64))
        node = dict(name=b.name or ("bone%d" % b.index), translation=[float(x) for x in b.t],
                    rotation=[float(x) for x in r], scale=[float(x) for x in b.s])
        nodes.append(node)
    roots = []
    for b in bones:
        if 0 <= b.parent < len(bones):
            nodes[b.parent].setdefault("children", []).append(b.index)
        else:
            roots.append(b.index)
    blob = bytearray()
    views, accs = [], []

    def add(arr, typ, ctype=5126, minmax=False):
        data = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        while len(blob) % 4:
            blob.append(0)
        views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(data)))
        blob.extend(data)
        a = dict(bufferView=len(views) - 1, componentType=ctype, count=len(arr), type=typ)
        if minmax:
            a["min"], a["max"] = [float(arr.min())], [float(arr.max())]
        accs.append(a)
        return len(accs) - 1

    anims = []
    for c in clips:
        if c["placeholder"] or not c["channels"]:
            continue
        fr = _frames(c["duration"])
        times = np.array(fr, np.float64) / fps
        tacc = add(times, "SCALAR", minmax=True)
        samplers, channels = [], []
        for ni, chs in sorted(c["channels"].items()):
            if ni >= len(bones):
                continue
            for key, path in (("T", "translation"), ("R", "rotation"), ("S", "scale")):
                if key not in chs:
                    continue
                vals = np.array([sample(chs[key], f) for f in fr])
                if key == "R":
                    vals = _norm_quat(vals)
                    for i in range(1, len(vals)):          # keep the shortest path between neighbouring frames
                        if np.dot(vals[i], vals[i - 1]) < 0:
                            vals[i] = -vals[i]
                aid = add(vals, "VEC4" if key == "R" else "VEC3")
                samplers.append(dict(input=tacc, output=aid, interpolation="LINEAR"))
                channels.append(dict(sampler=len(samplers) - 1, target=dict(node=ni, path=path)))
        if channels:
            anims.append(dict(name=c["name"], samplers=samplers, channels=channels))
    gl = dict(asset=dict(version="2.0", generator="SASR ModTool"), scene=0,
              scenes=[dict(name=name, nodes=roots)], nodes=nodes)
    if anims:
        gl["animations"] = anims
        gl["accessors"], gl["bufferViews"] = accs, views
        gl["buffers"] = [dict(byteLength=len(blob),
                              uri="data:application/octet-stream;base64," + base64.b64encode(bytes(blob)).decode())]
    return gl


def to_json(bones, clips, forest="", tree=0):
    out = dict(forest=forest, tree=tree, fps_hint=30, bones=[dict(index=b.index, name=b.name, parent=b.parent, hash="%08X" % b.hash,
                           translation=[float(x) for x in b.t], rotation=[float(x) for x in b.r],
                           scale=[float(x) for x in b.s]) for b in bones], clips=[])
    for c in clips:
        d = dict(name=c["name"], duration_frames=c["duration"], version=c["version"], channels={})
        for ni, chs in c["channels"].items():
            for k, v in chs.items():
                if k == "Ex":
                    continue
                if k == "E":
                    d["channels"].setdefault(str(ni), {})["events"] = v
                else:
                    d["channels"].setdefault(str(ni), {})[k] = dict(
                        times=v["times"], points=np.round(v["p"], 6).tolist(),
                        out_tangents=np.round(v["m0"], 6).tolist(), in_tangents=np.round(v["m1"], 6).tolist())
        out["clips"].append(d)
    return out


def _safe(n):
    import re
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", n or "clip").strip("_") or "clip"


# ---------------------------------------------------------------------------------------------- skinned model (.glb)
def _world_matrices(nodes):
    """World matrices (row-vector convention is NOT used: plain column vectors) of glTF nodes given as T / R(xyzw) / S with parent links."""
    n = len(nodes)
    parent = [-1] * n
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent[c] = i
    W = [None] * n

    def local(nd):
        x, y, z, w = nd["rotation"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        M = np.eye(4)
        M[:3, :3] = R * np.array(nd["scale"])[None, :]
        M[:3, 3] = nd["translation"]
        return M

    def get(i):
        if W[i] is None:
            W[i] = local(nodes[i]) if parent[i] < 0 else get(parent[i]) @ local(nodes[i])
        return W[i]
    for i in range(n):
        get(i)
    return W


def collect_meshes(model, fi, ti, nbones):
    """The drawable meshes of one tree as skinned primitives: [(name, positions, normals, uvs(glTF), indices, joints(n,4), weights(n,4), material)]."""
    from . import sif as S
    t = model.forests[fi].trees[ti]
    owner = {}
    for b in t.branches:
        for m in b.meshes:
            for p in m.primitives:
                owner[id(p)] = (b.index, m)
    out = []
    for gname, bidx, prims in S.tree_groups(t, False):
        for p in prims:
            bi, mesh = owner.get(id(p), (bidx, None))
            n = len(p.positions)
            pal = list(mesh.bone_indices) if mesh is not None else []
            wii_slots = getattr(p, "wii_src", None) is not None and p.skin is not None
            if wii_slots and (not pal or int(np.asarray(p.skin[:, 0, 1]).max()) >= len(pal)):
                # Wii: the skin index is a slot of the game's own blended-matrix array (more slots than palette bones), not a palette
                # entry, and that table is not in the file -> bind each vertex to the nearest bones instead
                from .sifpcimport import _auto_weights
                ids, wts = _auto_weights(np.asarray(p.positions, np.float64), t)
                J = np.asarray(ids, np.int64)
                W = np.asarray(wts, np.float64)
            elif p.skin is not None and pal:
                w = np.asarray(p.skin[:, :, 0], np.float64) / 255.0
                ix = np.asarray(p.skin[:, :, 1], np.int64)
                J = np.array([[pal[k] if k < len(pal) and pal[k] < nbones else bi for k in row] for row in ix], np.int64)
                tot = w.sum(1, keepdims=True)
                tot[tot == 0] = 1
                W = w / tot
                W[(w.sum(1) == 0)] = (1, 0, 0, 0)
            else:                                     # a rigid part: it follows its own branch
                J = np.full((n, 4), bi, np.int64)
                W = np.zeros((n, 4))
                W[:, 0] = 1
            uv = None
            if p.uvs is not None:
                keep = not (getattr(p, "wii_src", None) or getattr(p, "flip_v", False))
                v = np.asarray(p.uvs, np.float64)[:, 1]
                uv = np.stack([np.asarray(p.uvs, np.float64)[:, 0], 1.0 - (v if keep else 1.0 - v)], 1)
            out.append((gname or "mesh",
                        np.asarray(p.positions, np.float64), None if p.normals is None else np.asarray(p.normals, np.float64), uv,
                        np.asarray(p.indices, np.int64).reshape(-1, 3), J, W, p.material))
    return out


def to_glb(gl, meshes, model, name="model"):
    """gl: the dict of to_gltf (skeleton nodes, maybe animations).  Adds the skinned meshes + textures and packs a binary .glb -> bytes."""
    import io
    import struct as st
    from PIL import Image
    from . import sif as S
    nodes = gl["nodes"]
    nb = len(nodes)
    blob = bytearray()
    if gl.get("buffers"):
        blob.extend(base64.b64decode(gl["buffers"][0]["uri"].split(",", 1)[1]))
    views = gl.setdefault("bufferViews", [])
    accs = gl.setdefault("accessors", [])

    def add(data, target=None):
        while len(blob) % 4:
            blob.append(0)
        v = dict(buffer=0, byteOffset=len(blob), byteLength=len(data))
        if target:
            v["target"] = target
        views.append(v)
        blob.extend(data)
        return len(views) - 1

    def acc(arr, typ, ctype, target=None, norm=False, minmax=False):
        a = dict(bufferView=add(np.ascontiguousarray(arr).tobytes(), target), componentType=ctype, count=len(arr), type=typ)
        if norm:
            a["normalized"] = True
        if minmax:
            a["min"], a["max"] = [float(x) for x in arr.min(0)], [float(x) for x in arr.max(0)]
        accs.append(a)
        return len(accs) - 1

    W = _world_matrices(nodes)
    ibm = np.stack([np.linalg.inv(m).T for m in W]).astype("<f4")          # glTF matrices are column-major
    skin = dict(joints=list(range(nb)), inverseBindMatrices=acc(ibm.reshape(-1, 16), "MAT4", 5126))
    gl["skins"] = [skin]
    images, textures, materials, meshlist = [], [], [], []
    texmap, matmap = {}, {}

    def material_of(mt):
        key = mt.offset if mt else 0
        if key in matmap:
            return matmap[key]
        md = dict(name=(mt.name if mt and mt.name else "mat%d" % len(materials)), doubleSided=True,
                  pbrMetallicRoughness=dict(metallicFactor=0.0, roughnessFactor=1.0))
        tex = mt.color_texture() if mt else None
        if tex is not None:
            if tex.offset not in texmap:
                rgba = S.decode_texture(model, tex)
                if rgba is None:
                    texmap[tex.offset] = None
                else:
                    bio = io.BytesIO()
                    Image.fromarray(rgba, "RGBA").save(bio, "PNG")
                    images.append(dict(name=os.path.splitext(tex.name or "tex")[0], mimeType="image/png", bufferView=add(bio.getvalue())))
                    textures.append(dict(source=len(images) - 1, sampler=0))
                    texmap[tex.offset] = (len(textures) - 1, bool((rgba[..., 3] < 255).any()))
            ti = texmap[tex.offset]
            if ti:
                md["pbrMetallicRoughness"]["baseColorTexture"] = dict(index=ti[0])
                if ti[1]:
                    md["alphaMode"] = "MASK"
                    md["alphaCutoff"] = 0.5
        materials.append(md)
        matmap[key] = len(materials) - 1
        return matmap[key]

    for mname, P, N, UV, I, J, Wt, mt in meshes:
        at = dict(POSITION=acc(P.astype("<f4"), "VEC3", 5126, 34962, minmax=True))
        if N is not None:
            at["NORMAL"] = acc(N.astype("<f4"), "VEC3", 5126, 34962)
        if UV is not None:
            at["TEXCOORD_0"] = acc(UV.astype("<f4"), "VEC2", 5126, 34962)
        at["JOINTS_0"] = acc(J.astype("<u2"), "VEC4", 5123, 34962)
        q = np.rint(Wt * 255).astype(np.int64)
        q[np.arange(len(q)), q.argmax(1)] += 255 - q.sum(1)
        at["WEIGHTS_0"] = acc(q.astype("u1"), "VEC4", 5121, 34962, norm=True)
        ia = acc(I.reshape(-1).astype("<u4"), "SCALAR", 5125, 34963)
        meshlist.append(dict(name=mname, primitives=[dict(attributes=at, indices=ia, material=material_of(mt))]))
    if meshlist:
        gl["meshes"] = meshlist
        if images:
            gl["images"], gl["textures"], gl["samplers"] = images, textures, [dict(magFilter=9729, minFilter=9987, wrapS=10497, wrapT=10497)]
        gl["materials"] = materials
        first = len(nodes)
        for i, m in enumerate(meshlist):
            nodes.append(dict(name=m["name"], mesh=i, skin=0))
        gl["scenes"][0]["nodes"] = list(gl["scenes"][0]["nodes"]) + list(range(first, len(nodes)))
    while len(blob) % 4:
        blob.append(0)
    gl["buffers"] = [dict(byteLength=len(blob))]
    js = json.dumps(gl, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    return st.pack("<III", 0x46546C67, 2, total) + st.pack("<II", len(js), 0x4E4F534A) + js + st.pack("<II", len(blob), 0x004E4942) + bytes(blob)



def export(path, outdir, fps=30.0, with_json=True, log=print, split=False):
    """Export every tree that carries animation clips: <outdir>/<forest>_tree<N>.gltf (+ .json).

    split=True: the rig and the animations as SEPARATE files: <base>_rig.gltf (skeleton / bind pose only) and one <base>_anim_<clip>.gltf per clip
    (the same skeleton nodes + that one animation, so they import onto the rig; anim-import accepts them too).  The .json still has everything."""
    with open(path, "rb") as fh:
        buf = fh.read()
    os.makedirs(outdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(path))[0]
    written = []
    model = None                                                  # the mesh (.zig / .sig beside it) for the .glb files
    gpu = os.path.splitext(path)[0] + (".zig" if path.lower().endswith(".zif") else ".sig")
    if os.path.exists(gpu):
        try:
            from . import sif as _S
            model = _S.load(buf, open(gpu, "rb").read())
        except Exception as ex:                                   # rig-only .glb then
            log("note: the model could not be loaded (%s): the .glb files will hold the skeleton only" % ex)
    else:
        log("note: %s not found: the .glb files hold the skeleton only (no mesh)" % os.path.basename(gpu))
    fidx = -1
    for fname, F, e, _base in forests(buf):
        fidx += 1
        for ti, t in trees_with_clips(F, e):
            bones, clips, errors = decode_tree(F, e, t)
            base = "%s_tree%d" % (stem if len(forests(buf)) == 1 else fname or stem, ti)
            if split:
                outs = [(base + "_rig", [])]
                used = set()
                for c in clips:
                    if c["placeholder"] or not c["channels"]:
                        continue
                    n = _safe(c["name"])
                    while n in used:
                        n += "_"
                    used.add(n)
                    outs.append(("%s_anim_%s" % (base, n), [c]))
            else:
                outs = [(base, clips)]
            meshes = []
            if model is not None:
                try:
                    meshes = collect_meshes(model, fidx, ti, len(bones))
                except Exception as ex:
                    log("note: meshes of tree %d skipped (%s)" % (ti, ex))
            for fn, cl in outs:
                if not (split and fn.endswith("_rig")):             # the rig is written as .glb below
                    gp = os.path.join(outdir, fn + ".gltf")
                    with open(gp, "w") as fh:
                        json.dump(to_gltf(bones, cl, fps, fn), fh)
                    written.append(gp)
            glbs = [(base + "_rig", [])] if split else []
            glbs.append((base + ("_model_with_animations" if split else ""), clips))
            for fn, cl in glbs:
                gp = os.path.join(outdir, fn + ".glb")
                with open(gp, "wb") as fh:
                    fh.write(to_glb(to_gltf(bones, cl, fps, fn), meshes, model, fn))
                written.append(gp)
            if with_json:
                jp = os.path.join(outdir, base + ".json")
                with open(jp, "w") as fh:
                    json.dump(to_json(bones, clips, fname, ti), fh)
                written.append(jp)
            log("%s: %d bones, %d clips%s" % (base, len(bones), len([c for c in clips if not c["placeholder"]]),
                                             (", %d clip(s) skipped (%s)" % (len(errors), errors[0])) if errors else ""))
    if not written:
        raise AnimError("no animated skeleton found in this file")
    return written


# ---------------------------------------------------------------------------------------------- re-import
def _quant(vals, old, tol_keep):
    """vals (3n+1, comps) float -> (off, rng, raw int array); keeps the original encoding when nothing changed."""
    top = 65535.0 if old["item"] == 2 else 255.0
    dec = old["off"] + old["raw"] / top * old["rng"]
    step = old["rng"] / top
    if np.max(np.abs(vals - dec)) <= max(tol_keep, step * 0.51):
        return old["off"], old["rng"], old["raw"].astype(np.int64), False
    off = old["off"]
    rng = old["rng"]
    lo, hi = float(vals.min()), float(vals.max())
    if lo < off or hi > off + rng or rng <= 0:
        off, rng = lo, max(hi - lo, 1e-9)
    raw = np.clip(np.rint((vals - off) / rng * top), 0, top).astype(np.int64)
    return off, rng, raw, True


def _interleave(p, m0, m1):
    n = len(m0)
    out = np.zeros((3 * n + 1, p.shape[1]))
    out[0::3] = p
    out[1::3] = m0
    out[2::3] = m1
    return out


def _write_group(data, base, e, old, off, rng, raw):
    item = old["item"]
    struct.pack_into(e + "2f", data, base + old["pos"], off, rng)
    dt = (e + "H") if item == 2 else "B"
    flat = raw.reshape(-1).tolist()
    struct.pack_into(e + "%d%s" % (len(flat), dt[-1]), data, base + old["pos"] + 8, *flat)


def _load_json_edits(path):
    with open(path) as fh:
        return json.load(fh)


def _gltf_read(path):
    """(json, binary blob) of a .gltf (embedded or external buffer) or a .glb."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw[:4] == b"glTF":
        ln = struct.unpack_from("<I", raw, 8)[0]
        o, g, blob = 12, None, b""
        while o + 8 <= min(ln, len(raw)):
            cl, ct = struct.unpack_from("<II", raw, o)
            body = raw[o + 8:o + 8 + cl]
            if ct == 0x4E4F534A:
                g = json.loads(body.decode("utf-8"))
            elif ct == 0x004E4942 and not blob:
                blob = bytes(body)
            o += 8 + cl + (-cl % 4)
        return g, blob
    g = json.loads(raw.decode("utf-8"))
    uri = g["buffers"][0].get("uri", "")
    if uri.startswith("data:"):
        return g, base64.b64decode(uri.split(",", 1)[1])
    with open(os.path.join(os.path.dirname(path), uri), "rb") as fh:
        return g, fh.read()


def _norm_name(n):
    import re
    n = re.sub(r"\.\d{3}$", "", re.split(r"[:|]", n or "")[-1])
    return re.sub(r"[^a-z0-9]", "", n.lower())


def _node_local(nd):
    if "matrix" in nd:
        M = np.array(nd["matrix"], np.float64).reshape(4, 4).T
        return M
    x, y, z, w = nd.get("rotation", [0, 0, 0, 1])
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    M = np.eye(4)
    M[:3, :3] = R * np.array(nd.get("scale", [1, 1, 1]))[None, :]
    M[:3, 3] = nd.get("translation", [0, 0, 0])
    return M


def _decompose(M):
    t = M[:3, 3].copy()
    sc = np.linalg.norm(M[:3, :3], axis=0)
    sc[sc == 0] = 1
    R = M[:3, :3] / sc[None, :]
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        k = np.sqrt(tr + 1) * 2
        q = [(R[2, 1] - R[1, 2]) / k, (R[0, 2] - R[2, 0]) / k, (R[1, 0] - R[0, 1]) / k, k / 4]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        k = np.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [k / 4, (R[0, 1] + R[1, 0]) / k, (R[0, 2] + R[2, 0]) / k, (R[2, 1] - R[1, 2]) / k]
    elif R[1, 1] > R[2, 2]:
        k = np.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 1] + R[1, 0]) / k, k / 4, (R[1, 2] + R[2, 1]) / k, (R[0, 2] - R[2, 0]) / k]
    else:
        k = np.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[0, 2] + R[2, 0]) / k, (R[1, 2] + R[2, 1]) / k, k / 4, (R[1, 0] - R[0, 1]) / k]
    return t, np.array(q), sc


def _gltf_curves(path, bones=None, bonemap=None, fps=30.0, log=print):
    """Animation curves of an edited .gltf / .glb, keyed {clip: {(bone index, 'T'|'R'|'S'): (times in s, values)}}.

    glTF nodes are matched to the model's bones BY NAME (exact, then ignoring case / punctuation / Blender's .001 suffixes,
    then through `bonemap` {glTF name: bone name}); node order and extra nodes (Armature, meshes, new bones) do not matter.
    A bone whose parent in the edited file is another bone than in the model gets its keys re-expressed relative to its
    ORIGINAL parent, so a changed hierarchy still plays the same."""
    g, blob = _gltf_read(path)
    ncomp = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}

    def acc(i):
        a = g["accessors"][i]
        v = g["bufferViews"][a["bufferView"]]
        return np.frombuffer(blob, "<f4", a["count"] * ncomp[a["type"]], v.get("byteOffset", 0) + a.get("byteOffset", 0)
                             ).reshape(a["count"], ncomp[a["type"]]).astype(np.float64)

    nodes = g.get("nodes", [])
    pm = {"translation": "T", "rotation": "R", "scale": "S"}
    raw = {}
    for an in g.get("animations", []):
        d = {}
        for c in an["channels"]:
            smp = an["samplers"][c["sampler"]]
            path_ = pm.get(c["target"]["path"])
            if path_ and "node" in c["target"]:
                out = acc(smp["output"])
                if smp.get("interpolation") == "CUBICSPLINE":
                    out = out[1::3]
                d[(c["target"]["node"], path_)] = (acc(smp["input"])[:, 0], out)
        raw[an.get("name", "anim%d" % len(raw))] = d
    if bones is None:
        return raw
    # ---- node -> bone
    joints = {j for sk in g.get("skins", []) for j in sk.get("joints", [])}
    cand = [i for i in range(len(nodes)) if not joints or i in joints] or list(range(len(nodes)))
    bonemap = {_norm_name(k): v for k, v in (bonemap or {}).items()}
    bynorm = {}
    for b in bones:                                   # duplicate names (BRAKES_ON x3 ...) are handed out in order: x, x.001, x.002
        bynorm.setdefault(_norm_name(b.name), []).append(b.index)

    def suffix(nm):
        import re
        m = re.search(r"\.(\d{3})$", nm)
        return int(m.group(1)) if m else 0
    node2bone, unmatched = {}, []
    used = set()
    parent = {}
    for i, nd in enumerate(nodes):
        for c in nd.get("children", []):
            parent[c] = i

    def depth(i):
        d = 0
        while i in parent:
            i, d = parent[i], d + 1
        return d
    for i in sorted(cand, key=lambda i: (depth(i), _norm_name(nodes[i].get("name", "")), suffix(nodes[i].get("name", "")), i)):
        nm = nodes[i].get("name", "")
        key = _norm_name(bonemap.get(_norm_name(nm), nm))
        free_ = [x for x in bynorm.get(key, []) if x not in used]
        p_ = parent.get(i)
        while p_ is not None and p_ not in node2bone:
            p_ = parent.get(p_)
        want = node2bone[p_] if p_ is not None else -1
        bi = next((x for x in free_ if bones[x].parent == want), free_[0] if free_ else None)
        if bi is not None:
            node2bone[i] = bi
            used.add(bi)
        else:
            unmatched.append(nm)
    if not node2bone:
        tpl = path + ".bonemap.json"
        with open(tpl, "w") as fh:
            json.dump({nodes[i].get("name", ""): "" for i in cand}, fh, indent=1)
        raise AnimError("none of the bone names match this model. Fill in %s (glTF name -> original bone name, the original names are in "
                        "the exported rig .gltf / .json) and pass it with --bone-map. Original bones: %s"
                        % (tpl, ", ".join(b.name for b in bones)))
    missing = [b.name for b in bones if b.index not in node2bone.values()]
    log("matched %d of %d bones by name%s%s" % (len(node2bone), len(bones),
        ("; not in the edited file (left unchanged): " + ", ".join(missing[:12]) + (" ..." if len(missing) > 12 else "")) if missing else "",
        ("; extra nodes ignored: " + ", ".join(unmatched[:12]) + (" ..." if len(unmatched) > 12 else "")) if unmatched else ""))
    # ---- parents among matched nodes

    def mparent(i):
        p = parent.get(i)
        while p is not None and p not in node2bone:
            p = parent.get(p)
        return p
    bone_of = node2bone
    node_of = {b: n for n, b in node2bone.items()}
    changed = []
    for i, bi in node2bone.items():
        mp = mparent(i)
        newpar = node2bone[mp] if mp is not None else -1
        if newpar != bones[bi].parent and not (bones[bi].parent not in node_of and bones[bi].parent >= 0 and newpar == -1):
            changed.append(i)
    if changed:
        log("hierarchy differs for %d bone(s) (%s): their keys are converted to the original parent"
            % (len(changed), ", ".join(bones[bone_of[i]].name for i in changed[:6]) + (" ..." if len(changed) > 6 else "")))
    out = {}
    for cname, d in raw.items():
        res = {}
        for (ni, key), cv in d.items():
            if ni in node2bone and ni not in changed:
                res[(node2bone[ni], key)] = cv
        if changed:
            dur = max((cv[0][-1] for cv in d.values()), default=0.0)
            fr = np.arange(0, int(round(dur * fps)) + 1)
            ts = fr / fps
            cache = {}

            def local_at(i, f):
                nd = nodes[i]
                t = np.array(nd.get("translation", [0, 0, 0]), np.float64)
                r = np.array(nd.get("rotation", [0, 0, 0, 1]), np.float64)
                s_ = np.array(nd.get("scale", [1, 1, 1]), np.float64)
                for key, cur in (("T", t), ("R", r), ("S", s_)):
                    cv = d.get((i, key))
                    if cv is not None:
                        cur[:] = _interp(cv[0], cv[1], ts[f])
                M = _node_local(dict(translation=t, rotation=list(r / (np.linalg.norm(r) or 1)), scale=s_)) if "matrix" not in nd or d else _node_local(nd)
                return M

            def world(i, f):
                k = (i, f)
                if k not in cache:
                    mp = mparent(i)
                    L = local_at(i, f)
                    cache[k] = L if mp is None else world(mp, f) @ L
                return cache[k]
            for i in changed:
                bi = node2bone[i]
                op = bones[bi].parent
                T, R, S = [], [], []
                for f in range(len(fr)):
                    W = world(i, f)
                    if op in node_of:
                        W = np.linalg.inv(world(node_of[op], f)) @ W
                    t, q, sc = _decompose(W)
                    if R and np.dot(q, R[-1]) < 0:
                        q = -q
                    T.append(t); R.append(q); S.append(sc)
                res[(bi, "T")] = (ts, np.array(T))
                res[(bi, "R")] = (ts, np.array(R))
                res[(bi, "S")] = (ts, np.array(S))
        out[cname] = res
    return out


def _interp(times, vals, t):
    if t <= times[0]:
        return vals[0]
    if t >= times[-1]:
        return vals[-1]
    i = int(np.searchsorted(times, t))
    f = (t - times[i - 1]) / (times[i] - times[i - 1])
    return vals[i - 1] * (1 - f) + vals[i] * f


def reimport(model_path, edits_path, out_path, fps=30.0, tree=None, log=print, bone_map=None):
    """Write the animation data of an edited .json / .gltf (made by export) back into a copy of the model file.

    The number of keys, their times and the channel layout stay as in the original; only the key values and tangents
    change, so every clip keeps its size.  Channels that were not edited are left byte-identical."""
    with open(model_path, "rb") as fh:
        buf = fh.read()
    data = bytearray(buf)
    is_json = edits_path.lower().endswith(".json")
    if bone_map and not isinstance(bone_map, dict):
        with open(bone_map) as fh:
            bone_map = json.load(fh)
    js = _load_json_edits(edits_path) if is_json else None
    if tree is None:
        if js and "tree" in js:
            tree = int(js["tree"])
        else:
            import re
            m = re.search(r"_tree(\d+)", os.path.basename(edits_path))
            if m:
                tree = int(m.group(1))
            else:                                   # e.g. a file renamed by Blender: fine when the model has one tree with clips
                cands = sorted({ti for _n, F, e, _b in forests(buf) for ti, _t in trees_with_clips(F, e)})
                if len(cands) != 1:
                    raise AnimError("cannot tell which tree this file belongs to - pass --tree N")
                tree = cands[0]
    fname = js.get("forest") if js else None
    if not is_json:
        import re
    done = 0
    changed_groups = 0
    for name, F, e, base in forests(buf):
        if fname and name != fname and len(forests(buf)) > 1:
            continue
        for ti, t in trees_with_clips(F, e):
            if ti != tree:
                continue
            bones = skeleton(F, e, t)
            if not is_json:
                gl = _gltf_curves(edits_path, bones, bone_map, fps, log)
                gln = {_norm_name(k.split('|')[-1]): v for k, v in gl.items()}
            clips = []
            for cname, off in clip_table(F, e, t):
                try:
                    c = decode_clip(F, e, off, len(bones))
                except (AnimError, struct.error, ValueError):
                    c = None
                clips.append((cname, c))
            if is_json:
                edits = {c["name"]: c for c in js["clips"]}
            for cname, c in clips:
                if c is None or c["placeholder"]:
                    continue
                for (ni, key), old in c["groups"].items():
                    cur = c["channels"][ni][key]
                    n = old["n"]
                    if is_json:
                        ec = edits.get(cname, {}).get("channels", {}).get(str(ni), {}).get(key)
                        if ec is None:
                            continue
                        p = np.array(ec["points"], np.float64)
                        m0 = np.array(ec["out_tangents"], np.float64)
                        m1 = np.array(ec["in_tangents"], np.float64)
                        if p.shape != cur["p"].shape or m0.shape != cur["m0"].shape:
                            raise AnimError("%s node %d %s: the number of keys changed (not supported)" % (cname, ni, key))
                        if ec["times"] != cur["times"]:
                            raise AnimError("%s node %d %s: key times changed (not supported)" % (cname, ni, key))
                    else:
                        curve = (gl.get(cname) or gln.get(_norm_name(cname)) or {}).get((ni, key))
                        if curve is None:
                            continue
                        gt, gv = curve
                        fr = np.arange(0, int(c["duration"]) + 1)
                        orig = np.array([sample(cur, f) for f in fr])
                        if key == "R":
                            orig = _norm_quat(orig)
                        new = np.array([_interp(gt * fps, gv, f) for f in fr])
                        if key == "R":
                            orig = np.where((orig * new).sum(1, keepdims=True) < 0, -orig, orig)
                        if np.max(np.abs(new - orig)) < 2e-4 * (1 + float(np.abs(orig).max())):
                            continue
                        ts = cur["times"]
                        P = np.array([_interp(gt * fps, gv, tt) for tt in ts])
                        if key == "R":
                            P = _norm_quat(P)
                            for i in range(len(P)):
                                if np.dot(P[i], cur["p"][i]) < 0:
                                    P[i] = -P[i]
                        M0 = np.zeros((n, P.shape[1]))
                        M1 = np.zeros((n, P.shape[1]))
                        for i in range(n):
                            dtk = ts[i + 1] - ts[i]
                            a0 = _interp(gt * fps, gv, ts[i] + 1)
                            b0 = _interp(gt * fps, gv, ts[i + 1] - 1)
                            if key == "R":
                                a0 = a0 if np.dot(a0, P[i]) >= 0 else -a0
                                b0 = b0 if np.dot(b0, P[i + 1]) >= 0 else -b0
                            M0[i] = (a0 - P[i]) * dtk if dtk > 1 else (P[i + 1] - P[i])
                            M1[i] = (P[i + 1] - b0) * dtk if dtk > 1 else (P[i + 1] - P[i])
                        p, m0, m1 = P, M0, M1
                    vals = _interleave(p, m0, m1)
                    off, rng, raw, ch = _quant(vals, old, 2e-6 if is_json else 0.0)
                    if ch:
                        _write_group(data, base, e, old, off, rng, raw)
                        changed_groups += 1
                done += 1
    if not done:
        raise AnimError("tree %d has no animation clips in this file" % tree)
    with open(out_path, "wb") as fh:
        fh.write(bytes(data))
    log("updated %d animation channel(s) in %s" % (changed_groups, out_path))
    return changed_groups
