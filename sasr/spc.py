"""Sonic & All-Stars Racing Transformed (PC) .cpu.spc / .gpu.spc pairs.

Same record container as the PS3 .sp3 (tag, version 0x22, size, ... + 0x0EB411B1 relocation record) but little-endian.
  * texture records (0x0C82D1D6): field 4 = allocated size; the .gpu.spc is the records' allocations laid out one after the other
    and every texture allocation is a complete DDS file (DXT1 / DXT5, mip maps);
  * model records (0x031912CA): a list of material name hashes, then 0x38 byte segment entries
        [3 (triangle list), material index, base vertex, first index, 1, ?, bind, parent, position stream, normal stream, index buffer, ...]
    and 'stream descriptors' [1, count, stride, parent, offset in the model's .gpu allocation, 0x10] chained by their parent pointer:
    position (float3) -> normal (half4) -> colour (4 bytes) + UV (half2).  Indices are 16 bit, local to the segment (+ base vertex), in one buffer.
  * material records (0x0109C979): the material hash (word 8) and texture hashes; the first '..._diff' texture is the colour map.
Skinned characters (se_entity_dragon_meshes): per segment an info block [centre, half extents, 0, index count, 0, vertex count, -1],
float4 bone weights (at word 11 + 0x20) and uint4 bone indices (word 12 + 0x20), one row per vertex; the streams of the character sit in the
.cpu record behind a 32 byte header. Vehicles are not skinned.
"""
import io
import os
import struct

import numpy as np
from PIL import Image

TAG_TEXTURE = 0x0C82D1D6
TAG_MATERIAL = 0x0109C979
TAG_MODEL = 0x031912CA


class SpcError(Exception):
    pass


def records(cpu):
    out, o = [], 0
    while o + 12 <= len(cpu):
        tag, ver, size = struct.unpack_from("<3I", cpu, o)
        if size < 16 or o + size > len(cpu):
            raise SpcError("bad record at 0x%x" % o)
        out.append((o, tag, size))
        o += size
    return out


def _name(cpu, o, size):
    i = cpu.find(b"assets/", o, o + size)
    return cpu[i:o + size].split(b"\0")[0].decode("latin-1") if i >= 0 else ""


def _allocs(cpu):
    """{record offset: (gpu offset, allocation size)}"""
    out, off = {}, 0
    for o, tag, size in records(cpu):
        a = struct.unpack_from("<I", cpu, o + 0x10)[0]
        out[o] = (off, a)
        off += a
    return out


def textures(cpu, gpu):
    res = []
    al = _allocs(cpu)
    for o, tag, size in records(cpu):
        if tag != TAG_TEXTURE:
            continue
        goff, a = al[o]
        res.append(dict(record=o, name=_name(cpu, o, size), hash=struct.unpack_from("<I", cpu, o + 0x20)[0], goff=goff, alloc=a,
                        dds=gpu[goff:goff + struct.unpack_from("<I", cpu, o + 0x14)[0]]))
    return res


def _safe(s):
    return "".join(c if c.isalnum() or c in "._-" else "_" for c in s)


def export_textures(cpu, gpu, outdir, log=print):
    os.makedirs(outdir, exist_ok=True)
    n = 0
    for t in textures(cpu, gpu):
        base = _safe(os.path.basename(t["name"]).replace(".texture", ""))
        d = t["dds"]
        if d[:4] != b"DDS ":
            log("skip %s (no DDS data)" % base)
            continue
        stem = os.path.join(outdir, os.path.splitext(base)[0])
        open(stem + ".dds", "wb").write(d)
        try:
            im = Image.open(io.BytesIO(d))
            im.load()
            im.convert("RGBA").save(stem + ".png")
            n += 1
        except Exception as ex:                       # cube maps / odd formats keep only the .dds
            log("%s: DDS saved, PNG failed (%s)" % (base, ex))
    return n


def _descs(rec):
    """{pointer to the count field: (count, stride, parent, gpu offset)}"""
    out = {}
    u = lambda o: struct.unpack_from("<I", rec, o)[0]
    for p in range(4, len(rec) - 20, 4):
        if u(p - 4) == 1 and u(p + 16) == 0x10 and u(p + 4) in (2, 4, 8, 12, 16, 20, 24, 32) and 0 < u(p) < 0x1000000 and u(p + 8) < len(rec):
            out[p] = (u(p), u(p + 4), u(p + 8), u(p + 12))
    return out


def _segments(rec, descs, multi=False):
    u = lambda o: struct.unpack_from("<I", rec, o)[0]
    segs = []
    for q in range(0x40, len(rec) - 0x38, 4):
        # words 7, 8, 9 of the entry are the PARENT pointers of its position, normal and UV stream descriptors, word 10 that of the index buffer
        if u(q) == 3 and (u(q + 16) == 1 or (multi and 1 < u(q + 16) <= 64)) and u(q + 8) < 0x100000 and u(q + 12) < 0x1000000 and u(q + 28) < len(rec) and u(q + 40) < len(rec):
            par = {v[2]: p for p, v in descs.items()}
            if u(q + 28) in par and u(q + 32) in par:
                segs.append(dict(q=q, w5=u(q + 20), w11=u(q + 44), w12=u(q + 48), mat=u(q + 4), base=u(q + 8), first=u(q + 12), pos=par[u(q + 28)], nrm=par[u(q + 32)],
                                 uv=par.get(u(q + 36)), idx=u(q + 40)))
    return segs


def _mat_hashes(rec):
    # the material hash list: [count, offset] near 0x40..0x80; the offset is relative to 0x20 (count 7 / offset 0x60 -> list at 0x80 in the Ryo boat)
    for p in range(0x40, 0x80, 4):
        c, o = struct.unpack_from("<II", rec, p)
        for base in (0x20, 0):
            q = o + base
            if 0 < c < 1024 and 0x40 <= q < len(rec) - 4 * c and q % 4 == 0:
                hs = struct.unpack_from("<%dI" % c, rec, q)
                if len(set(hs)) == c and all(h > 0xFFFF for h in hs):
                    return list(hs)
    return []


def _materials(cpu):
    tex, mats = {}, {}
    for o, tag, size in records(cpu):
        if tag == TAG_TEXTURE:
            tex[struct.unpack_from("<I", cpu, o + 0x20)[0]] = os.path.splitext(os.path.basename(_name(cpu, o, size).replace(".texture", "")))[0]
    for o, tag, size in records(cpu):
        if tag == TAG_MATERIAL:
            h = struct.unpack_from("<I", cpu, o + 0x20)[0]
            names = [tex[x] for x in (struct.unpack_from("<I", cpu, o + i)[0] for i in range(0x80, size - 3, 4)) if x in tex]
            diff = next((n for n in names if "_diff" in n and "ref" not in n), names[0] if names else None)
            mats[h] = (diff, names)
    return mats


def _stream(rec, gpu, goff, alloc, d, lo, hi):
    """vertices lo..hi of a stream; the data is in the .gpu allocation, or - when it does not fit there - behind the descriptors in the .cpu record."""
    count, stride, _, off = d
    if off + count * stride > alloc:
        pad = 32 // stride                                       # the streams in the .cpu record start with a 32 byte header
        lo, hi, src, base = lo + pad, hi + pad, rec, 0
    else:
        src, base = gpu, goff
    return np.frombuffer(src, np.uint8, (hi - lo) * stride, base + off + lo * stride).reshape(-1, stride)


def export_obj(cpu, gpu, outdir, texdir="textures", log=print):
    """One .obj (+ .mtl) per model record that has meshes. Returns the number of models written."""
    os.makedirs(outdir, exist_ok=True)
    al = _allocs(cpu)
    mats = _materials(cpu)
    n = 0
    for o, tag, size in records(cpu):
        if tag != TAG_MODEL:
            continue
        rec = cpu[o:o + size]
        descs = _descs(rec)
        segs = _segments(rec, descs)
        if not segs:
            continue
        goff = al[o][0]
        hashes = _mat_hashes(rec)
        name = _safe(_name(cpu, o, size).split("|")[-1].split(":")[-1].replace(".model", "")) or "model_%x" % o
        # index range of every segment = until the next segment's first index (or the end of the buffer)
        ibufs = {}
        for s in segs:
            d = next(((p, v) for p, v in descs.items() if v[2] == s["idx"] and v[1] in (2, 4)), None)
            if d is None:
                continue
            ibufs.setdefault(s["idx"], d[1])
        fn = os.path.join(outdir, "%s_%x.obj" % (name, o))
        used = {}
        base = 1
        with open(fn, "w") as f:
            f.write("mtllib %s_%x.mtl\n" % (name, o))
            for k, s in enumerate(segs):
                ip, iv = next(((p, v) for p, v in descs.items() if v[2] == s["idx"] and v[1] in (2, 4)), (None, None))
                if iv is None:
                    continue
                starts = sorted({x["first"] for x in segs if x["idx"] == s["idx"]} | {iv[0]})
                end = starts[starts.index(s["first"]) + 1] if s["first"] in starts and starts.index(s["first"]) + 1 < len(starts) else iv[0]
                dt = "<u2" if iv[1] == 2 else "<u4"
                ind = np.frombuffer(gpu, dt, end - s["first"], goff + iv[3] + s["first"] * iv[1]).astype(np.int64)
                if len(ind) < 3:
                    continue
                pv = descs[s["pos"]]
                vc = int(ind.max()) + 1
                alloc = al[o][1]
                if s["base"] + vc > pv[0] + (0 if False else 0):
                    continue
                PB = _stream(rec, gpu, goff, alloc, pv, s["base"], s["base"] + vc)
                P = np.ascontiguousarray(PB[:, :12]).view("<f4").reshape(vc, 3)
                nv = descs[s["nrm"]]
                N = None
                if nv[1] == 8:                                   # half4 normal (vehicles); the characters have no normal stream
                    NB = _stream(rec, gpu, goff, alloc, nv, s["base"], s["base"] + vc)
                    N = np.ascontiguousarray(NB).view("<f2").reshape(vc, 4)[:, :3].astype(np.float32)
                UV = None
                uvd = descs.get(s["uv"]) if s.get("uv") else None
                if uvd is not None and uvd[1] in (4, 8):
                    UB = _stream(rec, gpu, goff, alloc, uvd, s["base"], s["base"] + vc)
                    if uvd[1] == 8:                              # colour (4 bytes) + half2 UV
                        UV = np.ascontiguousarray(UB[:, 4:8]).view("<f2").reshape(vc, 2).astype(np.float32)
                    else:                                        # character meshes: half2 UV
                        UV = np.ascontiguousarray(UB).view("<f2").reshape(vc, 2).astype(np.float32)
                h = hashes[s["mat"]] if s["mat"] < len(hashes) else None
                mname = "mat_%08x" % h if h else "mat_%d" % s["mat"]
                used[mname] = mats.get(h, (None, []))[0] if h else None
                f.write("o seg%02d_%s\nusemtl %s\n" % (k, mname, mname))
                for p in P:
                    f.write("v %.6f %.6f %.6f\n" % tuple(p))
                if UV is None:                                   # keep the vt / vn numbering equal to the v numbering
                    UV = np.zeros((vc, 2), np.float32)
                    UV[:, 1] = 1.0
                if N is None:
                    N = np.tile(np.float32([0, 0, 1]), (vc, 1))
                for u, v in UV:
                    f.write("vt %.6f %.6f\n" % (u, 1.0 - v))
                for x in N:
                    f.write("vn %.5f %.5f %.5f\n" % tuple(x))
                for i in range(0, len(ind) - 2, 3):
                    a, b, c = (int(ind[i]) + base, int(ind[i + 1]) + base, int(ind[i + 2]) + base)
                    if len({a, b, c}) < 3:
                        continue
                    f.write("f %d/%d/%d %d/%d/%d %d/%d/%d\n" % (a, a, a, b, b, b, c, c, c))
                base += vc
        with open(os.path.splitext(fn)[0] + ".mtl", "w") as m:
            for mn, tx in used.items():
                m.write("newmtl %s\nKd 1 1 1\n" % mn)
                if tx:
                    m.write("map_Kd ../%s/%s.png\n" % (texdir, _safe(tx)))
        log("%s: %d segments, %d vertices" % (os.path.basename(fn), len(segs), base - 1))
        n += 1
    return n


def extract(cpu_path, gpu_path, outdir, log=print):
    cpu, gpu = open(cpu_path, "rb").read(), open(gpu_path, "rb").read()
    nt = export_textures(cpu, gpu, os.path.join(outdir, "textures"), log)
    nm = export_obj(cpu, gpu, os.path.join(outdir, "models"), log=log)
    log("%d textures, %d models -> %s" % (nt, nm, outdir))
    return nt, nm


# ---------------------------------------------------------------------------------------------------- OBJ import

def _stream_loc(rec, goff, alloc, d, lo):
    """(in_cpu_record, byte offset) of vertex `lo` of a stream - same rule as _stream."""
    count, stride, _, off = d
    if off + count * stride > alloc:
        return True, off + (lo + 32 // stride) * stride
    return False, goff + off + lo * stride


def _read_obj(path):
    """-> {segment index: (positions, uvs, normals, triangles)}; every object named segNN... is one segment. Vertices are the unique v/vt/vn
    combinations of the faces (sorted by position index, so an unedited export keeps its vertex order)."""
    import re
    V, VT, VN, objs, cur = [], [], [], {}, None
    for line in open(path, encoding="utf-8", errors="replace"):
        w = line.split()
        if not w:
            continue
        if w[0] == "v":
            V.append([float(x) for x in w[1:4]])
        elif w[0] == "vt":
            VT.append([float(x) for x in w[1:3]])
        elif w[0] == "vn":
            VN.append([float(x) for x in w[1:4]])
        elif w[0] in ("o", "g"):
            m = re.match(r"seg(\d+)", w[1] if len(w) > 1 else "")
            cur = objs.setdefault(int(m.group(1)), []) if m else None
        elif w[0] == "f" and cur is not None:
            idx = []
            for t in w[1:]:
                p = (t.split("/") + ["", ""])[:3]
                n = len(V)
                idx.append((int(p[0]) - 1 if int(p[0]) > 0 else n + int(p[0]),
                            (int(p[1]) - 1 if int(p[1]) > 0 else len(VT) + int(p[1])) if p[1] else -1,
                            (int(p[2]) - 1 if int(p[2]) > 0 else len(VN) + int(p[2])) if p[2] else -1))
            for i in range(1, len(idx) - 1):
                cur.append((idx[0], idx[i], idx[i + 1]))
    V, VT, VN = np.array(V, np.float32), np.array(VT, np.float32), np.array(VN, np.float32)
    out = {}
    for k, faces in objs.items():
        keys = sorted({c for f in faces for c in f})
        slot = {c: i for i, c in enumerate(keys)}
        P = V[[c[0] for c in keys]]
        UV = np.array([[VT[c[1]][0], 1.0 - VT[c[1]][1]] if c[1] >= 0 else [0, 0] for c in keys], np.float32)
        N = np.array([VN[c[2]] if c[2] >= 0 else [0, 0, 1] for c in keys], np.float32)
        tri = [(slot[a], slot[b], slot[c]) for a, b, c in faces]
        out[k] = (P, UV, N, tri)
    return out


def _auto_segments(cpu, rec, descs, segs, gpu, goff, obj_path, log):
    V, VT, VN, groups = _read_obj_materials(obj_path)
    hashes = _mat_hashes(rec)
    target, diff = _make_target(obj_path, hashes, _materials(cpu), None)
    per = {}
    for name, tris in groups.items():
        t = target(name)
        per.setdefault(t, []).extend(tris)
        log("OBJ material %-28s -> model material %d (%s)" % (name, t, diff.get(t) or "%08x" % hashes[t]))
    caps = []
    for s in segs:
        ip, iv = next(((p, v) for p, v in descs.items() if v[2] == s["idx"] and v[1] in (2, 4)), (None, None))
        starts = sorted({x["first"] for x in segs if x["idx"] == s["idx"]} | {iv[0]})
        end = starts[starts.index(s["first"]) + 1] if starts.index(s["first"]) + 1 < len(starts) else iv[0]
        dt = "<u2" if iv[1] == 2 else "<u4"
        old = np.frombuffer(gpu, dt, end - s["first"], goff + iv[3] + s["first"] * iv[1]).astype(np.int64)
        later = [x["base"] for x in segs if x["pos"] == s["pos"] and x["base"] > s["base"]]
        ovc = int(old.max()) + 1
        caps.append((max(ovc, (min(later) - s["base"]) if later else ovc), end - s["first"]))
    objs = {k: (np.zeros((0, 3), np.float32), np.zeros((0, 2), np.float32), np.zeros((0, 3), np.float32), []) for k in range(len(segs))}
    for t, tris in sorted(per.items()):
        slots = [k for k, s in enumerate(segs) if s["mat"] == t]
        if not slots:
            raise ValueError("the model has no segment with material %d (%s) - map the OBJ material to one it has" % (t, diff.get(t) or "%08x" % hashes[t]))
        si, cur, keys, tl = 0, {}, [], []

        def flush():
            k = slots[si]
            ks = list(cur)
            P = V[[c[0] for c in ks]]
            UV = np.array([[VT[c[1]][0], 1.0 - VT[c[1]][1]] if c[1] >= 0 else [0, 0] for c in ks], np.float32)
            N = VN[[c[2] for c in ks]] if len(VN) and all(c[2] >= 0 for c in ks) else _normals(P, tl)
            objs[k] = (P, UV, N, list(tl))
        for tri in tris:
            new = [c for c in set(tri) if c not in cur]
            while len(cur) + len(new) > caps[slots[si]][0] or (len(tl) + 1) * 3 > caps[slots[si]][1]:
                flush()
                si += 1
                if si >= len(slots):
                    raise ValueError("material %d (%s): the triangles do not fit the %d segment(s) of the original (room %s vertices / %s indices) - use 'Replace character mesh' for a character, or reduce the mesh" %
                                     (t, diff.get(t) or "%08x" % hashes[t], len(slots), [caps[k][0] for k in slots], [caps[k][1] for k in slots]))
                cur, tl = {}, []
                new = list(set(tri))
            for c in new:
                cur[c] = len(cur)
            tl.append(tuple(cur[c] for c in tri))
        flush()
    return objs


def import_obj(cpu_path, gpu_path, obj_path, out_cpu, out_gpu, log=print):
    """Write the vertices / UVs / normals / triangles of an edited OBJ (made by `spc-extract`) back into the model record it came from.
    Every segment must fit into the space of the original one (no more vertices / indices); smaller meshes are padded with degenerate triangles."""
    import re
    cpu, gpu = bytearray(open(cpu_path, "rb").read()), bytearray(open(gpu_path, "rb").read())
    o, size = _find_record(bytes(cpu), obj_path, log=log)
    al = _allocs(bytes(cpu))
    rec = bytes(cpu[o:o + size])
    descs = _descs(rec)
    segs = _segments(rec, descs)
    goff, alloc = al[o]
    objs = _read_obj(obj_path)
    if not objs:                                                 # one mesh, not split into segNN objects: sort the triangles into the segments by material
        objs = _auto_segments(bytes(cpu), rec, descs, segs, gpu, goff, obj_path, log)
    done = 0
    for k, s in enumerate(segs):
        if k not in objs:
            continue
        P, UV, N, tri = objs[k]
        ip, iv = next(((p, v) for p, v in descs.items() if v[2] == s["idx"] and v[1] in (2, 4)), (None, None))
        starts = sorted({x["first"] for x in segs if x["idx"] == s["idx"]} | {iv[0]})
        end = starts[starts.index(s["first"]) + 1] if starts.index(s["first"]) + 1 < len(starts) else iv[0]
        icap = end - s["first"]
        dt = "<u2" if iv[1] == 2 else "<u4"
        old = np.frombuffer(bytes(gpu), dt, icap, goff + iv[3] + s["first"] * iv[1]).astype(np.int64)
        ovc = int(old.max()) + 1
        later = [x["base"] for x in segs if x["pos"] == s["pos"] and x["base"] > s["base"]]
        vcap = max(ovc, (min(later) - s["base"]) if later else ovc)
        nv = len(P)
        if nv > vcap or len(tri) * 3 > icap:
            raise ValueError("segment %d: %d vertices / %d indices, but the original only has room for %d / %d - reduce the mesh (merge / decimate) or split it over fewer vertices" % (k, nv, len(tri) * 3, vcap, icap))
        # indices
        ind = np.zeros(icap, np.int64)
        ind[:len(tri) * 3] = np.array(tri, np.int64).reshape(-1)
        gpu[goff + iv[3] + s["first"] * iv[1]: goff + iv[3] + (s["first"] + icap) * iv[1]] = ind.astype(dt).tobytes()
        # streams
        def put(d, data, lo=s["base"]):
            cin, at = _stream_loc(rec, goff, alloc, d, lo)
            tgt = cpu if cin else gpu
            if cin:
                at += o
            tgt[at:at + len(data)] = data
            return cin, at, tgt
        pd = descs[s["pos"]]
        stride = pd[2 - 1]
        cin, at, tgt = _stream_loc(rec, goff, alloc, pd, s["base"]) + (None,)
        for i in range(nv):                                  # position (float3, the 4th float of a 16 byte vertex is kept)
            a = (at + o if cin else at) + i * stride
            t = cpu if cin else gpu
            t[a:a + 12] = P[i].astype("<f4").tobytes()
        nd = descs[s["nrm"]]
        if nd[1] == 8:                                       # half4 normals (vehicles)
            nrm = N.copy()
            ln = np.linalg.norm(nrm, axis=1, keepdims=True)
            nrm = nrm / np.where(ln > 0, ln, 1)
            cin, at = _stream_loc(rec, goff, alloc, nd, s["base"])
            t = cpu if cin else gpu
            for i in range(nv):
                a = (at + o if cin else at) + i * 8
                t[a:a + 6] = nrm[i].astype("<f2").tobytes()
        ud = descs.get(s["uv"]) if s.get("uv") else None
        if ud is not None and ud[1] in (4, 8):
            cin, at = _stream_loc(rec, goff, alloc, ud, s["base"])
            t = cpu if cin else gpu
            for i in range(nv):
                a = (at + o if cin else at) + i * ud[1] + (4 if ud[1] == 8 else 0)
                t[a:a + 4] = UV[i].astype("<f2").tobytes()
        log("segment %d: %d vertices (room %d), %d triangles (room %d)" % (k, nv, vcap, len(tri), icap // 3))
        done += 1
    open(out_cpu, "wb").write(cpu)
    open(out_gpu, "wb").write(gpu)
    log("%d segments written -> %s, %s" % (done, out_cpu, out_gpu))
    return done


# ---------------------------------------------------------------------------------------------------- whole model replacement (skinned character)

def _read_mtl(obj_path):
    """{material name: texture file stem} from the .mtl next to the OBJ"""
    out = {}
    try:
        base = os.path.dirname(obj_path)
        names = [l.split(None, 1)[1].strip() for l in open(obj_path, errors="replace") if l.startswith("mtllib")]
        for n in names:
            cur = None
            for l in open(os.path.join(base, n), errors="replace"):
                w = l.split(None, 1)
                if len(w) < 2:
                    continue
                if w[0] == "newmtl":
                    cur = w[1].strip()
                elif w[0].lower() == "map_kd" and cur:
                    out[cur] = os.path.splitext(os.path.basename(w[1].strip().replace("\\", "/")))[0].lower()
    except OSError:
        pass
    return out


def _read_obj_materials(path):
    """-> V, VT, VN arrays and {material name: [(v,vt,vn) triangle corners]}"""
    V, VT, VN, groups, cur, used = [], [], [], {}, "default", False
    for line in open(path, encoding="utf-8", errors="replace"):
        w = line.split()
        if not w:
            continue
        if w[0] == "v":
            V.append([float(x) for x in w[1:4]])
        elif w[0] == "vt":
            VT.append([float(x) for x in w[1:3]])
        elif w[0] == "vn":
            VN.append([float(x) for x in w[1:4]])
        elif w[0] in ("o", "g"):                         # no material yet: the object / group name is the key
            if not used:
                cur = w[1] if len(w) > 1 else "default"
        elif w[0] == "usemtl":
            used = True
            cur = w[1] if len(w) > 1 else "default"
        elif w[0] == "f":
            idx = []
            for t in w[1:]:
                p = (t.split("/") + ["", ""])[:3]
                idx.append((int(p[0]) - 1 if int(p[0]) > 0 else len(V) + int(p[0]),
                            (int(p[1]) - 1 if int(p[1]) > 0 else len(VT) + int(p[1])) if p[1] else -1,
                            (int(p[2]) - 1 if int(p[2]) > 0 else len(VN) + int(p[2])) if p[2] else -1))
            g = groups.setdefault(cur, [])
            for i in range(1, len(idx) - 1):
                g.append((idx[0], idx[i], idx[i + 1]))
    return np.array(V, np.float32), np.array(VT, np.float32), np.array(VN, np.float32), groups


def _tangents(P, UV, N, tri):
    t = np.zeros_like(P)
    for a, b, c in tri:
        e1, e2 = P[b] - P[a], P[c] - P[a]
        du1, dv1 = UV[b] - UV[a]
        du2, dv2 = UV[c] - UV[a]
        r = du1 * dv2 - du2 * dv1
        if abs(r) < 1e-12:
            continue
        d = (e1 * dv2 - e2 * dv1) / r
        t[a] += d
        t[b] += d
        t[c] += d
    t -= N * (t * N).sum(1, keepdims=True)
    ln = np.linalg.norm(t, axis=1, keepdims=True)
    fallback = np.cross(N, np.float32([0, 1, 0]))
    fl = np.linalg.norm(fallback, axis=1, keepdims=True)
    fallback = np.where(fl > 1e-6, fallback / np.where(fl > 0, fl, 1), np.float32([1, 0, 0]))
    return np.where(ln > 1e-8, t / np.where(ln > 0, ln, 1), fallback).astype(np.float32)


def _normals(P, tri):
    n = np.zeros_like(P)
    for a, b, c in tri:
        f = np.cross(P[b] - P[a], P[c] - P[a])
        n[a] += f
        n[b] += f
        n[c] += f
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    return np.where(ln > 0, n / np.where(ln > 0, ln, 1), np.float32([0, 1, 0])).astype(np.float32)


def _make_target(obj_path, hashes, mats, mat_map):
    """-> (function OBJ material / object name -> model material index, {index: diffuse texture name})"""
    mtl = _read_mtl(obj_path)
    mat_map = {str(k).lower(): v for k, v in (mat_map or {}).items()}
    diff = {i: (mats.get(h, (None, []))[0] or "").lower() for i, h in enumerate(hashes)}
    default = next((i for i, n in diff.items() if n == "dragon_diff"), 0)

    def target(name):
        for key in (name.lower(), mtl.get(name, "")):
            v = mat_map.get(key)
            if v is not None:
                v = str(v).lower().replace("mat_", "")
                if v.isdigit() and int(v) < len(hashes):
                    return int(v)
                return next(i for i, h in enumerate(hashes) if "%08x" % h == v)
        x = name.lower().replace("mat_", "")
        for i, h in enumerate(hashes):
            if "%08x" % h == x:
                return i
        tex = mtl.get(name, "")
        for i, n in diff.items():
            if n and tex and n == tex:
                return i
        return default
    return target, diff


def _find_record(cpu, obj_path, skinned=False, log=print):
    """Model record of an OBJ: the _<hex>.obj ending of spc-extract's name; for a renamed OBJ (e.g. exported from Blender as fry.obj) the only
    skinned character record."""
    import re
    m = re.search(r"_([0-9a-f]+)\.obj$", os.path.basename(obj_path), re.I)
    recs = [(o, sz) for o, tag, sz in records(cpu) if tag == TAG_MODEL]
    if m:
        hit = next(((o, sz) for o, sz in recs if o == int(m.group(1), 16)), None)
        if hit:
            return hit
    cand = []
    for o, sz in recs:
        try:
            rec = cpu[o:o + sz]
            d = _descs(rec)
            sg = _segments(rec, d)
        except Exception:
            continue
        if sg and (not skinned or any(v[1] == 32 for v in d.values())):
            cand.append((o, sz))
    if skinned and len(cand) == 1:
        log("model record 0x%x (the only skinned character)" % cand[0][0])
        return cand[0]
    raise ValueError("cannot tell which model this OBJ belongs to - give it the file name spc-extract used (..._<hex offset>.obj)"
                     + ((". Candidates: " + ", ".join("0x%x" % o for o, _ in cand)) if cand else ""))


def replace_character(cpu_path, gpu_path, obj_path, out_cpu, out_gpu, mat_map=None, log=print):
    """Replace the whole mesh of a skinned character model record (e.g. se_entity_dragon_meshes) by the geometry of an OBJ with any number
    of vertices / triangles. The new mesh is put behind the record (the record and the .gpu allocation grow). Every OBJ material is mapped to
    one of the model's existing materials (texture them with spc-texture); the skin (bone weights + bone indices) is copied from the nearest
    vertex of the ORIGINAL mesh, so fit the new mesh to the original T-pose. mat_map: {OBJ material or object name: material hash (hex str) / index}."""
    import re
    cpu, gpu = bytearray(open(cpu_path, "rb").read()), bytearray(open(gpu_path, "rb").read())
    o, size = _find_record(bytes(cpu), obj_path, skinned=True, log=log)
    al = _allocs(bytes(cpu))
    goff, alloc = al[o]
    rec = bytearray(cpu[o:o + size])
    descs = _descs(bytes(rec))
    segs = _segments(bytes(rec), descs)
    hashes = _mat_hashes(bytes(rec))
    mats = _materials(bytes(cpu))
    if not segs or not all(s.get("w11") for s in segs):
        raise ValueError("this model has no segments")
    u = lambda q: struct.unpack_from("<I", rec, q)[0]
    # ---- original vertices + skin (for the nearest-vertex skin transfer)
    OP, OW, OI = [], [], []
    for s in segs:
        ip, iv = next(((p, v) for p, v in descs.items() if v[2] == s["idx"] and v[1] in (2, 4)), (None, None))
        starts = sorted({x["first"] for x in segs if x["idx"] == s["idx"]} | {iv[0]})
        end = starts[starts.index(s["first"]) + 1] if starts.index(s["first"]) + 1 < len(starts) else iv[0]
        ind = np.frombuffer(bytes(gpu), "<u2", end - s["first"], goff + iv[3] + s["first"] * 2).astype(np.int64)
        n = struct.unpack_from("<I", rec, s["w11"] + 0x18)[0]
        if n == 0:
            continue
        PB = _stream(bytes(rec), bytes(gpu), goff, alloc, descs[s["pos"]], s["base"], s["base"] + n)
        OP.append(np.ascontiguousarray(PB[:, :12]).view("<f4").reshape(n, 3))
        OW.append(np.frombuffer(bytes(rec), "<f4", n * 4, s["w11"] + 0x20).reshape(n, 4))
        OI.append(np.frombuffer(bytes(rec), "<u4", n * 4, s["w12"] + 0x20).reshape(n, 4))
    OP, OW, OI = np.concatenate(OP), np.concatenate(OW), np.concatenate(OI)
    # ---- new mesh grouped by target material
    V, VT, VN, groups = _read_obj_materials(obj_path)
    target, diff = _make_target(obj_path, hashes, mats, mat_map)
    per = {}
    for name, tris in groups.items():
        t = target(name)
        per.setdefault(t, []).extend(tris)
        log("OBJ material %-28s -> model material %d (%s)" % (name, t, diff.get(t) or "%08x" % hashes[t]))
    if len(per) > len(segs):
        raise ValueError("%d materials but only %d segments" % (len(per), len(segs)))
    slots = {}
    for k, (t, tris) in enumerate(sorted(per.items())):
        keys = sorted({c for f in tris for c in f})
        pos = {c: i for i, c in enumerate(keys)}
        P = V[[c[0] for c in keys]]
        UV = np.array([[VT[c[1]][0], 1.0 - VT[c[1]][1]] if c[1] >= 0 else [0, 0] for c in keys], np.float32)
        tri = [(pos[a], pos[b], pos[c]) for a, b, c in tris]
        if len(VN) and all(c[2] >= 0 for c in keys):
            N = VN[[c[2] for c in keys]]
            ln = np.linalg.norm(N, axis=1, keepdims=True)
            N = N / np.where(ln > 0, ln, 1)
        else:
            N = _normals(P, tri)
        T = _tangents(P, UV, N, tri)
        # skin = nearest original vertex
        try:
            from scipy.spatial import cKDTree
            nn = cKDTree(OP).query(P)[1]
        except Exception:
            nn = np.concatenate([np.argmin(((P[i:i + 256, None, :] - OP[None]) ** 2).sum(2), axis=1) for i in range(0, len(P), 256)])
        slots[k] = dict(mat=t, P=P, UV=UV, N=N, T=T, tri=tri, W=OW[nn], I=OI[nn])
    for k, sg in enumerate(segs):                           # segments the new mesh does not need get one degenerate triangle (a draw call with 0 triangles / stale counts is unsafe)
        if k not in slots:
            ref = slots[min(slots)]
            slots[k] = dict(mat=sg["mat"], P=np.repeat(ref["P"][:1], 3, 0), UV=np.repeat(ref["UV"][:1], 3, 0), N=np.repeat(ref["N"][:1], 3, 0),
                            T=np.repeat(ref["T"][:1], 3, 0), tri=[(0, 1, 2)], W=np.repeat(ref["W"][:1], 3, 0), I=np.repeat(ref["I"][:1], 3, 0))
    nvt = sum(len(x["P"]) for x in slots.values())
    nit = sum(len(x["tri"]) * 3 for x in slots.values())
    log("new mesh: %d materials, %d vertices, %d triangles (original: %d vertices)" % (len(slots), nvt, nit // 3, len(OP)))
    # ---- append the new data behind the record
    def pad(n=0x10):
        while len(rec) % n:
            rec.append(0)
    pad(0x10)
    desc_pos, desc_nrm, desc_uv = (segs[3]["pos"], segs[3]["nrm"], segs[3]["uv"]) if False else (None, None, None)
    # the "B" stream set (position / normal+tangent / UV) serves every segment
    setB = next(s for s in segs if descs[s["nrm"]][1] == 32)
    dpos, dnrm, duv = descs[setB["pos"]], descs[setB["nrm"]], descs[setB["uv"]]
    base_of, o_ = {}, 0
    for k, x in slots.items():
        base_of[k] = o_
        o_ += len(x["P"])
    allP = np.concatenate([x["P"] for x in slots.values()])
    allN = np.concatenate([x["N"] for x in slots.values()])
    allT = np.concatenate([x["T"] for x in slots.values()])
    allUV = np.concatenate([x["UV"] for x in slots.values()])
    one = np.ones((len(allP), 1), np.float32)
    off_pos = len(rec)
    rec += bytes(32) + np.hstack([allP, one]).astype("<f4").tobytes()
    pad()
    off_nrm = len(rec)
    rec += bytes(32) + np.hstack([allN, one, allT, one]).astype("<f4").tobytes()
    pad()
    off_uv = len(rec)
    rec += bytes(32) + allUV.astype("<f2").tobytes()
    pad()
    for sp, off, cnt in ((setB["pos"], off_pos, nvt), (setB["nrm"], off_nrm, nvt), (setB["uv"], off_uv, nvt)):
        struct.pack_into("<II", rec, sp, cnt, descs[sp][1])
        struct.pack_into("<I", rec, sp + 12, off)
    # per segment slot: info block + weights + bone indices
    first = 0
    newind = []
    for k, s in enumerate(segs):
        q = s["q"]
        x = slots.get(k)
        n = len(x["P"])
        rec += bytes(0x20)
        S = len(rec)
        lo, hi = x["P"].min(0), x["P"].max(0)
        rec += struct.pack("<3f", *((lo + hi) / 2))
        rec += struct.pack("<3f", *((hi - lo) / 2)) + struct.pack("<IIIII", 0, len(x["tri"]) * 3, 0, n, 0xFFFFFFFF)
        rec += x["W"].astype("<f4").tobytes()
        w12 = (len(rec) - 0x1c + 15) & ~15
        while len(rec) < w12 + 0x20:
            rec.append(0)
        rec += x["I"].astype("<u4").tobytes()
        struct.pack_into("<I", rec, q + 4, x["mat"])
        struct.pack_into("<I", rec, q + 8, base_of[k])
        struct.pack_into("<I", rec, q + 12, first)
        struct.pack_into("<I", rec, q + 20, S - 0x20)
        for wi, v in zip((6, 7, 8, 9), (setB["pos"] and u(setB["q"] + 24), setB["pos"] and u(setB["q"] + 28), u(setB["q"] + 32), u(setB["q"] + 36))):
            struct.pack_into("<I", rec, q + 4 * wi, v)
        struct.pack_into("<I", rec, q + 44, S + 0xc)
        struct.pack_into("<I", rec, q + 48, w12)
        newind.append(np.array(x["tri"], np.int64).reshape(-1))
        first += len(x["tri"]) * 3
    pad(0x80)
    struct.pack_into("<I", rec, 8, len(rec))
    ibuf = np.concatenate(newind).astype("<u2").tobytes()
    ialloc = (len(ibuf) + 0x7F) & ~0x7F
    ibuf += bytes(ialloc - len(ibuf))
    struct.pack_into("<I", rec, 0x10, ialloc)
    struct.pack_into("<I", rec, 0x14, first * 2)
    idesc = next(p for p, v in descs.items() if v[1] == 2 and v[3] == 0)
    struct.pack_into("<I", rec, idesc, first)
    cpu[o:o + size] = rec
    gpu[goff:goff + alloc] = ibuf
    open(out_cpu, "wb").write(cpu)
    open(out_gpu, "wb").write(gpu)
    log("record grew from 0x%x to 0x%x bytes; wrote %s, %s" % (size, len(rec), out_cpu, out_gpu))
    return nvt, first // 3


# ---------------------------------------------------------------------------------------------------- texture replacement

def replace_textures(cpu_path, gpu_path, replacements, out_cpu, out_gpu, log=print):
    """replacements: {texture name (e.g. 'dragon_diff'): image file (png / jpg / dds ...)}. The texture keeps its format (DXT1 / DXT5) but may get any
    size; mip maps are regenerated. The .gpu.spc grows or shrinks (every later allocation just moves)."""
    cpu = bytearray(open(cpu_path, "rb").read())
    gpu = bytes(open(gpu_path, "rb").read())
    al = _allocs(bytes(cpu))
    want = {k.lower(): v for k, v in replacements.items()}
    pieces, pos, done = [], 0, set()
    new_alloc = {}
    for o, tag, size in records(bytes(cpu)):
        goff, a = al[o]
        data = None
        if tag == TAG_TEXTURE:
            stem = os.path.splitext(os.path.basename(_name(bytes(cpu), o, size).replace(".texture", "")))[0].lower()
            if stem in want:
                old = gpu[goff:goff + struct.unpack_from("<I", cpu, o + 0x14)[0]]
                fmt = old[84:88]
                if fmt not in (b"DXT1", b"DXT5"):
                    raise ValueError("%s: only DXT1 / DXT5 textures can be replaced (found %r)" % (stem, fmt))
                im = Image.open(want[stem]).convert("RGBA")
                w, h = (im.width + 3) // 4 * 4, (im.height + 3) // 4 * 4
                if (w, h) != im.size:
                    im = im.resize((w, h), Image.LANCZOS)
                chain, cw, ch = [], w, h
                while True:                                       # full mip chain down to 1x1 (levels under 4x4 still take one block)
                    lv = im if (cw, ch) == im.size else im.resize((cw, ch), Image.LANCZOS)
                    if cw < 4 or ch < 4:
                        lv = lv.resize((max(cw, 4), max(ch, 4)), Image.NEAREST)
                    bb = io.BytesIO()
                    lv.save(bb, "DDS", pixel_format=fmt.decode())
                    chain.append(bb.getvalue()[128:])
                    if cw == 1 and ch == 1:
                        break
                    cw, ch = max(cw // 2, 1), max(ch // 2, 1)
                hdr = bytearray(old[:128])
                struct.pack_into("<IIII", hdr, 12, h, w, len(chain[0]), 0)
                struct.pack_into("<I", hdr, 28, len(chain))
                data = bytes(hdr) + b"".join(chain)
                struct.pack_into("<I", cpu, o + 0x14, len(data))
                struct.pack_into("<I", cpu, o + 0x5C, len(data))
                struct.pack_into("<II", cpu, o + 0x2C, w, h)
                struct.pack_into("<I", cpu, o + 0x3C, len(chain))
                na = (len(data) + 0x7F) & ~0x7F
                struct.pack_into("<I", cpu, o + 0x10, na)
                data += bytes(na - len(data))
                done.add(stem)
                log("%s: %dx%d, %d mip levels, %d bytes" % (stem, w, h, len(chain), len(data)))
        if data is None:
            data = gpu[goff:goff + a]
        pieces.append(data)
    missing = set(want) - done
    if missing:
        raise ValueError("no such texture: %s" % ", ".join(sorted(missing)))
    open(out_cpu, "wb").write(cpu)
    open(out_gpu, "wb").write(b"".join(pieces))
    return len(done)


# ---------------------------------------------------------------------------------------------------- meshes as arrays (track conversion)

def material_textures(cpu):
    """{material hash: (diffuse texture hash, diffuse texture name)} - the first '_diff' texture that is not a reflection map."""
    tex = {}
    for o, tag, size in records(cpu):
        if tag == TAG_TEXTURE:
            tex[struct.unpack_from("<I", cpu, o + 0x20)[0]] = os.path.splitext(os.path.basename(_name(cpu, o, size).replace(".texture", "")))[0]
    out = {}
    for o, tag, size in records(cpu):
        if tag == TAG_MATERIAL:
            h = struct.unpack_from("<I", cpu, o + 0x20)[0]
            hs = [x for x in (struct.unpack_from("<I", cpu, o + i)[0] for i in range(0x80, size - 3, 4)) if x in tex]
            pick = next((x for x in hs if "_diff" in tex[x] and "ref" not in tex[x]), hs[0] if hs else None)
            if pick is not None:
                out[h] = (pick, tex[pick])
    return out


def model_meshes(cpu, gpu, o, size, al=None):
    """The triangle meshes of the model record at `o`: [dict(P (n,3), T (m,3), N (n,3) or None, UV (n,2) or None, mat = material hash or None)], one per segment.
    Positions are in the model's own space (the big level models are already in world space)."""
    al = al or _allocs(cpu)
    rec = cpu[o:o + size]
    descs = _descs(rec)
    segs = _segments(rec, descs, True)
    goff, alloc = al[o]
    hashes = _mat_hashes(rec)
    out = []
    for k_seg, s in enumerate(segs):
        ip, iv = next(((p, v) for p, v in descs.items() if v[2] == s["idx"] and v[1] in (2, 4)), (None, None))
        if iv is None:
            continue
        # the sector record (index count, vertex count) sits 0x2c after the pointer in the segment entry; the range up to the next segment is not reliable
        ne, nvx = struct.unpack_from("<I", rec, s["w5"] + 0x2C + 0x10)[0], struct.unpack_from("<I", rec, s["w5"] + 0x2C + 0x18)[0]
        if not 0 < ne < 4000000 or ne % 3 or not 0 < nvx < 1000000:
            continue
        dt = "<u2" if iv[1] == 2 else "<u4"
        ind = np.frombuffer(gpu, dt, ne, goff + iv[3] + s["first"] * iv[1]).astype(np.int64)
        pv = descs[s["pos"]]
        vc = nvx
        if int(ind.max()) >= vc or s["base"] + vc > pv[0]:
            continue
        PB = _stream(rec, gpu, goff, alloc, pv, s["base"], s["base"] + vc)
        P = np.ascontiguousarray(PB[:, :12]).view("<f4").reshape(vc, 3).astype(np.float64)
        nv = descs[s["nrm"]] if s["nrm"] is not None else (0, 0, 0, 0)
        N = None
        if nv[1] in (8, 16):                              # half4 normal (+ half4 tangent in the 16 byte level streams)
            NB = _stream(rec, gpu, goff, alloc, nv, s["base"], s["base"] + vc)
            N = np.ascontiguousarray(NB[:, :8]).view("<f2").reshape(vc, 4)[:, :3].astype(np.float64)
        UV = None
        uvd = descs.get(s["uv"]) if s.get("uv") else None
        if uvd is not None and uvd[1] in (4, 8):
            UB = _stream(rec, gpu, goff, alloc, uvd, s["base"], s["base"] + vc)
            UV = (np.ascontiguousarray(UB[:, 4:8]) if uvd[1] == 8 else np.ascontiguousarray(UB)).view("<f2").reshape(vc, 2).astype(np.float64)
        T = ind.reshape(-1, 3)
        T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
        out.append(dict(P=P, T=T, N=N, UV=UV, mat=hashes[s["mat"]] if s["mat"] < len(hashes) else None, seg=k_seg))
    return out


def model_instances(rec):
    """{segment number: [4x4 world matrices (row vector convention)] or None for 'drawn where it is stored'} from the render command stream of a model record.

    The stream is a chain of (type, size, ...) commands ending with type 2.  Type 6 / 16 set up the instances (count, matrix offset from the stream start)
    that the following type 1 (render segment) commands draw; a count of 0 means the stored positions."""
    n = len(rec)
    best = None
    for st in range(0, n - 8, 4):
        t, sz = struct.unpack_from("<hh", rec, st)
        if t not in (0, 1, 5, 6, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17) or not 4 <= sz <= 0x80:
            continue
        p, cnt, has1 = st, 0, False
        while p + 4 <= n:
            t, sz = struct.unpack_from("<hh", rec, p)
            if t == 2:
                break
            if not 0 <= t <= 17 or not 4 <= sz <= 0x80:
                p = -1
                break
            has1 |= t == 1
            p += sz
            cnt += 1
        if p > 0 and has1 and cnt >= 3 and (best is None or cnt > best[1]):
            best = (st, cnt)
            break
    if best is None:
        return {}
    base = best[0]
    out, cur, p = {}, None, base
    while p + 4 <= n:
        t, sz = struct.unpack_from("<hh", rec, p)
        if t == 2:
            break
        if t in (6, 16):
            ni, _cs, _rm, mo = struct.unpack_from("<hhii", rec, p + 4)
            if ni > 0 and 0 <= base + mo and base + mo + 64 * ni <= n:
                cur = [np.frombuffer(rec, "<f4", 16, base + mo + 64 * i).reshape(4, 4).astype(np.float64) for i in range(ni)]
            else:
                cur = None
        elif t == 1:
            seg = struct.unpack_from("<h", rec, p + 4)[0]
            if cur is None:
                out.setdefault(seg, None)
            else:
                out[seg] = (out.get(seg) or []) + cur
        p += sz
    return out
