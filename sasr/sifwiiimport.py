"""Write edited OBJ geometry back into a copy of a Wii .sif/.sig (same topology only).

The OBJs come from `sif-export`. Every vertex of a Wii primitive is a triple of indices into shared attribute arrays (position,
normal, UV) that live in the .sig (the blend-shape position stream of heads lives in the .sif). Only those array entries are
rewritten, and only for vertices whose value actually changed, so everything untouched stays byte-identical. Vertex and
face counts, order and the display lists never change, so skinning, LODs and animations keep working.
"""
import glob
import os
import re
import struct

import numpy as np

from . import sif as sifmod
from . import sifwii as W

_FMT = {0: ">u1", 1: ">i1", 2: ">u2", 3: ">i2", 4: ">f4"}


def _corner(tok):
    f = tok.split("/")
    return (int(f[0]) - 1, int(f[1]) - 1 if len(f) > 1 and f[1] else -1, int(f[2]) - 1 if len(f) > 2 and f[2] else -1)


def _parse_obj(path, raw_v=False):
    """[(branch index, {v, vt, vn, faces})] in file order. Vertices of an object are the primitives' vertices one after another
    (sif-export writes them that way and Blender keeps the order); vt/vn are only trusted when their count matches.
    faces: [(material name, [corner (v, vt, vn) with global 0-based indices])]; also returns the global v/vt/vn arrays.
    V is flipped (1 - v) unless raw_v: PC and Xbox 360 models store V the other way round from Wii."""
    objs = []
    G = dict(v=[], vt=[], vn=[])
    mat = ""
    for line in open(path, "r", errors="replace"):
        if line.startswith("o "):
            m = re.search(r"_(\d+)(?:\.\d+)?\s*$", line.strip())      # Blender appends .001 to duplicated names
            objs.append((int(m.group(1)) if m else -1, dict(v=[], vt=[], vn=[], faces=[], name=line[2:].strip())))
        elif line.startswith("usemtl"):
            mat = line.split(None, 1)[1].strip() if len(line.split()) > 1 else ""
        elif line[:2] == "v ":
            x = [float(t) for t in line.split()[1:4]]
            G["v"].append(x)
            if objs:
                objs[-1][1]["v"].append(x)
        elif line[:3] == "vt ":
            u, v = line.split()[1:3]
            G["vt"].append([float(u), float(v) if raw_v else 1.0 - float(v)])
            if objs:
                objs[-1][1]["vt"].append(G["vt"][-1])
        elif line[:3] == "vn ":
            x = [float(t) for t in line.split()[1:4]]
            G["vn"].append(x)
            if objs:
                objs[-1][1]["vn"].append(x)
        elif line[:2] == "f " and objs:
            objs[-1][1]["faces"].append((mat, [_corner(t) for t in line.split()[1:]]))
    return objs, G


def _fore_base(sif):
    o = 0
    while o + 16 <= len(sif):
        size, _s2, marker = struct.unpack_from(">III", sif, o + 4)
        if marker != 0x44332211 or size < 16:
            break
        if sif[o:o + 4] == b"FORE":
            return o + 16
        o += size
    raise ValueError("no FORE chunk")


def _encode(attr, vals):
    """vals (n, ncomp) floats -> bytes per row (ncomp components in the attribute's storage type)."""
    st = attr["stype"]
    dt = np.dtype(_FMT[st])
    v = np.asarray(vals, np.float64)
    if st != 4:
        v = v * float(1 << attr["frac"]) if attr["frac"] else v
        info = np.iinfo(dt.newbyteorder("="))
        v = np.clip(np.rint(v), info.min, info.max)
    return v.astype(dt).tobytes()


def import_obj(sif_path, sig_path, folder, out_sif, out_sig, all_lods=False, tol=2e-5, log=print):
    sif_buf = open(sif_path, "rb").read()
    sig_buf = open(sig_path, "rb").read()
    model = sifmod.load(sif_buf, sig_buf, platform="wii")
    sif_out, sig_out = bytearray(sif_buf), bytearray(sig_buf)
    base = _fore_base(sif_buf)
    stem_re = re.compile(r"(?:_forest(\d+))?_tree(\d+)\.obj$", re.I)
    files = sorted(f for f in glob.glob(os.path.join(folder, "*.obj")) if stem_re.search(f))
    if not files:
        raise ValueError("no *_treeNN.obj files in %s" % folder)
    changed_v = 0
    replace = []
    for path in files:
        mm = stem_re.search(path)
        fo = model.forests[int(mm.group(1) or 0)]
        ti = int(mm.group(2))
        if ti >= len(fo.trees):
            raise ValueError("%s: no tree %d" % (os.path.basename(path), ti))
        groups = sifmod.tree_groups(fo.trees[ti], all_lods)
        objs, GL = _parse_obj(path)
        by_bidx = {}
        for ob in objs:
            by_bidx.setdefault(ob[0], []).append(ob)
        pairs = []
        for g in groups:                                  # Blender may reorder objects: match by the branch number in the name
            lst = by_bidx.get(g[1])
            if lst:
                pairs.append((g, lst.pop(0)))
        if not pairs and len(files) == 1:
            _fb = sifmod.single_object_fallback(fo.trees[ti], objs, log)
            if _fb:
                groups, pairs = _fb
                all_lods = True
        if not pairs:
            raise ValueError("%s: none of its objects match this model: object names must end in the branch number of the exported ones (_2 ...), or the OBJ may hold ONE object, which then replaces the tree's main mesh; otherwise re-export into an empty folder"
                             % os.path.basename(path))
        edits = {}                                     # (is_sif, attr ptr, idx) -> [(attr, values)]
        for (gname, bidx, prims), (obidx, oprims) in pairs:
            total = sum(len(p.positions) for p in prims)
            tris_old = sum(len(p.indices) // 3 for p in prims)
            tris_new = sum(max(0, len(c) - 2) for _m, c in oprims["faces"])
            known = _mat_names(fo.trees[ti], groups)
            new_mat = any(m not in known and re.sub(r"\.\d+$", "", m) not in known for m, _c in oprims["faces"])   # a material the model has not got
            if obidx == bidx and oprims["faces"] and (len(oprims["v"]) != total or tris_new != tris_old or new_mat):   # other vertex / face count
                replace.append((int(mm.group(1) or 0), ti, bidx, gname, prims, oprims, GL, groups, path))     # different mesh: rebuilt below
                continue
            if obidx != bidx or len(oprims["v"]) != total:
                raise ValueError("%s: object %s has %d vertices, expected %d - only moving/reshaping the exported vertices is "
                                 "supported (no added/removed/merged vertices, no replacement meshes)"
                                 % (os.path.basename(path), gname, len(oprims["v"]), total))
            pos0 = 0
            for p in prims:
                n0 = len(p.positions)
                op = {k: (v[pos0:pos0 + n0] if len(v) == total else []) for k, v in oprims.items()}
                pos0 += n0
                src = getattr(p, "wii_src", None)
                if src is None:
                    raise ValueError("not a Wii model")
                n = len(p.positions)
                if len(op["v"]) != n:
                    raise ValueError("%s: %s has %d vertices, expected %d - only moving/reshaping vertices is supported"
                                     % (os.path.basename(path), gname, len(op["v"]), n))
                chans = [("pos", np.asarray(op["v"], np.float64), np.asarray(p.positions, np.float64), src["pos"][1], src["pos"][0], 3)]
                if src["nrm"] is not None and p.normals is not None and len(op["vn"]) == n:
                    nv = np.asarray(op["vn"], np.float64)
                    ln = np.linalg.norm(nv, axis=1, keepdims=True)
                    ln[ln == 0] = 1
                    chans.append(("nrm", nv / ln, np.asarray(p.normals, np.float64), src["nrm"], False, 3))
                if src["uv"] is not None and p.uvs is not None and len(op["vt"]) == n:
                    chans.append(("uv", np.asarray(op["vt"], np.float64), np.asarray(p.uvs, np.float64), src["uv"], False, 2))
                for ci, (name, new, old, attr, in_sif, nc) in enumerate(chans):
                    tl = tol if name != "nrm" else 2e-3
                    bad = np.where(np.abs(new[:, :nc] - old[:, :nc]).max(axis=1) > tl)[0]
                    for i in bad:
                        idx = src["keys"][i][{"pos": 0, "nrm": 1, "uv": 2}[name]]
                        edits.setdefault((in_sif, attr["ptr"], idx, name), (attr, []))[1].append(new[i, :nc])
        for (in_sif, ptr, idx, name), (attr, vals) in edits.items():
            v = np.mean(vals, axis=0)
            if name == "nrm":
                v = v / (np.linalg.norm(v) or 1)
            ncomp = attr["ncomp"]
            row = np.zeros((1, ncomp))
            row[0, :len(v)] = v
            raw = _encode(attr, row)
            if name == "pos" and attr["stype"] != 4:
                lim = 32767.0 / (1 << attr["frac"])
                if np.abs(v).max() > lim:
                    log("warning: a position beyond +-%.2f was clamped (this mesh stores 16-bit fixed point)" % lim)
            if in_sif:
                o = base + fo.data_offset + ptr + idx * attr["stride"] + attr["offset"]
                sif_out[o:o + len(raw)] = raw
            else:
                o = ptr + idx * attr["stride"] + attr["offset"]
                sig_out[o:o + len(raw)] = raw
            changed_v += 1
        log("%s: %d attribute entr%s rewritten" % (os.path.basename(path), len(edits), "y" if len(edits) == 1 else "ies"))
    if replace:
        from . import wiiwrite
        for fidx in sorted({r[0] for r in replace}):
            doff = model.forests[fidx].data_offset
            w = wiiwrite.Writer(bytes(sif_out), bytes(sig_out), data_offset=doff)
            for item in [r for r in replace if r[0] == fidx]:
                log(_replace_mesh(w, *item, all_lods=all_lods))
                changed_v += 1
            _register_textures(w)
            sif_out, sig_out = w.finish()
            sif_out, sig_out = bytearray(sif_out), bytearray(sig_out)
    if replace:                                       # extra primitives start out sharing their template's material
        from . import wiiunshare
        a, b, _n = wiiunshare.unshare(bytes(sif_out), bytes(sig_out), log)
        sif_out, sig_out = bytearray(a), bytearray(b)
    open(out_sif, "wb").write(bytes(sif_out))
    open(out_sig, "wb").write(bytes(sig_out))
    return changed_v


def _mat_names(tree, groups):
    """usemtl name (as sif-export writes it) -> material offset, for one tree. The export numbers the materials over every
    mesh of the tree (all LODs), so those numbers are accepted too when only the main meshes are imported."""
    out = _mat_names1(tree, sifmod.tree_groups(tree, True))
    out.update(_mat_names1(tree, groups))
    return out


def _mat_names1(tree, groups):
    mats = {}
    for _g, _b, prims in groups:
        for p in prims:
            mt = p.material
            k = mt.offset if mt else 0
            if k not in mats:
                mats[k] = "%s_%d" % (sifmod._safe(mt.name if mt and mt.name else "mat"), len(mats))
    return {v: k for k, v in mats.items()}


def _nearest(P, Q, k=3):
    """indices (m, k) and distances of the k nearest rows of Q for every row of P."""
    idx = np.zeros((len(P), k), np.int64)
    dist = np.zeros((len(P), k))
    for s in range(0, len(P), 512):
        d = ((P[s:s + 512, None, :] - Q[None, :, :]) ** 2).sum(2)
        part = np.argsort(d, axis=1)[:, :k]
        idx[s:s + 512] = part
        dist[s:s + 512] = np.sqrt(np.take_along_axis(d, part, 1))
    return idx, dist


def _clone_prim(w, prim_off):
    """Copy of a primitive record (with its vertex-stream descriptor and attribute table, which sit right behind it) at the end of the
    .sif; geometry gets rebuilt into it afterwards.  Lets one mesh gain more primitives (one per extra material)."""
    F = w.F
    vs = W.be32(F, prim_off + 0x110)
    ai = W.be32(F, vs + 4)
    n = 0
    while ai + 16 * n < len(F) and F[ai + 16 * n] != 0x0F:
        n += 1
    end = ai + 16 * (n + 1)
    if not (prim_off < vs < end and prim_off < ai < end):
        raise ValueError("this primitive cannot be copied (its vertex stream is not stored behind it)")
    blob = bytearray(F[prim_off:end])
    new = w.alloc_f(bytes(blob), 0x20)
    d = new - prim_off
    for fld in (0xA8, 0x110):
        v = W.be32(F, prim_off + fld)
        if prim_off <= v < end:
            struct.pack_into(">I", w.F, new + fld, v + d)
    nvs = W.be32(w.F, new + 0x110)
    struct.pack_into(">I", w.F, nvs + 4, ai + d)
    return new


class _Extra:
    """A primitive added to a mesh for a material the model does not have (stands in for a read primitive)."""
    def __init__(self, off, tw, key):
        self.offset, self._key = off, key
        self.skin, self.positions, self.wii_src, self.material = tw.skin, tw.positions, tw.wii_src, tw.material


def _replace_mesh(w, fo, ti, bidx, gname, prims, ob, GL, groups, objpath, all_lods=False, tol=0.12, max_tex=512):
    """Rebuild the primitives of one mesh from a differently shaped OBJ object (materials decide which primitive gets what;
    skin weights come from the nearest vertices of the original mesh)."""
    from . import wiiwrite as WW
    wfo = w.model.forests[fo]                       # fo = forest index
    tree = wfo.trees[ti]
    # position of this group among the meshes of its branch (LOD meshes of one branch can share the same, truncated, name:
    # compare the primitive lists, not the names, or every LOD after the first would rebuild LOD1 again and stay unchanged)
    gi = next(i for i, g in enumerate(groups) if g[2] is prims)
    occ = sum(1 for g in groups[:gi] if g[1] == bidx)
    mesh = tree.branches[bidx].meshes[occ if all_lods else 0]
    names = _mat_names(tree, groups)
    rc = w.recipes.get(tree.offset)
    if rc is None:
        rc = w.recipes[tree.offset] = WW.Recipes(w.F, tree.offset, tree.branches)
    # original vertices (all primitives of the mesh): position + skin recipe
    oP, oR = [], []
    for p in mesh.primitives:
        src = getattr(p, "wii_src", None)
        if p.positions is None or not len(p.positions) or src is None:
            continue
        oP.append(np.asarray(p.positions, np.float64))
        oR += [k[3] if len(k) > 3 else 0xFFFF for k in src["keys"]]
    if not oP:
        raise ValueError("mesh %s has no readable geometry to take skin weights from" % gname)
    oP = np.concatenate(oP)
    oR = np.asarray(oR)
    # new geometry per material
    groups_new = {}
    mtl = _read_mtl(objpath, keep_missing=True)
    cands = [wp for wp in mesh.primitives
             if wp.material and wp.positions is not None and len(wp.positions) and getattr(wp, "wii_src", None) is not None
             and not wp.wii_src["pos"][0]]

    def rank(wp):          # a new material should land on a plain opaque, single-texture, big primitive (not fur / eyes / glass)
        tx = wp.material.textures
        opaque = all(W.be32(w.F, t.offset + 0x34) == 0xFF000000 for _f, t in tx) if tx else False
        return (not opaque, len(tx), -len(wp.positions))

    ranked = sorted(cands, key=rank)
    free = list(dict.fromkeys(wp.material.offset for wp in ranked))
    extra = []                                            # (key, template primitive) of the primitives to add
    own_tex = {t.name.lower().rsplit(".", 1)[0] for t in tree_textures(w)}
    own_off = {t.name.lower().rsplit(".", 1)[0]: t.offset for t in tree_textures(w)}
    new_tex = {}                                          # material key -> PNG path to turn into a new texture
    mat_of = {}                                           # usemtl name -> material key
    for mname, corners in ob["faces"]:
        if mname not in mat_of:
            base = re.sub(r"\.\d+$", "", mname)
            key = names.get(mname, names.get(base))
            matched = key is not None
            if key is None:                                # a material the model does not have: takes the next free primitive
                avail = [k for k in free if k not in mat_of.values()]
                if avail:
                    key = avail[0]
                else:                                      # more materials than primitives: the mesh gets an extra primitive for it
                    key = ("new", len(extra))
                    extra.append((key, ranked[0]))
            mat_of[mname] = key
            png = mtl.get(mname) or mtl.get(base)
            stem = os.path.splitext(os.path.basename(png))[0].lower() if png else None
            if png and stem not in own_tex:
                if not os.path.exists(png):
                    raise ValueError("%s: texture %s (material %s) is not in the model and the PNG was not found next to the OBJ" % (gname, png, mname))
                new_tex[key] = (png, None)
            elif png and not matched:
                # a material of another part (the model swapped in comes from the same file, e.g. MeeMee's GONGON_D): its texture is
                # already in the model, but the free slot this mesh was given draws another one -> a new material using that texture
                new_tex[key] = (png, own_off[stem])
        groups_new.setdefault(mat_of[mname], []).append(corners)
    tmpl_mat = dict((k, tw.material.offset) for k, tw in extra)
    new_mats = {k: _new_material(w, tree, mesh, tmpl_mat.get(k, k), png, max_tex, wfo.gpu_offset, tex_off=to) for k, (png, to) in new_tex.items()}
    added = []
    for k, tw in extra:
        ex = _Extra(_clone_prim(w, tw.offset), tw, k)
        w.pf(">I", ex.offset + 0xA0, new_mats.get(k, tw.material.offset))
        added.append(ex)
    allP = np.asarray([GL["v"][c[0]] for _m, cs in ob["faces"] for c in cs], np.float64)
    done_mats = set()
    summary = []
    for wp in list(mesh.primitives) + added:
        mkey = getattr(wp, "_key", None) or (wp.material.offset if wp.material else 0)
        if wp.positions is None or not len(wp.positions) or getattr(wp, "wii_src", None) is None:
            continue
        faces = groups_new.get(mkey) if mkey not in done_mats else None
        done_mats.add(mkey)
        if not faces and wp.wii_src["pos"][0]:
            # blend-shape (face morph) primitive: its vertex stream is special, so nothing new goes in; it just draws nothing
            for o in (0xF8, 0x100):
                if W.be32(w.F, wp.offset + o + 0 if o == 0xF8 else wp.offset + o):
                    w.pf(">I", wp.offset + o, 0)
            w.pf(">II", wp.offset + 0x10, 0, 0)
            summary.append("hidden (face morph primitive)")
            continue
        if faces:
            cid, P, N, UV, tris = {}, [], [], [], []
            for corners in faces:
                ids = []
                for c in corners:
                    if c not in cid:
                        cid[c] = len(P)
                        P.append(GL["v"][c[0]])
                        UV.append(GL["vt"][c[1]] if c[1] >= 0 and GL["vt"] else [0, 0])
                        N.append(GL["vn"][c[2]] if c[2] >= 0 and GL["vn"] else [0, 1, 0])
                    ids.append(cid[c])
                for i in range(1, len(ids) - 1):
                    tris += [ids[0], ids[i], ids[i + 1]]
            P = _arm_fit(np.asarray(P, np.float64), allP, oP)
        else:
            P = np.asarray([[0, 0, 0], [1e-3, 0, 0], [0, 1e-3, 0]], np.float64)
            N = [[0, 1, 0]] * 3
            UV = [[0, 0]] * 3
            tris = [0, 1, 2]
        skinned = wp.skin is not None
        rec = None
        if skinned:
            idx, dist = _nearest(P, oP, 3)
            rec = np.zeros(len(P), np.int64)
            for i in range(len(P)):
                wts = {}
                for j in range(3):
                    r = int(oR[idx[i, j]])
                    if r == 0xFFFF or r >= len(rc.entries):
                        r = 0
                    wt = 1.0 / (dist[i, j] + 1e-4) ** 2 if j else 1.0 / (dist[i, 0] + 1e-4) ** 2
                    ids, ws = rc.entries[r]
                    for pid, wv in zip(ids, ws):
                        wts[pid] = wts.get(pid, 0.0) + wv * wt
                top = sorted(wts.items(), key=lambda kv: -kv[1])[:4]
                tot = sum(x for _, x in top)
                rec[i], _e = rc.find({k: x / tot for k, x in top}, tol, True)
        g = dict(P=P, N=np.asarray(N, np.float32), UV=np.asarray(UV, np.float32), tris=tris, rec=rec)
        r = WW.rebuild_primitive(w, wp.offset, g, rc, tol, True, wfo.gpu_offset)
        if not r.ok:
            raise ValueError("%s: could not rebuild a primitive (%s)" % (gname, r.reason))
        if faces and mkey in new_mats:
            w.pf(">I", wp.offset + 0xA0, new_mats[mkey])
        summary.append("%d tris" % r.tris if faces else "emptied")
    if added:                                                 # list the new primitives in the mesh record
        n0, a0 = W.be32(w.F, mesh.offset + 0x10), W.be32(w.F, mesh.offset + 0x14)
        arr = bytes(w.F[a0:a0 + 4 * n0]) + b"".join(struct.pack(">I", ex.offset) for ex in added)
        w.pf(">II", mesh.offset + 0x10, n0 + len(added), w.alloc_f(arr, 4))
        summary.append("%d primitive(s) added for extra materials" % len(added))
    return "%s: rebuilt (%s)" % (gname, ", ".join(summary))


def _arm_zone(A, x0):
    ax = np.abs(A[:, 0])
    return (ax > x0) & (A[:, 1] > 1.7) & (A[:, 1] < 3.4)


def _arm_fit(P, newAll, oldAll):
    """Pose the new mesh's arms onto the original skeleton's arm axis. The skeleton is in a T-pose and every skinned vertex moves
    with its bones relative to that bind pose, so arms that are lower / sloped (A-pose) or shorter than the bones would swing about
    the wrong pivot and tear. The arms are rotated about the shoulder until they lie along the original arm axis (and scaled
    to the original arm length); the torso, legs and head are not touched."""
    P = np.asarray(P, np.float64)
    xr = np.abs(oldAll[:, 0]).max()
    xf = np.abs(newAll[:, 0]).max()
    x0r, x0f = 0.33 * xr, 0.43 * xf
    zo = _arm_zone(oldAll, x0r)
    zn = _arm_zone(newAll, x0f)
    if zo.sum() < 40 or zn.sum() < 40:
        return P
    fn = newAll[zn]
    b, a = np.polyfit(np.abs(fn[:, 0]), fn[:, 1], 1)                 # new arm axis: y = a + b |x|
    zf = fn[:, 2].mean()
    yr, zr = oldAll[zo][:, 1].mean(), oldAll[zo][:, 2].mean()
    th = -np.arctan(b)                                                # rotation that makes the axis horizontal
    c, sn = np.cos(th), np.sin(th)
    length = np.hypot(xf - x0f, b * (xf - x0f))
    sc = (xr - x0r) / max(length, 1e-6)
    ax = np.abs(P[:, 0])
    ux, uy = ax - x0f, P[:, 1] - (a + b * x0f)
    rx = (c * ux - sn * uy) * sc
    ry = (sn * ux + c * uy) * sc
    full = P.copy()
    sx = np.where(P[:, 0] < 0, -1.0, 1.0)
    full[:, 0] = sx * (x0r + rx)
    full[:, 1] = yr + ry
    full[:, 2] = zr + (P[:, 2] - zf) * sc
    # only what lies along the arm axis is arm: a big head (e.g. Strong Bad's egg) reaches as far out as the shoulders and used to be
    # dragged toward the arm line at its sides
    prox = np.clip((0.8 - np.abs(P[:, 1] - (a + b * ax))) / 0.35, 0, 1)
    blend = np.clip((ax - 0.35 * xf) / max(0.15 * xf, 1e-6), 0, 1) * ((P[:, 1] > 1.7) & (P[:, 1] < 3.4)) * prox
    return (1 - blend)[:, None] * P + blend[:, None] * full


def _read_mtl(objpath, keep_missing=False):
    """material name -> path of its diffuse PNG (map_Kd) for the OBJ's .mtl file(s)."""
    out = {}
    folder = os.path.dirname(objpath)
    mtls = []
    for line in open(objpath, "r", errors="replace"):
        if line.startswith("mtllib"):
            mtls.append(line.split(None, 1)[1].strip())
    for m in mtls:
        mp = os.path.join(folder, m)
        if not os.path.exists(mp):
            continue
        cur = None
        for line in open(mp, "r", errors="replace"):
            t = line.strip()
            if t.startswith("newmtl"):
                cur = t.split(None, 1)[1].strip()
            elif t.lower().startswith("map_kd") and cur:
                fn = t.split(None, 1)[1].strip().split()[-1].replace("\\", "/")
                cands = [fn, os.path.join(folder, fn), os.path.join(folder, os.path.basename(fn)),
                         os.path.join(folder, "textures", os.path.basename(fn))]
                for c in cands:
                    if os.path.exists(c):
                        out[cur] = c
                        break
                else:
                    if keep_missing:
                        out[cur] = fn        # PNG not on disk: fine when the texture is already in the model (matched by its name)
    return out


def tree_textures(w):
    seen = {}
    for fo in w.model.forests:
        for t in getattr(fo, "textures", {}).values():
            seen[t.offset] = t
    return list(seen.values())


def _new_texture(w, png, template_off, max_tex, gpu_off=0):
    """Append a new Wii texture (always CMPR) and its record; returns the record offset."""
    from PIL import Image
    from . import gx
    from .modeltex import _box
    img = np.ascontiguousarray(np.array(Image.open(png).convert("RGBA")))
    h, wd = img.shape[:2]
    while max(wd, h) > max_tex:
        wd, h = max(8, wd // 2), max(8, h // 2)
    wd, h = max(8, wd // 8 * 8), max(8, h // 8 * 8)
    img = _box(img, wd, h)
    # this game's texture records: 0x34 = 0xFF000000 for opaque textures, 0x00010100 (+ data size at 0x38) for ones with
    # 1-bit alpha; the alpha mode follows the material being replaced (hair = alpha, skin/clothes = opaque)
    alpha = struct.unpack_from(">I", w.F, template_off + 0x34)[0] != 0xFF000000
    if not alpha:
        img = img.copy()
        img[..., 3] = 255
    enc = gx.encode_cmpr
    fmt = 0xE
    levels = []
    lw, lh, cur = wd, h, img
    while True:
        ph, pw = -(-cur.shape[0] // 8) * 8, -(-cur.shape[1] // 8) * 8        # a mip level is stored in whole 8x8 blocks
        if (ph, pw) != cur.shape[:2]:
            cur = np.pad(cur, ((0, ph - cur.shape[0]), (0, pw - cur.shape[1]), (0, 0)), mode="edge")
        levels.append(enc(np.ascontiguousarray(cur)))
        if min(lw, lh) <= 8 or len(levels) >= 8:
            break
        lw, lh = lw // 2, lh // 2
        cur = _box(img, lw, lh)
    data = b"".join(levels)
    gptr = w.alloc_g(data)
    rec = bytearray(w.F[template_off:template_off + 0x58])
    name = os.path.basename(png)
    sp = w.alloc_f(name.encode("latin-1", "replace") + b"\0", 4)
    struct.pack_into(">I", rec, 0, sp)
    struct.pack_into(">HH", rec, 0x0C, wd, h)
    struct.pack_into(">I", rec, 0x10, fmt)
    struct.pack_into(">I", rec, 0x1C, 5 if len(levels) > 1 else 1)   # GX min filter (retail: 5 = trilinear, 1 = linear without mips), not the level count
    struct.pack_into(">f", rec, 0x28, float(len(levels)))
    struct.pack_into(">I", rec, 0x38, len(data) if alpha else 0)
    struct.pack_into(">I", rec, 0x48, gptr - gpu_off)
    off = w.alloc_f(bytes(rec), 4)
    w.new_tex = getattr(w, "new_tex", []) + [off]
    return off


def _register_textures(w):
    """The engine only sets up textures that are listed in the forest's texture table (F+8 count, F+0xC pointer, F+0x1C)."""
    new = getattr(w, "new_tex", [])
    if not new:
        return
    F = w.F
    cnt, ptr = W.be32(F, 8), W.be32(F, 0xC)
    old = [W.be32(F, ptr + 4 * i) for i in range(cnt)]
    tab = w.alloc_f(b"".join(struct.pack(">I", x) for x in old + new), 4)
    struct.pack_into(">I", F, 8, cnt + len(new))
    struct.pack_into(">I", F, 0xC, tab)
    if W.be32(F, 0x1C) == ptr:
        struct.pack_into(">I", F, 0x1C, tab)


def _new_material(w, tree, mesh, mkey, png, max_tex, gpu_off=0, tex_off=None):
    """Copy of the material at mkey whose diffuse texture is a new texture made from png (or the model's texture record tex_off)."""
    F = w.F
    nt = W.be32(F, mkey + 144)
    tp = W.be32(F, mkey + 148)
    slots = []
    diffuse = None
    for i in range(nt):
        so = W.be32(F, tp + 4 * i)
        slots.append(bytearray(F[so:so + 0x14]))
        fl = W.be32(F, so)
        if diffuse is None and ((fl >> 16) & 0xFF) == 0x02:
            diffuse = i
    if diffuse is None:
        diffuse = 0
    if tex_off is None:
        tex_off = _new_texture(w, png, W.be32(F, W.be32(F, tp + 4 * diffuse) + 4), max_tex, gpu_off)
    struct.pack_into(">I", slots[diffuse], 4, tex_off)
    total = 0xA0 + 4 * nt + 0x14 * nt
    off = w.alloc_f(b"\0" * total, 0x20)
    rec = bytearray(F[mkey:mkey + 0xA0])
    struct.pack_into(">I", rec, 148, off + 0xA0)
    w.F[off:off + 0xA0] = rec
    for i in range(nt):
        so = off + 0xA0 + 4 * nt + 0x14 * i
        struct.pack_into(">I", w.F, off + 0xA0 + 4 * i, so)
        w.F[so:so + 0x14] = slots[i]
    return off


def retexture(sif_path, sig_path, out_sif, out_sig, trees, texture, only_from=None, forest=0, log=print):
    """Point every material of the given trees (all branches, meshes and LODs) at a texture that is already in the model.
    For a swapped-in character whose own texture sits in the same file (MeeMee's GONGON_D in AiAi's file) but whose meshes were put
    on AiAi's materials (AIAI_DF).  only_from: only materials that draw this texture now (default: every material)."""
    from . import wiiwrite
    sif_buf, sig_buf = open(sif_path, "rb").read(), open(sig_path, "rb").read()
    model = sifmod.load(sif_buf, sig_buf, platform="wii")
    wfo = model.forests[forest]
    w = wiiwrite.Writer(sif_buf, sig_buf, data_offset=wfo.data_offset)
    wfo = w.model.forests[forest]
    own = {t.name.lower().rsplit(".", 1)[0]: t.offset for t in tree_textures(w)}
    want = texture.lower().rsplit(".", 1)[0]
    if want not in own:
        raise ValueError("texture %s is not in the model (it has: %s)" % (texture, ", ".join(sorted(own))))
    src = only_from.lower().rsplit(".", 1)[0] if only_from else None
    cache, n = {}, 0
    for ti in trees:
        if ti >= len(wfo.trees):
            raise ValueError("no tree %d" % ti)
        tree = wfo.trees[ti]
        for br in tree.branches:
            for mesh in br.meshes:
                for wp in mesh.primitives:
                    mt = wp.material
                    if mt is None:
                        continue
                    names = [t.name.lower().rsplit(".", 1)[0] for _f, t in mt.textures]
                    if want in names[:1] or (src and src not in names):
                        continue
                    if mt.offset not in cache:
                        cache[mt.offset] = _new_material(w, tree, mesh, mt.offset, None, 512, wfo.gpu_offset, tex_off=own[want])
                    w.pf(">I", wp.offset + 0xA0, cache[mt.offset])
                    n += 1
        log("tree %d: done" % ti)
    _register_textures(w)
    a, b = w.finish()
    open(out_sif, "wb").write(bytes(a))
    open(out_sig, "wb").write(bytes(b))
    log("%d primitive(s) now draw %s (%d new material(s))" % (n, texture, len(cache)))
    return n
