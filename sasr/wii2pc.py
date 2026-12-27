"""Convert a Wii model (.sif/.sig) to a PC (.zif/.zig) model, using the PC model of the same character as the donor.

The Wii and PC files of one character have the same trees, branches and meshes (skeleton, materials, textures, shaders), but the
primitives are split differently.  The PC file is kept as it is; for every mesh the geometry of the Wii mesh (positions, normals,
UVs, skin weights) is written into the PC primitives, grouped by material name: the first PC primitive of a material receives
all the Wii faces of that material, further PC primitives of the same material are emptied.  Wii skin recipes are turned into
PC (weight, palette index) pairs through the PC mesh's bone palette.  Face-morph primitives (PC positions with morph targets)
are left untouched.  Output is the decompressed PC form (u32 length + data), like the files the game reads.
"""
import numpy as np

from . import sif as S
from . import sifpcimport as PI
from . import wiiwrite as WW


def _palette_map(mesh, tree, branch_index):
    pal = list(mesh.bone_indices)
    pos = {b: i for i, b in enumerate(pal)}
    cache = {}

    def to_pal(b):
        if b in cache:
            return cache[b]
        k = b
        while k >= 0 and k not in pos:                    # a bone outside the palette: use its nearest ancestor that is in it
            k = tree.branches[k].parent
        r = pos.get(k, pos.get(branch_index, 0))
        cache[b] = r
        return r
    return to_pal


def convert(pc_zif, pc_zig, wii_sif, wii_sig, log=print):
    pc, report = convert_into(pc_zif, pc_zig, wii_sif, wii_sig, log)
    out_zif, out_zig = pc.finish()
    return out_zif, out_zig, report


def convert_into(pc_zif, pc_zig, wii_sif, wii_sig, log=print):
    """Geometry conversion; -> (PCFile not yet finished, report)."""
    pc = PI.PCFile(pc_zif, pc_zig)
    wm0 = S.load(bytes(wii_sif), bytes(wii_sig), platform="wii")
    w = WW.Writer(wii_sif, wii_sig, data_offset=wm0.forests[0].data_offset)
    wm = w.model
    report = []
    for fi, pfo in enumerate(pc.model.forests):
        if fi >= len(wm.forests):
            break
        wfo = wm.forests[fi]
        if fi > 0:
            report.append("forest %d skipped (only the first forest is converted)" % fi)
            continue
        for ti, ptree in enumerate(pfo.trees):
            if ti >= len(wfo.trees):
                break
            wtree = wfo.trees[ti]
            rc = WW.Recipes(w.F, wtree.offset, wtree.branches)
            for bi, pb in enumerate(ptree.branches):
                if bi >= len(wtree.branches):
                    break
                wb = wtree.branches[bi]
                for mi, pmesh in enumerate(pb.meshes):
                    if mi >= len(wb.meshes):
                        break
                    msg = _mesh(pc, fi, ptree, bi, pmesh, wb.meshes[mi], rc)
                    if msg:
                        report.append("tree %d %s: %s" % (ti, (pmesh.name or pb.name).split("|")[-1], msg))
    return pc, report


def _mesh(pc, fi, ptree, bidx, pmesh, wmesh, rc):
    wprims = [p for p in wmesh.primitives if len(p.positions) and p.indices and p.material is not None
              and not getattr(p, "wii_src", {"pos": (False,)})["pos"][0]]
    by_name = {}
    for p in wprims:
        by_name.setdefault(p.material.name, []).append(p)
    to_pal = _palette_map(pmesh, ptree, bidx) if pmesh.bone_indices else None
    done = set()
    notes = []
    for pp in pmesh.primitives:
        if pp.positions is None or not len(pp.positions):
            continue
        src = pp.pc_src
        if src["decl_skinned"] and src["pstride"] > 12:        # face morph primitive: keep as it is
            continue
        name = pp.material.name if pp.material else None
        if name not in by_name:
            notes.append("no Wii geometry for material %s (kept)" % name)
            continue
        if name in done:
            P = np.zeros((3, 3), np.float64)
            PI.rebuild_primitive(pc, fi, pp, P, np.array([[0, 1, 0]] * 3), np.zeros((3, 2)), [[0, 0, 0]], _one_skin(pp, to_pal, bidx), keep_bounds=True)
            continue
        done.add(name)
        Ps, Ns, UVs, Ts, K = [], [], [], [], []
        base = 0
        for wp in by_name[name]:
            n = len(wp.positions)
            Ps.append(np.asarray(wp.positions, np.float64))
            Ns.append(np.asarray(wp.normals, np.float64) if wp.normals is not None else np.tile([0.0, 1.0, 0.0], (n, 1)))
            UVs.append(np.asarray(wp.uvs, np.float64) * [1, -1] + [0, 1] if wp.uvs is not None else np.zeros((n, 2)))   # V is flipped between Wii and PC
            Ts.append(np.asarray(wp.indices, np.int64) + base)
            keys = wp.wii_src["keys"]
            K += [k[3] if len(k) > 3 else 0xFFFF for k in keys]
            base += n
        P = np.concatenate(Ps)
        skin = None
        if (1, 0) in src["els"] and to_pal is not None:
            skin = np.zeros((len(P), 4, 2), np.uint8)
            own = to_pal(bidx)
            for i, r in enumerate(K):
                if r == 0xFFFF or r >= len(rc.entries):
                    skin[i, 0] = (255, own)
                    continue
                ids, ws = rc.entries[r]
                acc = {}
                for pid, wv in zip(ids, ws):
                    b = rc.pure[pid] if pid < len(rc.pure) else bidx
                    q = to_pal(b)
                    acc[q] = acc.get(q, 0.0) + wv
                top = sorted(acc.items(), key=lambda kv: -kv[1])[:4]
                tot = sum(x for _, x in top) or 1.0
                vals = [int(round(x / tot * 255)) for _, x in top]
                vals[0] += 255 - sum(vals)
                for k, ((q, _x), wv) in enumerate(zip(top, vals)):
                    skin[i, k] = (wv, q)
        PI.rebuild_primitive(pc, fi, pp, P, np.concatenate(Ns), np.concatenate(UVs), np.concatenate(Ts), skin, keep_bounds=True)
    return "; ".join(notes)


def _one_skin(pp, to_pal, bidx):
    if (1, 0) in pp.pc_src["els"] and to_pal is not None:
        sk = np.zeros((3, 4, 2), np.uint8)
        sk[:, 0] = (255, to_pal(bidx))
        return sk
    return None
