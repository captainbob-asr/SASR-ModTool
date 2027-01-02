"""Wii .sif/.sig: give already-present textures a 1-bit transparent background and make the materials that draw them alpha-blended.

A swapped-in model's eye / string pictures are imported on opaque materials (the texture record says "no alpha"), so their transparent
background draws as a black rectangle.  Wii CMPR has 1-bit alpha only, so the alpha is rebuilt from the picture itself:
  black    the black background connected to the picture's border becomes transparent (eyes on a black plate)
  outline  the picture is an outline: regions are told apart by the outline and alternate transparent / solid starting from the border
           (a mask-shaped string whose fill is black)
Material changes (copied from the game's own single-texture alpha materials, e.g. the wheel shadow): blend factors SRCALPHA/INVSRCALPHA at
+0x88/+0x8C and the flag bits (word at +0x7C) 0x880 cleared.  Texture record: +0x34 = 0x00010100, +0x38 = data size."""
import struct
import numpy as np
from . import sif as sifmod, wiiwrite, gx
from .modeltex import _box


def _flood(free, seeds):
    from scipy import ndimage
    lab, n = ndimage.label(free)
    keep = np.unique(lab[seeds & free])
    keep = keep[keep > 0]
    return np.isin(lab, keep)


def alpha_black(rgb, thr=12):
    h, w = rgb.shape[:2]
    dark = rgb.max(2) < thr
    border = np.zeros((h, w), bool)
    border[0, :] = border[-1, :] = True
    border[:, 0] = border[:, -1] = True
    bg = _flood(dark, border)
    return np.where(bg, 0, 255).astype(np.uint8)


def alpha_outline(rgb, thr=6, close=2):
    """Regions separated by the outline (gaps of up to ~2*close pixels are closed) alternate transparent / solid from the border."""
    from scipy import ndimage
    ink = rgb.max(2) > thr
    walls = ndimage.binary_dilation(ink, iterations=close)
    lab, n = ndimage.label(~walls)
    h, w = lab.shape
    outer = set(np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]).tolist()) - {0}
    adj = {i: set() for i in range(1, n + 1)}
    k = 2 * close + 2                           # regions on both sides of a closed outline are within this reach
    for dy in range(0, k + 1):
        for dx in range(-k, k + 1):
            if dy == 0 and dx <= 0:
                continue
            ys, ye = 0, h - dy
            xs, xe = max(0, -dx), w - max(0, dx)
            a_ = lab[ys:ye, xs:xe]
            b_ = lab[dy:h, xs + dx:xe + dx]
            m = (a_ > 0) & (b_ > 0) & (a_ != b_)
            for x, y in set(zip(a_[m].tolist(), b_[m].tolist())):
                adj[x].add(y)
                adj[y].add(x)
    state = {r: 0 for r in outer}                # 0 = transparent, 1 = solid
    todo = list(outer)
    while todo:
        r = todo.pop()
        for q in adj[r]:
            if q not in state:
                state[q] = 1 - state[r]
                todo.append(q)
    solid = np.zeros(n + 1, bool)
    for r, s_ in state.items():
        solid[r] = bool(s_)
    idx = ndimage.distance_transform_edt(lab == 0, return_distances=False, return_indices=True)
    near = lab[idx[0], idx[1]]                   # every pixel takes the region nearest to it
    return np.where(solid[near] | ink, 255, 0).astype(np.uint8)


def _levels(wd, h, n):
    out = []
    for _ in range(n):
        out.append((wd, h))
        wd, h = max(8, wd // 2), max(8, h // 2)
    return out


def cutout(sif_path, sig_path, out_sif, out_sig, textures, mode="black", forest=0, log=print):
    """textures: texture names (case-insensitive, extension ignored).  Every texture of the forest with that name is patched
    (a model keeps one copy per LOD set)."""
    sif_buf, sig_buf = open(sif_path, "rb").read(), open(sig_path, "rb").read()
    model = sifmod.load(sif_buf, sig_buf, platform="wii")
    w = wiiwrite.Writer(sif_buf, sig_buf, data_offset=model.forests[forest].data_offset)
    F, G = w.F, w.G
    wfo = w.model.forests[forest]
    be = lambda o: struct.unpack_from(">I", F, o)[0]
    want = {t.lower().rsplit(".", 1)[0] for t in textures}
    recs = {}                                    # texture record offset -> mode
    mats = set()
    n_mat = 0
    for tree in wfo.trees:
        for br in tree.branches:
            for me in br.meshes:
                for wp in me.primitives:
                    mk = be(wp.offset + 0xA0)
                    nt, tp = be(mk + 144), be(mk + 148)
                    for i in range(nt):
                        so = be(tp + 4 * i)
                        tr = be(so + 4)
                        name = _rec_name(F, tr)
                        if name.lower().rsplit(".", 1)[0] in want:
                            recs[tr] = name
                            mats.add(mk)
    if not recs:
        raise ValueError("none of these textures is drawn by a material: %s" % ", ".join(textures))
    gpu = wfo.gpu_offset
    for tr, name in recs.items():
        wd, h = struct.unpack_from(">HH", F, tr + 0x0C)
        fmt = be(tr + 0x10)
        if fmt != 0xE:
            log("skip %s: not CMPR" % name)
            continue
        nlev = int(round(struct.unpack_from(">f", F, tr + 0x28)[0])) or 1
        ptr = be(tr + 0x48) + gpu
        lv = _levels(wd, h, nlev)
        sizes = [(-(-a // 8)) * (-(-b // 8)) * 32 for a, b in lv]
        data = bytes(G[ptr:ptr + sum(sizes)])
        base = gx.decode_cmpr(data[:sizes[0]], -(-wd // 8) * 8, -(-h // 8) * 8)[:h, :wd]
        al = (alpha_outline if mode == "outline" else alpha_black)(base[..., :3])
        img = np.ascontiguousarray(np.dstack([base[..., :3], al]))
        out = b""
        for (a, b), sz in zip(lv, sizes):
            cur = _box(img, a, b)
            ph, pw = -(-b // 8) * 8, -(-a // 8) * 8
            if (ph, pw) != cur.shape[:2]:
                cur = np.pad(cur, ((0, ph - cur.shape[0]), (0, pw - cur.shape[1]), (0, 0)), mode="edge")
            enc = gx.encode_cmpr(np.ascontiguousarray(cur))
            assert len(enc) == sz
            out += enc
        G[ptr:ptr + len(out)] = out
        struct.pack_into(">I", F, tr + 0x34, 0x00010100)
        struct.pack_into(">I", F, tr + 0x38, len(out))
        log("%s: %.0f%% of the picture is transparent now" % (name, 100.0 * float((al == 0).mean())))
    for mk in mats:
        fl = be(mk + 0x7C)
        struct.pack_into(">I", F, mk + 0x7C, fl & ~0x880)
        struct.pack_into(">I", F, mk + 0x88, 2)
        struct.pack_into(">I", F, mk + 0x8C, 3)
        n_mat += 1
    a, b = w.finish()
    open(out_sif, "wb").write(bytes(a))
    open(out_sig, "wb").write(bytes(b))
    log("%d texture(s), %d material(s) set to alpha blending" % (len(recs), n_mat))
    return len(recs)


def _rec_name(F, tr):
    p = struct.unpack_from(">I", F, tr)[0]
    if p + 1 >= len(F):
        return ""
    e = F.index(b"\0", p)
    return bytes(F[p:e]).decode("latin-1")
