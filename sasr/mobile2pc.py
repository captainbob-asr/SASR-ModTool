"""Convert a mobile (iOS/Android) track .sif/.sig into a PC (Arcade) .zif/.zig, using any PC model as the donor for the parts a
mobile file does not have (vertex declaration, shader material).

The mobile forest/tree/branch/mesh/primitive records are already laid out like the PC ones, so the forest is kept and patched:
  * every primitive gets a PC vertex stream in the donor's static textured format (float3 position, half4 normal, half2 UV and,
    when the donor material has a normal map, a half4 tangent), new indices and a PC primitive tail; the UV V is flipped (mobile is OpenGL-style)
  * every material becomes a copy of one donor material (its shader) with the mobile diffuse texture (flat normal map if any)
  * textures become DXT1 / DXT5 DDS images with mip maps; the texture table is rebuilt
  * the extra mobile chunk (PVD4) is dropped
Vertex colours (baked lighting) and the mobile material parameters are not carried over.  Untested in the game.
"""
import struct

import numpy as np

from . import sif as S
from . import sifpc
from . import sifpcimport as PI
from . import x360pcmodel as X

u32 = sifpc.u32


class MobileConvertError(Exception):
    pass


def _donor_templates(dpc, prefer=None):
    """Templates from a static, non-skinned donor primitive whose material has a diffuse slot (0x85) and optionally a normal-map
    slot (0x185): vertex declaration, vertex stream record, material block."""
    F = dpc.F[0]
    cands, counts = [], {}
    for fo in dpc.model.forests:
        for t in fo.trees:
            for b in t.branches:
                for me in b.meshes:
                    for p in me.primitives:
                        s = getattr(p, "pc_src", None)
                        if not s or s["decl_skinned"] or not p.material or not set(s["els"]) <= {(3, 0), (5, 0), (6, 0)} or (5, 0) not in s["els"]:
                            continue
                        mo = p.material.offset
                        nt, tp = u32(F, mo + 0x74), u32(F, mo + 0x78)
                        kinds = [u32(F, u32(F, tp + 4 * i)) & 0xFFF for i in range(nt)]
                        if kinds not in ([0x85], [0x85, 0x185]):
                            continue
                        cands.append((kinds, p, s))
                        key = u32(F, mo + 8)
                        counts[key] = counts.get(key, 0) + 1
    if not cands:
        raise MobileConvertError("the donor has no static textured primitive with a plain diffuse (+ normal map) material; use another donor model")

    def name(c):
        return (c[1].material.name or "").lower()

    def bad(c):                                        # shadow / effect materials are blended: poor choice for solid track parts
        return any(w in name(c) for w in ("shadow", "exp", "flash", "glow", "alpha", "glass", "sprite", "particle", "vfx", "trail"))
    if prefer:
        cands = [c for c in cands if prefer.lower() in name(c)] or cands
    cands.sort(key=lambda c: (bad(c), "matte" not in name(c), -counts[u32(F, c[1].material.offset + 8)]))
    kinds, p, s = cands[0]
    nt = len(kinds)
    decl = s["decl"]
    n = u32(F, decl + 4)
    decl_bytes = bytes(F[decl:decl + 8 + 8 * (n + 1)])
    vs_bytes = bytes(F[s["vs"]:s["vs"] + 0x38])
    mo = p.material.offset
    tp = u32(F, mo + 0x78)
    slots = [u32(F, tp + 4 * i) for i in range(nt)]
    end = max([mo + 0x80 + 4 * nt] + [x + 0x14 for x in slots] + [u32(F, mo + 0x10) + 4 * u32(F, mo + 0xC)])
    block = bytes(F[mo:end])
    tex_tpl = bytes(F[u32(F, slots[0] + 4):u32(F, slots[0] + 4) + 0x10])
    return dict(decl=decl_bytes, vs=vs_bytes, mat=block, mat_off=mo, mat_end=end, nt=nt, kinds=kinds, tex=tex_tpl,
                name=p.material.name, els=s["els"], stride=s["stride"])


def _dds_from_rgba(rgba, max_tex, force_dxt5=False):
    h, w = rgba.shape[:2]
    while max(w, h) > max_tex:
        w, h = max(4, w // 2), max(4, h // 2)
    w, h = max(4, w // 4 * 4), max(4, h // 4 * 4)
    img = X._box_down(np.ascontiguousarray(rgba), w, h) if (w, h) != rgba.shape[1::-1] else np.ascontiguousarray(rgba)
    alpha = force_dxt5 or bool((img[..., 3] < 250).any())
    fmt = X.FMT_DXT5 if alpha else X.FMT_DXT1
    if not alpha:
        img = img.copy()
        img[..., 3] = 255
    levels = []
    lw, lh = w, h
    while True:
        levels.append(X._encode_rgba(np.ascontiguousarray(X._box_down(img, lw, lh) if (lw, lh) != (w, h) else img), fmt))
        if lw == 1 and lh == 1:
            break
        lw, lh = max(1, lw // 2), max(1, lh // 2)
    return X._dds_header(w, h, fmt, len(levels), False) + b"".join(levels)


def convert(sif_buf, sig_buf, donor_zif, donor_zig, log=print, max_tex=1024, donor_material=None, scale=1.0, collect=None):
    """scale multiplies every position; collect (a list) receives (positions, triangles, material name) of every primitive."""
    sif_buf, sig_buf = S.unwrap_comp(sif_buf), S.unwrap_comp(sig_buf)
    mob = PI.PCFile(sif_buf, sig_buf)
    mg = bytes(mob.G)
    dpc = PI.PCFile(donor_zif, donor_zig)
    tpl = _donor_templates(dpc, donor_material)
    log("donor material: %s (%d slot(s))" % (tpl["name"], tpl["nt"]))
    fi = 0
    F = mob.F[fi]
    gpu = mob.model.forests[fi].gpu_offset
    mob.chunks = [c for c in mob.chunks if c[0] in (b"FORE", b"RELO")][:2]
    mob.G = bytearray()

    decl_off = mob.alloc_f(fi, tpl["decl"], 0x10)
    textures, tex_recs = {}, []

    def texture(t):
        if t.offset in textures:
            return textures[t.offset]
        rgba = sifpc.decode_texture(mob.model, t)
        if rgba is None:
            log("texture %s not converted" % t.name)
            textures[t.offset] = None
            return None
        g = mob.alloc_g(_dds_from_rgba(rgba, max_tex))
        so = mob.alloc_f(fi, t.name.encode("latin-1", "replace") + b"\0", 4)
        rec = bytearray(tpl["tex"])
        struct.pack_into("<I", rec, 0, so)
        struct.pack_into("<I", rec, 8, g - gpu)
        off = mob.alloc_f(fi, bytes(rec), 4)
        textures[t.offset] = off
        tex_recs.append(off)
        return off

    def white():
        if "white" not in textures:
            g = mob.alloc_g(_dds_from_rgba(np.full((4, 4, 4), 255, np.uint8), 4))
            so = mob.alloc_f(fi, b"WHITE.TGA\0", 4)
            rec = bytearray(tpl["tex"])
            struct.pack_into("<I", rec, 0, so)
            struct.pack_into("<I", rec, 8, g - gpu)
            textures["white"] = mob.alloc_f(fi, bytes(rec), 4)
            tex_recs.append(textures["white"])
        return textures["white"]

    def flat_normal():
        if "flat" not in textures:
            img = np.zeros((4, 4, 4), np.uint8)
            img[:] = (255, 128, 255, 128)
            g = mob.alloc_g(_dds_from_rgba(img, 4, force_dxt5=True))
            so = mob.alloc_f(fi, b"FLAT_NORMAL.TGA\0", 4)
            rec = bytearray(tpl["tex"])
            struct.pack_into("<I", rec, 0, so)
            struct.pack_into("<I", rec, 8, g - gpu)
            textures["flat"] = mob.alloc_f(fi, bytes(rec), 4)
            tex_recs.append(textures["flat"])
        return textures["flat"]

    mats = {}

    def material(m):
        key = m.offset if m else 0
        if key in mats:
            return mats[key]
        base = mob.alloc_f(fi, tpl["mat"], 0x10)
        delta = base - tpl["mat_off"]
        lo, hi = tpl["mat_off"], tpl["mat_end"]
        for o in (0x10, 0x2C, 0x34, 0x78):
            v = struct.unpack_from("<I", F, base + o)[0]
            if lo <= v < hi:
                struct.pack_into("<I", F, base + o, v + delta)
        tp = u32(F, base + 0x78)
        for i in range(tpl["nt"]):
            sp = u32(F, tp + 4 * i)
            if lo <= sp < hi:                                   # donor offset -> new copy
                sp += delta
                struct.pack_into("<I", F, tp + 4 * i, sp)
        nm = (m.name if m and m.name else "mat") + "_%d" % len(mats)
        struct.pack_into("<I", F, base + 0x7C, mob.alloc_f(fi, nm.encode("latin-1", "replace") + b"\0", 4))
        tex = None
        if m:
            tex = next((tx for fl, tx in m.textures if "*" not in tx.name), None)
        to = texture(tex) if tex is not None else None
        for i, kind in enumerate(tpl["kinds"]):
            sl = u32(F, tp + 4 * i)
            struct.pack_into("<I", F, sl + 4, (to or white()) if kind == 0x85 else flat_normal())
        mats[key] = base
        return base

    nprim = 0
    for t in mob.model.forests[fi].trees:
        for b in t.branches:
            for me in b.meshes:
                for p in me.primitives:
                    if p.positions is None or not len(p.indices) or not hasattr(p, "stride"):
                        continue
                    vc = len(p.positions)
                    Pf = np.asarray(p.positions, np.float64) * scale
                    if collect is not None:
                        collect.append((Pf, np.asarray(p.indices, np.int64).reshape(-1, 3), p.material.name if p.material else ""))
                    stride, els = tpl["stride"], tpl["els"]
                    V = np.zeros((vc, stride), np.uint8)
                    V[:, 0:12] = Pf.astype("<f4").view(np.uint8).reshape(vc, 12)
                    N = np.zeros((vc, 3))
                    if p.normals is not None:
                        N = np.asarray(p.normals, np.float64)
                        ln = np.linalg.norm(N, axis=1, keepdims=True)
                        ln[ln == 0] = 1
                        N = N / ln
                    UV = np.zeros((vc, 2))
                    if p.uvs is not None:
                        UV = np.asarray(p.uvs, np.float64).copy()
                        UV[:, 1] = 1.0 - UV[:, 1]                                  # mobile V is OpenGL-style
                    tris = np.asarray(p.indices, np.int64).reshape(-1, 3)
                    if (3, 0) in els:
                        PI._put(V, els[(3, 0)][0], els[(3, 0)][1], np.concatenate([N, np.ones((vc, 1))], 1))
                    if (6, 0) in els:
                        tg, sg = PI._tangents(Pf, N, UV, tris)
                        PI._put(V, els[(6, 0)][0], els[(6, 0)][1], np.concatenate([tg, sg[:, None]], 1))
                    eo, typ = els[(5, 0)]
                    PI._put(V, eo, typ, UV)
                    vo = mob.alloc_g(V.tobytes())
                    io = mob.alloc_g(np.asarray(p.indices, "<u2").tobytes())
                    vs = bytearray(tpl["vs"])
                    struct.pack_into("<I", vs, 0, decl_off)
                    struct.pack_into("<III", vs, 0x0C, stride, vc, vo - gpu)
                    vs_off = mob.alloc_f(fi, bytes(vs), 0x10)
                    mat = material(p.material)
                    o = p.offset
                    struct.pack_into("<I", F, o + 0x88, mat)
                    struct.pack_into("<I", F, o + 0x8C, len(p.indices))
                    struct.pack_into("<I", F, o + 0x90, io - gpu)
                    struct.pack_into("<I", F, o + 0x98, vs_off)
                    struct.pack_into("<II", F, o + 0xA0, 0, 0xFFFFFFFF)
                    F[o:o + 0x60] = PI._bounds(Pf).tobytes()
                    nprim += 1
    # texture table
    tab = mob.alloc_f(fi, b"".join(struct.pack("<I", x) for x in tex_recs), 4)
    old_ptr = u32(F, 0xC)
    struct.pack_into("<II", F, 8, len(tex_recs), tab)
    if u32(F, 0x1C) == old_ptr:
        struct.pack_into("<I", F, 0x1C, tab)
    log("%d primitives, %d materials, %d textures" % (nprim, len(mats), len(tex_recs)))
    return mob.finish()
