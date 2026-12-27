"""PC (Arcade) .zif/.zig model reader.

Same forest/tree/branch/mesh/primitive layout as the console files, but little-endian, with Direct3D 9 buffers:
  primitive +0x88 material, +0x8C index count, +0x90 u16 index offset (.zig), +0x98 vertex stream record
  stream record: [decl ptr, 0, flags, stride, vertex count, vertex data offset (.zig), ..., +0x20 separate position array (.zif)]
  declaration: [skinned flag, element count, elements (u16 stream, u16 offset, u8 type, u8 method, u8 usage, u8 index)]
Vertices without a skin flag carry float3 positions at offset 0; skinned vertices keep the positions in the .zif
(float3 + one float3 morph delta per target) and blend weights / indices in the .zig stream.
Materials follow the Xbox 360 layout; texture records are [name ptr, 0, .zig offset of a DDS image, 0].
"""
import struct

import numpy as np

from . import sif as S

D3DT_FLOAT16_2, D3DT_FLOAT16_4, D3DT_UBYTE4, D3DT_UBYTE4N = 15, 16, 5, 8
USE_WEIGHT, USE_INDICES, USE_NORMAL, USE_TEXCOORD = 1, 2, 3, 5


def u32(b, o):
    return struct.unpack_from("<I", b, o)[0]


def is_pc(buf):
    return len(buf) >= 8 and struct.unpack("<I", buf[:4])[0] == len(buf) - 4


def is_le_fore(buf):
    """Little-endian file that starts directly with the FORE chunk (mobile, after unpacking)."""
    if len(buf) < 16 or bytes(buf[:4]) != b"FORE":
        return False
    size, _, marker = struct.unpack_from("<III", buf, 4)
    return marker == 0x44332211 and 16 <= size <= len(buf)


def _fore(zif):
    o = 4
    while o + 16 <= len(zif):
        tag = zif[o:o + 4]
        size, _, marker = struct.unpack_from("<III", zif, o + 4)
        if marker != 0x44332211 or size < 16:
            break
        if tag == b"FORE":
            return zif[o + 16:o + size]
        o += size
    raise ValueError("no FORE chunk found - is this a PC .zif?")


def _texture(F, G, off, cache, gpu=0, mobile=False):
    if off in cache:
        return cache[off]
    t = S.Texture()
    t.plat = "pc"
    t.offset = off
    t.name = S._cstr(F, u32(F, off))
    t.data_offset = u32(F, off + (0x10 if mobile else 8)) + gpu       # mobile records: [name, 0, 0, 0, .zig offset]
    if G[t.data_offset:t.data_offset + 4] == b"DDS ":
        h = G[t.data_offset:t.data_offset + 128]
        t.height, t.width, _, _, t.mips = struct.unpack("<5I", h[12:32])
        t.mips = max(1, t.mips)
        t.fmt = {b"DXT1": 0x86, b"DXT3": 0x87, b"DXT5": 0x88}.get(h[84:88], 0)
        if not t.fmt and struct.unpack("<I", h[88:92])[0] == 32 and struct.unpack("<I", h[80:84])[0] & 0x40:
            t.fmt = 0x99                                                      # uncompressed 32-bit RGBA (mobile)
        t.cube = bool(struct.unpack("<I", h[112:116])[0] & 0x200)
    cache[off] = t
    return t


def _material_mobile(F, G, off, cache, gpu):
    """Mobile material: +0x20 slot count, +0x24 slot array (each slot [kind, texture record ptr]), +0x28 name."""
    m = S.Material()
    m.offset = off
    nt, tp = u32(F, off + 0x20), u32(F, off + 0x24)
    if 0 < nt < 32 and tp:
        for i in range(nt):
            slot = u32(F, tp + 4 * i)
            to = u32(F, slot + 4) if slot else 0
            if to and to + 0x14 <= len(F):
                m.textures.append((u32(F, slot), _texture(F, G, to, cache, gpu, True)))
    m.name = S._cstr(F, u32(F, off + 0x28))
    return m


def _material(F, G, off, cache, gpu=0, mobile=False):
    if mobile:
        return _material_mobile(F, G, off, cache, gpu)
    m = S.Material()
    m.offset = off
    m.flags = u32(F, off + 4)
    nf, fp = u32(F, off + 0x0C), u32(F, off + 0x10)
    if 0 < nf < 64 and fp:
        m.floats = list(struct.unpack_from("<%df" % nf, F, fp))
    nt, tp = u32(F, off + 0x74), u32(F, off + 0x78)
    if 0 < nt < 32 and tp:
        for i in range(nt):
            to = u32(F, tp + 4 * i)
            if not to:
                continue
            ro = u32(F, to + 4)
            if ro:
                m.textures.append((u32(F, to), _texture(F, G, ro, cache, gpu)))
    m.name = S._cstr(F, u32(F, off + 0x7C))
    return m


def _primitive_mobile(F, G, p, vs, ic, io, gpu):
    """Mobile vertex stream record: [0, 0, stride, vertex count, vertex data offset (.zig)]. Vertices are float3 position,
    float3 normal, RGBA8 colour and (stride 36) float2 UV; stride 28 has no UV."""
    stride, vc, vo = u32(F, vs + 8), u32(F, vs + 0x0C), u32(F, vs + 0x10) + gpu
    if stride < 24 or not 0 < vc < 65536 or vo + stride * vc > len(G) or io + ic * 2 > len(G):
        return p
    p.stride = stride
    p.flip_v = True                                         # OpenGL-style V (origin at the bottom), like the Wii files
    p.mob_src = dict(kind="static", vs=vs, vc=vc, vo=vo, stride=stride, ic=ic, io=io, gpu=gpu,
                     uvo=(28 if stride >= 36 else 24 if stride == 32 else None))
    V = np.frombuffer(G, np.uint8, count=stride * vc, offset=vo).reshape(vc, stride)
    p.positions = np.ascontiguousarray(V[:, 0:12]).view("<f4").reshape(vc, 3).astype(np.float32)
    p.normals = np.ascontiguousarray(V[:, 12:24]).view("<f4").reshape(vc, 3).astype(np.float32)
    if stride >= 36:
        p.uvs = np.ascontiguousarray(V[:, 28:36]).view("<f4").reshape(vc, 2).astype(np.float32)
    elif stride == 32:                                       # no colour: position, normal, float2 UV
        p.uvs = np.ascontiguousarray(V[:, 24:32]).view("<f4").reshape(vc, 2).astype(np.float32)
    p.indices = [int(i) for i in np.frombuffer(G, "<u2", count=ic, offset=io)]
    return p


def _is_mobile_skin(F, vs):
    """Mobile skinned stream: [0, 2, 0x18000c, vertex count, .sig offset, pos+normal float4, weight float4, index bytes]."""
    return u32(F, vs) == 0 and 0 < u32(F, vs + 4) < 256 and (u32(F, vs + 8) & 0xFFFF) in (8, 12) and u32(F, vs + 0x14) > 0


def _primitive_mobile_skin(F, G, p, vs, ic, io, gpu):
    """Skinned mobile primitive (e.g. the RYO body): positions/normals (float4 each) , 2 float weights and 4 bone-index bytes live
    in the .sif, the .sig holds RGBA8 colour + float2 UV per vertex (12 bytes)."""
    vc, vo = u32(F, vs + 0x0C), u32(F, vs + 0x10) + gpu
    ss = u32(F, vs + 8) & 0xFFFF                            # .sig bytes per vertex: 12 = RGBA8 + float2 UV, 8 = float2 UV only
    a, w, ix = u32(F, vs + 0x14), u32(F, vs + 0x18), u32(F, vs + 0x1C)
    if not 0 < vc < 65536 or vo + ss * vc > len(G) or io + ic * 2 > len(G) or ix + 16 * vc > len(F) or a + 32 * vc > len(F):
        return p
    p.stride = ss
    p.flip_v = True
    p.mob_src = dict(kind="skin", vs=vs, vc=vc, vo=vo, stride=ss, ic=ic, io=io, gpu=gpu, a=a, uvo=ss - 8)
    A = np.frombuffer(F, "<f4", count=8 * vc, offset=a).reshape(vc, 8)
    p.positions = np.ascontiguousarray(A[:, 0:3], dtype=np.float32)
    p.normals = np.ascontiguousarray(A[:, 4:7], dtype=np.float32)
    V = np.frombuffer(G, np.uint8, count=ss * vc, offset=vo).reshape(vc, ss)
    p.uvs = np.ascontiguousarray(V[:, ss - 8:ss]).view("<f4").reshape(vc, 2).astype(np.float32)
    W = np.frombuffer(F, "<f4", count=4 * vc, offset=w).reshape(vc, 4)
    sk = np.zeros((vc, 4, 2), np.uint8)
    sk[:, :, 0] = np.clip(np.nan_to_num(W) * 255 + 0.5, 0, 255).astype(np.uint8)
    sk[:, :, 1] = np.frombuffer(F, np.uint8, count=16 * vc, offset=ix).reshape(vc, 16)[:, :4]
    p.skin = sk
    p.indices = [int(i) for i in np.frombuffer(G, "<u2", count=ic, offset=io)]
    return p


def _primitive(F, G, off, tex_cache, mat_cache, gpu=0):
    p = S.Primitive()
    p.offset = off
    vs = u32(F, off + 0x98)
    mskin = bool(vs) and _is_mobile_skin(F, vs)
    mobile = bool(vs) and u32(F, vs) == 0 and (0 < u32(F, vs + 8) < 256 or mskin)
    mat = u32(F, off + 0x88)
    if mat:
        if mat not in mat_cache:
            mat_cache[mat] = _material(F, G, mat, tex_cache, gpu, mobile)
        p.material = mat_cache[mat]
    ic, io = u32(F, off + 0x8C), u32(F, off + 0x90) + gpu
    if not vs or not ic or ic % 3:
        return p
    decl = u32(F, vs)
    if mskin:
        return _primitive_mobile_skin(F, G, p, vs, ic, io, gpu)
    if decl == 0 and 0 < u32(F, vs + 8) < 256:             # mobile (iOS / Android): no declaration, fixed float vertices
        return _primitive_mobile(F, G, p, vs, ic, io, gpu)
    stride, vc, vo = u32(F, vs + 0x0C), u32(F, vs + 0x10), u32(F, vs + 0x14) + gpu
    pos_ptr = u32(F, vs + 0x20)
    if not (0 < stride < 256 and 0 < vc < 65536) or vo + stride * vc > len(G) or io + ic * 2 > len(G):
        return p
    p.stride = stride
    skinned = u32(F, decl) == 1
    els = {}
    for i in range(32):                                   # elements end with stream 0xFF
        stream, eo, typ, _, use, idx = struct.unpack_from("<HHBBBB", F, decl + 8 + 8 * i)
        if stream == 0xFF:
            break
        els.setdefault((use, idx), (eo, typ))
    # everything a writer needs to rewrite this primitive (sifpcimport)
    p.pc_src = dict(vs=vs, decl=decl, els=els, stride=stride, vc=vc, vo=vo, ic=ic, io=io, pos_ptr=pos_ptr,
                    pstride=12 * (1 + u32(F, vs + 8)) if skinned else 0, decl_skinned=skinned)
    V = np.frombuffer(G, np.uint8, count=stride * vc, offset=vo).reshape(vc, stride)
    if skinned:
        if not pos_ptr:
            return p
        # positions live in the .zif: float3 + one float3 delta per morph target (record +8 = target count)
        pstride = 12 * (1 + u32(F, vs + 8))
        if pos_ptr + vc * pstride > len(F):
            return p
        pos = np.frombuffer(F, "<f4", count=vc * pstride // 4, offset=pos_ptr).reshape(vc, pstride // 4)[:, :3]
    else:
        pos = np.ascontiguousarray(V[:, :12]).view("<f4").reshape(vc, 3)
    p.positions = np.ascontiguousarray(pos, dtype=np.float32)
    idx = np.frombuffer(G, "<u2", count=ic, offset=io).astype(np.int64)
    p.indices = [int(i) for i in idx]
    if (USE_NORMAL, 0) in els:
        eo, typ = els[(USE_NORMAL, 0)]
        h = np.ascontiguousarray(V[:, eo:eo + 8]).view("<f2").reshape(vc, 4).astype(np.float32)
        p.normals = h[:, :3]
    if (USE_TEXCOORD, 0) in els:
        eo, typ = els[(USE_TEXCOORD, 0)]
        p.uvs = np.ascontiguousarray(V[:, eo:eo + 4]).view("<f2").reshape(vc, 2).astype(np.float32)
    if (USE_WEIGHT, 0) in els and (USE_INDICES, 0) in els:
        wo, io2 = els[(USE_WEIGHT, 0)][0], els[(USE_INDICES, 0)][0]
        sk = np.zeros((vc, 4, 2), np.uint8)
        sk[:, :, 0] = V[:, wo:wo + 4]
        sk[:, :, 1] = V[:, io2:io2 + 4]
        p.skin = sk
    return p


def _mesh(F, G, off, tex_cache, mat_cache, gpu=0):
    m = S.Mesh()
    m.offset = off
    pc, pp = u32(F, off + 0x10), u32(F, off + 0x14)
    if not 0 < pc < 4096 or not pp:
        return m
    for i in range(pc):
        po = u32(F, pp + 4 * i)
        if po:
            m.primitives.append(_primitive(F, G, po, tex_cache, mat_cache, gpu))
    nb, bp = u32(F, off + 0x18), u32(F, off + 0x1C)
    if 0 < nb < 4096 and bp:
        m.bone_indices = [u32(F, bp + 4 * i) for i in range(nb)]
    m.name = S._cstr(F, u32(F, off + 0x24))
    return m


def load(zif_buf, zig_buf, log=None):
    zif = zif_buf if is_pc(zif_buf) else b"\0\0\0\0" + zif_buf
    G = zig_buf[4:] if is_pc(zig_buf) else zig_buf
    D = _fore(zif)
    model = S.SifModel(zif, G)
    for fi in range(u32(D, 0)):
        e = 4 + fi * 16
        fo = S.Forest()
        fo.hash = u32(D, e)
        fo.name = S._cstr(D, u32(D, e + 4))
        fo.data_offset = u32(D, e + 8)
        fo.gpu_offset = u32(D, e + 12)
        F = D[fo.data_offset:]
        tex_cache, mat_cache = {}, {}
        tc, tp = u32(F, 0), u32(F, 4)
        for ti in range(tc if tc < 4096 else 0):
            to = u32(F, tp + 4 * ti)
            t = S.Tree()
            t.offset = to
            t.hash = u32(F, to + 4)
            nb, bp = u32(F, to + 8), u32(F, to + 12)
            tr, ro, sc = u32(F, to + 16), u32(F, to + 20), u32(F, to + 24)
            for bi in range(nb if nb < 8192 else 0):
                bo = u32(F, bp + 4 * bi)
                b = S.Branch()
                b.index = bi
                b.parent, b.child, b.sibling, b.flags = struct.unpack_from("<hhhh", F, bo)
                b.hash = u32(F, bo + 8)
                b.name = S._cstr(F, u32(F, bo + 12))
                if tr:
                    b.translation = struct.unpack_from("<4f", F, tr + 16 * bi)
                if ro:
                    b.rotation = struct.unpack_from("<4f", F, ro + 16 * bi)
                if sc:
                    b.scale = struct.unpack_from("<4f", F, sc + 16 * bi)
                if b.flags & 16:
                    cnt, arr = u32(F, bo + 0x14), u32(F, bo + 0x18)
                    for k in range(cnt if cnt < 16 else 0):
                        mo = u32(F, arr + 0xC * k + 4)
                        if mo:
                            b.meshes.append(_mesh(F, G, mo, tex_cache, mat_cache, fo.gpu_offset))
                elif b.flags & 8:
                    mo = u32(F, bo + 0x14)
                    if mo:
                        b.meshes.append(_mesh(F, G, mo, tex_cache, mat_cache, fo.gpu_offset))
                t.branches.append(b)
            fo.trees.append(t)
        fo.textures = tex_cache
        model.forests.append(fo)
    return model


def decode_texture(model, tex):
    """Base level of a DXT1/3/5 DDS texture as RGBA, or None."""
    from . import sp3
    if not tex.fmt or getattr(tex, "cube", False) or tex.width < 4 or tex.height < 4:
        return None
    o = tex.data_offset + 128
    if tex.fmt == 0x99:                                                       # uncompressed RGBA8
        n = tex.width * tex.height * 4
        if o + n > len(model.sig):
            return None
        return np.frombuffer(bytes(model.sig[o:o + n]), np.uint8).reshape(tex.height, tex.width, 4).copy()
    n = max(1, tex.width // 4) * max(1, tex.height // 4) * (8 if tex.fmt == 0x86 else 16)
    if o + n > len(model.sig):
        return None
    return np.ascontiguousarray(sp3._decode_level(bytes(model.sig[o:o + n]), tex.fmt, tex.width, tex.height))
