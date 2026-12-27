"""Xbox 360 model reader (.zif/.zig). Same scene graph as the PS3 .sif/.sig, but plain vertex/index buffers in the .zig.

Primitive (relative to the FORE data of a forest):
  +0x80/0x84 hashes, +0x88 material, +0x8C index count, +0x90 index buffer (u16 BE, offset into the forest's GPU data),
  +0x98 vertex stream: +0 element table, +8 stride, +0xC byte size, +0x10 vertex buffer offset
Elements (12 bytes each, after a 4 byte header): format word, usage (0 pos, 1 weights, 2 indices, 3 normal, 5 uv), end offset.
"""
import struct

import numpy as np


def be32(b, o):
    return struct.unpack_from(">I", b, o)[0]


FMT_FLOAT3 = 0x2A23B9
FMT_NORMAL = 0x2A2187       # packed 3 x signed-normalised (11/11/10 or 10/10/10)
FMT_HALF2 = 0x2C235F
FMT_UBYTE4N = 0x1A2086
FMT_UBYTE4 = 0x1A2286
FMT_FLOAT2 = 0x2C23A5
FMT_FLOAT4 = 0x1A23B6
FMT_FLOAT1 = 0x2C23B7
FMT_HALF4 = 0x1A2360        # two half2 UV sets
FMT_TANGENT = 0x1A2187


ELEM_SIZE = {FMT_FLOAT3: 12, FMT_NORMAL: 4, FMT_HALF2: 4, FMT_UBYTE4N: 4, FMT_UBYTE4: 4, FMT_FLOAT2: 8,
             FMT_FLOAT4: 16, FMT_FLOAT1: 4, 0x1A2187: 4, FMT_HALF4: 8}


def read_elements(F, ptr, stride):
    out = []
    o = ptr + 4
    off = 0
    for _ in range(12):
        fmt, usage, nxt = struct.unpack_from(">III", F, o)
        if fmt == 0 or fmt not in ELEM_SIZE:
            break
        out.append((fmt, usage >> 16, off))
        off += ELEM_SIZE.get(fmt, 4)
        o += 12
    return out


def _unpack_normal(w, mode):
    w = w.astype(np.uint32)

    def comp(v, bits):
        s = 1 << (bits - 1)
        v = v.astype(np.int32)
        v = np.where(v & s, v - (1 << bits), v)
        return np.maximum(v / float(s - 1), -1.0)
    if mode == "x11y11z10":
        n = np.stack([comp(w & 0x7FF, 11), comp((w >> 11) & 0x7FF, 11), comp((w >> 22) & 0x3FF, 10)], 1)
    elif mode == "z10y11x11":   # highest bits first
        n = np.stack([comp((w >> 21) & 0x7FF, 11), comp((w >> 10) & 0x7FF, 11), comp(w & 0x3FF, 10)], 1)
    else:                        # 10_10_10_2
        n = np.stack([comp(w & 0x3FF, 10), comp((w >> 10) & 0x3FF, 10), comp((w >> 20) & 0x3FF, 10)], 1)
    n = n.astype(np.float32)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1
    return n / ln


NORMAL_MODE = "x10y10z10"


def decode_vertices(raw, stride, elems, count):
    a = np.frombuffer(raw, np.uint8, count * stride).reshape(count, stride)
    res = {}
    for fmt, usage, off in elems:
        col = a[:, off:]
        if fmt == FMT_FLOAT3:
            res["pos"] = np.ascontiguousarray(col[:, :12]).view(">f4").reshape(count, 3).astype(np.float32)
            res["pos_at"] = off
        elif fmt == FMT_NORMAL:
            res["nrm_at"] = off
            res["nrm"] = _unpack_normal(np.ascontiguousarray(col[:, :4]).view(">u4").reshape(count), NORMAL_MODE)
        elif fmt == FMT_HALF2:
            res.setdefault("uv", np.ascontiguousarray(col[:, :4]).view(">f2").reshape(count, 2).astype(np.float32))
            res.setdefault("uv_at", (off, FMT_HALF2))
        elif fmt == FMT_HALF4 and usage == 5:
            res.setdefault("uv", np.ascontiguousarray(col[:, :4]).view(">f2").reshape(count, 2).astype(np.float32))
            res.setdefault("uv_at", (off, FMT_HALF4))
        elif fmt == FMT_FLOAT2 and usage == 5:
            res.setdefault("uv", np.ascontiguousarray(col[:, :8]).view(">f4").reshape(count, 2).astype(np.float32))
        elif fmt == FMT_UBYTE4N and usage == 1:
            res["w"] = np.array(col[:, :4])
        elif fmt == FMT_UBYTE4 and usage == 2:
            res["i"] = np.array(col[:, :4])
    return res


def _repack(elems):
    """element offsets of a stream that does not hold the position element."""
    out, off = [], 0
    for f, u, _o in elems:
        if f == FMT_FLOAT3:
            continue
        out.append((f, u, off))
        off += ELEM_SIZE[f]
    return out


def read_primitive(F, G, gpu_off, off, tex_cache, mat_cache, cstr, Primitive, read_material):
    p = Primitive()
    p.offset = off
    mat = be32(F, off + 0x88)
    if mat:
        if mat not in mat_cache:
            mat_cache[mat] = read_material(F, mat, tex_cache, gpu_off)
        p.material = mat_cache[mat]
    icount = be32(F, off + 0x8C)
    iptr = be32(F, off + 0x90)
    vs = be32(F, off + 0x98)
    if not (vs and icount):
        return p
    stride, nbytes, voff = be32(F, vs + 8), be32(F, vs + 0xC), be32(F, vs + 0x10)
    if not (0 < stride < 0x100) or nbytes % stride:
        return p
    count = nbytes // stride
    base = gpu_off
    if base + voff + nbytes > len(G) or base + iptr + icount * 2 > len(G):
        return p
    elems = read_elements(F, be32(F, vs), stride)
    inline = sum(ELEM_SIZE[f] for f, _u, _o in elems) == stride
    pstride = 0
    ppos = be32(F, vs + 0x18)
    raw = G[base + voff:base + voff + nbytes]
    if inline:
        v = decode_vertices(raw, stride, elems, count)
    else:
        # skinned primitive: positions are half4 (+ one half4 delta per morph target) in the .zif, record +0x14 = targets
        pstride = 8 * (1 + be32(F, vs + 0x14))
        if not ppos or ppos + count * pstride > len(F):
            return p
        v = decode_vertices(raw, stride, _repack(elems), count)
        v["pos"] = np.frombuffer(F, ">f2", count * pstride // 2, ppos).reshape(count, pstride // 2)[:, :3].astype(np.float32)
    if "pos" not in v:
        return p
    p.x360_src = dict(vs=vs, stride=stride, count=count, voff=voff, gpu=base, inline=inline, ppos=ppos, pstride=pstride,
                      nrm_at=v.get("nrm_at"), uv_at=v.get("uv_at"), pos_at=v.get("pos_at"))
    idx = np.frombuffer(G, ">u2", icount, base + iptr).astype(np.int64)
    tri = idx[:icount - icount % 3].reshape(-1, 3)
    tri = tri[(tri < count).all(1)]
    tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])]
    p.positions = v["pos"]
    p.normals = v.get("nrm")
    p.uvs = v.get("uv")
    if "w" in v and "i" in v:
        sk = np.zeros((count, 4, 2), np.uint8)
        sk[:, :, 0] = v["w"]
        sk[:, :, 1] = v["i"]
        p.skin = sk
    p.indices = tri.reshape(-1).tolist()
    p.stride = stride
    p.segments = [(0, count, 0)]
    return p
