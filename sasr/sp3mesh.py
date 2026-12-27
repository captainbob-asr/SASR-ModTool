"""Transformed PS3 .cpu.sp3 model records: triangles and positions (preliminary).

Found by analysis of avatar_fe.cpu.sp3:
  * each mesh segment has a 0x100-byte table inside the model record, holding (size, pointer) pairs; pointers are record-relative
    and, for the vertex blocks, 0x20 bytes short (add BIAS);
  * the index pair points 0x20 bytes before an EDGE index stream (the 0x20-byte block in front is the config block);
  * the position pair has size = vertex count * 12 (padded) and points at big-endian float3 positions;
  * vertices are numbered in order of first use in the index stream, exactly as in the original PS3 format.
Vertex records (.gpu.sp3): the size and the attribute layout are stored in the file - see vertex_format() (a description pointed to by word 2 of each segment's config block; word 6 is the segment's offset in the model's GPU allocation). The UV is the half2 attribute with semantic 8. Not decoded yet: normals, skin weights.
"""
import os
import struct

import numpy as np

from . import objuv, sif, sp3

BIAS = 0x20


def find_segments(rec):
    """[(stream_offset, vertex_count, triangles, positions_offset or None)] for one model record."""
    s = len(rec)
    w = lambda i: struct.unpack_from(">I", rec, i)[0]
    words = np.frombuffer(rec[:s // 4 * 4], ">u4")
    out = []
    for rel in range(0x20, s - 0x40, 16):
        ooo, off, ctrl = struct.unpack_from(">HHH", rec, rel)
        bpd = rec[rel + 6]
        if ctrl == 0 or ctrl > 2000 or bpd > 16 or rec[rel + 7] != 0 or (bpd == 0 and ooo):
            continue
        cands = []
        for want in range(ctrl * 8 - 7, ctrl * 8 + 1):
            vc = want - ooo
            if vc < 3:
                continue
            t = sif.decode_edge_indices(rec[rel:rel + 8 + ctrl + ctrl * 4 + ctrl * 3 + ooo * 2 + 64], vc)
            if t and len(t) >= 9:
                cands.append((vc, t))
        if not cands:
            continue
        refs = [int(i) * 4 for i in np.nonzero(words == rel - 0x20)[0] if i > 0]
        vc, t, pos = cands[0][0], cands[0][1], None
        for cvc, ct in cands:                       # the position block's size says which vertex count is the right one
            for L in refs:
                for i in range(max(0, L - 0x80), min(s - 8, L + 0x80), 4):
                    sz, p = w(i), w(i + 4)
                    pad = (cvc * 12 + 15) // 16 * 16
                    if (sz in (cvc * 12, pad) or (sz == 0x4000 and cvc * 12 > 0x4000 and i + 16 <= s and w(i + 8) == pad - 0x4000 and w(i + 12) == p + 0x4000)) and p + BIAS + cvc * 12 <= s:
                        f = np.frombuffer(rec, ">f4", cvc * 3, p + BIAS)
                        if np.isfinite(f).all() and np.abs(f).max() < 1e4:
                            vc, t, pos = cvc, ct, p + BIAS
                            break
                if pos is not None:
                    break
            if pos is not None:
                break
        out.append((rel, vc, t, pos))
    return out


def _gpu_offsets(cpu):
    """{record offset: (gpu offset, alloc)} - the .gpu.sp3 is the records' allocations laid out one after the other."""
    out, off = {}, 0
    for o, tag, size in sp3.records(cpu):
        a = struct.unpack(">I", cpu[o + 0x10:o + 0x14])[0]
        out[o] = (off, a)
        off += a
    return out


def vertex_format(rec, rel):
    """(vertex record size, [attributes]) of the segment whose index block is at `rel`, read from the file.
    The segment's 0x20-byte config block (rel-0x20) holds a pointer (word 2) to a vertex format description and the offset of the
    segment's vertex block inside the model's .gpu.sp3 allocation (word 6).  The description is preceded by a 16-byte prefix
    (.. .. .. .., 04 FF 30 02, .. .. .. .., FF FF FF FF) and starts with [attribute count, vertex record size, count, 0], 4 bytes of 0, then
    8 bytes per attribute: [offset in the record, .., .., .., size, semantic, 0, 0] (semantic 2 = 4 unknown bytes, 3 = colour,
    8 = UV half2, 14 = 8 bytes of tangent/second set).  Records are 4 (1 attribute), 8, 12 or 20 bytes."""
    p = struct.unpack_from(">I", rec, rel - 0x20 + 8)[0]
    for q in range(max(p - 0x40, 0), p + 1, 4):
        if q + 0x18 <= len(rec) and rec[q + 4:q + 8] == b"\x04\xff\x30\x02" and rec[q + 12:q + 16] == b"\xff\xff\xff\xff":
            n, st = rec[q + 16], rec[q + 17]
            if 1 <= n <= 8 and 0 < st <= 64 and q + 24 + 8 * n <= len(rec):
                return st, [tuple(rec[q + 24 + 8 * i:q + 32 + 8 * i]) for i in range(n)]
    return None


def gpu_block_offset(rec, rel):
    """Offset of the segment's vertex block inside the model's .gpu.sp3 allocation (config block word 6)."""
    return struct.unpack_from(">I", rec, rel - 0x20 + 24)[0]


def segment_uvs(gpu, goff, rec, segs):
    """One (vc, 2) float32 UV array (or None) per segment, read with the vertex record size and UV attribute that the file states.
    A segment whose UVs are all 0 (the avatar body) or whose format is missing gets None."""
    out = []
    for rel, vc, t, pos in segs:
        uv = None
        f = vertex_format(rec, rel) if gpu is not None else None
        if f and vc >= 3:
            st, attrs = f
            uvo = [a[0] for a in attrs if a[5] == 8]
            cur = goff + gpu_block_offset(rec, rel)
            if uvo and cur + vc * st <= len(gpu):
                b = np.frombuffer(gpu, np.uint8, vc * st, cur).reshape(vc, st)
                uv = np.ascontiguousarray(b[:, uvo[0]:uvo[0] + 4]).view(">f2").reshape(vc, 2).astype(np.float32)
                if not np.isfinite(uv).all() or uv.std() == 0:
                    uv = None
        out.append(uv)
    return out


def export_obj(cpu, outdir, log=print, gpu=None, keep_v=False):
    os.makedirs(outdir, exist_ok=True)
    n = 0
    goffs = _gpu_offsets(cpu)
    for o, tag, size in sp3.records(cpu):
        if tag != 0x031912CA:
            continue
        rec = cpu[o:o + size]
        allsegs = find_segments(rec)
        goff, alloc = goffs[o]
        uvs = [u for u, sg in zip(segment_uvs(gpu, goff, rec, allsegs), allsegs) if sg[3] is not None]
        segs = [sg for sg in allsegs if sg[3] is not None]
        if not segs:
            continue
        name = sp3._name(cpu, o, size).split("|")[-1].replace(".model", "").replace("/", "_") or "model_%x" % o
        fn = os.path.join(outdir, "%s_%x.obj" % (name, o))
        base = 1
        vtb = 1
        ngen = 0
        with open(fn, "w") as f:
            for k, (rel, vc, t, pos) in enumerate(segs):
                P = np.frombuffer(rec, ">f4", vc * 3, pos).reshape(-1, 3)
                uv = uvs[k]
                f.write("o seg%02d\n" % k)
                for p in P:
                    f.write("v %.6f %.6f %.6f\n" % tuple(p))
                tri = [(t[i], t[i + 1], t[i + 2]) for i in range(0, len(t) - 2, 3) if len({t[i], t[i + 1], t[i + 2]}) == 3]
                if uv is not None:
                    for u, v in uv:
                        f.write("vt %.6f %.6f\n" % (u, v if keep_v else 1.0 - v))
                    for a, b, c in tri:
                        f.write("f %d/%d %d/%d %d/%d\n" % (a + base, a + vtb, b + base, b + vtb, c + base, c + vtb))
                    vtb += vc
                else:                                    # no UVs stored: generated box projection, one vt per triangle corner
                    g = objuv.box_uv(P, tri)
                    for tr in g:
                        for u, v in tr:
                            f.write("vt %.6f %.6f\n" % (u, v if keep_v else 1.0 - v))
                    for j, (a, b, c) in enumerate(tri):
                        q = vtb + 3 * j
                        f.write("f %d/%d %d/%d %d/%d\n" % (a + base, q, b + base, q + 1, c + base, q + 2))
                    vtb += 3 * len(tri)
                    ngen += 1
                base += vc
        log("%s: %d segments, %d vertices%s" % (os.path.basename(fn), len(segs), base - 1,
                                                 ", %d segment(s) without stored UVs got a generated box projection" % ngen if ngen else ""))
        n += 1
    return n
