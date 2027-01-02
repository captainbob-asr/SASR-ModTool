"""Remove a bone (and the meshes weighted to it) from a PC .zif / .zig model tree: the branch, its rest pose, its keys in every animation clip, the
palette entries, and optionally the primitives (by material name) that exist only for it.

The .zif is edited in place (no data moves): the branch table and the rest pose arrays shift down by one entry, parent / child / sibling links and the
bone palettes of the meshes are renumbered, each clip is re-packed without the bone's channels and the freed bytes at the end of the clip are zeroed.
The .zig (vertex data) is not changed; the removed primitives' vertices simply stay unused in it."""
import struct

import numpy as np

from . import animexport as A


class RemoveError(Exception):
    pass


def _clip_parts(F, start, nb):
    h = list(struct.unpack_from("<6I", F, start))
    ver = h[0]
    if ver != 6 or h[2] != nb:
        raise RemoveError("clip at 0x%x: unsupported (version %d, %d bones)" % (start, ver, h[2]))
    nodes = h[2] + h[4]
    nw = (nodes + 7) // 8
    words = struct.unpack_from("<%dI" % nw, F, start + 24)
    nib = [(q >> (4 * k)) & 15 for q in words for k in range(8)][:nodes]
    tab_off = start + 24 + 4 * nw
    dp = h[5]
    tab = struct.unpack_from("<%dH" % ((dp - tab_off) // 2), F, tab_off)
    pos, o = 0, dp
    ents = []                                           # (node, bit, raw u16 table entry, data bytes)
    for ni, v in enumerate(nib):
        for bit in (1, 2, 4, 8):
            if v & bit:
                n = tab[pos + 1]
                raw = tab[pos:pos + 2 + n]
                pos += 2 + n
                data = b""
                if bit != 8:
                    kind = 3 if ni >= nb else (12 if bit == 2 else 9)
                    sz = A._gsize(2, kind, n)
                    data = bytes(F[o:o + sz])
                    o += sz
                ents.append((ni, bit, raw, data))
    return h, nib, tab_off, dp, ents, o


def _repack_clip(F, start, nb, drop):
    h, nib, tab_off, dp, ents, end = _clip_parts(F, start, nb)
    nodes = len(nib)
    keep = [i for i in range(nodes) if i != drop]
    nib2 = [nib[i] for i in keep]
    nw2 = (len(nib2) + 7) // 8
    words = [0] * nw2
    for i, v in enumerate(nib2):
        words[i // 8] |= v << (4 * (i % 8))
    tab2 = []
    data2 = b""
    for ni, bit, raw, data in ents:
        if ni == drop:
            continue
        tab2.extend(raw)
        data2 += data
    tab_off2 = start + 24 + 4 * nw2
    dp2 = tab_off2 + 2 * len(tab2)
    dp2 = (dp2 + 3) & ~3
    h2 = list(h)
    h2[2] = nb - 1
    h2[5] = dp2
    blob = struct.pack("<6I", *h2) + struct.pack("<%dI" % nw2, *words) + struct.pack("<%dH" % len(tab2), *tab2)
    blob += b"\0" * (dp2 - start - len(blob)) + data2
    if start + len(blob) > end:
        raise RemoveError("repacked clip is larger than the original")
    F[start:end] = blob + b"\0" * (end - start - len(blob))
    return end - start - len(blob)


def _mesh_offsets(F, bo, fl):
    mos = []
    if fl & 16:
        cnt, arr = struct.unpack_from("<2I", F, bo + 0x14)
        for k in range(cnt if cnt < 16 else 0):
            mo = struct.unpack_from("<I", F, arr + 0xC * k + 4)[0]
            if mo:
                mos.append(mo)
    elif fl & 8:
        mo = struct.unpack_from("<I", F, bo + 0x14)[0]
        if mo:
            mos.append(mo)
    return mos


def remove_bone(zif, zig, tree_index, bone_name, drop_materials=(), log=print):
    """-> new .zif bytes.  `drop_materials`: names of materials whose primitives are removed from every mesh of the tree."""
    from . import sifpc
    drop_materials = set(drop_materials)
    drop_prims = set()
    if drop_materials:
        model = sifpc.load(zif, zig)
        for b in model.forests[0].trees[tree_index].branches:
            for me in b.meshes:
                for p in me.primitives:
                    if p.material is not None and p.material.name in drop_materials:
                        drop_prims.add(p.offset)
        log("%d primitives use the material(s) %s" % (len(drop_prims), ", ".join(sorted(drop_materials))))
    zif = bytearray(zif)
    name, F0, e, off = A.forests(bytes(zif))[0]
    if e != "<":
        raise RemoveError("PC (little endian) files only")
    fend = off + len(F0)
    F = zif[off:fend]
    nt, tp = struct.unpack_from("<2I", F, 0)
    tree = struct.unpack_from("<I", F, tp + 4 * tree_index)[0]
    nb, bp = struct.unpack_from("<2I", F, tree + 8)
    bones = A.skeleton(bytes(F), "<", tree)
    r = next((b.index for b in bones if b.name == bone_name), None)
    if r is None:
        raise RemoveError("no bone called %r" % bone_name)
    if any(b.parent == r for b in bones):
        raise RemoveError("bone %r has children; remove them first" % bone_name)
    bo = [struct.unpack_from("<I", F, bp + 4 * i)[0] for i in range(nb)]
    rec = bones[r]
    log("removing bone %d %s (parent %s, %d bones -> %d)" % (r, bone_name, bones[rec.parent].name, nb, nb - 1))
    fix = lambda x: x - 1 if x > r else x
    # 1. parent / child / sibling links
    for i in range(nb):
        if i == r:
            continue
        par, ch, sib, fl = struct.unpack_from("<4h", F, bo[i])
        if ch == r:
            ch = rec.sibling
        if sib == r:
            sib = rec.sibling
        struct.pack_into("<4h", F, bo[i], fix(par), fix(ch), fix(sib), fl)
    # 2. meshes: drop primitives, renumber the bone palettes (an entry of the removed bone now names its parent: nothing uses it any more)
    removed = 0
    for i in range(nb):
        if i == r:
            continue
        fl = struct.unpack_from("<h", F, bo[i] + 6)[0]
        for mo in _mesh_offsets(F, bo[i], fl):
            pc, pp, nbp, bpp = struct.unpack_from("<4I", F, mo + 0x10)
            if drop_prims and 0 < pc < 4096:
                ptrs = [struct.unpack_from("<I", F, pp + 4 * k)[0] for k in range(pc)]
                kept = [x for x in ptrs if x not in drop_prims]
                if len(kept) != pc:
                    removed += pc - len(kept)
                    for k, x in enumerate(kept):
                        struct.pack_into("<I", F, pp + 4 * k, x)
                    struct.pack_into("<I", F, mo + 0x10, len(kept))
            if 0 < nbp < 4096 and bpp:
                for k in range(nbp):
                    v = struct.unpack_from("<I", F, bpp + 4 * k)[0]
                    struct.pack_into("<I", F, bpp + 4 * k, rec.parent if v == r else fix(v))
    if drop_prims:
        log("%d primitives removed from the meshes" % removed)
    # 3. clips (they need the old bone count)
    cnt, ct = struct.unpack_from("<2I", F, tree + 0x4C)
    saved = 0
    for k in range(cnt):
        co = struct.unpack_from("<I", F, ct + 12 * k)[0]
        if struct.unpack_from("<I", F, co)[0] == 1:
            continue
        saved += _repack_clip(F, co, nb, r)
    log("%d clips re-packed (%d bytes freed)" % (cnt, saved))
    # 4. skeleton tables
    for o in (0x10, 0x14, 0x18):
        t = struct.unpack_from("<I", F, tree + o)[0]
        if t:
            F[t + 16 * r:t + 16 * (nb - 1)] = F[t + 16 * (r + 1):t + 16 * nb]
    F[bp + 4 * r:bp + 4 * (nb - 1)] = F[bp + 4 * (r + 1):bp + 4 * nb]
    struct.pack_into("<I", F, tree + 8, nb - 1)
    zif[off:fend] = F
    return bytes(zif)
