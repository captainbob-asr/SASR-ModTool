"""Convert a PS3 track (.sif/.sig) to the Wii format, using a Wii track as the donor.

Both platforms use the same TRAK / PVD4 / COLI / LOGC chunks (they only refer to trees, branches and hashes), so those are copied
from the PS3 file.  The donor provides the other forests (cameras, items, locators, vehicle lights) and every record template.
The PS3 "track" forest is rebuilt tree by tree with the same tree order, branch order, hashes, names and transforms:

  * geometry is decimated (quadric error) and re-encoded as Wii display lists (position float x3, vertex colour RGBA8, UV s16)
  * only the diffuse texture of each material is kept (re-encoded as CMPR with mip maps, 1-bit alpha for cut-out textures)
  * the Wii vertex colour carries a light baked from the PS3 normals (the Wii track shaders have no normals)

The donor forest's own geometry stays in the .sif as unused data, but its .sig data is dropped.
"""
import struct

import numpy as np

from . import decimate as dec
from . import gx
from . import sif as S
from . import sifwii as W
from . import wiiwrite as WW

BE = W.be32


def _chunks(buf):
    o = 0
    out = []
    while o + 16 <= len(buf):
        tag = bytes(buf[o:o + 4])
        size, size2, marker = struct.unpack_from(">III", buf, o + 4)
        if marker != 0x44332211 or size < 16:
            break
        out.append((tag, o, size))
        o += size
    return out


def _pad(img, w, h):
    from .modeltex import _box
    return _box(img, w, h)


class Conv:
    def __init__(self, ps3_sif, ps3_sig, wii_sif, wii_sig, ratio=0.45, max_tex=256, log=print, max_trees=None):
        self.log = log
        self.ratio, self.max_tex = ratio, max_tex
        self.ps3_sif = S.load_raw(ps3_sif)
        self.ps3 = S.load(ps3_sif, ps3_sig, platform="ps3")
        self.PD = S.fore_data(self.ps3_sif)
        ch = {t: (o, s) for t, o, s in _chunks(wii_sif)}
        fo_o, fo_s = ch[b"FORE"]
        self.wii_sif = bytes(wii_sif)
        self.wii_fore = (fo_o, fo_s)
        fore_only = self.wii_sif[fo_o:fo_o + fo_s]
        wmodel = S.load(wii_sif, wii_sig, platform="wii")
        self.wfo = wmodel.forests[4]
        self.pfo = self.ps3.forests[4]
        self.PF = self.PD[self.pfo.data_offset:]
        self.w = WW.Writer(fore_only, wii_sig, data_offset=self.wfo.data_offset)
        self.gpu_off = self.wfo.gpu_offset
        self.w.G = bytearray(wii_sig[:self.gpu_off])           # the donor's forest data is no longer referenced
        # forest 4 must stay one contiguous block: the forests after it (and the name strings) are moved behind it at the end
        self.nf = len(wmodel.forests)
        self.after = [wmodel.forests[i].data_offset for i in range(5, self.nf)]
        self.f4_len = (self.after[0] - self.wfo.data_offset) if self.after else len(self.w.F)
        self.tail_f = bytes(self.w.F[self.f4_len:])
        del self.w.F[self.f4_len:]
        self.F = self.w.F
        self.prim_tpl_hole = None
        self._holes()
        self.max_trees = max_trees
        self.strings = {}
        self.tex_cache = {}
        self.mat_cache = {}
        self.mesh_cache = {}
        self.new_tex = []
        self.stats = dict(tris_in=0, tris_out=0, prims=0, skipped=0)
        self._templates()

    # ------------------------------------------------------------------------------------------------------ memory
    def _holes(self):
        """The donor's own display lists are dead once its trees are dropped: reuse their space for the new display lists, so the
        .sif does not grow by the size of both tracks (the console has very little memory)."""
        F = self.F
        keep = set()
        self.holes = []
        self._plain_alloc = self.w.alloc_f
        for t in self.wfo.trees:
            for b in t.branches:
                for me in b.meshes:
                    for p in me.primitives:
                        for o in (0xF8, 0x100):
                            size, ptr = BE(F, p.offset + o), BE(F, p.offset + o + 4)
                            if size and ptr:
                                self.holes.append([ptr, (size + 0x1F) // 0x20 * 0x20, p.offset])
        self.w.alloc_f = self._alloc

    def _alloc(self, data, align=0x20):
        n = len(data)
        if n >= 0x80 and align >= 0x20 and getattr(self, "holes", None):
            for h in self.holes:
                start = (h[0] + align - 1) // align * align
                if start + n <= h[0] + h[1] and h[2] != self.prim_tpl_hole:
                    self.F[start:start + n] = data
                    end = start + (n + 0x1F) // 0x20 * 0x20
                    left = h[0] + h[1] - end
                    if left >= 0x80:
                        h[0], h[1] = end, left
                    else:
                        self.holes.remove(h)
                    return start
        return self._plain_alloc(data, align)

    # ------------------------------------------------------------------------------------------------------ templates
    def _templates(self):
        F = self.F
        mats = {}
        prims = []
        for t in self.wfo.trees:
            for b in t.branches:
                for me in b.meshes:
                    for p in me.primitives:
                        if p.material:
                            prims.append(p)
        ti = getattr(self, "tree_tpl_index", 52)
        self.tree_tpl = bytes(F[self.wfo.trees[ti].offset:self.wfo.trees[ti].offset + 0x74])
        self.prim_tpl = None
        self.mat_opaque = self.mat_cut = self.mat_none = None
        for p in prims:
            m = p.material
            nt = BE(F, m.offset + 144)
            if nt == 1 and m.flags == 0x80012 and self.mat_opaque is None and BE(F, BE(F, BE(F, m.offset + 148)) + 4) \
                    and BE(F, BE(F, BE(F, BE(F, m.offset + 148)) + 4) + 0x34) == 0xFF000000:
                self.mat_opaque = m.offset
            if nt == 1 and m.flags == 0x80052 and self.mat_cut is None and BE(F, BE(F, BE(F, BE(F, m.offset + 148)) + 4) + 0x34) == 0x10100:
                self.mat_cut = m.offset
            if nt == 0 and m.flags == 0x80012 and self.mat_none is None:
                self.mat_none = m.offset
            if self.prim_tpl is None and nt == 1 and m.flags == 0x80012 and BE(F, p.offset + 0x100) == 0:
                vs = BE(F, p.offset + 0x110)
                ai = BE(F, vs + 4)
                us = []
                j = 0
                while F[ai + 16 * j] != 0x0F:
                    us.append(F[ai + 16 * j])
                    j += 1
                if us == [3, 10, 11] and ai > p.offset and all(F[ai + 16 * k + 7] == s for k, s in enumerate((4, 5, 3))):
                    self.prim_tpl = p.offset
        if None in (self.mat_opaque, self.mat_cut, self.prim_tpl) or (self.mat_none is None and getattr(self, "need_untextured", True)):
            raise ValueError("the donor track lacks a template (opaque %s, cut-out %s, untextured %s, primitive %s)" % (
                self.mat_opaque, self.mat_cut, self.mat_none, self.prim_tpl))
        self.prim_tpl_hole = self.prim_tpl
        self.tex_tpl_opaque = BE(F, BE(F, BE(F, self.mat_opaque + 148)) + 4)
        self.tex_tpl_cut = BE(F, BE(F, BE(F, self.mat_cut + 148)) + 4)

    # ------------------------------------------------------------------------------------------------------ helpers
    def s(self, text):
        if text not in self.strings:
            self.strings[text] = self.w.alloc_f(text.encode("latin-1", "replace") + b"\0", 4)
        return self.strings[text]

    def pf(self, fmt, off, *v):
        self.w.pf(fmt, off, *v)

    # ------------------------------------------------------------------------------------------------------ textures
    def _decode(self, tex):
        from . import sp3
        sig = self.ps3.sig
        off = tex.data_offset + self.pfo.gpu_offset            # texture pointers are relative to the forest's .sig data
        base = tex.fmt & 0x9F
        w, h = tex.width, tex.height
        if base == 0x85:
            n = w * h * 4
        elif base in (0x86, 0x87, 0x88):
            n = max(1, w // 4) * max(1, h // 4) * (8 if base == 0x86 else 16)
        else:
            return None
        if off + n > len(sig):
            return None
        return sp3._decode_level(sig[off:off + n], tex.fmt, w, h)

    def texture(self, tex):
        """Wii texture record for a PS3 diffuse texture -> (record offset, has_cutout_alpha) or (None, False)."""
        if tex.offset in self.tex_cache:
            return self.tex_cache[tex.offset]
        img = self._decode(tex)
        if getattr(self, "test_checker", False):                   # diagnostic: every texture becomes a numbered colour checker
            import zlib
            h = zlib.crc32(tex.name.encode()) & 0xFFFFFF
            base = np.array([(h >> 16) & 255, (h >> 8) & 255, h & 255], np.float32) * 0.6 + 80
            yy, xx = np.mgrid[0:256, 0:256]
            chk = ((xx // 32 + yy // 32) % 2).astype(np.float32)
            im = np.zeros((256, 256, 4), np.uint8)
            im[..., :3] = (base[None, None, :] * (0.45 + 0.55 * chk[..., None])).astype(np.uint8)
            im[..., 3] = 255
            im[:6, :] = 255; im[:, :6] = 255                       # white border on every tile
            im[:12, :12] = [255, 0, 0, 255]                        # red marker = top-left corner of the tile
            img = im
        if img is None:
            self.log("  texture %s (format 0x%02X) cannot be decoded - material left untextured" % (tex.name, tex.fmt))
            self.tex_cache[tex.offset] = (None, False)
            return self.tex_cache[tex.offset]
        img = np.ascontiguousarray(img[..., :4])
        a = img[..., 3]
        cut = bool((a < 64).mean() > 0.01)
        h, wd = img.shape[:2]
        while max(wd, h) > self.max_tex:
            wd, h = max(8, wd // 2), max(8, h // 2)
        wd, h = max(8, wd // 8 * 8), max(8, h // 8 * 8)
        img = _pad(img, wd, h)
        if not cut:
            img = img.copy()
            img[..., 3] = 255
        levels = []
        lw, lh, cur = wd, h, img
        while True:
            levels.append(gx.encode_cmpr(np.ascontiguousarray(cur)))
            if min(lw, lh) <= 8 or len(levels) >= 8:
                break
            lw, lh = lw // 2, lh // 2
            cur = _pad(img, lw, lh)
        data = b"".join(levels)
        gptr = self.w.alloc_g(data)
        tpl = self.tex_tpl_cut if cut else self.tex_tpl_opaque
        rec = bytearray(self.F[tpl:tpl + 0x58])
        struct.pack_into(">I", rec, 0, self.s(tex.name))
        struct.pack_into(">HH", rec, 0x0C, wd, h)
        struct.pack_into(">I", rec, 0x10, 0xE)
        struct.pack_into(">I", rec, 0x1C, 5 if len(levels) > 1 else 1)   # GX min filter (retail: 5 = trilinear, 1 = linear without mips), not the level count
        struct.pack_into(">f", rec, 0x28, float(len(levels)))
        struct.pack_into(">I", rec, 0x38, len(data) if cut else 0)
        if getattr(self, "retail_tex", False):          # retail Wii track textures (e.g. Billy Hatcher): class 0 record
            struct.pack_into(">I", rec, 0x08, 0)
            struct.pack_into(">I", rec, 0x30, 0)
        struct.pack_into(">I", rec, 0x48, gptr - self.gpu_off)
        off = self.w.alloc_f(bytes(rec), 4)
        self.new_tex.append(off)
        self.tex_cache[tex.offset] = (off, cut)
        return off, cut

    def material(self, pm):
        d = next((t for fl, t in pm.textures if (fl >> 16) & 0xFF == 0x02), None)
        key = d.offset if d is not None else None
        if key in self.mat_cache:
            return self.mat_cache[key]
        if d is None:
            self.mat_cache[key] = self.mat_none
            return self.mat_none
        toff, cut = self.texture(d)
        if toff is None:
            self.mat_cache[key] = self.mat_none
            return self.mat_none
        tpl = self.mat_cut if cut else self.mat_opaque
        F = self.F
        tp = BE(F, tpl + 148)
        so_tpl = BE(F, tp)
        off = self.w.alloc_f(b"\0" * (0xA0 + 4 + 0x14), 0x20)
        rec = bytearray(F[tpl:tpl + 0xA0])
        struct.pack_into(">I", rec, 148, off + 0xA0)
        struct.pack_into(">I", rec, 152, self.s(pm.name or "mat"))
        F[off:off + 0xA0] = rec
        struct.pack_into(">I", F, off + 0xA0, off + 0xA4)
        slot = bytearray(F[so_tpl:so_tpl + 0x14])
        struct.pack_into(">I", slot, 4, toff)
        if getattr(self, "retail_tex", False):
            struct.pack_into(">I", slot, 0, 0x50020000)
        F[off + 0xA4:off + 0xA4 + 0x14] = slot
        self.mat_cache[key] = off
        return off

    # ------------------------------------------------------------------------------------------------------ primitives
    def clone_prim(self, material_off):
        F = self.F
        dp = self.prim_tpl
        vs = BE(F, dp + 0x110)
        ai = BE(F, vs + 4)
        n = 0
        while F[ai + 16 * n] != 0x0F:
            n += 1
        end = ai + 16 * (n + 1)
        blob = bytearray(F[dp:end])
        new = self.w.alloc_f(bytes(blob), 0x20)
        d = new - dp
        for o in range(0, 0x118, 4):                       # rebase pointers into the blob
            v = BE(F, dp + o)
            if dp < v < end:
                struct.pack_into(">I", F, new + o, v + d)
        nvs = BE(F, dp + 0x110) + d
        struct.pack_into(">I", F, nvs + 4, ai + d)
        for o in range(0, 0x10, 4):
            v = BE(F, vs + o)
            if dp < v < end and o != 4:
                struct.pack_into(">I", F, nvs + o, v + d)
        struct.pack_into(">I", F, new + 0xA0, material_off)
        return new

    def _prim(self, p):
        """Decimate and convert one PS3 primitive -> Wii primitive record offset (or None)."""
        if p.positions is None or len(p.positions) == 0 or p.material is None or len(p.indices) < 3:
            self.stats["skipped"] += 1
            return None
        P = np.asarray(p.positions, np.float32)
        T = np.asarray(p.indices, np.int64).reshape(-1, 3)
        N = None if p.normals is None else np.asarray(p.normals, np.float32)
        UV = None if p.uvs is None else np.asarray(p.uvs, np.float32) * [1, -1] + [0, 1]      # PS3 -> Wii: V is flipped
        self.stats["tris_in"] += len(T)
        if UV is not None and getattr(self, "uv_scale", 1.0) != 1.0:
            UV = UV * np.float32(self.uv_scale)
        # weld vertices that only differ by normal (the Wii format has none), so seams are the only locked edges
        key = np.round(P, 3)
        if UV is not None:
            key = np.concatenate([key, np.round(UV, 3)], 1)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        if len(first) < len(P):
            if N is not None:
                Ns = np.zeros((len(first), 3), np.float32)
                np.add.at(Ns, inv, N)
                N = Ns
            P = P[first]
            UV = None if UV is None else UV[first]
            T = inv[T]
            T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 0] != T[:, 2])]
        if len(T) > 120 and self.ratio < 1.0:
            T, alive = dec.decimate(P, T, max(40, int(len(T) * self.ratio)), uv=UV)
            arrs, T = dec.compact([P] + ([N] if N is not None else []) + ([UV] if UV is not None else []), T, alive)
            P = arrs[0]
            k = 1
            if N is not None:
                N = arrs[k]
                k += 1
            if UV is not None:
                UV = arrs[k]
        if getattr(self, "uv_fract", False) and UV is not None and len(UV):       # TEST: every UV forced into 0..1 (shows whether tiled surfaces lose their texture only through repeat / wrap)
            UV = (np.asarray(UV, np.float64) % 1.0).astype(np.float32)
        cap = float(getattr(self, "uv_cap", 0) or 0)
        if cap and UV is not None and len(T):                      # test: shrink a primitive's UVs so none exceed +-cap (coarser tiling, but in hardware range)
            fin = np.isfinite(UV).all(1)
            mx = float(np.abs(UV[fin]).max()) if fin.any() else 0.0
            if mx > cap:
                UV = (UV * np.float32(cap / mx)).astype(np.float32)
        if UV is not None and len(T) and float(np.abs(UV).max()) > 24.0:
            # Wii s16 UVs hold about +-64: bisect triangles whose UV span is larger so the whole-tile shift below can bring each piece into range
            cap = 6 * len(T) + 64
            for _ in range(16 if getattr(self, "uv_bisect", False) else 0):
                tu = UV[T]
                ext = (tu.max(1) - tu.min(1)).max(1)
                bad = np.nonzero(ext > getattr(self, "uv_lim", 30.0))[0]
                if not len(bad) or len(T) + len(bad) > cap:
                    break
                tb = T[bad]
                ua, ub, uc = UV[tb[:, 0]], UV[tb[:, 1]], UV[tb[:, 2]]
                lab = np.abs(ua - ub).max(1); lbc = np.abs(ub - uc).max(1); lca = np.abs(uc - ua).max(1)
                e = np.argmax(np.stack([lab, lbc, lca], 1), axis=1)           # 0: a-b, 1: b-c, 2: c-a
                i0 = np.where(e == 0, tb[:, 0], np.where(e == 1, tb[:, 1], tb[:, 2]))
                i1 = np.where(e == 0, tb[:, 1], np.where(e == 1, tb[:, 2], tb[:, 0]))
                i2 = np.where(e == 0, tb[:, 2], np.where(e == 1, tb[:, 0], tb[:, 1]))
                nv = len(P) + np.arange(len(bad))
                P = np.concatenate([P, (P[i0] + P[i1]) * 0.5]).astype(np.float32)
                UV = np.concatenate([UV, (UV[i0] + UV[i1]) * 0.5]).astype(np.float32)
                if N is not None:
                    nn = N[i0] + N[i1]
                    nn = nn / np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
                    N = np.concatenate([N, nn]).astype(np.float32)
                keep = np.ones(len(T), bool); keep[bad] = False
                T = np.concatenate([T[keep], np.stack([i0, nv, i2], 1), np.stack([nv, i1, i2], 1)]).astype(T.dtype)
        if UV is not None and len(T) and float(np.abs(UV).max()) > 24.0:
            # GX texture coordinates overflow when |uv| * texture size exceeds ~32768 texels, which flattens big tiled surfaces.
            # The textures repeat, so every triangle can be moved by a whole number of tiles towards the origin; vertices
            # shared between triangles with different shifts are duplicated.
            tc = UV[T].astype(np.float64)                                      # (n, 3, 2) per-corner UVs
            ext = (tc.max(1) - tc.min(1)).max(1)
            flat = ext > getattr(self, "uv_lim", 30.0)                                                  # unusable span (garbage / huge): sample one point
            tc[flat] = tc[flat].mean(1, keepdims=True)
            tc -= np.floor(tc.min(1))[:, None, :]                              # whole-tile shift per triangle (textures repeat)
            keys = np.concatenate([T.reshape(-1, 1).astype(np.float64), np.round(tc.reshape(-1, 2), 4)], 1)
            uq, inv2 = np.unique(keys, axis=0, return_inverse=True)
            vi = uq[:, 0].astype(np.int64)
            UV = uq[:, 1:].astype(np.float32)
            P = P[vi]
            if N is not None:
                N = N[vi]
            T = inv2.reshape(-1, 3)
        self.stats["tris_out"] += len(T)
        if N is not None:
            L = np.array([0.35, 0.8, 0.45], np.float32)
            L /= np.linalg.norm(L)
            ln = np.linalg.norm(N, axis=1, keepdims=True)
            ln[ln == 0] = 1
            lam = np.clip(((N / ln) @ L), -1, 1) * 0.5 + 0.5
            sh = 0.62 + 0.38 * lam
            C = np.clip(np.stack([sh, sh, sh, np.ones_like(sh)], 1) * 255, 0, 255).astype(np.uint8)
        else:
            C = None
        if getattr(self, "no_shade", False):
            C = None
        mat = self.material(p.material)
        if getattr(self, "skip_tex", None):
            dn = next((t.name for fl, t in p.material.textures if (fl >> 16) & 0xFF == 0x02), "")
            if dn.upper() in self.skip_tex:
                return None
        ms = int(getattr(self, "max_tris", 0) or 0)
        if ms and len(T) > ms:
            # retail primitives are small (~150 triangles): split big ones into spatially compact chunks
            cen = P[T].mean(1)
            axis = int(np.argmax(np.ptp(cen, axis=0)))
            T = T[np.argsort(cen[:, axis], kind="stable")]
            chunks = [T[i:i + ms] for i in range(0, len(T), ms)]
        else:
            chunks = [T]
        outs = []
        for Tc in chunks:
            used, inv3 = np.unique(Tc.reshape(-1), return_inverse=True)
            Pc = P[used]
            Cc = None if C is None else C[used]
            UVc = None if UV is None else UV[used]
            po = self.clone_prim(mat)
            r = WW.rebuild_primitive(self.w, po, dict(P=Pc, N=None, UV=UVc, C=Cc, tris=inv3.reshape(-1)), None, gpu_off=self.gpu_off)
            if not r.ok:
                self.log("  primitive skipped: %s" % r.reason)
                self.stats["skipped"] += 1
                continue
            self.stats["prims"] += 1
            outs.append(po)
        return outs

    def _mesh(self, me):
        if me.offset in self.mesh_cache:
            return self.mesh_cache[me.offset]
        prim_offs = [x for p in me.primitives for x in (self._prim(p) or [])]
        res = 0
        if prim_offs:
            sphere = self.PF[me.offset:me.offset + 16]
            base = self.w.alloc_f(b"\0" * (0x28 + 4 * len(prim_offs)), 0x20)
            ptr_off = base + 0x28
            head = bytearray(0x28)
            head[0:16] = sphere
            struct.pack_into(">II", head, 0x10, len(prim_offs), ptr_off)
            struct.pack_into(">II", head, 0x18, 0, ptr_off)
            struct.pack_into(">II", head, 0x20, ptr_off, self.s(me.name or "mesh"))
            self.F[base:base + 0x28] = head
            for i, po in enumerate(prim_offs):
                struct.pack_into(">I", self.F, ptr_off + 4 * i, po)
            res = base
        self.mesh_cache[me.offset] = res
        return res

    # ------------------------------------------------------------------------------------------------------ trees
    def _tree(self, t):
        F, PF = self.F, self.PF
        nb = len(t.branches)
        ptrs = self.w.alloc_f(b"\0" * (4 * nb), 4)
        first_mesh = 0
        for bi, b in enumerate(t.branches):
            mesh = 0
            if b.flags & 8 and b.meshes:
                mesh = self._mesh(b.meshes[0])
            flags = (b.flags & ~16) if mesh else (b.flags & ~(8 | 16))
            size = 0x18 if flags & 8 else 0x14
            o = self.w.alloc_f(b"\0" * size, 4)
            struct.pack_into(">hhhh", F, o, b.parent, b.child, b.sibling, flags)
            struct.pack_into(">II", F, o + 8, b.hash, self.s(b.name.split("|")[-1]))
            if size == 0x18:
                struct.pack_into(">I", F, o + 0x14, mesh)
                first_mesh = first_mesh or mesh
            struct.pack_into(">I", F, ptrs + 4 * bi, o)
        arrs = []
        for k in (0x10, 0x14, 0x18):
            p = BE(PF, t.offset + k)
            arrs.append(self.w.alloc_f(bytes(PF[p:p + 16 * nb]) if p else b"\0" * (16 * nb), 0x10))
        to = self.w.alloc_f(self.tree_tpl, 0x20)
        struct.pack_into(">II", F, to, 0, t.hash)
        struct.pack_into(">I", F, to + 8, nb)
        struct.pack_into(">I", F, to + 0xC, ptrs)
        struct.pack_into(">3I", F, to + 0x10, *arrs)
        struct.pack_into(">I", F, to + 0x48, first_mesh)
        return to

    def _tags(self):
        PF, F = self.PF, self.F
        nh, hp = BE(PF, 0x10), BE(PF, 0x14)
        blocks = []
        for i in range(nh):
            h, c, p = BE(PF, hp + 12 * i), BE(PF, hp + 12 * i + 4), BE(PF, hp + 12 * i + 8)
            lst = [BE(PF, p + 4 * k) for k in range(c)]
            blocks.append((h, self.w.alloc_f(b"".join(struct.pack(">I", x) for x in lst), 4), len(lst)))
        return len(blocks), self.w.alloc_f(b"".join(struct.pack(">3I", h, n, p) for h, p, n in blocks), 4)

    def run(self):
        trees = self.pfo.trees if self.max_trees is None else self.pfo.trees[:self.max_trees]
        offs = []
        for ti, t in enumerate(trees):
            self.log("tree %d/%d %s (%d branches)" % (ti + 1, len(trees), t.branches[0].name if t.branches else "", len(t.branches)))
            offs.append(self._tree(t))
        table = self.w.alloc_f(b"".join(struct.pack(">I", o) for o in offs), 4)
        F = self.F
        if getattr(self, "keep_donor_tables", False):                  # diagnostics: donor tag list and textures stay listed
            old = [BE(F, BE(F, 0xC) + 4 * i) for i in range(BE(F, 8))]
            allt = old + self.new_tex
            tex_tab = self.w.alloc_f(b"".join(struct.pack(">I", o) for o in allt), 4)
            struct.pack_into(">II", F, 0, len(offs), table)
            struct.pack_into(">II", F, 8, len(allt), tex_tab)
        else:
            ntag, tags = self._tags()
            tex_tab = self.w.alloc_f(b"".join(struct.pack(">I", o) for o in self.new_tex), 4)
            struct.pack_into(">II", F, 0, len(offs), table)
            struct.pack_into(">II", F, 8, len(self.new_tex), tex_tab)
            struct.pack_into(">II", F, 0x10, ntag, tags)
        struct.pack_into(">I", F, 0x1C, tex_tab)
        self.log("triangles %d -> %d in %d primitives (%d skipped), %d textures" % (
            self.stats["tris_in"], self.stats["tris_out"], self.stats["prims"], self.stats["skipped"], len(self.new_tex)))
        return self._finish(), bytes(self.w.G)

    def _finish(self):
        w = self.w
        d0 = self.wfo.data_offset
        new_len = (len(w.F) + 0xFF) // 0x100 * 0x100
        w.F.extend(b"\0" * (new_len - len(w.F)))
        shift = new_len - self.f4_len
        head = bytearray(w.head)
        n = BE(head, 0)
        for i in range(n):
            e = 4 + 16 * i
            struct.pack_into(">I", head, e + 4, BE(head, e + 4) + shift)          # name pointers (absolute, behind the forests)
            if i >= 5:
                struct.pack_into(">I", head, e + 8, BE(head, e + 8) + shift)
        D = bytes(head) + bytes(w.F) + self.tail_f
        size2 = w.size2 + shift
        size = (16 + len(D) + 0x7F) // 0x80 * 0x80
        D += b"\0" * (size - 16 - len(D))
        return b"FORE" + struct.pack(">III", size, size2, 0x44332211) + D


def convert(ps3_sif, ps3_sig, wii_sif, wii_sig, ratio=0.45, max_tex=256, log=print, max_trees=None):
    """Return (.sif, .sig) in the Wii format for a PS3 track."""
    c = Conv(ps3_sif, ps3_sig, wii_sif, wii_sig, ratio, max_tex, log, max_trees)
    fore, sig = c.run()
    order = _chunks(c.ps3_sif)
    wl = _chunks(c.wii_sif)
    fi = next(i for i, x in enumerate(wl) if x[0] == b"FORE")
    _, wo, ws = wl[fi + 1]                                # the donor's RELO after FORE (its size word counts the forests)
    out = bytearray()
    for k, (tag, o, size) in enumerate(order):
        if tag == b"LF 2":
            break
        if tag == b"FORE":
            out += fore
        elif tag == b"RELO" and order[k - 1][0] == b"FORE":
            out += c.wii_sif[wo:wo + ws]
        else:
            out += c.ps3_sif[o:o + size]
    return bytes(out), sig
