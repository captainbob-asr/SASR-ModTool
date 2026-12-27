"""Sonic & All-Stars Racing Transformed (Wii U) .cpu.swu / .gpu.swu resource packages.

The .cpu.swu file is a list of records (type hash, 0x22, size, ...) each followed by a 0x80+ byte relocation record
(type 0x0eb411b1).  Records that own GPU data (textures, models, shaders) list their size at +0x10; that data lives in
the .gpu.swu file, laid out back to back in record order.  Big-endian.

Textures are GX2 surfaces (de-tiled with the vendored addrlib, see wiiustz).  Models hold vertex-buffer objects
(count, stride, GPU offset), a vertex declaration (attribute list), an index buffer and per-primitive records.
"""
import os
import re
import struct

import numpy as np

from . import addrlib_gx2 as A

TEXTURE, MODEL, SKELETON, MATERIAL = 0x0C82D1D6, 0x031912CA, 0x00B85A11, 0x0109C979
FMT_NAMES = {0x1A: "RGBA8", 0x31: "BC1", 0x32: "BC2", 0x33: "BC3", 0x34: "BC4", 0x35: "BC5"}


class SwuError(Exception):
    pass


class Package:
    def __init__(self, cpu, gpu):
        self.cpu, self.gpu = cpu, gpu
        self.records = []
        o, acc = 0, 0
        while o + 12 <= len(cpu):
            h, f, s = struct.unpack_from(">III", cpu, o)
            if s < 12 or o + s > len(cpu):
                raise SwuError("bad record at 0x%X" % o)
            r = dict(index=len(self.records), off=o, hash=h, flag=f, size=s, gpu=None, gsize=0)
            if f == 0x22:
                r["gsize"] = struct.unpack_from(">I", cpu, o + 0x10)[0]
                if r["gsize"]:
                    r["gpu"] = acc
                    acc += r["gsize"]
            self.records.append(r)
            o += s
        if acc > len(gpu):
            raise SwuError("GPU file too small (%d < %d)" % (len(gpu), acc))

    def data(self, r):
        return self.cpu[r["off"]:r["off"] + r["size"]]

    def name(self, r):
        m = re.search(rb"[ -~]{10,}", self.data(r)[0x20:])
        return m.group().decode() if m else "0x%08x" % r["hash"]

    def of_type(self, h):
        return [r for r in self.records if r["flag"] == 0x22 and r["hash"] == h]

    # ---- textures --------------------------------------------------------------------------------------------------------------
    def texture_info(self, r):
        s = struct.unpack_from(">16I", self.data(r), 0x48)
        t = dict(dim=s[0], w=s[1], h=s[2], depth=s[3], mips=s[4], fmt=s[5], aa=s[6], use=s[7], size=s[8], tile=s[12],
                 swizzle=s[13], pitch=s[15], rec=r)
        return t

    def decode_texture(self, r):
        t = self.texture_info(r)
        if t["fmt"] not in FMT_NAMES:
            raise SwuError("unsupported texture format 0x%x" % t["fmt"])
        w, h, fmt = t["w"], t["h"], t["fmt"]
        faces = t["depth"] if t["dim"] == 3 else 1
        so = A.getSurfaceInfo(fmt, w, h, 1, t["dim"], t["tile"], t["aa"], 0)
        data = self.gpu[r["gpu"]:r["gpu"] + r["gsize"]]
        lin = A.deswizzle(w, h, 1, fmt, t["aa"], t["use"], t["tile"], t["swizzle"], so.pitch, so.bpp, 0, 0, data)
        return _decode_linear(lin, w, h, fmt)

    def _level_info(self, r):
        s = struct.unpack_from(">40I", self.data(r), 0x48)
        t = self.texture_info(r)
        t["mipptr"], t["mipoff"] = s[11], s[16:29]
        return t

    def level_range(self, t, lvl):
        so = A.getSurfaceInfo(t["fmt"], t["w"], t["h"], 1, t["dim"], t["tile"], t["aa"], lvl)
        off = 0 if lvl == 0 else (t["mipptr"] if lvl == 1 else t["mipptr"] + t["mipoff"][lvl - 1])
        return so, off

    def decode_levels(self, r):
        """RGBA arrays of every mip level (2D textures only)."""
        t = self._level_info(r)
        if t["dim"] != 1 or t["fmt"] not in FMT_NAMES:
            raise SwuError("only plain 2D textures are supported here")
        data = self.gpu[r["gpu"]:r["gpu"] + r["gsize"]]
        out = []
        for lvl in range(max(1, t["mips"])):
            so, off = self.level_range(t, lvl)
            lw, lh = max(1, t["w"] >> lvl), max(1, t["h"] >> lvl)
            lin = A.deswizzle(lw, lh, 1, t["fmt"], t["aa"], t["use"], so.tileMode, t["swizzle"], so.pitch, so.bpp, 0, 0,
                              data[off:off + so.surfSize])
            out.append(_decode_linear(lin, lw, lh, t["fmt"]))
        return out

    def encode_texture(self, r, rgba):
        """New GPU bytes for texture record r from a full-size RGBA image (mip levels are regenerated)."""
        from PIL import Image
        from . import ps3stz
        t = self._level_info(r)
        if t["dim"] != 1 or t["fmt"] not in (0x1A, 0x31, 0x32, 0x33):
            raise SwuError("importing %s textures is not supported" % FMT_NAMES.get(t["fmt"], hex(t["fmt"])))
        if rgba.shape[:2] != (t["h"], t["w"]):
            raise SwuError("image must stay %dx%d (got %dx%d)" % (t["w"], t["h"], rgba.shape[1], rgba.shape[0]))
        data = bytearray(self.gpu[r["gpu"]:r["gpu"] + r["gsize"]])
        img = Image.fromarray(np.ascontiguousarray(rgba), "RGBA")
        for lvl in range(max(1, t["mips"])):
            lw, lh = max(1, t["w"] >> lvl), max(1, t["h"] >> lvl)
            cur = np.array(img if lvl == 0 else img.resize((lw, lh), Image.BOX))
            if t["fmt"] == 0x1A:
                lin = cur.tobytes()
            else:
                bw, bh = max(4, lw), max(4, lh)
                if (bw, bh) != (lw, lh):
                    pad = np.zeros((bh, bw, 4), np.uint8)
                    pad[:lh, :lw] = cur
                    pad[lh:, :] = pad[lh - 1:lh, :] if lh < bh else 0
                    pad[:, lw:] = pad[:, lw - 1:lw] if lw < bw else 0
                    cur = pad
                lin = ps3stz.encode_dxt(np.ascontiguousarray(cur), {0x31: 0x86, 0x32: 0x87, 0x33: 0x88}[t["fmt"]])
            so, off = self.level_range(t, lvl)
            tiled = A.swizzle(lw, lh, 1, t["fmt"], t["aa"], t["use"], so.tileMode, t["swizzle"], so.pitch, so.bpp, 0, 0,
                              lin + b"\0" * (so.surfSize - len(lin)) if so.surfSize > len(lin) else lin)
            data[off:off + len(tiled)] = tiled[:so.surfSize] if off + so.surfSize <= len(data) else tiled[:len(data) - off]
        return bytes(data)

    # ---- models ----------------------------------------------------------------------------------------------------------------
    def model(self, r):
        return Model(self, r)


def _decode_linear(lin, w, h, fmt):
    from . import sp3
    if fmt == 0x1A:
        return np.frombuffer(lin[:w * h * 4], np.uint8).reshape(h, w, 4).copy()
    bw, bh = (w + 3) // 4, (h + 3) // 4
    if fmt in (0x31, 0x32, 0x33):
        bpb = 8 if fmt == 0x31 else 16
        kind = {0x31: sp3.x360.FMT_DXT1, 0x32: sp3.x360.FMT_DXT3, 0x33: sp3.x360.FMT_DXT5}[fmt]
        blocks = np.frombuffer(lin[:bw * bh * bpb], np.uint8).reshape(bh, bw, bpb)
        return sp3.x360.decode_dxt(blocks, kind)[:h, :w]
    # BC4 / BC5
    bpb = 8 if fmt == 0x34 else 16
    blocks = np.frombuffer(lin[:bw * bh * bpb], np.uint8).reshape(bh, bw, bpb)
    out = np.zeros((bh * 4, bw * 4, 4), np.uint8)
    out[..., 3] = 255
    chans = [0] if fmt == 0x34 else [0, 1]
    for k, c in enumerate(chans):
        v = _bc4(blocks[:, :, 8 * k:8 * k + 8])
        if fmt == 0x34:
            out[..., 0] = out[..., 1] = out[..., 2] = v
        else:
            out[..., c] = v
    if fmt == 0x35:  # normal map: rebuild blue
        x = out[..., 0] / 127.5 - 1
        y = out[..., 1] / 127.5 - 1
        out[..., 2] = (np.sqrt(np.clip(1 - x * x - y * y, 0, 1)) * 127.5 + 127.5).astype(np.uint8)
    return out[:h, :w]


def _bc4(b):
    bh, bw = b.shape[:2]
    a0 = b[:, :, 0].astype(np.float32)
    a1 = b[:, :, 1].astype(np.float32)
    pal = np.zeros((bh, bw, 8), np.float32)
    pal[..., 0], pal[..., 1] = a0, a1
    gt = a0 > a1
    for i in range(1, 7):
        pal[..., i + 1] = np.where(gt, ((7 - i) * a0 + i * a1) / 7, np.where(i < 5, ((5 - i) * a0 + i * a1) / 5, 0))
    pal[..., 6] = np.where(gt, pal[..., 6], 0)
    pal[..., 7] = np.where(gt, pal[..., 7], 255)
    bits = np.zeros((bh, bw), np.uint64)
    for i in range(6):
        bits |= b[:, :, 2 + i].astype(np.uint64) << np.uint64(8 * i)
    out = np.zeros((bh * 4, bw * 4), np.uint8)
    for p in range(16):
        idx = ((bits >> np.uint64(3 * p)) & np.uint64(7)).astype(np.int64)
        v = np.take_along_axis(pal, idx[..., None], 2)[..., 0]
        out[(p // 4)::4, (p % 4)::4] = v.astype(np.uint8)
    return out


_FMT = {5: ">f4", 4: ">f2", 2: "u1", 0: "u1", 1: "u1"}


class Model:
    """A mesh record: vertex streams, index buffer and primitive records."""

    def __init__(self, pkg, r):
        self.pkg, self.r = pkg, r
        self.b = pkg.data(r)
        self.w = struct.unpack(">%dI" % (len(self.b) // 4), self.b[:len(self.b) // 4 * 4])
        self.name = pkg.name(r)
        self.buffers = {}
        for q in range(6, len(self.w)):
            if self.w[q] == q * 4 - 0x34:
                base = q * 4 - 0x14
                self.buffers[self.w[q]] = dict(obj=base, count=self.w[(base + 0xC) // 4], stride=self.w[(base + 0x10) // 4],
                                               off=self.w[(base + 0x18) // 4])
        self.prims = self._find_prims()

    def u32(self, o):
        return self.w[o // 4]

    def _is_decl(self, bf):
        return bf["stride"] > 0x100 and bf["count"] <= 16

    def _find_prims(self):
        w, bufs = self.w, self.buffers
        out, i = [], 6
        while i < len(w) - 8:
            p = w[i]
            if p in bufs and self._is_decl(bufs[p]) and w[i - 1] and w[i - 1] + 0x20 < len(self.b):
                j = i + 1
                streams = []
                while j < len(w) and w[j] in bufs and not self._is_decl(bufs[w[j]]) and bufs[w[j]]["stride"] != 2:
                    streams.append(bufs[w[j]])
                    j += 1
                if streams and j < len(w) and w[j] in bufs and bufs[w[j]]["stride"] == 2:
                    mi = w[i - 1] + 0x20
                    out.append(dict(rec=(i - 4) * 4, vstart=w[i - 4], istart=w[i - 3], mesh=mi, decl=bufs[p], streams=streams,
                                    ib=bufs[w[j]], nidx=self.u32(mi + 0x1C), nvert=self.u32(mi + 0x24)))
                    i = j
            i += 1
        return out

    def attributes(self, decl):
        ap = decl["stride"] + 0x20
        attrs = []
        for k in range(decl["count"]):
            a, b = self.b[ap + 8 * k:ap + 8 * k + 4], self.b[ap + 8 * k + 4:ap + 8 * k + 8]
            if k == 0 and False:
                pass
            attrs.append(dict(stream=a[0], offset=a[3], fmt=b[0], ncomp=b[1], sem=b[2]))
        return attrs

    def _stream(self, prim, a, start, n):
        bf = prim["streams"][a["stream"]]
        elsz = {5: 4, 4: 2, 2: 1, 0: 1}[a["fmt"]]
        gp = self.pkg.gpu
        base = self.r["gpu"] + bf["off"] + start * bf["stride"]
        raw = np.frombuffer(gp[base:base + n * bf["stride"]], np.uint8).reshape(n, bf["stride"])
        sl = raw[:, a["offset"]:a["offset"] + elsz * a["ncomp"]].copy()
        v = np.frombuffer(sl.tobytes(), _FMT[a["fmt"]]).reshape(n, a["ncomp"])
        if a["fmt"] == 2:
            v = v.astype(np.float32) / 255.0
        return v.astype(np.float32)

    def read(self, prim):
        n = prim["nvert"]
        attrs = self.attributes(prim["decl"])
        out = {}
        for a in attrs:
            if a["stream"] >= len(prim["streams"]):
                continue
            try:
                v = self._stream(prim, a, prim["vstart"], n)
            except Exception:
                continue
            out[a["sem"]] = v
        ib = prim["ib"]
        base = self.r["gpu"] + ib["off"] + prim["istart"] * 2
        idx = np.frombuffer(self.pkg.gpu[base:base + prim["nidx"] * 2], ">u2").astype(np.int64)
        return dict(pos=out.get(0), normal=out.get(1), colour=out.get(2), uv=out.get(3), tri=idx.reshape(-1, 3))


def material_table(pkg):
    """{material identity hash: dict(name, maps={slot: texture name})}.  A material lists its texture slots by name (gDiffuseTexture,
    gNormalTexture, ...) and refers to the textures by hash at word 208 + 12 * (slot - 1) (slot 0 is gShadowTexture)."""
    tex = {}
    for t in pkg.of_type(TEXTURE):
        w = struct.unpack(">%dI" % (len(pkg.data(t)) // 4), pkg.data(t)[:len(pkg.data(t)) // 4 * 4])
        tex[w[8]] = _safe(os.path.splitext(os.path.basename(pkg.name(t)).replace(".texture", ""))[0])
    out = {}
    for m in pkg.of_type(MATERIAL):
        b = pkg.data(m)
        w = struct.unpack(">%dI" % (len(b) // 4), b[:len(b) // 4 * 4])
        strs = [x.group().decode() for x in re.finditer(rb"[ -~]{6,}", b)]
        slots = [x for x in strs if x.startswith("g") and "." not in x]
        name = strs[-1].split("/")[-1].replace(".material", "").split(":")[-1] if strs else "material_%x" % w[8]
        maps = {}
        for k, sl in enumerate(slots[1:]):
            h = w[208 + 12 * k] if 208 + 12 * k < len(w) else 0
            if h in tex:
                maps[sl] = tex[h]
        out[w[8]] = dict(name=_safe(name), maps=maps)
    return out


def model_materials(model, table):
    """Materials a model lists (identity hashes in its words 32..), in order."""
    return [table[x] for x in model.w[32:32 + 64] if x in table]


def write_mtl(path, mats, texdir="../textures"):
    seen, lines = set(), []
    for m in mats:
        if m["name"] in seen:
            continue
        seen.add(m["name"])
        mp = m["maps"]
        lines += ["newmtl %s" % m["name"], "Ka 1 1 1", "Kd 1 1 1", "Ks 0 0 0", "d 1"]
        kd = next((mp[k] for k in ("gDiffuseTexture", "gAlbedoTexture", "gGradient", "gLitSphere", "gOverlay") if k in mp), None)
        if kd:
            lines.append("map_Kd %s/%s.png" % (texdir, kd))
        if "gSpecularTexture" in mp:
            lines.append("map_Ks %s/%s.png" % (texdir, mp["gSpecularTexture"]))
        if "gNormalTexture" in mp:
            lines.append("map_Bump %s/%s.png" % (texdir, mp["gNormalTexture"]))
        lines.append("")
    open(path, "w").write("\n".join(lines))


def write_obj(model, path, tex_names=None, table=None):
    """OBJ export.  A primitive whose file has no UVs (all zero, e.g. the avatar body) gets a generated box projection
    (see objuv) so the OBJ always carries a UV map; texture coordinates are numbered separately from the vertices."""
    from . import objuv
    lines = ["# %s" % model.name]
    mats = model_materials(model, table) if table else []
    if mats:
        mtl = os.path.splitext(path)[0] + ".mtl"
        write_mtl(mtl, mats)
        lines.append("mtllib %s" % os.path.basename(mtl))
        lines.append("# materials listed by the model: " + ", ".join(m["name"] for m in mats))
    single = mats[0]["name"] if len(set(m["name"] for m in mats)) == 1 else None
    voff = 1
    vtoff = 1
    for k, p in enumerate(model.prims):
        d = model.read(p)
        if d["pos"] is None:
            continue
        lines.append("g prim%d" % k)
        if single:
            lines.append("usemtl %s" % single)
        for v in d["pos"]:
            lines.append("v %.6f %.6f %.6f" % tuple(v[:3]))
        has_uv = d["uv"] is not None and d["uv"].shape[1] >= 2 and np.any(d["uv"])
        hn = d["normal"] is not None
        if hn:
            for nn in d["normal"]:
                lines.append("vn %.5f %.5f %.5f" % tuple(nn[:3]))
        tri = d["tri"]
        tri = tri[(tri[:, 0] != tri[:, 1]) & (tri[:, 1] != tri[:, 2]) & (tri[:, 0] != tri[:, 2])] if len(tri) else tri
        if has_uv:
            for t in d["uv"]:
                lines.append("vt %.6f %.6f" % (t[0], 1 - t[1]))
            tvt = tri + vtoff
            vtoff += len(d["pos"])
        else:
            g = objuv.box_uv(d["pos"][:, :3], tri)
            for tr in g:
                for u, v in tr:
                    lines.append("vt %.6f %.6f" % (u, 1 - v))
            tvt = vtoff + np.arange(len(tri) * 3).reshape(-1, 3)
            vtoff += 3 * len(tri)
        for t, tv in zip(tri + voff, tvt):
            lines.append("f " + " ".join("%d/%d" % (i, j) + ("/%d" % i if hn else "") for i, j in zip(t, tv)))
        voff += len(d["pos"])
    open(path, "w").write("\n".join(lines) + "\n")


def export_textures(cpu_path, gpu_path, outdir, log=print):
    """PNG of every 2D texture (base level) + manifest.txt; returns the number written."""
    from PIL import Image
    pkg = Package(open(cpu_path, "rb").read(), open(gpu_path, "rb").read())
    os.makedirs(outdir, exist_ok=True)
    lines = ["# index<TAB>file<TAB>size<TAB>format<TAB>mips<TAB>game path"]
    n = 0
    for i, r in enumerate(pkg.of_type(TEXTURE)):
        t = pkg.texture_info(r)
        fn = "%02d_%s.png" % (i, _safe(os.path.splitext(os.path.basename(pkg.name(r)).replace(".texture", ""))[0]))
        try:
            img = pkg.decode_levels(r)[0]
            Image.fromarray(img, "RGBA").save(os.path.join(outdir, fn))
            n += 1
        except Exception as e:
            log("texture %d %s: %s" % (i, pkg.name(r), e))
            fn = "(not exported)"
        lines.append("%d\t%s\t%dx%d\t%s\t%d\t%s" % (i, fn, t["w"], t["h"], FMT_NAMES.get(t["fmt"], hex(t["fmt"])), t["mips"], pkg.name(r)))
    open(os.path.join(outdir, "manifest.txt"), "w").write("\n".join(lines) + "\n")
    return n


def import_textures(cpu_path, gpu_path, folder, out_gpu, log=print):
    """Re-encode every edited NN_*.png into a new .gpu.swu (the .cpu.swu is unchanged).  Returns the number replaced."""
    from PIL import Image
    pkg = Package(open(cpu_path, "rb").read(), open(gpu_path, "rb").read())
    texs = pkg.of_type(TEXTURE)
    gpu = bytearray(pkg.gpu)
    done = 0
    for name in sorted(os.listdir(folder)):
        m = re.match(r"^(\d+)_.*\.png$", name, re.I)
        if not m:
            continue
        i = int(m.group(1))
        if i >= len(texs):
            log("no texture %d" % i)
            continue
        r = texs[i]
        img = np.array(Image.open(os.path.join(folder, name)).convert("RGBA"))
        try:
            if np.array_equal(img, pkg.decode_levels(r)[0]):
                continue
            new = pkg.encode_texture(r, img)
        except SwuError as e:
            log("%s: %s" % (name, e))
            continue
        gpu[r["gpu"]:r["gpu"] + len(new)] = new
        done += 1
        log("replaced texture %d (%s)" % (i, os.path.basename(pkg.name(r))))
    open(out_gpu, "wb").write(bytes(gpu))
    return done


def _safe(s):
    return re.sub(r"[^A-Za-z0-9_.\-]+", "_", s)[-80:]


def extract(cpu_path, gpu_path, outdir, log=print):
    from PIL import Image
    pkg = Package(open(cpu_path, "rb").read(), open(gpu_path, "rb").read())
    os.makedirs(outdir, exist_ok=True)
    tdir, mdir = os.path.join(outdir, "textures"), os.path.join(outdir, "models")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(mdir, exist_ok=True)
    nt = nm = 0
    table = material_table(pkg)
    for r in pkg.of_type(TEXTURE):
        try:
            img = pkg.decode_texture(r)
            n = os.path.basename(pkg.name(r)).replace(".texture", "")
            Image.fromarray(img, "RGBA").save(os.path.join(tdir, _safe(os.path.splitext(n)[0]) + ".png"))
            nt += 1
        except Exception as e:
            log("texture %s: %s" % (pkg.name(r), e))
    for r in pkg.of_type(MODEL):
        try:
            m = pkg.model(r)
            if not m.prims:
                continue
            n = _safe(m.name.split("|")[-1].replace(".model", ""))
            write_obj(m, os.path.join(mdir, "%s.obj" % n), table=table)
            nm += 1
            log("model %s: %d primitives" % (n, len(m.prims)))
        except Exception as e:
            log("model %s: %s" % (pkg.name(r), e))
    return nt, nm
