"""Sonic & All-Stars Racing Transformed (PS3) .cpu.sp3 / .gpu.sp3 pairs.

The .cpu file is a stream of big-endian records:  tag, version(0x22), size, ...  followed (for most assets) by a
0x0EB411B1 relocation record.  The .gpu file holds the raw GPU data (texture pixels, vertex/index buffers).
Texture records (tag 0x0C82D1D6, name 'assets/....texture') are laid out in the .gpu file one after the other,
each starting where the previous one ended (record field 4 = allocated size).
"""
import os
import struct

import numpy as np
from PIL import Image

from . import x360

TAG_TEXTURE = 0x0C82D1D6
TAG_RELOC = 0x0EB411B1
TAGS = {
    0x0C82D1D6: "texture", 0x0E9B7A77: "shader", 0x0A8F3129: "animation", 0x09830022: "anim_stream",
    0x0B692BDD: "animator", 0x0109C979: "material", 0x0941231B: "entity", 0x031912CA: "model",
    0x07E3F80A: "skeleton", 0x095ED9FA: "camera", 0x0B85A11: "mesh_data", 0x0E905CF4: "cbdesc",
    TAG_RELOC: "reloc",
}


class Sp3Error(Exception):
    pass


def records(cpu):
    """Return [(offset, tag, size)] covering the whole .cpu file."""
    out, o = [], 0
    while o + 12 <= len(cpu):
        tag, ver, size = struct.unpack(">3I", cpu[o:o + 12])
        if size < 16 or o + size > len(cpu):
            raise Sp3Error("bad record at 0x%x" % o)
        out.append((o, tag, size))
        o += size
    return out


def _name(cpu, o, size):
    i = cpu.find(b"assets/", o, o + size)
    if i < 0:
        return ""
    return cpu[i:o + size].split(b"\0")[0].decode("latin-1")


def textures(cpu):
    """List texture descriptors; each has the gpu offset assigned sequentially."""
    res, gpu_off = [], 0
    for o, tag, size in records(cpu):
        if tag != TAG_TEXTURE:
            continue
        alloc, dsize = struct.unpack(">II", cpu[o + 0x10:o + 0x18])
        fmt, mips, dim, cube = cpu[o + 0x5C:o + 0x60]
        w, h = struct.unpack(">HH", cpu[o + 0x64:o + 0x68])
        res.append(dict(record=o, name=_name(cpu, o, size), fmt=fmt, mips=mips, cube=cube, width=w, height=h,
                        alloc=alloc, size=dsize, offset=gpu_off))
        gpu_off += alloc
    return res


def _morton(w, h):
    """Linear index -> swizzled index tables (RSX swizzle: bits of x and y interleaved, x in the low bit)."""
    lw, lh = w.bit_length() - 1, h.bit_length() - 1
    idx = np.zeros((h, w), np.int64)
    ys, xs = np.mgrid[0:h, 0:w]
    out = np.zeros((h, w), np.int64)
    bit = 0
    for i in range(max(lw, lh)):
        if i < lw:
            out |= ((xs >> i) & 1) << bit
            bit += 1
        if i < lh:
            out |= ((ys >> i) & 1) << bit
            bit += 1
    return out


def _decode_level(data, fmt, w, h):
    base = fmt & 0x9F
    linear = bool(fmt & 0x20)
    if base in (0x86, 0x87, 0x88):
        kind = {0x86: x360.FMT_DXT1, 0x87: x360.FMT_DXT3, 0x88: x360.FMT_DXT5}[base]
        bpb = 8 if base == 0x86 else 16
        bw, bh = max(1, w // 4), max(1, h // 4)
        blocks = np.frombuffer(data[:bw * bh * bpb], np.uint8).reshape(bh, bw, bpb)
        return x360.decode_dxt(blocks, kind)[:h, :w]
    if base == 0x85:        # A8R8G8B8
        px = np.frombuffer(data[:w * h * 4], np.uint8).reshape(-1, 4)
        if not linear:
            px = px[_morton(w, h).reshape(-1)]
        return np.ascontiguousarray(px.reshape(h, w, 4)[:, :, [1, 2, 3, 0]])
    raise Sp3Error("texture format 0x%02x is not supported yet" % fmt)


def face_size(t):
    base = t["fmt"] & 0x9F
    tot = 0
    for l in range(t["mips"]):
        w, h = max(1, t["width"] >> l), max(1, t["height"] >> l)
        if base in (0x86, 0x87, 0x88):
            tot += max(1, w // 4) * max(1, h // 4) * (8 if base == 0x86 else 16)
        else:
            tot += w * h * 4
    return tot


def extract_textures(cpu, gpu, outdir, log=None):
    os.makedirs(outdir, exist_ok=True)
    lines, n = ["# index format size mips cube gpu_offset name"], 0
    for i, t in enumerate(textures(cpu)):
        lines.append("%02d 0x%02x %dx%d %d %d 0x%x %s" % (i, t["fmt"], t["width"], t["height"], t["mips"], t["cube"], t["offset"], t["name"]))
        base = os.path.basename(t["name"]).replace(".texture", "")
        try:
            if t["cube"]:
                fs = t["alloc"] // 6 if t["alloc"] % 6 == 0 else face_size(t)
                for f in range(6):
                    img = _decode_level(gpu[t["offset"] + f * fs:], t["fmt"], t["width"], t["height"])
                    Image.fromarray(img, "RGBA").save(os.path.join(outdir, "%02d_%s_face%d.png" % (i, base, f)))
            else:
                img = _decode_level(gpu[t["offset"]:], t["fmt"], t["width"], t["height"])
                Image.fromarray(img, "RGBA").save(os.path.join(outdir, "%02d_%s.png" % (i, base)))
            n += 1
        except Sp3Error as e:
            if log:
                log("skipped %s: %s" % (base, e))
    with open(os.path.join(outdir, "manifest.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return n


def info(cpu):
    import collections
    c = collections.Counter(TAGS.get(t, "0x%08x" % t) for _, t, _ in records(cpu))
    return "\n".join("%-12s %d" % kv for kv in c.most_common())


def inventory(cpu):
    """One line per asset record: offset, type, size, name."""
    lines = ["# cpu_offset  type  size  gpu_alloc  name"]
    for o, tag, size in records(cpu):
        if tag == TAG_RELOC:
            continue
        alloc = struct.unpack(">I", cpu[o + 0x10:o + 0x14])[0]
        lines.append("0x%06x  %-11s 0x%06x  0x%06x  %s" % (o, TAGS.get(tag, "0x%08x" % tag), size, alloc, _name(cpu, o, size)))
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ models (preliminary)
def _float_runs(rec, min_pts=30, limit=30.0):
    f = np.frombuffer(rec[:len(rec) // 4 * 4], ">f4")
    ok = (np.abs(f) < limit) & ((np.abs(f) > 1e-4) | (f == 0)) & np.isfinite(f)
    runs, st = [], None
    for i, v in enumerate(ok):
        if v and st is None:
            st = i
        elif not v and st is not None:
            if (i - st) // 3 >= min_pts:
                runs.append((st * 4, (i - st) // 3))
            st = None
    return runs


def model_parts(cpu):
    """Preliminary: for each model record return its (record offset, name, [(offset_in_record, n_points)])
    where the point runs are float3 arrays found in the CPU data.  The triangle indices of these meshes are
    stored in a compressed bit stream (PS3 EDGE-style) that is not decoded yet, so only vertex positions are
    available."""
    out = []
    for o, tag, size in records(cpu):
        if tag == 0x031912CA:
            rec = cpu[o:o + size]
            out.append((o, _name(cpu, o, size), rec, _float_runs(rec)))
    return out


def export_points(cpu, outdir):
    os.makedirs(outdir, exist_ok=True)
    n = 0
    for o, name, rec, runs in model_parts(cpu):
        base = name.split("|")[-1].replace(".model", "").replace("/", "_") or "model_%x" % o
        for k, (off, cnt) in enumerate(runs):
            pts = np.frombuffer(rec[off:off + cnt * 12], ">f4").reshape(-1, 3)
            fn = os.path.join(outdir, "%s_run%02d_%d_pts.ply" % (base, k, cnt))
            with open(fn, "w") as f:
                f.write("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\nend_header\n" % len(pts))
                for p in pts:
                    f.write("%.6f %.6f %.6f\n" % tuple(p))
            n += 1
    return n


# ====================================================================== re-importing textures
def _mip_sizes(t):
    """[(w, h, byte size)] of every mip level of one face."""
    base = t["fmt"] & 0x9F
    out = []
    for l in range(max(1, t["mips"])):
        w, h = max(1, t["width"] >> l), max(1, t["height"] >> l)
        if base in (0x86, 0x87, 0x88):
            out.append((w, h, max(1, w // 4) * max(1, h // 4) * (8 if base == 0x86 else 16)))
        else:
            out.append((w, h, w * h * 4))
    return out


def _encode_level(rgba, fmt):
    from . import ps3stz
    base = fmt & 0x9F
    h, w = rgba.shape[:2]
    if base in (0x86, 0x87, 0x88):
        ph, pw = max(4, (h + 3) // 4 * 4), max(4, (w + 3) // 4 * 4)
        if (ph, pw) != (h, w):
            rgba = np.pad(rgba, ((0, ph - h), (0, pw - w), (0, 0)), mode="edge")
        return ps3stz.encode_dxt(np.ascontiguousarray(rgba), base)
    if base == 0x85:
        px = np.ascontiguousarray(rgba[:, :, [3, 0, 1, 2]]).reshape(-1, 4)
        if not (fmt & 0x20):
            if w & (w - 1) or h & (h - 1):
                raise Sp3Error("swizzled texture needs power-of-two size")
            px = px[np.argsort(_morton(w, h).reshape(-1))]
        return px.tobytes()
    raise Sp3Error("texture format 0x%02x is not supported" % fmt)


def _encode_face(img, t):
    """Encode one face including its mip chain (box-filtered)."""
    sizes = _mip_sizes(t)
    out = bytearray()
    for l, (w, h, n) in enumerate(sizes):
        if l == 0:
            lv = img
        else:
            lv = np.array(Image.fromarray(img, "RGBA").resize((w, h), Image.BOX))
        data = _encode_level(lv, t["fmt"])
        if len(data) != n:
            raise Sp3Error("internal size mismatch on mip %d" % l)
        out += data
    return bytes(out)


def import_textures(cpu, gpu, folder, log=None):
    """Replace textures in the .gpu data from PNGs written by extract_textures (same sizes; mip chains are rebuilt).

    Returns (new gpu bytes, number of textures replaced).  Offsets and sizes never change, so the .cpu file stays as it is.
    """
    import re
    if os.path.isdir(os.path.join(folder, "textures")):
        folder = os.path.join(folder, "textures")
    texs = textures(cpu)
    new = bytearray(gpu)
    faces = {}
    for name in sorted(os.listdir(folder)):
        m = re.match(r"^(\d+)_.*?(?:_face(\d))?\.png$", name, re.I)
        if m:
            faces.setdefault(int(m.group(1)), {})[int(m.group(2) or 0)] = name
    done = 0
    for i, fl in faces.items():
        if i >= len(texs):
            if log:
                log("no texture %d" % i)
            continue
        t = texs[i]
        fs = t["alloc"] // 6 if t["cube"] and t["alloc"] % 6 == 0 else face_size(t)
        changed = False
        for f, name in fl.items():
            if f >= (6 if t["cube"] else 1):
                continue
            img = np.array(Image.open(os.path.join(folder, name)).convert("RGBA"))
            if img.shape[:2] != (t["height"], t["width"]):
                raise Sp3Error("%s must stay %dx%d (got %dx%d)" % (name, t["width"], t["height"], img.shape[1], img.shape[0]))
            o = t["offset"] + f * fs
            if np.array_equal(img, _decode_level(gpu[o:], t["fmt"], t["width"], t["height"])):
                continue
            data = _encode_face(img, t)
            if len(data) > fs and t["cube"]:
                raise Sp3Error("%s: encoded face larger than its slot" % name)
            new[o:o + len(data)] = data
            changed = True
            if log:
                log("replaced %s" % name)
        done += changed
    return bytes(new), done
