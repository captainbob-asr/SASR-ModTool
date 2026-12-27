"""Extract a track's lighting (the light rig in vehiclelights.Forest) from a Wii .sif or a PC .zif.

A light record is: a type row (3 = directional "sun", 4 = ambient; remaining words 0), a row (0,0,0,1.0), a row, and then the
parameter row [intensity, red, green, blue].  The nodes the lights hang from store position / rotation (quaternion x,y,z,w) / scale
rows; a unit quaternion that is not the identity is the directional light's rotation.  The light names sit at the end of the forest.
"""
import json
import math
import struct

from . import sifcopyforest as WC
from . import x360track as XT


def _forest(buf, name, pc):
    buf = bytes(buf)
    if pc:
        for tag, _s2, data in XT._pc_chunks(buf):
            if tag == b"FORE":
                for e in XT._pc_forests(data):
                    if e["name"] == name:
                        return data[e["doff"]:e["end"]]
        return None
    ch = WC._chain(buf)
    fo = next((c for c in ch if c[0] == b"FORE"), None)
    if fo is None:
        return None
    D = buf[fo[1] + 16:fo[1] + fo[2]]
    for e in WC._forests(D):
        if e["name"] == name:
            return D[e["doff"]:e["end"]]
    return None


def _rotate(q, v):
    x, y, z, w = q
    vx, vy, vz = v
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))


def extract(buf, pc=False, name="vehiclelights.Forest"):
    d = _forest(buf, name, pc)
    if d is None:
        raise ValueError("no %s in this file" % name)
    e = "<" if pc else ">"
    U = lambda o: struct.unpack_from(e + "I", d, o)[0]
    F = lambda o: struct.unpack_from(e + "f", d, o)[0]
    one = lambda x: x in (0x3f800000, 0x3f7fffff)
    lights = []
    for q in range(0, len(d) - 64, 16):
        if U(q) in (3, 4) and not (U(q + 4) or U(q + 8) or U(q + 12)) and one(U(q + 28)) and not (U(q + 16) or U(q + 20) or U(q + 24)):
            p = [F(q + 48 + 4 * i) for i in range(4)]
            if 0 <= p[0] < 100 and all(-0.01 <= c <= 1.01 for c in p[1:]):
                lights.append(dict(offset=q, type={3: "directional", 4: "ambient"}[U(q)], intensity=round(p[0], 4),
                                   color=[round(c, 4) for c in p[1:]], color255=[int(round(min(1, max(0, c)) * 255)) for c in p[1:]]))
    quats = []
    for q in range(0x80, len(d) - 16, 16):
        v = struct.unpack_from(e + "4f", d, q)
        n = sum(x * x for x in v)
        if all(abs(x) < 1.0001 for x in v) and abs(n - 1) < 0.003 and sum(abs(x) > 1e-4 for x in v[:3]) >= 1:
            quats.append((q, v))
    import re
    names = [m.decode() for m in re.findall(rb"(?<![A-Za-z0-9_])[A-Za-z][A-Za-z0-9_]{2,}(?=\0)", d[max(0, len(d) - 160):])]
    names = [re.sub(r"^.(?=ambient)", "", n) for n in names]
    names = [n for n in names if n.lower() not in ("vehiclelights",)]
    for L in lights:
        pick = next((n for n in names if ("ambient" in n.lower()) == (L["type"] == "ambient")), None)
        if pick is None and names:
            pick = names[0]
        if pick in names:
            names.remove(pick)
        L["name"] = pick or L["type"]
    for q, v in quats:
        for L in lights:
            if L["type"] == "directional" and "rotation" not in L:
                L["rotation_xyzw"] = [round(x, 5) for x in v]
                L["rotation_offset"] = q
                for ax, nm in (((0, 0, 1), "forward_z"), ((0, -1, 0), "down_y")):
                    L[nm] = [round(x, 4) for x in _rotate(v, ax)]
                L["rotation"] = 1
    for L in lights:
        L.pop("rotation", None)
    return dict(forest=name, platform="PC" if pc else "Wii", size=len(d), lights=lights, node_names=[])


def run(path, out=None, log=print):
    pc = path.lower().endswith(".zif")
    r = extract(open(path, "rb").read(), pc)
    txt = json.dumps(r, indent=1)
    if out:
        open(out, "w").write(txt)
    for L in r["lights"]:
        log("%-16s %-11s intensity %.3f  colour %s  %s" % (L["name"], L["type"], L["intensity"], L["color255"],
                                                          ("rotation xyzw %s" % L["rotation_xyzw"]) if "rotation_xyzw" in L else ""))
    return r


def materials_csv(sif_path, sig_path, out_csv, pc=False):
    """Every material of the model/track with its shading flags, float parameters and texture list (CSV)."""
    import csv
    from . import sif as sifmod
    m = sifmod.load(open(sif_path, "rb").read(), open(sig_path, "rb").read(), platform="pc" if pc else "wii")
    seen = {}
    for fi, fo in enumerate(m.forests):
        for t in fo.trees:
            for br in t.branches:
                for me in br.meshes:
                    for p in me.primitives:
                        if p.material and p.material.offset not in seen:
                            seen[p.material.offset] = (fi, p.material)
    with open(out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["forest", "offset", "name", "flags", "floats", "textures (sampler word:name)"])
        for off, (fi, mt) in sorted(seen.items()):
            w.writerow([fi, "0x%x" % off, mt.name, "0x%x" % mt.flags, " ".join("%.3g" % x for x in (mt.floats or [])),
                        "; ".join("%x:%s" % (fl, t.name) for fl, t in mt.textures)])
    return len(seen)
