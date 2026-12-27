"""Full Wii -> PC model conversion: geometry (wii2pc) + skeleton + animation clips.

wii2pc only moves the Wii geometry into a PC donor.  The full conversion also
  * copies the skeleton (rest pose translation / rotation / scale and the parent / child / sibling / flags of every branch) from
    the Wii trees into the PC trees (trees with the same number of branches),
  * re-encodes the animation clips of the Wii trees (version 9, 8-bit keys, extra scalar nodes) as PC clips (version 6, 16-bit
    keys, no extra nodes) and points the PC clip table at them.  A clip is written over the old one when it fits, else it is
    appended to the forest.  Clips that are empty placeholders on the Wii side keep the PC clip.  Clips that only exist on the
    Wii side are added to the clip table.
The Wii keys are decoded exactly (offset + raw / 255 * range) and quantised again to 16 bit, so nothing is lost on top of the
Wii's own 8-bit precision.
"""
import struct

import numpy as np

from . import animexport as A
from . import sifpcimport as PI
from . import wii2pc as W2P


def _hdr_u32(F, o):
    return struct.unpack_from("<I", F, o)[0]


def encode_clip_pc(c, nbones, start, extra=0):
    """Decoded clip dict -> bytes of a PC (version 6) clip that will be stored at forest offset `start` (16-aligned)."""
    nodes = nbones + extra
    nw = (nodes + 7) // 8
    nib = [0] * (nw * 8)
    tab = []
    groups = []
    for ni in range(nbones):
        chs = c["channels"].get(ni, {})
        for bit, key in ((1, "T"), (2, "R"), (4, "S")):
            cv = chs.get(key)
            if cv is None:
                continue
            nib[ni] |= bit
            times = list(cv["times"][1:])
            tab += [cv["x"], len(times)] + times
            groups.append((key, cv))
        if "E" in chs:
            nib[ni] |= 8
            tab += [chs.get("Ex", 0), len(chs["E"])] + list(chs["E"])
    for ni in range(nbones, nbones + extra):                     # extra scalar nodes (kept only where the PC clip had them)
        cv = c["channels"].get(ni, {}).get("X")
        if cv is None:
            continue
        nib[ni] |= cv["bit"]
        times = list(cv["times"][1:])
        tab += [cv["x"], len(times)] + times
        groups.append(("X", cv))
    words = [sum(nib[8 * w + k] << (4 * k) for k in range(8)) for w in range(nw)]
    head = struct.pack("<6I", 6, c["duration"], nbones, 0, extra, 0) + struct.pack("<%dI" % nw, *words)
    tabb = struct.pack("<%dH" % len(tab), *tab)
    pre = len(head) + len(tabb)
    dp = (start + pre + 15) & ~15
    head = struct.pack("<6I", 6, c["duration"], nbones, 0, extra, dp) + head[24:]
    out = bytearray(head + tabb)
    out.extend(b"\0" * (dp - start - len(out)))
    for key, cv in groups:
        n = len(cv["m0"])
        vals = A._interleave(cv["p"], cv["m0"], cv["m1"])
        lo, hi = float(vals.min()), float(vals.max())
        off = np.float32(lo)
        rng = np.float32(max(hi - lo, 1e-9))
        raw = np.clip(np.rint((vals - float(off)) / float(rng) * 65535.0), 0, 65535).astype(np.uint16).reshape(-1)
        if len(raw) % 2:
            raw = np.append(raw, np.uint16(0))
        out += struct.pack("<2f", float(off), float(rng)) + raw.astype("<u2").tobytes()
    return bytes(out)


def _clip_len(F, off, nbones):
    try:
        h = struct.unpack_from("<6I", F, off)
        if h[0] == 1:
            return 24
        return A.decode_clip(bytes(F), "<", off, nbones)["end"] - off
    except Exception:
        return 0


def _copy_skeleton(pc_F, pt_off, wii_F, wt_off, log):
    """Copy the rest pose and hierarchy of the Wii tree at wt_off into the PC tree at pt_off.  -> number of values changed."""
    nb = A._u32(wii_F, wt_off + 8, ">")
    if nb != A._u32(pc_F, pt_off + 8, "<"):
        return None
    changed = 0
    bp_w, bp_p = A._u32(wii_F, wt_off + 12, ">"), A._u32(pc_F, pt_off + 12, "<")
    for o in (0x10, 0x14, 0x18):
        wa = np.frombuffer(bytes(wii_F[A._u32(wii_F, wt_off + o, ">"):][:16 * nb]), ">f4")
        po = A._u32(pc_F, pt_off + o, "<")
        pa = np.frombuffer(bytes(pc_F[po:po + 16 * nb]), "<f4")
        if not np.array_equal(wa, pa):
            changed += int((wa != pa).sum())
            pc_F[po:po + 16 * nb] = wa.astype("<f4").tobytes()
    for i in range(nb):
        wo = A._u32(wii_F, bp_w + 4 * i, ">")
        po = A._u32(pc_F, bp_p + 4 * i, "<")
        wv = struct.unpack_from(">4h", wii_F, wo)
        pv = struct.unpack_from("<4h", pc_F, po)
        if wv != pv:
            changed += 1
            struct.pack_into("<4h", pc_F, po, *wv)
    return changed


def _convert_trees(pc, wii_sif, log, anims="wii", skeleton=True):
    wbuf = bytes(wii_sif)
    wf = A.forests(wbuf)
    notes = []
    stats = dict(clips=0, kept=0, added=0, inplace=0, appended=0, skel=0)
    for fi in range(min(pc.nf, len(wf))):
        wname, WF, we, _wo = wf[fi]
        PF = pc.F[fi]
        wt = dict(A.trees_with_clips(WF, we))
        ntw, tpw = A._u32(WF, 0, we), A._u32(WF, 4, we)
        ntp, tpp = A._u32(PF, 0, "<"), A._u32(PF, 4, "<")
        for ti in range(min(ntw, ntp)):
            wto = A._u32(WF, tpw + 4 * ti, we)
            pto = A._u32(PF, tpp + 4 * ti, "<")
            if skeleton:
                r = _copy_skeleton(PF, pto, WF, wto, log)
                if r is None:
                    notes.append("tree %d: %d Wii branches, %d PC branches - skeleton left as in the PC donor" % (
                        ti, A._u32(WF, wto + 8, we), A._u32(PF, pto + 8, "<")))
                    continue
                stats["skel"] += r
                if r:
                    notes.append("tree %d: skeleton updated (%d values)" % (ti, r))
            if ti not in wt:
                continue
            nb = A._u32(WF, wto + 8, we)
            wtab = A.clip_table(WF, we, wto)
            cnt, tp = A._u32(PF, pto + 0x4C, "<"), A._u32(PF, pto + 0x50, "<")
            pnames = [A._cstr(PF, A._u32(PF, tp + 12 * k + 4, "<")) for k in range(cnt)]
            used = set()
            plans = []
            for k, (name, off) in enumerate(wtab):
                try:
                    c = A.decode_clip(WF, we, off, nb)
                except (A.AnimError, struct.error, ValueError) as ex:
                    notes.append("tree %d clip %s: not converted (%s)" % (ti, name, ex))
                    continue
                c["name"] = name
                plans.append((k, name, c))
            # match to PC clips: same name, in order
            newtab = [list(struct.unpack_from("<3I", PF, tp + 12 * k)) for k in range(cnt)]
            add = []
            for k, name, c in plans:
                m = [j for j in range(cnt) if pnames[j] == name and j not in used]
                if m:
                    j = m[0]
                    used.add(j)
                    if c["placeholder"]:
                        stats["kept"] += 1
                        continue
                    old = newtab[j][0]
                    oh = struct.unpack_from("<I", PF, old)[0]
                    if anims == "missing" and oh != 1:
                        stats["kept"] += 1
                        continue
                    oldlen = _clip_len(PF, old, nb) if oh != 1 else 24
                    ex = struct.unpack_from("<6I", PF, old)[4] if oh != 1 else 0
                    data = encode_clip_pc(c, nb, old, ex)         # over the old clip when it fits
                    if len(data) <= oldlen:
                        PF[old:old + len(data)] = data
                        stats["inplace"] += 1
                    else:
                        start = (len(PF) + 15) & ~15
                        data = encode_clip_pc(c, nb, start, ex)
                        newtab[j][0] = pc.alloc_f(fi, data)
                        stats["appended"] += 1
                    stats["clips"] += 1
                elif not c["placeholder"]:
                    start = (len(PF) + 15) & ~15
                    data = encode_clip_pc(c, nb, start)
                    ptr = pc.alloc_f(fi, data)
                    nm = pc.alloc_f(fi, name.encode("latin1") + b"\0", align=4)
                    h = A._u32(WF, A._u32(WF, wto + 0x50, we) + 12 * k + 8, we)
                    add.append([ptr, nm, h])
                    stats["added"] += 1
                    stats["clips"] += 1
            for j, (p, nmp, h) in enumerate(newtab):
                struct.pack_into("<3I", PF, tp + 12 * j, p, nmp, h)
            if add:
                tab = b"".join(struct.pack("<3I", *r) for r in newtab + add)
                ntp_off = pc.alloc_f(fi, tab)
                struct.pack_into("<I", PF, pto + 0x4C, cnt + len(add))
                struct.pack_into("<I", PF, pto + 0x50, ntp_off)
    return stats, notes


def convert(pc_zif, pc_zig, wii_sif, wii_sig, log=print, anims="wii", skeleton=True):
    """-> (zif, zig, report).  anims: 'wii' replace every clip by the Wii clip, 'missing' only fill clips the PC donor lacks."""
    pc, report = W2P.convert_into(pc_zif, pc_zig, wii_sif, wii_sig, log=log)
    stats, notes = _convert_trees(pc, wii_sif, log, anims=anims, skeleton=skeleton)
    report += notes
    report.append("animations: %(clips)d clip(s) converted (%(inplace)d in place, %(appended)d appended, %(added)d new), "
                  "%(kept)d kept from the donor; skeleton values changed: %(skel)d" % stats)
    z, g = pc.finish()
    return z, g, report
