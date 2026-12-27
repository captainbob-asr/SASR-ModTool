"""Force the highest LOD (the first, non-LOD mesh) of the LOD branches of a model by moving its switch distance to infinity."""
import struct

from . import animexport as A

FLT_MAX = 3.4028234663852886e+38


def lock_lod(buf, trees=None, log=print):
    """buf: .zif / .sif bytes.  trees: tree indices (None = every tree).  -> (new bytes, number of LOD branches changed)"""
    data = bytearray(buf)
    n = 0
    for name, F, e, base in A.forests(bytes(buf)):
        nt, tp = A._u32(F, 0, e), A._u32(F, 4, e)
        for ti in range(nt):
            if trees is not None and ti not in trees:
                continue
            t = A._u32(F, tp + 4 * ti, e)
            nb, bp = A._u32(F, t + 8, e), A._u32(F, t + 12, e)
            for bi in range(nb):
                bo = A._u32(F, bp + 4 * bi, e)
                if not struct.unpack_from(e + "4h", F, bo)[3] & 16:
                    continue
                cnt, arr = A._u32(F, bo + 0x14, e), A._u32(F, bo + 0x18, e)
                if cnt < 2:
                    continue
                th = struct.unpack_from(e + "f", F, arr)[0]
                if th >= FLT_MAX:
                    continue
                struct.pack_into(e + "f", data, base + arr, FLT_MAX)
                log("tree %d branch %s: LOD switch %.4g -> never (always the first LOD)" % (ti, A._cstr(F, A._u32(F, bo + 12, e)), th))
                n += 1
    return bytes(data), n
