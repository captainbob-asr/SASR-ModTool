"""Change the body colour of the PC Mii (the 'WiiMii' material): the diffuse colour is floats[index:index+3] of the material."""
import struct

from . import animexport as A
from . import sifpc


def set_colour(zif, zig, rgb, name="WiiMii", log=print, index=2):
    """-> (new zif bytes, number of float arrays changed).  rgb: three floats 0..1 (the original green is 0.2 0.7 0.3)."""
    m = sifpc.load(zif, zig)
    data = bytearray(zif)
    forests = A.forests(bytes(zif))
    done = set()
    for fi, fo in enumerate(m.forests):
        base = forests[fi][3]
        F = forests[fi][1]
        seen = set()
        for t in fo.trees:
            for b in t.branches:
                for me in b.meshes:
                    for p in me.primitives:
                        mt = p.material
                        if mt is None or mt.name != name or mt.offset in seen:
                            continue
                        seen.add(mt.offset)
                        nf, fp = struct.unpack_from("<2I", F, mt.offset + 0x0C)
                        if nf < index + 3 or (fi, fp) in done:
                            continue
                        done.add((fi, fp))
                        struct.pack_into("<3f", data, base + fp + 4 * index, *rgb)
    log("%d '%s' material colour(s) set to %s" % (len(done), name, tuple(rgb)))
    return bytes(data), len(done)
