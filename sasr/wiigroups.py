"""Give a Wii track forest its tree-group list.

Every retail Wii track's track.Forest lists "tree groups" in the third count/pointer pair of the forest header (+16 / +20; entries of 12 bytes:
group hash, tree count, pointer to the sorted list of the trees' name hashes).  Seaside Hill has [7db85a90: none, c62ea9f3: 23 trees, 4216392d: 1 tree].
A forest without any group (what the mobile conversion made) loads but nothing of it is drawn."""
import struct

from . import wiiwrite as WW

GROUP_SCENE = 0xC62EA9F3
GROUP_EMPTY = 0x7DB85A90


def _be(F, o):
    return struct.unpack_from(">I", F, o)[0]


def add_groups(sif, sig, forest="track.Forest", log=print):
    from . import sif as sifmod
    model = sifmod.load(bytes(sif), bytes(sig), platform="wii")
    for fidx, fo in enumerate(model.forests):
        if fo.name != forest:
            continue
        w = WW.Writer(bytes(sif), bytes(sig), data_offset=fo.data_offset)
        if _be(w.F, 16):
            log("%s: already has %d tree group(s)" % (forest, _be(w.F, 16)))
            return bytes(sif), bytes(sig), 0
        hashes = sorted(_be(w.F, t.offset + 4) for t in w.model.forests[fidx].trees)
        lst = w.alloc_f(b"".join(struct.pack(">I", h) for h in hashes) or b"\0\0\0\0", 0x10)
        ent = struct.pack(">III", GROUP_EMPTY, 0, lst) + struct.pack(">III", GROUP_SCENE, len(hashes), lst)
        eoff = w.alloc_f(ent, 0x10)
        w.pf(">I", 16, 2)
        w.pf(">I", 20, eoff)
        log("%s: %d tree(s) put in a scene group" % (forest, len(hashes)))
        sif, sig = w.finish()
        return bytes(sif), bytes(sig), len(hashes)
    return bytes(sif), bytes(sig), 0
