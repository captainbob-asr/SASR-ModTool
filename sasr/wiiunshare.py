"""Give every primitive of a Wii .sif/.sig its own material record.

The game relocates the pointers of a material (slot table, name) once for every primitive that references it, so a material shared
by two primitives is relocated twice and its slot-table pointer ends up as garbage (the game then reads from an invalid address
while loading).  Retail files never share a material, a slot table or a slot record (texture records may be shared).
This copies the material record, its slot table and its slot records for every primitive after the first that uses it."""
import struct

from . import sifwii as W
from . import wiiwrite as WW


def _be(F, o):
    return struct.unpack_from(">I", F, o)[0]


def unshare(sif, sig, log=print):
    from . import sif as sifmod
    model = sifmod.load(bytes(sif), bytes(sig), platform="wii")
    total = 0
    for fidx in range(len(model.forests)):
        fo = model.forests[fidx]
        w = WW.Writer(bytes(sif), bytes(sig), data_offset=fo.data_offset)
        mfo = w.model.forests[fidx]
        used, todo, seen = set(), [], set()
        for t in mfo.trees:
            for br in t.branches:
                for me in br.meshes:
                    for p in me.primitives:
                        if p.offset in seen:
                            continue
                        seen.add(p.offset)
                        mp = _be(w.F, p.offset + 0xA0)
                        if not mp:
                            continue
                        if mp in used:
                            todo.append((p.offset, mp))
                        else:
                            used.add(mp)
        # a slot table / slot record shared with another material has to be private as well
        used_tab, used_slot = set(), set()
        for mp in used:
            used_tab.add(_be(w.F, mp + 148))
        for poff, mp in todo:
            n, tp = _be(w.F, mp + 144), _be(w.F, mp + 148)
            slots = []
            for i in range(n):
                so = _be(w.F, tp + 4 * i)
                slots.append(w.alloc_f(bytes(w.F[so:so + 0x14]), 0x20))
            ntab = w.alloc_f(b"".join(struct.pack(">I", s) for s in slots) or b"\0\0\0\0", 0x20)
            nmat = w.alloc_f(bytes(w.F[mp:mp + 0xA0]), 0x20)
            w.pf(">I", nmat + 148, ntab)
            w.pf(">I", poff + 0xA0, nmat)
        if todo:
            log("%s: %d primitive(s) shared a material with another one: each has its own copy now" % (fo.name, len(todo)))
            sif, sig = w.finish()
            total += len(todo)
            model = sifmod.load(bytes(sif), bytes(sig), platform="wii")
    return bytes(sif), bytes(sig), total
