"""Put the strings of one PC .stz into another PC .stz of the same screen (matched by string hash).

Everything else (blocks, fonts, atlases, sprites, object hashes) stays exactly as in the base file, so a
screen of the retail game can show the text of a prototype without carrying the prototype's own font tables,
sprite sheets and object hashes (a converted prototype tutorial .stz crashed the retail PC exe while the
engine relocated its object tables).  A string is only replaced when every letter exists in each font the
base file's text objects use for it."""
import struct
from . import pcstz, biotemplate
from .stzanim import AnimStz


def strings_into(base_path, src_path, out_path, log=print):
    base = pcstz.PcStz.parse_container(open(base_path, "rb").read())
    src = pcstz.PcStz.parse_container(open(src_path, "rb").read())
    smap = {}
    for e, tb in src.text_blocks():
        for h, s in zip(tb.hashes, tb.strings):
            smap[h] = s
    fonts = biotemplate._font_records(base.block(b"FONT")[3])
    have = {fo["hash"]: {g[1] for g in fo["glyphs"]} for fo in fonts}
    users = {}
    for nd in AnimStz.open_bytes(base.build()).nodes.values():
        if nd.tag == b"TEXT":
            users.setdefault(nd.words[1], set()).add(nd.words[0])
    n = same = kept = 0
    for e, tb in base.text_blocks():
        for i, h in enumerate(tb.hashes):
            s = smap.get(h)
            if s is None or s.strip() in ("", "Empty"):
                kept += 1
                continue
            if not all(ord(c) in have.get(fh, ()) for fh in users.get(h, ()) for c in s if c not in "\n\r\xa0 "):
                log("  kept retail text for %08X (missing letters)" % h)
                kept += 1
                continue
            if s == tb.strings[i]:
                same += 1
            else:
                tb.strings[i] = s
                n += 1
        tb.rebuild()
        base.commit_text(e, tb)
    open(out_path, "wb").write(base.build())
    log("strings replaced: %d, identical: %d, kept from the base file: %d" % (n, same, kept))
    return n
