"""Memory-only mod loader for the Wii version, for Dolphin: a Riivolution patch.

Nothing in the ISO / WBFS is changed.  Dolphin applies the patch while the game starts:
  * <folder>/<file>  : the game's disc reads are answered from files in your mod folder (the disc image stays as it is)
  * <memory>         : bytes are written into the Wii's RAM before the game runs (Gecko-style code patches, data tweaks)

Layout produced (copy the contents of the output folder into  <Dolphin User>/Load/Riivolution/):
    riivolution/<name>.xml
    <name>/...            your files, with the same paths they have on the disc
Start the game with: right click -> "Start with Riivolution Patches...".
"""
import os
import re
import shutil
from xml.sax.saxutils import quoteattr


class RiivError(Exception):
    pass


def parse_memory(path):
    """Lines:  ADDRESS = HEXBYTES   [original HEXBYTES]   [# comment]   e.g.  8000A1B4 = 38600001   or   80123450 = 41820010 original 40820010"""
    res = []
    for n, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
        line = line.split("#")[0].split(";")[0].strip()
        if not line:
            continue
        m = re.match(r"^(?:0x)?([0-9A-Fa-f]{8})\s*[=:\s]\s*((?:[0-9A-Fa-f]{2}\s*)+?)(?:\s+original\s+((?:[0-9A-Fa-f]{2}\s*)+))?$", line)
        if not m:
            raise RiivError("%s line %d: expected  ADDRESS = HEXBYTES [original HEXBYTES]" % (os.path.basename(path), n))
        val = re.sub(r"\s+", "", m.group(2)).upper()
        org = re.sub(r"\s+", "", m.group(3)).upper() if m.group(3) else None
        if len(val) % 2 or (org and len(org) != len(val)):
            raise RiivError("%s line %d: value and original must be whole bytes of the same length" % (os.path.basename(path), n))
        res.append((int(m.group(1), 16), val, org))
    return res


def build(modfolder, outdir, name="SASR_Mod", game=None, memory=None, copy=True, per_file=False, log=print):
    """modfolder mirrors the disc: modfolder/<path on the disc>.  Returns the XML path."""
    if not re.match(r"^[A-Za-z0-9_.-]+$", name):
        raise RiivError("the name may only contain letters, digits, _ . -")
    files = []
    if modfolder:
        for root, _d, fs in os.walk(modfolder):
            for f in fs:
                full = os.path.join(root, f)
                files.append(os.path.relpath(full, modfolder).replace(os.sep, "/"))
        files.sort()
    mem = parse_memory(memory) if memory else []
    if not files and not mem:
        raise RiivError("nothing to do: no files in the mod folder and no memory patches")
    xdir = os.path.join(outdir, "riivolution")
    os.makedirs(xdir, exist_ok=True)
    if copy and files:
        dest = os.path.join(outdir, name)
        for rel in files:
            t = os.path.join(dest, *rel.split("/"))
            os.makedirs(os.path.dirname(t), exist_ok=True)
            shutil.copyfile(os.path.join(modfolder, *rel.split("/")), t)
    L = ['<wiidisc version="1" root="/%s">' % name]
    L.append("  <id%s/>" % (" game=%s" % quoteattr(game) if game else ""))
    L.append("  <options>")
    L.append('    <section name=%s>' % quoteattr(name))
    L.append('      <option name="Enable" default="1">')
    L.append('        <choice name="Enabled"><patch id=%s/></choice>' % quoteattr(name))
    L.append("      </option>")
    L.append("    </section>")
    L.append("  </options>")
    L.append('  <patch id=%s root="/%s">' % (quoteattr(name), name))
    if files:
        if per_file:
            for rel in files:
                L.append('    <file disc=%s external=%s resize="true"/>' % (quoteattr("/" + rel), quoteattr("/" + rel)))
        else:
            L.append('    <folder disc="/" external="/" recursive="true" resize="true"/>')
    for addr, val, org in mem:
        L.append('    <memory offset="0x%08X" value="%s"%s/>' % (addr, val, (' original="%s"' % org) if org else ""))
    L.append("  </patch>")
    L.append("</wiidisc>")
    xml = os.path.join(xdir, name + ".xml")
    with open(xml, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")
    log("%d file(s), %d memory patch(es) -> %s" % (len(files), len(mem), xml))
    return xml
