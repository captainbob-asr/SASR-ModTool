"""Command line interface:  python -m sasr <command> ..."""
import argparse
import os
import struct
import sys

from . import stz, was, wavio, ops, msa, sp3, sif


def _read(path):
    with open(path, "rb") as f:
        return f.read()


def _is_pc(path):
    from . import pcstz
    return pcstz.is_pc(_read(path))


def _pc_stz(a):
    from . import pcstz
    f = pcstz.PcStz.parse(_read(a.file))
    if a.cmd == "stz-info":
        for ln in pcstz.info_lines(f):
            print(ln)
        for i, b in enumerate(f.blocks):
            print("block %d: %s  %d bytes  reloc=%s" % (i, b[0].decode("latin-1"), b[1], "yes" if b[4] else "no"))
        for _, tb in f.text_blocks():
            print("  %d strings" % tb.count)
    elif a.cmd == "stz-extract":
        na, ns = pcstz.extract(f, a.outdir, log=print)
        print("PC/iOS .stz: extracted %d atlases (textures/texNNN.png, keep the size) and %d sprites to %s" % (na, ns, a.outdir))
    else:
        if a.textures:
            print("replaced %d textures" % pcstz.import_textures(f, a.textures, log=print))
        if a.strings:
            print("changed %d strings" % pcstz.import_strings(f, a.strings))
        with open(a.out, "wb") as fh:
            fh.write(f.build())
        print("wrote", a.out)
    return 0


def _write_xml(abc, data, xml_in, xml_out):
    txt, ch = abc.make_xml(data, abc.read_xml_text(xml_in))
    with open(xml_out, "w", encoding="utf-8", newline="") as fh:
        fh.write(txt)
    for i, n, o, nw in ch:
        print("  #%d %s: offset %d -> %d, length %d -> %d" % (i, n, o[0], nw[0], o[1], nw[1]))
    print("wrote %s (%d sounds changed)" % (xml_out, len(ch)))

def main(argv=None):
    ap = argparse.ArgumentParser(prog="sasr", description="Sonic & SEGA All-Stars Racing (Wii) .stz / .was tool")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stz-info", help="list the contents of an .stz")
    p.add_argument("file")
    p = sub.add_parser("stz-extract", help="extract textures (PNG), strings and raw blocks")
    p.add_argument("file")
    p.add_argument("outdir")
    p = sub.add_parser("stz-import", help="write a modified .stz from edited PNGs and/or strings.txt")
    p.add_argument("file")
    p.add_argument("out")
    p.add_argument("--textures", help="folder of PNGs (as written by stz-extract)")
    p.add_argument("--strings", help="strings.txt (as written by stz-extract)")
    p = sub.add_parser("stz360-extract", help="extract atlases + sprites from an Xbox 360 .stz")
    p.add_argument("file")
    p.add_argument("outdir")
    p = sub.add_parser("anim-export", help="export skeleton + animation clips of a .zif/.sif model (PC, Xbox 360, PS3, Wii) as glTF + JSON")
    p.add_argument("model", help=".zif / .sif file (the .zig/.sig is not needed)")
    p.add_argument("outdir")
    p.add_argument("--fps", type=float, default=30.0, help="frames per second used for the glTF time axis (default 30)")
    p.add_argument("--no-json", action="store_true", help="skip the raw .json dump")
    p.add_argument("--split", action="store_true", help="write the rig (skeleton only) and every animation clip as separate .gltf files")
    p = sub.add_parser("anim-import", help="write edited animation keys (.json or .gltf from anim-export) back into a copy of a .zif/.sif")
    p.add_argument("model", help="original .zif / .sif")
    p.add_argument("edits", help="edited .json, .gltf or .glb (anim-export, or exported from Blender)")
    p.add_argument("out", help="output .zif / .sif")
    p.add_argument("--tree", type=int, help="tree number (read from the file name / .json when omitted)")
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--bone-map", help="JSON {name in the edited file: original bone name} when the bones were renamed")
    p = sub.add_parser("x360-to-pc-model", help="convert an Xbox 360 .zif/.zig model or track pair into a PC .zif/.zig pair (a track keeps its racing line, collision and logic)")
    p.add_argument("zif")
    p.add_argument("zig")
    p.add_argument("out_zif")
    p.add_argument("out_zig")
    p.add_argument("--pc-ref", nargs=2, metavar=("PC_ZIF", "PC_ZIG"), help="a real PC .zif/.zig of the same model: its material shader hashes are used (by material name)")
    p = sub.add_parser("stz-pc-to-wii", help="PC / Arcade HUD .stz -> Wii .stz (experimental); needs a Wii .stz of the same screen and language as the template (its fonts are kept)")
    p.add_argument("pc_stz")
    p.add_argument("wii_template")
    p.add_argument("out")
    p = sub.add_parser("pc-add-forests", help="PC track .zif/.zig: copy forests (default item.Forest and vehiclelights.Forest) from another PC track into it")
    p.add_argument("zif")
    p.add_argument("zig")
    p.add_argument("donor_zif")
    p.add_argument("donor_zig")
    p.add_argument("out_zif")
    p.add_argument("out_zig")
    p.add_argument("--forest", action="append", help="forest name (repeatable; default item.Forest + vehiclelights.Forest)")
    p = sub.add_parser("stz360-to-pc", help="convert an Xbox 360 .stz into a PC .stz (little-endian, DDS textures)")
    p.add_argument("file")
    p.add_argument("out")
    p.add_argument("--rename", action="append", default=[], metavar="OLD=NEW",
                   help="rename an object hash (hex), e.g. C97660ED=C648864D; can be repeated")
    p = sub.add_parser("abc-unpack", help="split a .abc sound bank (Wii DSP / PC MS-ADPCM / PS3 MSF / Xbox 360 XMA2) into its streams + WAVs")
    p.add_argument("file")
    p.add_argument("outdir")
    p.add_argument("--no-wav", action="store_true", help="only write the raw streams")
    p = sub.add_parser("abc-pack", help="rebuild a .abc from a folder written by abc-unpack (edited WAVs are re-encoded)")
    p.add_argument("folder")
    p.add_argument("out")
    p.add_argument("--compact", action="store_true", help="pack streams back to back (offsets and file size change)")
    p.add_argument("--fit", action="store_true", help="keep every stream at its original offset: a stream longer than its slot gets its end trimmed (only the last stream may grow)")
    p.add_argument("--grow", action="store_true", help="allow streams longer than their original slot (later streams move back, the file gets longer)")
    p.add_argument("--xml", help="the bank's original .xml: also write an updated .xml (new sizes/offsets) next to OUT, as OUT's name with .xml")
    p.add_argument("--xml-out", help="where to write the updated .xml (default: next to OUT)")
    p = sub.add_parser("abc-xml", help="write a corrected bank .xml for an edited PC .abc (sizes/offsets/lengths from the .abc, the rest from the original .xml)")
    p.add_argument("abc")
    p.add_argument("xml", help="original .xml")
    p.add_argument("out", help="new .xml")
    p = sub.add_parser("abc-to-pc", help="convert a PS3 / Wii / Xbox 360 .abc sound bank to a PC .abc (MS-ADPCM)")
    p.add_argument("file")
    p.add_argument("out")
    p.add_argument("--only", help="with --layout: comma-separated stream numbers to take from the source; all other streams stay the retail PC ones")
    p.add_argument("--layout", help="retail PC .abc of the same bank: stream i is written to the offset/slot of its stream i, same file size")
    p.add_argument("--xml", nargs=2, metavar=("SOURCE_XML", "RETAIL_XML"), help="with --layout: match the sounds by their CD_... names in the two bank .xml files instead of by stream number (sounds the source lacks stay retail)")
    p = sub.add_parser("zif-extract", help="extract textures + blocks from an Xbox 360 .zif/.zig pair")
    p.add_argument("zif")
    p.add_argument("zig")
    p.add_argument("outdir")
    p = sub.add_parser("sif-retexture", help="Wii .sif/.sig: make the materials of some trees draw a texture that is already in the model (e.g. MeeMee's GONGON_D after swapping her onto AiAi)")
    p.add_argument("sif"); p.add_argument("sig"); p.add_argument("out_sif"); p.add_argument("out_sig")
    p.add_argument("--tree", type=int, action="append", required=True, help="tree number as in the sif-export file names (_tree01 = 1); repeatable")
    p.add_argument("--texture", required=True, help="texture name, e.g. GONGON_D"); p.add_argument("--only-from", help="only materials that draw this texture now, e.g. AIAI_DF")
    p = sub.add_parser("sif-cutout", help="Wii .sif/.sig: give pictures that are in the model (eyes, strings) a transparent background and make their materials alpha-blended (a swapped-in model's eyes draw on a black rectangle otherwise)")
    p.add_argument("sif"); p.add_argument("sig"); p.add_argument("out_sif"); p.add_argument("out_sig")
    p.add_argument("--texture", action="append", required=True, help="texture name, e.g. sk81_strongbad_eyesopen (every copy in the model is patched); repeatable")
    p.add_argument("--mode", choices=["black", "outline"], default="black", help="black: the black background around the picture becomes transparent; outline: the picture is an outline, regions alternate transparent/solid from the border")
    p = sub.add_parser("stz-strings-into", help="PC .stz: copy the strings (by hash) of one .stz into another of the same screen; everything else stays as in the base (e.g. put prototype text into a retail file)")
    p.add_argument("base"); p.add_argument("source"); p.add_argument("out")
    p = sub.add_parser("sif-import", help="write edited OBJ geometry (from sif-export) back into a copy of a Wii .sif/.sig (a different vertex count rebuilds the mesh: experimental)")
    p.add_argument("sif"); p.add_argument("sig"); p.add_argument("folder", help="folder with the edited *_treeNN.obj files")
    p.add_argument("out_sif"); p.add_argument("out_sig")
    p.add_argument("--all-lods", action="store_true", help="the OBJs were exported with --all-lods")
    p = sub.add_parser("ps3-track-to-wii", help="convert a PS3 track (.sif/.sig) to the Wii format, using a Wii track as the donor")
    p.add_argument("ps3_sif"); p.add_argument("ps3_sig"); p.add_argument("wii_sif", help="donor Wii track .sif (e.g. BillyHatcher_Easy)")
    p.add_argument("wii_sig"); p.add_argument("out_sif"); p.add_argument("out_sig")
    p.add_argument("--ratio", type=float, default=0.4, help="fraction of triangles to keep per primitive (default 0.4)")
    p.add_argument("--max-tex", type=int, default=256, help="largest texture size (default 256)")
    p = sub.add_parser("ps3-track-to-wii-nodonor", help="convert a PS3 track (.sif/.sig) to the Wii format on the bundled template (no donor track needed)")
    p.add_argument("ps3_sif"); p.add_argument("ps3_sig"); p.add_argument("out_sif"); p.add_argument("out_sig")
    p.add_argument("--ratio", type=float, default=0.45, help="fraction of triangles to keep per primitive (default 0.45)")
    p.add_argument("--max-tex", type=int, default=256, help="largest texture size (default 256)")
    p.add_argument("--ps3-cameras", action="store_true", help="copy the PS3 track's own cameras.Forest (default: the template's cameras)")
    p.add_argument("--no-shade", action="store_true", help="plain white vertex colours (no baked shading): brighter track")
    p.add_argument("--uv-scale", type=float, default=1.0, help="multiply all UVs (test: denser texture tiling)")
    p.add_argument("--retail-tex", action="store_true", help="test: write texture records/sampler words like retail Wii track textures (class 0, 0x50)")
    p.add_argument("--test-checker", action="store_true", help="diagnostic: replace every texture by a numbered colour checker")
    p.add_argument("--uv-set", choices=["min", "max"], default="min", help="PS3 primitives with two UV sets: min = smoother one (default), max = the tiled one")
    p.add_argument("--split", type=int, default=0, metavar="TRIS", help="split primitives bigger than this many triangles (retail primitives have ~150)")
    p.add_argument("--uv-lim", type=float, default=480.0, help="largest UV span (texture repeats) a triangle may keep; more is flattened (default 480; the old limit was 30)")
    p.add_argument("--uv-cap", type=float, default=0.0, help="test: shrink each primitive's UVs so none exceed +-N (coarser tiling)")
    p.add_argument("--skip-tex", default="", help="test: leave out primitives whose diffuse texture is in this comma list")
    p.add_argument("--uv-bisect", action="store_true", help="split triangles whose UVs are far outside the Wii range (more triangles, bigger files; default: they get one flat UV)")
    p = sub.add_parser("zif-import", help="write edited OBJ geometry (from sif-export) back into a copy of a PC .zif/.zig (also replacement meshes)")
    p.add_argument("zif"); p.add_argument("zig"); p.add_argument("folder", help="folder with the edited *_treeNN.obj files")
    p.add_argument("out_zif"); p.add_argument("out_zig")
    p.add_argument("--all-lods", action="store_true", help="the OBJs were exported with --all-lods")
    p.add_argument("--max-tex", type=int, default=1024, help="largest size of a new texture (default 1024, as Ryo's PC body texture)")
    p.add_argument("--keep-normal-maps", action="store_true", help="keep the old normal maps on replaced meshes (default: flat normal maps, because the new UVs don't fit the old ones)")
    p.add_argument("--flip-v", action="store_true", help="the OBJ has the usual V-up UVs (Blender / other tools / a model from outside the game): flip V (use when the new textures look upside down)")
    p = sub.add_parser("zif360-import", help="write edited OBJ geometry (from sif-export) back into a copy of an Xbox 360 .zif/.zig (a different vertex count rebuilds the mesh: experimental)")
    p.add_argument("zif"); p.add_argument("zig"); p.add_argument("folder", help="folder with the edited *_treeNN.obj files")
    p.add_argument("out_zif"); p.add_argument("out_zig")
    p.add_argument("--all-lods", action="store_true", help="the OBJs were exported with --all-lods")
    p.add_argument("--max-tex", type=int, default=1024, help="largest size of a new texture (default 1024)")
    p.add_argument("--keep-normal-maps", action="store_true", help="keep the old normal maps on replaced meshes (default: flat normal maps)")
    p.add_argument("--flip-v", action="store_true", help="the OBJ has the usual V-up UVs (Blender / other tools / a model from outside the game): flip V (use when the new textures look upside down)")
    p = sub.add_parser("zif-ps3-import", help="DISABLED until further notice: PS3 OBJ import (rebuilt meshes freeze the game)")
    p.add_argument("zif"); p.add_argument("zig"); p.add_argument("folder", help="folder with the edited *_treeNN.obj files")
    p.add_argument("out_zif"); p.add_argument("out_zig")
    p.add_argument("--all-lods", action="store_true", help="the OBJs were exported with --all-lods")
    p.add_argument("--max-tex", type=int, default=1024, help="largest new texture size (default 1024)")
    p.add_argument("--keep-normal-maps", action="store_true", help="keep the old normal maps on replaced meshes (default: flat normal maps)")
    p = sub.add_parser("sp3-export-obj", help="Transformed PS3 .cpu.sp3: export model triangles and positions as OBJ (preliminary: no UVs/normals/skin yet)")
    p.add_argument("cpu"); p.add_argument("outdir"); p.add_argument("--gpu", help="the matching .gpu.sp3 (default: cpu path with .cpu.sp3 replaced by .gpu.sp3); adds UVs")
    p = sub.add_parser("mobile-to-pc", help="convert a mobile (iOS/Android) track .sif/.sig into a PC .zif/.zig (needs any PC .zif/.zig as donor for the vertex format and shader material; untested in game)")
    p.add_argument("sif"); p.add_argument("sig"); p.add_argument("donor_zif"); p.add_argument("donor_zig")
    p.add_argument("out_zif"); p.add_argument("out_zig")
    p.add_argument("--max-tex", type=int, default=1024, help="largest texture size (default 1024)")
    p.add_argument("--donor-material", help="use the donor's static material whose name contains this text")
    p = sub.add_parser("mobile-to-pc-track", help="mobile track .sif/.sig -> complete PC track .zif/.zig with generated collision, waypoints/racing line and checkpoints (experimental, untested in game; needs scipy)")
    p.add_argument("sif"); p.add_argument("sig"); p.add_argument("donor_zif"); p.add_argument("donor_zig")
    p.add_argument("out_zif"); p.add_argument("out_zig")
    p.add_argument("--scale", type=float, help="scale factor (default: chosen so the road is about 35 units wide, like the PC tracks)")
    p.add_argument("--reverse", action="store_true", help="drive the lap in the opposite direction")
    p.add_argument("--checkpoints", type=int, default=7)
    p.add_argument("--max-tex", type=int, default=1024)
    p = sub.add_parser("tso-dump", help="print a .tso mission-object file (the unnamed files of TSOData.xpac): groups, objects with names, positions, rotations")
    p.add_argument("tso", nargs="+")
    p.add_argument("--json", action="store_true")
    p.add_argument("--names", action="append", default=[], help="extra names (a word, or a text file) to resolve hashes")
    p = sub.add_parser("mobile-to-pc-scratch", help="mobile track .sif/.sig -> custom PC track .zif/.zig built on the bundled PC template (no donor needed; untested in game)")
    p.add_argument("sif"); p.add_argument("sig"); p.add_argument("out_zif"); p.add_argument("out_zig")
    p.add_argument("--scale-factor", type=float, default=1.0, help="extra size factor on top of the automatic scale (0.972 = 2.8%% smaller)")
    p.add_argument("--reverse", action="store_true", help="drive the lap in the opposite direction")
    p.add_argument("--checkpoints", type=int, default=3)
    p.add_argument("--compress", action="store_true", help="save both files zlib-compressed")
    p.add_argument("--road-width", type=float, default=None, help="road width in mobile units, when the automatic estimate is wrong (wide plazas make it too large)")
    p.add_argument("--start-back", type=float, default=0.0, help="put the starting grid this many road widths behind the start line (the lap trigger stays on the line)")
    p.add_argument("--brightness", type=float, default=0.8, help="texture brightness (default 0.8: the PC game lights tracks brighter than the mobile one, so pale textures turn pure white at 1.0)")
    p = sub.add_parser("spc-to-pc-track", help="Sonic & All-Stars Racing TRANSFORMED track (.cpu.spc + .gpu.spc + .navpc) -> PC (original game) track .zif/.zig on the bundled template: level models + textures, car racing line, generated collision / lap data (untested in game)")
    p.add_argument("cpu_spc"); p.add_argument("gpu_spc"); p.add_argument("navpc"); p.add_argument("out_zif"); p.add_argument("out_zig")
    p.add_argument("--scale-factor", type=float, default=1.0, help="extra size factor on top of the automatic scale (road = 35 units wide)")
    p.add_argument("--line", type=int, default=None, help="index of the navigation racing line to drive (default: the first car-only loop)")
    p.add_argument("--reverse", action="store_true", help="drive the lap in the opposite direction")
    p.add_argument("--models", default=None, help="comma separated model names / hex offsets to use instead of the automatic choice")
    p.add_argument("--checkpoints", type=int, default=3)
    p.add_argument("--max-tex", type=int, default=512, help="largest texture size (default 512)")
    p.add_argument("--compress", action="store_true", help="save both files zlib-compressed (about 7x smaller)")
    p.add_argument("--start-back", type=float, default=0.0)
    p.add_argument("--brightness", type=float, default=0.8)
    p = sub.add_parser("zif-remove-bone", help="PC model .zif/.zig: remove a leaf bone from a tree (rest pose, links, bone palettes, its keys in every animation clip) and optionally the primitives of given materials, e.g. Amigo's hat: --tree 1 --bone Hat --material HatShader (writes a new .zif; the .zig is not changed; untested in game)")
    p.add_argument("zif"); p.add_argument("zig"); p.add_argument("out_zif")
    p.add_argument("--tree", type=int, required=True); p.add_argument("--bone", required=True)
    p.add_argument("--material", action="append", default=[], help="also remove every primitive using this material name (repeatable)")
    p = sub.add_parser("coli-export-obj", help="PC track .zif: export the COLI collision mesh as OBJ")
    p.add_argument("zif"); p.add_argument("out_obj")
    p = sub.add_parser("coli-replace", help="PC track .zif: rebuild the COLI collision chunk (with its octree) from an OBJ mesh")
    p.add_argument("zif"); p.add_argument("obj"); p.add_argument("out_zif")
    p.add_argument("--scale", type=float, default=1.0, help="scale applied to the OBJ positions")
    p = sub.add_parser("ssrt-to-json", help="SSRT .dat sheet file (MissionParams / RacerParams / Shopping ...) -> readable JSON")
    p.add_argument("dat"); p.add_argument("out_json")
    p = sub.add_parser("ssrt-from-json", help="write the edited values of a JSON made by ssrt-to-json back into the original .dat")
    p.add_argument("json"); p.add_argument("dat", help="the ORIGINAL .dat"); p.add_argument("out_dat")
    p = sub.add_parser("ssrt-add-row", help="clone a row of an SSRT sheet (e.g. TrackParams.dat: Easy/Medium/Hard/Arenas) under new names; --set FIELD=VALUE edits the copy ({name} = the new row name)")
    p.add_argument("dat"); p.add_argument("out_dat"); p.add_argument("--sheet", action="append", required=True, help="sheet name (repeat for several sheets)")
    p.add_argument("--donor", required=True); p.add_argument("--name", action="append", required=True, help="new row name (repeat)")
    p.add_argument("--set", action="append", default=[], metavar="FIELD=VALUE")
    p = sub.add_parser("packres-pack", help="folder of files (as packres-extract wrote them) -> packres.png; --original keeps its order/header and fills in unchanged files")
    p.add_argument("folder"); p.add_argument("out"); p.add_argument("--original")
    p = sub.add_parser("ssrt-to-pc", help="big-endian SSRT sheet file (X360/PS3/Wii MissionParams.dat etc.) -> PC little-endian")
    p.add_argument("dat"); p.add_argument("out_dat"); p.add_argument("--ref", help="a PC file of the same sheets, to add fields the PC rows have")
    p = sub.add_parser("exe-xinput-buttons", help="UNPACKED PC game .exe: show the Xbox 360 A-button item prompt while an XInput pad is connected")
    p.add_argument("exe"); p.add_argument("out_exe")
    p = sub.add_parser("stz-add-atlas", help="PC/Arcade .stz: append a PNG as a new atlas texture, optionally with sprite entries copied from a donor .stz")
    p.add_argument("stz"); p.add_argument("png"); p.add_argument("out_stz")
    p.add_argument("--format", default="DXT3", choices=["DXT1", "DXT3", "DXT5"], help="texture format (default DXT3, like the game's atlases)")
    p.add_argument("--donor", help="PC .stz whose sprite table is used: its sprites of --donor-atlas whose area holds visible pixels of the PNG are added")
    p.add_argument("--donor-atlas", type=int, help="atlas index of the donor .stz that the PNG corresponds to")
    p.add_argument("--keep-existing", action="store_true", help="do not re-point sprites whose hash already exists (only add new hashes)")
    p = sub.add_parser("sbn-add-character", help="FrontEndScripts.sbn (Wii/X360/PS3): add character_<name> (default ryoforklift) to the fe_game_bridge character table")
    p.add_argument("sbn"); p.add_argument("out_sbn"); p.add_argument("--name", default="ryoforklift")
    p = sub.add_parser("sbn-unpack", help="FrontEndScripts.sbn: write every compiled script as <name>.smosbin plus a <name>.txt summary (source path, functions, strings)")
    p.add_argument("sbn"); p.add_argument("out_dir")
    p = sub.add_parser("sbn-pack", help="rebuild a FrontEndScripts.sbn from the original .sbn and a folder of (edited) <name>.smosbin files")
    p.add_argument("sbn"); p.add_argument("in_dir"); p.add_argument("out_sbn")
    p = sub.add_parser("sbn-mii", help="Xbox 360 FrontEndScripts.sbn: put the Wii's Mii character (MiiSelect.zif, CHARACTER_MII) into the Avatar's slot")
    p.add_argument("x360_sbn"); p.add_argument("wii_sbn"); p.add_argument("out_sbn")
    p = sub.add_parser("exe-cmdline", help="list the debug command-line options (-unlock, -miss_unlock, -mode, -track ...) built into a game executable (PC .exe or Wii main.dol)")
    p.add_argument("exe")
    p.add_argument("-o", "--out", help="also write the list to this text file")
    p = sub.add_parser("spc-skeleton", help="Transformed PC .cpu.spc: extract every skeleton (bone names, hierarchy, bind pose) as .glb + a text list; with the .gpu.spc next to it also a skinned mesh .glb (weights, textures)")
    p.add_argument("cpu"); p.add_argument("outdir")
    p = sub.add_parser("wii2pc", help="convert a Wii model (.sif/.sig) to a decompressed PC .zif/.zig, using the PC model of the same character as donor")
    p.add_argument("sif"); p.add_argument("sig"); p.add_argument("donor_zif"); p.add_argument("donor_zig")
    p.add_argument("out_zif"); p.add_argument("out_zig")
    p.add_argument("--full", action="store_true", help="also convert the skeleton and the animation clips (Wii clips are re-encoded as PC clips)")
    p.add_argument("--anims", default="wii", choices=["wii", "missing"], help="with --full: 'wii' replaces every clip, 'missing' only fills clips the donor lacks")
    p = sub.add_parser("lod-lock", help="make a .zif/.sif always use its first (highest) LOD: moves the first LOD switch distance of the LOD branches to infinity")
    p.add_argument("model"); p.add_argument("out"); p.add_argument("--trees", help="comma separated tree numbers (default: every tree)")
    p = sub.add_parser("mii-colour", help="change the body colour of the PC Mii (the WiiMii material); the original is 0.2 0.7 0.3")
    p.add_argument("zif"); p.add_argument("zig"); p.add_argument("out_zif"); p.add_argument("--rgb", nargs=3, type=float, required=True, metavar=("R", "G", "B"), help="0..1 each")
    p.add_argument("--index", type=int, default=2, help="first of the three material floats to set (test option)")
    p = sub.add_parser("model-tex-info", help="list the textures of a .zif/.zig (PC, Xbox 360, PS3) or .sif/.sig (Wii) pair")
    p.add_argument("info"); p.add_argument("gpu"); p.add_argument("--platform", default="auto", choices=["auto", "pc", "x360", "ps3", "wii", "mobile"])
    p = sub.add_parser("model-tex-export", help="export every texture of a .zif/.zig or .sif/.sig pair as PNG (+ manifest.txt)")
    p.add_argument("info"); p.add_argument("gpu"); p.add_argument("outdir"); p.add_argument("--platform", default="auto", choices=["auto", "pc", "x360", "ps3", "wii", "mobile"])
    p = sub.add_parser("model-tex-import", help="re-encode edited PNGs into a copy of the .zig/.sig (same size; the .zif/.sif does not change)")
    p.add_argument("info"); p.add_argument("gpu"); p.add_argument("folder"); p.add_argument("out", help="new .zig/.sig to write")
    p.add_argument("--platform", default="auto", choices=["auto", "pc", "x360", "ps3", "wii", "mobile"])
    p.add_argument("--force", action="store_true", help="re-encode every PNG, even unchanged ones")
    p = sub.add_parser("pc2wii", help="put the geometry of a PC .zif/.zig into a copy of a Wii .sif/.sig of the same model (template based)")
    p.add_argument("pc_zif"); p.add_argument("pc_zig"); p.add_argument("wii_sif"); p.add_argument("wii_sig")
    p.add_argument("out_sif"); p.add_argument("out_sig")
    p.add_argument("--lod-shift", type=int, default=0, help="take Wii LOD slot i from PC LOD slot i+N instead of matching mesh names (N=1 uses higher PC LODs, N=-1 lower)")
    p.add_argument("--tolerance", type=float, default=0.12, help="largest skin weight error accepted when reusing an existing Wii bone blend")
    p.add_argument("--no-new-blends", action="store_true", help="never add bone blends to the Wii skin table (nearest existing blend is used)")
    p = sub.add_parser("swu-info", help="list the records, textures and models in a Wii U .cpu.swu/.gpu.swu pair")
    p.add_argument("cpu"); p.add_argument("gpu")
    p = sub.add_parser("swu-skeleton", help="export the skeletons of a Wii U .cpu.swu/.gpu.swu pair as glTF (animations are not decoded yet)")
    p.add_argument("cpu"); p.add_argument("gpu"); p.add_argument("outdir")
    p = sub.add_parser("swu-extract", help="export textures (PNG) and models (OBJ) from a Wii U .cpu.swu/.gpu.swu pair")
    p.add_argument("cpu"); p.add_argument("gpu"); p.add_argument("outdir")
    p = sub.add_parser("swu-import-fbx", help="replace a Wii U model (default: the avatar mesh) with an FBX baked to vertex colours -> <out>_new.cpu.swu/.gpu.swu (experimental)")
    p.add_argument("cpu"); p.add_argument("gpu"); p.add_argument("fbx"); p.add_argument("out_prefix")
    p.add_argument("--model", default="avatarmesh"); p.add_argument("--no-fit", action="store_true", help="keep the FBX size instead of fitting it to the old model")
    p = sub.add_parser("sif-copy-forest", help="copy a forest (default: the light rig vehiclelights.Forest) from a donor Wii .sif into another Wii track/model .sif (the .sig does not change)")
    p.add_argument("sif")
    p.add_argument("donor_sif")
    p.add_argument("out_sif")
    p.add_argument("--forest", action="append", help="forest name to copy (repeatable; default vehiclelights.Forest)")
    p.add_argument("--replace", action="store_true", help="overwrite a forest the target already has (e.g. swap a track's lighting for another track's)")
    p = sub.add_parser("track-lighting", help="Wii .sif / PC .zif track: extract the light rig (ambient + sun: intensity, colour, rotation) to JSON; with the .sig/.zig also every material's shading flags/parameters to CSV")
    p.add_argument("file", help=".sif or .zif"); p.add_argument("out_json"); p.add_argument("--gpu", help="the matching .sig / .zig (also writes <out_json>.materials.csv)")
    p = sub.add_parser("track-studio", help="open the Track Studio viewer / editor (Wii .sif/.sig and PC .zif/.zig tracks: racing line, cameras, collision, model)")
    p.add_argument("track", nargs="?")
    p = sub.add_parser("wii-track-data", help="Wii track .sif/.sig (or PC .zif/.zig) -> cameras, lap / checkpoint / racing line data (TRAK), collision (COLI) and logic (LOGC) as OBJ/CSV/text")
    p.add_argument("sif")
    p.add_argument("sig", nargs="?", help="the matching .sig (needed for the cameras; default: same name)")
    p.add_argument("out", nargs="?", help="output folder (default <name>_trackdata)")
    p = sub.add_parser("mobile-track-data", help="mobile track .sif/.sig -> collision / lap / racing line data DERIVED from the geometry (the mobile files store none); same CSV/OBJ files as wii-track-data")
    p.add_argument("sif"); p.add_argument("sig"); p.add_argument("out", nargs="?", help="output folder (default <name>_trackdata)")
    p.add_argument("--scale", type=float); p.add_argument("--mountains", action="store_true"); p.add_argument("--reverse", action="store_true")
    p = sub.add_parser("track-collision-import", help="track .sif (Wii) / .zif (PC): rebuild the COLI collision from an edited collision.obj (from wii-track-data); other chunks unchanged")
    p.add_argument("track"); p.add_argument("obj"); p.add_argument("out"); p.add_argument("--scale", type=float, default=1.0)
    p = sub.add_parser("track-lap-import", help="track .sif (Wii) / .zif (PC): rebuild the TRAK lap data from the edited waypoints.csv / lap_objects.csv in a folder (from wii-track-data)")
    p.add_argument("track"); p.add_argument("folder", help="folder with waypoints.csv, or an edited racing_line.obj (its route_0 line becomes the racing line)"); p.add_argument("out")
    p = sub.add_parser("track-trak-v8", help="track .sif (Wii) / .zif (PC): convert a TRAK version 6/7 track to a version 8 TRAK (waypoints, road edges and all lap triggers are kept)")
    p.add_argument("track"); p.add_argument("out")
    p = sub.add_parser("spc-extract", help="Transformed PC .cpu.spc + .gpu.spc: extract textures (DDS + PNG) and models (OBJ + MTL) to a folder")
    p.add_argument("cpu"); p.add_argument("gpu"); p.add_argument("outdir")
    p = sub.add_parser("spc-import", help="Transformed PC: write an edited OBJ (made by spc-extract, keep its file name) back into the .cpu.spc/.gpu.spc; every segment must fit into its original space")
    p.add_argument("cpu"); p.add_argument("gpu"); p.add_argument("obj"); p.add_argument("out_cpu"); p.add_argument("out_gpu")
    p = sub.add_parser("spc-replace-model", help="Transformed PC: replace a whole skinned character mesh (e.g. se_entity_dragon_meshes) by an OBJ with ANY number of vertices / triangles / materials / UVs; optional texture replacements in the same step")
    p.add_argument("cpu"); p.add_argument("gpu"); p.add_argument("obj", help="OBJ (keep the file name from spc-extract); fitted to the original T-pose, skin is copied from the nearest original vertex")
    p.add_argument("out_cpu"); p.add_argument("out_gpu")
    p.add_argument("--map", action="append", default=[], metavar="OBJMAT=MODELMAT", help="map an OBJ material (or its texture name) to a model material: mat_<hash>, <hash> or index 0-4; unmapped ones are matched by hash / texture name, else use the body material (repeatable)")
    p.add_argument("--tex", action="append", default=[], metavar="NAME=IMAGE", help="replace a texture, e.g. dragon_diff=fry_body.png (any size, DXT1/DXT5 kept; repeatable)")
    p = sub.add_parser("stz-retailize", help="make an Arcade localisation (e.g. RU) use the retail / converted-prototype layout: base .stz (e.g. CommonHud_EN.stz) + the Arcade .stz's fonts and strings")
    p.add_argument("base"); p.add_argument("arcade"); p.add_argument("out"); p.add_argument("--no-translate", action="store_true", help="leave strings that are 'Empty' / missing in the Arcade file in English"); p.add_argument("--donor", action="append", default=[], help="more Arcade .stz files to borrow Cyrillic glyphs from (repeatable)")
    p = sub.add_parser("characterbio-template", help="build a character-bio .stz template (PC and Wii) with a complete font (A-Z, a-z, 0-9, punctuation) from the donor characterbio_*_EN.stz files")
    p.add_argument("donors", help="folder with the donor files (PC/ and Wii/ sub-folders, or both kinds in one folder)"); p.add_argument("outdir")
    p = sub.add_parser("spc-texture", help="Transformed PC: replace textures of a .cpu.spc/.gpu.spc (any size; DXT1 / DXT5 kept, mip maps regenerated)")
    p.add_argument("cpu"); p.add_argument("gpu"); p.add_argument("out_cpu"); p.add_argument("out_gpu")
    p.add_argument("tex", nargs="+", metavar="NAME=IMAGE")
    p = sub.add_parser("track-camera-forest", help="PC track .zif/.zig: replace its cameras.Forest with the one of the Xbox 360 version of the track (all cameras AND the intro / outro camera animation)")
    p.add_argument("zif"); p.add_argument("zig"); p.add_argument("x360_zif"); p.add_argument("x360_zig"); p.add_argument("out_zif"); p.add_argument("out_zig")
    p = sub.add_parser("track-camera-import", help="track .sif (Wii) / .zif (PC): write edited camera positions / rotations (cameras.csv, or cameras.obj for positions, from wii-track-data) back into the track's cameras.Forest; other data unchanged")
    p.add_argument("track"); p.add_argument("cameras", help="cameras.csv / cameras.obj, or the folder wii-track-data wrote; '-' for none (a track without cameras then just gets new ones placed along its racing line)"); p.add_argument("out")
    p.add_argument("--zig", help="PC track without cameras: its .zig (default: next to the .zif); the rewritten .zig is written next to OUT")
    p = sub.add_parser("mobile-to-wii-track", help="mobile track .sif/.sig -> Wii track .sif/.sig (geometry + textures from the mobile track; generated collision, lap data and cameras; record templates bundled with the tool; experimental)")
    p.add_argument("sif"); p.add_argument("sig"); p.add_argument("out_sif"); p.add_argument("out_sig")
    p.add_argument("--donor-sif", help="template Wii track .sif (default: the bundled template)"); p.add_argument("--donor-sig", help="template Wii track .sig")
    p.add_argument("--scale", type=float, help="mobile units -> Wii units (default: road width 41.8)")
    p.add_argument("--ratio", type=float, default=0.6, help="fraction of triangles to keep in big primitives (default 0.6)")
    p.add_argument("--max-tex", type=int, default=256, help="largest texture size (default 256)")
    p.add_argument("--mountains", action="store_true", help="also convert the distant mountain scenery (170 materials, heavy)")
    p.add_argument("--reverse", action="store_true", help="drive the lap the other way round")
    p.add_argument("--no-camera-anim", action="store_true", help="switch the donor's camera animation (intro / outro fly-through, in the donor's coordinates) off")
    p.add_argument("--vertex-shading", action="store_true", help="bake grey normal shading into the vertex colours (made the track dark in game; default off)")
    p.add_argument("--split-models", action="store_true", help="make every mobile primitive its own model instead of sharing one mesh")
    p.add_argument("--grid-ahead", action="store_true", help="put the starting grid 20-65 units AFTER the start line (the first lap is then one full circuit; test for laps that only count after a second pass)")
    p.add_argument("--flip-direction", action="store_true", help="drive the lap the other way round with the same start line (waypoints, start line, checkpoints, grid)")
    p.add_argument("--no-barriers", action="store_true", help="do not add the invisible walls along both road edges of the generated collision")
    p.add_argument("--road-width", type=float, help="true road width in MOBILE units (use when the automatic measurement is wrong, e.g. next to plazas: Shibuya ~800)")
    p.add_argument("--road-regex", help="case-sensitive regex for the material names that form the RACING road (default: asphalt|brickrd, any case). Shibuya: ^ASPHALT keeps the plaza ('asphalt', lower case) as drivable collision but out of the racing line")
    p.add_argument("--smooth-line", action="store_true", help="clean the racing line: pull nodes thrown sideways by junctions back onto the road and smooth the ring (use with --road-width)")
    p.add_argument("--uv-fract", action="store_true", help="TEST build: force every UV into 0..1 (tiled walls then show one stretched copy of the texture; tells wrap problems from texture problems)")
    p.add_argument("--road-only", action="store_true", help="test build: keep only the asphalt primitives (no buildings, props or scenery)")
    p = sub.add_parser("star-extract", help="mobile .star file (UI pack: global, carousel, challenges, char_sel...) -> PNG textures and strings_<set>_<lang>.txt")
    p.add_argument("star")
    p.add_argument("outdir")
    p = sub.add_parser("star-import-text", help="write a copy of a mobile .star with one language table replaced from an edited strings_<set>_<lang>.txt")
    p.add_argument("star")
    p.add_argument("table", help="A_EN, A_FR, A_DE, A_IT, A_ES, A_US or B_EN ... (see the names of the strings_*.txt files)")
    p.add_argument("txt")
    p.add_argument("out_star")
    p = sub.add_parser("swu-import-obj", help="replace a Wii U model with an (edited) OBJ from swu-extract -> <out>_new.cpu.swu/.gpu.swu (experimental)")
    p.add_argument("cpu"); p.add_argument("gpu"); p.add_argument("obj"); p.add_argument("out_prefix")
    p.add_argument("--model", default=None, help="part of the model's name (default: the OBJ's file name, else the avatar mesh)")
    p.add_argument("--fit", action="store_true", help="scale the OBJ to the height of the old model")
    p.add_argument("--map", default="", help="send OBJ objects / materials to primitives, e.g. \"body=0,shoes=1,shirt=2\" (name parts are matched case-insensitively)")
    p = sub.add_parser("swu-tex-export", help="export every texture of a Wii U .cpu.swu/.gpu.swu pair as PNG (+ manifest.txt)")
    p.add_argument("cpu"); p.add_argument("gpu"); p.add_argument("outdir")
    p = sub.add_parser("swu-tex-import", help="write a new .gpu.swu from edited PNGs (mip levels are regenerated; the .cpu.swu stays as it is)")
    p.add_argument("cpu"); p.add_argument("gpu"); p.add_argument("folder"); p.add_argument("out_gpu")
    p = sub.add_parser("pc2wii-new", help="build a Wii .sif/.sig for a PC model that has no Wii version, using another Wii model (e.g. Amy) as the donor")
    p.add_argument("pc_zif"); p.add_argument("pc_zig"); p.add_argument("donor_sif"); p.add_argument("donor_sig")
    p.add_argument("out_sif"); p.add_argument("out_sig")
    p.add_argument("--ratio", type=float, default=0.5, help="fraction of triangles to keep (default 0.5; seams and borders limit how far it can go)")
    p.add_argument("--max-tex", type=int, default=256, help="largest texture size in pixels (default 256)")
    p.add_argument("--max-recipes", type=int, default=200, help="most skin blends in the table (default 200, like Amy)")
    p.add_argument("--keep-alpha", action="store_true", help="include primitives with alpha textures (fur shells), drawn opaque")
    p.add_argument("--mode", default="new", choices=["new", "donor", "container"],
                   help="new: PC skeleton as a new tree; donor: keep the donor's skeleton and skin the PC meshes onto its bones (animations bind unchanged); container: no geometry, only the forest tables (for crash testing)")
    p = sub.add_parser("ps3-decompress", help="decompress a PS3 .zif/.zig")
    p.add_argument("file")
    p.add_argument("out")
    p.add_argument("--prefix", action="store_true", help="prepend a u32 length (Xbox 360 style output)")
    p = sub.add_parser("ps3-compress", help="compress data back into a PS3 .zif/.zig")
    p.add_argument("file")
    p.add_argument("out")
    p = sub.add_parser("pc2ps3-tex", help="put the textures of a PC .zif/.zig pair into a PS3 .zif/.zig pair")
    p.add_argument("pc_zif")
    p.add_argument("pc_zig")
    p.add_argument("ps3_zif", help="PS3 base .zif (compressed or decompressed)")
    p.add_argument("ps3_zig", help="PS3 base .zig (compressed or decompressed)")
    p.add_argument("outdir")
    p.add_argument("--compress", action="store_true", help="also write PS3-compressed copies (*_compressed)")
    p = sub.add_parser("sp3-info", help="list the record types of a Transformed PS3 .cpu.sp3 file")
    p.add_argument("cpu")
    p = sub.add_parser("sp3-extract", help="extract assets of a Transformed PS3 .cpu.sp3/.gpu.sp3 pair")
    p.add_argument("cpu")
    p.add_argument("gpu")
    p.add_argument("outdir")
    p = sub.add_parser("sp3-import", help="write a new .gpu.sp3 with edited textures (PNGs from sp3-extract; same sizes)")
    p.add_argument("cpu")
    p.add_argument("gpu")
    p.add_argument("folder", help="folder of PNGs (the 'textures' folder written by sp3-extract)")
    p.add_argument("out", help="output .gpu.sp3 (the .cpu.sp3 does not change)")
    p = sub.add_parser("sif-info", help="list the trees/meshes of a PS3, Xbox 360 or Wii .zif/.sif + .zig/.sig model pair")
    p.add_argument("zif")
    p.add_argument("zig")
    p.add_argument("--platform", choices=["auto", "ps3", "x360", "wii", "pc"], default="auto")
    p = sub.add_parser("sif-export", help="export the models of a PS3, Xbox 360 or Wii .zif/.sif + .zig/.sig pair as OBJ/MTL + PNG textures")
    p.add_argument("zif")
    p.add_argument("zig")
    p.add_argument("outdir")
    p.add_argument("--platform", choices=["auto", "ps3", "x360", "wii", "pc"], default="auto")
    p.add_argument("--tree", type=int, default=None, help="only this tree number (see sif-info)")
    p.add_argument("--all-lods", action="store_true", help="export every LOD level, not just the first")
    p.add_argument("--scale", type=float, default=1.0, help="multiply all positions (e.g. 0.061 for the mobile tracks); don't use it on OBJs you want to import back")
    p = sub.add_parser("ps3-extract", help="extract textures from a PS3 .zif/.zig pair (compressed or decompressed)")
    p.add_argument("zif")
    p.add_argument("zig")
    p.add_argument("outdir")
    p = sub.add_parser("was-info", help="show .was header information")
    p.add_argument("file")
    p = sub.add_parser("was2wav", help="convert .was to .wav")
    p.add_argument("file")
    p.add_argument("out", nargs="?")
    p = sub.add_parser("wav2was", help="convert .wav to .was")
    p.add_argument("wav")
    p.add_argument("out")
    p.add_argument("--template", help="an original .was whose header/channels/rate are reused")
    p.add_argument("--rate", type=int, help="output sample rate (default: the template's rate, else 24000 Hz)")
    p.add_argument("--keep-rate", action="store_true", help="do not resample: keep the WAV's own sample rate (default is 24000 Hz / the template's rate)")
    p.add_argument("--f04", type=lambda v: int(v, 0), help="override header field 0x04 (experimental)")
    p.add_argument("--f0c", type=lambda v: int(v, 0), help="override header field 0x0c (experimental)")
    p = sub.add_parser("msa-info", help="show PS3 .msa (MSF) header information")
    p.add_argument("file")
    p = sub.add_parser("msa2wav", help="convert PS3 .msa to .wav (needs ffmpeg)")
    p.add_argument("file")
    p.add_argument("out", nargs="?")
    p = sub.add_parser("wav2msa", help="convert .wav to PS3 .msa / ATRAC3 (needs atracdenc)")
    p.add_argument("wav")
    p.add_argument("out")
    p.add_argument("--template", help="an original .msa whose codec/channels/rate are reused")
    p.add_argument("--codec", type=int, choices=(4, 5, 6), help="ATRAC3 bitrate: 4=66, 5=105 (default), 6=132 kbps")
    p.add_argument("--rate", type=int, help="output sample rate (default: template's, else 48000)")
    p = sub.add_parser("shop-unhide", help="make Avatar / Mii / Banjo-Kazooie show in the shop (Shopping.dat, or an .xpac)")
    p.add_argument("file", help="Shopping.dat, or a patch .xpac containing it")
    p.add_argument("out")
    p.add_argument("--price", type=int, help="also set this price on those rows")
    p = sub.add_parser("racers-unhide", help="set the platform tag of Avatar / Mii / Banjo in RacerParams.dat (or an .xpac) to ALL")
    p.add_argument("file")
    p.add_argument("out")
    p = sub.add_parser("batch-wav", help="batch convert .wav files (or folders) to .was and/or .msa")
    p.add_argument("inputs", nargs="+", help=".wav files and/or folders of .wav files")
    p.add_argument("-o", "--outdir", required=True)
    p.add_argument("--format", choices=("was", "msa", "both"), default="was")
    p.add_argument("--template-dir", help="folder of original .was/.msa; matched by file name")
    p.add_argument("--template", help="single original file used for every WAV")
    p.add_argument("--rate", type=int)
    p.add_argument("--keep-rate", action="store_true", help=".was: do not resample (default: 24000 Hz, or the template's rate)")
    p.add_argument("--codec", type=int, choices=(4, 5, 6), help=".msa ATRAC3 bitrate")
    p.add_argument("--lowercase", action="store_true", help="lowercase output names (PS3 style)")
    p = sub.add_parser("guess-names", help="guess the file names behind .xpac name hashes (meet-in-the-middle over the game's path hash, ranked)")
    p.add_argument("hashes", nargs="*", help="hex hashes, e.g. 0090AE05 7EFC3B8B")
    p.add_argument("--xpac", action="append", default=[], help="an .xpac: guess every entry the tool cannot name yet (the extension is taken from the content)")
    p.add_argument("--hash-file", action="append", default=[], help="text file with hashes (any separators)")
    p.add_argument("--from", dest="from_files", action="append", default=[], help="file whose strings supply words and folders (exe / xex / .dat / .sbn / .xml ...); repeat")
    p.add_argument("--words", action="append", default=[], help="text file with one word per line (your own guesses; ranked highest)")
    p.add_argument("--folder", action="append", default=[], help="extra folder to try, e.g. Resource/Foo (repeat)")
    p.add_argument("--root", default="360,pc,pc0,res,none", help="comma list of: 360 (game:\\Resource\\), pc (.\\Resource\\), pc0 (.\\), res (Resource\\), none, or a literal prefix")
    p.add_argument("--ext", help="comma list of extensions to try (default: the usual ones)")
    p.add_argument("--depth", type=int, choices=(1, 2), default=2, help="1 = folder/word.ext, 2 = folder/word[sep]word.ext (default)")
    p.add_argument("--wide", action="store_true", help="also use every name of the built-in sheet / .tso name tables (more guesses, more noise)")
    p.add_argument("-o", "--out", help="write the result table to this file")
    p = sub.add_parser("xpac-info", help="list entries of a PS3 / Xbox 360 .xpac (dlc0, patch1, packfile)")
    p.add_argument("file")
    p = sub.add_parser("xpac-extract", help="extract a PS3 / Xbox 360 .xpac to a folder (files named by hash; works on huge files and on cut samples)")
    p.add_argument("file")
    p.add_argument("outdir")
    p = sub.add_parser("wii-riivolution", help="memory-only mod loader for Dolphin: build a Riivolution patch (files served from a folder + RAM patches), the ISO stays untouched")
    p.add_argument("modfolder", nargs="?", default=None, help="folder that mirrors the disc (modfolder/<path on the disc>); optional if only --memory is used")
    p.add_argument("outdir", help="output folder; copy its contents into <Dolphin User>/Load/Riivolution/")
    p.add_argument("--name", default="SASR_Mod")
    p.add_argument("--game", default=None, help="3-letter game code to restrict the patch to (e.g. the first 3 letters of the game ID shown in Dolphin); default: any game")
    p.add_argument("--memory", default=None, help="text file with RAM patches, one per line:  80001234 = 38600001  [original 4E800020]")
    p.add_argument("--per-file", action="store_true", help="list every file explicitly instead of one folder entry")
    p.add_argument("--no-copy", action="store_true", help="write only the XML")
    p = sub.add_parser("packres-info", help="list the files inside an Android packres.png (a resource pack, not an image)")
    p.add_argument("file")
    p = sub.add_parser("packres-extract", help="extract the files of an Android packres.png into a folder (streams, so the 400 MB file is fine)")
    p.add_argument("file"); p.add_argument("outdir")
    p.add_argument("--only", action="append", default=[], metavar="TEXT", help="only files whose name contains TEXT (repeatable), e.g. --only racers/ --only tracks/")
    p = sub.add_parser("file-cut", help="cut a small sample out of a huge file (e.g. the first 32 MB of the 2 GB Xbox 360 packfile.xpac)")
    p.add_argument("file"); p.add_argument("out")
    p.add_argument("--mb", type=float, default=32, help="size of the sample in MB (default 32)")
    p.add_argument("--start-mb", type=float, default=0, help="where the sample starts, in MB (default 0 = the beginning)")
    p.add_argument("--tail", action="store_true", help="cut the LAST --mb MB of the file instead (archive tables are often at the end)")
    p = sub.add_parser("xpac-pack", help="rebuild an .xpac from a folder made by xpac-extract")
    p.add_argument("folder")
    p.add_argument("out")
    p = sub.add_parser("wem-info", help="show Wwise .wem header information")
    p.add_argument("file")
    p = sub.add_parser("wem2wav", help="convert Wwise Vorbis .wem to .wav (needs ffmpeg); a folder converts every .wem in it")
    p.add_argument("file")
    p.add_argument("out", nargs="?")
    p.add_argument("--codebooks", choices=("aotuv", "standard"), default="aotuv")
    p = sub.add_parser("wem2ogg", help="convert Wwise Vorbis .wem to a playable .ogg")
    p.add_argument("file")
    p.add_argument("out", nargs="?")
    p.add_argument("--codebooks", choices=("aotuv", "standard"), default="aotuv")
    p = sub.add_parser("wem-endian", help="convert a Wwise Vorbis .wem (or a folder of them) between PC little-endian and PS3 big-endian")
    p.add_argument("file")
    p.add_argument("out", nargs="?")
    p.add_argument("--to", choices=("be", "le"), default="be", help="be = PS3/X360 (RIFX, default), le = PC (RIFF)")
    p = sub.add_parser("wem-seektable", help="add the seek table the PS3 game expects to a Wwise Vorbis .wem made on PC (or a folder of them)")
    p.add_argument("file")
    p.add_argument("out", nargs="?")
    p.add_argument("--force", action="store_true", help="rebuild the table even if the file already has one")
    p.add_argument("--granularity", type=int, default=1024, help="samples per seek point (default 1024, as in the game files)")
    p = sub.add_parser("bnk-retime", help="after replacing a streamed music .wem: fix the track length/trims/segment length stored in the soundbank (.bnk or a folder of them)")
    p.add_argument("bank", help=".bnk file, or the folder made by akpk-unpack (every .bnk containing the sound is patched)")
    p.add_argument("source_id", type=lambda x: int(x, 0), help="the sound's id = the .wem file name number, e.g. 222040908")
    p.add_argument("wem", help="the NEW .wem (its length is read from it)")
    p.add_argument("out", help="output .bnk file, or output folder when a folder was given")
    p.add_argument("--keep-trims", action="store_true", help="keep the old begin/end trim and play-at values (default: reset them to 0)")
    p = sub.add_parser("akpk-info", help="list a Wwise .pck (soundbanks.pck, streams*.pck)")
    p.add_argument("file")
    p = sub.add_parser("akpk-unpack", help="extract a Wwise .pck to a folder (.bnk banks, .wem streams)")
    p.add_argument("file")
    p.add_argument("outdir")
    p = sub.add_parser("akpk-pack", help="rebuild a .pck from a folder made by akpk-unpack")
    p.add_argument("folder")
    p.add_argument("out")
    p = sub.add_parser("stzpc-to-ps3", help="convert a PC/Arcade .stz to a PS3 .stz")
    p.add_argument("file")
    p.add_argument("out", nargs="?", help="default: <name>_PS3.stz next to the input")
    p.add_argument("--backfill", metavar="REF.stz", help="a real PS3 .stz of the same screen: copies in image objects the PC file lacks")
    p.add_argument("--font-rename", action="append", default=[], metavar="OLD=NEW", help="rename a font hash (decimal or 0x hex); repeatable")
    p = sub.add_parser("stzpc-to-x360", help="convert a PC/Arcade .stz to an Xbox 360 .stz (inverse of the X360 -> PC conversion)")
    p.add_argument("file")
    p.add_argument("out", nargs="?", help="default: <name>_X360.stz next to the input")
    p.add_argument("--rename", action="append", default=[], metavar="OLD=NEW", help="replace an object hash (hex) by the one the Xbox 360 build uses, e.g. 1A2B3C4D=5E6F7A8B; repeatable")
    a = ap.parse_args(argv)

    if a.cmd in ("stz-info", "stz-extract", "stz-import") and _is_pc(a.file):
        return _pc_stz(a)
    if a.cmd == "stz-info":
        f = stz.StzFile.parse(_read(a.file))
        for w in f.warnings:
            print("warning:", w)
        for i, raw in enumerate(f.slot_raw):
            if raw:
                print("slot %d: %d bytes" % (i, len(raw)))
        ptex, text = ops.open_stz_objects(f)
        from . import ps3stz
        if ps3stz.is_ps3(f):
            print("PS3 .stz")
            for ln in ps3stz.info_lines(f):
                print(ln)
        from . import wiiustz
        if wiiustz.is_wiiu(f):
            print("Wii U .stz")
            for ln in wiiustz.info_lines(f)[:4]:
                print(ln)
        for i, b in enumerate(f.blocks):
            print("block %d: %s  %d bytes  reloc=%s" % (i, b.tag, len(b.data), "yes" if b.reloc else "no"))
        for _, pt in ptex:
            for n, e in enumerate(pt.entries):
                print("  tex %3d  %08X  %4dx%-4d  %s" % (n, e.hash, e.w, e.h, e.format_name))
        for _, tb in text:
            print("  %d strings" % tb.count)
    elif a.cmd == "stz-extract":
        f = stz.StzFile.parse(_read(a.file))
        n = ops.extract_all(f, a.outdir, log=print)
        print("extracted %d textures to %s" % (n, a.outdir))
        from . import ps3stz
        if ps3stz.is_ps3(f):
            print("PS3 .stz: atlases in textures/ (edit texNNN.png, same size), individual sprites in sprites/ (reference only), sprites.txt lists their rectangles")
        from . import wiiustz
        if wiiustz.is_wiiu(f):
            print("Wii U .stz: atlases in textures/ (edit texNNN.png, same size), individual sprites in sprites/ (reference only), sprites.txt lists their rectangles")
    elif a.cmd == "stz360-extract":
        from . import x360
        na, ns = x360.extract_stz(stz.StzFile.parse(_read(a.file)), a.outdir)
        print("extracted %d atlases and %d sprites to %s" % (na, ns, a.outdir))
    elif a.cmd == "anim-export":
        from . import animexport
        files = animexport.export(a.model, a.outdir, fps=a.fps, with_json=not a.no_json, log=print, split=a.split)
        print("wrote %d file(s) to %s" % (len(files), a.outdir))
    elif a.cmd == "anim-import":
        from . import animexport
        animexport.reimport(a.model, a.edits, a.out, fps=a.fps, tree=a.tree, log=print, bone_map=a.bone_map)
    elif a.cmd == "x360-to-pc-model":
        from . import x360pcmodel
        if a.pc_ref:
            x360pcmodel.REF_HASHES.update(x360pcmodel.pc_material_hashes(_read(a.pc_ref[0]), _read(a.pc_ref[1])))
        zif, zig, warns = x360pcmodel.convert(_read(a.zif), _read(a.zig), print)
        with open(a.out_zif, "wb") as fh:
            fh.write(zif)
        with open(a.out_zig, "wb") as fh:
            fh.write(zig)
        for w in warns:
            print("warning:", w)
        print("wrote %s (%d bytes) and %s (%d bytes)" % (a.out_zif, len(zif), a.out_zig, len(zig)))
    elif a.cmd == "stz-pc-to-wii":
        from . import pc2wiistz
        out = pc2wiistz.convert(_read(a.pc_stz), _read(a.wii_template), print)
        with open(a.out, "wb") as fh:
            fh.write(out)
        print("wrote %s (%d bytes)" % (a.out, len(out)))
    elif a.cmd == "pc-add-forests":
        from . import x360track
        try:
            zi, zg = x360track.add_forests(_read(a.zif), _read(a.zig), _read(a.donor_zif), _read(a.donor_zig), a.forest or ["item.Forest", "vehiclelights.Forest"], print)
        except (ValueError, OSError, struct.error, x360track.ConvertError) as ex:
            print("error:", ex)
            return 1
        open(a.out_zif, "wb").write(zi)
        open(a.out_zig, "wb").write(zg)
        print("wrote %s (%d bytes) and %s (%d bytes)" % (a.out_zif, len(zi), a.out_zig, len(zg)))
    elif a.cmd == "stz360-to-pc":
        from . import x360pc
        data = x360pc.convert(_read(a.file), {int(k, 16): int(v, 16) for k, v in (r.split('=') for r in a.rename)} or None)
        with open(a.out, "wb") as fh:
            fh.write(data)
        print("wrote %s (%d bytes)" % (a.out, len(data)))
    elif a.cmd == "abc-unpack":
        from . import abc
        n = abc.unpack(_read(a.file), a.outdir, wavs=not a.no_wav, log=print)
        print("%d streams written to %s" % (n, a.outdir))
    elif a.cmd == "abc-pack":
        from . import abc
        data = abc.pack(a.folder, log=print, compact=a.compact, grow=a.grow, fit=a.fit)
        with open(a.out, "wb") as fh:
            fh.write(data)
        print("wrote %s (%d bytes)" % (a.out, len(data)))
        if a.xml:
            xo = a.xml_out or os.path.splitext(a.out)[0] + ".xml"
            _write_xml(abc, data, a.xml, xo)
    elif a.cmd == "abc-xml":
        from . import abc
        _write_xml(abc, _read(a.abc), a.xml, a.out)
    elif a.cmd == "abc-to-pc":
        from . import abc
        src = _read(a.file)
        mapping = None
        if a.xml:
            if not a.layout:
                raise SystemExit("--xml needs --layout")
            mapping = abc.mapping_from_xml(src, open(a.xml[0], encoding="utf-8", errors="replace").read(), _read(a.layout),
                                           open(a.xml[1], encoding="utf-8", errors="replace").read())
            print("%d sounds matched by name" % len(mapping))
        data = abc.convert_to_pc(src, log=print, layout=_read(a.layout) if a.layout else None,
                                 only=set(int(x) for x in a.only.split(',')) if a.only else None, mapping=mapping)
        with open(a.out, "wb") as fh:
            fh.write(data)
        print("wrote %s (%d bytes)" % (a.out, len(data)))
    elif a.cmd == "zif-extract":
        from . import zif
        n = zif.extract(_read(a.zif), _read(a.zig), a.outdir, log=print)
        print("extracted %d textures to %s" % (n, a.outdir))
    elif a.cmd == "swu-skeleton":
        from . import swuanim
        files = swuanim.export(a.cpu, a.gpu, a.outdir, log=print)
        print("%d skeleton(s) written to %s" % (len(files), a.outdir))
    elif a.cmd == "ps3-track-to-wii-nodonor":
        from . import wiitrackbuild
        o_sif, o_sig = wiitrackbuild.ps3_track_to_wii(_read(a.ps3_sif), _read(a.ps3_sig), a.ratio, a.max_tex, log=print, ps3_cameras=a.ps3_cameras, no_shade=a.no_shade, split=a.split, uv_scale=a.uv_scale, retail_tex=a.retail_tex, test_checker=a.test_checker, uv_set=a.uv_set, uv_bisect=a.uv_bisect, uv_lim=a.uv_lim, uv_cap=a.uv_cap, skip_tex=a.skip_tex)
        open(a.out_sif, "wb").write(o_sif)
        open(a.out_sig, "wb").write(o_sig)
        print("wrote", a.out_sif, a.out_sig)
    elif a.cmd == "ps3-track-to-wii":
        from . import ps3track
        try:
            o_sif, o_sig = ps3track.convert(_read(a.ps3_sif), _read(a.ps3_sig), _read(a.wii_sif), _read(a.wii_sig), a.ratio, a.max_tex, log=print)
        except ValueError as ex:
            print("error:", ex); return 1
        open(a.out_sif, "wb").write(o_sif); open(a.out_sig, "wb").write(o_sig)
        print("wrote %s (%d bytes), %s (%d bytes)" % (a.out_sif, len(o_sif), a.out_sig, len(o_sig)))
    elif a.cmd == "zif-import":
        from . import sifpcimport
        try:
            n = sifpcimport.import_obj(a.zif, a.zig, a.folder, a.out_zif, a.out_zig, a.all_lods, log=print, max_tex=a.max_tex, keep_normal_maps=a.keep_normal_maps, flip_v=a.flip_v)
        except ValueError as ex:
            print("error:", ex); return 1
        print("%d change(s) written -> %s, %s" % (n, a.out_zif, a.out_zig))
    elif a.cmd == "zif360-import":
        from . import sifx360import
        try:
            n = sifx360import.import_obj(a.zif, a.zig, a.folder, a.out_zif, a.out_zig, a.all_lods, log=print, max_tex=a.max_tex, keep_normal_maps=a.keep_normal_maps, flip_v=a.flip_v)
        except ValueError as ex:
            print("error:", ex); return 1
        print("%d vertex value(s) rewritten -> %s, %s" % (n, a.out_zif, a.out_zig))
    elif a.cmd == "zif-ps3-import":
        print("error: the PS3 OBJ import is switched off until further notice (rebuilt meshes freeze the game; see README).")
        return 1
        from . import sifps3import
        try:
            n = sifps3import.import_obj(a.zif, a.zig, a.folder, a.out_zif, a.out_zig, a.all_lods, log=print, max_tex=a.max_tex, keep_normal_maps=a.keep_normal_maps)
        except ValueError as ex:
            print("error:", ex); return 1
        print("%d value(s) rewritten -> %s, %s" % (n, a.out_zif, a.out_zig))
    elif a.cmd == "sp3-export-obj":
        from . import sp3mesh
        gp = a.gpu or a.cpu.replace(".cpu.sp3", ".gpu.sp3")
        n = sp3mesh.export_obj(open(a.cpu, "rb").read(), a.outdir, gpu=open(gp, "rb").read() if os.path.exists(gp) else None)
        print("%d model(s) written" % n)
    elif a.cmd == "mobile-to-pc":
        from . import mobile2pc
        try:
            z, g = mobile2pc.convert(_read(a.sif), _read(a.sig), _read(a.donor_zif), _read(a.donor_zig), log=print,
                                     max_tex=a.max_tex, donor_material=a.donor_material)
        except (ValueError, mobile2pc.MobileConvertError) as e:
            print("error:", e)
            return 1
        open(a.out_zif, "wb").write(z)
        open(a.out_zig, "wb").write(g)
        print("wrote %s and %s" % (a.out_zif, a.out_zig))
    elif a.cmd == "mobile-to-pc-track":
        try:
            from . import mobiletrack
            z, g = mobiletrack.convert_track(_read(a.sif), _read(a.sig), _read(a.donor_zif), _read(a.donor_zig), scale=a.scale, reverse=a.reverse,
                                             log=print, max_tex=a.max_tex, checkpoints=a.checkpoints)
        except ImportError as e:
            print("error: this command needs scipy (pip install scipy):", e)
            return 1
        except (ValueError, mobiletrack.TrackError, mobiletrack.mobile2pc.MobileConvertError) as e:
            print("error:", e)
            return 1
        open(a.out_zif, "wb").write(z)
        open(a.out_zig, "wb").write(g)
        print("wrote %s and %s" % (a.out_zif, a.out_zig))
    elif a.cmd == "tso-dump":
        from . import tso
        for f_ in a.tso:
            print("=== %s" % f_)
            tso.dump(f_, as_json=a.json, names_extra=a.names)
    elif a.cmd == "mobile-to-pc-scratch":
        import tempfile
        from . import trackscratch
        with tempfile.TemporaryDirectory() as tmp:
            trackscratch.mobile_to_pc(_read(a.sif), _read(a.sig), a.out_zif, a.out_zig, tmp, scale_factor=a.scale_factor, flip=not a.reverse,
                                      checkpoints=a.checkpoints, compress=a.compress, brightness=a.brightness, road_width=a.road_width, start_back=a.start_back)
    elif a.cmd == "spc-to-pc-track":
        import tempfile
        from . import spc2pc
        with tempfile.TemporaryDirectory() as tmp:
            spc2pc.convert(a.cpu_spc, a.gpu_spc, a.navpc, a.out_zif, a.out_zig, tmp, scale_factor=a.scale_factor, line=a.line, reverse=a.reverse,
                           models=set(a.models.split(",")) if a.models else None, checkpoints=a.checkpoints, max_tex=a.max_tex, compress=a.compress,
                           brightness=a.brightness, start_back=a.start_back)
    elif a.cmd == "zif-remove-bone":
        from . import removebone
        open(a.out_zif, "wb").write(removebone.remove_bone(_read(a.zif), _read(a.zig), a.tree, a.bone, a.material))
        print("wrote", a.out_zif)
    elif a.cmd == "coli-export-obj":
        from . import colibuild
        body = colibuild.find_coli(_read(a.zif))
        if body is None:
            print("error: no COLI chunk")
            return 1
        d = colibuild.parse(body)
        colibuild.write_obj(a.out_obj, d)
        print("%d vertices, %d triangles, %d octree nodes" % (len(d["verts"]), len(d["tris"]), len(d["nodes"])))
    elif a.cmd == "ssrt-to-json":
        from . import ssrtjson
        open(a.out_json, "w", encoding="utf-8").write(ssrtjson.to_json(open(a.dat, "rb").read()))
        print("wrote", a.out_json)
    elif a.cmd == "ssrt-from-json":
        from . import ssrtjson
        open(a.out_dat, "wb").write(ssrtjson.from_json(open(a.json, encoding="utf-8").read(), open(a.dat, "rb").read()))
        print("wrote", a.out_dat)
    elif a.cmd == "packres-pack":
        from . import packres
        try:
            packres.pack(a.folder, a.out, a.original)
        except packres.PackError as ex:
            print("error:", ex)
            return 1
    elif a.cmd == "ssrt-add-row":
        from . import ssrt, ssrtjson
        b = open(a.dat, "rb").read()
        sets = dict(x.split("=", 1) for x in a.set)
        for sh in a.sheet:
            b = ssrt.add_rows(b, sh, a.donor, a.name, sets, ssrtjson._names())
        open(a.out_dat, "wb").write(b)
        print("added %s to %s" % (", ".join(a.name), ", ".join(a.sheet)))

    elif a.cmd == "ssrt-to-pc":
        from . import ssrtconv
        open(a.out_dat, "wb").write(ssrtconv.convert(open(a.dat, "rb").read(), open(a.ref, "rb").read() if a.ref else None))
        print("wrote", a.out_dat)
    elif a.cmd == "exe-xinput-buttons":
        from . import exepatch
        open(a.out_exe, "wb").write(exepatch.patch(open(a.exe, "rb").read()))
        print("wrote", a.out_exe)
    elif a.cmd == "coli-replace":
        from . import colibuild
        P, T = colibuild.read_obj(a.obj)
        V, W, _ = colibuild.weld(P * a.scale, T)
        try:
            zif = _read(a.zif)
            hashes = None
            try:                                              # new triangles get the road / wall surface the track's own collision uses most
                import numpy as np
                from . import wiitrackdata as _WD
                _ch = _WD._chain(zif)
                _r, _w = colibuild.default_surfaces(_WD.read_coli(_WD._body(zif, _ch, b"COLI")))
                _A, _B, _C = (V[W[:, i]].astype("float64") for i in range(3))
                _n = np.cross(_B - _A, _C - _A)
                hashes = np.where(_n[:, 1] > 0.7 * np.linalg.norm(_n, axis=1), _r or colibuild.HASH_ROAD, _w or colibuild.HASH_WALL)
            except Exception:
                pass
            body = colibuild.build(V, W, hashes=hashes)
            open(a.out_zif, "wb").write(colibuild.replace_coli(zif, body))
        except ValueError as e:
            print("error:", e)
            return 1
        print("collision: %d vertices, %d triangles; wrote %s" % (len(V), len(W), a.out_zif))
    elif a.cmd == "stz-add-atlas":
        from . import pcstz
        import numpy as np
        from PIL import Image
        try:
            f = pcstz.PcStz.parse(open(a.stz, "rb").read())
            img = np.array(Image.open(a.png).convert("RGBA"))
            k = f.add_atlas(img, a.format)
            print("new atlas %d (%dx%d %s)" % (k, img.shape[1], img.shape[0], a.format))
            if a.donor:
                if a.donor_atlas is None:
                    print("error: --donor needs --donor-atlas"); return 1
                spr = pcstz.donor_sprites(pcstz.PcStz.parse(open(a.donor, "rb").read()), a.donor_atlas, img)
                added, moved = f.merge_sprites([(h, uv, k) for h, uv in spr], not a.keep_existing)
                print("%d sprite(s) with visible pixels in donor atlas %d: %d added, %d re-pointed" % (len(spr), a.donor_atlas, added, moved))
            open(a.out_stz, "wb").write(f.build())
        except Exception as ex:
            print("error:", ex); return 1
        print("wrote", a.out_stz)
    elif a.cmd == "sbn-add-character":
        from . import sbnmii
        with open(a.out_sbn, "wb") as fh:
            fh.write(sbnmii.add_game_bridge_character(_read(a.sbn), name=a.name, log=print))
        print("wrote", a.out_sbn)
    elif a.cmd == "sbn-unpack":
        from . import sbnmii, ssrtjson
        sbnmii.unpack(_read(a.sbn), a.out_dir, names=ssrtjson._names())
    elif a.cmd == "sbn-pack":
        from . import sbnmii
        with open(a.out_sbn, "wb") as fh:
            fh.write(sbnmii.pack(_read(a.sbn), a.in_dir))
        print("wrote", a.out_sbn)
    elif a.cmd == "sbn-mii":
        from . import sbnmii
        try:
            out = sbnmii.mii_for_avatar(_read(a.x360_sbn), _read(a.wii_sbn), log=print)
        except ValueError as ex:
            print("error:", ex); return 1
        with open(a.out_sbn, "wb") as fh:
            fh.write(out)
        print("wrote", a.out_sbn)
    elif a.cmd == "exe-cmdline":
        from . import cmdline
        lines = []
        opts = cmdline.dump(a.exe, lambda t: (lines.append(t), print(t)))
        if a.out:
            open(a.out, "w").write("\n".join(lines) + "\n")
        if not opts:
            print("no command-line option table found"); return 1
    elif a.cmd == "spc-skeleton":
        from . import spcskel
        if not spcskel.extract(a.cpu, a.outdir):
            print("no skeleton records found"); return 1
        gpu = a.cpu[:-len("cpu.spc")] + "gpu.spc" if a.cpu.lower().endswith("cpu.spc") else None
        if gpu and os.path.exists(gpu):
            if not spcskel.extract_skinned(a.cpu, gpu, a.outdir):
                print("no skinned model found (the .gpu.spc was read, but no model record has weights + bone palettes)")
        else:
            print("no .gpu.spc next to the .cpu.spc: skeletons only, no skinned mesh")
    elif a.cmd == "wii2pc":
        from . import wii2pc, wii2pcfull
        try:
            args = (open(a.donor_zif, "rb").read(), open(a.donor_zig, "rb").read(), open(a.sif, "rb").read(), open(a.sig, "rb").read())
            z, g, rep = wii2pcfull.convert(*args, anims=a.anims) if a.full else wii2pc.convert(*args)
        except ValueError as ex:
            print("error:", ex); return 1
        for line in rep:
            print(" ", line)
        open(a.out_zif, "wb").write(z); open(a.out_zig, "wb").write(g)
        print("wrote %s (%d bytes), %s (%d bytes)" % (a.out_zif, len(z), a.out_zig, len(g)))
    elif a.cmd == "lod-lock":
        from . import lodlock
        trees = {int(x) for x in a.trees.split(",")} if a.trees else None
        out, n = lodlock.lock_lod(open(a.model, "rb").read(), trees)
        open(a.out, "wb").write(out)
        print("%d LOD branch(es) changed -> %s" % (n, a.out))
    elif a.cmd == "mii-colour":
        from . import miicolour
        out, n = miicolour.set_colour(open(a.zif, "rb").read(), open(a.zig, "rb").read(), a.rgb, index=a.index)
        open(a.out_zif, "wb").write(out)
        print("wrote", a.out_zif)
    elif a.cmd == "sif-retexture":
        from . import sifwiiimport
        try:
            sifwiiimport.retexture(a.sif, a.sig, a.out_sif, a.out_sig, a.tree, a.texture, a.only_from)
        except (ValueError, OSError, struct.error) as e:
            print("error:", e)
            return 1
    elif a.cmd == "stz-strings-into":
        from . import stzstrings
        stzstrings.strings_into(a.base, a.source, a.out)
    elif a.cmd == "sif-cutout":
        from . import sifwiicutout
        try:
            sifwiicutout.cutout(a.sif, a.sig, a.out_sif, a.out_sig, a.texture, a.mode)
        except (ValueError, OSError, struct.error) as e:
            print("error:", e)
            return 1
    elif a.cmd == "sif-import":
        from . import sifwiiimport
        try:
            from . import sifpc
            if sifpc.is_le_fore(_read(a.sif)):
                from . import sifmobileimport as sifwiiimport      # mobile (iOS / Android) files
            n = sifwiiimport.import_obj(a.sif, a.sig, a.folder, a.out_sif, a.out_sig, a.all_lods, log=print)
        except ValueError as ex:
            print("error:", ex); return 1
        print("%d vertex attribute(s) rewritten -> %s, %s" % (n, a.out_sif, a.out_sig))
    elif a.cmd in ("model-tex-info", "model-tex-export", "model-tex-import"):
        from . import modeltex
        ext = os.path.splitext(a.info)[1]
        try:
            if a.cmd == "model-tex-info":
                plat, ents, _ = modeltex.load(_read(a.info), _read(a.gpu), a.platform, ext)
                print("\n".join(modeltex.info_lines(ents, plat)))
            elif a.cmd == "model-tex-export":
                n = modeltex.export(_read(a.info), _read(a.gpu), a.outdir, a.platform, ext, log=print)
                print("exported %d textures to %s" % (n, os.path.join(a.outdir, "textures")))
            else:
                n = modeltex.import_files(a.info, a.gpu, a.folder, a.out, a.platform, a.force, log=print)
                print("%d texture(s) replaced -> %s" % (n, a.out))
        except (modeltex.ModelTexError, ValueError, OSError) as e:
            print("error:", e)
            return 1
    elif a.cmd == "pc2wii":
        from . import wiiwrite
        try:
            nsif, nsig, rep = wiiwrite.convert(_read(a.pc_zif), _read(a.pc_zig), _read(a.wii_sif), _read(a.wii_sig),
                                               a.lod_shift, a.tolerance, not a.no_new_blends)
        except (ValueError, OSError, struct.error) as e:
            print("error:", e)
            return 1
        print("\n".join(rep))
        for name, data in ((a.out_sif, nsif), (a.out_sig, nsig)):
            with open(name, "wb") as fh:
                fh.write(data)
        print("wrote %s and %s" % (a.out_sif, a.out_sig))
    elif a.cmd == "swu-info":
        from . import swu
        pkg = swu.Package(_read(a.cpu), _read(a.gpu))
        print("%d records" % len(pkg.records))
        for r in pkg.of_type(swu.TEXTURE):
            t = pkg.texture_info(r)
            print("  texture %-40s %dx%d %s mips %d" % (pkg.name(r).split("/")[-1][:40], t["w"], t["h"], swu.FMT_NAMES.get(t["fmt"], hex(t["fmt"])), t["mips"]))
        for r in pkg.of_type(swu.MODEL):
            m = pkg.model(r)
            print("  model   %-40s %d primitives, %d triangles" % (m.name.split("|")[-1][:40], len(m.prims), sum(p["nidx"] // 3 for p in m.prims)))
    elif a.cmd == "swu-tex-export":
        from . import swu
        try:
            n = swu.export_textures(a.cpu, a.gpu, a.outdir, log=print)
        except (swu.SwuError, OSError, struct.error) as e:
            print("error:", e)
            return 1
        print("%d textures -> %s (edit them, keep the size, then swu-tex-import)" % (n, a.outdir))
    elif a.cmd == "swu-tex-import":
        from . import swu
        try:
            n = swu.import_textures(a.cpu, a.gpu, a.folder, a.out_gpu, log=print)
        except (swu.SwuError, OSError, struct.error) as e:
            print("error:", e)
            return 1
        print("replaced %d textures, wrote %s (use it together with the original .cpu.swu)" % (n, a.out_gpu))
    elif a.cmd == "track-lighting":
        from . import tracklight
        try:
            tracklight.run(a.file, a.out_json)
        except ValueError as ex:
            print("note:", ex)
        if a.gpu:
            n = tracklight.materials_csv(a.file, a.gpu, a.out_json + ".materials.csv", a.file.lower().endswith(".zif"))
            print("%d material(s) -> %s.materials.csv" % (n, a.out_json))
    elif a.cmd == "sif-copy-forest":
        from . import sifcopyforest
        try:
            sifcopyforest.run(a.sif, a.donor_sif, a.out_sif, set(a.forest or ["vehiclelights.Forest"]), log=print, replace=a.replace)
        except (ValueError, OSError, struct.error) as e:
            print("error:", e)
            return 1
    elif a.cmd == "track-studio":
        from . import trackstudio_gui
        trackstudio_gui.main([a.track] if a.track else [])
    elif a.cmd == "wii-track-data":
        from . import wiitrackdata
        sig = a.sig or os.path.splitext(a.sif)[0] + (".zig" if a.sif.lower().endswith(".zif") else ".sig")
        try:
            wiitrackdata.run(a.sif, sig, a.out, log=print)
        except (ValueError, OSError, struct.error) as e:
            print("error:", e)
            return 1
    elif a.cmd == "mobile-track-data":
        from . import wiitrackbuild
        out = a.out or os.path.splitext(a.sif)[0] + "_trackdata"
        try:
            wiitrackbuild.mobile_track_data(_read(a.sif), _read(a.sig), out, a.scale, a.mountains, a.reverse, log=print)
        except (ValueError, OSError, wiitrackbuild.MT.TrackError) as ex:
            print("error:", ex)
            return 1
    elif a.cmd == "track-collision-import":
        from . import trackedit
        try:
            trackedit.import_collision(a.track, a.obj, a.out, a.scale)
        except (ValueError, OSError) as ex:
            print("error:", ex)
            return 1
    elif a.cmd == "track-camera-import":
        from . import trackedit
        try:
            trackedit.import_cameras(a.track, None if a.cameras == "-" else a.cameras, a.out, zig_path=a.zig)
        except (ValueError, OSError, KeyError) as ex:
            print("error:", ex)
            return 1
    elif a.cmd == "track-trak-v8":
        from . import trackedit
        try:
            trackedit.convert_trak_v8(a.track, a.out)
        except (ValueError, OSError, KeyError) as ex:
            print("error:", ex)
            return 1
    elif a.cmd == "spc-extract":
        from . import spc
        spc.extract(a.cpu, a.gpu, a.outdir)
    elif a.cmd == "stz-retailize":
        from . import retailize
        try:
            retailize.retailize(a.base, a.arcade, a.out, translate=not a.no_translate, donors=a.donor)
        except Exception as ex:
            print("error:", ex)
            return 1
    elif a.cmd == "characterbio-template":
        from . import biotemplate
        os.makedirs(a.outdir, exist_ok=True)
        try:
            for kind, fn, name in (("PC", biotemplate.build_pc, "characterbio_template_EN.stz"), ("Wii", biotemplate.build_wii, "Characterbio_Template_EN.stz")):
                print(kind + ":")
                fn(a.donors, os.path.join(a.outdir, kind + "_" + name) if False else os.path.join(a.outdir, kind, name) if os.makedirs(os.path.join(a.outdir, kind), exist_ok=True) is None else "")
        except Exception as ex:
            print("error:", ex)
            return 1
    elif a.cmd == "spc-import":
        from . import spc
        try:
            spc.import_obj(a.cpu, a.gpu, a.obj, a.out_cpu, a.out_gpu)
        except Exception as ex:
            print("error:", ex)
            return 1
    elif a.cmd in ("spc-replace-model", "spc-texture"):
        import tempfile
        from . import spc
        kv = lambda lst: dict(x.split("=", 1) for x in lst)
        try:
            if a.cmd == "spc-replace-model":
                tex = kv(a.tex)
                tmp = (a.out_cpu + ".tmp", a.out_gpu + ".tmp") if tex else (a.out_cpu, a.out_gpu)
                spc.replace_character(a.cpu, a.gpu, a.obj, tmp[0], tmp[1], mat_map=kv(a.map))
                if tex:
                    spc.replace_textures(tmp[0], tmp[1], tex, a.out_cpu, a.out_gpu)
                    os.remove(tmp[0])
                    os.remove(tmp[1])
            else:
                spc.replace_textures(a.cpu, a.gpu, kv(a.tex), a.out_cpu, a.out_gpu)
        except Exception as ex:
            print("error:", ex)
            return 1
    elif a.cmd == "track-camera-forest":
        from . import trackedit
        try:
            trackedit.import_camera_forest(a.zif, a.zig, a.x360_zif, a.x360_zig, a.out_zif, a.out_zig)
        except Exception as ex:
            print("error:", ex)
            return 1
    elif a.cmd == "track-lap-import":
        from . import trackedit
        try:
            if a.folder.lower().endswith(".obj"):
                trackedit.import_racing_line(a.track, a.folder, a.out)
            else:
                trackedit.import_lap(a.track, a.folder, a.out)
        except (ValueError, OSError, KeyError) as ex:
            print("error:", ex)
            return 1
    elif a.cmd == "mobile-to-wii-track":
        from . import wiitrackbuild
        if a.road_regex:
            import re as _re
            wiitrackbuild.MT.ROAD = _re.compile(a.road_regex)
        try:
            o, g = wiitrackbuild.convert(_read(a.sif), _read(a.sig), _read(a.donor_sif) if a.donor_sif else None, _read(a.donor_sig) if a.donor_sig else None, scale=a.scale, ratio=a.ratio, max_tex=a.max_tex,
                                         mountains=a.mountains, reverse=a.reverse, keep_anim=not a.no_camera_anim, barriers=not a.no_barriers, flip=a.flip_direction, grid_ahead=(20.0 if a.grid_ahead else None), shade=a.vertex_shading, split=a.split_models, road_only=a.road_only, road_width=a.road_width, smooth_line=a.smooth_line, uv_fract=a.uv_fract, log=print)
        except (ValueError, wiitrackbuild.MT.TrackError) as ex:
            print("error:", ex)
            return 1
        open(a.out_sif, "wb").write(o)
        open(a.out_sig, "wb").write(g)
        print("wrote %s (%d bytes), %s (%d bytes)" % (a.out_sif, len(o), a.out_sig, len(g)))
    elif a.cmd == "star-extract":
        from . import starfile
        try:
            starfile.extract(a.star, a.outdir, log=print)
        except (starfile.StarError, OSError, struct.error, ValueError) as e:
            print("error:", e)
            return 1
    elif a.cmd == "star-import-text":
        from . import starfile
        try:
            starfile.import_strings(a.star, a.table, a.txt, a.out_star, log=print)
        except (starfile.StarError, OSError, struct.error, ValueError) as e:
            print("error:", e)
            return 1
    elif a.cmd == "swu-import-obj":
        from . import swu, swuimport
        try:
            swuimport.import_obj(a.cpu, a.gpu, a.obj, model=a.model, out_prefix=a.out_prefix, fit=a.fit, log=print, mapping=a.map)
        except (swu.SwuError, ValueError, OSError, struct.error, AssertionError) as e:
            print("error:", e)
            return 1
    elif a.cmd == "swu-import-fbx":
        from . import swu, swuimport
        try:
            swuimport.import_fbx(a.cpu, a.gpu, a.fbx, model=a.model, out_prefix=a.out_prefix, fit=not a.no_fit, log=print)
        except (swu.SwuError, ValueError, OSError, struct.error) as e:
            print("error:", e)
            return 1
    elif a.cmd == "swu-extract":
        from . import swu
        try:
            nt, nm = swu.extract(a.cpu, a.gpu, a.outdir, log=print)
        except (swu.SwuError, OSError, struct.error) as e:
            print("error:", e)
            return 1
        print("%d textures, %d models -> %s" % (nt, nm, a.outdir))
    elif a.cmd == "pc2wii-new":
        from . import wiinew
        try:
            nsif, nsig, rep = wiinew.build(_read(a.pc_zif), _read(a.pc_zig), _read(a.donor_sif), _read(a.donor_sig),
                                           a.ratio, a.max_tex, a.max_recipes, a.keep_alpha, log=print, mode=a.mode)
        except (ValueError, OSError, struct.error) as e:
            print("error:", e)
            return 1
        print("\n".join(rep))
        for name, data in ((a.out_sif, nsif), (a.out_sig, nsig)):
            with open(name, "wb") as fh:
                fh.write(data)
        print("wrote %s and %s" % (a.out_sif, a.out_sig))
    elif a.cmd == "ps3-decompress":
        from . import ps3z
        data = ps3z.decompress(_read(a.file))
        with open(a.out, "wb") as fh:
            fh.write(ps3z.with_length_prefix(data) if a.prefix else data)
        print("wrote %s (%d bytes)" % (a.out, len(data) + (4 if a.prefix else 0)))
    elif a.cmd == "pc2ps3-tex":
        from . import ps3z, zif as zifmod
        try:
            nz, ng = zifmod.pc_to_ps3_textures(_read(a.ps3_zif), _read(a.ps3_zig), _read(a.pc_zif), _read(a.pc_zig), log=print)
        except (ValueError, ps3z.Ps3zError) as e:
            print("error:", e)
            return 1
        os.makedirs(a.outdir, exist_ok=True)
        zn, gn = os.path.basename(a.ps3_zif), os.path.basename(a.ps3_zig)
        for name, data in ((zn, nz), (gn, ng)):
            with open(os.path.join(a.outdir, name), "wb") as fh:
                fh.write(data)
            print("wrote", os.path.join(a.outdir, name), len(data))
            if a.compress:
                with open(os.path.join(a.outdir, name + ".compressed"), "wb") as fh:
                    fh.write(ps3z.compress(data))
    elif a.cmd == "sif-info":
        try:
            print("\n".join(sif.info_lines(sif.load(_read(a.zif), _read(a.zig), platform=a.platform))))
        except ValueError as e:
            print("error:", e)
            return 1
    elif a.cmd == "sif-export":
        try:
            model = sif.load(_read(a.zif), _read(a.zig), platform=a.platform)
        except ValueError as e:
            print("error:", e)
            return 1
        name = os.path.splitext(os.path.basename(a.zif))[0]
        files = sif.export_obj(model, a.outdir, name, tree=a.tree, all_lods=a.all_lods, log=print, scale=a.scale)
        print("%d OBJ file(s) written to %s" % (len(files), a.outdir))
    elif a.cmd == "sp3-info":
        print(sp3.info(_read(a.cpu)))
    elif a.cmd == "sp3-import":
        try:
            data, n = sp3.import_textures(_read(a.cpu), _read(a.gpu), a.folder, log=print)
        except sp3.Sp3Error as e:
            print("error:", e)
            return 1
        with open(a.out, "wb") as fh:
            fh.write(data)
        print("replaced %d texture(s); wrote %s (%d bytes, same size as the original)" % (n, a.out, len(data)))
    elif a.cmd == "sp3-extract":
        cpu, gpu = _read(a.cpu), _read(a.gpu)
        n = sp3.extract_textures(cpu, gpu, os.path.join(a.outdir, "textures"), log=print)
        print("%d textures written to %s" % (n, os.path.join(a.outdir, "textures")))
        with open(os.path.join(a.outdir, "assets.txt"), "w") as fh:
            fh.write(sp3.inventory(cpu))
        print("asset list written to", os.path.join(a.outdir, "assets.txt"))
        k = sp3.export_points(cpu, os.path.join(a.outdir, "model_points"))
        print("%d vertex point-cloud files (positions only, triangles not decoded yet) in %s" % (k, os.path.join(a.outdir, "model_points")))
    elif a.cmd == "ps3-compress":
        from . import ps3z
        data = ps3z.strip_length_prefix(_read(a.file))
        out = ps3z.compress(data)
        with open(a.out, "wb") as fh:
            fh.write(out)
        print("wrote %s (%d bytes)" % (a.out, len(out)))
    elif a.cmd == "ps3-extract":
        from . import zif
        n = zif.ps3_extract(_read(a.zif), _read(a.zig), a.outdir, log=print)
        print("extracted %d textures to %s" % (n, a.outdir))
    elif a.cmd == "stz-import":
        f = stz.StzFile.parse(_read(a.file))
        if a.textures:
            print("replaced %d textures" % ops.import_texture_dir(f, a.textures, log=print))
        if a.strings:
            _, text = ops.open_stz_objects(f)
            n = ops.apply_strings([t for _, t in text], ops.load_strings(a.strings))
            if n:
                f.mark_dirty()
            print("changed %d strings" % n)
        with open(a.out, "wb") as fh:
            fh.write(f.build())
        print("wrote", a.out)
    elif a.cmd == "was-info":
        w = was.WasFile.parse(_read(a.file))
        print("channels   :", w.num_channels)
        print("sample rate:", w.sample_rate, "Hz")
        print("samples    :", w.sample_count, "(%.2f s)" % w.duration)
        print("interleave : 0x%x" % w.interleave)
        print("loop flag  :", w.loop_flag)
        print("--- header fields (the first three are not fully understood) ---")
        print("field 0x04 : 0x%x (%d)" % (w.field04, w.field04))
        print("field 0x0c : 0x%x (%d)" % (w.field0c, w.field0c))
        print("reserved   : %s" % w.reserved.hex())
        print("bytes/chan : %d  (0x%x)" % (len(w.channels[0].data), len(w.channels[0].data)))
        print("loop start/end/cur : 0x%x 0x%x 0x%x   format %d" % (w.loop_start, w.loop_end, w.cur_addr, w.fmt))
        print("tail bytes (per-channel header after loop data): %s" % w.channels[0].header_tail.hex())
    elif a.cmd == "was2wav":
        w = was.WasFile.parse(_read(a.file))
        out = a.out or os.path.splitext(a.file)[0] + ".wav"
        wavio.write_wav(out, w.decode_pcm(), w.sample_rate)
        print("wrote", out)
    elif a.cmd == "wav2was":
        tpl = was.WasFile.parse(_read(a.template)) if a.template else None
        rate = a.rate
        if rate is None and tpl is not None and not a.keep_rate:
            rate = tpl.sample_rate
        w = ops.wav_to_was(a.wav, template=tpl, rate=rate, keep_rate=a.keep_rate)
        if a.f04 is not None:
            w.field04 = a.f04
        if a.f0c is not None:
            w.field0c = a.f0c
        with open(a.out, "wb") as fh:
            fh.write(w.build())
        print("wrote %s (%d ch, %d Hz, %.1f s)" % (a.out, w.num_channels, w.sample_rate, w.duration))
    elif a.cmd == "msa-info":
        print(msa.info(_read(a.file)))
    elif a.cmd == "msa2wav":
        pcm, sr = msa.msa_to_pcm(_read(a.file))
        out = a.out or os.path.splitext(a.file)[0] + ".wav"
        wavio.write_wav(out, pcm, sr)
        print("wrote", out)
    elif a.cmd == "wav2msa":
        tpl = _read(a.template) if a.template else None
        try:
            data = msa.wav_to_msa(a.wav, template=tpl, codec=a.codec, out_rate=a.rate)
        except msa.MsaError as e:
            print("error:", e)
            return 1
        with open(a.out, "wb") as fh:
            fh.write(data)
        print("wrote", a.out)
    elif a.cmd == "guess-names":
        from . import hashguess
        if not (a.hashes or a.xpac or a.hash_file):
            print("give some hashes, --hash-file or --xpac")
            return 1
        lines = []
        def _o(t):
            lines.append(t)
            print(t)
        hashguess.run(hashes=a.hashes, xpac_paths=a.xpac, hash_files=a.hash_file, from_files=a.from_files, word_files=a.words, folders=a.folder,
                      roots=tuple(x.strip() for x in a.root.split(",") if x.strip()), depth=a.depth,
                      exts=[x.strip() if x.strip().startswith(".") or not x.strip() else "." + x.strip() for x in a.ext.split(",")] if a.ext else None,
                      wide=a.wide, out=_o)
        if a.out:
            open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
            print("wrote", a.out)
    elif a.cmd in ("xpac-info", "xpac-extract", "xpac-pack"):
        from . import xpac
        try:
            if a.cmd == "xpac-info":
                print(xpac.info_file(a.file))
            elif a.cmd == "xpac-extract":
                n, skipped = xpac.unpack_file(a.file, a.outdir, log=print)
                print("extracted %d file(s) to %s" % (n, a.outdir) + ("  (%d entries are outside this file)" % skipped if skipped else ""))
            else:
                n = xpac.pack_file(a.folder, a.out)
                print("wrote %s (%d bytes)" % (a.out, n))
        except xpac.XpacError as e:
            print("error:", e)
            return 1
    elif a.cmd == "wii-riivolution":
        from . import riivolution
        try:
            riivolution.build(a.modfolder, a.outdir, a.name, a.game, a.memory, not a.no_copy, a.per_file)
        except riivolution.RiivError as e:
            print("error:", e)
            return 1
    elif a.cmd == "packres-info":
        from . import packres
        try:
            print("\n".join(packres.info(a.file)))
        except packres.PackError as e:
            print("error:", e)
            return 1
    elif a.cmd == "packres-extract":
        from . import packres
        try:
            n = packres.extract(a.file, a.outdir, a.only)
        except packres.PackError as e:
            print("error:", e)
            return 1
        print("%d file(s) written to %s" % (n, a.outdir))
    elif a.cmd == "file-cut":
        from . import xpac
        n = xpac.cut(a.file, a.out, a.mb, a.start_mb, a.tail)
        print("wrote %s (%d bytes)" % (a.out, n))
    elif a.cmd == "bnk-retime":
        from . import bnkfix, wem
        w = wem.parse(_read(a.wem))
        ms = w.sample_count * 1000.0 / w.rate
        print("new audio length %.3f ms" % ms)
        if os.path.isdir(a.bank):
            os.makedirs(a.out, exist_ok=True)
            n = 0
            for root, _d, files in os.walk(a.bank):
                for fn in sorted(files):
                    if fn.lower().endswith(".bnk"):
                        try:
                            data, rep = bnkfix.retime(_read(os.path.join(root, fn)), a.source_id, ms, a.keep_trims)
                        except bnkfix.BnkError:
                            continue
                        rel = os.path.relpath(os.path.join(root, fn), a.bank)
                        dst = os.path.join(a.out, rel)
                        os.makedirs(os.path.dirname(dst), exist_ok=True)
                        with open(dst, "wb") as fh:
                            fh.write(data)
                        print("%s:" % rel)
                        for r in rep:
                            print("  " + r)
                        n += 1
            if not n:
                print("error: no bank in that folder references sound %d" % a.source_id)
                return 1
        else:
            try:
                data, rep = bnkfix.retime(_read(a.bank), a.source_id, ms, a.keep_trims)
            except bnkfix.BnkError as e:
                print("error:", e)
                return 1
            with open(a.out, "wb") as fh:
                fh.write(data)
            print("\n".join(rep))
    elif a.cmd in ("wem-info", "wem2wav", "wem2ogg", "wem-endian", "wem-seektable"):
        from . import wem
        try:
            if a.cmd == "wem-seektable":
                if os.path.isdir(a.file):
                    outdir = a.out or os.path.join(a.file, "with_seektable")
                    os.makedirs(outdir, exist_ok=True)
                    n = bad = 0
                    for fn in sorted(os.listdir(a.file)):
                        if fn.lower().endswith(".wem"):
                            try:
                                open(os.path.join(outdir, fn), "wb").write(wem.add_seek_table(_read(os.path.join(a.file, fn)), a.granularity, a.force))
                                n += 1
                            except wem.WemError as e:
                                bad += 1
                                print("skipped %s: %s" % (fn, e))
                    print("processed %d file(s), %d skipped -> %s" % (n, bad, outdir))
                else:
                    out = a.out or os.path.splitext(a.file)[0] + "_seek.wem"
                    open(out, "wb").write(wem.add_seek_table(_read(a.file), a.granularity, a.force))
                    print("wrote", out)
                return 0
            if a.cmd == "wem-endian":
                if os.path.isdir(a.file):
                    outdir = a.out or os.path.join(a.file, "converted_" + a.to)
                    os.makedirs(outdir, exist_ok=True)
                    n = bad = 0
                    for fn in sorted(os.listdir(a.file)):
                        if fn.lower().endswith(".wem"):
                            try:
                                open(os.path.join(outdir, fn), "wb").write(wem.swap_endian(_read(os.path.join(a.file, fn)), a.to))
                                n += 1
                            except wem.WemError as e:
                                bad += 1
                                print("skipped %s: %s" % (fn, e))
                    print("converted %d file(s), %d skipped -> %s" % (n, bad, outdir))
                else:
                    out = a.out or os.path.splitext(a.file)[0] + "_" + a.to + ".wem"
                    open(out, "wb").write(wem.swap_endian(_read(a.file), a.to))
                    print("wrote", out)
                return 0
            if a.cmd == "wem-info":
                print(wem.info(_read(a.file)))
            else:
                ext = ".wav" if a.cmd == "wem2wav" else ".ogg"
                conv = wem.wem_to_wav if a.cmd == "wem2wav" else wem.wem_to_ogg
                if os.path.isdir(a.file):
                    outdir = a.out or a.file
                    os.makedirs(outdir, exist_ok=True)
                    n = bad = 0
                    for fn in sorted(os.listdir(a.file)):
                        if fn.lower().endswith(".wem"):
                            try:
                                conv(os.path.join(a.file, fn), os.path.join(outdir, os.path.splitext(fn)[0] + ext), a.codebooks)
                                n += 1
                            except wem.WemError as e:
                                bad += 1
                                print("skipped %s: %s" % (fn, e))
                    print("converted %d file(s), %d skipped" % (n, bad))
                else:
                    out = a.out or os.path.splitext(a.file)[0] + ext
                    conv(a.file, out, a.codebooks)
                    print("wrote", out)
        except wem.WemError as e:
            print("error:", e)
            return 1
    elif a.cmd in ("akpk-info", "akpk-unpack", "akpk-pack"):
        from . import akpk
        try:
            if a.cmd == "akpk-info":
                print(akpk.info(a.file))
            elif a.cmd == "akpk-unpack":
                n = akpk.unpack(a.file, a.outdir, log=print)
                print("extracted %d file(s) to %s" % (n, a.outdir))
            else:
                n = akpk.pack(a.folder, a.out)
                print("wrote %s (%d entries)" % (a.out, n))
        except akpk.AkpkError as e:
            print("error:", e)
            return 1
    elif a.cmd == "stzpc-to-ps3":
        from . import pc2ps3stz
        try:
            data = pc2ps3stz.convert(_read(a.file))
            if a.backfill:
                data = pc2ps3stz.backfill(data, _read(a.backfill), log=print)
            if a.font_rename:
                data = pc2ps3stz.rename_fonts(data, {int(k, 0): int(v, 0) for k, v in (r.split("=") for r in a.font_rename)})
        except Exception as e:
            print("error:", e)
            return 1
        out = a.out or os.path.splitext(a.file)[0] + "_PS3.stz"
        with open(out, "wb") as fh:
            fh.write(data)
        print("wrote %s (%d bytes)" % (out, len(data)))
    elif a.cmd == "stzpc-to-x360":
        from . import pc2x360stz
        try:
            data = pc2x360stz.convert(_read(a.file), {int(k, 16): int(v, 16) for k, v in (r.split('=') for r in a.rename)} or None)
        except Exception as e:
            print("error:", e)
            return 1
        out = a.out or os.path.splitext(a.file)[0] + "_X360.stz"
        with open(out, "wb") as fh:
            fh.write(data)
        print("wrote %s (%d bytes)" % (out, len(data)))
    elif a.cmd in ("shop-unhide", "racers-unhide"):
        from . import ssrt, xpac
        buf = _read(a.file)
        shop = a.cmd == "shop-unhide"

        def fix(b):
            return ssrt.shop_unhide(b, price=a.price) if shop else ssrt.racers_unhide(b)
        try:
            if buf[:4] == b"SSRT":
                out, changed = fix(buf)
            else:
                _, ents = xpac.parse(buf)
                rep, changed = {}, []
                for h, off, size in ents:
                    b = buf[off:off + size]
                    if b[:4] != b"SSRT":
                        continue
                    try:
                        s = ssrt.Ssrt(b)
                        if shop and s.sheets[0].name == "Sheet1" or (not shop and s.sheets[0].name == "Settings"):
                            nb, ch = fix(b)
                            if ch:
                                rep[h] = nb
                                changed += ch
                    except Exception:
                        continue
                if not rep:
                    print("error: nothing to change in this .xpac")
                    return 1
                out = xpac.replace(buf, rep, log=print)
        except Exception as e:
            print("error:", e)
            return 1
        with open(a.out, "wb") as fh:
            fh.write(out)
        print("changed rows:", ", ".join(changed) or "none (already visible)")
        print("wrote", a.out)
    elif a.cmd == "batch-wav":
        wavs = ops.collect_wavs(a.inputs)
        if not wavs:
            print("error: no .wav files found")
            return 1
        ok, errs, notes = ops.batch_wav_export(
            wavs, a.outdir, a.format, a.template_dir, a.template, a.rate, a.codec,
            a.lowercase, a.keep_rate,
            progress=lambda i, n, name: print("[%d/%d] %s" % (i, n, name)))
        for m in notes:
            print("note: no template used for", m)
        for e in errs:
            print("error:", e)
        print("%d file(s) written, %d error(s)" % (len(ok), len(errs)))
        return 1 if errs else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
