"""PS3 DLC / patch .xpac archives (dlc0.xpac, patch1.xpac).

Layout (big-endian): 0x18-byte header (u32 at 0x08 = data alignment/first offset 0x800,
u32 at 0x0C = entry count), then 'count' 20-byte entries
(name hash, offset, size, size again, 0) sorted by hash. Data is 0x800-aligned.
File names are not stored (only a hash whose function is unknown), so extracted
files are named by hash with an extension guessed from the content.
"""
import json
import os
import struct

ALIGN = 0x800


class XpacError(Exception):
    pass


def guess_ext(b):
    if b[:4] == b"\0\0\0H" and len(b) >= 16:
        return ".stz"
    if b[:4] == b"SSRT":
        return ".dat"          # Sumo sheet/string tables (Resource\*.dat style)
    if b[:8] == b"smospkg2":
        return ".sbn"          # compiled scripts
    if b[:3] == b"MSF":
        return ".msa"
    if b[:5] == b"<?xml":
        return ".xml"
    if len(b) >= 8 and (b[:2] == b"\xcb\x00" or b[:2] == b"\x00\xcb"):
        e = "<" if b[:2] == b"\xcb\x00" else ">"      # .tso mission-object file: first u16 is 203 (PC little endian, X360 big endian)
        g, n = struct.unpack(e + "2H", b[2:6])
        if 0 < g < 2000 and 0 < n < 20000:
            return ".tso"
    if len(b) >= 64 and (b"vs_3_0" in b or b"ps_3_0" in b) and b"2.0." in b:
        return ".fxo"          # compiled Xbox 360 shader library (ps_3_0 / vs_3_0, Microsoft shader compiler 2.0.x)
    if b[:3] == b"\xef\xbb\xbf" or (len(b) >= 8 and b[:2] in (b"//", b"/*") ):
        return ".hlsl"
    return ".bin"


def parse(data):
    if len(data) < 0x18:
        raise XpacError("file too small")
    align, count = struct.unpack(">II", data[8:16])
    if count == 0 or count > 100000 or 0x18 + count * 20 > len(data):
        raise XpacError("not an .xpac (bad entry count %d)" % count)
    ents = []
    for i in range(count):
        h, off, size, size2, z = struct.unpack(">5I", data[0x18 + i * 20:0x2c + i * 20])
        if off + size > len(data):
            raise XpacError("entry %08X points outside the file" % h)
        ents.append((h, off, size))
    return align, ents


def info(data):
    align, ents = parse(data)
    lines = ["%d entries, alignment 0x%X" % (len(ents), align)]
    for h, off, size in ents:
        lines.append("  %08X  off=0x%08X  size=%9d  %s" % (h, off, size, guess_ext(data[off:off + 4096])))
    return "\n".join(lines)


def _inflate(raw, size):
    """Entries with flag 1 are stored as one zlib stream (usize = unpacked size, csize = stream length)."""
    import zlib
    out = zlib.decompressobj().decompress(raw)
    if len(out) != size:
        raise XpacError("compressed entry unpacks to %d bytes, expected %d" % (len(out), size))
    return out


def unpack(data, outdir, log=None):
    align, ents = parse(data)
    os.makedirs(outdir, exist_ok=True)
    man = {"alignment": align, "entries": []}
    flags = {}
    for i in range(len(ents)):
        _h, _o, _s, s2, z = struct.unpack(">5I", data[0x18 + i * 20:0x2c + i * 20])
        flags[_h] = (s2, z)
    for h, off, size in ents:
        b = data[off:off + size]
        s2, z = flags[h]
        if z == 1 and 0 < s2 <= size:
            b = _inflate(data[off:off + s2], size)
        name = "%08X%s" % (h, guess_ext(b))
        with open(os.path.join(outdir, name), "wb") as fh:
            fh.write(b)
        man["entries"].append({"hash": "%08X" % h, "file": name, "size": size, "offset": off})
        if log:
            log("%s (%d bytes)" % (name, size))
    with open(os.path.join(outdir, "xpac.json"), "w") as fh:
        json.dump(man, fh, indent=1)
    return len(ents)


def pack(folder, log=None):
    """Rebuild an .xpac from a folder written by unpack (files may be edited/resized)."""
    with open(os.path.join(folder, "xpac.json")) as fh:
        man = json.load(fh)
    align = man.get("alignment", ALIGN)
    ents = man["entries"]
    start = (0x18 + len(ents) * 20 + align - 1) // align * align
    start = max(start, align)
    table, body = {}, bytearray()
    pos = start
    # keep the original data order (by offset) so an unmodified folder rebuilds byte-identical
    for e in sorted(ents, key=lambda e: e.get("offset", 0)):
        with open(os.path.join(folder, e["file"]), "rb") as fh:
            b = fh.read()
        table[int(e["hash"], 16)] = struct.pack(">5I", int(e["hash"], 16), pos, len(b), len(b), 0)
        pad = (-len(b)) % align
        body += b + b"\0" * pad
        pos += len(b) + pad
        if log:
            log("%s -> 0x%X" % (e["file"], pos))
    head = struct.pack(">8xII8x", start, len(ents)) + b"".join(table[k] for k in sorted(table))
    return head + b"\0" * (start - len(head)) + bytes(body)


def replace(data, replacements, log=None):
    """Return a new .xpac with the given entries replaced: {hash (int): bytes}. Everything else stays byte-identical."""
    import tempfile
    align, ents = parse(data)
    known = {h for h, _, _ in ents}
    for h in replacements:
        if h not in known:
            raise XpacError("no entry %08X in this .xpac" % h)
    with tempfile.TemporaryDirectory() as td:
        unpack(data, td)
        with open(os.path.join(td, "xpac.json")) as fh:
            man = json.load(fh)
        for e in man["entries"]:
            h = int(e["hash"], 16)
            if h in replacements:
                with open(os.path.join(td, e["file"]), "wb") as fh:
                    fh.write(replacements[h])
                if log:
                    log("replaced %s" % e["file"])
        return pack(td)


# ----------------------------------------------------------------------------------------------------------------------
# File based versions: the archive is never loaded as a whole (the Xbox 360 packfile.xpac is about 2 GB).
CHUNK = 16 * 1024 * 1024


def read_table(fh, file_size, full=False):
    """-> (endian '>' or '<', data start, [(hash, offset, size)]).  The header field at 0x08 is the offset of the first
    data (0x800 for small archives, 0x5800 for the Xbox 360 packfile: the entry table rounded up to 0x800); data is
    0x800-aligned.  Entries that point past the end of the file (a cut sample) are still listed; check offset + size
    against file_size."""
    fh.seek(0)
    head = fh.read(0x18)
    if len(head) < 0x18:
        raise XpacError("file too small")
    last = None
    for en in (">", "<"):
        start, count = struct.unpack(en + "II", head[8:16])
        if not (0 < count <= 200000 and start % 0x100 == 0 and 0x18 + count * 20 <= start <= 0x1000000):
            last = last or "bad header (count %d, data start 0x%X)" % (count, start)
            continue
        fh.seek(0x18)
        raw = fh.read(count * 20)
        if len(raw) < count * 20:
            last = "the entry table is cut off"
            continue
        ents = []
        extra = {}
        for i in range(count):
            h, off, size, s2, z = struct.unpack(en + "5I", raw[i * 20:i * 20 + 20])
            ents.append((h, off, size))
            extra[h] = (s2, z)
        ok = sum(1 for h, off, size in ents if off >= start and off % ALIGN == 0)
        if ok >= max(1, count * 9 // 10):
            if full:
                return en, start, ents, extra
            return en, start, ents
        last = "entry offsets do not look right"
    raise XpacError("not an .xpac (%s)" % last)


def info_file(path):
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        en, start, ents = read_table(fh, size)
        lines = ["%s-endian, %d entries, data starts at 0x%X, file size %d, %d named" % ("big" if en == ">" else "little", len(ents), start, size, len(set(h for h, _o, _s in ents) & set(racer_names(fh, ents, en, size))))]
        named = racer_names(fh, ents, en, size)
        exact = exact_names(ents)
        for h, off, sz in sorted(ents, key=lambda e: (e[0] not in named, named.get(e[0], ""), e[0])):
            tail = ""
            if off + sz > size:
                tail = "  (beyond the end of this file)"
                kind = ""
            else:
                fh.seek(off)
                kind = guess_ext(fh.read(4096))
            nm = named.get(h)
            label = ("%s%s" % (nm, "" if h in exact else "  (name guessed from the content)")) if nm else "(unknown)"
            lines.append("  %08X  off=0x%08X  size=%9d  %-5s %s%s" % (h, off, sz, kind, label, tail))
    return "\n".join(lines)


KNOWN_RACERS = ["MechaSonic", "AiAi", "AlexKidd", "Amy", "Avatar", "Banjo", "BDJoe", "Beat", "BigTheCat", "BillyHatcher", "BonanzaBrothers",
                "ChuChuRocket", "Eggman", "HouseOfTheDead", "JackyBryant", "Knuckles", "Mii", "OpaOpa", "RyoBike", "RyoForklift",
                "Samba", "Shadow", "SonicCar", "Tails", "Ulala"]


KNOWN_FX = ["AiAi_FX", "Alex_FX", "Amy_FX", "BDJoe_FX", "Beat_FX", "BigTheCat_FX", "BillyHatcher_FX", "Bonanza_FX", "ChuChu_FX",
            "Common_FX", "Common_Trail", "Eggman_FX", "Jacky_FX", "Knuckles_FX", "Ryo_FX", "Samba_FX", "Shadow_FX", "SonicCar_FX",
            "Tails_FX", "TrackMarks", "Ulala_FX", "Zobio_FX", "Zobio_VFX"]


def name_hash(path):
    """The game's file-name hash (found in the Xbox 360 default.xex): the path upper-cased, '/' turned into '\\', then
    h = h*131 + char over the characters from the LAST to the FIRST (32 bit)."""
    h = 0
    for c in reversed(path.upper().replace("/", "\\").encode("latin-1", "replace")):
        h = (h * 131 + c) & 0xFFFFFFFF
    return h


_TRACKS = ["billyhatcher", "casinopark", "finalfortress", "houseofthedead", "jetsetradio", "samba", "seasidehill", "smb"]
_ARENAS = ["HOTD_Arena", "SeasideHill_Arena", "MonkeyBall_Arena", "HOTD_Arena_4p", "SeasideHill_Arena_4p", "MonkeyBall_Arena_4p", "RouletteTest",
           "Particle_TestTrack", "Programmer_Track", "DoomEggZone_Dlc", "DoomEggZone_Dlc_4p"]
_ROOT = "game:\\Resource\\"


_CARS = ["AIAI", "ALEXKIDD", "AMY", "BDJOE", "BEAT", "BIG", "BILLY_HATCHER", "BONANZA", "CHUCHU_ROCKET", "EGGMAN", "HOUSEOFTHEDEAD",
         "JACKY_BRYANT", "KNUCKLES", "MII", "MSonic", "OPAOPA", "RYO_BIKE", "RYO_FL", "SAMBA", "SHADOW", "SONICCAR", "TAILS", "ULALA"]
_VO = ["AIAI", "ALEX", "AMIGO", "AMY", "BDJOE", "BEAT", "BIG", "BILLY", "BONANZA", "CHUCHU", "EGGMAN", "HOTD", "JACKY", "KNUCKLES",
       "OPAOPA", "RYO", "SHADOW", "SONIC", "TAILS", "ULALA", "BANJO", "MSonic"]


_REVENGE = ["AIAI", "ALEXKIDD", "AMY", "AVATAR", "BANJO", "BDJOE", "BEAT", "BIGTHECAT", "BILLYHATCHER", "BONANZA", "CHUCHU_ROCKET",
            "EGGMAN", "GENERIC", "HOUSEOFTHEDEAD", "JACKY_BRYANT", "KNUCKLES", "MII", "OPAOPA", "RYO_FL", "RYOBIKE", "SAMBA", "SHADOW",
            "SONICCAR", "TAILS", "ULALA"]


_TRACKS_AUDIO = ["ALLSURFACES", "BHE", "BHH", "BHM", "CPE", "CPH", "CPM", "EVENTS", "FFE", "FFH", "FFM", "HDA", "HDE", "HDH", "HDM", "JSE",
                 "JSH", "JSM", "SAE", "SAH", "SAM", "SHA", "SHE", "SHH", "SHM", "SMA", "SME", "SMH", "SMM", "DEZ"]
_AAE = ["AAEList", "AiAi", "AlexKidd", "Amy", "Avatar", "Banjo", "BDJoe", "Beat", "BHH", "BigTheCat", "BillyHatcher", "BonanzaBrothers",
        "ChuChuRocket", "CPE", "CPH", "CPM", "DEZ", "Eggman", "HDM", "HouseoftheDead", "JackyBryant", "Knuckles", "MechaSonic", "Mii", "OpaOpa", "RyoBike",
        "RyoForklift", "SAH", "Samba", "Shadow", "SHE", "SME", "SMH", "SMM", "SonicCar", "Tails", "TKCOMM", "Ulala"]


def _audio_names():
    """Audio/cars (engine + sound tables of every vehicle) and Audio/chvo (voice tables), as written in the game's folder."""
    out = ["cars/COMMON.xml", "cars/COMMON.abc", "cars/TRAFFIC.xml", "cars/TRAFFIC.abc", "chvo/INTROVO.xml"]
    for n in _CARS:
        for sfx in ("", "_RED", "_RED2"):
            for e in (".xml", ".abc"):
                out.append("cars/" + n + sfx + e)
    for n in ("AVATAR", "BANJO"):
        for sfx in ("", "_RED", "_RED2"):
            for e in (".xml", ".abc"):
                out.append("cars/" + n + sfx + e)
    out += ["chvo/%s_VO.xml" % n for n in _VO]
    for n in ("Audience", "Collision", "FE", "Hud", "Mission", "Weapons"):
        out += ["sfx/%s.xml" % n, "sfx/%s.abc" % n]
    for n in _TRACKS_AUDIO:
        out += ["tracks/%s.xml" % n, "tracks/%s.abc" % n]
    for n in ("COM_EN2", "COM_ENG", "COM_FRE", "COM_GER", "COM_ITA", "COM_JAP", "COM_SPA"):
        out += ["com/%s.xml" % n, "com/%s.abc" % n]
    out += ["AAELists/%s.axml" % n for n in _AAE]
    for n in _REVENGE:
        out += ["sfx/revenge/%s.xml" % n, "sfx/revenge/%s.abc" % n]
    return out


_SHADERS = ["CompositeFrameBuffer.hlsl", "copy.hlsl", "gaussian_blur_1_pass.hlsl", "highlight.hlsl", "Plant1.hlsl",
            "radial_blur_depthtested.hlsl", "screenOverlay.hlsl", "snow.hlsl", "write_alpha.hlsl"]


def _candidates():
    """(full game path, name inside the extracted folder) for every file name known so far."""
    c = []
    for n in KNOWN_RACERS:
        for e in (".zif", ".zig"):
            c.append((_ROOT + "Racers\\" + n + e, "Racers/" + n + e))
    for n in KNOWN_RACERS:
        for e in (".zif", ".zig"):
            c.append((_ROOT + "Select\\" + n + "Select" + e, "Select/" + n + "Select" + e))
    for n in KNOWN_FX:
        for e in (".zif", ".zig"):
            c.append((_ROOT + "Racers\\FX\\" + n + e, "Racers/FX/" + n + e))
    tr = ["%s_%s" % (t, d) for t in _TRACKS for d in ("easy", "medium", "hard")]
    tr += [t + "_4p" for t in list(tr)] + _ARENAS
    for n in tr:
        for e in (".zif", ".zig"):
            c.append((_ROOT + "Tracks\\" + n + e, "Tracks/" + n + e))
    for n in ["Podium", "AllGadgets", "MainMenu", "DebugLights", "Machine"]:
        for e in (".zif", ".zig"):
            c.append((_ROOT + n + e, n + e))
    for e in (".zif", ".zig"):
        c.append((_ROOT + "Tracks\\ViewerEnvironment" + e, "Tracks/ViewerEnvironment" + e))
    for e in (".zif", ".zig"):                   # Resource\Track\ (singular), not Tracks\
        c.append((_ROOT + "Track\\GenericTrack" + e, "Track/GenericTrack" + e))
    for d, names in (("global", ["global", "mixpresets"]), ("music", ["music"])):
        for n in names:
            c.append((_ROOT + "Audio\\" + d + "\\" + n + ".xml", "Audio/%s/%s.xml" % (d, n)))
    for e in _audio_names():
        c.append((_ROOT + "Audio\\" + e.replace("/", "\\"), "Audio/" + e))
    for n in ("Behaviours", "FrontEndScripts", "SetupObjects", "SuMemcardScripts", "mission_mode"):
        c.append(("game:\\Scripts\\" + n + ".sbn", "Scripts/" + n + ".sbn"))
    for n in tr:
        if not n.endswith("_4p"):
            c.append((_ROOT + "AI\\AI_" + n + ".txt", "AI/AI_" + n + ".txt"))
    for n in _SHADERS:                           # PC: Shaders folder (HLSL source)
        for pre in ("Resource\\Shaders\\", "Shaders\\", "Resource\\Shader\\"):
            c.append(("game:\\" + pre + n, "Shaders/" + n))
            c.append((pre + n, "Shaders/" + n))
    for n in ["AchievementsList.dat", "AIProfiles.dat", "EffectsParams.dat", "GadgetWeighting.dat", "ItemProfiles.dat", "MiscParams.dat",
              "MissionParams.dat", "RacerParams.dat", "RadialBlurParams.dat", "RumbleParams.dat", "SegaMiles.dat", "Shopping.dat",
              "surfacetypes.def", "TrackEvents.dat", "TrackParams.dat"]:
        c.append((_ROOT + n, n))
    return c


_LANGS = ["EN", "US", "FR", "GE", "IT", "SP", "JP"]
_HUD = ["CommonHUD_4_3", "CommonHUD", "Dust_Effect", "GPPodium", "JetSet_Tags", "MenuSelect", "RaceResults_4_3", "RaceResults",
        "SpeechBubble_4_3", "SpeechBubble", "Tutorial", "AllStar_Opa"]
_INTROS = ["Arena", "BillyHatcher", "DeathEgg", "GP", "HOTD", "JetSet", "MonkeyBall", "Music", "Music_DeathEgg", "Samba", "Sonic"]
_RESULT_CHARS = ["AiAi", "AlexKidd", "Amy", "Avatar", "Banjo", "BDJoe", "Beat", "BigTheCat", "BillyHatcher", "BonanzaBrothers", "ChuChu",
                 "Eggman", "JackyBryant", "Knuckles", "OpaOpa", "Ryo", "RyoForklift", "Samba", "Shadow", "Sonic", "Tails", "Ulala", "Zombie", "MetalSonic"]
# The language texture files (.stz) sit in game:\Resource\SumoToolResources\<folder>\.  Only the TrackIntro folder name is known
# for sure; for the other two folders the hash of the folder part (and its length) is used instead of the text.
_PREFIX_HASH = {"hud": (40, 1992278428), "results": (44, 2303099967)}


def _with_prefix(key, name):
    length, ph = _PREFIX_HASH[key]
    return (ph + pow(131, length, 1 << 32) * name_hash(name)) & 0xFFFFFFFF


def _stz_candidates():
    """(hash, name inside the extracted folder) of the language texture files."""
    c = []
    for lg in _LANGS:
        for b in _HUD:
            c.append((_with_prefix("hud", "%s_%s.stz" % (b, lg)), "SumoToolResources/Ingame/%s_%s.stz" % (b, lg)))
        for ch in _RESULT_CHARS:
            c.append((_with_prefix("results", "Race_Results_%s_%s.stz" % (ch, lg)),
                      "SumoToolResources/Characters/Race_Results_%s_%s.stz" % (ch, lg)))
        n = "DoomEggZone_Dlc_%s.stz" % lg
        c.append((name_hash(_ROOT + "SumoToolResources\\Loading\\" + n), "SumoToolResources/Loading/" + n))
        for stem in ("fe_navigator_deathegg", "fe_character_select_metalsonic", "fe_track_select_deathegg"):
            n = "%s_%s.stz" % (stem, lg)
            c.append((name_hash(_ROOT + "SumoToolResources\\" + n), "SumoToolResources/" + n))
        for i in _INTROS:
            for q in ("", "_4_3"):
                n = "Track_Intro_%s%s_%s.stz" % (i, q, lg)
                c.append((name_hash(_ROOT + "SumoToolResources\\TrackIntro\\" + n), "SumoToolResources/TrackIntro/" + n))
    return c


def _shadercache_names():
    """The per-track shader caches of the Xbox 360 build: ShaderCache/<name>~<shader count>_0.VScache / .PScache (46 vertex and 65 pixel shaders each)."""
    base = []
    for t in _TRACKS:
        for d in ("easy", "medium", "hard"):
            base += ["%s_%s" % (t, d), "%s_%s_4p" % (t, d)]
    for a in ("hotd_arena", "seasidehill_arena", "monkeyball_arena"):
        base += [a, a + "_4p"]
    base += ["podium", "frontend", "debug"]
    out = []
    for n in base:
        for k in range(0, 128):
            out.append("ShaderCache/%s~%d_0.VScache" % (n, k))
            out.append("ShaderCache/%s~%d_0.PScache" % (n, k))
    return out


def _x360_track_names():
    """Names the 360 packfile only: Tracks/<track>_<difficulty>_PCRT_SH_Data.zif/.zig and the JetSetRadio traffic model."""
    out = ["Tracks/JSR_Traffic.zif", "Tracks/JSR_Traffic.zig"]
    for t in _TRACKS:
        for d in ("easy", "medium", "hard"):
            for e in (".zif", ".zig"):
                out.append("Tracks/%s_%s_PCRT_SH_Data%s" % (t, d, e))
    return out


def exact_names(ents):
    """{hash: 'Racers/Amy.zif', ...} for the entries whose real file name is known (the hash of the game path matches)."""
    want = {h for h, _o, _s in ents}
    out = {}
    def place(rel):                          # the folders of the game: Resource\\... and Scripts\\...
        return rel if rel.startswith(("Scripts/", "ShaderCache/")) else "Resource/" + rel
    for full, rel in _candidates():
        h = name_hash(full)
        if h in want:
            out[h] = place(rel)
    for h, rel in _stz_candidates():
        if h in want:
            out[h] = place(rel)
    for rel in _x360_track_names():
        h = name_hash("game:\\Resource\\" + rel.replace("/", "\\"))
        if h in want:
            out[h] = place(rel)
    for rel in _shadercache_names():
        h = name_hash("game:\\" + rel)
        if h in want:
            out[h] = place(rel)
    for full in _x360_filenames():                # the list of game file names (Resource/...), hashed as game:\\...
        h = name_hash("game:\\" + full.replace("/", "\\"))
        if h in want and h not in out:
            out[h] = full
    return out


def _x360_filenames():
    import lzma
    p = os.path.join(os.path.dirname(__file__), "data", "x360_filenames.txt.xz")
    try:
        return lzma.open(p, "rt", encoding="latin-1").read().split("\n")
    except OSError:
        return []


def _norm(n):
    return "".join(c for c in n.lower() if c.isalnum())


def _folder_and_name(forest):
    """('Racers' | 'FX' | 'Models', exact file name) for the forest name of a model."""
    k = _norm(forest)
    for n in KNOWN_RACERS:
        if _norm(n) == k:
            return "Resource/Racers", n
    for n in KNOWN_FX:
        if _norm(n) == k:
            return "Resource/Racers/FX", n
    low = forest.lower()
    if any(t in low for t in ("fx", "trail", "trackmark")):
        return "Resource/Racers/FX", forest
    return "Models", forest


def _model_name(fh, off, size, en):
    """Forest name of a plain (u32 length + FORE) model .zif stored in the archive, or None."""
    if size < 0x40:
        return None
    fh.seek(off)
    head = fh.read(20)
    if len(head) < 20 or head[4:8] != b"FORE" or struct.unpack(en + "I", head[:4])[0] != size - 4:
        return None
    if struct.unpack(en + "I", head[16:20])[0] != 0x44332211:
        return None
    csize = struct.unpack(en + "I", head[8:12])[0]
    if not 0x40 < csize < 0x4000000 or 4 + csize > size:
        return None
    fh.seek(off + 20)
    D = fh.read(csize - 16)
    try:
        nf = struct.unpack(en + "I", D[:4])[0]
        names = []
        for i in range(min(nf, 16)):
            _h, nptr, _do, _go = struct.unpack(en + "4I", D[4 + 16 * i:20 + 16 * i])
            e = D.index(b"\0", nptr)
            names.append(D[nptr:e].decode("latin-1"))
    except (struct.error, ValueError):
        return None
    for n in names:
        if n.lower() not in ("allgadgets.forest", "") and n.lower().endswith(".forest"):
            return n[:-7]
    return None


def racer_names(fh, ents, en, size):
    """{hash: 'Racers/Name.zif' / 'FX/Name.zig' ...} for the model files in the archive (Racers, FX, Models).  The .zig of a model is
    the entry that follows its .zif in the data (the archive packs them in name order)."""
    known = exact_names(ents)
    by_off = sorted(ents, key=lambda e: e[1])
    zif_at = {}
    for h, off, sz in by_off:
        if off + sz > size:
            continue
        n = _model_name(fh, off, sz, en)
        if n:
            zif_at[h] = _folder_and_name(n)
    out = {}
    used = set()
    for i, (h, off, sz) in enumerate(by_off):
        if h not in zif_at:
            continue
        folder, name = zif_at[h]
        if (folder, name) in used:
            name = "%s_%08X" % (name, h)
        used.add((folder, name))
        out[h] = "%s/%s.zif" % (folder, name)
        if i + 1 < len(by_off) and by_off[i + 1][0] not in zif_at and sz > 0x1000:
            out[by_off[i + 1][0]] = "%s/%s.zig" % (folder, name)
    taken = set(known.values())
    out = {k: v for k, v in out.items() if k not in known and v not in taken}
    out.update(known)                       # names proven by the hash win over the ones guessed from the content
    return out


def unpack_file(path, outdir, log=None, names=True):
    """Extract an .xpac without loading it.  Entries missing from a cut sample are skipped.  Returns (extracted, skipped)."""
    size = os.path.getsize(path)
    os.makedirs(outdir, exist_ok=True)
    done = skipped = 0
    with open(path, "rb") as fh:
        en, start, ents, extra = read_table(fh, size, full=True)
        man = {"alignment": ALIGN, "start": start, "endian": en, "entries": []}
        named = racer_names(fh, ents, en, size) if names else {}
        for h, off, sz in ents:
            s2, z = extra[h]
            packed = z == 1 and 0 < s2 <= sz
            if off + (s2 if packed else sz) > size:
                skipped += 1
                continue
            fh.seek(off)
            if packed:
                try:
                    blob = _inflate(fh.read(s2), sz)
                except Exception:
                    skipped += 1
                    continue
                name = named.get(h) or "Unknown/%08X%s" % (h, guess_ext(blob[:4096]))
                os.makedirs(os.path.dirname(os.path.join(outdir, name)), exist_ok=True)
                with open(os.path.join(outdir, name), "wb") as out:
                    out.write(blob)
                man["entries"].append({"hash": "%08X" % h, "file": name, "size": sz, "offset": off, "zlib": True})
                done += 1
                if log:
                    log("%s (%d bytes, was zlib-compressed)" % (name, sz))
                continue
            first = fh.read(min(4096, sz))
            name = named.get(h) or "Unknown/%08X%s" % (h, guess_ext(first))
            os.makedirs(os.path.dirname(os.path.join(outdir, name)), exist_ok=True)
            fh.seek(off)
            left = sz
            with open(os.path.join(outdir, name), "wb") as out:
                while left:
                    b = fh.read(min(CHUNK, left))
                    if not b:
                        break
                    out.write(b)
                    left -= len(b)
            man["entries"].append({"hash": "%08X" % h, "file": name, "size": sz, "offset": off})
            done += 1
            if log:
                log("%s (%d bytes)" % (name, sz))
        if skipped:
            man["note"] = "%d entries lie outside this (cut) file and were not extracted; do not pack from this folder" % skipped
    with open(os.path.join(outdir, "xpac.json"), "w") as f:
        json.dump(man, f, indent=1)
    return done, skipped


def pack_file(folder, out_path, log=None):
    """Rebuild an .xpac from a folder written by unpack/unpack_file, writing straight to out_path."""
    with open(os.path.join(folder, "xpac.json")) as fh:
        man = json.load(fh)
    if man.get("note"):
        raise XpacError("this folder comes from a cut sample and is incomplete")
    en = man.get("endian", ">")
    align = man.get("alignment", ALIGN)
    ents = man["entries"]
    start = max((0x18 + len(ents) * 20 + align - 1) // align * align, align)
    if man.get("start", 0) > start and man["start"] % align == 0:
        start = man["start"]
    table, pos, order = {}, start, sorted(ents, key=lambda e: e.get("offset", 0))
    for e in order:
        n = os.path.getsize(os.path.join(folder, e["file"]))
        table[int(e["hash"], 16)] = struct.pack(en + "5I", int(e["hash"], 16), pos, n, n, 0)
        pos += n + (-n) % align
    head = struct.pack(en + "8xII8x", start, len(ents)) + b"".join(table[k] for k in sorted(table))
    with open(out_path, "wb") as out:
        out.write(head + b"\0" * (start - len(head)))
        for e in order:
            with open(os.path.join(folder, e["file"]), "rb") as fh:
                n = 0
                while True:
                    b = fh.read(CHUNK)
                    if not b:
                        break
                    out.write(b)
                    n += len(b)
            out.write(b"\0" * ((-n) % align))
            if log:
                log("%s" % e["file"])
    return pos


def cut(path, out_path, megabytes=32, start_mb=0, tail=False):
    """Copy 'megabytes' MB of a (huge) file, starting at start_mb (or the LAST 'megabytes' MB with tail=True), into a small sample file."""
    left = int(megabytes * 1024 * 1024)
    with open(path, "rb") as fh, open(out_path, "wb") as out:
        fh.seek(max(0, os.path.getsize(path) - left) if tail else int(start_mb * 1024 * 1024))
        while left:
            b = fh.read(min(CHUNK, left))
            if not b:
                break
            out.write(b)
            left -= len(b)
    return os.path.getsize(out_path)
