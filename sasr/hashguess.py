"""Guess the file names behind the name hashes of .xpac entries.

The game hashes a path (upper-cased, '/' read as '\\') as h = h*131 + char over the characters from the LAST to the FIRST
(32 bit).  Because the string is walked backwards, the hash of  PREFIX + SUFFIX  is

        H(SUFFIX) * 131**len(PREFIX) + H(PREFIX)          (mod 2**32)

so for a wanted hash T and a candidate PREFIX the hash the SUFFIX would need is  (T - H(PREFIX)) / 131**len(PREFIX).  That lets millions
of PREFIX x SUFFIX pairs be tested by one dictionary lookup each (meet in the middle) instead of hashing every full path.

Candidates are  ROOT + FOLDER + word [sep word] + EXT  built from word lists: the names the tool already knows, the strings of any
files you point it at (exe / xex / .dat / .sbn / .xml / ...), and your own word list.  A match is only a *candidate*: a 32-bit hash
has collisions, so check that the extension fits the content (the command prints what each entry looks like).
"""
import os
import re
import struct

import numpy as np

M = 0xFFFFFFFF

ROOTS = {
    "360": "game:\\Resource\\",      # Xbox 360 packfile / patch .xpac (game:\Resource\...)
    "pc": ".\\Resource\\",           # SASLib 'sumohash': the path is prefixed with '.\\'
    "pc0": ".\\",
    "res": "Resource\\",
    "game": "game:\\",
    "none": "",
}

FOLDERS = [
    "", "Tracks", "Track", "Racers", "Racers/FX", "Select", "Audio", "Audio/Music", "Audio/Sfx", "Audio/Voice", "Audio/Global",
    "TSOData", "Movie", "Models", "Textures", "AI", "Scripts", "Ghosts", "Loading", "Fonts", "Shaders", "Effects", "Particles",
    "Menus", "FrontEnd", "HUD", "Ingame", "Characters", "TrackIntro", "Lighting", "Cameras", "Collision", "Cars", "Items",
    "SumoToolResources", "SumoToolResources/Ingame", "SumoToolResources/Characters", "SumoToolResources/Loading",
    "SumoToolResources/TrackIntro", "SumoToolResources/Shopping", "SumoToolResources/Select",
]

EXTS = [".zif", ".zig", ".stz", ".tso", ".dat", ".xml", ".sbn", ".msa", ".was", ".txt", ".bin", ".xpac", ".usm", ".tga", ".dds",
        ".hlsl", ".fx", ".def", ".spc", ".sif", ".sig", ".wem", ".bnk", ".ogg", ".lap.gz", ".fxo", ".psh", ".vsh", ".swu", ".xuf", ""]

SUFFIX_WORDS = ["easy", "medium", "hard", "4p", "arena", "fx", "select", "intro", "en", "us", "fr", "ge", "it", "sp", "jp",
                "dlc", "lo", "hi", "low", "high", "mission", "test", "reversed", "mirror", "night", "day"]

SEPS = ["", "_", "/", "\\", " ", "-", "."]


# ---------------------------------------------------------------- hash

def path_hash(path):
    h = 0
    for c in reversed(path.upper().replace("/", "\\").encode("latin-1", "replace")):
        h = (h * 131 + c) & M
    return h


def _H(s):
    return path_hash(s)


_POW = [1]
for _i in range(1, 1024):
    _POW.append((_POW[-1] * 131) & M)
_INV131 = pow(131, -1, 1 << 32)
_IPOW = [1]
for _i in range(1, 1024):
    _IPOW.append((_IPOW[-1] * _INV131) & M)
_POW_NP = np.array(_POW, dtype=np.uint64)
_IPOW_NP = np.array(_IPOW, dtype=np.uint64)


# ---------------------------------------------------------------- word sources

def _builtin_words(wide=False):
    """The names the tool already knows (racers, tracks, HUD, languages, ...).  wide=True also adds every name of the .tso / sheet name tables."""
    from . import xpac
    out = set()
    for lst in (xpac.KNOWN_RACERS, xpac.KNOWN_FX, getattr(xpac, "_TRACKS", []), getattr(xpac, "_ARENAS", []), getattr(xpac, "_CARS", []),
                getattr(xpac, "_VO", []), getattr(xpac, "_HUD", []), getattr(xpac, "_INTROS", []), getattr(xpac, "_RESULT_CHARS", []),
                getattr(xpac, "_LANGS", [])):
        for w in lst:
            out.add(w)
    if wide:
        try:
            import json
            p = os.path.join(os.path.dirname(__file__), "data", "ssrt_names.json")
            for v in json.load(open(p)).values():
                if isinstance(v, str):
                    out.add(v)
        except Exception:
            pass
        try:
            from . import tso
            for v in tso.load_names().values():
                out.add(v if isinstance(v, str) else str(v))
        except Exception:
            pass
    return out


def words_from_files(paths):
    """Identifier-like words and path pieces found in the strings of binary / text files."""
    words, folders = set(), set()
    for p in paths:
        try:
            d = open(p, "rb").read()
        except OSError:
            continue
        for m in re.finditer(rb"[A-Za-z0-9_./\\: %-]{4,160}", d):
            s = m.group().decode("latin-1").strip()
            if ("/" in s or "\\" in s) and len(s) < 120:
                parts = [q for q in re.split(r"[/\\]", s.replace("game:", "")) if q]
                if len(parts) >= 2 and all(re.fullmatch(r"[A-Za-z0-9_ .%-]+", q) for q in parts):
                    if all(len(q) >= 3 and _plausible(q.replace(" ", "_").replace("-", "_").replace(".", "_")) for q in parts[:-1]):
                        folders.add("/".join(parts[:-1]))
                    leaf = parts[-1]
                    stem = leaf.rsplit(".", 1)[0] if "." in leaf else leaf
                    if "%" not in stem:
                        words.add(stem)
            for t in re.findall(r"[A-Za-z][A-Za-z0-9]{2,40}", s):
                words.add(t)
                for u in t.split("_"):
                    if len(u) > 2:
                        words.add(u)
    return words, folders


def _plausible(w):
    """A word that could be part of a game file name: mostly letters, not an error-code / random-looking string."""
    if not 1 <= len(w) <= 40 or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", w):
        return False
    letters = sum(c.isalpha() for c in w)
    if letters < len(w) * 0.7 or sum(c.isdigit() for c in w) > 3:
        return False
    if re.search(r"[bcdfghjklmnpqrstvwxz]{6}", w.lower()):
        return False
    if w.isupper() and len(w) > 14:
        return False                      # ERROR_xxx / MSG_xxx constants
    if w.count("_") > 3:
        return False
    return True


def _clean(words):
    return sorted(set(w for w in words if _plausible(w)), key=lambda x: (len(x), x))


# ---------------------------------------------------------------- search

def _score(shown, folder, tier, ext_hint, root):
    """Higher = more believable.  Known words and known folders count, odd separators and unknown words do not."""
    path = shown.split("] ", 1)[-1]
    stem = path.rsplit("/", 1)[-1]
    base = stem.split(".", 1)[0]
    sc = 0
    toks = [t for t in re.split(r"[_ -]", base) if t]
    for t in toks:
        sc += tier.get(t.lower(), 1 if t.lower() in SUFFIX_WORDS else -1)
    if folder in FOLDERS and folder:
        sc += 2
    if any(c in path for c in " -"):
        sc -= 3
    if ext_hint and any(path.lower().endswith(x) for x in ext_hint):
        sc += 3
    if root == ROOTS["360"]:
        sc += 1
    if base != base.lower() and base != base.upper():
        sc += 1                                           # CamelCase like the game's own names
    return sc


def guess(targets, roots=("360", "pc", "pc0", "res", "none"), words=(), folders=(), exts=None, ext_for=None, depth=2, seps=None,
          use_builtin=True, wide=False, scraped=(), log=None, max_hits=6):
    """targets: iterable of ints.  Returns {hash: [path, ...]}.
    ext_for: {hash: [ext, ...]} limits the extensions tried per hash (from the content of the entry)."""
    T = sorted(set(int(t) & M for t in targets))
    if not T:
        return {}
    user = set(words)                                   # your own words: trusted
    curated = _builtin_words(False) if use_builtin else set()
    pool = _builtin_words(True) if (use_builtin and wide) else set()
    W = _clean(user | curated | pool | set(scraped))
    tier = {}
    for w in W:
        lw = w.lower()
        tier[lw] = 3 if w in user else 2 if w in curated else 0
    Fo = sorted(set(FOLDERS) | set(f.replace("\\", "/").strip("/") for f in folders))
    E = list(exts) if exts is not None else list(EXTS)
    seps = list(seps) if seps is not None else SEPS
    S2 = _clean(set(SUFFIX_WORDS) | user | curated | (set(W) if wide else set()))
    if log:
        log("%d words, %d folders, %d extensions, %d target hash(es)" % (len(W), len(Fo), len(E), len(T)))
    roots = [ROOTS.get(r, r) for r in roots]
    found = {t: [] for t in T}
    Tarr = np.array(T, dtype=np.uint64)

    # suffix table: hash(SUFFIX) -> [SUFFIX]   SUFFIX = [word] + ext  (word '' means: just the extension)
    suf = {}
    sufwords = [""] + (S2 if depth >= 2 else [])
    for w in sufwords:
        for e in E:
            s = w + e
            suf.setdefault(_H(s), []).append(s)
    sufkeys = np.array(sorted(suf), dtype=np.uint64)
    if log:
        log("%d suffix forms" % len(suf))

    for root in roots:
        for fo in Fo:
            pre = root + (fo.replace("/", "\\") + "\\" if fo else "")
            Hpre, Lpre = _H(pre), len(pre)
            # prefix = pre + word + sep
            pw = []
            for w in W:
                for sp in (seps if depth >= 2 else [""]):
                    pw.append(w + sp)
            if not pw:
                continue
            Hw = np.array([_H(x) for x in pw], dtype=np.uint64)
            Lw = np.array([len(x) for x in pw], dtype=np.int64)
            # H(pre+x) = H(x)*131^len(pre) + H(pre)
            HP = (Hw * np.uint64(_POW[Lpre]) + np.uint64(Hpre)) & np.uint64(M)
            LP = Lw + Lpre
            ip = _IPOW_NP[LP]
            for t in Tarr:
                need = (((t + np.uint64(1 << 32) - HP) & np.uint64(M)) * ip) & np.uint64(M)
                pos = np.searchsorted(sufkeys, need)
                pos[pos >= len(sufkeys)] = len(sufkeys) - 1
                hit = np.nonzero(sufkeys[pos] == need)[0]
                ti = int(t)
                for i in hit:
                    for s in suf[int(need[i])]:
                        full = pre + pw[i] + s
                        if path_hash(full) != ti:
                            continue
                        if ext_for and ti in ext_for and not any(full.lower().endswith(x) for x in ext_for[ti]):
                            continue
                        shown = full[len(root):] if root and full.startswith(root) else full
                        shown = shown.replace("\\", "/")
                        if root != ROOTS["360"]:
                            shown = "[root %s] %s" % (root.replace("\\", "/") or "none", shown)
                        sc = _score(shown, fo, tier, ext_for.get(ti) if ext_for else None, root)
                        if shown not in [x for x, _s in found[ti]]:
                            found[ti].append((shown, sc))
    out = {}
    for t, v in found.items():
        if v:
            v.sort(key=lambda x: -x[1])
            seen, keep = set(), []
            for shown, sc in v:                      # the hash ignores case: list each spelling once
                k = shown.lower()
                if k not in seen:
                    seen.add(k)
                    keep.append((shown, sc))
            out[t] = keep[:max_hits]
    return out


# ---------------------------------------------------------------- front end

_EXT_HINT = {".stz": [".stz"], ".dat": [".dat"], ".sbn": [".sbn"], ".msa": [".msa"], ".xml": [".xml"], ".hlsl": [".hlsl", ".fx"], ".tso": [".tso"], ".fxo": [".fxo", ".psh", ".vsh", ".fx"]}


def parse_hashes(items):
    out = []
    for s in items:
        for t in re.split(r"[\s,;]+", s):
            if t:
                out.append(int(t, 16) if not t.lower().startswith("0x") else int(t, 16))
    return out


def run(hashes=(), xpac_paths=(), hash_files=(), from_files=(), word_files=(), folders=(), roots=("360", "pc", "pc0", "res", "none"),
        depth=2, exts=None, wide=False, out=print):
    from . import xpac
    targets, ext_for, info = [], {}, {}
    for h in parse_hashes(hashes):
        targets.append(h)
    for f in hash_files:
        targets += parse_hashes(open(f).read().split())
    for xp in xpac_paths:
        size = os.path.getsize(xp)
        with open(xp, "rb") as fh:
            en, start, ents = xpac.read_table(fh, size)
            named = xpac.racer_names(fh, ents, en, size)
            for h, off, sz in ents:
                if h in named:
                    continue
                kind = ""
                if off + sz <= size:
                    fh.seek(off)
                    kind = xpac.guess_ext(fh.read(4096))
                targets.append(h)
                info[h] = (sz, kind)
                if kind in _EXT_HINT:
                    ext_for[h] = _EXT_HINT[kind]
    words, scraped = set(), set()
    fol = set(folders)
    for wf in word_files:
        words |= set(x.strip() for x in open(wf, encoding="utf-8", errors="replace").read().splitlines() if x.strip())
    if from_files:
        w2, f2 = words_from_files(from_files)
        scraped |= w2
        fol |= f2
    res = guess(targets, roots=roots, words=words, folders=fol, exts=exts, ext_for=ext_for, depth=depth, wide=wide, scraped=scraped, log=out)
    lines = []
    for h in sorted(set(t & M for t in targets)):
        extra = ""
        if h in info:
            extra = "  [%d bytes, looks like %s]" % info[h]
        if h in res:
            lines.append("%08X  %s%s" % (h, "   |   ".join("%s (score %d)" % (n, sc) for n, sc in res[h]), extra))
        else:
            lines.append("%08X  (no guess)%s" % (h, extra))
    out("\n".join(lines))
    return res
