"""SSRT data sheets (MissionParams.dat, RacerParams.dat, Shopping.dat ...) <-> JSON.

to_json(dat)  -> a readable JSON text: sheets > rows > fields, field names recovered from their hashes where known (else "0xHASH"),
                 strings as text, ints / floats as numbers, 'hash' values (e.g. UnlockHash) as "0x...." text.
from_json(json_text, dat) -> the .dat with the JSON's values written back into the ORIGINAL file (same sheets / rows / fields; no rows or fields can
                 be added or removed).  Changed strings are appended to the end of the string pool (an identical existing string is reused).
Both little endian (PC) and big endian (X360 / PS3 / Wii) files work; the file keeps its own byte order.
"""
import json
import os
import struct

from . import ssrt

T_STRING = 0xB7459825
T_INT = 0xFBE46712
T_FLOAT = 0xA45C088E
T_HASH = 0x1E2A64FB
TYPE_NAMES = {T_STRING: "string", T_INT: "int", T_FLOAT: "float", T_HASH: "hash"}

# field names found as strings in the game executables or recovered by hashing candidate names (Bob Jenkins' lookup2, seed 0x04C11DB7, case sensitive);
# data/ssrt_names.json (more of them) is read as well - extend it with {"0xHASH": "Name"}
FIELD_NAMES = {
    0x1D7FBE5D: "Name", 0x43EB3321: "Description", 0x37D3B29D: "MissionName", 0x86D9C325: "MissionHash", 0xC015E108: "MissionGadgets",
    0x05ADEEC6: "MissionMusicName", 0x9B7142C2: "ItemsFileName", 0x0C02B737: "DefaultWeapon", 0x6E682A10: "UnlockHash", 0x841380E2: "HitPenalty",
    0xA35D16A4: "Unlocked", 0xCDDDC93F: "DemoUnlocked", 0xF97BE137: "TimeLimit", 0xF97C1DE8: "LapLimit", 0x244EC398: "GameStyle",
    0x7D6B6524: "AllowRespawn", 0xDD2E209B: "NeedHealth", 0xB8CBD86F: "BlindData1", 0x6F8FC527: "BlindData2", 0xC6D04F12: "BlindData3",
    0x20118980: "BlindData4", 0x49BE9F5A: "TournamentDisplayName",
}


def _names():
    d = dict(FIELD_NAMES)
    p = os.path.join(os.path.dirname(__file__), "data", "ssrt_names.json")
    if os.path.exists(p):
        for k, v in json.load(open(p)).items():
            d[int(k, 16)] = v
    return d


def _key(nm, h):
    return nm.get(h) or "0x%08X" % h


def _hash_of(key):
    return int(key, 16)


def _unkey(k, nm_rev):
    if k.startswith("0x"):
        return int(k, 16)
    return nm_rev[k]


def _sstr(d, off):
    if 0 < off < len(d):
        e = d.find(b"\0", off)
        if e >= 0:
            return bytes(d[off:e]).decode("latin-1")
    return None


def lookup2(text, seed=0x04C11DB7):
    """The game's string hash (Bob Jenkins' lookup2, seed 0x04C11DB7, case sensitive)."""
    M = 0xFFFFFFFF

    def mix(a, b, c):
        a = (a - b - c) & M; a ^= c >> 13; b = (b - c - a) & M; b ^= (a << 8) & M; c = (c - a - b) & M; c ^= b >> 13
        a = (a - b - c) & M; a ^= c >> 12; b = (b - c - a) & M; b ^= (a << 16) & M; c = (c - a - b) & M; c ^= b >> 5
        a = (a - b - c) & M; a ^= c >> 3; b = (b - c - a) & M; b ^= (a << 10) & M; c = (c - a - b) & M; c ^= b >> 15
        return a, b, c
    k = text.encode("latin-1")
    a = b = 0x9E3779B9
    c, n, i, l = seed, len(k), 0, len(k)
    while l >= 12:
        a = (a + int.from_bytes(k[i:i + 4], "little")) & M
        b = (b + int.from_bytes(k[i + 4:i + 8], "little")) & M
        c = (c + int.from_bytes(k[i + 8:i + 12], "little")) & M
        a, b, c = mix(a, b, c)
        i += 12; l -= 12
    c = (c + n) & M
    t = k[i:]
    if l >= 9:
        c = (c + (int.from_bytes(t[8:], "little") << 8)) & M
    if l >= 5:
        b = (b + int.from_bytes(t[4:8] if l >= 8 else t[4:], "little")) & M
    if l >= 1:
        a = (a + int.from_bytes(t[:4], "little")) & M
    return mix(a, b, c)[2]


_NM = None


def _hname(v):
    global _NM
    if _NM is None:
        _NM = _names()
    return _NM.get(v)


def _decode(s, f):
    d, e = s.data, s.e
    v = f.value
    if f.type_hash == T_STRING:
        t = _sstr(d, v)
        return t if t is not None else "0x%08X" % v
    if f.type_hash == T_INT:
        return v - (1 << 32) if v & 0x80000000 else v
    if f.type_hash == T_FLOAT:
        x = struct.unpack(e + "f", struct.pack(e + "I", v))[0]
        return float("%.9g" % x)
    return _hname(v) or "0x%08X" % v


def to_json(dat):
    s = ssrt.Ssrt(dat)
    nm = _names()
    out = {"format": "SSRT", "byte_order": "little" if s.e == "<" else "big", "sheets": []}
    for sh in s.sheets:
        rows = []
        for r in sh.rows:
            fields = {}
            for f in r.fields:
                fields[_key(nm, f.name_hash)] = _decode(s, f)
            rows.append({"row": r.name, "hash": "0x%08X" % r.hash, "fields": fields})
        out["sheets"].append({"sheet": sh.name, "hash": "0x%08X" % sh.hash, "rows": rows})
    types = {}
    for sh in s.sheets:
        for r in sh.rows:
            for f in r.fields:
                types[_key(nm, f.name_hash)] = TYPE_NAMES.get(f.type_hash, "0x%08X" % f.type_hash)
    out["field_types"] = dict(sorted(types.items()))
    return json.dumps(out, indent=1, ensure_ascii=False)


def from_json(text, dat, log=print):
    j = json.loads(text)
    s = ssrt.Ssrt(dat)
    nm = _names()
    rev = {v: k for k, v in nm.items()}
    d, e = s.data, s.e
    pool = {}                                       # existing strings -> offset
    for sh in s.sheets:
        for r in sh.rows:
            for f in r.fields:
                if f.type_hash == T_STRING:
                    t = _sstr(d, f.value)
                    if t is not None:
                        pool.setdefault(t, f.value)
    if len(j["sheets"]) != len(s.sheets):
        raise ValueError("the JSON has %d sheet(s), the .dat has %d" % (len(j["sheets"]), len(s.sheets)))
    changed = added = 0
    for sj, sh in zip(j["sheets"], s.sheets):
        if len(sj["rows"]) != len(sh.rows):
            raise ValueError("sheet %s: %d rows in the JSON, %d in the .dat (rows can't be added / removed)" % (sh.name, len(sj["rows"]), len(sh.rows)))
        for rj, r in zip(sj["rows"], sh.rows):
            have = {f.name_hash: f for f in r.fields}
            given = {_unkey(k, rev): v for k, v in rj["fields"].items()}
            if set(given) != set(have):
                raise ValueError("row %s: its fields differ from the .dat's (fields can't be added / removed)" % r.name)
            for h, v in given.items():
                f = have[h]
                cur = _decode(s, f)
                if v == cur:
                    continue
                if f.type_hash == T_STRING:
                    if isinstance(v, str) and v.startswith("0x") and _sstr(d, f.value) is None:
                        new = int(v, 16)
                    else:
                        if v not in pool:
                            pool[v] = len(d) + 0
                            raw = v.encode("latin-1") + b"\0"
                            pool[v] = len(d)
                            d.extend(raw)
                            added += 1
                        new = pool[v]
                elif f.type_hash == T_INT:
                    new = int(v) & 0xFFFFFFFF
                elif f.type_hash == T_FLOAT:
                    new = struct.unpack(e + "I", struct.pack(e + "f", float(v)))[0]
                else:
                    if isinstance(v, str) and not v.startswith("0x"):          # a name: the game hashes it
                        new = rev[v] if v in rev else lookup2(v)
                    else:
                        new = int(v, 16) if isinstance(v, str) else int(v) & 0xFFFFFFFF
                s.set_value(f, new)
                changed += 1
    log("%d value(s) changed, %d new string(s) appended" % (changed, added))
    return bytes(d)
