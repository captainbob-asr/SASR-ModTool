"""Make an Arcade localisation (e.g. Russian) look like the retail / converted-prototype layout.

The retail-style English .stz is the base (object tree, animation timelines, PC button sprites).  From the Arcade file of the language we take
the FONT table (with its Cyrillic glyphs), the atlases that hold the glyph sprites and the strings (matched by string hash).
"""
import struct

import numpy as np

from . import pcstz, biotemplate


RU_MENU = {
    "SELECT ITEM": "ВЫБОР ПРЕДМЕТА", "VIEW GAMER CARD": "ПРОФИЛЬ ИГРОКА", "SELECT DIFFICULTY": "ВЫБОР СЛОЖНОСТИ", "SETTINGS": "НАСТРОЙКИ",
    "PRESS {0}\nTO JOIN": "НАЖМИТЕ {0},\nЧТОБЫ ПРИСОЕДИНИТЬСЯ", "ADD FRIEND": "ДОБАВИТЬ ДРУГА", "STATS": "СТАТИСТИКА", "COURSES": "ТРАССЫ",
    "Invite Xbox LIVE Party": "ПРИГЛАСИТЬ В ГРУППУ Xbox LIVE", "VIEW INVITES": "ПРИГЛАШЕНИЯ", "SPLIT SCREEN": "РАЗДЕЛЕННЫЙ ЭКРАН", "MUSIC": "МУЗЫКА",
    "VIEW COLLECTION": "КОЛЛЕКЦИЯ", "CANCEL": "ОТМЕНА", "ADD FRIEND CODE": "ДОБАВИТЬ КОД ДРУГА", "ADJUST SETTINGS": "ИЗМЕНИТЬ НАСТРОЙКИ",
    "CONNECTING": "ПОДКЛЮЧЕНИЕ", "CHALLENGES": "ИСПЫТАНИЯ", "FRIENDS": "ДРУЗЬЯ", "JOIN": "ПРИСОЕДИНИТЬСЯ", "RACERS": "ГОНЩИКИ", "DELETE": "УДАЛИТЬ",
    "ADJUST AUDIO": "НАСТРОЙКА ЗВУКА", "SELECT Mii": "ВЫБОР Mii", "SELECT LICENSE": "ВЫБОР ЛИЦЕНЗИИ", "ADJUST DISPLAY": "НАСТРОЙКА ЭКРАНА",
    "CHANGE CONFIG": "ИЗМЕНИТЬ КОНФИГУРАЦИЮ", "PLAY WITH ANYONE": "ИГРАТЬ С ЛЮБЫМИ ИГРОКАМИ", "REMOVE FRIEND": "УДАЛИТЬ ДРУГА", "MOVIES": "ВИДЕО",
    "ADJUST CONTROLS": "НАСТРОЙКА УПРАВЛЕНИЯ", "REFRESH": "ОБНОВИТЬ", "PLAY WITH FRIENDS": "ИГРАТЬ С ДРУЗЬЯМИ", "INVITE FRIENDS": "ПРИГЛАСИТЬ ДРУЗЕЙ",
    "GAME SEARCH": "ПОИСК ИГРЫ", "VIBRATION": "ВИБРАЦИЯ", "EDIT NAME": "ИЗМЕНИТЬ ИМЯ", "LOBBY": "ЛОББИ", "EXIT": "ВЫХОД", "FILTER": "ФИЛЬТР",
    "SELECT CUP": "ВЫБОР КУБКА", "EDIT LICENSE": "ИЗМЕНИТЬ ЛИЦЕНЗИЮ", "PRESS {0}": "НАЖМИТЕ {0}", "START RACE": "НАЧАТЬ ГОНКУ", "IMAGES": "ИЗОБРАЖЕНИЯ",
    "SELECT PORTRAIT": "ВЫБОР ПОРТРЕТА", "Connecting to Nintendo Wi-Fi Connection...\nPlease wait a moment...": "Подключение к Nintendo Wi-Fi Connection...\nПожалуйста, подождите...",
    "OPTIONS": "ПАРАМЕТРЫ", "VIDEOS": "ВИДЕО", "INFO": "ИНФОРМАЦИЯ", "Invite Friends": "Пригласить друзей", "FRIEND ROSTER": "СПИСОК ДРУЗЕЙ",
    "ACCEPT CHANGES": "ПРИНЯТЬ ИЗМЕНЕНИЯ", "GALLERY": "ГАЛЕРЕЯ", "CHARACTERS": "ПЕРСОНАЖИ", "SET PLAYERS": "ВЫБОР ИГРОКОВ", "CHANGE LICENSE": "СМЕНИТЬ ЛИЦЕНЗИЮ",
    "JOINING": "ПРИСОЕДИНЕНИЕ", "VIEW PROFILE": "ПРОФИЛЬ", "ACHIEVEMENTS": "ДОСТИЖЕНИЯ", "VIEW LICENSE": "ПРОСМОТР ЛИЦЕНЗИИ", "BROWSE": "ОБЗОР",
    "CREATE GAME": "СОЗДАТЬ ИГРУ", "VIEW": "ПРОСМОТР", "SCROLL": "ПРОКРУТКА", "CHANGE": "ИЗМЕНИТЬ", "BUY": "КУПИТЬ", "SELECT NATIONALITY": "ВЫБОР СТРАНЫ",
    "LISTEN": "СЛУШАТЬ", "CREATE LICENSE": "СОЗДАТЬ ЛИЦЕНЗИЮ", "EXIT DEMO": "ВЫХОД ИЗ ДЕМО", "CREATING": "СОЗДАНИЕ", "RECORDS": "РЕКОРДЫ",
    "CHANGE RACER": "СМЕНИТЬ ГОНЩИКА", "TROPHIES": "ТРОФЕИ", "SELECT MISSION": "ВЫБОР МИССИИ", "RESUME GAME": "ПРОДОЛЖИТЬ ИГРУ", "DEFEND!": "ЗАЩИЩАЙТЕСЬ!",
}


CYR = list(range(0x410, 0x450)) + [0x401, 0x451]


def font_images(f):
    """{font hash: dict(size, glyphs={code: dict(img, w, h, xo, adv, yo)})} of a parsed PC .stz."""
    fonts = biotemplate._font_records(f.block(b"FONT")[3])
    sprites, blobs = f.atlases()
    spm = {h: (uv, i) for h, uv, i in sprites}
    imgs = {}
    out = {}
    for fo in fonts:
        g = {}
        for (sp, code, x, y, w, h, xo, adv, yo, one, z) in fo["glyphs"]:
            if not w or not h or sp not in spm:
                continue
            uv, i = spm[sp]
            if i not in imgs:
                imgs[i] = f.decode_dds(blobs[i])
            im = imgs[i]
            H, W = im.shape[:2]
            x0, y0, _, _ = pcstz.sprite_rect(uv, W, H)
            x0, y0 = int(round(x0)), int(round(y0))
            g[code] = dict(img=im[y0 + y:y0 + y + h, x0 + x:x0 + x + w].copy(), w=w, h=h, xo=xo, adv=adv, yo=yo)
        out[fo["hash"]] = dict(size=fo["size"], glyphs=g, rec=fo)
    return out


def _colour(g):
    im = g["img"]
    a = im[..., 3] > 200
    return im[..., :3][a].mean(0) if a.any() else np.zeros(3)


def fill_cyrillic(f, donors, log=print):
    """Give every font of `f` that has Latin letters the complete Cyrillic alphabet, borrowing (and scaling) glyphs from the donor font that
    is closest in size and colour.  The Arcade fonts only keep the Cyrillic letters their own strings use."""
    from PIL import Image
    mine = font_images(f)
    pool = {}
    for src in donors:
        for h, d in src.items():
            if sum(c in d["glyphs"] for c in CYR) >= 40 and ord("E") in d["glyphs"]:
                pool[(id(src), h)] = d
    add = {}          # font hash -> {code: glyph}
    for h, d in mine.items():
        if len(d["glyphs"]) < 40 or ord("E") not in d["glyphs"]:
            continue
        miss = [c for c in CYR if c not in d["glyphs"]]
        if not miss:
            continue
        ce = _colour(d["glyphs"][ord("E")])
        ranked = sorted(pool.values(), key=lambda q: abs(np.log(d["size"] / q["size"])) * 2 + np.abs(_colour(q["glyphs"][ord("E")]) - ce).sum() / 255.0)
        new = {}
        for c in miss:
            best = next((q for q in ranked if c in q["glyphs"]), None)
            if best is None:
                continue
            r = d["size"] / float(best["size"])
            g = best["glyphs"][c]
            w, hh = max(1, int(round(g["w"] * r))), max(1, int(round(g["h"] * r)))
            im = np.array(Image.fromarray(g["img"]).resize((w, hh), Image.LANCZOS)) if (w, hh) != (g["w"], g["h"]) else g["img"]
            new[c] = dict(img=im, w=w, h=hh, xo=int(round(g["xo"] * r)), adv=int(round(g["adv"] * r)), yo=int(round(g["yo"] * r)))
        if new:
            add[h] = new
    if not add:
        return 0
    # pack the new glyphs into fresh atlases
    sprites, blobs = f.atlases()
    cur = {h: (h, tuple(uv), i) for h, uv, i in sprites}
    atlas = np.zeros((1024, 1024, 4), np.uint8)
    y = 0
    n_atl = 0
    placed = {}
    def flush():
        nonlocal atlas, y, n_atl
        if y:
            n_atl += 1
            f.add_atlas(atlas, "DXT3")
        atlas = np.zeros((1024, 1024, 4), np.uint8)
        y = 0
    base_idx = len(blobs)
    for h, new in sorted(add.items()):
        strip, pos = biotemplate.pack_strip(new, 1024)
        if y + strip.shape[0] > 1024:
            flush()
        atlas[y:y + strip.shape[0]] = strip
        placed[h] = (base_idx + n_atl, y, strip.shape[0], pos)
        y += (strip.shape[0] + 7) // 8 * 8
    flush()
    sprites, blobs = f.atlases()
    cur = {h: (h, tuple(uv), i) for h, uv, i in sprites}
    fonts = biotemplate._font_records(f.block(b"FONT")[3])
    for fo in fonts:
        h = fo["hash"]
        if h not in add:
            continue
        ai, y0, hh, pos = placed[h]
        fo["glyphs"] = [t for t in fo["glyphs"] if t[1] not in add[h]]   # drop empty records for the same codes
        used_w = max(pos[c][0] + add[h][c]["w"] for c in pos)
        used_w = (used_w + 3) // 4 * 4
        sh = (fo["glyphs"][0][0] ^ 0x5BD1E995) & 0xFFFFFFFF
        while sh in cur:
            sh = (sh + 1) & 0xFFFFFFFF
        cur[sh] = (sh, (0.0, y0 / 1024.0, used_w / 1024.0, y0 / 1024.0, used_w / 1024.0, (y0 + hh) / 1024.0, 0.0, (y0 + hh) / 1024.0), ai)
        for c, g in add[h].items():
            x, yy = pos[c]
            fo["glyphs"].append((sh, c, x, yy, g["w"], g["h"], g["xo"], g["adv"], g["yo"], 1, 0))
        fo["glyphs"].sort(key=lambda t: t[1])
    f._ptex_rebuild([cur[k] for k in sorted(cur)], f.atlases()[1])
    fb = f.block(b"FONT")
    content = biotemplate._pack_fonts(fonts, None)
    nf = len(fonts)
    pairs = b"".join(struct.pack("<II", 1, 12 + 32 * k + o) for k in range(nf) for o in (8, 12))
    payload = b"FONT" + pairs + struct.pack("<II", 0, 0)
    size2 = len(payload)
    relo = b"RELO" + struct.pack("<II", (16 + size2 + 63) // 64 * 64, size2) + b"\x11\x22\x33\x44" + payload
    relo += b"\0" * ((16 + size2 + 63) // 64 * 64 - len(relo))
    n = len(content)
    size = (n + 16 + 63) // 64 * 64
    fb[1], fb[2] = size, n
    fb[3] = content + b"\0" * (size - 16 - n)
    fb[4] = relo
    log("  Cyrillic letters added to %d fonts (%d new glyph atlases)" % (len(add), n_atl))
    return len(add)


def retailize(base_path, arcade_path, out_path, translate=True, donors=(), log=print):
    base = pcstz.PcStz.parse_container(open(base_path, "rb").read())
    arc = pcstz.PcStz.parse_container(open(arcade_path, "rb").read())
    # ---- FONT: the arcade table, as is (block, size fields and relocation)
    fa = arc.block(b"FONT")
    fb = base.block(b"FONT")
    fb[1], fb[2], fb[3], fb[4] = fa[1], fa[2], fa[3], fa[4]
    fonts = biotemplate._font_records(fa[3])
    fsp = {g[0] for fo in fonts for g in fo["glyphs"]}
    # ---- atlases that hold glyph sprites
    bs, bblobs = base.atlases()
    as_, ablobs = arc.atlases()
    amap = {h: (uv, i) for h, uv, i in as_}
    need = sorted({amap[h][1] for h in fsp if h in amap})
    missing = [h for h in fsp if h not in amap]
    if missing:
        log("warning: %d glyph sprites not found in the arcade atlas table" % len(missing))
    clash = {h for h, uv, i in bs if h in fsp}
    nonfont_in_base = {h for h, uv, i in bs} - clash
    new_index = {}
    blobs = list(bblobs)
    for i in need:
        new_index[i] = len(blobs)
        blobs.append(ablobs[i])
    cur = {h: (h, tuple(uv), i) for h, uv, i in bs}
    for h in fsp:
        if h in amap:
            uv, i = amap[h]
            cur[h] = (h, tuple(uv), new_index[i])
    base._ptex_rebuild([cur[h] for h in sorted(cur)], blobs)
    log("  fonts: %d, glyph atlases added: %d (%s), font sprites: %d" % (len(fonts), len(need), ", ".join("%dx%d" % base.blob_info(ablobs[i])[:2] for i in need), len(fsp)))
    # ---- complete Cyrillic alphabet in every font (the Arcade fonts only have the letters of their own strings)
    pool = [font_images(arc)] + [font_images(pcstz.PcStz.parse_container(open(d, "rb").read())) for d in donors]
    fill_cyrillic(base, pool, log)
    fonts = biotemplate._font_records(base.block(b"FONT")[3])
    # ---- strings by hash
    amap_s = {}
    for e, tb in arc.text_blocks():
        for h, s in zip(tb.hashes, tb.strings):
            amap_s[h] = s
    n = kept = 0
    from .stzanim import AnimStz
    # ---- text objects both files share: give them the font the Arcade file uses (its font tables only hold the glyphs the Arcade strings need)
    ob = base.block(b"OBJS")
    body = bytearray(ob[3])
    nb = struct.unpack_from("<I", body, 8)[0]
    A_arc = AnimStz.open(arcade_path)
    have = {fo["hash"]: {g[1] for g in fo["glyphs"]} for fo in fonts}
    swapped = 0
    for i in range(nb):
        h, tag, off, _z = struct.unpack_from("<I4sII", body, 12 + 16 * i)
        if tag != b"TEXT":
            continue
        an = A_arc.nodes.get(h)
        if an is not None and an.tag == b"TEXT" and an.words[0] in have and an.words[0] != struct.unpack_from("<I", body, off)[0]:
            struct.pack_into("<I", body, off, an.words[0])
            swapped += 1
    ob[3] = bytes(body)
    log("  text objects switched to the Arcade font: %d" % swapped)
    users = {}
    for src in (AnimStz.open_bytes(base.build()), A_arc):
        for nd in src.nodes.values():
            if nd.tag == b"TEXT":
                users.setdefault(nd.words[1], set()).add(nd.words[0])

    def fits(h, text):
        # the string must fit every font an object showing it uses (Arcade fonts hold only the letters the Arcade strings use)
        return all(ord(c) in have.get(fh, ()) for fh in users.get(h, ()) for c in text if c not in "\n\r\xa0 ")
    skipped = []
    for e, tb in base.text_blocks():
        for i, h in enumerate(tb.hashes):
            s = amap_s.get(h)
            if s is None or s.strip() in ("Empty", ""):
                if tb.strings[i] in RU_MENU and translate and fits(h, RU_MENU[tb.strings[i]]):
                    tb.strings[i] = RU_MENU[tb.strings[i]]
                    n += 1
                else:
                    kept += 1
                    skipped.append(tb.strings[i])
                continue
            if not fits(h, s):
                kept += 1
                skipped.append(tb.strings[i])
                continue
            if s != tb.strings[i]:
                tb.strings[i] = s
                n += 1
        tb.rebuild()
        base.commit_text(e, tb)
    log("  strings replaced: %d, kept English (missing / 'Empty' in the arcade file): %d" % (n, kept))
    open(out_path, "wb").write(base.build())
    if skipped:
        log("  left in English (the arcade font has no glyph for some letters): %d" % len(skipped))
    return n, kept
