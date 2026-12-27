"""HUD animation model of a PC / Arcade .stz: scenes, object tree, keyframes, a software renderer and a lossless save.

Layout (little endian, decoded from the retail RaceResults / CommonHud files)
  SCNE  u32 count, then per scene (name hash, number of roots, flags, byte offset, width, height as floats); the roots (u32 hashes of GROP
        objects) follow at the offsets.  flags: 1 = 16:9 / 4:3 variants differ.
  OBJS  u32 0, 0, count, then count x (hash, tag, offset, 0).  tags: GROP (group: hash, ..., 100, 0, 0, child count, child list offset, children),
        TXTR (sprite hash at word 0, class hash, own hash, ...), TEXT (word 1 = string hash, word 10 = alignment, word 11 = text height as a
        fraction of the screen height), GORD / SCIS (draw order, scissor).
  KFRM  u32 count, then count x (object hash, offset, number of keyframes, 1.0, 1.0); the keyframes are 40 byte records
        (easing hash, frame, colour ARGB, x, y, scale x, scale y, flags (0x10000 = visible), 2 unknown words).
        x / y are fractions of the screen width / height, the frame number runs at 30 per second.
"""
import copy
import os
import struct

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import pcstz

FPS = 30.0
KEY = struct.Struct("<IIIffffIII")


class Key:
    __slots__ = ("ease", "frame", "color", "x", "y", "sx", "sy", "flags", "u0", "u1", "extra")

    def __init__(self, t, extra=b""):
        (self.ease, self.frame, self.color, self.x, self.y, self.sx, self.sy, self.flags, self.u0, self.u1) = t[:10]
        self.extra = bytes(extra)       # the 16 extra bytes of a 56 byte record (kind 2), unchanged

    def pack(self):
        return KEY.pack(self.ease, self.frame, self.color, self.x, self.y, self.sx, self.sy, self.flags, self.u0, self.u1) + self.extra

    def copy(self):
        return Key((self.ease, self.frame, self.color, self.x, self.y, self.sx, self.sy, self.flags, self.u0, self.u1), self.extra)


def jenkins_name(h):
    return "%08X" % h


class Node:
    def __init__(self, h, tag, words):
        self.hash, self.tag, self.words = h, tag, words
        self.children = []
        self.keys = []          # [Key]
        self.kind = 0
        self.entry = None       # KFRM directory entry (hash, offset, count, f1, f2)
        self.raw = None         # keyframe bytes of objects whose records are not 40 bytes long

    @property
    def label(self):
        return "%s %08X" % (self.tag.decode("latin-1"), self.hash)


class AnimStz:
    def __init__(self):
        self.f = None
        self.nodes = {}
        self.scenes = []        # [dict(hash, flags, w, h, roots)]
        self.sprites = {}       # hash -> (uv, atlas)
        self.atlases = []       # PIL RGBA images
        self.strings = {}       # hash -> text
        self.kfrm_dir = []      # entries in file order
        self.path = None
        self.native = None      # original container of a big endian (Xbox 360 / PS3 / Wii / Wii U) file
        self.platform = "PC"
        self.sprite_imgs = {}   # hash -> PIL image (platforms whose textures are decoded by their own module)

    # ------------------------------------------------------------------ load
    @classmethod
    def open(cls, path):
        with open(path, "rb") as fh:
            buf = fh.read()
        a = cls.open_bytes(buf)
        a.path = path
        return a

    @classmethod
    def open_bytes(cls, buf):
        a = cls()
        if not pcstz.is_pc(buf):
            return a._open_native(buf)
        a.f = pcstz.PcStz.parse_container(buf)
        f = a.f
        for need in (b"OBJS", b"KFRM", b"SCNE", b"PTEX"):
            if f.block(need) is None:
                raise pcstz.PcStzError("no %s block: this is not a HUD .stz" % need.decode())
        sprites, blobs = f.atlases()
        a.atlases = [Image.fromarray(f.decode_blob(b), "RGBA") for b in blobs]
        a.sprites = {h: (uv, idx) for h, uv, idx in sprites}
        tbs = f.text_blocks()
        if tbs:
            tb = tbs[0][1]
            a.strings = {h: s for h, s in zip(tb.hashes, tb.strings)}
        a._load_objs()
        a._load_kfrm()
        a._load_scenes()
        return a

    def _open_native(self, buf):
        """Xbox 360 / PS3 / Wii / Wii U: the animation blocks have the PC layout in big endian; they are converted for viewing and only KFRM is
        written back (converted again) when saving."""
        import re
        import shutil
        import tempfile
        from . import ops, ps3stz, stz, wiiustz, x360, x360pc
        sf = stz.StzFile.parse(buf)
        if not sf.blocks_ok:
            raise pcstz.PcStzError("not a readable .stz")
        self.native = sf
        self.platform = ("PS3" if ps3stz.is_ps3(sf) else "Wii U" if wiiustz.is_wiiu(sf) else "Xbox 360" if x360.is_x360(sf) else "Wii")
        f = pcstz.PcStz()
        conv = {"KFRM": x360pc.conv_kfrm, "OBJS": x360pc.conv_objs, "SCNE": x360pc.conv_scne}
        for b in sf.blocks:
            body = b.data[16:]
            size, size2 = struct.unpack(">II", b.data[4:12])
            if b.tag in conv:
                try:
                    body = conv[b.tag](body)
                except x360pc.ConvertError as e:
                    raise pcstz.PcStzError("%s block: %s" % (b.tag, e))
            elif b.tag != "TEXT":
                continue
            f.blocks.append([b.tag.encode("latin-1"), size, size2, body, b""])
        self.f = f
        for need in (b"OBJS", b"KFRM", b"SCNE"):
            if f.block(need) is None:
                raise pcstz.PcStzError("no %s block: this is not a HUD .stz" % need.decode())
        try:
            _p, text = ops.open_stz_objects(sf)
            if text:
                tb = text[0][1]
                self.strings = {h: s for h, s in zip(tb.hashes, tb.strings)}
        except Exception:
            pass
        tmp = tempfile.mkdtemp(prefix="stzanim_")
        try:
            try:
                ops.extract_all(sf, tmp)
            except Exception:
                pass
            for sub in ("sprites", "textures"):
                d = os.path.join(tmp, sub)
                if not os.path.isdir(d):
                    continue
                for name in sorted(os.listdir(d)):
                    m = re.match(r"^\d+_([0-9A-Fa-f]{8})", name)
                    if m and name.lower().endswith(".png"):
                        h = int(m.group(1), 16)
                        if h not in self.sprite_imgs:
                            im = Image.open(os.path.join(d, name))
                            im.load()
                            self.sprite_imgs[h] = im.convert("RGBA")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self._load_objs()
        self._load_kfrm()
        self._load_scenes()
        return self

    def _load_objs(self):
        o = self.f.block(b"OBJS")[3]
        n = struct.unpack_from("<I", o, 8)[0]
        ents = [struct.unpack_from("<I4sII", o, 12 + 16 * i) for i in range(n)]
        offs = sorted({e[2] for e in ents})
        for h, tag, off, _z in ents:
            nx = next((x for x in offs if x > off), len(o))
            w = struct.unpack_from("<%dI" % ((nx - off) // 4), o, off)
            self.nodes[h] = Node(h, tag, w)
        for nd in self.nodes.values():
            if nd.tag == b"GROP":
                cnt, ptr = nd.words[7], nd.words[8]
                nd.children = [c for c in struct.unpack_from("<%dI" % cnt, o, ptr) if c in self.nodes]

    def _load_kfrm(self):
        kb = self.f.block(b"KFRM")
        k = kb[3]
        n = struct.unpack_from("<I", k, 0)[0]
        self.kfrm_dir = [struct.unpack_from("<IIIff", k, 4 + 20 * i) for i in range(n)]    # (hash, offset, count | kind << 16, f1, f2)
        self._kdata_end = min(kb[2], len(k)) if 0 < kb[2] <= len(k) else len(k)
        self._span = {}
        by = sorted(range(n), key=lambda i: self.kfrm_dir[i][1])
        for j, i in enumerate(by):
            e = self.kfrm_dir[i]
            end = self.kfrm_dir[by[j + 1]][1] if j + 1 < n else self._kdata_end
            self._span[i] = bytes(k[e[1]:end])
            nd = self.nodes.get(e[0])
            if nd is None:
                continue
            nd.entry = e
            cnt, kind = e[2] & 0xFFFF, e[2] >> 16
            rs = {0: 40, 2: 56}.get(kind)
            if rs is None or end - e[1] != rs * cnt:
                nd.raw = self._span[i]               # unknown record layout, kept as it is
                continue
            nd.keys = [Key(KEY.unpack_from(k, e[1] + rs * q), k[e[1] + rs * q + 40:e[1] + rs * q + rs]) for q in range(cnt)]
            nd.kind = kind

    def _load_scenes(self):
        s = self.f.block(b"SCNE")[3]
        n = struct.unpack_from("<I", s, 0)[0]
        for i in range(n):
            h, cnt, fl, off, w, hh = struct.unpack_from("<IIIIff", s, 4 + 24 * i)
            roots = list(struct.unpack_from("<%dI" % cnt, s, off)) if cnt and off + 4 * cnt <= len(s) else []
            self.scenes.append(dict(hash=h, flags=fl, w=w, h=hh, roots=[r for r in roots if r in self.nodes]))
        # groups that no scene lists and no group contains (templates the game code instantiates, e.g. credit lines)
        used = set()
        for sc in self.scenes:
            used |= set(self._subtree(sc))
        child = {c for nd in self.nodes.values() for c in nd.children}
        orphans = [h for h, nd in self.nodes.items() if nd.tag == b"GROP" and h not in used and h not in child]
        if orphans:
            self.scenes.append(dict(hash=0, flags=0, w=1280.0, h=720.0, roots=orphans, unlisted=True))

    # ------------------------------------------------------------------ animation
    @staticmethod
    def sample(keys, frame):
        """(x, y, sx, sy, color, visible) at a frame; linear between keys."""
        if not keys:
            return 0.0, 0.0, 1.0, 1.0, 0xFFFFFFFF, True
        if frame <= keys[0].frame:
            k = keys[0]
            return k.x, k.y, k.sx, k.sy, k.color, bool(k.flags & 0x10000) or len(keys) == 1
        prev = keys[0]
        for k in keys[1:]:
            if frame < k.frame:
                span = max(1, k.frame - prev.frame)
                t = (frame - prev.frame) / span
                lerp = lambda a, b: a + (b - a) * t
                col = 0
                for sh in (24, 16, 8, 0):
                    ca, cb = (prev.color >> sh) & 255, (k.color >> sh) & 255
                    col |= int(round(lerp(ca, cb))) << sh
                return (lerp(prev.x, k.x), lerp(prev.y, k.y), lerp(prev.sx, k.sx), lerp(prev.sy, k.sy), col,
                        bool(prev.flags & 0x10000))
            prev = k
        k = keys[-1]
        return k.x, k.y, k.sx, k.sy, k.color, bool(k.flags & 0x10000) or len(keys) == 1

    def length(self, scene=None):
        ids = self._subtree(scene) if scene is not None else self.nodes
        return max([k.frame for h in ids for k in self.nodes[h].keys] or [0])

    def _subtree(self, scene):
        out, st = [], list(scene["roots"])
        seen = set()
        while st:
            h = st.pop()
            if h in seen or h not in self.nodes:
                continue
            seen.add(h)
            out.append(h)
            st += self.nodes[h].children
        return out

    # ------------------------------------------------------------------ render
    def sprite_image(self, h):
        if h in self.sprite_imgs:
            return self.sprite_imgs[h]
        s = self.sprites.get(h)
        if not s or s[1] >= len(self.atlases):
            return None
        uv, idx = s
        im = self.atlases[idx]
        W, H = im.size
        us, vs = uv[0::2], uv[1::2]
        box = (int(round(min(us) * W)), int(round(min(vs) * H)), int(round(max(us) * W)), int(round(max(vs) * H)))
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        return im.crop(box)

    def _font(self, px):
        for p in ("C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arialbd.ttf", "DejaVuSans-Bold.ttf"):
            try:
                return ImageFont.truetype(p, max(6, int(px)))
            except OSError:
                continue
        return ImageFont.load_default()

    def render(self, scene, frame, size=(1280, 720), crop43=False, selected=None):
        W, H = size
        im = Image.new("RGBA", (W, H), (40, 44, 52, 255))
        self._sel_box = None
        cache = getattr(self, "_img_cache", None)
        if cache is None:
            cache = self._img_cache = {}
        for r in scene["roots"]:
            self._draw(im, r, frame, 0.0, 0.0, 1.0, 1.0, 1.0, W, H, cache, selected, 0)
        if crop43:
            x0 = (W - H * 4 // 3) // 2
            d = ImageDraw.Draw(im, "RGBA")
            d.rectangle([0, 0, x0, H], fill=(0, 0, 0, 170))
            d.rectangle([W - x0, 0, W, H], fill=(0, 0, 0, 170))
        return im

    def _draw(self, im, h, frame, px, py, psx, psy, palpha, W, H, cache, selected, depth):
        nd = self.nodes.get(h)
        if nd is None or depth > 40:
            return
        x, y, sx, sy, col, vis = self.sample(nd.keys, frame)
        if not vis:
            return
        alpha = palpha * ((col >> 24) & 255) / 255.0
        ax, ay = px + x * W * psx, py + y * H * psy
        ssx, ssy = psx * sx, psy * sy
        if nd.tag == b"GROP":
            for c in nd.children:
                self._draw(im, c, frame, ax, ay, ssx, ssy, alpha, W, H, cache, selected, depth + 1)
            return
        if nd.tag == b"TXTR":
            spr = cache.get(nd.words[0])
            if spr is None:
                spr = cache[nd.words[0]] = self.sprite_image(nd.words[0])
            if spr is None:
                return
            w, hh = max(1, int(spr.width * ssx * W / 1280.0)), max(1, int(spr.height * ssy * H / 720.0))
            if w > 4096 or hh > 4096:
                return
            t = spr.resize((w, hh), Image.BILINEAR) if (w, hh) != spr.size else spr
            r, g, b = (col >> 16) & 255, (col >> 8) & 255, col & 255
            if (r, g, b) != (255, 255, 255) or alpha < 1:
                a = np.array(t, np.float32)
                a[..., 0] *= r / 255.0
                a[..., 1] *= g / 255.0
                a[..., 2] *= b / 255.0
                a[..., 3] *= alpha
                t = Image.fromarray(a.astype(np.uint8), "RGBA")
            im.alpha_composite(t, (int(ax), int(ay))) if 0 <= ax < W and 0 <= ay < H and ax + w <= W and ay + hh <= H else self._paste_clipped(im, t, int(ax), int(ay))
            if selected == h:
                ImageDraw.Draw(im).rectangle([ax, ay, ax + w, ay + hh], outline=(255, 60, 60), width=2)
            return
        if nd.tag == b"TEXT":
            s = self.strings.get(nd.words[1], "")
            size = max(6, int(nd.words[11] and struct.unpack("<f", struct.pack("<I", nd.words[11]))[0] * H * ssy or 20))
            font = self._font(size)
            d = ImageDraw.Draw(im, "RGBA")
            al = nd.words[10] & 3
            lines = str(s).split("\n")
            yy = ay
            for ln in lines:
                tw = d.textlength(ln, font=font)
                xx = ax - (tw / 2 if al == 1 else tw if al == 2 else 0)
                d.text((xx, yy), ln, font=font, fill=((col >> 16) & 255, (col >> 8) & 255, col & 255, int(alpha * 255)))
                yy += size * 1.1
            if selected == h:
                d.rectangle([ax, ay, ax + 80, ay + size], outline=(255, 60, 60), width=2)

    @staticmethod
    def _paste_clipped(im, t, x, y):
        W, H = im.size
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + t.width), min(H, y + t.height)
        if x1 <= x0 or y1 <= y0:
            return
        im.alpha_composite(t.crop((x0 - x, y0 - y, x1 - x, y1 - y)), (x0, y0))

    # ------------------------------------------------------------------ save
    def build_kfrm(self):
        """New KFRM body: the directory is unchanged apart from the offsets and counts, the keyframes of every object are written one after the
        other in their old order."""
        old = self.f.block(b"KFRM")[3]
        n = len(self.kfrm_dir)
        order = sorted(range(n), key=lambda i: self.kfrm_dir[i][1])
        head = bytearray(old[:4 + 20 * n])
        pos = 4 + 20 * n
        data = bytearray()
        new_ent = {}
        for i in order:
            e = self.kfrm_dir[i]
            nd = self.nodes.get(e[0])
            if nd is not None and nd.raw is None and nd.entry is not None:
                blob, cnt = b"".join(k.pack() for k in nd.keys), len(nd.keys) | (nd.kind << 16)
            else:
                blob, cnt = self._span[i], e[2]
            new_ent[i] = (pos + len(data), cnt)
            data += blob
        for i in range(n):
            struct.pack_into("<II", head, 4 + 20 * i + 4, *new_ent[i])
        end = pos + len(data)
        tail = len(old) - self._kdata_end
        return bytes(head) + bytes(data) + b"\0" * tail, end

    def save(self, path):
        body, end = self.build_kfrm()
        if self.native is not None:
            return self._save_native(path, body, end)
        b = self.f.block(b"KFRM")
        grow = len(body) - len(b[3])
        b[3] = body
        b[1] += grow
        b[2] = end
        out = self.f.build()
        with open(path, "wb") as fh:
            fh.write(out)
        self.path = path
        return len(out)

    def _save_native(self, path, body, end):
        from . import pc2ps3stz
        sf = self.native
        be = pc2ps3stz.conv_kfrm(body)
        for b in sf.blocks:
            if b.tag == "KFRM":
                size = len(be) + 16
                size2 = end
                b.data = b"KFRM" + struct.pack(">III", size, size2, 0x44332211) + be
                break
        sf.mark_dirty()
        out = sf.build()
        with open(path, "wb") as fh:
            fh.write(out)
        self.path = path
        return len(out)
