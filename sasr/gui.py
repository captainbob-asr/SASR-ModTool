"""Tkinter GUI for the SASR Mod Tool (Windows; works on any platform with Tk)."""
import os
import queue
import shutil
import struct
import sys
import tempfile
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from . import __version__, abc, msa, ops, ps3stz, stz, was, wavio

APP_TITLE = "SASR Mod Tool"


def read_file(path):
    with open(path, "rb") as f:
        return f.read()


def write_with_backup(path, data):
    if os.path.exists(path) and not os.path.exists(path + ".bak"):
        try:
            shutil.copyfile(path, path + ".bak")
        except OSError:
            pass
    with open(path, "wb") as f:
        f.write(data)


def checker(w, h, size=8):
    ys, xs = np.mgrid[0:h, 0:w]
    c = (((xs // size) + (ys // size)) & 1) * 40 + 90
    return np.stack([c, c, c], -1).astype(np.float32)


def compose_preview(rgba, mode):
    """mode: 'both' | 'color' | 'alpha' -> PIL RGB image."""
    h, w = rgba.shape[:2]
    if mode == "alpha":
        a = rgba[..., 3]
        return Image.fromarray(np.stack([a, a, a], -1), "RGB")
    if mode == "color":
        return Image.fromarray(np.ascontiguousarray(rgba[..., :3]), "RGB")
    a = rgba[..., 3:4].astype(np.float32) / 255.0
    out = rgba[..., :3].astype(np.float32) * a + checker(w, h) * (1 - a)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), "RGB")


class Worker:
    """Run a function in a thread; poll results on the Tk main loop."""

    def __init__(self, root, progress_bar=None):
        self.root = root
        self.q = queue.Queue()
        self.bar = progress_bar
        self.busy = False

    def run(self, fn, done, status=None):
        if self.busy:
            return
        self.busy = True

        def progress(p):
            self.q.put(("p", p))

        def target():
            try:
                self.q.put(("ok", fn(progress)))
            except Exception as ex:  # noqa
                self.q.put(("err", (ex, traceback.format_exc())))

        threading.Thread(target=target, daemon=True).start()
        self.root.after(80, lambda: self._poll(done))

    def _poll(self, done):
        finished = False
        try:
            while True:
                kind, val = self.q.get_nowait()
                if kind == "p":
                    if self.bar is not None:
                        self.bar["value"] = max(0, min(100, val * 100))
                else:
                    finished = True
                    self.busy = False
                    if self.bar is not None:
                        self.bar["value"] = 0
                    done(kind == "ok", val)
                    break
        except queue.Empty:
            pass
        if not finished:
            self.root.after(80, lambda: self._poll(done))


# =============================================================================== STZ tab
class StzTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.stz = None
        self.pc = None          # PC / Arcade / mobile .stz (own container class)
        self.star = None        # mobile .star (starfile.StarFile)
        self.star_tabs = {}     # label -> starfile.StarText
        self.star_table = tk.StringVar(value="A_EN")
        self.pc_text = []       # [(block entry, TextBlock)] of the PC container
        self._pc_snap = {}
        self.items = None       # non-Wii platforms: texture list [{label, w, h, fmt, decode, replace}]
        self.path = None
        self.dirty = False
        self.ptex = []  # list of (PtexBlock)
        self.tex_refs = []  # (PtexBlock, entry index)
        self.text = []  # list of TextBlock
        self.str_refs = []  # (TextBlock, index)
        self.encoding = tk.StringVar(value="utf-8")
        self.str_search = tk.StringVar()
        self.view_mode = tk.StringVar(value="both")
        self.zoom = tk.StringVar(value="200%")
        self._photo = None
        self._cur_tex = None
        self._build()

    # ---- layout
    def _build(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=6, pady=4)
        ttk.Button(bar, text="Open .stz…", command=self.open_dialog).pack(side="left")
        ttk.Button(bar, text="Open .star (Mobile)…", command=self.open_star_dialog).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Save", command=self.save).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Save As…", command=self.save_as).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Extract All…", command=self.extract_all).pack(side="left", padx=(18, 0))
        ttk.Button(bar, text="Convert X360 .stz → PC .stz…", command=self.app.convert_x360_stz).pack(side="left", padx=(18, 0))
        ttk.Button(bar, text="PC .stz → X360 .stz…", command=self.app.convert_pc_to_x360_stz).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="PC .stz → Wii .stz…", command=self.app.convert_pc_to_wii_stz).pack(side="left", padx=(6, 0))
        self.info = ttk.Label(bar, text="No file loaded")
        self.info.pack(side="left", padx=14)

        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True, padx=6, pady=(0, 6))

        # textures
        t = ttk.Frame(self.nb)
        self.nb.add(t, text="Textures")
        left = ttk.Frame(t)
        left.pack(side="left", fill="y", padx=(0, 6), pady=4)
        cols = ("n", "hash", "size", "fmt")
        self.tex_tree = ttk.Treeview(left, columns=cols, show="headings", height=20, selectmode="browse")
        for c, txt, w in (("n", "#", 40), ("hash", "Hash", 80), ("size", "Size", 80), ("fmt", "Format", 120)):
            self.tex_tree.heading(c, text=txt)
            self.tex_tree.column(c, width=w, anchor="w")
        sb = ttk.Scrollbar(left, orient="vertical", command=self.tex_tree.yview)
        self.tex_tree.configure(yscrollcommand=sb.set)
        self.tex_tree.pack(side="left", fill="y")
        sb.pack(side="left", fill="y")
        self.tex_tree.bind("<<TreeviewSelect>>", lambda e: self.show_texture())
        right = ttk.Frame(t)
        right.pack(side="left", fill="both", expand=True, pady=4)
        tb = ttk.Frame(right)
        tb.pack(fill="x")
        ttk.Button(tb, text="Export PNG…", command=self.export_png).pack(side="left")
        ttk.Button(tb, text="Replace from PNG…", command=self.replace_png).pack(side="left", padx=(6, 0))
        ttk.Button(tb, text="Import PNG folder…", command=self.import_folder).pack(side="left", padx=(6, 0))
        tb2 = ttk.Frame(right)
        tb2.pack(fill="x", pady=(4, 0))
        for text, val in (("Colour + alpha", "both"), ("Colour only", "color"), ("Alpha only", "alpha")):
            ttk.Radiobutton(tb2, text=text, value=val, variable=self.view_mode, command=self.show_texture).pack(side="left", padx=(0, 8))
        ttk.Label(tb2, text="Zoom:").pack(side="left", padx=(12, 2))
        zc = ttk.Combobox(tb2, textvariable=self.zoom, values=("50%", "100%", "200%", "300%", "400%"), width=6, state="readonly")
        zc.pack(side="left")
        zc.bind("<<ComboboxSelected>>", lambda e: self.show_texture())
        self.tex_info = ttk.Label(right, text="")
        self.tex_info.pack(fill="x", pady=(4, 2))
        cf = ttk.Frame(right)
        cf.pack(fill="both", expand=True)
        self.canvas = tk.Canvas(cf, bg="#2b2b2b", highlightthickness=0)
        hs = ttk.Scrollbar(cf, orient="horizontal", command=self.canvas.xview)
        vs = ttk.Scrollbar(cf, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(xscrollcommand=hs.set, yscrollcommand=vs.set)
        hs.pack(side="bottom", fill="x")
        vs.pack(side="right", fill="y")
        self.canvas.pack(side="left", fill="both", expand=True)

        # text
        x = ttk.Frame(self.nb)
        self.nb.add(x, text="Text strings")
        top = ttk.Frame(x)
        top.pack(fill="x", pady=4)
        ttk.Button(top, text="Export strings (.txt)…", command=self.export_strings).pack(side="left")
        ttk.Button(top, text="Import strings (.txt)…", command=self.import_strings).pack(side="left", padx=(6, 0))
        ttk.Label(top, text="Encoding:").pack(side="left", padx=(18, 2))
        ec = ttk.Combobox(top, textvariable=self.encoding, values=("utf-8", "latin-1", "cp1252"), width=8, state="readonly")
        ec.pack(side="left")
        ec.bind("<<ComboboxSelected>>", lambda e: self.reload_text())
        self.star_lbl = ttk.Label(top, text="Language table (.star):")
        self.star_cb = ttk.Combobox(top, textvariable=self.star_table, values=(), width=7, state="readonly")
        self.star_cb.bind("<<ComboboxSelected>>", lambda e: self.pick_star_table())
        sb = ttk.Frame(x)
        sb.pack(fill="x", pady=(0, 4))
        ttk.Label(sb, text="Search:").pack(side="left")
        se = ttk.Entry(sb, textvariable=self.str_search, width=40)
        se.pack(side="left", padx=4)
        se.bind("<Escape>", lambda e: self.str_search.set(""))
        self.str_search.trace_add("write", lambda *a: self.filter_strings())
        ttk.Button(sb, text="Clear", command=lambda: self.str_search.set("")).pack(side="left")
        self.str_count = ttk.Label(sb, text="")
        self.str_count.pack(side="left", padx=10)
        ttk.Label(sb, text="(matches text, hash or # - case-insensitive)").pack(side="left")
        mid = ttk.Frame(x)
        mid.pack(fill="both", expand=True)
        self.str_tree = ttk.Treeview(mid, columns=("n", "hash", "text"), show="headings", selectmode="browse")
        for c, txt, w in (("n", "#", 40), ("hash", "Hash", 80), ("text", "Text", 600)):
            self.str_tree.heading(c, text=txt)
            self.str_tree.column(c, width=w, anchor="w")
        ss = ttk.Scrollbar(mid, orient="vertical", command=self.str_tree.yview)
        self.str_tree.configure(yscrollcommand=ss.set)
        self.str_tree.pack(side="left", fill="both", expand=True)
        ss.pack(side="left", fill="y")
        self.str_tree.bind("<<TreeviewSelect>>", lambda e: self.show_string())
        bot = ttk.Frame(x)
        bot.pack(fill="x", pady=4)
        self.str_edit = tk.Text(bot, height=4, wrap="word")
        self.str_edit.pack(side="left", fill="x", expand=True)
        ttk.Button(bot, text="Apply to selected", command=self.apply_string).pack(side="left", padx=6)
        ttk.Label(x, text="Line breaks are real newlines in the box above. Keep placeholders like {0} intact. "
                          "Only characters present in the game's font will render.").pack(anchor="w")

        # raw blocks
        r = ttk.Frame(self.nb)
        self.nb.add(r, text="Raw blocks")
        self.blk_tree = ttk.Treeview(r, columns=("n", "tag", "size", "reloc"), show="headings", height=10, selectmode="browse")
        for c, txt, w in (("n", "#", 40), ("tag", "Tag", 80), ("size", "Data bytes", 110), ("reloc", "Reloc bytes", 110)):
            self.blk_tree.heading(c, text=txt)
            self.blk_tree.column(c, width=w, anchor="w")
        self.blk_tree.pack(fill="x", pady=4)
        bb = ttk.Frame(r)
        bb.pack(fill="x")
        ttk.Button(bb, text="Export data…", command=lambda: self.export_block(False)).pack(side="left")
        ttk.Button(bb, text="Replace data…", command=lambda: self.replace_block(False)).pack(side="left", padx=6)
        ttk.Button(bb, text="Export reloc…", command=lambda: self.export_block(True)).pack(side="left", padx=(18, 0))
        ttk.Button(bb, text="Replace reloc…", command=lambda: self.replace_block(True)).pack(side="left", padx=6)
        ttk.Label(r, wraplength=760, justify="left",
                  text="Blocks are the game's relocatable objects (PTEX textures, KFRM keyframes, OBJS HUD objects, "
                       "SCNE scenes, FONT fonts, TEXT strings). Data bytes include the 16-byte block header. When you "
                       "replace a block its size fields and padding are fixed automatically; pointer offsets inside the "
                       "block are your responsibility.").pack(anchor="w", pady=8)

    # ---- state helpers
    def set_dirty(self, v=True):
        self.dirty = v
        self.app.update_title()

    def need(self):
        if self.stz is None and self.pc is None and self.star is None:
            messagebox.showinfo(APP_TITLE, "Open an .stz or .star file first.")
            return False
        return True

    def confirm_discard(self):
        if self.dirty:
            return messagebox.askyesno(APP_TITLE, "The current .stz has unsaved changes. Discard them?")
        return True

    # ---- file ops
    def open_dialog(self):
        p = filedialog.askopenfilename(title="Open .stz", filetypes=[("STZ archives", "*.stz"), ("All files", "*.*")])
        if p:
            self.load(p)

    def load(self, path):
        if not self.confirm_discard():
            return
        pcf = None
        try:
            raw = read_file(path)
            if raw[:4] == b"STAr":
                return self._load_star(path, raw)
            from . import pcstz, iosstz
            if pcstz.is_pc(raw) or iosstz.is_ios(raw):
                pcf = pcstz.PcStz.parse(raw)
                f = None
            else:
                f = stz.StzFile.parse(raw)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Could not open file:\n%s" % ex)
            return
        self.stz, self.pc, self.path = f, pcf, path
        self.star = None
        self._star_widgets(False)
        self.set_dirty(False)
        if pcf is not None:
            self.ptex = []
            self._reload_pc()
            self.info.config(text="%s  -  %s .stz, %d blocks, %d atlases: textures, strings and raw blocks can be edited here; Save writes the file"
                                  % (os.path.basename(path), "Android/iOS" if getattr(pcf, "ios", False) else "PC/Arcade",
                                     len(pcf.blocks), len(self.items)))
            return
        self.items = None
        self.reload_all()
        msg = "%s  -  %d blocks" % (os.path.basename(path), len(f.blocks))
        if f.warnings:
            msg += "  (warning: %s)" % "; ".join(f.warnings)
        self.info.config(text=msg)
        if self.items is not None:
            plat = "PS3" if ps3stz.is_ps3(f) else "Wii U" if self._is_wiiu(f) else "Xbox 360"
            self.info.config(text=msg + "  -  %s .stz: atlases listed below (preview / Export PNG / same-size Replace); %s"
                             % (plat, "Extract all also writes cropped sprites (reference only)" if plat == "Xbox 360" else "strings are editable here"))
        if not f.blocks_ok:
            messagebox.showwarning(APP_TITLE, "This .stz does not use the standard block layout, so only raw segments "
                                              "could be read. Nothing can be edited.")

    # ---- mobile .star
    def open_star_dialog(self):
        p = filedialog.askopenfilename(title="Open mobile .star", filetypes=[("Mobile STAr files", "*.star"), ("All files", "*.*")])
        if p:
            self.load(p)

    def _star_widgets(self, on):
        if on:
            self.star_lbl.pack(side="left", padx=(18, 2))
            self.star_cb.pack(side="left")
        else:
            self.star_lbl.pack_forget()
            self.star_cb.pack_forget()

    def _load_star(self, path, raw):
        from . import starfile
        try:
            sf = starfile.StarFile(raw)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Could not open file:\n%s" % ex)
            return
        self.stz = self.pc = None
        self.star, self.path = sf, path
        if not self._load_star_view():
            self.star = None
            return
        self.set_dirty(False)
        self.info.config(text="%s  -  mobile .star, %d blocks, %d textures, %d language tables: textures (same size), strings and raw blocks can be edited; "
                              "Save writes the file (never tried in game)" % (os.path.basename(path), len(sf.entries), len(self.items), len(self.star_tabs)))

    def _load_star_view(self):
        """(Re)build the texture / string / block lists from self.star."""
        from . import starfile
        sf = self.star
        try:
            self.config(cursor="watch")
            self.update_idletasks()
            items = []
            for label, pe, ge, po in sf.parts():
                try:
                    tex = sf.textures_ex(pe, ge, po)
                except Exception:
                    continue
                for k, (w, h, a, off) in enumerate(tex):
                    items.append(dict(label="%s  #%d" % (label, k), w=w, h=h, fmt="RGBA8", name="%s_tex%d.png" % (label, k),
                                      decode=(lambda a=a: a),
                                      replace=(lambda img, a=a, ge=ge, off=off: (sf.write_pixels(ge, off, img), a.__setitem__(slice(None), img)))))
            tabs = starfile.text_tables(sf)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Could not read the file:\n%s" % ex)
            return False
        finally:
            self.config(cursor="")
        self.star_tabs, self.items, self.ptex = tabs, items, []
        labels = sorted(tabs)
        self.star_cb.config(values=labels)
        if self.star_table.get() not in tabs and labels:
            self.star_table.set(labels[0])
        self._star_widgets(True)
        self.text = [tabs[self.star_table.get()]] if tabs else []
        self.fill_textures()
        self.fill_strings()
        self.fill_blocks()
        self.canvas.delete("all")
        self.tex_info.config(text="")
        return True

    def pick_star_table(self):
        if self.star is not None:
            self.text = [self.star_tabs[self.star_table.get()]]
            self.fill_strings()

    def _commit_star_text(self):
        for tb in self.star_tabs.values():
            self.star.set_strings(tb.entry, tb.strings)

    # ---- texture lists of the non-Wii platforms (atlases): decode for the preview, replace for the editor
    def _reload_pc(self):
        """(Re)build the texture / string / block lists of a PC, Arcade or mobile .stz."""
        self.items = self._pc_items(self.pc)
        try:
            self.pc_text = self.pc.text_blocks(self.encoding.get())
        except Exception:
            self.pc_text = []
        self.text = [tb for _e, tb in self.pc_text]
        self._pc_snap = {id(tb): list(tb.strings) for tb in self.text}
        self.fill_textures()
        self.fill_strings()
        self.fill_blocks()
        self.canvas.delete("all")
        self.tex_info.config(text="")

    def _commit_pc_text(self):
        """Write the edited strings of the TEXT blocks back into the PC container (only blocks that changed)."""
        for entry, tb in self.pc_text:
            if list(tb.strings) != self._pc_snap.get(id(tb)):
                self.pc.commit_text(entry, tb)
                self._pc_snap[id(tb)] = list(tb.strings)

    @staticmethod
    def _is_wiiu(f):
        from . import wiiustz
        return wiiustz.is_wiiu(f)

    def _make_items(self, f):
        from . import x360
        try:
            if ps3stz.is_ps3(f):
                return self._ps3_items(f)
            if self._is_wiiu(f):
                return self._wiiu_items(f)
            if x360.is_x360(f):
                return self._x360_items(f)
        except Exception:
            pass
        return None

    def _ps3_items(self, f):
        sprites, texs, _ = ps3stz.parse_ptex(ps3stz._ptex(f).data, len(f.slot_raw[ps3stz.TEX_SLOT]))
        out = []
        for t in texs:
            def rep(img, t=t):
                if img.shape[:2] != (t.h, t.w):
                    raise ValueError("this atlas must stay %dx%d (got %dx%d)" % (t.w, t.h, img.shape[1], img.shape[0]))
                raw = bytearray(f.slot_raw[ps3stz.TEX_SLOT])
                raw[t.off:t.off + t.size] = ps3stz.encode(t, img)
                f.slot_raw[ps3stz.TEX_SLOT] = bytes(raw)
                f.slot_dirty[ps3stz.TEX_SLOT] = True
            out.append(dict(label="tex%03d" % t.index, w=t.w, h=t.h, fmt=ps3stz.FMT_NAMES.get(t.fmt & 0x9F, "?") + (" linear" if t.fmt & 0x20 else ""),
                            decode=(lambda t=t: ps3stz.decode(f, t)), replace=rep, name="tex%03d.png" % t.index))
        return out

    def _wiiu_items(self, f):
        from . import wiiustz
        sprites, texs, _ = wiiustz.parse_ptex(wiiustz._ptex_block(f).data, len(f.slot_raw[wiiustz.TEX_SLOT]))
        out = []
        for t in texs:
            def rep(img, t=t):
                raw = bytearray(f.slot_raw[wiiustz.TEX_SLOT])
                raw[t.off:t.off + t.size] = wiiustz.encode(t, img)
                f.slot_raw[wiiustz.TEX_SLOT] = bytes(raw)
                f.slot_dirty[wiiustz.TEX_SLOT] = True
            out.append(dict(label="tex%03d" % t.index, w=t.w, h=t.h, fmt=wiiustz.FMT_NAMES[t.fmt],
                            decode=(lambda t=t: wiiustz.decode(f, t)), replace=rep, name="tex%03d.png" % t.index))
        return out

    def _x360_items(self, f):
        from . import x360
        pdata, gs = x360.locate(f)
        pt = x360.X360Ptex(pdata)
        names = {x360.FMT_8888: "A8R8G8B8", x360.FMT_DXT1: "DXT1", x360.FMT_DXT3: "DXT3", x360.FMT_DXT5: "DXT5"}
        out = []
        for k, (off, fmt, en, w, h) in enumerate(pt.atlases):
            out.append(dict(label="atlas %02d" % k, w=w, h=h, fmt=names.get(fmt, "0x%02X" % fmt),
                            decode=(lambda k=k: pt.decode_atlas(k, f.slot_raw[gs])),
                            replace=(lambda img, k=k: x360.replace_atlas(f, k, img)), name="%02d.png" % k))
        return out

    def _pc_items(self, pcf):
        sprites, blobs = pcf.atlases()
        out = []
        for k, blob in enumerate(blobs):
            w, h, fmt = pcf.blob_info(blob)
            out.append(dict(label="tex%03d" % k, w=w, h=h, fmt=fmt,
                            decode=(lambda k=k: pcf.decode_blob(pcf.atlases()[1][k])),
                            replace=(lambda img, k=k: pcf.replace_atlas(k, img)), name="tex%03d.png" % k))
        return out

    def save(self):
        if not self.need():
            return
        if not self.path:
            return self.save_as()
        self._write(self.path)

    def save_as(self):
        if not self.need():
            return
        ext = ".star" if self.star is not None else ".stz"
        p = filedialog.asksaveasfilename(title="Save " + ext, defaultextension=ext,
                                         initialfile=os.path.basename(self.path or "out" + ext),
                                         filetypes=[("Mobile STAr files", "*.star")] if self.star is not None else [("STZ archives", "*.stz")])
        if p:
            self._write(p)

    def _write(self, path):
        try:
            data = self.star.build() if self.star is not None else self.pc.build() if self.pc is not None else self.stz.build()
            write_with_backup(path, data)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Save failed:\n%s" % ex)
            return
        self.path = path
        self.set_dirty(False)
        self.info.config(text="Saved %s (%d bytes)" % (os.path.basename(path), len(data)))

    def extract_all(self):
        if not self.need():
            return
        d = filedialog.askdirectory(title="Extract everything to folder")
        if not d:
            return
        try:
            if self.star is not None:
                from . import starfile
                n, _s = starfile.extract_sf(self.star, d, path=self.path or "file.star")
            elif self.pc is not None:
                from . import pcstz
                n, _s = pcstz.extract(self.pc, d)
            else:
                n = ops.extract_all(self.stz, d, self.encoding.get())
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Extract failed:\n%s" % ex)
            return
        messagebox.showinfo(APP_TITLE, "Extracted %d textures, strings.txt and raw blocks to:\n%s" % (n, d))

    # ---- population
    def reload_all(self):
        ptex, text = ops.open_stz_objects(self.stz, self.encoding.get())
        self.ptex = [p for _, p in ptex]
        self.text = [t for _, t in text]
        self.items = self._make_items(self.stz)
        self.fill_textures()
        self.fill_strings()
        self.fill_blocks()
        self.canvas.delete("all")
        self.tex_info.config(text="")

    def fill_textures(self):
        self.tex_tree.delete(*self.tex_tree.get_children())
        self.tex_refs = []
        if self.items is not None:
            for n, it in enumerate(self.items):
                self.tex_tree.insert("", "end", iid=str(n), values=(n, it["label"], "%dx%d" % (it["w"], it["h"]), it["fmt"]))
            return
        n = 0
        for pt in self.ptex:
            for i, e in enumerate(pt.entries):
                self.tex_refs.append((pt, i))
                self.tex_tree.insert("", "end", iid=str(n), values=(n, "%08X" % e.hash, "%dx%d" % (e.w, e.h), e.format_name))
                n += 1

    def fill_strings(self):
        # rows hidden by the search box are detached and get_children() no longer lists them: delete them by id as well,
        # otherwise inserting the same ids for the next file fails with "Item 0 already exists"
        stale = [str(k) for k in range(len(getattr(self, "str_refs", [])))]
        self.str_tree.delete(*self.str_tree.get_children())
        for iid in stale:
            try:
                self.str_tree.delete(iid)
            except Exception:
                pass
        self.str_refs = []
        n = 0
        for tb in self.text:
            for i in range(tb.count):
                self.str_refs.append((tb, i))
                self.str_tree.insert("", "end", iid=str(n), values=(n, "%08X" % tb.hashes[i], ops.escape_text(tb.strings[i])))
                n += 1
        self.filter_strings()

    def filter_strings(self):
        """Show only the strings that contain the search text (rows are detached, not deleted, so edits keep working)."""
        q = self.str_search.get().strip().lower()
        shown = 0
        for n, (tb, i) in enumerate(self.str_refs):
            iid = str(n)
            ok = (not q) or q in tb.strings[i].lower() or q in ("%08x" % tb.hashes[i]) or q == str(n)
            if ok:
                self.str_tree.move(iid, "", "end")
                shown += 1
            else:
                self.str_tree.detach(iid)
        self.str_count.config(text=("%d of %d shown" % (shown, len(self.str_refs))) if q else "%d strings" % len(self.str_refs))

    def fill_blocks(self):
        self.blk_tree.delete(*self.blk_tree.get_children())
        if self.star is not None:
            for i, en in enumerate(self.star.entries):
                self.blk_tree.insert("", "end", iid=str(i), values=(i, en["name"], len(en["data"]), 0))
            return
        if self.pc is not None:
            for i, b in enumerate(self.pc.blocks):
                self.blk_tree.insert("", "end", iid=str(i), values=(i, b[0].decode("latin-1"), len(b[3]) + 16, len(b[4]) if b[4] else 0))
            return
        for i, b in enumerate(self.stz.blocks):
            self.blk_tree.insert("", "end", iid=str(i), values=(i, b.tag, len(b.data), len(b.reloc) if b.reloc else 0))

    def reload_text(self):
        if self.star is not None:
            return
        if self.pc is not None:
            self._commit_pc_text()
            self._reload_pc()
            return
        if self.stz is None:
            return
        _, text = ops.open_stz_objects(self.stz, self.encoding.get())
        self.text = [t for _, t in text]
        self.fill_strings()

    # ---- textures
    def sel_tex(self):
        s = self.tex_tree.selection()
        if not s:
            return None
        if self.items is not None:
            return (None, None, int(s[0]))
        return self.tex_refs[int(s[0])] + (int(s[0]),)

    def show_texture(self):
        sel = self.sel_tex()
        if not sel:
            return
        pt, i, n = sel
        self.canvas.delete("all")
        self._cur_tex = None
        if self.items is not None:
            it = self.items[n]
            try:
                rgba = np.ascontiguousarray(it["decode"]())
            except Exception as ex:
                self.tex_info.config(text="Decode error: %s" % ex)
                return
            e = None
        else:
            e = pt.entries[i]
            if not e.supported:
                self.tex_info.config(text="Texture #%d: format %d is not supported for preview/editing." % (n, e.fmt))
                return
            try:
                rgba = pt.decode(i)
            except Exception as ex:
                self.tex_info.config(text="Decode error: %s" % ex)
                return
        self._cur_tex = rgba
        img = compose_preview(rgba, self.view_mode.get())
        z = int(self.zoom.get().rstrip("%")) / 100.0
        if z != 1.0:
            img = img.resize((max(1, int(img.width * z)), max(1, int(img.height * z))),
                             Image.NEAREST if z > 1 else Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.create_image(0, 0, image=self._photo, anchor="nw")
        self.canvas.configure(scrollregion=(0, 0, img.width, img.height))
        if e is None:
            it = self.items[n]
            self.tex_info.config(text="#%d  %s  %dx%d  %s" % (n, it["label"], it["w"], it["h"], it["fmt"]))
            return
        self.tex_info.config(text="#%d  hash %08X  %dx%d (stored as %dx%d)  %s  u=%.4f v=%.4f" % (
            n, e.hash, e.w, e.h, e.pw, e.ph, e.format_name, e.u, e.v))

    def export_png(self):
        sel = self.sel_tex()
        if not sel:
            return
        pt, i, n = sel
        if self.items is not None:
            it = self.items[n]
            p = filedialog.asksaveasfilename(title="Export PNG", defaultextension=".png", initialfile=it["name"], filetypes=[("PNG", "*.png")])
            if p:
                try:
                    Image.fromarray(np.ascontiguousarray(it["decode"]()), "RGBA").save(p)
                except Exception as ex:
                    messagebox.showerror(APP_TITLE, "Export failed:\n%s" % ex)
            return
        e = pt.entries[i]
        if not e.supported:
            return messagebox.showinfo(APP_TITLE, "This texture format is not supported.")
        p = filedialog.asksaveasfilename(title="Export PNG", defaultextension=".png",
                                         initialfile=ops.tex_filename(n, e), filetypes=[("PNG", "*.png")])
        if p:
            ops.texture_to_image(pt, i).save(p)

    def replace_png(self):
        sel = self.sel_tex()
        if not sel:
            return
        pt, i, n = sel
        if self.items is not None:
            it = self.items[n]
            p = filedialog.askopenfilename(title="Replace with PNG (must be %dx%d)" % (it["w"], it["h"]),
                                           filetypes=[("Images", "*.png *.bmp *.tga *.jpg *.jpeg"), ("All files", "*.*")])
            if not p:
                return
            try:
                img = np.array(Image.open(p).convert("RGBA"))
                if img.shape[:2] != (it["h"], it["w"]):
                    return messagebox.showerror(APP_TITLE, "The image must stay %dx%d (got %dx%d)." % (it["w"], it["h"], img.shape[1], img.shape[0]))
                it["replace"](img)
            except Exception as ex:
                return messagebox.showerror(APP_TITLE, "Replace failed:\n%s" % ex)
            self.set_dirty()
            self.show_texture()
            return
        e = pt.entries[i]
        if not e.supported:
            return messagebox.showinfo(APP_TITLE, "This texture format cannot be re-encoded.")
        p = filedialog.askopenfilename(title="Replace with PNG", filetypes=[("Images", "*.png *.bmp *.tga *.jpg *.jpeg"), ("All files", "*.*")])
        if not p:
            return
        try:
            img = np.array(Image.open(p).convert("RGBA"))
            h, w = img.shape[:2]
            if (w, h) != (e.w, e.h):
                if not messagebox.askyesno(APP_TITLE, "The image is %dx%d but the original texture is %dx%d.\n\n"
                                           "The game's HUD layouts may assume the original size. Use it anyway?" % (w, h, e.w, e.h)):
                    return
            pt.replace(i, img)
            pt.rebuild()
            self.stz.mark_dirty()
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Replace failed:\n%s" % ex)
            return
        self.set_dirty()
        self.fill_textures()
        self.tex_tree.selection_set(str(n))
        self.show_texture()

    def import_folder(self):
        if not self.need():
            return
        d = filedialog.askdirectory(title="Folder of edited PNGs (as exported by Extract All)")
        if not d:
            return
        try:
            if self.pc is not None:
                from . import pcstz
                n = pcstz.import_textures(self.pc, d)
            else:
                n = ops.import_texture_dir(self.stz, d, self.encoding.get())
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Import failed:\n%s" % ex)
            return
        if n:
            self.set_dirty()
            if self.pc is not None:
                self._reload_pc()
            else:
                self.reload_all()
        messagebox.showinfo(APP_TITLE, "Replaced %d texture(s). Unchanged images are skipped." % n)

    # ---- text
    def sel_str(self):
        s = self.str_tree.selection()
        return (self.str_refs[int(s[0])] + (int(s[0]),)) if s else None

    def show_string(self):
        sel = self.sel_str()
        if not sel:
            return
        tb, i, n = sel
        self.str_edit.delete("1.0", "end")
        self.str_edit.insert("1.0", tb.strings[i])

    def apply_string(self):
        sel = self.sel_str()
        if not sel:
            return
        tb, i, n = sel
        new = self.str_edit.get("1.0", "end-1c")
        try:
            new.encode(self.encoding.get())
        except UnicodeEncodeError:
            return messagebox.showerror(APP_TITLE, "That text contains characters the chosen encoding cannot store.")
        tb.strings[i] = new
        tb.rebuild()
        if self.star is not None:
            self._commit_star_text()
        elif self.pc is not None:
            self._commit_pc_text()
        else:
            self.stz.mark_dirty()
        self.set_dirty()
        self.str_tree.item(str(n), values=(n, "%08X" % tb.hashes[i], ops.escape_text(new)))

    def export_strings(self):
        if not self.need() or not self.text:
            return
        p = filedialog.asksaveasfilename(title="Export strings", defaultextension=".txt", initialfile="strings.txt",
                                         filetypes=[("Text", "*.txt")])
        if p:
            with open(p, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
                f.write(ops.dump_strings(self.text))

    def import_strings(self):
        if not self.need() or not self.text:
            return
        p = filedialog.askopenfilename(title="Import strings", filetypes=[("Text", "*.txt"), ("All files", "*.*")])
        if not p:
            return
        try:
            n = ops.apply_strings(self.text, ops.load_strings(p))
        except Exception as ex:
            return messagebox.showerror(APP_TITLE, "Import failed:\n%s" % ex)
        if n:
            if self.star is not None:
                self._commit_star_text()
            elif self.pc is not None:
                self._commit_pc_text()
            else:
                self.stz.mark_dirty()
            self.set_dirty()
            self.fill_strings()
        messagebox.showinfo(APP_TITLE, "Changed %d string(s)." % n)

    # ---- raw blocks
    def sel_blk(self):
        s = self.blk_tree.selection()
        return int(s[0]) if s else None

    def export_block(self, reloc):
        n = self.sel_blk()
        if n is None:
            return
        if self.star is not None:
            if reloc:
                return messagebox.showinfo(APP_TITLE, "The .star blocks have no separate relocation table.")
            en = self.star.entries[n]
            p = filedialog.asksaveasfilename(title="Export", initialfile="%02d_%s.bin" % (n, en["name"]))
            if p:
                with open(p, "wb") as f:
                    f.write(en["data"])
            return
        if self.pc is not None:
            from . import pcstz
            e = self.pc.blocks[n]
            data = e[4] if reloc else e[0] + struct.pack("<II", e[1], e[2]) + pcstz.PC_MARKER + e[3]
            if not data:
                return messagebox.showinfo(APP_TITLE, "This block has no relocation table.")
            p = filedialog.asksaveasfilename(title="Export", initialfile="%02d_%s.%s" % (n, e[0].decode("latin-1"), "reloc" if reloc else "bin"))
            if p:
                with open(p, "wb") as f:
                    f.write(data)
            return
        b = self.stz.blocks[n]
        data = b.reloc if reloc else b.data
        if data is None:
            return messagebox.showinfo(APP_TITLE, "This block has no relocation table.")
        p = filedialog.asksaveasfilename(title="Export", initialfile="%02d_%s.%s" % (n, b.tag, "reloc" if reloc else "bin"))
        if p:
            with open(p, "wb") as f:
                f.write(data)

    def replace_block(self, reloc):
        n = self.sel_blk()
        if n is None:
            return
        p = filedialog.askopenfilename(title="Replace with file")
        if not p:
            return
        data = read_file(p)
        if self.star is not None:
            if reloc:
                return messagebox.showinfo(APP_TITLE, "The .star blocks have no separate relocation table.")
            en = self.star.entries[n]
            if data[:4] != en["data"][:4] and not messagebox.askyesno(APP_TITLE, "The new data's tag (%r) differs from the block's (%r). Continue?" % (data[:4], en["data"][:4])):
                return
            en["data"], en["name"] = bytes(data), data[:4].decode("latin-1")
            self.set_dirty()
            self._load_star_view()
            return
        if self.pc is not None:
            e = self.pc.blocks[n]
            if reloc:
                if data[:4] != b"RELO":
                    return messagebox.showerror(APP_TITLE, "A relocation table must start with 'RELO'.")
                e[4] = data
            else:
                if len(data) < 16:
                    return messagebox.showerror(APP_TITLE, "Block too small")
                if data[:4] != e[0] and not messagebox.askyesno(APP_TITLE, "The new data's tag (%r) differs from the block's (%r). Continue?" % (data[:4], e[0])):
                    return
                total = (len(data) + 0x3F) // 0x40 * 0x40
                keep = len(data) == e[1]                          # same size as before (an unedited export): keep the exact size fields
                e[0], e[1], e[2] = data[:4], total, (e[2] if keep else len(data) - 0x10)
                e[3] = data[16:] + b"\0" * (total - len(data))
            self._commit_pc_text()
            self.set_dirty()
            self._reload_pc()
            return
        b = self.stz.blocks[n]
        if reloc:
            if data[:4] != b"RELO":
                return messagebox.showerror(APP_TITLE, "A relocation table must start with 'RELO'.")
            b.reloc = data
        else:
            if data[:4] != b.data[:4]:
                if not messagebox.askyesno(APP_TITLE, "The new data's tag (%r) differs from the block's (%r). Continue?" % (data[:4], b.data[:4])):
                    return
            b.set_content(data)
        self.stz.mark_dirty()
        self.set_dirty()
        self.reload_all()


# =============================================================================== WAS tab
class WasTab(ttk.Frame):
    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.was = None
        self.path = None
        self.dirty = False
        self.pcm = None
        self.tmp_wav = None
        self.worker = None
        self._build()

    def _build(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=6, pady=4)
        ttk.Button(bar, text="Open .was…", command=self.open_dialog).pack(side="left")
        ttk.Button(bar, text="Save", command=self.save).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Save As…", command=self.save_as).pack(side="left", padx=(6, 0))

        box = ttk.LabelFrame(self, text="Stream")
        box.pack(fill="x", padx=6, pady=6)
        self.lbls = {}
        for r, (k, t) in enumerate((("file", "File"), ("ch", "Channels"), ("rate", "Sample rate"), ("len", "Length"),
                                    ("loop", "Loop flag"), ("size", "Size"))):
            ttk.Label(box, text=t + ":").grid(row=r, column=0, sticky="w", padx=8, pady=2)
            l = ttk.Label(box, text="-")
            l.grid(row=r, column=1, sticky="w", padx=8)
            self.lbls[k] = l

        act = ttk.LabelFrame(self, text="Audio")
        act.pack(fill="x", padx=6, pady=6)
        row = ttk.Frame(act)
        row.pack(fill="x", padx=8, pady=6)
        ttk.Button(row, text="▶ Play", command=self.play).pack(side="left")
        ttk.Button(row, text="■ Stop", command=self.stop).pack(side="left", padx=6)
        ttk.Button(row, text="Export WAV…", command=self.export_wav).pack(side="left", padx=(18, 0))
        row2 = ttk.Frame(act)
        row2.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(row2, text="New .was from WAV…", command=self.new_from_wav).pack(side="left")
        row3 = ttk.Frame(act)
        row3.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(row3, text="Batch .was → .wav…", command=self.app.batch_was_to_wav).pack(side="left")
        ttk.Button(row3, text="Batch .wav → .was…", command=self.app.batch_wav_to_was).pack(side="left", padx=(6, 0))

        self.status = ttk.Label(self, text="")
        self.status.pack(fill="x", padx=8)
        self.bar = ttk.Progressbar(self, maximum=100)
        self.bar.pack(fill="x", padx=8, pady=6)
        self.worker = Worker(self, self.bar)
        ttk.Label(self, wraplength=700, justify="left",
                  text="New .was from WAV converts a WAV (8/16/24/32-bit or float) to the game's format (Nintendo "
                       "DSP-ADPCM, interleaved) as a brand-new file that keeps the WAV's channel count and sample rate. "
                       "Then use Save to write it. To change an existing track, make a new .was and save it under the "
                       "original file name.").pack(anchor="w", padx=8, pady=8)

    def need(self):
        if self.was is None:
            messagebox.showinfo(APP_TITLE, "Open a .was file first.")
            return False
        return True

    def set_dirty(self, v=True):
        self.dirty = v
        self.app.update_title()

    def refresh(self):
        w = self.was
        self.lbls["file"].config(text=os.path.basename(self.path) if self.path else "(unsaved)" + (" *" if self.dirty else ""))
        self.lbls["ch"].config(text=str(w.num_channels))
        self.lbls["rate"].config(text="%d Hz" % w.sample_rate)
        m, s = divmod(w.duration, 60)
        self.lbls["len"].config(text="%d:%05.2f  (%d samples)" % (m, s, w.sample_count))
        self.lbls["loop"].config(text=str(w.loop_flag))
        self.lbls["size"].config(text="%d bytes when saved" % len(w.build()))

    def open_dialog(self):
        p = filedialog.askopenfilename(title="Open .was", filetypes=[("WAS audio", "*.was"), ("All files", "*.*")])
        if p:
            self.load(p)

    def load(self, path):
        if self.dirty and not messagebox.askyesno(APP_TITLE, "Discard unsaved changes to the current .was?"):
            return
        try:
            w = was.WasFile.parse(read_file(path))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Could not open file:\n%s" % ex)
            return
        self.stop()
        self.was, self.path, self.pcm = w, path, None
        self.set_dirty(False)
        self.refresh()
        self.status.config(text="Loaded. Audio is decoded the first time you play or export.")

    def save(self):
        if self.need():
            if self.path:
                self._write(self.path)
            else:
                self.save_as()

    def save_as(self):
        if not self.need():
            return
        p = filedialog.asksaveasfilename(title="Save .was", defaultextension=".was",
                                         initialfile=os.path.basename(self.path or "out.was"), filetypes=[("WAS audio", "*.was")])
        if p:
            self._write(p)

    def _write(self, path):
        try:
            write_with_backup(path, self.was.build())
        except Exception as ex:
            return messagebox.showerror(APP_TITLE, "Save failed:\n%s" % ex)
        self.path = path
        self.set_dirty(False)
        self.refresh()
        self.status.config(text="Saved %s" % os.path.basename(path))

    # ---- decode helpers
    def with_pcm(self, then):
        if self.pcm is not None:
            return then()
        w = self.was
        self.status.config(text="Decoding audio…")

        def done(ok, val):
            if not ok:
                self.status.config(text="")
                return messagebox.showerror(APP_TITLE, "Decode failed:\n%s" % val[0])
            self.pcm = val
            self.status.config(text="Decoded.")
            then()

        self.worker.run(lambda prog: w.decode_pcm(prog), done)

    def play(self):
        if not self.need():
            return

        def go():
            try:
                import winsound
            except ImportError:
                return messagebox.showinfo(APP_TITLE, "Playback needs Windows (winsound). Use Export WAV instead.")
            self.stop()
            fd, p = tempfile.mkstemp(suffix=".wav", prefix="sasr_")
            os.close(fd)
            wavio.write_wav(p, self.pcm, self.was.sample_rate)
            self.tmp_wav = p
            winsound.PlaySound(p, winsound.SND_FILENAME | winsound.SND_ASYNC)
            self.status.config(text="Playing…")

        self.with_pcm(go)

    def stop(self):
        try:
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
        if self.tmp_wav and os.path.exists(self.tmp_wav):
            try:
                os.remove(self.tmp_wav)
            except OSError:
                pass
        self.tmp_wav = None

    def export_wav(self):
        if not self.need():
            return
        p = filedialog.asksaveasfilename(title="Export WAV", defaultextension=".wav",
                                         initialfile=os.path.splitext(os.path.basename(self.path or "audio"))[0] + ".wav",
                                         filetypes=[("WAV", "*.wav")])
        if not p:
            return

        def go():
            wavio.write_wav(p, self.pcm, self.was.sample_rate)
            self.status.config(text="Exported %s" % os.path.basename(p))

        self.with_pcm(go)

    def new_from_wav(self):
        if self.dirty and not messagebox.askyesno(APP_TITLE, "Discard unsaved changes to the current .was?"):
            return
        p = filedialog.askopenfilename(title="Choose WAV", filetypes=[("WAV", "*.wav"), ("All files", "*.*")])
        if not p:
            return
        self.status.config(text="Encoding to DSP-ADPCM…")
        self.stop()

        def job(prog):
            return ops.wav_to_was(p, progress=prog)

        def done(ok, val):
            if not ok:
                self.status.config(text="")
                return messagebox.showerror(APP_TITLE, "Conversion failed:\n%s" % val[0])
            self.was = val
            self.path = None
            self.pcm = None
            self.set_dirty()
            self.refresh()
            self.status.config(text="Done. Press Save to write the new .was.")

        self.worker.run(job, done)


class MsaTab(ttk.Frame):
    """PS3 .msa (MSF / ATRAC3).  Needs ffmpeg (decode) and atracdenc (encode) - see msa.py."""

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.data = None
        self.path = None
        self.dirty = False
        self.pcm = None
        self.rate = 0
        self.tmp_wav = None
        self._build()

    def _build(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=6, pady=4)
        ttk.Button(bar, text="Open .msa\u2026", command=self.open_dialog).pack(side="left")
        ttk.Button(bar, text="Save", command=self.save).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Save As\u2026", command=self.save_as).pack(side="left", padx=(6, 0))
        box = ttk.LabelFrame(self, text="Stream")
        box.pack(fill="x", padx=6, pady=6)
        self.info = ttk.Label(box, text="(no file)", justify="left")
        self.info.pack(anchor="w", padx=8, pady=6)
        act = ttk.LabelFrame(self, text="Audio")
        act.pack(fill="x", padx=6, pady=6)
        row = ttk.Frame(act)
        row.pack(fill="x", padx=8, pady=6)
        ttk.Button(row, text="\u25b6 Play", command=self.play).pack(side="left")
        ttk.Button(row, text="\u25a0 Stop", command=self.stop).pack(side="left", padx=6)
        ttk.Button(row, text="Export WAV\u2026", command=self.export_wav).pack(side="left", padx=(18, 0))
        row2 = ttk.Frame(act)
        row2.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(row2, text="New .msa from WAV\u2026", command=self.new_from_wav).pack(side="left")
        row3 = ttk.Frame(act)
        row3.pack(fill="x", padx=8, pady=(0, 8))
        ttk.Button(row3, text="Batch .msa \u2192 .wav\u2026", command=self.app.batch_msa_to_wav).pack(side="left")
        ttk.Button(row3, text="Batch .wav \u2192 .msa\u2026", command=self.app.batch_wav_to_msa).pack(side="left", padx=(6, 0))
        self.status = ttk.Label(self, text="")
        self.status.pack(fill="x", padx=8)
        self.bar = ttk.Progressbar(self, maximum=100)
        self.bar.pack(fill="x", padx=8, pady=6)
        self.worker = Worker(self, self.bar)
        ttk.Label(self, wraplength=700, justify="left",
                  text="PS3 audio is ATRAC3 inside a Sony MSF container. Decoding uses ffmpeg, encoding uses atracdenc; "
                       "put ffmpeg.exe and atracdenc.exe next to sasr_modtool.py (or in a 'bin' folder / on PATH). "
                       "Replacing audio keeps the original file's codec (bitrate), channel count and sample rate. "
                       "The game loops music by itself, so no loop points are written.").pack(anchor="w", padx=8, pady=8)

    def need(self):
        if self.data is None:
            messagebox.showinfo(APP_TITLE, "Open a .msa file first.")
            return False
        return True

    def set_dirty(self, v=True):
        self.dirty = v
        self.app.update_title()

    def refresh(self):
        try:
            txt = msa.info(self.data)
        except Exception as e:
            txt = str(e)
        self.info.config(text=(os.path.basename(self.path) + "\n" if self.path else "") + txt)

    def open_dialog(self):
        p = filedialog.askopenfilename(title="Open .msa", filetypes=[("MSA audio", "*.msa"), ("All files", "*.*")])
        if p:
            self.load(p)

    def load(self, path):
        if self.dirty and not messagebox.askyesno(APP_TITLE, "Discard unsaved changes to the current .msa?"):
            return
        try:
            d = read_file(path)
            msa.MsaHeader(d)
        except Exception as e:
            return messagebox.showerror(APP_TITLE, "Cannot open %s:\n%s" % (path, e))
        self.data, self.path, self.pcm = d, path, None
        self.dirty = False
        self.refresh()
        self.app.update_title()
        self.status.config(text="Loaded.")

    def save(self):
        if self.need():
            if self.path:
                self._write(self.path)
            else:
                self.save_as()

    def save_as(self):
        if not self.need():
            return
        p = filedialog.asksaveasfilename(title="Save .msa", defaultextension=".msa",
                                         initialfile=os.path.basename(self.path or "out.msa"), filetypes=[("MSA audio", "*.msa")])
        if p:
            self._write(p)

    def _write(self, path):
        try:
            write_with_backup(path, self.data)
        except Exception as e:
            return messagebox.showerror(APP_TITLE, "Save failed:\n%s" % e)
        self.path = path
        self.set_dirty(False)
        self.refresh()
        self.status.config(text="Saved %s" % path)

    def with_pcm(self, then):
        if self.pcm is not None:
            return then()
        data = self.data
        self.status.config(text="Decoding audio\u2026")

        def done(ok, val):
            if not ok:
                self.status.config(text="")
                return messagebox.showerror(APP_TITLE, "Decode failed:\n%s" % val[0])
            self.pcm, self.rate = val
            self.status.config(text="Decoded.")
            then()

        self.worker.run(lambda prog: msa.msa_to_pcm(data), done)

    def play(self):
        if not self.need():
            return

        def go():
            try:
                import winsound
            except ImportError:
                return messagebox.showinfo(APP_TITLE, "Playback needs Windows (winsound). Use Export WAV instead.")
            self.stop()
            fd, p = tempfile.mkstemp(suffix=".wav", prefix="sasr_")
            os.close(fd)
            wavio.write_wav(p, self.pcm, self.rate)
            self.tmp_wav = p
            winsound.PlaySound(p, winsound.SND_FILENAME | winsound.SND_ASYNC)
            self.status.config(text="Playing\u2026")

        self.with_pcm(go)

    def stop(self):
        try:
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
        if self.tmp_wav and os.path.exists(self.tmp_wav):
            try:
                os.remove(self.tmp_wav)
            except OSError:
                pass
        self.tmp_wav = None

    def export_wav(self):
        if not self.need():
            return
        p = filedialog.asksaveasfilename(title="Export WAV", defaultextension=".wav",
                                         initialfile=os.path.splitext(os.path.basename(self.path or "audio"))[0] + ".wav",
                                         filetypes=[("WAV", "*.wav")])
        if not p:
            return

        def go():
            wavio.write_wav(p, self.pcm, self.rate)
            self.status.config(text="Exported %s" % os.path.basename(p))

        self.with_pcm(go)

    def _encode(self, template):
        p = filedialog.askopenfilename(title="Choose WAV", filetypes=[("WAV", "*.wav"), ("All files", "*.*")])
        if not p:
            return
        self.stop()
        self.status.config(text="Encoding to ATRAC3\u2026")

        def done(ok, val):
            if not ok:
                self.status.config(text="")
                return messagebox.showerror(APP_TITLE, "Conversion failed:\n%s" % val[0])
            self.data, self.pcm = val, None
            if template is None:
                self.path = None
            self.set_dirty()
            self.refresh()
            self.status.config(text="Done. Press Save to write the .msa.")

        self.worker.run(lambda prog: msa.wav_to_msa(p, template=template), done)

    def new_from_wav(self):
        self._encode(None)


class AbcTab(ttk.Frame):
    """.abc sound banks (Wii DSP / PC MS ADPCM / PS3 MSF / Xbox 360 XMA2): list, play, export, replace and rebuild streams."""

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.man = None
        self.streams = []
        self.orig = []
        self.path = None
        self.dirty = False
        self.tmp_wav = None
        self._build()

    def _build(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=6, pady=4)
        ttk.Button(bar, text="Open .abc\u2026", command=self.open_dialog).pack(side="left")
        ttk.Button(bar, text="Save", command=self.save).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Save As\u2026", command=self.save_as).pack(side="left", padx=(6, 0))
        self.fit = tk.BooleanVar(value=True)
        ttk.Checkbutton(bar, text="Keep offsets and size (a too-long stream gets a lower sample rate)", variable=self.fit).pack(side="left", padx=(18, 0))
        self.grow = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Allow longer streams (later streams move)", variable=self.grow).pack(side="left", padx=(12, 0))
        self.compact = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="Compact (streams back to back; offsets and size change)", variable=self.compact).pack(side="left", padx=(18, 0))
        ttk.Button(bar, text="Unpack all to folder\u2026", command=self.unpack_all).pack(side="right")
        ttk.Button(bar, text="Pack from folder\u2026", command=self.pack_folder).pack(side="right", padx=(0, 6))
        ttk.Button(bar, text="Convert to PC .abc\u2026", command=self.to_pc).pack(side="right", padx=(0, 6))
        self.info = ttk.Label(self, text="(no file)", justify="left")
        self.info.pack(anchor="w", padx=8)
        cols = ("n", "offset", "size", "slot", "info", "state")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", selectmode="browse", height=14)
        for c, t, w in (("n", "#", 40), ("offset", "Offset", 90), ("size", "Size", 80), ("slot", "Slot", 80),
                        ("info", "Stream", 260), ("state", "State", 120)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="w")
        self.tree.pack(fill="both", expand=True, padx=6, pady=4)
        row = ttk.Frame(self)
        row.pack(fill="x", padx=6, pady=2)
        ttk.Button(row, text="\u25b6 Play", command=self.play).pack(side="left")
        ttk.Button(row, text="\u25a0 Stop", command=self.stop).pack(side="left", padx=6)
        ttk.Button(row, text="Export WAV\u2026", command=self.export_wav).pack(side="left", padx=(18, 0))
        ttk.Button(row, text="Export raw stream\u2026", command=self.export_raw).pack(side="left", padx=6)
        ttk.Button(row, text="Replace stream\u2026", command=self.replace).pack(side="left", padx=(18, 0))
        ttk.Button(row, text="Revert stream", command=self.revert).pack(side="left", padx=6)
        self.status = ttk.Label(self, text="")
        self.status.pack(fill="x", padx=8)
        self.bar = ttk.Progressbar(self, maximum=100)
        self.bar.pack(fill="x", padx=8, pady=6)
        self.worker = Worker(self, self.bar)
        ttk.Label(self, wraplength=900, justify="left",
                  text="An .abc holds several complete audio streams back to back. By default every stream stays at its original offset and the file "
                       "keeps its size (the game refers to sounds by offset), so a replacement must fit the original slot. Wii: mono DSP-ADPCM "
                       "(WAV is re-encoded). PC: mono MS-ADPCM (WAV is re-encoded at the original sample rate). PS3: ATRAC3 in MSF (needs ffmpeg + atracdenc next to sasr_modtool.py). Xbox 360: XMA2 RIFF "
                       "(decoding to WAV needs ffmpeg; replace a stream with an XMA2 file made by Microsoft's xmaencode.exe).").pack(anchor="w", padx=8, pady=6)

    # ------------------------------------------------------------------ helpers
    def need(self):
        if self.man is None:
            messagebox.showinfo(APP_TITLE, "Open an .abc file first.")
            return False
        return True

    def selected(self):
        sel = self.tree.selection()
        if not sel:
            messagebox.showinfo(APP_TITLE, "Select a stream in the list first.")
            return None
        return int(sel[0])

    def set_dirty(self, v=True):
        self.dirty = v
        self.app.update_title()

    def refresh(self):
        keep = self.tree.selection()
        self.tree.delete(*self.tree.get_children())
        for i, ent in enumerate(self.man["streams"]):
            s = self.streams[i]
            slot = abc._slot(self.man, i)
            state = "replaced" if s != self.orig[i] else ""
            if len(s) > slot:
                state += " (too big!)"
            self.tree.insert("", "end", iid=str(i), values=(i, "0x%X" % ent["offset"], len(s), slot,
                                                            abc.stream_info(self.man["platform"], s), state))
        if keep and self.tree.exists(keep[0]):
            self.tree.selection_set(keep[0])
        plat = {"wii": "Wii (DSP ADPCM)", "ps3": "PS3 (MSF / ATRAC3)", "x360": "Xbox 360 (XMA2)", "pc": "PC (MS ADPCM)"}[self.man["platform"]]
        self.info.config(text="%s  -  %s  -  %d streams, %d bytes" % (os.path.basename(self.path or "(new)"), plat,
                                                                         len(self.streams), self.man["size"]))

    # ------------------------------------------------------------------ open / save
    def open_dialog(self):
        p = filedialog.askopenfilename(title="Open .abc", filetypes=[("ABC sound banks", "*.abc"), ("All files", "*.*")])
        if p:
            self.load(p)

    def load(self, path):
        if self.dirty and not messagebox.askyesno(APP_TITLE, "Discard unsaved changes to the current .abc?"):
            return
        try:
            man, data = abc.load(read_file(path))
        except Exception as e:
            return messagebox.showerror(APP_TITLE, "Cannot open %s:\n%s" % (path, e))
        self.man, self.streams, self.orig, self.path = man, data, list(data), path
        self.stop()
        self.dirty = False
        self.refresh()
        self.app.update_title()
        self.status.config(text="Loaded.")

    def build(self):
        return abc.assemble(self.man, self.streams, compact=self.compact.get(), grow=self.grow.get(), fit=self.fit.get())

    def save(self):
        if self.need():
            if self.path:
                self._write(self.path)
            else:
                self.save_as()

    def save_as(self):
        if not self.need():
            return
        p = filedialog.asksaveasfilename(title="Save .abc", defaultextension=".abc",
                                         initialfile=os.path.basename(self.path or "out.abc"), filetypes=[("ABC sound banks", "*.abc")])
        if p:
            self._write(p)

    def _sync_xml(self, data, path, src_abc=None):
        """PC banks: write the matching .xml (sizes/offsets/lengths from the saved .abc) next to `path`.
        The template is the .xml beside the saved file, else the one beside the file that was opened."""
        try:
            if abc.split(data)[0] != "pc":
                return ""
        except Exception:
            return ""
        out = os.path.splitext(path)[0] + ".xml"
        for c in (out, os.path.splitext(src_abc or "")[0] + ".xml"):
            if c and os.path.isfile(c):
                try:
                    txt, ch = abc.make_xml(data, abc.read_xml_text(c))
                    write_with_backup(out, txt.encode("utf-8"))
                    return "  +  %s (%d sounds updated)" % (os.path.basename(out), len(ch))
                except Exception as e:
                    return "  (.xml not written: %s)" % e
        return "  (no .xml found beside the .abc, so none written)"

    def _write(self, path):
        try:
            data = self.build()
            write_with_backup(path, data)
        except Exception as e:
            return messagebox.showerror(APP_TITLE, "Save failed:\n%s" % e)
        xmsg = self._sync_xml(data, path, self.path)
        if self.compact.get() or self.grow.get() or self.fit.get():
            # layout may have changed: the saved file is the new reference
            self.man, self.streams = abc.load(data)
        self.path = path
        self.orig = list(self.streams)
        self.set_dirty(False)
        self.refresh()
        self.status.config(text="Saved %s (%d bytes)%s" % (path, len(data), xmsg))

    # ------------------------------------------------------------------ stream actions
    def decode(self, i, then):
        plat, s = self.man["platform"], self.streams[i]
        self.status.config(text="Decoding stream %d\u2026" % i)

        def done(ok, val):
            self.status.config(text="")
            if not ok:
                return messagebox.showerror(APP_TITLE, "Decode failed:\n%s" % val[0])
            then(*val)

        self.worker.run(lambda prog: abc.stream_pcm(plat, s), done)

    def play(self):
        if not self.need():
            return
        i = self.selected()
        if i is None:
            return

        def go(pcm, rate):
            try:
                import winsound
            except ImportError:
                return messagebox.showinfo(APP_TITLE, "Playback needs Windows (winsound). Use Export WAV instead.")
            self.stop()
            fd, p = tempfile.mkstemp(suffix=".wav", prefix="sasr_")
            os.close(fd)
            wavio.write_wav(p, pcm, rate)
            self.tmp_wav = p
            winsound.PlaySound(p, winsound.SND_FILENAME | winsound.SND_ASYNC)
            self.status.config(text="Playing stream %d\u2026" % i)

        self.decode(i, go)

    def stop(self):
        try:
            import winsound
            winsound.PlaySound(None, winsound.SND_PURGE)
        except Exception:
            pass
        if self.tmp_wav and os.path.exists(self.tmp_wav):
            try:
                os.remove(self.tmp_wav)
            except OSError:
                pass
        self.tmp_wav = None

    def export_wav(self):
        if not self.need():
            return
        i = self.selected()
        if i is None:
            return
        p = filedialog.asksaveasfilename(title="Export WAV", defaultextension=".wav", initialfile="stream_%02d.wav" % i,
                                         filetypes=[("WAV", "*.wav")])
        if not p:
            return

        def go(pcm, rate):
            wavio.write_wav(p, pcm, rate)
            self.status.config(text="Exported %s" % os.path.basename(p))

        self.decode(i, go)

    def export_raw(self):
        if not self.need():
            return
        i = self.selected()
        if i is None:
            return
        ext = abc.EXT.get(self.man["platform"], "msf")
        p = filedialog.asksaveasfilename(title="Export raw stream", defaultextension="." + ext, initialfile="stream_%02d.%s" % (i, ext))
        if p:
            with open(p, "wb") as f:
                f.write(self.streams[i])
            self.status.config(text="Exported %s" % os.path.basename(p))

    def replace(self):
        if not self.need():
            return
        i = self.selected()
        if i is None:
            return
        plat = self.man["platform"]
        ext = {"wii": "*.dsp", "x360": "*.xma *.wav", "ps3": "*.msf *.msa", "pc": "*.adpcm"}[plat]
        p = filedialog.askopenfilename(title="Replace stream %d with\u2026" % i,
                                       filetypes=[("Audio", "*.wav " + ext if plat != "x360" else ext), ("All files", "*.*")])
        if not p:
            return
        if p.lower().endswith(".wav"):
            self.status.config(text="Encoding\u2026")
            old = self.streams[i]

            def done(ok, val):
                self.status.config(text="")
                if not ok:
                    return messagebox.showerror(APP_TITLE, "Conversion failed:\n%s" % val[0])
                self._set(i, val)
                if abc.LAST_NOTE:
                    self.status.config(text="Stream %d: %s" % (i, abc.LAST_NOTE))

            def enc(prog):
                pcm, rate = wavio.read_wav(p)
                lim = abc._slot(self.man, i) if (plat == "pc" and self.fit.get() and not self.grow.get() and not self.compact.get()) else None
                return abc.encode_stream(plat, pcm, rate, old, lim)

            self.worker.run(enc, done)
        else:
            try:
                d = read_file(p)
                if plat == "x360" and abc._xma_end(d, 0) is None:
                    raise abc.AbcError("this is not an XMA2 RIFF file")
                if plat == "pc" and abc._pc_end(d, 0) is None:
                    raise abc.AbcError("this is not an MS-ADPCM WAVE file")
                if plat == "ps3" and d[:4] != b"MSF\x02":
                    raise abc.AbcError("this is not a PS3 MSF stream")
                if plat == "wii":
                    abc.detect(d)
            except Exception as e:
                return messagebox.showerror(APP_TITLE, "Cannot use %s:\n%s" % (os.path.basename(p), e))
            self._set(i, d)

    def _set(self, i, data):
        self.streams[i] = data
        self.set_dirty()
        self.refresh()
        slot = abc._slot(self.man, i)
        self.status.config(text="Stream %d replaced (%d bytes, slot %d)%s" % (
            i, len(data), slot, "" if len(data) <= slot or self.compact.get() or self.grow.get() else (" - longer than its slot: it will be fitted (sample rate lowered / end trimmed)" if self.fit.get() else " - too big for its slot: shorten it or tick a longer-streams option")))

    def revert(self):
        if not self.need():
            return
        i = self.selected()
        if i is None:
            return
        self.streams[i] = self.orig[i]
        self.set_dirty(any(a != b for a, b in zip(self.streams, self.orig)))
        self.refresh()

    # ------------------------------------------------------------------ folders
    def unpack_all(self):
        if not self.need():
            return
        d = filedialog.askdirectory(title="Output folder")
        if not d:
            return
        try:
            buf = read_file(self.path) if (self.path and not self.dirty) else self.build()
        except Exception as e:
            return messagebox.showerror(APP_TITLE, "Cannot build the bank:\n%s" % e)

        def go(prog):
            return abc.unpack(buf, d, wavs=True, log=lambda m: None)

        def done(ok, val):
            self.status.config(text="")
            if not ok:
                return messagebox.showerror(APP_TITLE, "Unpack failed:\n%s" % val[0])
            messagebox.showinfo(APP_TITLE, "%d streams written to %s" % (val, d))

        self.status.config(text="Unpacking\u2026")
        self.worker.run(go, done)

    def to_pc(self):
        if not self.need():
            return
        if self.man.get("platform") == "pc":
            return messagebox.showinfo(APP_TITLE, "This is already a PC .abc.")
        p = filedialog.asksaveasfilename(title="Save as PC .abc", defaultextension=".abc", filetypes=[("ABC sound banks", "*.abc")])
        if not p:
            return
        try:
            buf = read_file(self.path) if (self.path and not self.dirty) else self.build()
        except Exception as e:
            return messagebox.showerror(APP_TITLE, "Cannot build the bank:\n%s" % e)

        lay = None
        if messagebox.askyesno(APP_TITLE, "Copy the layout (stream offsets and file size) of the retail PC .abc of this bank?\n\n"
                               "Recommended: the game finds sounds by offset.  Yes = pick the retail PC .abc, No = pack the streams back to back."):
            lp = filedialog.askopenfilename(title="Retail PC .abc of the same bank", filetypes=[("ABC sound banks", "*.abc")])
            if lp:
                lay = read_file(lp)

        def go(prog):
            data = abc.convert_to_pc(buf, log=lambda m: None, layout=lay)
            write_with_backup(p, data)
            return len(data)

        def done(ok, val):
            self.status.config(text="")
            if not ok:
                return messagebox.showerror(APP_TITLE, "Conversion failed:\n%s" % val[0])
            messagebox.showinfo(APP_TITLE, "Saved %s (%d bytes)" % (p, val))

        self.status.config(text="Converting\u2026")
        self.worker.run(go, done)

    def pack_folder(self):
        d = filedialog.askdirectory(title="Folder written by unpack (contains abc.json)")
        if not d:
            return
        p = filedialog.asksaveasfilename(title="Save .abc", defaultextension=".abc", filetypes=[("ABC sound banks", "*.abc")])
        if not p:
            return
        try:
            data = abc.pack(d, compact=self.compact.get(), grow=self.grow.get(), fit=self.fit.get())
            write_with_backup(p, data)
        except Exception as e:
            return messagebox.showerror(APP_TITLE, "Pack failed:\n%s" % e)
        xmsg = self._sync_xml(data, p, self.path)
        messagebox.showinfo(APP_TITLE, "Saved %s (%d bytes)%s" % (p, len(data), xmsg))


# =============================================================================== main window
class ModelTab(ttk.Frame):
    """.zif/.zig and .sif/.sig models (PC, Xbox 360, PS3, Wii): export / import geometry, textures, animations; conversions."""

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        pad = dict(padx=10, pady=4)
        ttk.Label(self, wrap=760, justify="left", text=(
            "Model files: .zif/.zig (PC, Xbox 360) and .sif/.sig (PS3, Wii). Export a model to OBJ, edit it in Blender "
            "(keep the object names and materials), then import it back into a copy of the original. Xbox 360 and PC "
            "files must be decompressed first.")).pack(anchor="w", **pad)
        groups = [
            ("Export (all platforms)", [
                ("Models → OBJ + textures…", app.export_models),
                ("Skeleton + animations → glTF…", app.export_anims),
                ("Model textures → PNGs…", app.model_tex_export),
            ]),
            ("Import (back into a copy of the original)", [
                ("Edited OBJ → PC .zif/.zig…", app.import_pc_obj),
                ("Edited OBJ → Xbox 360 .zif/.zig…", app.import_x360_obj),
                ("Edited OBJ → Wii .sif/.sig…", app.import_wii_obj),
                ("Edited animations (.json/.gltf) → .zif/.sif…", app.import_anims),
                ("Model textures: import PNGs…", app.model_tex_import),
            ]),
            ("Track data (PC .zif / Wii .sif tracks)", [
                ("Extract track data (collision, lap / racing line, cameras, logic)…", app.track_extract),
                ("Extract derived track data from a Mobile .sif/.sig…", app.track_extract_mobile),
                ("Import edited collision (collision.obj) into a track…", app.track_import_collision),
                ("Import edited lap data (waypoints.csv / lap_objects.csv) into a track…", app.track_import_lap),
                ("Import edited camera data (cameras.csv) into a track…", app.track_import_cameras),
                ("Convert TRAK v6/7 Track to TRAK V8 Track…", app.track_to_v8),
                ("Import cameras + intro/outro animation from an Xbox 360 track into a PC track…", app.track_camera_forest),
            ]),
            ("PS3 .zif/.zig compression", [
                ("Decompress PS3 .zif/.zig files…", app.ps3_decompress),
                ("Compress .zif/.zig files for PS3…", app.ps3_compress),
            ]),
            ("Convert", [
                ("Xbox 360 .zif/.zig (model or track) → PC…", app.convert_x360_model),
                ("Wii .sif/.sig (model or track) → PC .zif/.zig…", app.convert_wii_to_pc),
                ("PC model → Wii model (into a Wii .sif/.sig)…", app.pc2wii),
                ("New Wii model from a PC model (donor Wii model needed)…", app.pc2wii_new),
            ]),
        ]
        for title, items in groups:
            lf = ttk.LabelFrame(self, text=title)
            lf.pack(fill="x", **pad)
            for text, cmd in items:
                ttk.Button(lf, text=text, command=cmd).pack(anchor="w", padx=8, pady=3)


class TransformedTab(ttk.Frame):
    """Sonic & SEGA All-Stars Racing Transformed: PS3 .cpu/.gpu.sp3 and Wii U .cpu/.gpu.swu packages."""

    SP3 = [("SP3 cpu", "*.cpu.sp3"), ("All files", "*.*")]
    SWU = [("SWU cpu", "*.cpu.swu"), ("All files", "*.*")]
    SPC = [("SPC cpu", "*.cpu.spc"), ("All files", "*.*")]

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        pad = dict(padx=10, pady=4)
        ttk.Label(self, wrap=760, justify="left", text=(
            "Sonic & SEGA All-Stars Racing Transformed. Packages come as a pair: a .cpu file (the index) and a .gpu file "
            "(the data). Pick either one; the partner is found next to it automatically. PS3 uses .sp3, Wii U uses .swu.")
        ).pack(anchor="w", **pad)
        groups = [
            ("PS3  (.cpu.sp3 + .gpu.sp3)", [
                ("Asset list (info)…", self.sp3_info),
                ("Extract textures + asset list + point clouds…", self.sp3_extract),
                ("Import edited texture PNGs → new .gpu.sp3…", self.sp3_import),
                ("Export models → OBJ (with UVs)…", self.sp3_obj),
            ]),
            ("PC  (.cpu.spc + .gpu.spc)", [
                ("Extract textures (DDS + PNG) + models (OBJ + MTL)…", self.spc_extract),
                ("Import edited OBJ (fits into the original mesh room)…", self.spc_import),
                ("Replace character mesh from OBJ (any size / materials / UVs)…", self.spc_replace),
                ("Replace textures from a folder of PNGs (any size)…", self.spc_textures),
            ]),
            ("Wii U  (.cpu.swu + .gpu.swu)", [
                ("Package contents (info)…", self.swu_info),
                ("Extract textures (PNG) + models (OBJ)…", self.swu_extract),
                ("Skeletons → glTF…", self.swu_skeleton),
                ("Export textures → PNGs…", self.swu_tex_export),
                ("Import edited texture PNGs → new .gpu.swu…", self.swu_tex_import),
                ("Replace model from edited OBJ…", self.swu_import_obj),
                ("Replace avatar model from FBX (vertex colours)…", self.swu_import_fbx),
            ]),
        ]
        for title, items in groups:
            lf = ttk.LabelFrame(self, text=title)
            lf.pack(fill="x", **pad)
            for text, cmd in items:
                ttk.Button(lf, text=text, command=cmd).pack(anchor="w", padx=8, pady=3)
        ttk.Label(self, text="Output:").pack(anchor="w", padx=10)
        self.out = tk.Text(self, height=10, wrap="none")
        self.out.pack(fill="both", expand=True, padx=10, pady=(0, 8))

    def _log(self, s):
        self.out.insert("end", str(s) + "\n")
        self.out.see("end")
        self.update_idletasks()

    def _pair(self, kind, ft):
        cpu = filedialog.askopenfilename(title="Choose the .cpu.%s (or .gpu.%s)" % (kind, kind), filetypes=ft)
        if not cpu:
            return None
        if ".gpu." in os.path.basename(cpu):
            cpu, gpu = cpu.replace(".gpu.", ".cpu."), cpu
        else:
            gpu = cpu.replace(".cpu.", ".gpu.")
        for p in (cpu, gpu):
            if not os.path.isfile(p):
                messagebox.showerror(APP_TITLE, "Missing partner file:\n%s" % p)
                return None
        return cpu, gpu

    def _run(self, fn):
        try:
            fn()
        except Exception as ex:  # noqa
            self._log("error: %s" % ex)
            messagebox.showerror(APP_TITLE, str(ex))

    # ---- PS3
    def sp3_info(self):
        from . import sp3
        pr = self._pair("sp3", self.SP3)
        if pr:
            self._run(lambda: (self._log(sp3.info(read_file(pr[0]))), self._log(sp3.inventory(read_file(pr[0])))))

    def sp3_extract(self):
        self.app.sp3_extract()

    def sp3_import(self):
        self.app.sp3_import()

    def sp3_obj(self):
        from . import sp3mesh
        pr = self._pair("sp3", self.SP3)
        if not pr:
            return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return

        def go():
            n = sp3mesh.export_obj(read_file(pr[0]), out, log=self._log, gpu=read_file(pr[1]))
            self._log("%d model(s) written to %s" % (n, out))
            messagebox.showinfo(APP_TITLE, "%d model(s) written." % n)
        self._run(go)

    # ---- Wii U
    def swu_info(self):
        from . import swu
        pr = self._pair("swu", self.SWU)
        if not pr:
            return

        def go():
            pkg = swu.Package(read_file(pr[0]), read_file(pr[1]))
            self._log("%d records" % len(pkg.records))
            for r in pkg.of_type(swu.TEXTURE):
                t = pkg.texture_info(r)
                self._log("  texture %-40s %dx%d %s mips %d" % (pkg.name(r).split("/")[-1][:40], t["w"], t["h"], swu.FMT_NAMES.get(t["fmt"], hex(t["fmt"])), t["mips"]))
            for r in pkg.of_type(swu.MODEL):
                m = pkg.model(r)
                self._log("  model   %-40s %d primitives, %d triangles" % (m.name.split("|")[-1][:40], len(m.prims), sum(p["nidx"] // 3 for p in m.prims)))
        self._run(go)

    def _swu_out(self, fn_name, msg):
        pr = self._pair("swu", self.SWU)
        if not pr:
            return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return

        def go():
            fn_name(pr[0], pr[1], out)
            self._log(msg)
            messagebox.showinfo(APP_TITLE, "Done. Output in %s" % out)
        self._run(go)

    def swu_extract(self):
        from . import swu
        self._swu_out(lambda c, g, o: swu.extract(c, g, o, log=self._log), "Extraction finished.")

    def swu_import_obj(self):
        from . import swuimport
        pr = self._pair("swu", self.SWU)
        if not pr:
            return
        obj = filedialog.askopenfilename(title="Edited OBJ (as written by 'Extract textures + models'; its file name picks the model)",
                                         filetypes=[("OBJ", "*.obj"), ("All files", "*.*")])
        if not obj:
            return
        out = filedialog.asksaveasfilename(title="Output name (…_new.cpu.swu / …_new.gpu.swu are written)", initialfile="Avatar")
        if not out:
            return
        from tkinter import simpledialog
        mp = simpledialog.askstring(APP_TITLE, "Optional: send objects / materials to primitives, e.g.  body=0, shoes=1, shirt=2\n"
                                    "(blank = use object names prim0, prim1, ... as exported)", parent=self) or ""
        self._run(lambda: swuimport.import_obj(pr[0], pr[1], obj, out_prefix=out, log=self._log, mapping=mp))

    def swu_import_fbx(self):
        from . import swuimport
        pr = self._pair("swu", self.SWU)
        if not pr:
            return
        fbx = filedialog.askopenfilename(title="Binary FBX (textures next to it)", filetypes=[("FBX", "*.fbx"), ("All files", "*.*")])
        if not fbx:
            return
        out = filedialog.asksaveasfilename(title="Output name (…_new.cpu.swu / …_new.gpu.swu are written)", initialfile="Avatar")
        if not out:
            return
        self._run(lambda: swuimport.import_fbx(pr[0], pr[1], fbx, out_prefix=out, log=self._log))

    def swu_skeleton(self):
        from . import swuanim
        self._swu_out(lambda c, g, o: swuanim.export(c, g, o, log=self._log), "Skeletons written.")

    def swu_tex_export(self):
        from . import swu
        self._swu_out(lambda c, g, o: swu.export_textures(c, g, o, log=self._log), "Textures exported (edit them, keep the size).")

    def swu_tex_import(self):
        from . import swu
        pr = self._pair("swu", self.SWU)
        if not pr:
            return
        folder = filedialog.askdirectory(title="Folder with the edited PNGs")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save new .gpu.swu as", initialfile=os.path.basename(pr[1]),
                                           defaultextension=".swu", filetypes=[("SWU gpu", "*.gpu.swu"), ("All files", "*.*")])
        if not out:
            return

        def go():
            n = swu.import_textures(pr[0], pr[1], folder, out, log=self._log)
            self._log("replaced %s textures -> %s" % (n, out))
            messagebox.showinfo(APP_TITLE, "Saved. Use it with the original .cpu.swu.")
        self._run(go)


    # ---- PC (.spc)
    @staticmethod
    def _spc_names(base):
        base = base[:-8] if base.lower().endswith(".cpu.spc") else base
        base = base[:-8] if base.lower().endswith(".gpu.spc") else base
        return base + ".cpu.spc", base + ".gpu.spc"

    def _spc_save(self, pr):
        out = filedialog.asksaveasfilename(title="Output name (<name>.cpu.spc and <name>.gpu.spc are written)",
                                           initialfile=os.path.basename(pr[0]).replace(".cpu.spc", "_new"))
        return self._spc_names(out) if out else None

    @staticmethod
    def _tex_folder(folder):
        return {os.path.splitext(f)[0]: os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith((".png", ".jpg", ".jpeg", ".tga", ".bmp"))}

    def spc_extract(self):
        from . import spc
        pr = self._pair("spc", self.SPC)
        if not pr:
            return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return

        def go():
            spc.extract(pr[0], pr[1], out, log=self._log)
            messagebox.showinfo(APP_TITLE, "Done. textures/ and models/ are in %s" % out)
        self._run(go)

    def spc_import(self):
        from . import spc
        pr = self._pair("spc", self.SPC)
        if not pr:
            return
        obj = filedialog.askopenfilename(title="Edited OBJ (keep the file name from the extraction)", filetypes=[("OBJ", "*.obj"), ("All files", "*.*")])
        if not obj:
            return
        out = self._spc_save(pr)
        if not out:
            return

        def go():
            spc.import_obj(pr[0], pr[1], obj, out[0], out[1], log=self._log)
            messagebox.showinfo(APP_TITLE, "Saved %s and %s" % (os.path.basename(out[0]), os.path.basename(out[1])))
        self._run(go)

    def spc_replace(self):
        from . import spc
        pr = self._pair("spc", self.SPC)
        if not pr:
            return
        obj = filedialog.askopenfilename(title="New OBJ (keep the file name from the extraction, e.g. se_entity_dragon_meshes_219b00.obj; "
                                         "fitted to the original T-pose)", filetypes=[("OBJ", "*.obj"), ("All files", "*.*")])
        if not obj:
            return
        from tkinter import simpledialog
        mp = simpledialog.askstring(APP_TITLE, "Optional: map OBJ materials to model materials, e.g.  skin=0, hair=1, shoes=2\n"
                                    "(model materials 0-4; blank = match by mat_<hash> / texture name, else the body material)", parent=self) or ""
        mapping = dict(x.split("=", 1) for x in (t.strip() for t in mp.split(",")) if "=" in x)
        tex = {}
        if messagebox.askyesno(APP_TITLE, "Also replace textures?\nChoose a folder of PNGs named like the textures (dragon_diff.png, dragonhair_diff.png ...)."):
            folder = filedialog.askdirectory(title="Folder with the new textures")
            if folder:
                tex = self._tex_folder(folder)
        out = self._spc_save(pr)
        if not out:
            return

        def go():
            if tex:
                tmp = (out[0] + ".tmp", out[1] + ".tmp")
                spc.replace_character(pr[0], pr[1], obj, tmp[0], tmp[1], mat_map=mapping, log=self._log)
                try:
                    spc.replace_textures(tmp[0], tmp[1], tex, out[0], out[1], log=self._log)
                finally:
                    for t in tmp:
                        if os.path.exists(t):
                            os.remove(t)
            else:
                spc.replace_character(pr[0], pr[1], obj, out[0], out[1], mat_map=mapping, log=self._log)
            messagebox.showinfo(APP_TITLE, "Saved %s and %s" % (os.path.basename(out[0]), os.path.basename(out[1])))
        self._run(go)

    def spc_textures(self):
        from . import spc
        pr = self._pair("spc", self.SPC)
        if not pr:
            return
        folder = filedialog.askdirectory(title="Folder with the edited images (named like the textures, e.g. dragon_diff.png)")
        if not folder:
            return
        out = self._spc_save(pr)
        if not out:
            return

        def go():
            have = {os.path.splitext(os.path.basename(t["name"].replace(".texture", "")))[0].lower() for t in spc.textures(read_file(pr[0]), read_file(pr[1]))}
            tex = {k: v for k, v in self._tex_folder(folder).items() if k.lower() in have}
            if not tex:
                raise ValueError("no image in that folder matches a texture name")
            spc.replace_textures(pr[0], pr[1], tex, out[0], out[1], log=self._log)
            messagebox.showinfo(APP_TITLE, "Replaced %d textures. Saved %s and %s" % (len(tex), os.path.basename(out[0]), os.path.basename(out[1])))
        self._run(go)


class PackTab(ttk.Frame):
    """.xpac (PS3 / Xbox 360 / PC) and packres.png (Android, a resource pack): list, extract, pack (.xpac), cut samples."""

    def __init__(self, master, app):
        super().__init__(master)
        self.app = app
        self.path = None
        self.kind = None           # "xpac" or "packres"
        self.rows = []
        self.busy = False
        self._build()

    def _build(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=6, pady=4)
        ttk.Button(bar, text="Open .xpac / packres.png\u2026", command=self.open_dialog).pack(side="left")
        ttk.Button(bar, text="Extract all\u2026", command=lambda: self.extract(False)).pack(side="left", padx=(12, 0))
        ttk.Button(bar, text="Extract selected\u2026", command=lambda: self.extract(True)).pack(side="left", padx=(6, 0))
        ttk.Button(bar, text="Pack .xpac from folder\u2026", command=self.pack_folder).pack(side="right")
        ttk.Button(bar, text="Repack to .png (Android)\u2026", command=self.repack_png).pack(side="right", padx=(0, 6))
        ttk.Button(bar, text="Cut a sample\u2026", command=self.cut_dialog).pack(side="right", padx=(0, 6))
        self.info = ttk.Label(self, text="(no file)  .xpac = PS3 / Xbox 360 / PC packs; packres.png = the Android resource pack (not an image).", justify="left")
        self.info.pack(anchor="w", padx=8)
        flt = ttk.Frame(self)
        flt.pack(fill="x", padx=6)
        ttk.Label(flt, text="Filter:").pack(side="left")
        self.flt = tk.StringVar()
        self.flt.trace_add("write", lambda *a: self._fill())
        ttk.Entry(flt, textvariable=self.flt, width=30).pack(side="left", padx=4)
        ttk.Label(flt, text="(Extract all uses the filter too, e.g. racers/ or tracks/)").pack(side="left")
        cols = ("name", "offset", "size", "note")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", selectmode="extended", height=16)
        for c, t, w in (("name", "Name / hash", 420), ("offset", "Offset", 110), ("size", "Size", 110), ("note", "", 160)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="w")
        sb = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y", padx=(0, 6), pady=4)
        self.tree.pack(fill="both", expand=True, padx=(6, 0), pady=4)
        self.status = ttk.Label(self, text="")
        self.status.pack(anchor="w", padx=8, side="bottom")

    # ---------------------------------------------------------------- loading
    def open_dialog(self):
        f = filedialog.askopenfilename(title=".xpac or packres.png", filetypes=[("Pack files", "*.xpac *.png *.bin *.pak"), ("All files", "*.*")])
        if f:
            self.load(f)

    def load(self, path):
        from . import packres, xpac
        size = os.path.getsize(path)
        rows, kind = [], None
        try:
            with open(path, "rb") as fh:
                if path.lower().endswith(".xpac"):
                    kinds = ("xpac", "packres")
                else:
                    kinds = ("packres", "xpac")
                err = None
                for k in kinds:
                    try:
                        if k == "packres":
                            ents, end = packres.read_table(fh)
                            rows = [(n, off, sz, "" if off + sz <= size else "beyond end of file") for n, sz, off in ents]
                        else:
                            en, start, ents, extra = xpac.read_table(fh, size, full=True)
                            rows = [("%08X" % h, off, sz, ("zlib" if extra[h][1] == 1 else "") + ("" if off + sz <= size else " beyond end")) for h, off, sz in ents]
                        kind = k
                        break
                    except Exception as ex:
                        err = ex
                if kind is None:
                    raise ValueError("neither an .xpac nor a packres file (%s)" % err)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Cannot read %s:\n%s" % (os.path.basename(path), ex))
            return
        self.path, self.kind, self.rows = path, kind, rows
        self._name_job = None
        if kind == "xpac":
            self._name_xpac(path, size, ents, extra, en)
        self.info.config(text="%s  |  %s  |  %d entries  |  %.1f MB" % (os.path.basename(path), ".xpac" if kind == "xpac" else "packres (Android)", len(rows), size / 1048576.0))
        self._fill()

    def _name_xpac(self, path, size, ents, extra, en):
        """Give the .xpac entries their file names (as the extractor does) in the background; the hashes show meanwhile."""
        import threading
        from . import xpac
        job = self._name_job = object()
        self.status.config(text="reading file names\u2026")

        def work():
            named, firsts = {}, {}
            try:
                with open(path, "rb") as fh:
                    named = xpac.racer_names(fh, ents, en, size)
                    for h, off, sz in ents:
                        if h not in named and off + sz <= size and extra[h][1] != 1:
                            fh.seek(off)
                            firsts[h] = fh.read(min(4096, sz))
            except Exception:
                pass
            rows = []
            for h, off, sz in ents:
                nm = named.get(h) or "Unknown/%08X%s" % (h, xpac.guess_ext(firsts[h]) if h in firsts else "")
                rows.append((nm, off, sz, ("zlib" if extra[h][1] == 1 else "") + ("" if off + sz <= size else " beyond end")))
            self._named = (job, rows)

        self._named = None
        t = threading.Thread(target=work, daemon=True)
        t.start()

        def poll():
            if job is not self._name_job:
                return
            if t.is_alive():
                self.after(200, poll)
                return
            self.status.config(text="")
            if self._named and self._named[0] is job:
                self.rows = self._named[1]
                self._fill()
        self.after(200, poll)

    def _fill(self):
        self.tree.delete(*self.tree.get_children())
        q = self.flt.get().strip().lower()
        for i, (n, off, sz, note) in enumerate(self.rows):
            if q and q not in n.lower():
                continue
            self.tree.insert("", "end", iid=str(i), values=(n, off, sz, note))

    # ---------------------------------------------------------------- actions
    def _run(self, work, done_msg):
        if self.busy:
            return
        import threading
        self.busy = True
        self.status.config(text="working\u2026")
        res = {}

        def target():
            try:
                res["v"] = work()
            except Exception as ex:
                res["e"] = ex

        def poll():
            if t.is_alive():
                self.after(200, poll)
                return
            self.busy = False
            self.status.config(text="")
            if "e" in res:
                messagebox.showerror(APP_TITLE, str(res["e"]))
            else:
                messagebox.showinfo(APP_TITLE, done_msg(res["v"]))
        t = threading.Thread(target=target, daemon=True)
        t.start()
        self.after(200, poll)

    def extract(self, selected):
        from . import packres, xpac
        if not self.path:
            self.open_dialog()
            if not self.path:
                return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return
        path = self.path
        if self.kind == "packres":
            names = None
            if selected:
                names = [self.rows[int(i)][0] for i in self.tree.selection()]
                if not names:
                    messagebox.showinfo(APP_TITLE, "Select some files first.")
                    return
            q = self.flt.get().strip()
            if names:
                only = None
                chosen = set(names)
            else:
                only, chosen = ([q] if q else None), None

            def work():
                if chosen is None:
                    return packres.extract(path, out, only, log=lambda s: None)
                n = 0
                for nm in chosen:
                    n += packres.extract_exact(path, out, nm)
                return n
            self._run(work, lambda n: "Extracted %d file(s) to\n%s" % (n, out))
        else:
            if selected:
                messagebox.showinfo(APP_TITLE, "An .xpac is extracted as a whole (files are named by hash).")

            def work2():
                return xpac.unpack_file(path, out)
            self._run(work2, lambda r: "Extracted %d file(s)." % r[0] + ("\n%d entries lie outside this file (a cut sample?) and were skipped." % r[1] if r[1] else ""))

    def pack_folder(self):
        from . import xpac
        folder = filedialog.askdirectory(title="Folder made by xpac extract (contains xpac.json)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save .xpac as", defaultextension=".xpac", filetypes=[("XPAC archive", "*.xpac")])
        if not out:
            return
        self._run(lambda: xpac.pack_file(folder, out), lambda r: "Packed.")

    def repack_png(self):
        from . import packres
        orig = self.path if self.kind == "packres" else None
        if orig is None and messagebox.askyesno(APP_TITLE, "Use the original packres.png as a template?\n(Keeps the file order and header; files missing from the folder are copied from it.)"):
            orig = filedialog.askopenfilename(title="Original packres.png", filetypes=[("packres", "*.png *.bin"), ("All files", "*.*")])
            orig = orig or None
        folder = filedialog.askdirectory(title="Folder with the files (as extracted)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save packres as", initialfile="packres.png", defaultextension=".png", filetypes=[("packres.png", "*.png"), ("All files", "*.*")])
        if not out:
            return
        if orig and os.path.abspath(orig) == os.path.abspath(out):
            messagebox.showerror(APP_TITLE, "Save to a different file than the original.")
            return
        self._run(lambda: packres.pack(folder, out, orig, log=lambda s: None), lambda r: "Packed %d files, %.1f MB." % (r[0], r[1] / 1048576.0))

    def cut_dialog(self):
        from . import xpac
        f = self.path or filedialog.askopenfilename(title="Huge file to cut a sample from")
        if not f:
            return
        win = tk.Toplevel(self)
        win.title("Cut a sample")
        win.transient(self)
        ttk.Label(win, text=os.path.basename(f)).grid(row=0, column=0, columnspan=3, padx=10, pady=(10, 4), sticky="w")
        ttk.Label(win, text="Size of each piece (MB):").grid(row=1, column=0, padx=10, sticky="w")
        mb = tk.StringVar(value="8")
        ttk.Entry(win, textvariable=mb, width=8).grid(row=1, column=1, sticky="w")
        both = tk.BooleanVar(value=True)
        ttk.Checkbutton(win, text="Cut the start AND the end (two files)", variable=both).grid(row=2, column=0, columnspan=3, padx=10, pady=4, sticky="w")

        def go():
            try:
                m = float(mb.get())
            except ValueError:
                return
            base = filedialog.asksaveasfilename(title="Save sample as (the end piece gets _tail)", initialfile=os.path.basename(f) + ".head", parent=win)
            if not base:
                return
            win.destroy()

            def work():
                n1 = xpac.cut(f, base, m)
                n2 = 0
                if both.get():
                    n2 = xpac.cut(f, os.path.splitext(base)[0] + "_tail" + os.path.splitext(base)[1], m, tail=True)
                return n1, n2
            self._run(work, lambda r: "Wrote %d bytes%s." % (r[0], " and %d bytes (tail)" % r[1] if r[1] else ""))
        ttk.Button(win, text="Cut\u2026", command=go).grid(row=3, column=0, padx=10, pady=10, sticky="w")
        ttk.Button(win, text="Cancel", command=win.destroy).grid(row=3, column=1, pady=10, sticky="w")


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(APP_TITLE)
        self.geometry("1020x700")
        self.minsize(820, 560)
        try:
            style = ttk.Style(self)
            if "vista" in style.theme_names():
                style.theme_use("vista")
        except Exception:
            pass
        self.nb = ttk.Notebook(self)
        self.nb.pack(fill="both", expand=True)
        self.stz_tab = StzTab(self.nb, self)
        self.was_tab = WasTab(self.nb, self)
        self.nb.add(self.stz_tab, text="  .stz  (textures / text / blocks)  ")
        self.nb.add(self.was_tab, text="  .was  (audio)  ")
        self.msa_tab = MsaTab(self.nb, self)
        self.nb.add(self.msa_tab, text="  .msa  (PS3 audio)  ")
        self.abc_tab = AbcTab(self.nb, self)
        self.nb.add(self.abc_tab, text="  .abc  (sound banks)  ")
        self.model_tab = ModelTab(self.nb, self)
        self.nb.add(self.model_tab, text="  .zif/.zig  (models)  ")
        self.pack_tab = PackTab(self.nb, self)
        self.nb.add(self.pack_tab, text="  .xpac (Console/PC)/.png (Android)  ")
        self.transformed_tab = TransformedTab(self.nb, self)
        self.nb.add(self.transformed_tab, text="  Sonic & All-Stars Racing Transformed  ")
        menu = tk.Menu(self)
        fm = tk.Menu(menu, tearoff=0)
        fm.add_command(label="Open…", command=self.open_any, accelerator="Ctrl+O")
        fm.add_command(label="Save", command=self.save_current, accelerator="Ctrl+S")
        fm.add_separator()
        fm.add_command(label="Exit", command=self.on_close)
        menu.add_cascade(label="File", menu=fm)
        tm = tk.Menu(menu, tearoff=0)
        tm.add_command(label="Convert PC/Arcade .stz → PS3 .stz…", command=self.convert_pc_stz)
        tm.add_command(label="Convert PC/Arcade .stz → Xbox 360 .stz…", command=self.convert_pc_to_x360_stz)
        tm.add_command(label="Convert PC/Arcade .stz → Wii .stz…", command=self.convert_pc_to_wii_stz)
        tm.add_command(label="Transformed .sp3: extract textures…", command=self.sp3_extract)
        tm.add_command(label="Transformed .sp3: import textures…", command=self.sp3_import)
        tm.add_command(label="PS3 / Xbox 360 .xpac → extract…", command=self.xpac_extract)
        tm.add_command(label="PS3 .xpac ← pack from folder…", command=self.xpac_pack)
        tm.add_command(label="Cut a small sample out of a huge file…", command=self.cut_sample)
        tm.add_command(label="Wwise .wem → .wav (batch)…", command=self.batch_wem_to_wav)
        tm.add_command(label="Wwise .pck (soundbanks/streams) → extract…", command=self.akpk_extract)
        tm.add_command(label="Wwise .pck ← pack from folder…", command=self.akpk_pack)
        menu.add_cascade(label="Tools", menu=tm)
        hm = tk.Menu(menu, tearoff=0)
        hm.add_command(label="About / format notes", command=self.about)
        menu.add_cascade(label="Help", menu=hm)
        self.config(menu=menu)
        self.bind("<Control-o>", lambda e: self.open_any())
        self.bind("<Control-s>", lambda e: self.save_current())
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.update_title()

    def update_title(self):
        t = APP_TITLE
        if self.stz_tab.path:
            t += " - " + os.path.basename(self.stz_tab.path) + (" *" if self.stz_tab.dirty else "")
        if self.was_tab.path or self.was_tab.dirty:
            t += "  |  " + (os.path.basename(self.was_tab.path) if self.was_tab.path else "(new .was)") + (" *" if self.was_tab.dirty else "")
        if self.abc_tab.path or self.abc_tab.dirty:
            t += "  |  " + (os.path.basename(self.abc_tab.path) if self.abc_tab.path else "(new .abc)") + (" *" if self.abc_tab.dirty else "")
        self.title(t)

    def open_path(self, path):
        ext = os.path.splitext(path)[1].lower()
        if ext == ".msa" or read_file(path)[:3] == b"MSF":
            self.nb.select(self.msa_tab)
            self.msa_tab.load(path)
        elif ext == ".abc":
            self.nb.select(self.abc_tab)
            self.abc_tab.load(path)
        elif ext == ".was" or read_file(path)[:4] == b"iSWS":
            self.nb.select(self.was_tab)
            self.was_tab.load(path)
        else:
            self.nb.select(self.stz_tab)
            self.stz_tab.load(path)

    def open_any(self):
        p = filedialog.askopenfilename(title="Open", filetypes=[("SASR files", "*.stz *.star *.was *.msa *.abc"), ("All files", "*.*")])
        if p:
            self.open_path(p)

    def save_current(self):
        cur = self.nb.select()
        (self.stz_tab if cur == str(self.stz_tab) else self.msa_tab if cur == str(self.msa_tab)
         else self.abc_tab if cur == str(self.abc_tab) else self.was_tab).save()

    def on_close(self):
        if (self.stz_tab.dirty or self.was_tab.dirty or self.msa_tab.dirty or self.abc_tab.dirty) and not messagebox.askyesno(APP_TITLE, "There are unsaved changes. Quit anyway?"):
            return
        self.was_tab.stop()
        self.msa_tab.stop()
        self.abc_tab.stop()
        self.destroy()

    def batch_was_to_wav(self):
        files = filedialog.askopenfilenames(title="Choose .was files", filetypes=[("WAS audio", "*.was")])
        if not files:
            return
        out = filedialog.askdirectory(title="Output folder for .wav files")
        if not out:
            return
        errors = []
        for i, f in enumerate(files):
            self.title("%s - converting %d/%d" % (APP_TITLE, i + 1, len(files)))
            self.update_idletasks()
            try:
                w = was.WasFile.parse(read_file(f))
                wavio.write_wav(os.path.join(out, os.path.splitext(os.path.basename(f))[0] + ".wav"), w.decode_pcm(), w.sample_rate)
            except Exception as ex:
                errors.append("%s: %s" % (os.path.basename(f), ex))
        self.update_title()
        messagebox.showinfo(APP_TITLE, "Done. %d file(s) converted.%s" % (len(files) - len(errors), ("\n\nErrors:\n" + "\n".join(errors)) if errors else ""))

    def batch_msa_to_wav(self):
        from . import msa
        files = filedialog.askopenfilenames(title="Choose .msa files", filetypes=[("MSA audio", "*.msa")])
        if not files:
            return
        out = filedialog.askdirectory(title="Output folder for .wav files")
        if not out:
            return
        errors = []
        for i, f in enumerate(files):
            self.title("%s - converting %d/%d" % (APP_TITLE, i + 1, len(files)))
            self.update_idletasks()
            try:
                pcm, rate = msa.msa_to_pcm(read_file(f))
                wavio.write_wav(os.path.join(out, os.path.splitext(os.path.basename(f))[0] + ".wav"), pcm, rate)
            except Exception as ex:
                errors.append("%s: %s" % (os.path.basename(f), ex))
        self.update_title()
        messagebox.showinfo(APP_TITLE, "Done. %d file(s) converted.%s" % (len(files) - len(errors), ("\n\nErrors:\n" + "\n".join(errors)) if errors else ""))

    def batch_wav_to_was(self):
        self.batch_wav_export("was")

    def batch_wav_to_msa(self):
        self.batch_wav_export("msa")

    def batch_wav_export(self, fmt="was"):
        files = filedialog.askopenfilenames(title="Choose .wav files", filetypes=[("WAV audio", "*.wav")])
        if not files:
            return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return
        tdir = None

        def prog(i, n, name):
            self.title("%s - converting %d/%d" % (APP_TITLE, i, n))
            self.update_idletasks()
        ok, errors, notes = ops.batch_wav_export(list(files), out, fmt, template_dir=tdir,
                                                 lowercase=(fmt == "msa"), progress=prog)
        self.update_title()
        msg = "Done. %d file(s) written." % len(ok)
        if errors:
            msg += "\n\nErrors:\n" + "\n".join(errors)
        messagebox.showinfo(APP_TITLE, msg)

    _MODEL_TYPES = [("Model info files", "*.zif *.sif"), ("All files", "*.*")]

    def _model_pair(self, title):
        info = filedialog.askopenfilename(title=title, filetypes=self._MODEL_TYPES)
        if not info:
            return None, None
        base, ext = os.path.splitext(info)
        gpu = base + (".sig" if ext.lower() == ".sif" else ".zig")
        if not os.path.isfile(gpu):
            gpu = filedialog.askopenfilename(title="Choose the matching .zig / .sig", filetypes=[("GPU data", "*.zig *.sig"), ("All files", "*.*")])
            if not gpu:
                return None, None
        return info, gpu

    def model_tex_export(self):
        from . import modeltex
        info, gpu = self._model_pair("Choose the .zif / .sif (PC, Xbox 360, PS3 or Wii)")
        if not info:
            return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return
        try:
            n = modeltex.export(read_file(info), read_file(gpu), out, "auto", os.path.splitext(info)[1])
            messagebox.showinfo(APP_TITLE, "Exported %d texture(s) to the 'textures' folder.\nEdit the PNGs (keep their size), then use \"Model textures: import PNGs…\"." % n)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def model_tex_import(self):
        from . import modeltex
        info, gpu = self._model_pair("Original .zif / .sif")
        if not info:
            return
        folder = filedialog.askdirectory(title="Folder with the edited PNGs (the export folder or its 'textures' folder)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save new .zig / .sig as", initialfile=os.path.basename(gpu))
        if not out:
            return
        try:
            n = modeltex.import_files(info, gpu, folder, out)
            messagebox.showinfo(APP_TITLE, "Saved. %d texture(s) replaced.\nUse this file with the original .zif / .sif (it does not change)." % n)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Import failed:\n%s" % ex)

    def convert_wii_to_pc(self):
        """Wii .sif/.sig -> PC .zif/.zig (wii2pc): the Wii geometry goes into a copy of a PC .zif/.zig of the same model or track."""
        from . import wii2pc, wii2pcfull
        sif, sig = self._model_pair("Choose the Wii .sif (model or track) to convert")
        if not sif:
            return
        try:
            from . import wiitrackdata as _WD
            _b = read_file(sif)
            is_track = _WD._body(_b, _WD._chain(_b), b"TRAK") is not None
        except Exception:
            is_track = False
        messagebox.showinfo(APP_TITLE, "Next: choose the PC .zif/.zig of the SAME %s. It is the donor: it supplies everything the Wii file does not have "
                            "(%s) and the Wii geometry and textures replace its own." %
                            ("track" if is_track else "model", "collision, lap / racing line data, cameras, effects" if is_track else "shaders, bounding volumes, skeleton unless you convert it"))
        zif, zig = self._model_pair("Choose the donor PC .zif (same model / track)")
        if not zif:
            return
        full = False
        if not is_track:
            full = messagebox.askyesno(APP_TITLE, "Also convert the skeleton and the animation clips (wii2pc --full)?\n\n"
                                       "Yes: the Wii skeleton and clips are re-encoded as PC clips.\nNo: geometry and textures only.")
        ozif = filedialog.asksaveasfilename(title="Save the PC .zif as", initialfile=os.path.basename(zif), defaultextension=".zif")
        if not ozif:
            return
        ozig = os.path.splitext(ozif)[0] + ".zig"
        try:
            args = (read_file(zif), read_file(zig), read_file(sif), read_file(sig))
            z, g, rep = wii2pcfull.convert(*args) if full else wii2pc.convert(*args)
            with open(ozif, "wb") as fh:
                fh.write(z)
            with open(ozig, "wb") as fh:
                fh.write(g)
            messagebox.showinfo(APP_TITLE, "Saved %s and %s\n\n%s" % (os.path.basename(ozif), os.path.basename(ozig), "\n".join(rep[-6:])))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Conversion failed:\n%s" % ex)

    def pc2wii(self):
        from . import wiiwrite
        zif, zig = self._model_pair("Choose the PC .zif (the geometry source)")
        if not zif:
            return
        sif, sig = self._model_pair("Choose the Wii .sif of the same model (the template)")
        if not sif:
            return
        osif = filedialog.asksaveasfilename(title="Save new Wii .sif as", initialfile=os.path.basename(sif))
        if not osif:
            return
        osig = os.path.splitext(osif)[0] + os.path.splitext(sig)[1]
        try:
            nsif, nsig, rep = wiiwrite.convert(read_file(zif), read_file(zig), read_file(sif), read_file(sig))
            with open(osif, "wb") as fh:
                fh.write(nsif)
            with open(osig, "wb") as fh:
                fh.write(nsig)
            messagebox.showinfo(APP_TITLE, "Saved %s and %s\n\n%s" % (os.path.basename(osif), os.path.basename(osig), rep[-1]))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Conversion failed:\n%s" % ex)

    def pc2wii_new(self):
        from . import wiinew
        zif, zig = self._model_pair("Choose the PC .zif of the model to convert (e.g. Banjo)")
        if not zif:
            return
        sif, sig = self._model_pair("Choose a Wii .sif of another character (donor, e.g. Amy)")
        if not sif:
            return
        osif = filedialog.asksaveasfilename(title="Save new Wii .sif as", initialfile="Banjo.sif")
        if not osif:
            return
        osig = os.path.splitext(osif)[0] + os.path.splitext(sig)[1]
        try:
            nsif, nsig, rep = wiinew.build(read_file(zif), read_file(zig), read_file(sif), read_file(sig))
            with open(osif, "wb") as fh:
                fh.write(nsif)
            with open(osig, "wb") as fh:
                fh.write(nsig)
            messagebox.showinfo(APP_TITLE, "Saved %s and %s\n\n%s" % (os.path.basename(osif), os.path.basename(osig), "\n".join(rep[-6:])))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Conversion failed:\n%s" % ex)

    def sp3_extract(self):
        from . import sp3
        cpu = filedialog.askopenfilename(title="Choose the .cpu.sp3", filetypes=[("SP3 cpu", "*.cpu.sp3"), ("All files", "*.*")])
        if not cpu:
            return
        gpu = cpu.replace(".cpu.sp3", ".gpu.sp3")
        if not os.path.isfile(gpu):
            gpu = filedialog.askopenfilename(title="Choose the matching .gpu.sp3", filetypes=[("SP3 gpu", "*.gpu.sp3"), ("All files", "*.*")])
            if not gpu:
                return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return
        try:
            n = sp3.extract_textures(read_file(cpu), read_file(gpu), os.path.join(out, "textures"))
            messagebox.showinfo(APP_TITLE, "Extracted %d texture(s) to the 'textures' folder.\nEdit the PNGs (keep their size), then use \"Transformed .sp3: import textures…\"." % n)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def sp3_import(self):
        from . import sp3
        cpu = filedialog.askopenfilename(title="Original .cpu.sp3", filetypes=[("SP3 cpu", "*.cpu.sp3"), ("All files", "*.*")])
        if not cpu:
            return
        gpu = cpu.replace(".cpu.sp3", ".gpu.sp3")
        if not os.path.isfile(gpu):
            gpu = filedialog.askopenfilename(title="Original .gpu.sp3", filetypes=[("SP3 gpu", "*.gpu.sp3"), ("All files", "*.*")])
            if not gpu:
                return
        folder = filedialog.askdirectory(title="Folder with the edited PNGs (the 'textures' folder)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save new .gpu.sp3 as", initialfile=os.path.basename(gpu), defaultextension=".sp3",
                                           filetypes=[("SP3 gpu", "*.gpu.sp3"), ("All files", "*.*")])
        if not out:
            return
        try:
            data, n = sp3.import_textures(read_file(cpu), read_file(gpu), folder)
            write_with_backup(out, data)
            messagebox.showinfo(APP_TITLE, "Saved. %d texture(s) replaced. Use this .gpu.sp3 with the original .cpu.sp3 (it does not change)." % n)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Import failed:\n%s" % ex)

    def xpac_extract(self):
        from . import xpac
        f = filedialog.askopenfilename(title="PS3 / Xbox 360 .xpac file", filetypes=[("XPAC archive", "*.xpac")])
        if not f:
            return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return
        try:
            n, skipped = xpac.unpack_file(f, out)
            messagebox.showinfo(APP_TITLE, "Extracted %d file(s)." % n + ("\n%d entries lie outside this file (a cut sample?) and were skipped." % skipped if skipped else ""))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def cut_sample(self):
        from . import xpac
        f = filedialog.askopenfilename(title="Huge file to take a sample from (e.g. packfile.xpac)")
        if not f:
            return
        out = filedialog.asksaveasfilename(title="Save the sample as", initialfile=os.path.basename(f) + ".sample")
        if not out:
            return
        try:
            n = xpac.cut(f, out, 32)
            messagebox.showinfo(APP_TITLE, "Wrote the first 32 MB (%d bytes) to\n%s" % (n, out))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def batch_wem_to_wav(self):
        from . import wem
        files = filedialog.askopenfilenames(title="Choose .wem files", filetypes=[("Wwise audio", "*.wem")])
        if not files:
            return
        out = filedialog.askdirectory(title="Output folder for .wav files")
        if not out:
            return
        errors = []
        for i, f in enumerate(files):
            self.title("%s - converting %d/%d" % (APP_TITLE, i + 1, len(files)))
            self.update_idletasks()
            try:
                wem.wem_to_wav(f, os.path.join(out, os.path.splitext(os.path.basename(f))[0] + ".wav"))
            except Exception as ex:
                errors.append("%s: %s" % (os.path.basename(f), ex))
        self.update_title()
        messagebox.showinfo(APP_TITLE, "Done. %d file(s) converted.%s" % (len(files) - len(errors), ("\n\nErrors:\n" + "\n".join(errors)) if errors else ""))

    def akpk_extract(self):
        from . import akpk
        f = filedialog.askopenfilename(title="Wwise .pck file", filetypes=[("Wwise pack", "*.pck"), ("All files", "*.*")])
        if not f:
            return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return
        try:
            self.config(cursor="watch")
            self.update_idletasks()
            n = akpk.unpack(f, out)
            messagebox.showinfo(APP_TITLE, "Extracted %d file(s)." % n)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))
        finally:
            self.config(cursor="")

    def akpk_pack(self):
        from . import akpk
        folder = filedialog.askdirectory(title="Folder made by .pck extract (contains akpk.json)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save .pck as", defaultextension=".pck", filetypes=[("Wwise pack", "*.pck")])
        if not out:
            return
        try:
            n = akpk.pack(folder, out)
            messagebox.showinfo(APP_TITLE, "Saved %s (%d entries)" % (out, n))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def xpac_pack(self):
        from . import xpac
        folder = filedialog.askdirectory(title="Folder made by xpac extract (contains xpac.json)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save .xpac as", defaultextension=".xpac", filetypes=[("XPAC archive", "*.xpac")])
        if not out:
            return
        try:
            xpac.pack_file(folder, out)
            messagebox.showinfo(APP_TITLE, "Saved %s" % out)
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def batch_stz_extract(self):
        files = filedialog.askopenfilenames(title="Choose .stz files", filetypes=[("STZ archives", "*.stz")])
        if not files:
            return
        out = filedialog.askdirectory(title="Output folder (one sub-folder per .stz)")
        if not out:
            return
        errors = []
        for f in files:
            try:
                ops.extract_all(stz.StzFile.parse(read_file(f)), os.path.join(out, os.path.splitext(os.path.basename(f))[0]))
            except Exception as ex:
                errors.append("%s: %s" % (os.path.basename(f), ex))
        messagebox.showinfo(APP_TITLE, "Done.%s" % (("\n\nErrors:\n" + "\n".join(errors)) if errors else ""))

    def convert_x360_stz(self):
        from . import x360pc
        files = filedialog.askopenfilenames(title="Xbox 360 .stz files", filetypes=[("STZ archives", "*.stz")])
        if not files:
            return
        out = filedialog.askdirectory(title="Output folder for the PC .stz files")
        if not out:
            return
        errors = []
        for f in files:
            try:
                with open(os.path.join(out, os.path.basename(f)), "wb") as fh:
                    fh.write(x360pc.convert(read_file(f)))
            except Exception as ex:
                errors.append("%s: %s" % (os.path.basename(f), ex))
        messagebox.showinfo(APP_TITLE, "Done. %d file(s) converted.%s" % (len(files) - len(errors), ("\n\nErrors:\n" + "\n".join(errors)) if errors else ""))

    def export_models(self):
        from . import sif as sifmod
        f = filedialog.askopenfilename(title="Model .zif / .sif (PC, Xbox 360, PS3, Wii)",
                                       filetypes=[("Model", "*.zif *.sif"), ("All files", "*.*")])
        if not f:
            return
        g = os.path.splitext(f)[0] + (".sig" if f.lower().endswith(".sif") else ".zig")
        if not os.path.exists(g):
            g = filedialog.askopenfilename(title="Matching .zig / .sig", filetypes=[("Data", "*.zig *.sig"), ("All files", "*.*")])
            if not g:
                return
        out = filedialog.askdirectory(title="Output folder (use an empty one)")
        if not out:
            return
        try:
            lods = messagebox.askyesno(APP_TITLE, "Export every LOD level of each part?\n\nYes: all LODs (bike, kart and character parts; use the same choice when importing).\nNo: only the most detailed level.")
            model = sifmod.load(read_file(f), read_file(g))
            files = sifmod.export_obj(model, out, os.path.splitext(os.path.basename(f))[0], all_lods=lods, log=lambda s: None)
            messagebox.showinfo(APP_TITLE, "Wrote %d OBJ file(s) (+ MTL and textures) to\n%s" % (len(files), out))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def export_anims(self):
        from . import animexport
        f = filedialog.askopenfilename(title="Model .zif / .sif (PC, Xbox 360, PS3, Wii)",
                                       filetypes=[("Model", "*.zif *.sif"), ("All files", "*.*")])
        if not f:
            return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return
        try:
            split = messagebox.askyesno(APP_TITLE, "Write the rig and every animation as SEPARATE files?\n\nYes: <name>_rig.gltf (skeleton only) + one <name>_anim_<clip>.gltf per clip.\nNo: one .gltf with the skeleton and all clips.")
            files = animexport.export(f, out, log=lambda s: None, split=split)
            messagebox.showinfo(APP_TITLE, "Wrote %d file(s) to\n%s" % (len(files), out))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def import_anims(self):
        from . import animexport
        m = filedialog.askopenfilename(title="Original model .zif / .sif", filetypes=[("Model", "*.zif *.sif"), ("All files", "*.*")])
        if not m:
            return
        ed = filedialog.askopenfilename(title="Edited .json / .gltf from the export", filetypes=[("Animation", "*.json *.gltf *.glb"), ("All files", "*.*")])
        if not ed:
            return
        out = filedialog.asksaveasfilename(title="Save the new model as", initialfile=os.path.basename(m))
        if not out:
            return
        tree = None
        try:
            try:
                n = animexport.reimport(m, ed, out, log=lambda s: None)
            except animexport.AnimError as ex:
                if "pass --tree" not in str(ex):
                    raise
                from tkinter import simpledialog
                tree = simpledialog.askinteger(APP_TITLE, "Tree number of this .gltf (the N in ..._treeN):", minvalue=0)
                if tree is None:
                    return
                n = animexport.reimport(m, ed, out, tree=tree, log=lambda s: None)
            messagebox.showinfo(APP_TITLE, "Updated %d animation channel(s).\nSaved %s" % (n, out))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def _ps3z_batch(self, compress):
        from . import ps3z
        what = "compress" if compress else "decompress"
        files = filedialog.askopenfilenames(
            title="Choose the .zif / .zig files to %s (select both files of a model at once)" % what,
            filetypes=[("Model data", "*.zif *.zig"), ("All files", "*.*")])
        if not files:
            return
        out = filedialog.askdirectory(title="Output folder (the files keep their names)")
        if not out:
            return
        if os.path.abspath(out) == os.path.abspath(os.path.dirname(files[0])) and not messagebox.askyesno(
                APP_TITLE, "The output folder is the folder of the originals - files with the same name will be overwritten "
                "(a .bak copy is kept). Continue?"):
            return
        done, errs = [], []
        for f in files:
            try:
                data = read_file(f)
                if compress:
                    res = ps3z.compress(ps3z.strip_length_prefix(data))
                else:
                    res = ps3z.decompress(data)
                write_with_backup(os.path.join(out, os.path.basename(f)), res)
                done.append("%s  (%d -> %d bytes)" % (os.path.basename(f), len(data), len(res)))
            except Exception as ex:
                errs.append("%s: %s" % (os.path.basename(f), ex))
        msg = "%d file(s) %sed into %s" % (len(done), what, out) + ("\n\n" + "\n".join(done) if done else "")
        if errs:
            msg += "\n\nFailed:\n" + "\n".join(errs)
            if compress is False:
                msg += "\n\n(Files that are already decompressed cannot be decompressed again.)"
        (messagebox.showwarning if errs else messagebox.showinfo)(APP_TITLE, msg)

    def ps3_decompress(self):
        self._ps3z_batch(False)

    def ps3_compress(self):
        self._ps3z_batch(True)

    def import_wii_obj(self):
        from . import sifwiiimport
        sif_ = filedialog.askopenfilename(title="Original Wii .sif", filetypes=[("SIF", "*.sif")])
        if not sif_:
            return
        sig = filedialog.askopenfilename(title="Original Wii .sig", filetypes=[("SIG", "*.sig")])
        if not sig:
            return
        folder = filedialog.askdirectory(title="Folder with the edited *_treeNN.obj files (from the export)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save the new .sif as", initialfile=os.path.basename(sif_), defaultextension=".sif")
        if not out:
            return
        out_sig = os.path.splitext(out)[0] + ".sig"
        try:
            lods = messagebox.askyesno(APP_TITLE, "Were the OBJs exported with every LOD level?\n(Yes if you chose 'all LODs' when exporting.)")
            from . import sifpc, sifmobileimport
            with open(sif_, "rb") as fh:
                imp = sifmobileimport if sifpc.is_le_fore(fh.read()) else sifwiiimport     # mobile (iOS / Android) files use their own importer
            n = imp.import_obj(sif_, sig, folder, out, out_sig, all_lods=lods, log=lambda s: None)
            messagebox.showinfo(APP_TITLE, "%d vertex value(s) rewritten.\nSaved %s and %s" % (n, out, out_sig))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    # ------------------------------------------------------------------------------- track data
    _TRACK_TYPES = [("Track files", "*.zif *.sif"), ("All files", "*.*")]

    def track_extract(self):
        from . import wiitrackdata
        f = filedialog.askopenfilename(title="Track .zif (PC) or .sif (Wii)", filetypes=self._TRACK_TYPES)
        if not f:
            return
        sig = os.path.splitext(f)[0] + (".zig" if f.lower().endswith(".zif") else ".sig")
        out = filedialog.askdirectory(title="Output folder (a new sub-folder is not made: files go straight in)")
        if not out:
            return
        try:
            lines = []
            wiitrackdata.run(f, sig, out, log=lines.append)
            messagebox.showinfo(APP_TITLE, "\n".join(lines) + "\n\nFiles: collision.obj, waypoints.csv, racing_line.obj, lap_objects.csv/.obj, cameras.csv/.obj, logic.txt")
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def track_extract_mobile(self):
        from . import wiitrackbuild
        f = filedialog.askopenfilename(title="Mobile track .sif", filetypes=[("SIF", "*.sif"), ("All files", "*.*")])
        if not f:
            return
        sig = os.path.splitext(f)[0] + ".sig"
        if not os.path.exists(sig):
            sig = filedialog.askopenfilename(title="Mobile track .sig", filetypes=[("SIG", "*.sig")])
            if not sig:
                return
        out = filedialog.askdirectory(title="Output folder")
        if not out:
            return
        try:
            lines = []
            wiitrackbuild.mobile_track_data(open(f, "rb").read(), open(sig, "rb").read(), out, log=lines.append)
            messagebox.showinfo(APP_TITLE, "The mobile files store no collision / lap data, so it was DERIVED from the geometry.\n\n" + "\n".join(lines[-2:]) +
                                "\n\nFiles: collision.obj, waypoints.csv, racing_line.obj, lap_objects.csv/.obj, materials.csv")
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def track_import_collision(self):
        from . import trackedit
        f = filedialog.askopenfilename(title="Original track .zif (PC) or .sif (Wii)", filetypes=self._TRACK_TYPES)
        if not f:
            return
        obj = filedialog.askopenfilename(title="Edited collision.obj (keep the 'g surface_xxxxxxxx' groups to keep the surface types)", filetypes=[("OBJ", "*.obj")])
        if not obj:
            return
        out = filedialog.asksaveasfilename(title="Save the new track as", initialfile=os.path.basename(f), defaultextension=os.path.splitext(f)[1])
        if not out:
            return
        try:
            lines = []
            trackedit.import_collision(f, obj, out, log=lines.append)
            messagebox.showinfo(APP_TITLE, "\n".join(lines) + "\nSaved " + out + "\n(The .sig / .zig does not change.)")
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def track_camera_forest(self):
        from . import trackedit
        f = filedialog.askopenfilename(title="PC track .zif (its .zig must be next to it)", filetypes=[("PC track", "*.zif"), ("All files", "*.*")])
        if not f:
            return
        x = filedialog.askopenfilename(title="Xbox 360 version of the track .zif (its .zig must be next to it)", filetypes=[("Xbox 360 track", "*.zif"), ("All files", "*.*")])
        if not x:
            return
        out = filedialog.asksaveasfilename(title="Save the new PC .zif as (the .zig is written next to it)", initialfile=os.path.basename(f), defaultextension=".zif")
        if not out:
            return
        try:
            lines = []
            trackedit.import_camera_forest(f, os.path.splitext(f)[0] + ".zig", x, os.path.splitext(x)[0] + ".zig", out, os.path.splitext(out)[0] + ".zig", log=lines.append)
            messagebox.showinfo(APP_TITLE, "\n".join(lines[-2:]) + "\n\nThe whole cameras.Forest (replay / zone / scenic cameras and the intro / outro animation) now comes from the Xbox 360 track.")
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def track_to_v8(self):
        from . import trackedit
        f = filedialog.askopenfilename(title="Track .zif (PC) or .sif (Wii) with a TRAK version 6 or 7", filetypes=self._TRACK_TYPES)
        if not f:
            return
        out = filedialog.asksaveasfilename(title="Save the version 8 track as", initialfile=os.path.basename(f), defaultextension=os.path.splitext(f)[1])
        if not out:
            return
        try:
            lines = []
            trackedit.convert_trak_v8(f, out, log=lines.append)
            messagebox.showinfo(APP_TITLE, "\n".join(lines) + "\nSaved " + out + "\n(The .sig / .zig does not change.)")
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def track_import_lap(self):
        from . import trackedit
        f = filedialog.askopenfilename(title="Original track .zif (PC) or .sif (Wii)", filetypes=self._TRACK_TYPES)
        if not f:
            return
        if messagebox.askyesno(APP_TITLE, "Import an edited racing_line.obj?\n\nYes = pick the .obj (its route_0 line becomes the racing line)\nNo = pick the folder with the edited waypoints.csv / lap_objects.csv"):
            folder = filedialog.askopenfilename(title="Edited racing_line.obj", filetypes=[("OBJ", "*.obj"), ("All files", "*.*")])
        else:
            folder = filedialog.askdirectory(title="Folder with the edited waypoints.csv (and lap_objects.csv)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save the new track as", initialfile=os.path.basename(f), defaultextension=os.path.splitext(f)[1])
        if not out:
            return
        try:
            lines = []
            if folder.lower().endswith(".obj"):
                trackedit.import_racing_line(f, folder, out, log=lines.append)
            else:
                trackedit.import_lap(f, folder, out, log=lines.append)
            messagebox.showinfo(APP_TITLE, "\n".join(lines) + "\nSaved " + out + "\n(Waypoint graph, racing line and road edges are regenerated from the CSV; shortcut routes are dropped.)")
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def track_import_cameras(self):
        from . import trackedit
        f = filedialog.askopenfilename(title="Original track .zif (PC) or .sif (Wii)", filetypes=self._TRACK_TYPES)
        if not f:
            return
        src = filedialog.askopenfilename(title="Edited cameras.csv (or cameras.obj) - Cancel if the track has no cameras and you only want new ones placed", filetypes=[("Camera data", "*.csv *.obj"), ("All files", "*.*")])
        if not src:
            if not messagebox.askyesno(APP_TITLE, "No camera file chosen.\n\nIf the track has NO cameras, new ones can be added and placed along its racing line automatically. Do that?"):
                return
            src = None
        out = filedialog.asksaveasfilename(title="Save the new track as", initialfile=os.path.basename(f), defaultextension=os.path.splitext(f)[1])
        if not out:
            return
        try:
            lines = []
            trackedit.import_cameras(f, src, out, log=lines.append)
            messagebox.showinfo(APP_TITLE, "\n".join(lines) + "\nSaved " + out + "\n(Only the camera positions / rotations change; on a track that already has cameras the fly-through animation is not touched.)")
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def import_pc_obj(self):
        from . import sifpcimport
        zif = filedialog.askopenfilename(title="Original PC .zif", filetypes=[("ZIF", "*.zif")])
        if not zif:
            return
        zig = os.path.splitext(zif)[0] + ".zig"
        if not os.path.exists(zig):
            zig = filedialog.askopenfilename(title="Matching PC .zig", filetypes=[("ZIG", "*.zig")])
            if not zig:
                return
        folder = filedialog.askdirectory(title="Folder with the edited *_treeNN.obj files (from the export)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save the new .zif as", initialfile=os.path.basename(zif), defaultextension=".zif")
        if not out:
            return
        out_zig = os.path.splitext(out)[0] + ".zig"
        try:
            lods = messagebox.askyesno(APP_TITLE, "Were the OBJs exported with every LOD level?\n(Yes if you chose 'all LODs' when exporting.)")
            flip = messagebox.askyesno(APP_TITLE, "Does the OBJ come from outside the game (Blender, another tool, a model of another game) with the usual V-up UVs?\n\nYes = flip V (use this when the new textures come out upside down).\nNo = the OBJ was exported by this tool (default).")
            n = sifpcimport.import_obj(zif, zig, folder, out, out_zig, all_lods=lods, log=lambda s: None, flip_v=flip)
            messagebox.showinfo(APP_TITLE, "%d change(s) written.\nSaved %s and %s" % (n, out, out_zig))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def import_x360_obj(self):
        from . import sifx360import
        zif = filedialog.askopenfilename(title="Original Xbox 360 .zif (decompressed)", filetypes=[("ZIF", "*.zif")])
        if not zif:
            return
        zig = os.path.splitext(zif)[0] + ".zig"
        if not os.path.exists(zig):
            zig = filedialog.askopenfilename(title="Matching Xbox 360 .zig", filetypes=[("ZIG", "*.zig")])
            if not zig:
                return
        folder = filedialog.askdirectory(title="Folder with the edited *_treeNN.obj files (from the export)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save the new .zif as", initialfile=os.path.basename(zif), defaultextension=".zif")
        if not out:
            return
        out_zig = os.path.splitext(out)[0] + ".zig"
        try:
            lods = messagebox.askyesno(APP_TITLE, "Were the OBJs exported with every LOD level?\n(Yes if you chose 'all LODs' when exporting.)")
            flip = messagebox.askyesno(APP_TITLE, "Does the OBJ come from outside the game (Blender, another tool, a model of another game) with the usual V-up UVs?\n\nYes = flip V (use this when the new textures come out upside down).\nNo = the OBJ was exported by this tool (default).")
            n = sifx360import.import_obj(zif, zig, folder, out, out_zig, all_lods=lods, log=lambda s: None, flip_v=flip)
            messagebox.showinfo(APP_TITLE, "%d vertex value(s) rewritten.\nSaved %s and %s" % (n, out, out_zig))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def import_ps3_obj(self):
        from . import sifps3import
        zif = filedialog.askopenfilename(title="Original PS3 .zif (decompressed)", filetypes=[("ZIF", "*.zif")])
        if not zif:
            return
        zig = os.path.splitext(zif)[0] + ".zig"
        if not os.path.exists(zig):
            zig = filedialog.askopenfilename(title="Matching PS3 .zig", filetypes=[("ZIG", "*.zig")])
            if not zig:
                return
        folder = filedialog.askdirectory(title="Folder with the edited *_treeNN.obj files (from the export)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save the new .zif as", initialfile=os.path.basename(zif), defaultextension=".zif")
        if not out:
            return
        out_zig = os.path.splitext(out)[0] + ".zig"
        try:
            n = sifps3import.import_obj(zif, zig, folder, out, out_zig, log=lambda s: None)
            messagebox.showinfo(APP_TITLE, "%d value(s) rewritten.\nSaved %s and %s\n(decompressed - use ps3-compress afterwards)" % (n, out, out_zig))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def convert_x360_model(self):
        from . import x360pcmodel
        zif = filedialog.askopenfilename(title="Xbox 360 .zif", filetypes=[("ZIF", "*.zif")])
        if not zif:
            return
        zig = os.path.splitext(zif)[0] + ".zig"
        if not os.path.exists(zig):
            zig = filedialog.askopenfilename(title="Matching Xbox 360 .zig", filetypes=[("ZIG", "*.zig")])
            if not zig:
                return
        out = filedialog.askdirectory(title="Output folder for the PC .zif/.zig")
        if not out:
            return
        try:
            a, b, warns = x360pcmodel.convert(read_file(zif), read_file(zig))
            with open(os.path.join(out, os.path.basename(zif)), "wb") as fh:
                fh.write(a)
            with open(os.path.join(out, os.path.basename(zig)), "wb") as fh:
                fh.write(b)
            messagebox.showinfo(APP_TITLE, "Done.%s" % (("\n\nWarnings:\n" + "\n".join(warns)) if warns else ""))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, str(ex))

    def pc_stz_unpack(self):
        from . import pcstz
        files = filedialog.askopenfilenames(title="PC / Arcade .stz files", filetypes=[("STZ archives", "*.stz")])
        if not files:
            return
        out = filedialog.askdirectory(title="Output folder (one sub-folder per .stz)")
        if not out:
            return
        errors = []
        for fn in files:
            try:
                pcstz.extract(pcstz.PcStz.parse(read_file(fn)), os.path.join(out, os.path.splitext(os.path.basename(fn))[0]))
            except Exception as ex:
                errors.append("%s: %s" % (os.path.basename(fn), ex))
        messagebox.showinfo(APP_TITLE, "Done. Edit textures/texNNN.png (keep the size) and strings.txt, then use \"PC .stz: repack…\".%s"
                            % (("\n\nErrors:\n" + "\n".join(errors)) if errors else ""))

    def pc_stz_repack(self):
        from . import pcstz
        src = filedialog.askopenfilename(title="Original PC .stz", filetypes=[("STZ archives", "*.stz")])
        if not src:
            return
        folder = filedialog.askdirectory(title="Folder written by \"PC .stz: unpack…\" (with your edits)")
        if not folder:
            return
        out = filedialog.asksaveasfilename(title="Save modified .stz as", defaultextension=".stz",
                                           initialfile=os.path.basename(src), filetypes=[("STZ archives", "*.stz")])
        if not out:
            return
        try:
            f = pcstz.PcStz.parse(read_file(src))
            nt = pcstz.import_textures(f, folder)
            sp = os.path.join(folder, "strings.txt")
            ns = pcstz.import_strings(f, sp) if os.path.isfile(sp) else 0
            write_with_backup(out, f.build())
            messagebox.showinfo(APP_TITLE, "Saved. %d texture(s) replaced, %d string(s) changed." % (nt, ns))
        except Exception as ex:
            messagebox.showerror(APP_TITLE, "Repack failed:\n%s" % ex)

    def convert_pc_stz(self):
        from . import pc2ps3stz
        files = filedialog.askopenfilenames(title="PC / Arcade .stz files", filetypes=[("STZ archives", "*.stz")])
        if not files:
            return
        out = filedialog.askdirectory(title="Output folder for the PS3 .stz files")
        if not out:
            return
        errors = []
        for f in files:
            try:
                with open(os.path.join(out, os.path.basename(f)), "wb") as fh:
                    fh.write(pc2ps3stz.convert(read_file(f)))
            except Exception as ex:
                errors.append("%s: %s" % (os.path.basename(f), ex))
        messagebox.showinfo(APP_TITLE, "Done. %d file(s) converted.%s" % (len(files) - len(errors), ("\n\nErrors:\n" + "\n".join(errors)) if errors else ""))

    def convert_pc_to_x360_stz(self):
        from tkinter import simpledialog
        from . import pc2x360stz
        files = filedialog.askopenfilenames(title="PC / Arcade .stz files", filetypes=[("STZ archives", "*.stz")])
        if not files:
            return
        out = filedialog.askdirectory(title="Output folder for the Xbox 360 .stz files")
        if not out:
            return
        txt = simpledialog.askstring(APP_TITLE, "Optional: rename object hashes (hex), e.g. 1A2B3C4D=5E6F7A8B, separated by spaces.\nLeave empty for none.", parent=self)
        try:
            ren = {int(k, 16): int(v, 16) for k, v in (r.split("=") for r in (txt or "").split())} or None
        except ValueError:
            messagebox.showerror(APP_TITLE, "Rename entries must look like 1A2B3C4D=5E6F7A8B.")
            return
        errors = []
        for f in files:
            try:
                with open(os.path.join(out, os.path.basename(f)), "wb") as fh:
                    fh.write(pc2x360stz.convert(read_file(f), ren))
            except Exception as ex:
                errors.append("%s: %s" % (os.path.basename(f), ex))
        messagebox.showinfo(APP_TITLE, "Done. %d file(s) converted.%s" % (len(files) - len(errors), ("\n\nErrors:\n" + "\n".join(errors)) if errors else ""))

    def convert_pc_to_wii_stz(self):
        """PC/Arcade -> Wii needs a Wii .stz of the same screen and language as the template (its fonts are kept):
        the templates are looked up by file name in a folder of Wii .stz files."""
        from . import pc2wiistz
        files = filedialog.askopenfilenames(title="PC / Arcade .stz files", filetypes=[("STZ archives", "*.stz")])
        if not files:
            return
        messagebox.showinfo(APP_TITLE, "Next, pick the folder with the Wii .stz files of the same screens "
                            "(same file names, e.g. RaceResults_EN.stz). They are used as templates (fonts are kept).")
        tdir = filedialog.askdirectory(title="Folder with the Wii template .stz files")
        if not tdir:
            return
        out = filedialog.askdirectory(title="Output folder for the Wii .stz files")
        if not out:
            return
        have = {n.lower(): n for n in os.listdir(tdir)}
        errors, done = [], 0
        for f in files:
            name = os.path.basename(f)
            t = have.get(name.lower())
            if t is None:
                errors.append("%s: no Wii template with this name in %s" % (name, tdir))
                continue
            try:
                data = pc2wiistz.convert(read_file(f), read_file(os.path.join(tdir, t)))
                with open(os.path.join(out, name), "wb") as fh:
                    fh.write(data)
                done += 1
            except Exception as ex:
                errors.append("%s: %s" % (name, ex))
        messagebox.showinfo(APP_TITLE, "Done. %d file(s) converted.%s" % (done, ("\n\nErrors:\n" + "\n".join(errors)) if errors else ""))

    def about(self):
        messagebox.showinfo(APP_TITLE + " " + __version__, (
            "Sonic & SEGA All-Stars Racing (Wii) modding tool\n\n"
            ".stz  six zlib segments; segment 3 holds tagged data blocks (PTEX/KFRM/OBJS/SCNE/FONT/TEXT), "
            "segment 4 their RELO pointer tables. Textures: format 2 = CMPR colour + I4 alpha, format 3 = RGBA8.\n\n"
            ".was  'iSWS' header + Nintendo DSP-ADPCM channels interleaved in 0x8000-byte blocks.\n\n"
            "Always keep a copy of your original game files. Saving writes a .bak next to the file the first time."))


def main(argv=None):
    app = App()
    argv = sys.argv[1:] if argv is None else argv
    if argv and os.path.exists(argv[0]):
        app.after(200, lambda: app.open_path(argv[0]))
    app.mainloop()


if __name__ == "__main__":
    main()
