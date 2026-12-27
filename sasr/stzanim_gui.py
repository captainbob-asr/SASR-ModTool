"""Tk viewer / editor for the HUD animations stored in PC / Arcade .stz files (see stzanim.py for the data layout)."""
import os
import struct
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from PIL import ImageTk

from . import stzanim

PREVIEW_W = 960


class App(tk.Tk):
    def __init__(self, path=None):
        super().__init__()
        self.title("SASR .stz animation viewer / editor")
        self.geometry("1500x860")
        self.a = None
        self.playing = False
        self.frame = 0
        self.photo = None
        self.node = None
        self._busy = False
        self._build()
        if path:
            self.after(100, lambda: self.load(path))

    # ------------------------------------------------------------------ ui
    def _build(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x", padx=6, pady=4)
        ttk.Button(bar, text="Open .stz...", command=self.on_open).pack(side="left")
        ttk.Button(bar, text="Save as...", command=self.on_save).pack(side="left", padx=4)
        self.lbl = ttk.Label(bar, text="no file")
        self.lbl.pack(side="left", padx=10)
        self.crop43 = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="show 4:3 area", variable=self.crop43, command=self.redraw).pack(side="right")
        self.solo = tk.BooleanVar(value=False)
        ttk.Checkbutton(bar, text="only selected object", variable=self.solo, command=self.redraw).pack(side="right", padx=8)

        main = ttk.PanedWindow(self, orient="horizontal")
        main.pack(fill="both", expand=True, padx=6, pady=4)
        left = ttk.Frame(main)
        mid = ttk.Frame(main)
        right = ttk.Frame(main)
        main.add(left, weight=1)
        main.add(mid, weight=3)
        main.add(right, weight=2)

        ttk.Label(left, text="Scenes (Ctrl/Shift = several at once)").pack(anchor="w")
        self.sl = tk.Listbox(left, selectmode="extended", height=8, exportselection=False)
        self.sl.pack(fill="x")
        self.sl.bind("<<ListboxSelect>>", self.on_scenes)
        ttk.Label(left, text="Objects").pack(anchor="w", pady=(6, 0))
        tf = ttk.Frame(left)
        tf.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(tf, show="tree")
        sb = ttk.Scrollbar(tf, command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tree.bind("<<TreeviewSelect>>", self.on_node)

        self.canvas = tk.Canvas(mid, width=PREVIEW_W, height=PREVIEW_W * 9 // 16, bg="#222", highlightthickness=0)
        self.canvas.pack()
        ctl = ttk.Frame(mid)
        ctl.pack(fill="x", pady=4)
        self.bplay = ttk.Button(ctl, text="Play", command=self.toggle)
        self.bplay.pack(side="left")
        ttk.Button(ctl, text="|<", width=3, command=lambda: self.seek(0)).pack(side="left", padx=2)
        self.loop = tk.BooleanVar(value=True)
        ttk.Checkbutton(ctl, text="loop", variable=self.loop).pack(side="left")
        self.slider = ttk.Scale(ctl, from_=0, to=100, command=self.on_slider)
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.flbl = ttk.Label(ctl, text="frame 0 / 0", width=18)
        self.flbl.pack(side="left")
        self.status = ttk.Label(mid, text="Scenes are separate HUD layers: select several to see them together (a results screen is made of "
                                          "title, table, headers, 1P tags ...).", wraplength=PREVIEW_W, foreground="#666")
        self.status.pack(anchor="w")

        ttk.Label(right, text="Keyframes of the selected object").pack(anchor="w")
        cols = ("n", "frame", "x", "y", "sx", "sy", "color", "vis")
        self.kt = ttk.Treeview(right, columns=cols, show="headings", height=9, selectmode="browse")
        for c, w in zip(cols, (30, 50, 70, 70, 60, 60, 80, 40)):
            self.kt.heading(c, text=c)
            self.kt.column(c, width=w, anchor="e")
        self.kt.pack(fill="x")
        self.kt.bind("<<TreeviewSelect>>", self.on_key)
        ef = ttk.LabelFrame(right, text="Selected keyframe")
        ef.pack(fill="x", pady=6)
        self.ent = {}
        for i, (nm, lb) in enumerate((("frame", "frame (30/s)"), ("x", "x (screen width fraction)"), ("y", "y (screen height fraction)"),
                                       ("sx", "scale x"), ("sy", "scale y"), ("color", "colour ARGB hex"), ("flags", "flags hex (10000 = visible)"),
                                       ("ease", "easing hash hex"))):
            ttk.Label(ef, text=lb).grid(row=i, column=0, sticky="w", padx=4)
            e = ttk.Entry(ef, width=14)
            e.grid(row=i, column=1, padx=4, pady=1)
            self.ent[nm] = e
        bf = ttk.Frame(ef)
        bf.grid(row=8, column=0, columnspan=2, pady=4)
        ttk.Button(bf, text="Apply", command=self.apply_key).pack(side="left", padx=2)
        ttk.Button(bf, text="Add key at current frame", command=self.add_key).pack(side="left", padx=2)
        ttk.Button(bf, text="Delete", command=self.del_key).pack(side="left", padx=2)

        sf = ttk.LabelFrame(right, text="Move the object (all its keys)")
        sf.pack(fill="x", pady=6)
        self.dx = tk.StringVar(value="-0.068")
        self.dy = tk.StringVar(value="0")
        self.last_only = tk.BooleanVar(value=True)
        ttk.Label(sf, text="dx").grid(row=0, column=0)
        ttk.Entry(sf, textvariable=self.dx, width=9).grid(row=0, column=1)
        ttk.Label(sf, text="dy").grid(row=0, column=2)
        ttk.Entry(sf, textvariable=self.dy, width=9).grid(row=0, column=3)
        ttk.Checkbutton(sf, text="only keys from the current frame on (keeps the slide-in start)", variable=self.last_only).grid(
            row=1, column=0, columnspan=4, sticky="w")
        ttk.Button(sf, text="Move selected object", command=self.move_node).grid(row=2, column=0, columnspan=4, pady=3)
        ttk.Label(sf, text="x/y are fractions of the screen (0.068 of 1024 px = 70 px).", foreground="#666").grid(
            row=3, column=0, columnspan=4, sticky="w")
        self.info = tk.Text(right, height=9, wrap="word", state="disabled", background="#f4f4f4")
        self.info.pack(fill="both", expand=True)

    # ------------------------------------------------------------------ file
    def on_open(self):
        p = filedialog.askopenfilename(title="Open a HUD .stz (PC / Arcade, Xbox 360, PS3, Wii, Wii U)", filetypes=[("STZ", "*.stz"), ("all", "*.*")])
        if p:
            self.load(p)

    def load(self, p):
        try:
            self.a = stzanim.AnimStz.open(p)
        except Exception as e:
            messagebox.showerror("Open", "%s" % e)
            return
        self.lbl.config(text="%s  [%s]" % (os.path.basename(p), self.a.platform))
        self.sl.delete(0, "end")
        for i, s in enumerate(self.a.scenes):
            self.sl.insert("end", ("%d  (groups no scene lists)  %d roots" % (i, len(s["roots"]))) if s.get("unlisted") else
                           "%d  %08X  (%d roots, %d frames%s)" % (i, s["hash"], len(s["roots"]), self.a.length(s),
                                                                  ", flags %d" % s["flags"] if s["flags"] else ""))
        self.sl.selection_set(0, "end" if not any(x.get("unlisted") for x in self.a.scenes) else len(self.a.scenes) - 2)
        self.on_scenes()

    def on_save(self):
        if not self.a:
            return
        p = filedialog.asksaveasfilename(title="Save .stz", defaultextension=".stz", initialfile=os.path.basename(self.a.path or "out.stz"))
        if p:
            try:
                n = self.a.save(p)
            except Exception as e:
                messagebox.showerror("Save", "%s" % e)
                return
            messagebox.showinfo("Save", "Saved %s (%d bytes, %s format; only the keyframes changed)." % (os.path.basename(p), n, self.a.platform))

    # ------------------------------------------------------------------ scenes / tree
    def cur_scene(self):
        idx = self.sl.curselection()
        roots = []
        for i in idx:
            roots += self.a.scenes[i]["roots"]
        return dict(roots=roots, w=1280, h=720)

    def on_scenes(self, _e=None):
        if not self.a:
            return
        self.tree.delete(*self.tree.get_children())
        for i in self.sl.curselection():
            for r in self.a.scenes[i]["roots"]:
                self._fill("", r, 0)
        sc = self.cur_scene()
        n = self.a.length(dict(roots=sc["roots"]))
        self.slider.config(to=max(1, n))
        self.nframes = n
        self.seek(min(self.frame, n))
        self.redraw()

    def _fill(self, parent, h, depth):
        nd = self.a.nodes.get(h)
        if nd is None or depth > 30:
            return
        extra = ""
        if nd.tag == b"TEXT":
            extra = '  "%s"' % str(self.a.strings.get(nd.words[1], "")).replace("\n", " ")[:30]
        iid = self.tree.insert(parent, "end", iid="%s/%08X" % (parent, h), text="%s%s%s" % (nd.label, "  [%d keys]" % len(nd.keys) if nd.keys else "", extra),
                               open=depth < 1)
        for c in nd.children:
            self._fill(iid, c, depth + 1)

    def on_node(self, _e=None):
        sel = self.tree.selection()
        if not sel or not self.a:
            return
        h = int(sel[0].split("/")[-1], 16)
        self.node = self.a.nodes.get(h)
        self.fill_keys()
        self.show_info()
        self.redraw()

    def fill_keys(self):
        self.kt.delete(*self.kt.get_children())
        nd = self.node
        if not nd:
            return
        for i, k in enumerate(nd.keys):
            self.kt.insert("", "end", iid=str(i), values=(i, k.frame, "%.4f" % k.x, "%.4f" % k.y, "%.3f" % k.sx, "%.3f" % k.sy,
                                                           "%08X" % k.color, "y" if k.flags & 0x10000 else "-"))
        if nd.keys:
            self.kt.selection_set("0")
        else:
            for e in self.ent.values():
                e.delete(0, "end")

    def show_info(self):
        nd = self.node
        t = "%s\nchildren: %d\n" % (nd.label, len(nd.children))
        if nd.tag == b"TXTR":
            im = self.a.sprite_image(nd.words[0])
            t += "sprite %08X  %s\n" % (nd.words[0], "%dx%d px" % im.size if im else "not found")
        if nd.tag == b"TEXT":
            t += 'string: "%s"\nsize %.4f of the screen height\n' % (self.a.strings.get(nd.words[1], ""), struct.unpack("<f", struct.pack("<I", nd.words[11]))[0])
        if nd.tag in (b"GORD", b"SCIS", b"GNRC"):
            t += "%s object (draw order / scissor / generic list filled in by the game code), words: %s\n" % (nd.tag.decode(), [hex(w) for w in nd.words[:12]])
        if nd.raw is not None:
            t += "keyframes with an unknown record layout (kept unchanged)\n"
        self.info.config(state="normal")
        self.info.delete("1.0", "end")
        self.info.insert("end", t)
        self.info.config(state="disabled")

    # ------------------------------------------------------------------ keys
    def cur_key(self):
        sel = self.kt.selection()
        if not self.node or not sel:
            return None
        return self.node.keys[int(sel[0])]

    def on_key(self, _e=None):
        k = self.cur_key()
        if not k:
            return
        vals = dict(frame=str(k.frame), x="%.6g" % k.x, y="%.6g" % k.y, sx="%.6g" % k.sx, sy="%.6g" % k.sy, color="%08X" % k.color,
                    flags="%X" % k.flags, ease="%08X" % k.ease)
        for n, v in vals.items():
            self.ent[n].delete(0, "end")
            self.ent[n].insert(0, v)
        self.seek(k.frame)

    def apply_key(self):
        k = self.cur_key()
        if not k:
            return
        try:
            k.frame = int(self.ent["frame"].get())
            k.x, k.y = float(self.ent["x"].get()), float(self.ent["y"].get())
            k.sx, k.sy = float(self.ent["sx"].get()), float(self.ent["sy"].get())
            k.color = int(self.ent["color"].get(), 16)
            k.flags = int(self.ent["flags"].get(), 16)
            k.ease = int(self.ent["ease"].get(), 16)
        except ValueError as e:
            messagebox.showerror("Keyframe", str(e))
            return
        self.node.keys.sort(key=lambda q: q.frame)
        self.fill_keys()
        self.redraw()

    def add_key(self):
        nd = self.node
        if not nd or nd.raw is not None:
            return
        x, y, sx, sy, col, vis = self.a.sample(nd.keys, self.frame)
        base = nd.keys[-1].copy() if nd.keys else stzanim.Key((0x5E391A57, 0, 0xFFFFFFFF, 0, 0, 1, 1, 0x10000, 0, 0))
        for k in nd.keys:
            if k.frame <= self.frame:
                base = k.copy()
        base.frame, base.x, base.y, base.sx, base.sy, base.color = int(self.frame), x, y, sx, sy, col
        nd.keys = [k for k in nd.keys if k.frame != base.frame] + [base]
        nd.keys.sort(key=lambda q: q.frame)
        self.fill_keys()
        self.redraw()

    def del_key(self):
        sel = self.kt.selection()
        if not sel or not self.node or len(self.node.keys) <= 1:
            return
        del self.node.keys[int(sel[0])]
        self.fill_keys()
        self.redraw()

    def move_node(self):
        nd = self.node
        if not nd or nd.raw is not None:
            return
        try:
            dx, dy = float(self.dx.get()), float(self.dy.get())
        except ValueError:
            return
        first = self.frame if self.last_only.get() else 0
        n = 0
        for k in nd.keys:
            if k.frame >= first:
                k.x += dx
                k.y += dy
                n += 1
        self.fill_keys()
        self.redraw()
        self.status.config(text="moved %d keyframe(s) of %s by (%g, %g)" % (n, nd.label, dx, dy))

    # ------------------------------------------------------------------ playback / drawing
    def seek(self, f):
        self.frame = int(f)
        self.slider.set(self.frame)
        self.flbl.config(text="frame %d / %d" % (self.frame, getattr(self, "nframes", 0)))
        self.redraw()

    def on_slider(self, v):
        f = int(float(v))
        if f != self.frame and not self._busy:
            self.frame = f
            self.flbl.config(text="frame %d / %d" % (self.frame, getattr(self, "nframes", 0)))
            self.redraw()

    def toggle(self):
        self.playing = not self.playing
        self.bplay.config(text="Pause" if self.playing else "Play")
        if self.playing:
            self.tick()

    def tick(self):
        if not self.playing:
            return
        n = getattr(self, "nframes", 0)
        f = self.frame + 1
        if f > n:
            if not self.loop.get():
                self.playing = False
                self.bplay.config(text="Play")
                return
            f = 0
        self._busy = True
        self.seek(f)
        self._busy = False
        self.after(33, self.tick)

    def redraw(self):
        if not self.a or not self.sl.curselection():
            return
        sc = self.cur_scene()
        sel = None
        if self.solo.get() and self.node:
            sc = dict(roots=[self.node.hash], w=1280, h=720)
        elif self.node and self.node.tag != b"GROP":
            sel = self.node.hash
        im = self.a.render(sc, self.frame, crop43=self.crop43.get(), selected=sel).convert("RGB")
        im = im.resize((PREVIEW_W, PREVIEW_W * 9 // 16))
        self.photo = ImageTk.PhotoImage(im)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.photo, anchor="nw")


def main(argv=None):
    import sys
    argv = sys.argv[1:] if argv is None else argv
    App(argv[0] if argv else None).mainloop()


if __name__ == "__main__":
    main()
