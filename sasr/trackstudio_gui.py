"""Track Studio - viewer and editor for Sonic & SEGA All-Stars Racing tracks (Wii .sif/.sig and PC .zif/.zig).

Run:   python sasr_track_studio.py [track.sif | track.zif]
Mouse (3D view):  left-drag = orbit, right-drag / middle-drag / Shift+left-drag = pan, wheel = zoom.   (Top view: left-drag = pan.)
Edit mode:        click a racing-line point / camera to select it, drag it to move it (on the horizontal plane through the point).
"""
import math
import os
import sys
import threading
import traceback
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

import numpy as np

from . import trackstudio as TS

APP = "SASR Track Studio"

BG = "#1c1f26"
COL = dict(mesh="#8a8f9c", coll_fill="#2f6f4f", wp="#ffd54a", wp_sel="#ff4d4d", edge="#4fc3f7", route="#8c7ae6", start="#ffffff", lap="#ff9f43",
           cam="#7bed9f", cam_sel="#ff4d4d", grid="#2a2f3a")
SURF_COLS = ["#2f6f4f", "#6f5a2f", "#2f4f6f", "#6f2f5a", "#5a6f2f", "#2f6f6f", "#6f2f2f", "#4f4f6f", "#6f6f2f", "#3f3f3f", "#6f4f2f", "#2f2f6f", "#4f6f2f", "#6f2f4f"]


class View:
    """Camera + projection (pure numpy, no Tk): perspective orbit view or orthographic top view."""

    def __init__(self):
        self.mode = "3d"
        self.target = np.zeros(3)
        self.yaw, self.pitch, self.dist = 0.6, 0.6, 1000.0
        self.scale = 0.2              # top view: pixels per unit
        self.fov = math.radians(55)
        self.cam_eye = np.zeros(3)
        self.w, self.h = 800, 600

    # -- the eye
    def eye(self):
        if self.mode == "cam":
            return self.cam_eye
        cp = math.cos(self.pitch)
        return self.target + self.dist * np.array([cp * math.sin(self.yaw), math.sin(self.pitch), cp * math.cos(self.yaw)])

    def set_camera(self, eye, f, up=(0.0, 1.0, 0.0), fov_deg=50.0):
        """Look through a camera: eye position, viewing direction f, up hint."""
        self.mode = "cam"
        self.cam_eye = np.asarray(eye, float)
        f = np.asarray(f, float) / (np.linalg.norm(f) or 1)
        r = np.cross(f, up)
        if np.linalg.norm(r) < 1e-6:
            r = np.cross(f, [0, 0, 1.0])
        r /= np.linalg.norm(r)
        self.cam_r, self.cam_u, self.cam_f = r, np.cross(r, f), f
        self.fov = math.radians(fov_deg)

    def set_camera_basis(self, eye, r, u, f, fov_deg=50.0):
        self.mode = "cam"
        self.cam_eye = np.asarray(eye, float)
        self.cam_r, self.cam_u, self.cam_f = r, u, f
        self.fov = math.radians(fov_deg)

    def basis(self):
        if self.mode == "cam":
            return self.cam_r, self.cam_u, self.cam_f
        f = self.target - self.eye()
        f /= np.linalg.norm(f)
        r = np.cross(f, [0, 1, 0])
        r /= np.linalg.norm(r)
        u = np.cross(r, f)
        return r, u, f

    def project(self, P):
        """(n,3) world -> (sx, sy, depth, visible)."""
        P = np.asarray(P, float).reshape(-1, 3)
        cx, cy = self.w / 2, self.h / 2
        if self.mode == "top":
            sx = cx + (P[:, 0] - self.target[0]) * self.scale
            sy = cy + (P[:, 2] - self.target[2]) * self.scale
            return sx, sy, -P[:, 1], np.ones(len(P), bool)
        e = self.eye()
        r, u, f = self.basis()
        D = P - e
        cf = D @ f
        k = self.h / (2 * math.tan(self.fov / 2))
        vis = cf > 1.0
        cf_s = np.where(vis, cf, 1.0)
        return cx + (D @ r) / cf_s * k, cy - (D @ u) / cf_s * k, cf, vis

    def to_plane(self, sx, sy, y):
        """Screen point -> world point on the horizontal plane at height y."""
        cx, cy = self.w / 2, self.h / 2
        if self.mode == "top":
            return np.array([self.target[0] + (sx - cx) / self.scale, y, self.target[2] + (sy - cy) / self.scale])
        e = self.eye()
        r, u, f = self.basis()
        k = self.h / (2 * math.tan(self.fov / 2))
        d = f + (sx - cx) / k * r - (sy - cy) / k * u
        if abs(d[1]) < 1e-6:
            return None
        t = (y - e[1]) / d[1]
        if t < 0:
            return None
        return e + d * t

    def fit(self, V):
        if V is None or not len(V):
            return
        lo, hi = np.percentile(V, 1, axis=0), np.percentile(V, 99, axis=0)
        self.target = (lo + hi) / 2
        ext = max(float(np.max(hi - lo)), 10.0)
        self.dist = ext * 1.3
        self.scale = min(self.w, self.h) / ext * 0.9

    def pan(self, dx, dy):
        if self.mode == "top":
            self.target[0] -= dx / self.scale
            self.target[2] -= dy / self.scale
        else:
            r, u, _ = self.basis()
            k = self.dist * math.tan(self.fov / 2) * 2 / self.h
            self.target = self.target - r * dx * k + u * dy * k

    def orbit(self, dx, dy):
        self.yaw -= dx * 0.008
        self.pitch = max(-1.5, min(1.5, self.pitch + dy * 0.008))

    def zoom(self, f):
        if self.mode == "top":
            self.scale = max(1e-4, self.scale * f)
        else:
            self.dist = max(1.0, self.dist / f)


class StudioApp:
    def __init__(self, root, path=None):
        self.root = root
        root.title(APP)
        root.geometry("1380x860")
        self.trk = None
        self.view = View()
        self.sel = None                       # ("wp", i) | ("cam", i) | ("obj", i)
        self.drag = None
        self.draw = None
        self.pv = None                        # camera preview window
        self.sim = dict(mode="replay", t=0.0, playing=False, last=0.0, car=None, cam=None, paths=[])
        self.layers = {}
        self._redraw_job = None
        self._build_ui()
        self.status("Open a track (.sif / .zif) or start from the bundled template (File > New from template).")
        if path:
            root.after(100, lambda: self.open_track(path))

    # ------------------------------------------------------------------------------------------ UI
    def _build_ui(self):
        r = self.root
        m = tk.Menu(r)
        f = tk.Menu(m, tearoff=0)
        f.add_command(label="Open track…", command=self.open_dialog, accelerator="Ctrl+O")
        f.add_command(label="New track from scratch (Wii)…", command=self.new_scratch)
        f.add_command(label="New track from scratch (PC)…", command=self.new_scratch_pc)
        f.add_command(label="New from template (Wii, collision only)…", command=self.new_template)
        f.add_separator()
        f.add_command(label="Save track as…", command=self.save_as, accelerator="Ctrl+S")
        f.add_separator()
        f.add_command(label="Quit", command=r.destroy)
        m.add_cascade(label="File", menu=f)
        mo = tk.Menu(m, tearoff=0)
        mo.add_command(label="Export visual model to OBJ…", command=self.export_model)
        mo.add_command(label="Import edited visual model OBJ…", command=self.import_model)
        mo.add_separator()
        mo.add_command(label="Generate collision from the racing line (road + walls)…", command=self.gen_coll)
        mo.add_command(label="Export collision OBJ…", command=self.export_coll)
        mo.add_command(label="Import collision OBJ…", command=self.import_coll)
        mo.add_separator()
        mo.add_command(label="Export racing line / lap / camera CSVs…", command=self.export_csvs)
        m.add_cascade(label="Model / data", menu=mo)
        mv = tk.Menu(m, tearoff=0)
        mv.add_command(label="3D view", command=lambda: self.set_mode("3d"))
        mv.add_command(label="Top view", command=lambda: self.set_mode("top"))
        mv.add_command(label="Fit to track", command=self.fit)
        mv.add_separator()
        mv.add_command(label="Show / hide the camera timeline", command=self.tl_toggle)
        m.add_cascade(label="View", menu=mv)
        r.config(menu=m)
        r.bind("<Control-o>", lambda e: self.open_dialog())
        r.bind("<Control-s>", lambda e: self.save_as())

        tb = ttk.Frame(r)
        tb.pack(side="top", fill="x")
        for txt, cmd in (("Open", self.open_dialog), ("Save as…", self.save_as), ("3D", lambda: self.set_mode("3d")), ("Top", lambda: self.set_mode("top")),
                         ("Fit", self.fit)):
            ttk.Button(tb, text=txt, command=cmd, width=9).pack(side="left", padx=2, pady=3)
        self.edit_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(tb, text="Edit mode (click / drag points)", variable=self.edit_var).pack(side="left", padx=10)
        self.mode_lbl = ttk.Label(tb, text="")
        self.mode_lbl.pack(side="right", padx=8)

        body = ttk.PanedWindow(r, orient="horizontal")
        body.pack(fill="both", expand=True)
        left = ttk.PanedWindow(body, orient="vertical")
        body.add(left, weight=4)
        self.canvas = tk.Canvas(left, bg=BG, highlightthickness=0, width=900, height=560)
        left.add(self.canvas, weight=5)
        self.sim_mode = tk.StringVar(value="replay")
        self._build_timeline(left)
        side = ttk.Notebook(body, width=430)
        body.add(side, weight=1)
        self._tab_layers(side)
        self._tab_line(side)
        self._tab_cams(side)
        self._tab_sim(side)
        self._tab_info(side)
        self.stat = ttk.Label(r, text="", anchor="w", relief="sunken")
        self.stat.pack(side="bottom", fill="x")

        c = self.canvas
        c.bind("<Configure>", self._on_size)
        c.bind("<ButtonPress-1>", self._press)
        c.bind("<B1-Motion>", self._move)
        c.bind("<ButtonRelease-1>", self._release)
        for b in ("2", "3"):
            c.bind("<ButtonPress-%s>" % b, self._press_pan)
            c.bind("<B%s-Motion>" % b, self._move_pan)
        c.bind("<MouseWheel>", lambda e: self._wheel(1.15 if e.delta > 0 else 1 / 1.15))
        c.bind("<Button-4>", lambda e: self._wheel(1.15))
        c.bind("<Button-5>", lambda e: self._wheel(1 / 1.15))

    def _tab_layers(self, nb):
        t = ttk.Frame(nb, padding=8)
        nb.add(t, text="Layers")
        for key, label, on in (("mesh", "Visual model", True), ("coll", "Collision", False), ("line", "Racing line + road edges", True),
                               ("routes", "Other routes (view only)", True), ("lap", "Start line / checkpoints", True), ("cams", "Cameras", True),
                               ("grid", "Ground grid", True)):
            v = tk.BooleanVar(value=on)
            self.layers[key] = v
            ttk.Checkbutton(t, text=label, variable=v, command=self.redraw).pack(anchor="w")
        ttk.Label(t, text="Triangles drawn (visual model / collision)").pack(anchor="w", pady=(10, 0))
        self.tri_cap = tk.IntVar(value=20000)
        ttk.Scale(t, from_=2000, to=80000, variable=self.tri_cap, command=lambda v: self.redraw()).pack(fill="x")
        self.flat = tk.BooleanVar(value=False)
        ttk.Checkbutton(t, text="Wireframe instead of shaded", variable=self.flat, command=self.redraw).pack(anchor="w", pady=4)
        ttk.Label(t, wraplength=380, justify="left", foreground="#888",
                  text="The model is drawn with its textures (flat-shaded, one colour per triangle). To stay fast the viewer draws the triangles that cover the most screen; zoom in for the rest. The saved track is never reduced.\n\n"
                       "Colours: yellow = waypoints, blue = road edges, purple = other routes, white = start line, orange = checkpoints, green = cameras.").pack(anchor="w", pady=10)

    def _tab_line(self, nb):
        t = ttk.Frame(nb, padding=6)
        nb.add(t, text="Racing line")
        cols = ("i", "x", "y", "z", "width")
        self.wp_tree = ttk.Treeview(t, columns=cols, show="headings", height=14, selectmode="browse")
        for c, w in zip(cols, (40, 80, 70, 80, 60)):
            self.wp_tree.heading(c, text=c)
            self.wp_tree.column(c, width=w, anchor="e")
        sb = ttk.Scrollbar(t, command=self.wp_tree.yview)
        self.wp_tree.config(yscrollcommand=sb.set)
        self.wp_tree.pack(side="top", fill="both", expand=True)
        self.wp_tree.bind("<<TreeviewSelect>>", lambda e: self._tree_select("wp"))
        fr = ttk.Frame(t)
        fr.pack(fill="x", pady=4)
        self.wp_ent = {}
        for k in ("x", "y", "z", "width"):
            ttk.Label(fr, text=k).pack(side="left")
            e = ttk.Entry(fr, width=9)
            e.pack(side="left", padx=2)
            self.wp_ent[k] = e
        ttk.Button(fr, text="Apply", command=self.apply_wp).pack(side="left", padx=4)
        g = ttk.Frame(t)
        g.pack(fill="x")
        for i, (txt, cmd) in enumerate((("Insert after", self.wp_insert), ("Delete", self.wp_delete), ("Make start line", self.wp_start),
                                        ("Reverse direction", self.wp_reverse), ("Smooth", self.wp_smooth), ("Snap to floor", self.wp_snap),
                                        ("Scale line…", self.wp_scale), ("Road width…", self.wp_width_all))):
            ttk.Button(g, text=txt, command=cmd).grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
        self.draw_btn = ttk.Button(g, text="Draw a new racing line…", command=self.draw_start)
        self.draw_btn.grid(row=4, column=0, columnspan=2, sticky="ew", padx=2, pady=(8, 2))
        g.columnconfigure(0, weight=1)
        g.columnconfigure(1, weight=1)
        self.line_lbl = ttk.Label(t, text="", wraplength=400, justify="left")
        self.line_lbl.pack(anchor="w", pady=6)

    def _tab_cams(self, nb):
        t = ttk.Frame(nb, padding=6)
        nb.add(t, text="Cameras")
        cols = ("name", "kind", "x", "y", "z")
        self.cam_tree = ttk.Treeview(t, columns=cols, show="headings", height=14, selectmode="browse")
        for c, w in zip(cols, (130, 80, 60, 60, 60)):
            self.cam_tree.heading(c, text=c)
            self.cam_tree.column(c, width=w, anchor="w" if c in ("name", "kind") else "e")
        self.cam_tree.pack(side="top", fill="both", expand=True)
        self.cam_tree.bind("<<TreeviewSelect>>", lambda e: self._tree_select("cam"))
        fr = ttk.Frame(t)
        fr.pack(fill="x", pady=4)
        self.cam_ent = {}
        for k in ("x", "y", "z"):
            ttk.Label(fr, text=k).pack(side="left")
            e = ttk.Entry(fr, width=9)
            e.pack(side="left", padx=2)
            self.cam_ent[k] = e
        fr2 = ttk.Frame(t)
        fr2.pack(fill="x", pady=2)
        for k, lab in (("yaw", "yaw"), ("pitch", "pitch"), ("roll", "roll")):
            ttk.Label(fr2, text=lab).pack(side="left")
            e = ttk.Entry(fr2, width=8)
            e.pack(side="left", padx=2)
            self.cam_ent[k] = e
        ttk.Button(fr, text="Apply", command=self.apply_cam).pack(side="left", padx=4)
        ttk.Label(t, wraplength=400, foreground="#888", justify="left",
                  text="Move a camera: drag it in the view (Ctrl+drag = up / down) or type x / y / z; turn it with yaw / pitch / roll in degrees (then Apply), or use the aim buttons below.").pack(anchor="w")
        g = ttk.Frame(t)
        g.pack(fill="x")
        ttk.Button(g, text="Aim at selected waypoint", command=self.cam_aim_wp).pack(fill="x", pady=2)
        ttk.Button(g, text="Aim along the racing line", command=self.cam_aim_line).pack(fill="x", pady=2)
        ttk.Button(g, text="Add cameras along the racing line (track has none)", command=self.cam_add).pack(fill="x", pady=2)
        self.cam_lbl = ttk.Label(t, text="", wraplength=400, justify="left")
        self.cam_lbl.pack(anchor="w", pady=6)

    def _tab_sim(self, nb):
        t = ttk.Frame(nb, padding=8)
        nb.add(t, text="Camera sim")
        ttk.Radiobutton(t, text="Replay cameras (a car drives the racing line)", variable=self.sim_mode, value="replay", command=self.sim_reset).pack(anchor="w")
        ttk.Radiobutton(t, text="Intro / scenic cameras (animation clips)", variable=self.sim_mode, value="intro", command=self.sim_reset).pack(anchor="w")
        f = ttk.LabelFrame(t, text="Replay", padding=6)
        f.pack(fill="x", pady=6)
        r = ttk.Frame(f)
        r.pack(fill="x")
        ttk.Label(r, text="Lap time (s)").pack(side="left")
        self.lap_time = tk.StringVar(value="60")
        ttk.Entry(r, textvariable=self.lap_time, width=6).pack(side="left", padx=4)
        self.look_car = tk.BooleanVar(value=True)
        ttk.Checkbutton(f, text="Camera turns to follow the car (as in the replay)", variable=self.look_car, command=self.sim_update).pack(anchor="w")
        ttk.Label(f, wraplength=380, foreground="#888", justify="left",
                  text="The camera in use is the one whose zone centre (ReplayCamRadiusN) is nearest to the car. Radius sizes are not stored in a form this tool reads, so the switch points are an estimate.").pack(anchor="w")
        g = ttk.LabelFrame(t, text="Intro / scenic", padding=6)
        g.pack(fill="x", pady=6)
        ttk.Label(g, text="Clip").grid(row=0, column=0, sticky="w")
        self.clip_cb = ttk.Combobox(g, state="readonly", width=34)
        self.clip_cb.grid(row=0, column=1, sticky="ew")
        ttk.Label(g, text="Camera").grid(row=1, column=0, sticky="w")
        self.bone_cb = ttk.Combobox(g, state="readonly", width=34)
        self.bone_cb.grid(row=1, column=1, sticky="ew", pady=2)
        self.clip_cb.bind("<<ComboboxSelected>>", lambda e: self._fill_bones())
        self.bone_cb.bind("<<ComboboxSelected>>", lambda e: self.sim_reset())
        ttk.Label(g, wraplength=380, foreground="#888", justify="left",
                  text="Plays the animated camera clips stored in the track (30 frames per second). 'All in order' plays the cameras one after another; the game's own cut order is not decoded.").grid(row=2, column=0, columnspan=2, sticky="w")
        c = ttk.Frame(t)
        c.pack(fill="x", pady=4)
        self.play_btn = ttk.Button(c, text="Play", command=self.sim_toggle, width=8)
        self.play_btn.pack(side="left")
        ttk.Label(c, text="Speed").pack(side="left", padx=(10, 2))
        self.sim_speed = ttk.Combobox(c, values=["0.25x", "0.5x", "1x", "2x", "4x"], width=5, state="readonly")
        self.sim_speed.set("1x")
        self.sim_speed.pack(side="left")
        ttk.Label(c, text="FOV").pack(side="left", padx=(10, 2))
        self.sim_fov = tk.DoubleVar(value=50.0)
        ttk.Scale(c, from_=20, to=100, variable=self.sim_fov, command=lambda v: self.sim_update(), length=100).pack(side="left")
        self.sim_t = tk.DoubleVar(value=0.0)
        self.sim_scale = ttk.Scale(t, from_=0, to=60, variable=self.sim_t, command=self._sim_scrub)
        self.sim_scale.pack(fill="x", pady=4)
        self.sim_lbl = ttk.Label(t, text="", wraplength=400, justify="left")
        self.sim_lbl.pack(anchor="w")
        ttk.Button(t, text="Open / focus the camera preview window", command=self.pv_open).pack(fill="x", pady=6)

    def pv_open(self):
        if self.pv is not None:
            self.pv.lift()
            return
        w = tk.Toplevel(self.root)
        w.title("Camera preview")
        w.geometry("720x440")
        cv = tk.Canvas(w, bg="#000", highlightthickness=0)
        cv.pack(fill="both", expand=True)
        self.pv, self.pv_canvas, self.pv_view = w, cv, View()
        self.pv_view.w, self.pv_view.h = 720, 440
        cv.bind("<Configure>", lambda e: (setattr(self.pv_view, "w", e.width), setattr(self.pv_view, "h", e.height), self.sim_update()))
        w.protocol("WM_DELETE_WINDOW", self._pv_close)
        self.sim_update()

    def _pv_close(self):
        self.pv.destroy()
        self.pv = None

    def _sim_total(self):
        t = self.trk
        if self.sim_mode.get() == "replay":
            try:
                return max(5.0, float(self.lap_time.get()))
            except ValueError:
                return 60.0
        clip = self._clip()
        if not clip:
            return 4.0 * max(1, len(self._static_scenic()))
        n = len(self._bones(clip)) if self.bone_cb.get().startswith("All") else 1
        return clip["duration"] / 30.0 * max(1, n)

    def _static_scenic(self):
        """Fallback when the track has no animation clips: the static scenic / start cameras, in number order."""
        import re
        out = []
        for c in (self.trk.cams if self.trk else []):
            m = re.match(r"(ScenicCam_|StartCam_)(\d+)", c["name"])
            if m:
                out.append((m.group(1) != "StartCam_", int(m.group(2)), c))
        return [c for _, _, c in sorted(out, key=lambda x: (x[0], x[1]))]

    def _clip(self):
        t = self.trk
        if not t or not t.clips:
            return None
        k = self.clip_cb.current()
        return t.clips[k if 0 <= k < len(t.clips) else 0]

    def _bones(self, clip):
        return [i for i in sorted(clip["channels"]) if "T" in clip["channels"][i] or "R" in clip["channels"][i]]

    def _fill_bones(self):
        clip = self._clip()
        if not clip:
            self.bone_cb["values"] = []
            return
        vals = ["All in order"] + ["%s" % clip["bones"][i] for i in self._bones(clip)]
        self.bone_cb["values"] = vals
        self.bone_cb.current(0)
        self.sim_reset()

    def sim_setup(self):
        """Called after a track was opened."""
        t = self.trk
        self.tl_sel = None
        self._tl_set_fields(None)
        names = ["%s (tree %d, %d frames, %d cameras)" % (c["name"], c["tree"], c["duration"], len(c["channels"])) for c in t.clips]
        self.clip_cb["values"] = names
        if names:
            self.clip_cb.current(0)
        self._fill_bones()
        self.sim_reset()

    def sim_reset(self):
        self.sim.update(t=0.0, playing=False)
        self.play_btn.config(text="Play")
        self.sim_scale.config(to=self._sim_total())
        self.sim_t.set(0.0)
        self.sim_update()

    def sim_toggle(self):
        if not self.trk:
            return
        if self.pv is None:
            self.pv_open()
        self.sim["playing"] = not self.sim["playing"]
        self.play_btn.config(text="Pause" if self.sim["playing"] else "Play")
        if self.sim["playing"]:
            import time
            self.sim["last"] = time.time()
            self._sim_tick()

    def _sim_tick(self):
        if not self.sim["playing"]:
            return
        import time
        now = time.time()
        dt = (now - self.sim["last"]) * float(self.sim_speed.get().rstrip("x"))
        self.sim["last"] = now
        tot = self._sim_total()
        self.sim["t"] = (self.sim["t"] + dt) % tot
        self.sim_t.set(self.sim["t"])
        self.sim_update()
        self.root.after(33, self._sim_tick)

    def _sim_scrub(self, v):
        self.sim["t"] = float(v)
        self.sim_update(redraw_scale=False)

    def sim_update(self, redraw_scale=True):
        t = self.trk
        if not t:
            return
        fov = float(self.sim_fov.get())
        st = self.sim
        st["car"] = st["cam"] = None
        st["paths"] = []
        st["bi"] = st["frame"] = None
        st["keys"] = []
        tm = st["t"]
        if self.sim_mode.get() == "replay":
            reps = TS.replay_cameras(t.cams)
            if len(t.waypoints) < 4 or not reps:
                self.sim_lbl.config(text="This track needs a racing line and ReplayCam cameras for the replay simulator.")
            else:
                lap = t.line_length()
                d = tm / self._sim_total() * lap
                pos, head, wi = TS.line_point(t.waypoints, d)
                car = pos + np.array([0, 1.0, 0])
                best = min(reps, key=lambda r: float(np.linalg.norm((r[2] or r[1])["pos"] - pos)))
                cam = best[1]
                if self.look_car.get():
                    f = car + np.array([0, 2.0, 0]) - cam["pos"]
                    basis = None
                else:
                    r_, u_, f = TS.cam_basis(cam["rot"])
                    basis = (r_, u_, f)
                st["car"] = (car, head)
                st["cam"] = (cam["pos"], f, basis)
                self.sim_lbl.config(text="t = %.1f s   car at %.0f / %.0f   camera: ReplayCam%d (%.0f units from the car)"
                                    % (tm, d % lap, lap, best[0], float(np.linalg.norm(cam["pos"] - pos))))
        else:
            clip = self._clip()
            if not clip:
                sc = self._static_scenic()
                if not sc:
                    self.sim_lbl.config(text="This track has no scenic cameras or camera animation clips.")
                else:
                    k = min(int(tm // 4.0), len(sc) - 1)
                    cam = sc[k]
                    f = TS.cam_basis(cam["rot"])
                    st["cam"] = (cam["pos"], f[2], f)
                    self.sim_lbl.config(text="No animation clips in this track: showing the static %s (%d of %d), 4 s each. Tracks saved by Track Studio keep static cameras only."
                                        % (cam["name"], k + 1, len(sc)))
            else:
                bones = self._bones(clip)
                seq = self.bone_cb.get().startswith("All") or not self.bone_cb.get()
                dur = clip["duration"] / 30.0
                if seq:
                    k = min(int(tm // dur), len(bones) - 1)
                    bi = bones[k]
                    fr = (tm - k * dur) * 30.0
                else:
                    name = self.bone_cb.get()
                    bi = next((i for i in bones if clip["bones"][i] == name), bones[0])
                    fr = tm * 30.0
                st["bi"], st["frame"] = bi, fr
                single = not seq
                if "T" in clip["channels"][bi] and single:
                    st["keys"] = [(k, np.asarray(q, float)) for k, q in enumerate(clip["channels"][bi]["T"]["p"])]
                pose = TS.sample_clip(clip, bi, fr)
                stat = next((c for c in t.cams if c["name"] == clip["bones"][bi]), None)
                pos = pose[0] if pose and pose[0] is not None else (stat["pos"] if stat else np.zeros(3))
                rot = pose[1] if pose and pose[1] is not None else (stat["rot"] if stat else np.array([0, 0, 0, 1.0]))
                r_, u_, f = TS.cam_basis(rot)
                st["cam"] = (pos, f, (r_, u_, f))
                ch = clip["channels"][bi]
                if "T" in ch:
                    pts = [TS.sample_clip(clip, bi, x)[0] for x in np.linspace(0, clip["duration"], 60)]
                    st["paths"].append(pts)
                self.sim_lbl.config(text="%s   frame %.0f / %d   camera: %s" % ("clip " + clip["name"], fr, clip["duration"], clip["bones"][bi]))
        if st["cam"] and self.pv is not None:
            eye, f, basis = st["cam"]
            if basis is None:
                self.pv_view.set_camera(eye, f, fov_deg=fov)
            else:
                self.pv_view.set_camera_basis(eye, basis[0], basis[1], basis[2], fov_deg=fov)
        self.redraw()
        self.tl_draw()

    def _sim_overlay(self, preview):
        st = self.sim
        c, v = self.canvas, self.view
        if st["car"] is not None:
            pos, head = st["car"]
            size = 8.0
            side = np.cross([0, 1, 0], head)
            side = side / (np.linalg.norm(side) or 1)
            pts = [pos + head * size + side * size * 0.5, pos + head * size - side * size * 0.5, pos - head * size - side * size * 0.5, pos - head * size + side * size * 0.5]
            top = [q + np.array([0, size * 0.5, 0]) for q in pts]
            sx, sy, _, vis = v.project(np.array(pts + top))
            if vis.all():
                for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
                    c.create_line(sx[a], sy[a], sx[b], sy[b], fill="#ff9f43", width=2)
        if preview:
            return
        for pts in st["paths"]:
            self._poly(pts, "#ff6bd6", closed=False, width=2)
        if st.get("keys"):                                                   # the position keys of the camera being edited: drag them
            sx, sy, _, vis = v.project(np.array([q for _k, q in st["keys"]]))
            for (k, q), x, y, ok in zip(st["keys"], sx, sy, vis):
                if not ok:
                    continue
                on = self.tl_sel is not None and self.tl_sel[1] == "T" and self.tl_sel[2] == k and self.tl_sel[0] == st.get("bi")
                r = 6 if on else 4
                c.create_rectangle(x - r, y - r, x + r, y + r, fill="#ff4d4d" if on else "#4fc3f7", outline="#101319")
        if st["cam"] is not None:
            eye, f, _b = st["cam"]
            ext = max(v.dist * 0.05, 10.0) if v.mode == "3d" else 40.0 / v.scale
            sx, sy, _, vis = v.project(np.array([eye, eye + np.asarray(f) / (np.linalg.norm(f) or 1) * ext]))
            if vis.all():
                c.create_line(sx[0], sy[0], sx[1], sy[1], fill="#ffffff", width=2, arrow="last")
                c.create_oval(sx[0] - 5, sy[0] - 5, sx[0] + 5, sy[0] + 5, outline="#ffffff", width=2)

    def guard(fn):
        def w(self, *a, **k):
            try:
                return fn(self, *a, **k)
            except Exception as ex:
                self.busy(False)
                traceback.print_exc()
                messagebox.showerror(APP, "%s\n\n%s" % (type(ex).__name__, ex))
        return w

    # ------------------------------------------------------------------------------------------ camera timeline (dope sheet)
    TL_LABEL, TL_RULER, TL_ROW = 130, 22, 14

    def _build_timeline(self, parent):
        f = ttk.Frame(parent)
        self.tl_frame = f
        parent.add(f, weight=1)
        self.tl_sel = None                    # (bone index, "T" | "R", key index)
        self.tl_drag = None
        top = ttk.Frame(f)
        top.pack(fill="x")
        ttk.Label(top, text="Camera timeline").pack(side="left", padx=4)
        ttk.Radiobutton(top, text="Intro cameras", variable=self.sim_mode, value="intro", command=self.sim_reset).pack(side="left", padx=2)
        ttk.Radiobutton(top, text="Replay cameras", variable=self.sim_mode, value="replay", command=self.sim_reset).pack(side="left", padx=2)
        ttk.Button(top, text="Play / Pause", command=self.sim_toggle, width=11).pack(side="left", padx=2)
        self.tl_lbl = ttk.Label(top, text="")
        self.tl_lbl.pack(side="left", padx=8)
        self.tl_names = []
        self.tl_vars = []
        for i in range(3):
            lb = ttk.Label(top, text="-", width=6)
            lb.pack(side="left", padx=(8, 0))
            v = tk.StringVar()
            ttk.Entry(top, textvariable=v, width=9).pack(side="left", padx=2)
            self.tl_names.append(lb)
            self.tl_vars.append(v)
        ttk.Button(top, text="Apply key", command=self.tl_apply).pack(side="left", padx=4)
        ttk.Button(top, text="Aim key at selected waypoint", command=self.tl_aim_wp).pack(side="left", padx=2)
        ttk.Button(top, text="Re-smooth curve", command=self.tl_smooth).pack(side="left", padx=2)
        mid = ttk.Frame(f)
        mid.pack(fill="both", expand=True)
        self.tl = tk.Canvas(mid, bg="#15181e", highlightthickness=0, height=170)
        sb = ttk.Scrollbar(mid, orient="vertical", command=self.tl.yview)
        self.tl.config(yscrollcommand=sb.set)
        self.tl.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.tl.bind("<Configure>", lambda e: self.tl_draw())
        self.tl.bind("<ButtonPress-1>", self._tl_press)
        self.tl.bind("<B1-Motion>", self._tl_move)
        self.tl.bind("<ButtonRelease-1>", self._tl_release)
        self.tl.bind("<MouseWheel>", lambda e: self.tl.yview_scroll(-1 if e.delta > 0 else 1, "units"))
        self.tl.bind("<Button-4>", lambda e: self.tl.yview_scroll(-1, "units"))
        self.tl.bind("<Button-5>", lambda e: self.tl.yview_scroll(1, "units"))
        self._tl_set_fields(None)

    def tl_toggle(self):
        w = self.tl_frame
        pw = w.master
        if str(w) in [str(x) for x in pw.panes()]:
            pw.forget(w)
        else:
            pw.add(w, weight=1)

    def _tl_geom(self):
        W = max(self.tl.winfo_width(), 300)
        return self.TL_LABEL, W - 14

    def _tl_rows(self):
        clip = self._clip()
        if not clip:
            return None, []
        return clip, self._bones(clip)

    def _tl_frame_of(self):
        st = self.sim
        return st.get("frame", 0.0)

    def _replay_segments(self):
        """[(camera number, camera dict, [(t0, t1), ...])]: when each replay camera is the one in use while a car drives the lap (estimate, as in the simulator)."""
        t = self.trk
        reps = TS.replay_cameras(t.cams) if t else []
        if not reps or len(t.waypoints) < 4:
            return []
        tot = self._sim_total()
        lap = t.line_length()
        N = 240
        spans = {r[0]: [] for r in reps}
        prev, start = None, 0.0
        for i in range(N + 1):
            tm = tot * i / N
            pos = TS.line_point(t.waypoints, tm / tot * lap)[0]
            best = min(reps, key=lambda r: float(np.linalg.norm((r[2] or r[1])["pos"] - pos)))[0]
            if best != prev:
                if prev is not None:
                    spans[prev].append((start, tm))
                prev, start = best, tm
        spans[prev].append((start, tot))
        return [(r[0], r[1], spans[r[0]]) for r in reps]

    def _tl_draw_replay(self):
        c = self.tl
        W = max(c.winfo_width(), 300)
        segs = self._replay_segments()
        if not segs:
            c.create_text(12, 14, anchor="w", fill="#888", text="The replay cameras need a racing line and ReplayCam cameras.")
            c.config(scrollregion=(0, 0, W, 30))
            return
        x0, x1 = self._tl_geom()
        tot = self._sim_total()
        fx = lambda sec: x0 + (x1 - x0) * sec / tot
        H = self.TL_RULER + len(segs) * self.TL_ROW * 2 + 6
        c.config(scrollregion=(0, 0, W, H))
        step = 5 if tot <= 90 else 10
        for k in range(0, int(tot) + 1, step):
            c.create_line(fx(k), self.TL_RULER - 6, fx(k), H, fill="#262b36")
            c.create_text(fx(k) + 2, 8, anchor="w", fill="#8a92a6", text="%ds" % k, font=("TkDefaultFont", 8))
        cur = self.sel[1] if self.sel and self.sel[0] == "cam" else None
        for r, (n, cam, spans) in enumerate(segs):
            y = self.TL_RULER + r * 2 * self.TL_ROW
            idx = self.trk.cams.index(cam)
            if cur == idx:
                c.create_rectangle(0, y, W, y + 2 * self.TL_ROW, fill="#232a3a", outline="")
            c.create_text(6, y + self.TL_ROW, anchor="w", fill="#ffd54a" if cur == idx else "#c8ccd6", text="ReplayCam%d" % n)
            for a, b in spans:
                c.create_rectangle(fx(a), y + 4, max(fx(b), fx(a) + 2), y + 2 * self.TL_ROW - 4, fill="#2f6f8f", outline="#4fc3f7")
        fr = self.sim["t"]
        c.create_line(fx(fr), 0, fx(fr), H, fill="#ff4d4d", width=2)
        c.create_text(fx(fr) + 4, self.TL_RULER - 8, anchor="w", fill="#ff4d4d", text="%.1fs" % fr, font=("TkDefaultFont", 8))

    def tl_draw(self):
        c = self.tl
        c.delete("all")
        if self.sim_mode.get() == "replay":
            self._tl_draw_replay()
            return
        clip, bones = self._tl_rows()
        W = max(c.winfo_width(), 300)
        if not clip:
            c.create_text(12, 14, anchor="w", fill="#888", text="This track has no camera animation clips (only static cameras: use the Cameras tab).")
            c.config(scrollregion=(0, 0, W, 30))
            return
        x0, x1 = self._tl_geom()
        dur = max(1, clip["duration"])
        fx = lambda fr: x0 + (x1 - x0) * fr / dur
        H = self.TL_RULER + len(bones) * 2 * self.TL_ROW + 6
        c.config(scrollregion=(0, 0, W, H))
        step = 30 if dur <= 600 else 60
        for fr in range(0, dur + 1, step):
            c.create_line(fx(fr), self.TL_RULER - 6, fx(fr), H, fill="#262b36")
            c.create_text(fx(fr) + 2, 8, anchor="w", fill="#8a92a6", text="%.0fs" % (fr / 30.0), font=("TkDefaultFont", 8))
        cur_bi = self.sim.get("bi")
        for r, bi in enumerate(bones):
            y = self.TL_RULER + r * 2 * self.TL_ROW
            sel = bi == cur_bi
            if sel:
                c.create_rectangle(0, y, W, y + 2 * self.TL_ROW, fill="#232a3a", outline="")
            c.create_text(6, y + self.TL_ROW, anchor="w", fill="#ffd54a" if sel else "#c8ccd6", text=clip["bones"][bi][:20])
            ch = clip["channels"][bi]
            for sub, key in enumerate(("T", "R")):
                yy = y + sub * self.TL_ROW + self.TL_ROW / 2
                c.create_text(x0 - 12, yy, anchor="e", fill="#6c7386", text=key, font=("TkDefaultFont", 7))
                cv = ch.get(key)
                if not cv:
                    continue
                c.create_line(fx(0), yy, fx(cv["times"][-1]), yy, fill="#303647")
                for k, tm in enumerate(cv["times"]):
                    on = self.tl_sel == (bi, key, k)
                    col = "#ff4d4d" if on else ("#4fc3f7" if key == "T" else "#ff9f43")
                    cx, h = fx(tm), 5 if not on else 6
                    c.create_polygon(cx, yy - h, cx + h, yy, cx, yy + h, cx - h, yy, fill=col, outline="#101319")
        fr = self.sim.get("frame")
        if fr is not None:
            c.create_line(fx(fr), 0, fx(fr), H, fill="#ff4d4d", width=2)
            c.create_text(fx(fr) + 4, self.TL_RULER - 8, anchor="w", fill="#ff4d4d", text="%d" % round(fr), font=("TkDefaultFont", 8))

    def _tl_hit(self, x, y):
        """('key', bone, chan, k) | ('label', bone) | ('time', frame)"""
        clip, bones = self._tl_rows()
        if not clip:
            return None
        x0, x1 = self._tl_geom()
        y = self.tl.canvasy(y)
        dur = max(1, clip["duration"])
        frame = (x - x0) / float(x1 - x0) * dur
        if y < self.TL_RULER:
            return ("time", max(0.0, min(dur, frame)))
        r = int((y - self.TL_RULER) // (2 * self.TL_ROW))
        if r >= len(bones):
            return None
        bi = bones[r]
        if x < x0 - 14:
            return ("label", bi)
        sub = int((y - self.TL_RULER - r * 2 * self.TL_ROW) // self.TL_ROW)
        key = ("T", "R")[min(sub, 1)]
        cv = clip["channels"][bi].get(key)
        if cv:
            best = min(range(len(cv["times"])), key=lambda k: abs(x0 + (x1 - x0) * cv["times"][k] / dur - x))
            if abs(x0 + (x1 - x0) * cv["times"][best] / dur - x) <= 7:
                return ("key", bi, key, best)
        return ("time", max(0.0, min(dur, frame)), bi)

    def _tl_goto(self, frame, bi=None):
        """Put the playhead on a frame (of one camera): switches the simulator to that camera."""
        clip = self._clip()
        if not clip:
            return
        if bi is not None:
            name = clip["bones"][bi]
            self.bone_cb.set(name)
            self.sim["playing"] = False
            self.play_btn.config(text="Play")
            self.sim_scale.config(to=self._sim_total())
        elif self.bone_cb.get().startswith("All") or not self.bone_cb.get():
            return
        self.sim_mode.set("intro")
        self.sim["t"] = frame / 30.0
        self.sim_t.set(self.sim["t"])
        self.sim_update()

    def _tl_replay_hit(self, e):
        x0, x1 = self._tl_geom()
        tot = self._sim_total()
        sec = max(0.0, min(tot, (e.x - x0) / float(x1 - x0) * tot))
        segs = self._replay_segments()
        y = self.tl.canvasy(e.y)
        r = int((y - self.TL_RULER) // (2 * self.TL_ROW)) if y >= self.TL_RULER else -1
        return sec, (segs[r][1] if 0 <= r < len(segs) else None)

    def _tl_press(self, e):
        if self.sim_mode.get() == "replay":
            sec, cam = self._tl_replay_hit(e)
            if cam is not None and e.x < self.TL_LABEL - 14:                 # click a name: select that camera (Cameras tab, view)
                self._set_sel("cam", self.trk.cams.index(cam))
            else:
                self.tl_drag = ("rtime",)
                self.sim["t"] = sec
                self.sim_t.set(sec)
                self.sim_update()
            return
        h = self._tl_hit(e.x, e.y)
        self.tl_drag = None
        if not h:
            return
        if h[0] == "label":
            self.tl_sel = None
            self._tl_set_fields(None)
            self._tl_goto(0.0, h[1])
        elif h[0] == "key":
            _k, bi, key, k = h
            self.tl_sel = (bi, key, k)
            clip = self._clip()
            self._tl_goto(clip["channels"][bi][key]["times"][k], bi)
            self._tl_set_fields(self.tl_sel)
            self.tl_drag = ("key", bi, key, k)
        else:
            bi = h[2] if len(h) > 2 else None
            self.tl_drag = ("time", bi)
            self._tl_goto(h[1], bi)

    def _tl_move(self, e):
        if not self.tl_drag:
            return
        if self.tl_drag[0] == "rtime":
            sec, _c = self._tl_replay_hit(e)
            self.sim["t"] = sec
            self.sim_t.set(sec)
            self.sim_update()
            return
        clip = self._clip()
        x0, x1 = self._tl_geom()
        frame = (e.x - x0) / float(x1 - x0) * max(1, clip["duration"])
        if self.tl_drag[0] == "time":
            self._tl_goto(max(0.0, min(clip["duration"], frame)), self.tl_drag[1])
        else:
            _k, bi, key, k = self.tl_drag
            cv = clip["channels"][bi][key]
            f = TS.clip_retime_key(cv, k, frame)
            self.trk.dirty.add("clips")
            self._tl_goto(f, bi)

    def _tl_release(self, e):
        if self.tl_drag and self.tl_drag[0] == "rtime":
            self.tl_drag = None
            return
        if self.tl_drag and self.tl_drag[0] == "key":
            self.status("Key moved to frame %d. Save as… writes the camera animation into the track." % round(self._clip()["channels"][self.tl_drag[1]][self.tl_drag[2]]["times"][self.tl_drag[3]]))
        self.tl_drag = None

    def _tl_set_fields(self, sel):
        if sel is None or not self.trk or not self._clip():
            for lb, v in zip(self.tl_names, self.tl_vars):
                lb.config(text="-")
                v.set("")
            self.tl_lbl.config(text="Click a key (diamond) to edit it; drag it sideways to retime; click the ruler to scrub.")
            return
        bi, key, k = sel
        cv = self._clip()["channels"][bi][key]
        v = cv["p"][k]
        if key == "T":
            vals, names = list(v), ("X", "Y", "Z")
        else:
            vals, names = list(TS.quat_to_ypr(v)), ("Yaw", "Pitch", "Roll")
        for lb, var, nm, x in zip(self.tl_names, self.tl_vars, names, vals):
            lb.config(text=nm)
            var.set("%.3f" % x)
        self.tl_lbl.config(text="%s  %s key %d  frame %d" % (self._clip()["bones"][bi], "position" if key == "T" else "rotation", k, cv["times"][k]))

    @guard
    def tl_apply(self):
        if not self.tl_sel:
            messagebox.showinfo(APP, "Click a key in the timeline first.")
            return
        bi, key, k = self.tl_sel
        cv = self._clip()["channels"][bi][key]
        a = [float(v.get()) for v in self.tl_vars]
        if key == "T":
            TS.clip_set_key(cv, k, a)
        else:
            TS.clip_set_key(cv, k, TS.ypr_to_quat(*a), rotation=True)
        self.trk.dirty.add("clips")
        self.sim_update()
        self._tl_set_fields(self.tl_sel)

    @guard
    def tl_aim_wp(self):
        if not self.tl_sel:
            messagebox.showinfo(APP, "Click a key in the timeline first.")
            return
        if not (self.sel and self.sel[0] == "wp"):
            messagebox.showinfo(APP, "Select a waypoint in the view or the racing-line list first.")
            return
        bi, key, k = self.tl_sel
        clip = self._clip()
        ch = clip["channels"][bi]
        tm = ch[key]["times"][k]
        pos = TS.sample_clip(clip, bi, tm)[0] if "T" in ch else self.trk.cams[0]["pos"]
        target = self.trk.waypoints[self.sel[1]]["pos"]
        if "R" not in ch:
            messagebox.showinfo(APP, "This camera has no rotation animation.")
            return
        # rotation key at the same time (or the key that is selected when it is a rotation key)
        rk = ch["R"]
        kk = k if key == "R" else min(range(len(rk["times"])), key=lambda j: abs(rk["times"][j] - tm))
        old = TS.quat_to_ypr(rk["p"][kk])
        q = TS.quat_look(np.asarray(target, float) - np.asarray(pos, float))
        q = TS.quat_mul(q, np.array([0, 0, math.sin(math.radians(old[2]) / 2), math.cos(math.radians(old[2]) / 2)]))
        TS.clip_set_key(rk, kk, q, rotation=True)
        self.tl_sel = (bi, "R", kk)
        self.trk.dirty.add("clips")
        self.sim_update()
        self._tl_set_fields(self.tl_sel)

    @guard
    def tl_smooth(self):
        if not self.tl_sel:
            messagebox.showinfo(APP, "Click a key of the curve first.")
            return
        bi, key, k = self.tl_sel
        cv = self._clip()["channels"][bi][key]
        m0, m1 = TS._auto_tangents(cv["times"], cv["p"])
        cv["m0"][:], cv["m1"][:] = m0, m1
        cv["dirty"] = True
        self.trk.dirty.add("clips")
        self.sim_update()


    def _tab_info(self, nb):
        t = ttk.Frame(nb, padding=6)
        nb.add(t, text="Info")
        self.info = tk.Text(t, wrap="word", height=20, bg="#15181e", fg="#d0d4dc", relief="flat")
        self.info.pack(fill="both", expand=True)

    # ------------------------------------------------------------------------------------------ helpers
    def status(self, s):
        self.stat.config(text=s)
        self.root.update_idletasks()

    def busy(self, on):
        self.root.config(cursor="watch" if on else "")
        self.root.update_idletasks()

    def need(self):
        if not self.trk:
            messagebox.showinfo(APP, "Open a track first.")
            return False
        return True

    # ------------------------------------------------------------------------------------------ open / save
    @guard
    def open_dialog(self):
        p = filedialog.askopenfilename(title="Open a track", filetypes=[("Track", "*.sif *.zif"), ("All files", "*.*")])
        if p:
            self.open_track(p)

    @guard
    def open_track(self, path):
        self.busy(True)
        self.status("Reading %s …" % os.path.basename(path))
        if self.trk:
            self.trk.close()
        t = TS.Track()
        t.open(path, log=lambda s: None)
        self.trk = t
        self.sel = None
        self.path = path
        self.root.title("%s - %s (%s)" % (APP, os.path.basename(path), t.platform.upper()))
        self._fill_trees()
        self.sim_setup()
        self.info.delete("1.0", "end")
        self.info.insert("end", t.summary)
        if t.other_routes:
            self.info.insert("end", "\n%d waypoints belong to shortcut routes. They are shown (purple) but the rebuilt lap data keeps one route only.\n" % len(t.other_routes))
        if not t.mesh:
            self.info.insert("end", "\nNo visual model could be read for the viewer.\n")
        self.fit()
        self.busy(False)
        self.status("Opened %s: %d waypoints, %d lap objects, %d cameras%s." % (os.path.basename(path), len(t.waypoints), len(t.objects), len(t.cams),
                                                                           ", collision %d triangles" % len(t.coll["T"]) if t.coll else ""))

    @guard
    def new_template(self):
        p = filedialog.asksaveasfilename(title="Save the template track as (Wii .sif)", defaultextension=".sif", filetypes=[("Wii track", "*.sif")])
        if not p:
            return
        sig = os.path.splitext(p)[0] + ".sig"
        TS.new_from_template(p, sig)
        self.open_track(p)

    @guard
    def new_scratch(self):
        p = filedialog.asksaveasfilename(title="Where to keep the new track (Wii .sif)", defaultextension=".sif", initialfile="MyTrack.sif", filetypes=[("Wii track", "*.sif")])
        if not p:
            return
        opts = dict(kerbs=messagebox.askyesno(APP, "Add low red/white kerb walls along both road edges?"),
                    ground=messagebox.askyesno(APP, "Add a grass ground plane under the track?"), road_png=None)
        if messagebox.askyesno(APP, "Use your own road texture (a PNG)?\n\nNo = a generated asphalt texture with edge lines and a dashed centre line."):
            f = filedialog.askopenfilename(title="Road texture", filetypes=[("PNG", "*.png"), ("All", "*.*")])
            opts["road_png"] = f or None
        TS.new_from_template(p, os.path.splitext(p)[0] + ".sig")
        self.open_track(p)
        self.trk.scratch = opts
        self.trk.mesh = None
        self.trk.cams = []                    # the template's cameras are placed along your line when you save
        self.trk.dirty.add("line")
        self.redraw()
        self.status("New track: click 'Draw a new racing line…' (Racing line tab), click points around the course in the Top view, then Finish. The road, kerbs, ground, collision, "
                    "lap data, item boxes and cameras are generated when you Save as.")
        self.set_mode("top")
        self.draw_start()

    @guard
    def new_scratch_pc(self):
        use_tpl = messagebox.askyesno(APP, "Use the built-in PC track template?\n\nYes = recommended, nothing else needed.\nNo = pick a PC track .zif of your own as the base instead "
                                      "(its scenery is removed; the file itself is not changed).")
        if use_tpl:
            d = filedialog.asksaveasfilename(title="Where to keep the new track (PC .zif)", defaultextension=".zif", initialfile="MyTrack.zif", filetypes=[("PC track", "*.zif")])
            if not d:
                return
            TS.new_pc_from_template(d, os.path.splitext(d)[0] + ".zig")
        else:
            d = filedialog.askopenfilename(title="PC donor track (.zif)", filetypes=[("PC track", "*.zif"), ("All", "*.*")])
            if not d:
                return
        opts = dict(kerbs=messagebox.askyesno(APP, "Add low red/white kerb walls along both road edges?"),
                    ground=messagebox.askyesno(APP, "Add a grass ground plane under the track?"), road_png=None)
        if messagebox.askyesno(APP, "Use your own road texture (a PNG)?\n\nNo = a generated asphalt texture with edge lines and a dashed centre line."):
            f = filedialog.askopenfilename(title="Road texture", filetypes=[("PNG", "*.png"), ("All", "*.*")])
            opts["road_png"] = f or None
        opts["compress"] = messagebox.askyesno(APP, "Save the track compressed (zlib, like the retail files)?\n\nYes = a few MB instead of ~64 MB (recommended).\nNo = plain files.")
        
        self.open_track(d)
        t = self.trk
        if t.platform != "pc":
            raise ValueError("that is not a PC track")
        opts["donor"] = (t.path, t.zig)
        t.scratch = opts
        t.mesh, t.cams, t.coll, t.objects = None, [], None, []
        t.waypoints, t.other_routes = [], []
        t.dirty.add("line")
        self._fill_trees()
        self.redraw()
        self.status("New PC track: click 'Draw a new racing line…' (Racing line tab), click points around the course in the Top view, then Finish. Save as writes the whole track.")
        self.set_mode("top")
        self.draw_start()

    @guard
    def save_as(self):
        if not self.need():
            return
        pc = self.trk.platform == "pc"
        ext = ".zif" if pc else ".sif"
        p = filedialog.asksaveasfilename(title="Save the edited track as", defaultextension=ext, filetypes=[("Track", "*" + ext)],
                                         initialfile=os.path.splitext(os.path.basename(self.path))[0] + "_edit" + ext)
        if not p:
            return
        if os.path.abspath(p) == os.path.abspath(self.path) and not messagebox.askyesno(APP, "Overwrite the file you opened?"):
            return
        self.busy(True)
        self.status("Building …")
        logs = []
        a, b = self.trk.build(p, log=logs.append)
        self.busy(False)
        self.status("Saved %s and %s" % (os.path.basename(a), os.path.basename(b)))
        messagebox.showinfo(APP, "Saved:\n%s\n%s\n\n%s\n\nEdits written: %s" % (a, b, "\n".join(logs[-6:]), ", ".join(sorted(self.trk.dirty)) or "none (an unchanged copy)"))

    # ------------------------------------------------------------------------------------------ model / data
    @guard
    def export_model(self):
        if not self.need():
            return
        d = filedialog.askdirectory(title="Export the visual model to this folder")
        if d:
            self.busy(True)
            n = self.trk.export_model_obj(d)
            self.busy(False)
            messagebox.showinfo(APP, "%d OBJ file(s) written to\n%s\n\nEdit them in Blender (keep object names) and import the folder back." % (len(n), d))

    @guard
    def import_model(self):
        if not self.need():
            return
        d = filedialog.askdirectory(title="Folder with the edited OBJ (and .mtl / textures)")
        if d:
            self.busy(True)
            self.status("Importing the model …")
            self.trk.import_model_obj(d)
            self.busy(False)
            self.status("Model imported (applied when you save).")
            messagebox.showinfo(APP, "The edited model will be written into the track when you use Save as.")

    @guard
    def export_coll(self):
        if not self.need():
            return
        p = filedialog.asksaveasfilename(defaultextension=".obj", initialfile="collision.obj", filetypes=[("OBJ", "*.obj")])
        if p:
            self.trk.export_collision_obj(p)

    @guard
    def import_coll(self):
        if not self.need():
            return
        p = filedialog.askopenfilename(title="Edited collision.obj", filetypes=[("OBJ", "*.obj")])
        if p:
            sc = simpledialog.askfloat(APP, "Scale factor for the OBJ (1 = unchanged):", initialvalue=1.0)
            if sc:
                self.trk.set_collision_obj(p, sc)
                self.layers["coll"].set(True)
                self.redraw()
                self.status("Collision OBJ loaded (applied when you save).")

    @guard
    def gen_coll(self):
        if not self.need():
            return
        ext = simpledialog.askfloat(APP, "Extra drivable width on each side of the road width (units, 0 = exactly the road):", initialvalue=0.0, minvalue=0)
        if ext is None:
            return
        n = self.trk.generate_collision(extend=ext)
        self.layers["coll"].set(True)
        self.redraw()
        self.status("Generated collision: %d triangles (applied when you save)." % n)

    @guard
    def export_csvs(self):
        if not self.need():
            return
        d = filedialog.askdirectory(title="Write waypoints.csv / lap_objects.csv / cameras.csv to")
        if d:
            self.trk.write_csvs(d)
            self.status("CSVs written to %s" % d)

    # ------------------------------------------------------------------------------------------ trees / selection
    def _fill_trees(self):
        t = self.trk
        self.wp_tree.delete(*self.wp_tree.get_children())
        for i, w in enumerate(t.waypoints):
            self.wp_tree.insert("", "end", iid="w%d" % i, values=(i, "%.1f" % w["pos"][0], "%.1f" % w["pos"][1], "%.1f" % w["pos"][2], "%.1f" % w["width"]))
        self.cam_tree.delete(*self.cam_tree.get_children())
        for i, c in enumerate(t.cams):
            self.cam_tree.insert("", "end", iid="c%d" % i, values=(c["name"], c["kind"], "%.0f" % c["pos"][0], "%.0f" % c["pos"][1], "%.0f" % c["pos"][2]))
        self.line_lbl.config(text="%d waypoints, lap length %.0f units.\nWaypoint 0 is the start line. The lap triggers (start line, checkpoints, 8 grid slots) are rebuilt from the line when you save."
                             % (len(t.waypoints), t.line_length()))
        self.cam_lbl.config(text="%d cameras." % len(t.cams) if t.cams else "This track has no cameras. 'Add cameras along the racing line' places some.")

    def _refresh_row(self, kind, i):
        t = self.trk
        if kind == "wp":
            w = t.waypoints[i]
            self.wp_tree.item("w%d" % i, values=(i, "%.1f" % w["pos"][0], "%.1f" % w["pos"][1], "%.1f" % w["pos"][2], "%.1f" % w["width"]))
        elif kind == "cam":
            c = t.cams[i]
            self.cam_tree.item("c%d" % i, values=(c["name"], c["kind"], "%.0f" % c["pos"][0], "%.0f" % c["pos"][1], "%.0f" % c["pos"][2]))

    def _set_sel(self, kind, i, scroll=True):
        self.sel = (kind, i)
        t = self.trk
        if kind == "wp":
            w = t.waypoints[i]
            for k, v in zip(("x", "y", "z", "width"), (*w["pos"], w["width"])):
                self.wp_ent[k].delete(0, "end")
                self.wp_ent[k].insert(0, "%.3f" % v)
            if scroll:
                self.wp_tree.selection_set("w%d" % i)
                self.wp_tree.see("w%d" % i)
        elif kind == "cam":
            c = t.cams[i]
            for k, v in zip(("x", "y", "z", "yaw", "pitch", "roll"), (*c["pos"], *TS.quat_to_ypr(c["rot"]))):
                self.cam_ent[k].delete(0, "end")
                self.cam_ent[k].insert(0, "%.3f" % v)
            if scroll:
                self.cam_tree.selection_set("c%d" % i)
                self.cam_tree.see("c%d" % i)
        self.redraw()
        if self.sim_mode.get() == "replay":
            self.tl_draw()

    def _tree_select(self, kind):
        tree = self.wp_tree if kind == "wp" else self.cam_tree
        s = tree.selection()
        if s:
            self._set_sel(kind, int(s[0][1:]), scroll=False)

    # ------------------------------------------------------------------------------------------ waypoint actions
    def _wp(self):
        if self.trk and self.sel and self.sel[0] == "wp":
            return self.sel[1]
        messagebox.showinfo(APP, "Select a waypoint first (click it in the view or in the list).")
        return None

    @guard
    def apply_wp(self):
        i = self._wp()
        if i is None:
            return
        w = self.trk.waypoints[i]
        w["pos"] = np.array([float(self.wp_ent[k].get()) for k in ("x", "y", "z")])
        w["width"] = max(1.0, float(self.wp_ent["width"].get()))
        self.trk.recompute_line()
        self._after_line_edit(i)

    @guard
    def draw_start(self):
        if not self.need():
            return
        if self.draw is not None:                                  # second click = finish
            return self.draw_finish()
        if self.view.mode != "top":
            self.set_mode("top")
        h = simpledialog.askfloat(APP, "Height (y) to draw the line at:", initialvalue=0.0)
        if h is None:
            return
        self.draw = dict(y=h, pts=[])
        self.draw_btn.config(text="Finish and close the line")
        self.status("Drawing: click points around the track in the Top view (in driving order), then press 'Finish and close the line'. Esc cancels.")
        self.root.bind("<Escape>", lambda e: self.draw_cancel())

    def draw_cancel(self):
        self.draw = None
        self.draw_btn.config(text="Draw a new racing line…")
        self.status("Drawing cancelled.")
        self.redraw()

    @guard
    def draw_finish(self):
        d, self.draw = self.draw, None
        self.draw_btn.config(text="Draw a new racing line…")
        if len(d["pts"]) < 3:
            self.status("Need at least 3 points.")
            return
        wd = simpledialog.askfloat(APP, "Road width:", initialvalue=60.0, minvalue=1) or 60.0
        self.trk.set_line_from_points(d["pts"], spacing=max(5.0, wd / 3), width=wd)
        self.trk.dirty.add("line")
        self._after_line_edit(0)
        if self.trk.scratch is not None:
            self.set_mode("3d")
            self.fit()
            self.status("Racing line created: %d waypoints. Drag points to reshape it; the road in the view follows. Save as builds the whole track." % len(self.trk.waypoints))
        else:
            self.status("Racing line created: %d waypoints. Use Model / data > Generate collision, then Save as." % len(self.trk.waypoints))

    def _after_line_edit(self, i=None):
        self._fill_trees()
        if i is not None and i < len(self.trk.waypoints):
            self._set_sel("wp", i)
        else:
            self.sel = None
            self.redraw()

    @guard
    def wp_insert(self):
        i = self._wp()
        if i is not None:
            k = self.trk.insert_waypoint(i)
            self._after_line_edit(k)

    @guard
    def wp_delete(self):
        i = self._wp()
        if i is not None:
            self.trk.delete_waypoint(i)
            self._after_line_edit(min(i, len(self.trk.waypoints) - 1))

    @guard
    def wp_start(self):
        i = self._wp()
        if i is not None:
            self.trk.rotate_start(i)
            self._after_line_edit(0)

    @guard
    def wp_reverse(self):
        if self.need():
            self.trk.reverse_line()
            self._after_line_edit(0)

    @guard
    def wp_smooth(self):
        if self.need():
            self.trk.smooth_line(2)
            self._after_line_edit(None)

    @guard
    def wp_snap(self):
        if self.need():
            n = self.trk.snap_to_floor()
            self._after_line_edit(None)
            self.status("%d waypoints moved onto the collision floor." % n)

    @guard
    def wp_scale(self):
        if self.need():
            f = simpledialog.askfloat(APP, "Scale the racing line (positions and road width) by:", initialvalue=1.0, minvalue=0.01, maxvalue=100)
            if f:
                self.trk.scale_line(f)
                self._after_line_edit(None)

    @guard
    def wp_width_all(self):
        if self.need():
            v = simpledialog.askfloat(APP, "Road width for every waypoint:", initialvalue=float(np.mean([w["width"] for w in self.trk.waypoints])), minvalue=1)
            if v:
                for w in self.trk.waypoints:
                    w["width"] = v
                self.trk.dirty.add("line")
                self._after_line_edit(None)

    # ------------------------------------------------------------------------------------------ camera actions
    def _cam(self):
        if self.trk and self.sel and self.sel[0] == "cam":
            return self.sel[1]
        messagebox.showinfo(APP, "Select a camera first.")
        return None

    @guard
    def apply_cam(self):
        i = self._cam()
        if i is not None:
            self.trk.move_camera(i, [float(self.cam_ent[k].get()) for k in ("x", "y", "z")])
            c = self.trk.cams[i]
            ypr = [float(self.cam_ent[k].get()) for k in ("yaw", "pitch", "roll")]
            if max(abs(a - b) for a, b in zip(ypr, TS.quat_to_ypr(c["rot"]))) > 0.01:      # only when the angles were edited
                c["rot"] = TS.ypr_to_quat(*ypr)
                self.trk.dirty.add("cams")
            self._refresh_row("cam", i)
            self.redraw()

    @guard
    def cam_aim_wp(self):
        i = self._cam()
        if i is None:
            return
        s = self.wp_tree.selection()
        if not s:
            messagebox.showinfo(APP, "Select a waypoint in the Racing line tab first, then come back and select the camera.")
            return
        self.trk.aim_camera(i, self.trk.waypoints[int(s[0][1:])]["pos"])
        self.redraw()

    @guard
    def cam_aim_line(self):
        i = self._cam()
        if i is None:
            return
        W = self.trk.waypoints
        p = self.trk.cams[i]["pos"]
        d = [float(np.linalg.norm(w["pos"] - p)) for w in W]
        k = int(np.argmin(d))
        self.trk.aim_camera(i, W[(k + 4) % len(W)]["pos"])
        self.redraw()

    @guard
    def cam_add(self):
        if self.need():
            if self.trk.cams:
                messagebox.showinfo(APP, "This track already has cameras; move them instead.")
                return
            self.trk.dirty.add("cams")
            self.trk.auto_cams = True
            messagebox.showinfo(APP, "Cameras for a track that has none are generated when you Save as (placed along the racing line).")

    # ------------------------------------------------------------------------------------------ view
    def set_mode(self, m):
        self.view.mode = m
        self.fit()

    def fit(self):
        t = self.trk
        if not t:
            return
        pts = [w["pos"] for w in t.waypoints]
        if t.scratch is not None and pts:
            pass
        elif t.coll is not None and len(t.coll["V"]):
            pts = np.vstack([np.array(pts).reshape(-1, 3), t.coll["V"]])
        elif t.mesh:
            pts = np.vstack([np.array(pts).reshape(-1, 3), t.mesh["V"][::7]])
        self.view.fit(np.array(pts).reshape(-1, 3))
        self.redraw()

    def _on_size(self, e):
        self.view.w, self.view.h = e.width, e.height
        self.redraw()

    def _wheel(self, f):
        self.view.zoom(f)
        self.redraw()

    def _pick(self, x, y, rad=12):
        t = self.trk
        if not t:
            return None
        best, bd = None, rad * rad
        keys = self.sim.get("keys") or []
        if keys and self.sim_mode.get() == "intro":
            sx, sy, _, vis = self.view.project(np.array([q for _k, q in keys]))
            d = (sx - x) ** 2 + (sy - y) ** 2
            d[~vis] = 1e18
            i = int(np.argmin(d))
            if d[i] < bd:
                bd, best = d[i], ("ak", keys[i][0])
        for kind, pts in (("wp", [w["pos"] for w in t.waypoints]), ("cam", [c["pos"] for c in t.cams])):
            if not pts:
                continue
            if kind == "cam" and not self.layers["cams"].get():
                continue
            sx, sy, _, vis = self.view.project(np.array(pts))
            d = (sx - x) ** 2 + (sy - y) ** 2
            d[~vis] = 1e18
            i = int(np.argmin(d))
            if d[i] < bd:
                bd, best = d[i], (kind, i)
        return best

    def _press(self, e):
        self.drag = None
        self._last = (e.x, e.y)
        if self.draw is not None and self.view.mode == "top":
            q = self.view.to_plane(e.x, e.y, self.draw["y"])
            self.draw["pts"].append(q)
            self.redraw()
            return
        if self.edit_var.get() and self.trk and not (e.state & 0x1):
            p = self._pick(e.x, e.y)
            if p and p[0] == "ak":
                bi = self.sim["bi"]
                self.tl_sel = (bi, "T", p[1])
                cv = self._clip()["channels"][bi]["T"]
                self._tl_goto(cv["times"][p[1]], bi)
                self._tl_set_fields(self.tl_sel)
                self.drag = p
                return
            if p:
                self._set_sel(*p)
                self.drag = p
                return
        self.drag = "pan" if (e.state & 0x1 or self.view.mode == "top") else "orbit"

    def _move(self, e):
        dx, dy = e.x - self._last[0], e.y - self._last[1]
        self._last = (e.x, e.y)
        if isinstance(self.drag, tuple):
            kind, i = self.drag
            t = self.trk
            if kind == "ak":
                cv = self._clip()["channels"][self.sim["bi"]]["T"]
                cur = cv["p"][i]
                if e.state & 0x4:                                              # Ctrl: move up / down
                    q = np.array(cur, float)
                    q[1] -= dy * max(self.view.dist if self.view.mode == "3d" else 1.0 / self.view.scale, 1.0) * 0.002 * (1 if self.view.mode == "3d" else 40)
                else:
                    q = self.view.to_plane(e.x, e.y, cur[1])
                if q is not None:
                    TS.clip_set_key(cv, i, q)
                    t.dirty.add("clips")
                    self._tl_set_fields(self.tl_sel)
                    self.sim_update()
                return
            cur = (t.waypoints[i]["pos"] if kind == "wp" else t.cams[i]["pos"])
            if kind == "cam" and (e.state & 0x4):                              # Ctrl: move the camera up / down
                q = np.array(cur, float)
                q[1] -= dy * (max(self.view.dist, 1.0) * 0.002 if self.view.mode == "3d" else 40.0 / self.view.scale * 0.1)
            else:
                q = self.view.to_plane(e.x, e.y, cur[1])
            if q is not None:
                if kind == "wp":
                    t.waypoints[i]["pos"] = q
                    t.dirty.add("line")
                else:
                    t.move_camera(i, q)
        elif self.drag == "pan":
            self.view.pan(dx, dy)
        elif self.drag == "orbit":
            self.view.orbit(dx, dy)
        self._queue_redraw()

    def _release(self, e):
        if isinstance(self.drag, tuple):
            kind, i = self.drag
            if kind == "ak":
                self.status("Camera key moved (Ctrl+drag changes its height). Save as… writes the camera animation into the track.")
            elif kind == "wp":
                self.trk.recompute_line()
                self._fill_trees()
                self._set_sel("wp", i)
            else:
                self._refresh_row("cam", i)
                self._set_sel("cam", i)
        self.drag = None
        self.redraw()

    def _press_pan(self, e):
        self._last = (e.x, e.y)

    def _move_pan(self, e):
        self.view.pan(e.x - self._last[0], e.y - self._last[1])
        self._last = (e.x, e.y)
        self._queue_redraw()

    def _queue_redraw(self):
        if self._redraw_job is None:
            self._redraw_job = self.root.after(16, self.redraw)

    # ------------------------------------------------------------------------------------------ drawing
    def redraw(self):
        self._redraw_job = None
        self.mode_lbl.config(text="%s view" % ("Top" if self.view.mode == "top" else "3D"))
        self._render(self.canvas, self.view, False)
        if self.pv is not None:
            self._render(self.pv_canvas, self.pv_view, True)

    def _render(self, canvas, view, preview):
        keep = (self.canvas, self.view)
        self.canvas, self.view = canvas, view
        try:
            self._render_body(preview)
        finally:
            self.canvas, self.view = keep

    def _render_body(self, preview):
        c = self.canvas
        c.delete("all")
        v = self.view
        t = self.trk
        if not t:
            c.create_text(v.w / 2, v.h / 2, text="Open a track to start", fill="#888", font=("TkDefaultFont", 16))
            return
        if t.scratch is not None:
            t.refresh_scratch_preview()
        if preview:
            c.create_rectangle(0, 0, v.w, v.h, fill="#7ea6d8", outline="")           # sky
            c.create_rectangle(0, v.h / 2, v.w, v.h, fill="#4b5a3c", outline="")
        if self.layers["grid"].get() and not preview:
            self._grid()
        if self.layers["mesh"].get() and t.mesh:
            self._tris(t.mesh["V"], t.mesh["T"], t.mesh["C"], None, cap=5000 if preview else (4000 if self.sim['playing'] else None))
        if self.layers["coll"].get() and t.coll is not None:
            cols = np.array([[int(SURF_COLS[k % len(SURF_COLS)][j:j + 2], 16) / 255 for j in (1, 3, 5)] for k in range(len(t.coll["names"]) or 1)])
            self._tris(t.coll["V"], t.coll["T"], cols[t.coll["S"] % len(cols)] * 1.6 if len(t.coll["S"]) else None, "#10331f")
        if preview:
            if t.waypoints:
                self._edges_only()
            self._sim_overlay(True)
            return
        if self.layers["routes"].get() and t.other_routes:
            self._poly([w["pos"] for w in sorted(t.other_routes, key=lambda w: w["dist"])], COL["route"], dots=True, closed=False)
        if self.layers["line"].get() and t.waypoints:
            self._line()
        self._sim_overlay(False)
        if self.draw is not None and self.draw["pts"]:
            self._poly(self.draw["pts"], "#ff6bd6", dots=True, closed=False, width=2)
        if self.layers["lap"].get():
            self._lap()
        if self.layers["cams"].get():
            self._cams()
        # origin axes
        if v.mode == "3d":
            ax = self.view.project(np.array([[0, 0, 0], [100, 0, 0], [0, 100, 0], [0, 0, 100]]) * max(1.0, v.dist / 2000))
            for k, col in ((1, "#e55"), (2, "#5e5"), (3, "#58f")):
                c.create_line(ax[0][0], ax[1][0], ax[0][k], ax[1][k], fill=col)

    def _grid(self):
        v, c = self.view, self.canvas
        t = self.trk
        ys = min((w["pos"][1] for w in t.waypoints), default=0.0) - 1.0
        cen = v.target
        span = (max(v.w, v.h) / v.scale / 2 if v.mode == "top" else v.dist * 1.2)
        step = 10 ** math.floor(math.log10(max(span / 4, 1)))
        n = int(span / step) + 2
        x0, z0 = round(cen[0] / step) * step, round(cen[2] / step) * step
        for k in range(-n, n + 1):
            for a, b in (((x0 + k * step, ys, z0 - n * step), (x0 + k * step, ys, z0 + n * step)), ((x0 - n * step, ys, z0 + k * step), (x0 + n * step, ys, z0 + k * step))):
                sx, sy, _, vis = v.project(np.array([a, b]))
                if vis.all():
                    c.create_line(sx[0], sy[0], sx[1], sy[1], fill=COL["grid"])

    def _tris(self, V, T, C, outline, cap=None):
        v, c = self.view, self.canvas
        cap = cap or (int(self.tri_cap.get()) if hasattr(self, "tri_cap") else 20000)
        sx, sy, d, vis = v.project(V)
        A, B, Cc = T[:, 0], T[:, 1], T[:, 2]
        ok = vis[A] & vis[B] & vis[Cc]
        area = np.abs((sx[B] - sx[A]) * (sy[Cc] - sy[A]) - (sx[Cc] - sx[A]) * (sy[B] - sy[A])) * 0.5
        ok &= area > 1.2                                   # sub-pixel triangles add nothing
        inview = ((sx[A] > -50) | (sx[B] > -50)) & ((sx[A] < v.w + 50) | (sx[B] < v.w + 50)) & ((sy[A] > -50) | (sy[B] > -50)) & ((sy[A] < v.h + 50) | (sy[B] < v.h + 50))
        ok &= inview
        idx = np.nonzero(ok)[0]
        if not len(idx):
            return
        if len(idx) > cap:                                 # keep the ones that cover the most screen
            idx = idx[np.argpartition(-area[idx], cap - 1)[:cap]]
        depth = (d[A[idx]] + d[B[idx]] + d[Cc[idx]]) / 3
        idx = idx[np.argsort(-depth)]
        P0, P1, P2 = V[A[idx]], V[B[idx]], V[Cc[idx]]
        N = np.cross(P1 - P0, P2 - P0)
        nn = np.linalg.norm(N, axis=1)
        nn[nn == 0] = 1
        N = N / nn[:, None]
        light = np.abs(N @ _unit([0.4, 0.8, 0.45])) * 0.7 + 0.3
        base = C[idx] if C is not None else np.full((len(idx), 3), 0.6)
        shade = np.clip(base * light[:, None], 0, 1)
        wire = self.flat.get()
        for j, i in enumerate(idx):
            a, b, cc = A[i], B[i], Cc[i]
            pts = (sx[a], sy[a], sx[b], sy[b], sx[cc], sy[cc])
            if wire:
                c.create_polygon(*pts, fill="", outline=_hex(base[j] if outline is None else (0.25, 0.7, 0.45)))
            else:
                c.create_polygon(*pts, fill=_hex(shade[j]), outline=outline or "")

    def _poly(self, pts, color, dots=False, closed=True, width=1):
        if len(pts) < 2:
            return
        sx, sy, _, vis = self.view.project(np.array(pts))
        n = len(pts)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            if vis[i] and vis[j]:
                self.canvas.create_line(sx[i], sy[i], sx[j], sy[j], fill=color, width=width)
        if dots:
            for i in range(n):
                if vis[i]:
                    self.canvas.create_oval(sx[i] - 2, sy[i] - 2, sx[i] + 2, sy[i] + 2, fill=color, outline="")

    def _line(self):
        t, c = self.trk, self.canvas
        W = t.waypoints
        order = TS.lap_order(W)
        L, R = [], []
        for i in order:
            w = W[i]
            side = np.cross(w["up"], w["fwd"])
            n = np.linalg.norm(side)
            side = side / n if n > 1e-9 else np.array([1, 0, 0])
            L.append(w["pos"] - side * w["width"] / 2)
            R.append(w["pos"] + side * w["width"] / 2)
        self._poly(L, COL["edge"])
        self._poly(R, COL["edge"])
        self._poly([W[i]["pos"] for i in order], COL["wp"])
        sx, sy, _, vis = self.view.project(np.array([w["pos"] for w in W]))
        for i in range(len(W)):
            if not vis[i]:
                continue
            sel = self.sel == ("wp", i)
            r = 6 if sel else (5 if i == 0 else 3)
            c.create_oval(sx[i] - r, sy[i] - r, sx[i] + r, sy[i] + r, fill=COL["wp_sel"] if sel else (COL["start"] if i == 0 else COL["wp"]), outline="")
        s0 = order[0]
        s1 = order[1] if len(order) > 1 else None
        if s1 is not None and vis[s0] and vis[s1]:                             # direction arrow at the start line (towards the next waypoint of the lap)
            c.create_line(sx[s0], sy[s0], sx[s1], sy[s1], fill=COL["start"], width=3, arrow="last")

    def _edges_only(self):
        W = self.trk.waypoints
        L, R = [], []
        for w in [W[i] for i in TS.lap_order(W)]:
            side = np.cross(w["up"], w["fwd"])
            n = np.linalg.norm(side)
            side = side / n if n > 1e-9 else np.array([1, 0, 0])
            L.append(w["pos"] - side * w["width"] / 2)
            R.append(w["pos"] + side * w["width"] / 2)
        self._poly(L, "#e8e8e8")
        self._poly(R, "#e8e8e8")

    def _lap(self):
        t, c = self.trk, self.canvas
        for o in t.objects:
            side = np.cross([0, 1, 0], o["fwd"])
            n = np.linalg.norm(side)
            if n < 1e-9:
                continue
            side /= n
            a, b = o["pos"] - side * o["width"] / 2, o["pos"] + side * o["width"] / 2
            sx, sy, _, vis = self.view.project(np.array([a, b]))
            if vis.all():
                c.create_line(sx[0], sy[0], sx[1], sy[1], fill=COL["start"] if "start" in str(o["kind"]) else COL["lap"], width=2)

    def _cams(self):
        t, c = self.trk, self.canvas
        if not t.cams:
            return
        P = np.array([k["pos"] for k in t.cams])
        look = np.array([-TS.quat_forward(k["rot"]) for k in t.cams])
        ext = max(self.view.dist * 0.04, 8.0) if self.view.mode == "3d" else 25.0 / self.view.scale
        sx, sy, _, vis = self.view.project(P)
        tx, ty, _, vis2 = self.view.project(P + look * ext)
        for i in range(len(P)):
            if not vis[i]:
                continue
            sel = self.sel == ("cam", i)
            col = COL["cam_sel"] if sel else COL["cam"]
            if vis2[i]:
                c.create_line(sx[i], sy[i], tx[i], ty[i], fill=col)
            r = 5 if sel else 4
            c.create_polygon(sx[i], sy[i] - r, sx[i] - r, sy[i] + r, sx[i] + r, sy[i] + r, fill=col, outline="")


def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def _hex(c):
    c = np.clip(np.asarray(c, float), 0, 1)
    return "#%02x%02x%02x" % tuple(int(x * 255) for x in c)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    root = tk.Tk()
    try:
        ttk.Style().theme_use("clam")
    except tk.TclError:
        pass
    StudioApp(root, argv[0] if argv else None)
    root.mainloop()


if __name__ == "__main__":
    main()
