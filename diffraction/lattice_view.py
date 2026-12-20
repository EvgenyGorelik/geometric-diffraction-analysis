"""Interactive reciprocal-space view of the desktop indexer's exact assignments."""
from __future__ import annotations

import tkinter as tk
from tkinter import ttk

import numpy as np
from PIL import Image, ImageDraw, ImageTk

from diffraction.lattice_scene import MAX_BACKGROUND, LatticeScene, view_coordinates

COLORS = ("#4e6073", "#5adce9", "#ffb05e")


class LatticeWindow:
    def __init__(self, parent, result, index, select_frame):
        self.scene = LatticeScene(result)
        self.select_frame = select_frame
        self.window = tk.Toplevel(parent)
        self.window.title("Reciprocal lattice · frame matches")
        self.window.geometry("760x580")
        self.window.minsize(580, 420)
        self.index = None
        self.drag_origin = self.photo = None
        self.azimuth, self.elevation, self.zoom = .60, .42, 1.
        outer = ttk.Frame(self.window, padding=10)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="Reciprocal lattice (Å⁻¹)", font=("TkDefaultFont", 13, "bold")).pack(anchor="w")
        self.info = ttk.Label(outer)
        self.info.pack(anchor="w", pady=(1, 5))
        body = ttk.Frame(outer)
        body.pack(fill="both", expand=True)
        sidebar = ttk.Frame(body)
        sidebar.pack(side="left", fill="y", padx=(0, 7))
        ttk.Label(sidebar, text="Select a frame").pack(anchor="w")
        self.frames = tk.Listbox(sidebar, width=17, exportselection=False)
        scroll = ttk.Scrollbar(sidebar, command=self.frames.yview)
        scroll.pack(side="right", fill="y")
        self.frames.configure(yscrollcommand=scroll.set)
        self.frames.pack(side="left", fill="y")
        for i, report in enumerate(result["frames"]):
            self.frames.insert("end", f"{i+1:>4}   {'Held out' if report.get('holdout') else 'Fit'}")
        self.frames.bind("<<ListboxSelect>>", self.on_select)
        self.canvas = tk.Canvas(body, bg="#111922", highlightthickness=0, takefocus=True)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.canvas.bind("<ButtonPress-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.drag)
        self.canvas.bind("<Double-Button-1>", lambda _: self.reset())
        self.canvas.bind("<MouseWheel>", lambda e: self.change_zoom(1.14 if e.delta > 0 else 1/1.14))
        self.canvas.bind("<Button-4>", lambda _: self.change_zoom(1.14))
        self.canvas.bind("<Button-5>", lambda _: self.change_zoom(1/1.14))
        for key, da, de in (("Left", -.12, 0), ("Right", .12, 0),
                            ("Up", 0, -.12), ("Down", 0, .12)):
            self.canvas.bind(f"<{key}>", lambda _, a=da, e=de: self.rotate(a, e))
        footer = ttk.Frame(outer)
        footer.pack(fill="x", pady=(5, 0))
        ttk.Button(footer, text="Reset view", command=self.reset).pack(side="right")
        ttk.Label(footer, text="Drag to rotate · scroll to zoom").pack(side="left")
        ttk.Label(outer, text="Gray: lattice · cyan: predicted but unmatched · orange: matched").pack(anchor="w")
        if len(self.scene.hkls) > MAX_BACKGROUND:
            ttk.Label(outer, text="Gray context is sampled; highlighted sites are not.").pack(anchor="w")
        self.show_frame(index)

    def alive(self):
        return bool(self.window.winfo_exists())

    def on_select(self, _):
        selection = self.frames.curselection()
        if selection and selection[0] != self.index:
            self.select_frame(selection[0])

    def show_frame(self, index):
        if index == self.index:
            return
        self.index = index
        self.unmatched, self.matched = self.scene.frame_sites(index)
        report = self.scene.result["frames"][index]
        self.frames.selection_clear(0, "end")
        self.frames.selection_set(index)
        self.frames.activate(index)
        self.frames.see(index)
        split = "held out" if report.get("holdout") else "fitting"
        self.info.configure(text=f"Frame {index+1} ({split}): {report['matched']} matched"
                                 f" · {report['predicted']} predicted · {report['observed']} detected")
        self.draw()

    def press(self, event):
        self.canvas.focus_set()
        self.drag_origin = event.x, event.y

    def drag(self, event):
        if self.drag_origin is not None:
            x, y = self.drag_origin
            self.drag_origin = event.x, event.y
            self.rotate((event.x-x)*.009, (event.y-y)*.009)

    def rotate(self, da, de):
        self.azimuth = (self.azimuth + da) % (2*np.pi)
        self.elevation = float(np.clip(self.elevation+de, -np.pi/2, np.pi/2))
        self.draw()

    def change_zoom(self, factor):
        self.zoom = float(np.clip(self.zoom*factor, .5, 6.))
        self.draw()

    def reset(self):
        self.azimuth, self.elevation, self.zoom = .60, .42, 1.
        self.draw()

    def draw(self):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.index is None or min(w, h) < 10:
            return
        image = Image.new("RGB", (w, h), "#111922")
        draw = ImageDraw.Draw(image)
        scale = .43 * min(w, h) * self.zoom / self.scene.radius
        # Paint matches last so they stay visible against a dense lattice.
        for points, color, size in zip((self.scene.background, self.unmatched, self.matched),
                                       COLORS, (1, 2, 4)):
            uv = view_coordinates(points, self.azimuth, self.elevation)[:, :2]
            uv = uv * [scale, -scale] + [w/2, h/2]
            for x, y in uv:
                if -size <= x <= w+size and -size <= y <= h+size:
                    draw.ellipse((x-size, y-size, x+size, y+size), fill=color)
        # XYZ orientation indicator is in the crystal reference frame.
        axes = view_coordinates(np.eye(3), self.azimuth, self.elevation)
        for label, (u, v, _) in zip("xyz", axes):
            x, y = 41+24*u, h-42-24*v
            draw.line((41, h-42, x, y), fill="#a5b5c5", width=1)
            draw.text((x+3, y-7), label, fill="#edf2f7")
        self.photo = ImageTk.PhotoImage(image, master=self.window)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)
