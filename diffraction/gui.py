"""Local desktop entry point for calibrated electron-diffraction indexing."""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path
from queue import Empty
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np
from PIL import Image, ImageTk

from diffraction.desktop_io import open_scan, run_index
from diffraction.lattice_view import LatticeWindow
from diffraction.zone_index import METHODS

TITLE = "Diffraction Indexer"
METADATA_KEYS = ("step_deg", "angles_deg", "rotations", "estimate_step")


def as_json(result):
    return json.dumps(result, indent=2, allow_nan=False,
                      default=lambda x: x.tolist() if isinstance(x, np.ndarray) else x.item())


def run_worker(request, events):
    """Keep Tk in the parent and make cancellation work on Windows as well."""
    try:
        def progress(done, total):
            events.put(("progress", (done, total)))
        result = run_index(request, progress=progress)
        events.put(("result", as_json(result)))
    except Exception as exc:
        events.put(("error", f"{type(exc).__name__}: {exc}"))


def number_list(text, count):
    values = [float(v) for v in text.replace(",", " ").split()]
    if len(values) != count or not all(np.isfinite(values)):
        raise ValueError(f"Expected {count} finite numbers.")
    return values


def save_new(path, text):
    # Confirmed selection may refer to a new path only; never overwrite a run.
    with Path(path).open("x", encoding="utf-8") as handle:
        handle.write(text + "\n")


class IndexerApp:
    fields = (
        ("wavelength", "Electron wavelength (Å)", "0.0251"),
        ("detector_scale", "Detector scale (Å⁻¹/pixel)", ""),
        ("axis", "Tilt axis x, y, z", ""),
        ("center", "Beam center x, y (pixels)", ""),
        ("resolution", "Minimum d-spacing (Å)", ""),
        ("shell", "Ewald shell (Å⁻¹)", ""),
        ("slope", "Shell slope", "0"),
        ("holdout_every", "Hold out every Nth frame", "5"),
    )
    tilt_modes = ("Fixed step (°/frame)", "Estimate step (min, max)", "Angles from JSON", "Rotations from JSON")

    def __init__(self, root):
        self.root = root
        self.ctx = mp.get_context("spawn")
        self.job = self.events = self.result = self.raw_json = self.scan = self.photo = None
        self.lattice_window = None
        self.dead_polls = 0
        self.metadata = {}
        self.source = tk.StringVar()
        self.source_label = tk.StringVar(value="Choose a calibrated tilt series.")
        self.status = tk.StringVar(value="Ready")
        self.meta_label = tk.StringVar(value="No metadata file loaded")
        self.mode = tk.StringVar(value=self.tilt_modes[0])
        self.tilt = tk.StringVar()
        self.method = tk.StringVar(value="precision-fft")
        self.flip = tk.BooleanVar()
        self.frame = tk.IntVar(value=1)
        self.overlay = tk.BooleanVar(value=True)
        self.summary = tk.StringVar(value="Run indexing to see the unit cell and held-out fit.")
        self.vars = {key: tk.StringVar(value=value) for key, _, value in self.fields}
        self.root.title(TITLE)
        self.root.geometry("1080x735")
        self.root.minsize(890, 650)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.layout()

    def layout(self):
        outer = ttk.Frame(self.root, padding=16)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text=TITLE, font=("TkDefaultFont", 20, "bold")).pack(anchor="w")
        ttk.Label(outer, text="Calibrated single-crystal electron-diffraction tilt series").pack(anchor="w", pady=(1, 12))
        panel = ttk.Panedwindow(outer, orient="horizontal")
        panel.pack(fill="both", expand=True)
        left = ttk.Frame(panel, padding=(0, 0, 12, 0))
        right = ttk.Frame(panel)
        panel.add(left, weight=0)
        panel.add(right, weight=1)
        left.columnconfigure(1, weight=1)
        ttk.Label(left, text="Input and calibration", font=("TkDefaultFont", 12, "bold")).grid(row=0, columnspan=2, sticky="w")
        path_row = ttk.Frame(left)
        path_row.grid(row=1, columnspan=2, sticky="ew", pady=(6, 2))
        ttk.Entry(path_row, textvariable=self.source, width=29).pack(side="left", fill="x", expand=True)
        ttk.Button(path_row, text="File…", command=self.choose_file).pack(side="left", padx=(4, 0))
        ttk.Button(path_row, text="Folder…", command=self.choose_folder).pack(side="left", padx=(4, 0))
        ttk.Label(left, textvariable=self.source_label, wraplength=355).grid(row=2, columnspan=2, sticky="w")
        meta_row = ttk.Frame(left)
        meta_row.grid(row=3, columnspan=2, sticky="ew", pady=(5, 6))
        ttk.Button(meta_row, text="Load metadata…", command=self.load_metadata).pack(side="left")
        ttk.Button(meta_row, text="Save metadata…", command=self.save_metadata).pack(side="left", padx=4)
        ttk.Label(left, textvariable=self.meta_label, wraplength=355).grid(row=4, columnspan=2, sticky="w")
        for row, (key, label, _) in enumerate(self.fields, 5):
            ttk.Label(left, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(left, textvariable=self.vars[key], width=22).grid(row=row, column=1, sticky="ew", padx=(8, 0))
        row = 5 + len(self.fields)
        ttk.Label(left, text="Tilt input").grid(row=row, column=0, sticky="w")
        ttk.Combobox(left, state="readonly", textvariable=self.mode, values=self.tilt_modes, width=20).grid(row=row, column=1, sticky="ew", padx=(8, 0))
        ttk.Label(left, text="Step / range (degrees)").grid(row=row+1, column=0, sticky="w", pady=3)
        ttk.Entry(left, textvariable=self.tilt, width=22).grid(row=row+1, column=1, sticky="ew", padx=(8, 0))
        ttk.Label(left, text="Method").grid(row=row+2, column=0, sticky="w", pady=3)
        ttk.Combobox(left, state="readonly", textvariable=self.method, values=METHODS, width=20).grid(row=row+2, column=1, sticky="ew", padx=(8, 0))
        ttk.Checkbutton(left, text="Flip image vertically (only if calibration requires it)", variable=self.flip, command=self.reload_scan).grid(row=row+3, columnspan=2, sticky="w", pady=(3, 5))
        actions = ttk.Frame(left)
        actions.grid(row=row+4, columnspan=2, sticky="w", pady=(5, 6))
        self.start_button = ttk.Button(actions, text="Run indexing", command=self.start)
        self.start_button.pack(side="left")
        self.cancel_button = ttk.Button(actions, text="Cancel", command=self.cancel, state="disabled")
        self.cancel_button.pack(side="left", padx=5)
        self.save_button = ttk.Button(actions, text="Export result…", command=self.export_result, state="disabled")
        self.save_button.pack(side="left")
        self.progress = ttk.Progressbar(left, orient="horizontal", mode="determinate")
        self.progress.grid(row=row+5, columnspan=2, sticky="ew", pady=(4, 1))
        ttk.Label(left, textvariable=self.status, wraplength=370).grid(row=row+6, columnspan=2, sticky="w")
        ttk.Label(right, textvariable=self.summary, justify="left", wraplength=590).pack(anchor="w")
        self.canvas = tk.Canvas(right, bg="#111922", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, pady=(8, 4))
        self.canvas.bind("<Configure>", lambda _: self.preview())
        strip = ttk.Frame(right)
        strip.pack(fill="x")
        ttk.Label(strip, text="Frame").pack(side="left")
        self.spin = ttk.Spinbox(strip, from_=1, to=1, textvariable=self.frame, width=6, command=self.preview)
        self.spin.bind("<Return>", lambda _: self.preview())
        self.spin.pack(side="left", padx=5)
        ttk.Checkbutton(strip, text="Spot overlay", variable=self.overlay, command=self.preview).pack(side="left")
        self.lattice_button = ttk.Button(strip, text="3D lattice…", command=self.open_lattice, state="disabled")
        self.lattice_button.pack(side="left", padx=8)
        self.frame_label = ttk.Label(strip, text="")
        self.frame_label.pack(side="right")

    def choose_file(self):
        if self.job:
            return
        path = filedialog.askopenfilename(filetypes=[("Diffraction stacks", "*.mrc *.mrcs *.npz *.tif *.tiff"), ("Any file", "*")])
        if path:
            self.source.set(path)
            self.reload_scan()

    def choose_folder(self):
        if self.job:
            return
        path = filedialog.askdirectory()
        if path:
            self.source.set(path)
            self.reload_scan()

    def reload_scan(self):
        if not self.source.get() or self.job:
            return
        self.clear_lattice()
        self.result = self.raw_json = None
        self.save_button.configure(state="disabled")
        self.summary.set("Run indexing to see the unit cell and held-out fit.")
        try:
            if self.scan is not None:
                self.scan.close()
                self.scan = None
            self.scan = open_scan(Path(self.source.get()).expanduser(), flip_y=self.flip.get())
            self.frame.set(1)
            self.spin.configure(to=len(self.scan))
            self.source_label.set(f"{len(self.scan)} frames · {self.scan.size} × {self.scan.size} px")
            self.preview()
        except (ValueError, OSError) as exc:
            self.scan = None
            self.source_label.set(str(exc))
            self.preview()

    def load_metadata(self):
        if self.job:
            return
        path = filedialog.askopenfilename(filetypes=[("Calibration JSON", "*.json")])
        if not path:
            return
        try:
            meta = json.loads(Path(path).read_text(encoding="utf-8-sig"))
            if not isinstance(meta, dict):
                raise ValueError("Metadata must be a JSON object.")
            present = [k for k in METADATA_KEYS if meta.get(k) is not None]
            if len(present) > 1:
                raise ValueError("Metadata must specify only one tilt input.")
            for key, var in self.vars.items():
                if key in meta:
                    v = meta[key]
                    if isinstance(v, list):
                        v = ", ".join(map(str, v))
                    var.set("" if v is None else v)
                elif key == "center":
                    var.set("")
            if present:
                key = present[0]
                self.mode.set(self.tilt_modes[("step_deg", "estimate_step", "angles_deg", "rotations").index(key)])
                if key == "step_deg":
                    self.tilt.set(meta[key])
                elif key == "estimate_step":
                    self.tilt.set(", ".join(map(str, meta[key])))
                else:
                    self.tilt.set("")
            self.metadata = meta
            self.flip.set(bool(meta.get("flip_y", False)))
            self.method.set(meta.get("method", "precision-fft"))
            self.meta_label.set(Path(path).name)
            self.reload_scan()
        except (TypeError, ValueError, OSError) as exc:
            messagebox.showerror("Could not load calibration", str(exc))

    def settings(self, include_source=True):
        if include_source and not self.source.get().strip():
            raise ValueError("Choose an image stack or folder.")
        m = {key: float(self.vars[key].get()) for key in ("wavelength", "detector_scale", "resolution", "shell", "slope")}
        if not all(np.isfinite(v) for v in m.values()) or min(m[k] for k in ("wavelength", "detector_scale", "resolution", "shell")) <= 0 or m["slope"] < 0:
            raise ValueError("Calibration values must be finite and positive; slope can be zero.")
        m["holdout_every"] = int(self.vars["holdout_every"].get())
        if m["holdout_every"] == 1 or m["holdout_every"] < 0:
            raise ValueError("Holdout must be zero (off) or at least 2.")
        mode = self.tilt_modes.index(self.mode.get())
        axis = self.vars["axis"].get().strip()
        m["axis"] = number_list(axis, 3) if axis else ([0., 1., 0.] if mode == 3 else None)
        if m["axis"] is None or sum(v*v for v in m["axis"]) == 0:
            raise ValueError("Enter the calibrated tilt axis (three numbers).")
        c = self.vars["center"].get().strip()
        m["center"] = number_list(c, 2) if c else None
        m.update(flip_y=self.flip.get(), method=self.method.get())
        if m["method"] not in METHODS:
            raise ValueError("Select one of the available indexing methods.")
        if include_source:
            m["input"] = str(Path(self.source.get()).expanduser().resolve())
        key = ("step_deg", "estimate_step", "angles_deg", "rotations")[mode]
        if mode < 2:
            text = self.tilt.get()
            m[key] = number_list(text, 1)[0] if mode == 0 else number_list(text, 2)
        elif isinstance(self.metadata.get(key), list):
            m[key] = self.metadata[key]
        else:
            raise ValueError(f"Load a metadata JSON with a {key} array.")
        return m

    def save_metadata(self):
        try:
            m = self.settings(include_source=False)
            path = filedialog.asksaveasfilename(defaultextension=".json", initialfile="metadata.json")
            if path:
                save_new(path, as_json(m))
        except (TypeError, ValueError, OSError) as exc:
            messagebox.showerror("Metadata not saved", str(exc))

    def start(self):
        if self.job:
            return
        try:
            request = self.settings()
            self.reload_scan()
            if self.scan is None:
                raise ValueError(self.source_label.get())
            self.events = self.ctx.Queue()
            self.job = self.ctx.Process(target=run_worker, args=(request, self.events), daemon=True)
            self.job.start()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            self.job = None
            if self.events is not None:
                self.events.close()
                self.events = None
            messagebox.showerror("Cannot start indexing", str(exc))
            return
        self.dead_polls = 0
        self.start_button.configure(state="disabled")
        self.cancel_button.configure(state="normal")
        self.progress.configure(value=0, maximum=max(1,len(self.scan)), mode="determinate")
        self.status.set("Detecting spots…")
        self.root.after(70, self.poll)

    def poll(self):
        if self.job is None:
            return
        try:
            while True:
                event, payload = self.events.get_nowait()
                if event == "progress":
                    done, total = payload
                    self.progress.configure(value=done)
                    self.status.set(f"Detecting spots: {done}/{total}")
                    if done == total:
                        self.status.set("Indexing and refining cell…")
                        self.progress.configure(mode="indeterminate")
                        self.progress.start(12)
                elif event == "result":
                    self.raw_json = payload
                    self.result = json.loads(payload)
                    self.finish()
                    self.status.set("Indexing complete")
                    self.show_result()
                    return
                elif event == "error":
                    self.finish()
                    self.status.set("Indexing failed")
                    messagebox.showerror("Indexing failed", payload)
                    return
        except Empty:
            pass
        if not self.job.is_alive():
            self.dead_polls += 1
            if self.dead_polls >= 5:
                code = self.job.exitcode
                self.finish()
                self.status.set(f"Worker exited without a result (code {code}).")
                return
        self.root.after(70, self.poll)

    def finish(self, terminate=False):
        if self.job:
            if terminate and self.job.is_alive():
                self.job.terminate()
            self.job.join(timeout=.4)
            if self.job.is_alive() and terminate:
                self.job.kill()
                self.job.join(timeout=.4)
            if not self.job.is_alive():
                self.job.close()
            self.job = None
        if self.events is not None:
            self.events.close()
            self.events = None
        self.progress.stop()
        self.progress.configure(mode="determinate", value=0)
        self.start_button.configure(state="normal")
        self.cancel_button.configure(state="disabled")

    def cancel(self):
        self.finish(terminate=True)
        self.status.set("Cancelled")

    def close(self):
        self.finish(terminate=True)
        if self.scan is not None:
            self.scan.close()
            self.scan = None
        self.root.destroy()

    def show_result(self):
        r = self.result
        a = r["cell"]
        head = (f"a  {a['a']:.4f} Å    b  {a['b']:.4f} Å    c  {a['c']:.4f} Å\n"
                f"α  {a['alpha']:.3f}°    β  {a['beta']:.3f}°    γ  {a['gamma']:.3f}°")
        lines = [head, "Ambiguous candidate: verify before accepting." if r["ambiguous"] else "No ambiguity flagged by the indexer."]
        for key, label in (("fit", "Fitting"), ("holdout", "Held out")):
            s = r.get(key)
            if s:
                lines.append(f"{label}: F1 {s['pair_score']:.3f} · {s['matched']}/{s['observed']} detected spots matched"
                             + (f" · RMS {s['rmse_px']:.2f} px" if s.get("rmse_px") is not None else ""))
        self.summary.set("\n".join(lines))
        if r.get("holdout_indices"):
            self.frame.set(int(r["holdout_indices"][0])+1)
        self.save_button.configure(state="normal")
        self.lattice_button.configure(state="normal")
        self.preview()

    def export_result(self):
        if not self.raw_json:
            return
        path = filedialog.asksaveasfilename(defaultextension=".json", initialfile="indexed-cell.json")
        if path:
            try:
                save_new(path, self.raw_json)
                self.status.set(f"Saved {Path(path).name}")
            except OSError as exc:
                messagebox.showerror("Result not saved", str(exc))

    def clear_lattice(self):
        if self.lattice_window and self.lattice_window.alive():
            self.lattice_window.window.destroy()
        self.lattice_window = None
        self.lattice_button.configure(state="disabled")

    def current_frame(self):
        try:
            index = self.frame.get() - 1
        except tk.TclError:
            index = 0
        return min(max(index, 0), len(self.scan)-1)

    def select_frame(self, index):
        self.frame.set(index+1)
        self.preview()

    def open_lattice(self):
        if not self.result:
            return
        if self.lattice_window and self.lattice_window.alive():
            self.lattice_window.window.deiconify()
            self.lattice_window.window.lift()
            return
        self.lattice_window = LatticeWindow(self.root, self.result, self.current_frame(), self.select_frame)

    def preview(self):
        canvas = self.canvas
        canvas.delete("all")
        if self.scan is None:
            canvas.create_text(canvas.winfo_width()//2, canvas.winfo_height()//2, fill="#d5dde6",
                               text="Select a tilt series to preview its frames.")
            return
        try:
            i = self.current_frame()
            if self.lattice_window and self.lattice_window.alive():
                self.lattice_window.show_frame(i)
            frame = np.asarray(self.scan[i])
            stride = max(1, int(np.ceil(max(frame.shape)/768)))
            small = frame[::stride, ::stride].astype(float)
            finite = small[np.isfinite(small)]
            lo, hi = np.percentile(finite, [5,99.8]) if len(finite) else (0.,1.)
            tone = np.nan_to_num((small-lo)/max(1e-12, hi-lo)).clip(0,1)
            size = max(10, min(canvas.winfo_width()-8, canvas.winfo_height()-8, 700))
            im = Image.fromarray((tone*255).astype(np.uint8)).resize((size,size), Image.Resampling.BILINEAR)
            self.photo = ImageTk.PhotoImage(im, master=self.root)
            x0=(canvas.winfo_width()-size)/2
            y0=(canvas.winfo_height()-size)/2
            canvas.create_image(x0,y0,anchor="nw",image=self.photo)
            r = self.result["frames"][i] if self.result else None
            suffix = " · held out" if r and r.get("holdout") else ""
            self.frame_label.configure(text=f"{i+1}/{len(self.scan)}{suffix}")
            if r and self.overlay.get():
                def pts(values, color, radius, cross=False):
                    for x,y in values:
                        x, y = x0+size*x/frame.shape[1], y0+size*y/frame.shape[0]
                        if cross:
                            canvas.create_line(x-radius,y,x+radius,y,fill=color)
                            canvas.create_line(x,y-radius,x,y+radius,fill=color)
                        else:
                            canvas.create_oval(x-radius,y-radius,x+radius,y+radius,outline=color)
                pts(r.get("detected_peaks", []), "#55e5f5", 3)
                pts(r.get("projected", []), "#ffbb64", 4, True)
                canvas.create_text(x0+6,y0+7,anchor="nw",fill="#e1e9ee",
                                   text="Cyan: detected · orange: matched projection")
        except (OSError, ValueError, IndexError, tk.TclError):
            canvas.create_text(15,15,anchor="nw",fill="#d5dde6",text="Frame preview unavailable.")

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", help="Check imports and open/close a Tk window.")
    args = parser.parse_args(argv)
    mp.freeze_support()
    root = tk.Tk()
    app = IndexerApp(root)
    if args.self_test:
        root.update_idletasks()
        app.close()
        print("Desktop window smoke test passed.")
    else:
        root.mainloop()


if __name__ == "__main__":
    main()
