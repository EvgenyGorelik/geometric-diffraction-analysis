# Diffraction Indexer desktop app

Run the calibrated zone indexer in a local Tk window. No Docker, browser, GPU, account, or live service is required after installation. Keep the two installer scripts next to the source tree (a checked-out branch or extracted source archive); they create a dedicated Python environment and a per-user launcher. The first install downloads Python packages. No scan is uploaded.

## Install

**Ubuntu** (tested on Ubuntu 24.04; run as your usual user):
```bash
bash install/install-ubuntu.sh
```
The installer uses the system Python and can install Ubuntu's Tk and venv support using apt if missing. Find **Geometric Diffraction** in the application menu or launch from the terminal as described by the installer.

**Windows 10/11:** Extract the ZIP, then double-click `install/install-windows.cmd`. Alternatively, run this in PowerShell from the extracted source directory:
```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\install\install-windows.ps1
```
This sets execution policy for the command only. The installer uses a compatible installed CPython with Tk, or Windows Package Manager to install Python for the current user. After install, open **Geometric Diffraction** from Start. On a managed computer use your approved Python installation if package-manager access is disabled.

Source environments with the dependencies installed can also start the application directly:
```bash
python -m diffraction.gui
```

## Run a scan

1. Open a tilt-series folder (TIFF/PNG/NPY), a TIFF stack, an NPZ with an `images` array, or an MRC stack. Keep the images in acquisition order. MRC frames are accessed on demand, not copied into a single float array.
2. Enter the calibration or load a JSON file. Required: electron wavelength in Å, reciprocal sampling in Å⁻¹/pixel, minimum d-spacing and Ewald shell tolerance, plus the tilt model. If the calibration gives an effective focal length in pixels, compute detector scale as `1 / (wavelength × focal_px)`. Specify the beam center in input pixels, or leave it blank to use the midpoint. The desktop app does **not** estimate the beam center or automatically import vendor calibration. Only flip the frames if your calibration uses flipped pixel coordinates.
3. Choose fixed tilt step, estimate a step within a signed range, or load per-frame angles or rotation matrices. Use a single crystal and hold out every fifth view for a quick reprojection check.
4. Run indexing. The background job can be cancelled. Review the cell, ambiguity status, and held-out F1. The frame preview overlays observed spots in cyan and matched predictions in orange.
5. Click **3D lattice…** and select a frame in the list. The image preview follows the selection. Drag the scatter plot to rotate, scroll to zoom, or use **Reset view**. In the 3D view, orange marks the exact reciprocal-lattice sites matched to detected spots in this frame, cyan marks predicted sites that did not match, and gray gives the reconstructed lattice context (sampled for dense cells). The points are in a fixed crystal frame, in Å⁻¹. They are reciprocal-lattice sites, not atom positions.
6. Export the full result as JSON. Exports never overwrite existing files.

`configs/zone_index_gui_example.json` is a calibration **only for** the synthetic validation scan in `configs/zone_index_validation.json`. To generate that demo using the existing developer launcher:

```bash
./run.sh --gpus none simulate --config configs/zone_index_validation.json --output results/index-demo-scan
```

Then open `results/index-demo-scan` in the desktop app and load the example JSON. Metadata keys: `wavelength`, `detector_scale`, `resolution`, `shell`, optional `slope`, `center` (x, y), `flip_y`, `method`, `holdout_every`, and exactly one of `step_deg`, `estimate_step` ([lower, upper]), `angles_deg` (one value per frame), or `rotations` (one 3×3 crystal-to-lab matrix per frame). Supply `axis` (x, y, z) for the angle/step modes. Scans with a blank center use detector midpoint, not a beam-center fit.

This is a candidate **unit cell**, not an atomic structure. Raw real scans can need better peak detection, per-frame beam-center correction, or independent calibration; a high spot score is not proof of a correct cell. See [the indexer guide](ZONE_INDEX.md).

For a real scan with a ready-made calibration file, follow the [DUT‑226 Zenodo demo](../examples/dut226/README.md).
