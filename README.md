# Geometric Diffraction Analysis

Recover candidate unit cells from calibrated single-crystal electron-diffraction tilt series. Run the indexer in a standalone desktop window or from the command line.

## Install the desktop app

Download or clone this branch and extract the source if needed. No Docker or GPU is required. The installer uses a dedicated Python environment and needs internet access to download dependencies.

| Platform | Install |
|---|---|
| Ubuntu | Run `bash install/install-ubuntu.sh` from the source directory. |
| Windows 10/11 | Double-click [`install/install-windows.cmd`](install/install-windows.cmd) in the extracted source directory. |

Open **Geometric Diffraction** from your application menu. Select a raw MRC, TIFF, or NPZ stack, or an ordered image folder, and load or enter the scan calibration. The app displays the candidate cell, ambiguity status, and held-out spot overlays and a rotatable 3D reciprocal lattice with per-frame match highlights, and exports a JSON report. Scan data stays on your computer.

The Ubuntu 24.04 installer and desktop workflow were tested end to end. The Windows installer is included but has not been tested on Windows. See the [desktop guide](docs/DESKTOP.md) for metadata fields, or try the [DUT‑226 Zenodo walkthrough](examples/dut226/README.md) with a real tilt series.

## CLI and benchmarks

- [Command-line indexing and calibration](docs/ZONE_INDEX.md)
- [Synthetic benchmark and reproducible evaluation](benchmarks/zone_index/README.md)
- [Simulator, preprocessing, and training workflows](docs/README.md)

A recovered unit cell is not an atomic structure solution. Check the held-out fit and review ambiguity warnings, especially on unfamiliar scans.
