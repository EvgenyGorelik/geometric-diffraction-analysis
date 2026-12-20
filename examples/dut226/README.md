# Real-data demo: DUT-226 from Zenodo

Reconstruct a unit cell from a single public 130-frame electron-diffraction tilt series. The demo uses **DUT‑226**, deposited by Tatiana Gorelik at [Zenodo, DOI 10.5281/zenodo.21487333](https://zenodo.org/records/21487333). It uses the original detector stack, not a rendered or normalized preview.

## 1. Download the detector stack

From the checkout or extracted source archive:

```bash
python3 examples/dut226/download.py
```

On Windows use `py -3 examples/dut226/download.py` (or `python examples/dut226/download.py` if that is how you launch Python). The helper requires only the Python standard library. It requests just the MRC member of the ZIP, around **200 MB transferred**, and verifies its SHA‑256 before writing `data/demo-dut226/DUT-226.mrc` (**546 MB** on disk). Re-running the helper verifies and reuses an existing file.

If your network does not support partial downloads, download **DUT-226.zip** (529 MB) from the [Zenodo record](https://zenodo.org/records/21487333) and pass it to the same helper:

```bash
python3 examples/dut226/download.py --archive /path/to/DUT-226.zip
```

You can also extract just the top-level `DUT-226.mrc` in your archive manager.

## 2. Open it in Geometric Diffraction

1. [Install the desktop app](../../docs/DESKTOP.md), then start **Geometric Diffraction**.
2. Select **File…** and open `data/demo-dut226/DUT-226.mrc`. The app should show **130 frames, 1024 × 1024 px**.
3. Select **Load metadata…** and open [`calibration.json`](calibration.json) from this folder. This preset contains the wavelength, detector scale, signed nominal tilt, vertical-flip convention, and a fixed beam center derived from the scan. Use it only with this data.
4. Click **Run indexing**. Leave the method on **precision-fft** and holdout on **5**. Twenty-six views are withheld from fitting. On completion, review the held-out overlays and select **Export result…** to save JSON.

## 3. Interpret the result

The tested desktop run recovered edge lengths **18.951, 18.944, and 3.781 Å**, with angles **87.421°, 87.201°, and 117.372°**, in the app’s basis order. The deposited Olex CIF gives **3.782, 18.927, and 18.950 Å** with angles **117.42°, 92.75°, and 92.68°** in its own axis order. Equivalent cells can reorder or reverse axes. Here, reversing the app’s c axis changes α and β to their supplementary angles while preserving the lattice. Compare equivalent bases, not column positions.

Expect about **250/529 held-out observed spots matched**, **1.21 px RMS on matched spots**, and an **ambiguity flag**. The cell is close to the deposited reference even though many spots are unmatched. This result uses the desktop’s default detector and a fixed beam center, not the research benchmark’s stronger detector and per-frame center estimates. Neither workflow uses the reference cell to fit the result.

To inspect the matches in reciprocal space, click **3D lattice…** after indexing. Select a frame, then drag to rotate. Orange points are the same matches shown in the 2D preview.
