# Ewald-aware zone indexing

Run from the repository root. No checkpoint is required. Input is a detector image directory (numerical NPY or TIFF recommended) or an NPZ with an `images` array of shape `[N,H,W]` or `[N,1,H,W]`. Directory images are sorted naturally and same-stem raw images take precedence over previews. Keep the frames in acquisition order, with no gaps for constant-step modes.

## Reproducible validation scan
```bash
./run.sh --gpus none simulate --config configs/zone_index_validation.json --output results/index-demo-scan
./run.sh --gpus none zone-index --input results/index-demo-scan \
  --output results/index-demo-fit.json --image-size 512 --focal-px 11000 \
  --wavelength 0.0251 --resolution 1.6 --shell 0.018 \
  --axis 0 1 0 --step-deg 2 --holdout-every 5
```

The much denser default `configs/rotation_experiment.json` is a stress case,
not a demonstrated indexing success: in the initial check the solver did not
recover its long axis. Many spots overlap and become one detected peak. This
case needs a more capable crowded-spot detector and stronger layer evidence.

For a scan with unknown angles and constant sampling, replace `--step-deg 2` with e.g. `--estimate-step 1 3`, a plausible **signed** interval in degrees/frame. Candidate steps are ranked by training-view indexing agreement; the top hypotheses refine the step and lattice jointly. This is slower than a supplied step. A flat or ambiguous result is not proof of a cell. In known-step mode the first image defines zero tilt, so world axes need not coincide with the simulator's crystallographic axes. Irregular scans can use a list of calibrated angles with `--angles-json`. Unordered images need orientations from an external estimator: `--rotations-json` accepts a list of fixed crystal-to-lab matrices or one matching image-folder sequence from PoseDiffusion. The indexer does not estimate unconstrained per-image orientations.

## Geometry and layer handling

- Uses the configured simulator's default geometry: a pinhole at the Ewald center, at distance `1/wavelength`, whose sphere passes through `000` by construction. The direct beam is masked in peak detection, not required as an observed reflection. Custom camera distance, detector distortion, absorption, and nonzero excitation reference radius are not modeled.
- Lifts detector centroids to the nominal Ewald surface and tolerates a finite shell thickness. For candidate near-zone normals it tests a layer anchored at `000` and parallel offset layers. A spot seeds a period only if its layer fits a coherent integer 2D grid. Layers can have distinct in-plane phase. Ambiguous/outlier spots may still get indexed by the final 3D solve.
- Combines periods across aligned frames, then fits and scores one reciprocal basis using the simulator forward projection, Ewald visibility and one-to-one peak matches. Unexplained measured spots **and** unsupported predicted spots lower the candidate score. This assumes one crystal and approximately complete reflections in the modeled resolution range; heavily extinct reflections, blended peaks, low angular coverage or noisy experimental images can make the answer uncertain.
- No cell, spot list, Miller indices, simulator extrinsics, HKL CSV or synthetic layer labels are read. Required instrument/acquisition inputs are wavelength, focal length, nominal resolution, shell model, detector center (defaults to midpoint) and scan axis. Absolute units depend on that calibration.
- JSON includes the reciprocal basis (rows, inverse Å without 2π), direct basis (rows, Å), cell lengths and conventional angles, layer membership, pixel matches and unassigned spots, and competing basis flags. Axes can be reordered, reversed or replaced by equivalent integer combinations. The returned short representative is **not** a Niggli reduction or a space-group assignment.
- `--holdout-every 5` excludes every fifth view from layer extraction, basis selection and step estimation. The output scores these frames after fitting, with no held-out tuning. Peak recall and precision measure detector reprojection, not structure solution quality.

Tuning: first inspect the detected spot count versus visible peaks. Increase `--peak-spacing` for broad clipped disks, and use `--beamstop-px` to mask the direct beam. `--layer-tol` is the nominal reciprocal-plane-distance cutoff and `--grid-tol` the integer-grid residual tolerance, both inverse Å. If a family has no trustworthy rank-two grid, it is not used to initialize the basis.

```bash
./run.sh --gpus none test -p test_zone_index.py
```

## Precision-weighted RANSAC and synthetic benchmark

The default `zone-index` launcher uses `--method precision-fft`: it proposes repeat offsets from the autocorrelation of detected diffraction spots, checks them inside Ewald layers, and uses them in RANSAC. Precision-weighted F0.5 proposal scoring penalizes overly dense predicted spots. Final one-to-one reprojection scoring is still balanced at a 3 px gate. This is a calibrated diffraction image indexer, not a simulator-independent structure solver.

- `--method precision-layer`: precision-weighted scoring of 2D layer candidates only.
- `--method precision-global`: also incorporates predicted density when shortlisting 3D hypotheses.
- `--method precision-fft`: also adds 2D spot autocorrelation proposals. The FFT computes the autocorrelation; it does not filter the image or synthesize new observations.

See [synthetic benchmark and reproduction commands](../benchmarks/zone_index/README.md).

For a local window and native installers, see the [standalone desktop application](DESKTOP.md).
