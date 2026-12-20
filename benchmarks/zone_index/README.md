# Synthetic tilt-series evaluation

100 fixed random unit cells, each measured at five image perturbation levels, with the same seeds and 12 held-out views. The truth is used only for evaluation. A recovery requires each direct-space vector tip to be within 2% after equivalent unimodular reindexing, without an extra rotation or rescaling. Ambiguity is a separate solver flag, not the recovery criterion.

| Level | Gaussian jitter per axis | Real peaks removed | False peaks added (% of original count) |
|---|---:|---:|---:|
| Clean | 0 px | 0% | 0% |
| Light | 0.75 px | 10% | 10% |
| Moderate | 1.5 px | 20% | 25% |
| Heavy | 3 px | 35% | 40% |
| Severe | 5 px | 50% | 60% |

| Recovered out of 100 | Clean | Light | Moderate | Heavy | Severe |
|---|---:|---:|---:|---:|---:|
| Original | 99 | 69 | 4 | 0 | 0 |
| Wider gate only | — | — | 5 | — | — |
| RANSAC | 97 | — | 75 | — | — |
| RANSAC + autocorrelation | 98 | — | 83 | — | — |
| Precision-weighted 2D | 100 | 100 | 94 | 4 | 0 |
| Precision-weighted 2D + 3D | 100 | 100 | 95 | 4 | 0 |
| Precision-weighted 2D + 3D + autocorrelation | 100 | 99 | 99 | 9 | 0 |

An em dash means not run. The best moderate arm still flagged every noisy solution as ambiguous; it returned no solution in 36 heavy and 75 severe cases. The CSVs also show the old one-corruption-at-a-time ablations. These are rendered synthetic detector images with perturbed peaks, not raw detector noise or evidence of equivalent performance on real crystals.

- [Aggregate metrics](reference/diffraction-all-synthetic-summary.csv), [2,800 individual trials](reference/diffraction-all-synthetic-trials.csv), and [fixed cell parameters](reference/diffraction-synthetic-cell-parameters.csv).
- The frozen inputs are `frozen_cells.json` and [scan parameters](reference/parameters.json). The archived CSV includes earlier RANSAC, autocorrelation, gate-only and isolated-noise evaluations, whose results are preserved rather than recomputed by the new runner.

## Reproduce

From the repository root, smoke-test all three precision-weighted variants on the first cell, then use a **new output directory** for the full rerun:

```bash
./run.sh --gpus none python -m benchmarks.zone_index.compare \
  --cells 1 --output results/zone-index-smoke
./run.sh --gpus none python -m benchmarks.zone_index.compare \
  --cells 100 --output results/zone-index-synthetic
```

The runner writes one JSON per trial plus aggregate summaries, and can resume the same run from the same directory.

The original baseline runner is preserved in [commit 5a882f4](https://github.com/EvgenyGorelik/geometric-diffraction-analysis/tree/5a882f48391f43f478f0cca527ab8960788f0ada/benchmarks/zone_index). The current branch reruns the three precision-weighted arms; the archived earlier results remain in the comparison.

Use the same detector calibration for reproduction. See [indexer documentation](../../docs/ZONE_INDEX.md) for running on a separate calibrated image sequence.
