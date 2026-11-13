# Synthetic-to-real electron diffraction

`./run.sh diffusion all` downloads the six configured Zenodo records, extracts
usable original detector frames, generates varied experiments with the current rotation
simulator, trains a real-image diffusion prior from scratch, and translates the
synthetic frames. All settings are in `configs/diffraction_diffusion.json`.
This is separate from the existing classification and segmentation workflows.

## Run

Rebuild the Docker image once to add MRC, TIFF and 7z readers:

```bash
./run.sh build
./run.sh diffusion all
```

The default run downloads about 8.65 GB of compressed/raw source data; extraction
requires additional disk space. All six records and every original file are
retained, together with Zenodo metadata, authorship, DOI and license information
in `raw/<record>/record.json`. Cite the original records when publishing data or
results. Downloads use the record API, verify published checksums and byte sizes,
and resume `.part` files when the server supports ranges. Existing files are
verified again. A corrupt completed file causes an error rather than replacement.
ZIP and 7z contents are checked before extraction and extracted atomically.
Unavailable records cause a nonzero exit with a per-record report; they are never
silently replaced with generated data.

Run individual stages or resume a training job:

```bash
./run.sh diffusion download
./run.sh diffusion download --no-extract
./run.sh diffusion prepare-real
./run.sh diffusion simulate
./run.sh diffusion train
./run.sh diffusion train --resume
./run.sh diffusion translate
# A rerun of all stages can reuse verified downloads and completed simulations.
./run.sh diffusion all --resume
```

Training now defaults to **500 epochs**, effective batch size **256** (previously
16), and GPU microbatches of **64**. Sample-weighted gradient accumulation updates
AdamW and EMA once per effective batch, so reducing the microbatch size changes
memory use without reducing the requested optimizer batch. Every training frame
is visited per epoch; a short final batch is retained. With the current 1,284
training frames, an epoch has six optimizer updates. A one-epoch GPU check at
256/64 used about 5,034 MiB of allocated GPU memory.

Validation runs after each epoch on the full held-out set, using batches of 64.
Training stops at the epoch limit or when validation loss fails to improve by
more than **0.0001** for **30 validation checks**, after at least **25 completed
epochs**. This plateau criterion is a practical stopping rule, not proof of
mathematical convergence. Set patience to zero for a fixed number of epochs:

```bash
# Continue the existing model with the new defaults, until a plateau or 500 epochs.
./run.sh --gpus all diffusion train --resume

# Fixed total epoch target, with larger effective batches and the same GPU chunk size.
./run.sh --gpus all diffusion train --resume --epochs 200 \
  --batch-size 512 --microbatch-size 64 --patience 0

# Tune plateau stopping without editing the JSON configuration.
./run.sh --gpus all diffusion train --resume --epochs 1000 \
  --batch-size 256 --microbatch-size 32 --patience 40 --min-delta 0.00005

# Direct training script; use a new output directory for an independent run.
./run.sh --gpus all python -m training.train_diffusion \
  --output data/real_diffraction/checkpoints_epochs --epochs 500

# Legacy optimizer-step limits remain available.
./run.sh --gpus all diffusion train --resume --steps 20000 --patience 0
```

CLI overrides take precedence over `training` in the JSON configuration. Specify
exactly one of `epochs` or `steps`; the other must be null. Passing either CLI
flag clears the other limit automatically. Epoch and step targets are totals
including resumed work. Increase the total target when continuing training.
The learning rate remains 0.0002; changing batch size does not scale it
implicitly. Epoch mode uses `validate_every_epochs`; legacy step mode uses
`validate_every` optimizer updates. If memory is limited, lower `microbatch_size`
first.

The model, EMA, optimizer, completed-epoch count, early-stopping state and Torch
RNG states are saved at validation intervals. `last.pt` resumes the latest model;
`best.pt` remains the lowest validation-loss model, even when an improvement is
smaller than `min_delta`. `summary.json` records the stop reason, steps, completed
epochs and batch sizes. A run stopped by patience will stop again if resumed with
identical stopping settings; change patience or set it to zero to continue.

Old step-only checkpoints are supported: completed epochs are inferred from
saved step count and the old batch size (the initial 2,000-step checkpoint has
24 completed epochs). A partial epoch is reshuffled when resuming. Validation
noise is now seeded per frame, making it comparable across validation batch
sizes. Old best checkpoints are re-scored under this protocol before new losses
are compared, so the recalculated loss may differ from historical log entries.
Resume checks the dataset-manifest hash, network, schedule, seed and preprocessing;
continuation reshuffles the data loader and is not a bit-identical interrupted
batch sequence. Training without `--resume` refuses to overwrite an existing
checkpoint. If changing the sweep or preprocessing settings, use a new workspace.
Incomplete simulation directories must be moved aside before resuming.

`./run.sh --gpus all diffusion train` explicitly enables CUDA;
`./run.sh --gpus none diffusion train` runs on CPU. Auto GPU mode follows the
existing runner's GPU detection. For local Python, install PyTorch and
`requirements/requirements-simulation.txt` plus
`requirements/requirements-diffusion.txt`, then use `./run.sh --local diffusion`.

## Larger model and training for hours

Use `configs/diffraction_diffusion_large.json` for the larger experiment. It
reuses the prepared datasets and keeps its weights under `checkpoints_large/`
and translated images under `translated_large/`, alongside the earlier model.
Start the larger architecture from scratch; the small model's weights cannot
be resumed into a network with different shapes.

```bash
# Start the larger model; datasets from the earlier run are reused.
./run.sh --gpus all diffusion train --config configs/diffraction_diffusion_large.json

# Continue that larger model for another invocation, with the same total step target.
./run.sh --gpus all diffusion train --config configs/diffraction_diffusion_large.json --resume

# Override the wall-time budget without editing JSON.
./run.sh --gpus all diffusion train --config configs/diffraction_diffusion_large.json \
  --resume --max-hours 12

# Translate using the large model's best validation checkpoint.
./run.sh --gpus all diffusion translate --config configs/diffraction_diffusion_large.json
```

For a terminal-independent run with a persistent log:

```bash
nohup ./run.sh --gpus all diffusion train \
  --config configs/diffraction_diffusion_large.json \
  > data/real_diffraction/large-training.log 2>&1 &
# Inspect progress from another terminal:
tail -f data/real_diffraction/large-training.log
```

Add `--resume` to the `nohup` command when continuing an existing large run.
Create/prepare datasets first when using a fresh checkout (`diffusion all` with
the large config also runs those stages). The original configuration remains a
small baseline, so use the explicit large-config argument for this experiment.

| Setting | Large preset |
| --- | --- |
| Parameters | 89,060,481 (baseline: 882,113; about 101 times larger) |
| Base width / levels | 128 channels; multipliers [1, 2, 3, 4] |
| Residual blocks | Two per encoder level, three per decoder level, two in the bottleneck |
| Conditioning | Sinusoidal timestep embedding with feature-wise scale and shift |
| Attention | Multi-head spatial self-attention at the coarsest level and bottleneck |
| Dropout | 0.1 |
| Effective / GPU batch | 256 / 64, with gradient accumulation |
| Precision | BF16 forward pass; FP32 weights, loss, optimizer and EMA |
| Activation checkpointing | Enabled during training |
| Training target | 30,000 total optimizer updates |
| Budget | Eight hours per invocation, independently of the total step target |
| Learning rate | 500-step warmup to 0.0001, cosine decay to 0.00001 at step 30,000 |
| EMA | Decay 0.999 per optimizer update |
| Validation | Full held-out record every 250 optimizer steps, batches of 16 |
| Recovery checkpoints | `last.pt` every 25 optimizer updates, plus every validation |
| Console progress | Loss, learning rate and elapsed time every 10 updates |
| Plateau stopping | 40 validation checks without improvement over 0.00001, after at least 100 completed epochs |

The H100 check at 128×128 pixels with GPU microbatches of 64 used about
13.2 GiB of allocated memory for training, optimizer state and EMA, and measured
roughly four seconds per effective batch of 256. This is a short benchmark,
not an exact runtime prediction: sharing the GPU, checkpoint I/O and validation
affect throughput. A two-update real-data check including BF16 validation and
checkpoint writes peaked at 13.6 GiB and passed. Its test checkpoints were
removed after verification; the earlier trained model was not replaced.
The total 30,000-step target may require several eight-hour
invocations; the time budget is not a request to complete every step within one.

A time limit is checked at optimizer-batch boundaries. On reaching it, the
trainer validates the current EMA, saves checkpoints and writes
`summary.json` with `stop_reason="time_budget"`. Validation and saving can extend
wall time beyond the configured budget. Resume restores model/EMA/AdamW state
and evaluates the learning-rate schedule from the saved optimizer step. As with
the small model, an interrupted partial epoch is reshuffled. The eight-hour
allowance starts again for each invocation; the 30,000-step target remains total.
Set `max_hours` to null in JSON to remove the time limit, or increase it on the
CLI. `--patience 0` disables plateau stopping without disabling the time limit.

`training.json` records the resolved precision and parameter count;
`metrics.jsonl` now also records learning rate and elapsed training time.
Architecture metadata is saved with each checkpoint and used automatically by
translation. Earlier small checkpoints remain loadable. Checkpoint contents
include model, EMA and optimizer state, so large checkpoints require about
1.4 GB each; allow room for `last.pt`, `best.pt` and an atomic temporary write.

## Inputs and preprocessing

The configured sources are:

- [13943915](https://zenodo.org/records/13943915): Beauveriolide Q, held out for validation.
- [18402256](https://zenodo.org/records/18402256): nitroxoline and related compounds.
- [21487333](https://zenodo.org/records/21487333): DUT-226.
- [7794779](https://zenodo.org/records/7794779): BI-3812.
- [13268607](https://zenodo.org/records/13268607): Co DHG.
- [13938423](https://zenodo.org/records/13938423): GRGDS/TFA, downloaded but explicitly excluded (see below).

The published GRGDS/TFA archive contains a 2,014,176,256-byte MRC that is entirely
zero-filled, including its header. It cannot supply training or validation images.
The original download and metadata are retained. `excluded_records` explicitly
records the exclusion and reason, which are also copied into the real manifest.
The pipeline uses the other five records, with Beauveriolide Q held out. If a
corrected archive becomes available, use a new workspace, remove the exclusion,
and choose the desired validation record. There is no automatic omission of
other unreadable datasets.

Real data ingestion prefers original MRC/MRCS stacks within each record, falling
back to TIFF and uncompressed SMV/ADSC `.img` files. The latter are required by
Co DHG and are read using the declared dimensions, header length, numeric type
and byte order, with exact file-size checks. The format is documented in the
[ADxV manual](https://www.scripps.edu/tainer/arvai/adxv/AdxvUserManual.pdf). It never uses PDFs, HKL tables or screenshots as detector
images. MRC stacks are memory-mapped. Frames are sampled across each stack, with
a configurable per-record cap (512 by default), to keep large acquisitions from
dominating training. Unsupported/constant/nonfinite frames are recorded in
`real/manifest.json`; a record with no usable frames fails preparation. Splitting
by entire Zenodo record keeps adjacent frames and compound variants out of both
training and validation. This holdout evaluates transfer to one record, not a
universal estimate across instruments or compounds.

Both domains use the same configurable per-frame transform: subtract percentile
1, scale by percentile 99.9 minus percentile 1 (fall back to maximum for sparse
frames), clip to [0,1], apply `log1p(100*x)/log1p(100)`, pad to square, area-resize
to 128 pixels, and map to [-1,1]. A manifest records each frame's origin, stack
index, original shape, padding and scaling. No spatial augmentations or shifts
are applied to real frames. Absolute intensities and detector calibration are
not comparable after this appearance transform; original arrays remain available.

The default synthetic sweep produces 24 experiments with the current cell,
random initial orientations and sampled resolution, rotation axis, focal length,
excitation tolerance and slope, spot size, intensity and radial gain. Each scan
runs from -60 to +60 degrees in 2-degree steps, summing pairs into 31 frames.
Each experiment retains the simulator's NPY/TIFF/PNG/CSV, configuration and camera
metadata. Every fifth experiment is held out as a complete synthetic scan.
`synthetic.overrides` changes fixed simulator values; `synthetic.parameters`
accepts `uniform`, `log_uniform` or `choices` sampling specifications. To vary
unit cells, add `a`, `b`, `c` or valid angle distributions to that mapping. The
base config path is relative to the pipeline config; workspace paths follow the
working directory (the repository root when using `run.sh`). An HKL path in the
base simulator config is relative to that base config. The default sweep uses
constant-intensity geometry; choose an HKL source explicitly for measured values.

## Learning and translation

Real and synthetic acquisitions are **unpaired**. Random real/synthetic frame
pairs are not treated as ground-truth correspondences. A time-conditioned
residual U-Net learns real-domain DDPM epsilon prediction with a cosine noise
schedule, MSE loss, AdamW, gradient clipping and EMA weights. Validation uses
fixed noise/timesteps and held-out real records; `best.pt` selects the lowest
EMA validation denoising MSE. The default is up to 500 epochs with plateau
stopping, effective batch size 256, microbatch size 64, 32 base channels and 1,000
diffusion timesteps. This is a starting experiment,
not a claim of convergence or scientific fidelity.

Translation follows [SDEdit](https://arxiv.org/abs/2108.01073): add noise to a
normalized synthetic frame partway through the learned real-domain diffusion
process, then use deterministic DDIM updates to denoise it. `strength=0` keeps
the input exactly; higher strengths give the prior more freedom and can alter
geometry. The default strength is 0.25 with 50 sampling steps. Optional soft
`peak_anchor=0.8` blends the input near bright synthetic spots after sampling;
it is a geometry-preservation heuristic, not an additional learned model.
Set it to zero for pure SDEdit. Seeds are fixed per translated frame.

Inspect `translated/comparison.png` (synthetic / translated / unpaired real),
`translated/report.json`, and individual normalized NPY/PNG files. The report
records the checkpoint hash/step, settings, a bright-input-pixel retention
fraction, and distances to held-out real images using mean intensity, spread,
90th percentile and horizontal/vertical differences. These are descriptive
appearance diagnostics; lower feature distance does not establish correct peak
locations, intensities, crystallographic consistency or downstream utility.
Diffusion can introduce, erase or move reflections. Review peak detection and
indexing before treating the original HKL/geometry labels as valid for translated
images. Translated arrays are normalized appearance images, not detector counts.

By default all synthetic frames are translated. Use `translation.split="val"`
for held-out experiments only, or set `translation.max_frames` to a positive
integer for evenly spaced previews (`null` translates all). A lower strength and
higher peak anchor favor preservation; tune against visual and peak-level checks.

## Artifacts

Everything lives under `data/real_diffraction/` by default and is ignored by Git:

```text
raw/<record>/                 verified originals, record.json, extracted archives
real/manifest.json            normalized real frames, record splits, skipped files
synthetic/sweep.json           base config, sampled distributions, seed
synthetic/experiments/         raw simulator frames, labels and camera metadata
synthetic/manifest.json        normalized synthetic frames and experiment splits
checkpoints/{last,best}.pt     model, EMA, optimizer, RNG and preprocessing
checkpoints/metrics.jsonl      training and validation denoising losses
checkpoints/training.json      resolved settings and train/validation records
checkpoints/summary.json       stop reason, epoch/step counters and batch sizes
translated/                   translated arrays, previews, comparison and report
pipeline.json                 last pipeline configuration
*.complete.json               last successful completion of each stage
```

The completion markers are informational, not a cache-invalidation mechanism.
Changing the config reruns preprocessing; the sweep and trainer separately refuse
incompatible cached artifacts. Download and simulation stages do not require
PyTorch. The offline regression tests create tiny MRC, TIFF and SMV fixtures, verify
checksums and range handling, reject archive traversal, check record splits and
noise equations, generate simulations, and actually optimize/resume/translate:

```bash
./run.sh test
./run.sh python -m unittest discover -s tests -p test_diffraction_pipeline.py -v
```

## Initial run in this checkout

The first seed-42 run downloaded and verified all six records. After the explicit
zero-filled GRGDS/TFA exclusion, preparation produced 1,414 real frames: 1,284
training frames from four records and 130 held-out Beauveriolide Q frames. The
24 synthetic experiments produced 744 usable frames with no skipped frames.
A full 2,000-step GPU training run reached EMA validation denoising MSE 0.029125.
The regression suite passed 28 tests, and the standard Docker image was built
and checked for model-source/reader availability and checkpoint exclusion.

Eight-frame probes at translation strengths 0.25, 0.5, 0.75 and 1.0 are saved under
`data/real_diffraction/strength_<value>/`; their reports are summarized in
`translation_strengths.json`. Increasing strength from 0.25 through 0.75 lowered the simple appearance
feature distance slightly but reduced bright-input-pixel retention substantially.
At full strength the model generates realistic detector backgrounds, but also
unrelated diffraction structure; peak anchoring alone cannot preserve the
original scientific labels. The default 0.25 was retained. The initial model adds detector texture and noise;
its backgrounds remain darker than the held-out record. More training and
validation of translation strength, normalization and record balance are needed
before claiming realistic or scientifically faithful detector simulation.

All 744 default translations completed. Their simple appearance-feature distance
to the held-out real record fell from 0.6293 (synthetic) to 0.5638 (translated),
with bright-input-pixel retention 0.856. These numbers support an initial texture
adaptation baseline, not a claim of complete domain alignment. Inspect
`translated/comparison.png` and the strength-probe comparisons before increasing
strength or reusing geometric labels.
