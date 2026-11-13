"""SDEdit translation of simulations with soft peak anchoring and diagnostics."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, maximum_filter
import torch

from data_processing.diffraction_dataset import load_manifest
from data_processing.zenodo import digest, write_json
from models.diffusion import DiffusionSchedule, build_model
from training.train_diffusion import choose_device, autocast_context, resolve_precision


def preview(image):
    return Image.fromarray(np.rint(255 * np.clip((image+1)/2, 0, 1)).astype(np.uint8))


def image_features(image):
    value = (image+1)/2
    return np.array([value.mean(), value.std(), np.quantile(value, 0.9),
                     np.abs(np.diff(value, axis=0)).mean(), np.abs(np.diff(value, axis=1)).mean()])


def anchor_peaks(generated, synthetic, weight):
    if not 0 <= weight <= 1:
        raise ValueError('peak_anchor must lie in [0, 1]')
    signal = np.clip((synthetic+1)/2, 0, 1)
    peaks = signal > max(0.05, float(signal.max())*0.5)
    # Feather a one-pixel dilation; never spatially warp the synthetic detector image.
    mask = gaussian_filter(maximum_filter(peaks.astype(np.float32), size=3), sigma=0.7)
    alpha = weight * mask
    return ((1-alpha)*generated + alpha*synthetic).astype(np.float32), peaks


def translate(manifest_path, checkpoint_path, output, settings, *, seed=42, real_manifest=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(settings.get('cpu_threads', 4))
    device = choose_device(settings.get('device', 'auto'))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    signature = checkpoint['signature']
    precision = resolve_precision('auto' if checkpoint['settings'].get('precision') in ('auto', 'bfloat16') else 'float32', device)
    manifest, rows = load_manifest(manifest_path, settings.get('split'))
    if manifest['size'] != signature['size'] or manifest['normalization'] != signature['normalization']:
        raise ValueError('Synthetic preprocessing does not match diffusion training')
    limit = settings.get('max_frames')
    if limit is not None:
        if limit < 1:
            raise ValueError('max_frames must be positive or null for all frames')
        rows = [rows[i] for i in np.unique(np.linspace(0, len(rows)-1, min(limit, len(rows)), dtype=int))]
    model = build_model(signature.get('network', {'channels': signature['channels']})).to(device)
    model.load_state_dict(checkpoint['ema'])
    model.eval()
    schedule = DiffusionSchedule(signature['timesteps'], device)
    root = Path(manifest_path).parent
    source_features, target_features, retention, outputs = [], [], [], []
    comparisons = []
    reference_features, references = [], []
    if real_manifest:
        _, real_rows = load_manifest(real_manifest, 'val')
        real_root = Path(real_manifest).parent
        for row in real_rows[:256]:
            reference = np.load(real_root / row['path'], allow_pickle=False)
            reference_features.append(image_features(reference))
            if len(references) < 8:
                references.append(reference)
    for index, row in enumerate(rows):
        source = np.load(root / row['path'], allow_pickle=False)
        clean = torch.from_numpy(source)[None, None].to(device)
        frame_seed = (seed + int.from_bytes(hashlib.sha256(row['path'].encode()).digest()[:4], 'little')) % (2**63-1)
        generator = torch.Generator(device=device).manual_seed(frame_seed)
        with torch.no_grad(), autocast_context(device, precision):
            generated = schedule.translate(model, clean, strength=settings['strength'],
                                           steps=settings['sampling_steps'], generator=generator)[0, 0].cpu().numpy()
        result, peaks = anchor_peaks(generated, source, settings.get('peak_anchor', 0.8))
        relative = Path(row['path'])
        target = output / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        np.save(target, result)
        preview(result).save(target.with_suffix('.png'))
        outputs.append({**row, 'path': relative.as_posix(), 'synthetic_manifest': str(manifest_path), 'sampling_seed': frame_seed})
        source_features.append(image_features(source))
        target_features.append(image_features(result))
        if peaks.any():
            retention.append(float(np.mean(result[peaks] >= source[peaks]-0.25)))
        if len(comparisons) < 8:
            comparisons.append((source, result))
        if index % 20 == 0:
            print(f'Translated {index+1}/{len(rows)} frames', flush=True)
    report = {'frames': len(rows), 'checkpoint_step': checkpoint['step'], 'checkpoint_sha256': digest(checkpoint_path),
              'settings': settings, 'seed': seed,
              'feature_names': ['mean', 'std', 'p90', 'vertical_difference', 'horizontal_difference'],
              'synthetic_mean_features': np.mean(source_features, axis=0).tolist(),
              'translated_mean_features': np.mean(target_features, axis=0).tolist(),
              'bright_input_pixel_retention': float(np.mean(retention)) if retention else None,
              'intensity_space': 'normalized log appearance [-1,1]; not calibrated counts',
              'limitations': 'Unpaired SDEdit can alter/add/remove peaks; anchoring is a heuristic. Inspect comparisons before reusing geometric labels.'}
    if reference_features:
        target_mean = np.mean(reference_features, axis=0)
        report.update(real_validation_mean_features=target_mean.tolist(),
                      synthetic_feature_distance=float(np.linalg.norm(np.mean(source_features, axis=0)-target_mean)),
                      translated_feature_distance=float(np.linalg.norm(np.mean(target_features, axis=0)-target_mean)))
    write_json(output / 'report.json', report)
    write_json(output / 'manifest.json', {'kind': 'translated', 'size': signature['size'],
                                        'normalization': signature['normalization'], 'frames': outputs,
                                        'checkpoint': str(checkpoint_path), 'settings': settings})
    size = signature['size']
    panel = Image.new('RGB', (size*3, (size+22)*len(comparisons)), 'white')
    draw = ImageDraw.Draw(panel)
    for index, (source, result) in enumerate(comparisons):
        images = [source, result] + ([references[index % len(references)]] if references else [])
        for column, (label, image) in enumerate(zip(('synthetic', 'translated', 'real (unpaired)'), images)):
            top = index*(size+22)
            draw.text((column*size+4, top+3), label, fill='black')
            panel.paste(preview(image).convert('RGB'), (column*size, top+22))
    panel.save(output / 'comparison.png')
    print(json.dumps(report, indent=2), flush=True)
    return report
