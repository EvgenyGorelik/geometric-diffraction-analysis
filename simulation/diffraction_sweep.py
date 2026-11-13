"""Seeded parameter sweeps using the current configured rotation experiment."""
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from data_processing.diffraction_dataset import NORMALIZATION, normalize_frame
from data_processing.zenodo import write_json
from simulation.rotation_experiment import load_config, run_experiment


def sample_parameter(rng, spec):
    if set(spec) == {'choices'} and spec['choices']:
        return spec['choices'][int(rng.integers(len(spec['choices'])))]
    if set(spec) == {'uniform'}:
        return float(rng.uniform(*spec['uniform']))
    if set(spec) == {'log_uniform'}:
        low, high = spec['log_uniform']
        if low <= 0 or high < low:
            raise ValueError('log_uniform requires 0 < low <= high')
        return float(np.exp(rng.uniform(np.log(low), np.log(high))))
    raise ValueError(f'Invalid sampling specification: {spec}')


def generate_sweep(base_config, settings, output, *, seed=42, size=128, normalization=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    count = settings['experiments']
    if count < 2:
        raise ValueError('At least two experiments are needed for a held-out synthetic scan')
    base = load_config(base_config)
    if base.get('hkl_file'):
        base['hkl_file'] = str((Path(base_config).parent / base['hkl_file']).resolve())
    base.update(settings.get('overrides', {}))
    specification = {'base': base, 'settings': settings, 'seed': seed,
                     'size': size, 'normalization': normalization or NORMALIZATION}
    spec_path = output / 'sweep.json'
    if spec_path.exists() and json.loads(spec_path.read_text()) != specification:
        raise ValueError('Sweep settings changed; choose a new workspace to keep runs reproducible')
    write_json(spec_path, specification)
    rng = np.random.default_rng(seed)
    rows, skipped = [], []
    for index in range(count):
        config = dict(base)
        for key, spec in settings.get('parameters', {}).items():
            config[key] = sample_parameter(rng, spec)
        if settings.get('random_orientation', True):
            config['initial_euler_deg'] = Rotation.random(random_state=rng).as_euler('xyz', degrees=True).tolist()
        experiment_id = f'experiment_{index:05d}'
        folder = output / 'experiments' / experiment_id
        if folder.exists() and not (folder / 'frames.json').exists():
            raise ValueError(f'Incomplete simulation: move aside {folder} and resume')
        if (folder / 'frames.json').exists():
            frames = json.loads((folder / 'frames.json').read_text())
        else:
            frames = run_experiment(config, folder)
        split = 'val' if index % 5 == 0 else 'train'
        for frame in frames:
            source = folder / frame['image']
            try:
                image, transform = normalize_frame(np.load(source, allow_pickle=False), size, normalization)
            except ValueError as error:
                skipped.append({'source': str(source), 'reason': str(error)})
                continue
            relative = Path('frames') / experiment_id / source.name
            target = output / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            np.save(target, image)
            rows.append({'path': relative.as_posix(), 'split': split, 'experiment_id': experiment_id,
                         'source': str(source.relative_to(output)), 'frame': frame['frame'],
                         'angle_deg': frame['angle_deg'], 'transform': transform,
                         'geometry': str((folder / 'frames.json').relative_to(output))})
        print(f'Synthetic {experiment_id}: {len(frames)} detector frames', flush=True)
    manifest = {'kind': 'synthetic', 'size': size, 'normalization': normalization or NORMALIZATION,
                'frames': rows, 'skipped': skipped, 'split_unit': 'experiment'}
    write_json(output / 'manifest.json', manifest)
    if not all(any(row['split'] == split for row in rows) for split in ('train', 'val')):
        raise ValueError('Sweep produced no usable training/validation signal; inspect scan geometry')
    return manifest
