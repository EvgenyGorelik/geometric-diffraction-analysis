"""Download real ED data, sweep the simulator, train a DDPM and translate frames."""
import argparse
import json
from pathlib import Path

from data_processing.zenodo import download_records, write_json


STAGES = ('download', 'prepare-real', 'simulate', 'train', 'translate')


def run(config_path, stage='all', *, resume=False, no_extract=False, overrides=None):
    config_path = Path(config_path).resolve()
    config = json.loads(config_path.read_text())
    config['training'].update(overrides or {})
    records = {str(value) for value in config['records']}
    validation = {str(value) for value in config['validation_records']}
    excluded = config.get('excluded_records', {})
    if not set(excluded) <= records or not all(isinstance(reason, str) and reason.strip() for reason in excluded.values()):
        raise ValueError('Each excluded record must be listed in records and have a nonempty reason')
    if not validation or not validation < (records - set(excluded)):
        raise ValueError('validation_records must be a nonempty proper subset of usable records')
    if config['image_size'] < 8 or config['max_real_frames_per_record'] < 1:
        raise ValueError('image_size must be >=8 and max_real_frames_per_record must be positive')
    normal = config['normalization']
    if not 0 <= normal['low_percentile'] < normal['high_percentile'] <= 100 or normal['log_gain'] < 0:
        raise ValueError('Invalid normalization percentiles or log_gain')
    workspace = Path(config['workspace']).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    # This snapshot records invocation; training/sweep artifacts record resolved settings separately.
    write_json(workspace / 'pipeline.json', config)
    stages = STAGES if stage == 'all' else (stage,)
    for current in stages:
        print(f'=== {current} ===', flush=True)
        if current == 'download':
            download_records(config['records'], workspace / 'raw', extract=not no_extract)
        elif current == 'prepare-real':
            from data_processing.diffraction_dataset import prepare_real
            prepare_real(workspace / 'raw', workspace / 'real', config['records'], config['validation_records'],
                         size=config['image_size'], normalization=config['normalization'],
                         max_frames_per_record=config['max_real_frames_per_record'],
                         excluded_records=config.get('excluded_records'))
        elif current == 'simulate':
            from simulation.diffraction_sweep import generate_sweep
            generate_sweep(config_path.parent / config['base_config'], config['synthetic'], workspace / 'synthetic',
                           seed=config['seed'], size=config['image_size'], normalization=config['normalization'])
        elif current == 'train':
            from training.train_diffusion import train
            train(workspace / 'real/manifest.json', workspace / config.get('checkpoint_dir', 'checkpoints'), config['training'],
                  seed=config['seed'], resume=resume)
        elif current == 'translate':
            from inference.translate_diffraction import translate
            translate(workspace / 'synthetic/manifest.json', workspace / config.get('checkpoint_dir', 'checkpoints') / 'best.pt',
                      workspace / config.get('translation_dir', 'translated'), config['translation'], seed=config['seed'],
                      real_manifest=workspace / 'real/manifest.json')
        write_json(workspace / f'{current}.complete.json', {'stage': current, 'config': str(config_path)})
    return workspace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('all', *STAGES), nargs='?', default='all')
    parser.add_argument('--config', default='configs/diffraction_diffusion.json')
    parser.add_argument('--resume', action='store_true', help='Continue training from last.pt')
    parser.add_argument('--no-extract', action='store_true', help='Download archives without extracting them')
    from training.diffusion_options import add_training_arguments, training_overrides
    add_training_arguments(parser)
    args = parser.parse_args(argv)
    overrides = training_overrides(args)
    if overrides and args.stage not in ('train', 'all'):
        parser.error('Training overrides require the train or all stage')
    if args.no_extract and args.stage != 'download':
        parser.error('--no-extract is only valid with the download stage')
    try:
        workspace = run(args.config, args.stage, resume=args.resume, no_extract=args.no_extract, overrides=overrides)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f'Pipeline failed: {error}\n')
    print(f'Artifacts: {workspace}')


if __name__ == '__main__':
    main()
