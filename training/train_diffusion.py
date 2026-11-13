"""Train an unpaired real-detector DDPM prior with held-out records and EMA."""
import argparse
import copy
import math
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from data_processing.diffraction_dataset import load_manifest
from data_processing.zenodo import digest, write_json
from models.diffusion import DiffusionSchedule, build_model, model_config
from training.diffusion_options import add_training_arguments, training_overrides


class FrameDataset(Dataset):
    def __init__(self, manifest_path, split):
        self.root = Path(manifest_path).parent
        self.manifest, self.rows = load_manifest(manifest_path, split)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        image = np.load(self.root / self.rows[index]['path'], allow_pickle=False)
        if image.shape != (self.manifest['size'], self.manifest['size']) or not np.isfinite(image).all() or image.min() < -1.001 or image.max() > 1.001:
            raise ValueError('Invalid normalized frame in training manifest')
        return torch.from_numpy(image.astype(np.float32))[None]


def choose_device(name):
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    return device


def save_checkpoint(path, checkpoint):
    temporary = Path(path).with_suffix('.tmp')
    torch.save(checkpoint, temporary)
    temporary.replace(path)


@torch.no_grad()
def validation_loss(model, schedule, loader, device, seed, max_batches=None, precision="float32"):
    """Fixed per-frame noise/times keep validation comparable across batch sizes."""
    model.eval()
    total, count = 0.0, 0
    for index, clean in enumerate(loader):
        if max_batches is not None and index >= max_batches:
            break
        clean = clean.to(device)
        times, noises = [], []
        for offset in range(len(clean)):
            generator = torch.Generator(device=device).manual_seed(seed+count+offset)
            times.append(torch.randint(schedule.timesteps, (1,), device=device, generator=generator))
            noises.append(torch.randn(clean.shape[1:], device=device, generator=generator))
        times, noise = torch.cat(times), torch.stack(noises)
        with autocast_context(device, precision):
            predicted = model(schedule.add_noise(clean, times, noise), times)
        loss = F.mse_loss(predicted.float(), noise)
        total += float(loss) * len(clean)
        count += len(clean)
    if not count or not math.isfinite(total):
        raise ValueError('Validation must contain finite losses from at least one frame')
    return total / count


def resolve_precision(name, device):
    if name == 'auto':
        return 'bfloat16' if device.type == 'cuda' and torch.cuda.is_bf16_supported() else 'float32'
    if name not in ('float32', 'bfloat16'):
        raise ValueError('precision must be auto, float32 or bfloat16')
    if name == 'bfloat16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('bfloat16 training requires a supported CUDA GPU; use float32 on CPU')
    return name


def autocast_context(device, precision):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == 'bfloat16')


def learning_rate_at_step(settings, step):
    warmup = settings.get('warmup_steps', 0)
    base = settings['learning_rate']
    if warmup and step <= warmup:
        return base*step/warmup
    decay = settings.get('lr_decay_steps')
    if decay is None:
        return base
    progress = min(1.0, max(0.0, (step-warmup)/(decay-warmup)))
    floor = settings.get('min_learning_rate', 0)
    return floor+(base-floor)*0.5*(1+math.cos(math.pi*progress))


def training_options(settings):
    """Validate both epoch-based runs and legacy optimizer-step runs."""
    settings = dict(settings)
    epochs, steps = settings.get('epochs'), settings.get('steps')
    if (epochs is None) == (steps is None):
        raise ValueError('Specify exactly one of epochs or steps (set the other to null)')
    for key, default in (('batch_size', 256), ('microbatch_size', settings.get('batch_size', 256)),
                         ('validation_batch_size', 64), ('validate_every_epochs', 1),
                         ('validate_every', 100), ('cpu_threads', 4)):
        settings.setdefault(key, default)
    for key in ('epochs', 'steps', 'batch_size', 'microbatch_size', 'validation_batch_size',
                'validate_every_epochs', 'validate_every', 'cpu_threads', 'validation_batches'):
        value = settings.get(key)
        nullable = key in ('epochs', 'steps', 'validation_batches')
        if value is None and nullable:
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f'{key} must be a positive integer or null where supported')
    for key, default in (('patience', 0), ('min_epochs', 1)):
        settings.setdefault(key, default)
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or settings[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    settings.setdefault('min_delta', 0.0001)
    if not math.isfinite(settings['min_delta']) or settings['min_delta'] < 0:
        raise ValueError('min_delta must be finite and nonnegative')
    if not 0 <= settings.get('ema_decay', 0.995) < 1 or not math.isfinite(settings['learning_rate']) or settings['learning_rate'] <= 0:
        raise ValueError('EMA decay must lie in [0,1); learning_rate must be finite and positive')
    for key in ('warmup_steps', 'checkpoint_every_steps', 'log_every_steps'):
        settings.setdefault(key, 0)
        if isinstance(settings[key], bool) or not isinstance(settings[key], int) or settings[key] < 0:
            raise ValueError(f'{key} must be a nonnegative integer')
    decay = settings.get('lr_decay_steps')
    if decay is not None and (isinstance(decay, bool) or not isinstance(decay, int) or decay <= settings['warmup_steps']):
        raise ValueError('lr_decay_steps must be an integer greater than warmup_steps')
    floor = settings.get('min_learning_rate', 0)
    if not math.isfinite(floor) or not 0 <= floor <= settings['learning_rate']:
        raise ValueError('min_learning_rate must lie between zero and learning_rate')
    hours = settings.get('max_hours')
    if hours is not None and (not math.isfinite(hours) or hours <= 0):
        raise ValueError('max_hours must be positive and finite')
    return settings


def train(manifest_path, output, settings, *, seed=42, resume=False):
    settings = training_options(settings)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    last_path, best_path = output / 'last.pt', output / 'best.pt'
    if last_path.exists() and not resume:
        raise ValueError(f'{last_path} exists; use --resume or a new workspace')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(settings['cpu_threads'])
    device = choose_device(settings.get('device', 'auto'))
    precision = resolve_precision(settings.get('precision', 'float32'), device)
    train_data, val_data = FrameDataset(manifest_path, 'train'), FrameDataset(manifest_path, 'val')
    train_records = {row['record_id'] for row in train_data.rows}
    val_records = {row['record_id'] for row in val_data.rows}
    if train_records & val_records:
        raise ValueError('Record leakage between training and validation')
    loader = DataLoader(train_data, batch_size=settings['batch_size'], shuffle=True, num_workers=0,
                        pin_memory=device.type == 'cuda')
    val_loader = DataLoader(val_data, batch_size=settings['validation_batch_size'], shuffle=False, num_workers=0)
    model = build_model(settings, gradient_checkpointing=settings.get('gradient_checkpointing', False)).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings['learning_rate'])
    schedule = DiffusionSchedule(settings['timesteps'], device)
    signature = {'manifest_sha256': digest(manifest_path), 'size': train_data.manifest['size'],
                 'normalization': train_data.manifest['normalization'], 'channels': settings['channels'],
                 'timesteps': settings['timesteps'], 'seed': seed}
    if settings.get('architecture', 'small') != 'small':
        signature['network'] = model_config(settings)
    validation_signature = {'noise': 'per_frame_v2', 'seed': seed+1,
                            'frames': min(len(val_data), (settings.get('validation_batches') or len(val_data))*settings['validation_batch_size'])}
    if precision != 'float32':
        validation_signature['precision'] = precision
    stopping_signature = {key: settings[key] for key in ('patience', 'min_delta', 'min_epochs',
                                                       'validate_every_epochs', 'validate_every')}
    step, completed_epochs, best = 0, 0, float('inf')
    stopping = {'best': float('inf'), 'bad_checks': 0}
    if resume:
        if not last_path.exists():
            raise ValueError(f'No checkpoint to resume: {last_path}')
        checkpoint = torch.load(last_path, map_location=device, weights_only=False)
        if checkpoint['signature'] != signature:
            raise ValueError('Checkpoint configuration or manifest differs from this training run')
        model.load_state_dict(checkpoint['model'])
        ema.load_state_dict(checkpoint['ema'])
        optimizer.load_state_dict(checkpoint['optimizer'])
        # Explicit current settings win over the saved optimizer learning rate.
        for group in optimizer.param_groups:
            group['lr'] = settings['learning_rate']
        step, best = checkpoint['step'], checkpoint['best_val_loss']
        old_batches = math.ceil(len(train_data)/checkpoint['settings']['batch_size'])
        completed_epochs = checkpoint.get('epochs_completed', step//old_batches)
        if checkpoint.get('validation_signature') != validation_signature:
            # Legacy checkpoints used batch-dependent noise. Re-score the actual best
            # EMA using the new deterministic validation before comparing new losses.
            reference = torch.load(best_path, map_location=device, weights_only=False) if best_path.exists() else checkpoint
            if reference['signature'] != signature:
                raise ValueError('Best checkpoint configuration or manifest differs from this training run')
            reference_model = copy.deepcopy(ema)
            reference_model.load_state_dict(reference['ema'])
            best = validation_loss(reference_model, schedule, val_loader, device, seed+1, settings.get('validation_batches'), precision)
            del reference_model
            reference.update(best_val_loss=best, validation_signature=validation_signature)
            save_checkpoint(best_path, reference)
            print(f'Re-scored previous best validation loss: {best:.6f}', flush=True)
        elif checkpoint.get('stopping_signature') == stopping_signature:
            stopping = checkpoint.get('early_stopping', stopping)
        if not math.isfinite(stopping['best']):
            stopping['best'] = best
        torch.set_rng_state(checkpoint['rng'].cpu())
        if device.type == 'cuda' and checkpoint.get('cuda_rng') is not None:
            torch.cuda.set_rng_state_all([state.cpu() for state in checkpoint['cuda_rng']])
    write_json(output / 'training.json', {'settings': settings, 'signature': signature,
                                        'train_records': sorted(train_records), 'validation_records': sorted(val_records),
                                        'device': str(device), 'precision': precision,
                                        'parameter_count': sum(p.numel() for p in model.parameters()), 'method': 'real-domain DDPM epsilon prediction; SDEdit translation'})
    print(f'Training on {len(train_data)} real frames; validation {len(val_data)}; device {device}; '
          f'batch {settings["batch_size"]}, microbatch {settings["microbatch_size"]}', flush=True)
    epoch, interval_loss, interval_samples = completed_epochs, 0.0, 0
    stop_reason = None
    started = time.monotonic()
    budget_seconds = settings.get('max_hours')
    budget_seconds = budget_seconds*3600 if budget_seconds is not None else float('inf')

    def checkpoint_state(finished_epochs):
        return {'version': 3, 'model': model.state_dict(), 'ema': ema.state_dict(),
                'optimizer': optimizer.state_dict(), 'step': step, 'epochs_completed': finished_epochs,
                'best_val_loss': best, 'early_stopping': dict(stopping),
                'stopping_signature': stopping_signature, 'validation_signature': validation_signature,
                'signature': signature, 'settings': settings, 'rng': torch.get_rng_state(),
                'cuda_rng': torch.cuda.get_rng_state_all() if device.type == 'cuda' else None}

    def validate_and_save(epoch_number, finished_epochs):
        nonlocal best, interval_loss, interval_samples
        val = validation_loss(ema, schedule, val_loader, device, seed+1, settings.get('validation_batches'), precision)
        improved = val < best
        best = min(best, val)
        if val < stopping['best'] - settings['min_delta']:
            stopping.update(best=val, bad_checks=0)
        else:
            stopping['bad_checks'] += 1
        entry = {'step': step, 'epoch': epoch_number, 'epochs_completed': finished_epochs,
                 'train_loss': interval_loss/interval_samples, 'val_loss': val,
                 'best_val_loss': best, 'bad_checks': stopping['bad_checks'],
                 'learning_rate': optimizer.param_groups[0]['lr'], 'elapsed_seconds': time.monotonic()-started}
        with (output / 'metrics.jsonl').open('a') as stream:
            stream.write(json.dumps(entry) + '\n')
        print(json.dumps(entry), flush=True)
        interval_loss, interval_samples = 0.0, 0
        checkpoint = checkpoint_state(finished_epochs)
        save_checkpoint(last_path, checkpoint)
        if improved:
            save_checkpoint(best_path, checkpoint)
        return (settings['patience'] > 0 and finished_epochs >= settings['min_epochs']
                and stopping['bad_checks'] >= settings['patience'])

    if (settings.get('epochs') is not None and completed_epochs >= settings['epochs'] or
            settings.get('steps') is not None and step >= settings['steps']):
        stop_reason = 'already_complete'
    elif settings['patience'] > 0 and completed_epochs >= settings['min_epochs'] and stopping['bad_checks'] >= settings['patience']:
        stop_reason = 'early_stopping'
    while stop_reason is None:
        epoch += 1
        for batch_index, clean in enumerate(loader, 1):
            model.train()
            for group in optimizer.param_groups:
                group['lr'] = learning_rate_at_step(settings, step+1)
            optimizer.zero_grad(set_to_none=True)
            # Accumulate a sample-weighted mean over microbatches, including short
            # final batches, then update AdamW and EMA once per effective batch.
            for microbatch in clean.split(settings['microbatch_size']):
                microbatch = microbatch.to(device, non_blocking=True)
                times = torch.randint(schedule.timesteps, (len(microbatch),), device=device)
                noise = torch.randn_like(microbatch)
                with autocast_context(device, precision):
                    predicted = model(schedule.add_noise(microbatch, times, noise), times)
                loss = F.mse_loss(predicted.float(), noise)
                if not torch.isfinite(loss):
                    raise ValueError('Nonfinite diffusion training loss')
                (loss * (len(microbatch)/len(clean))).backward()
                interval_loss += float(loss.detach())*len(microbatch)
                interval_samples += len(microbatch)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                for target, source in zip(ema.parameters(), model.parameters()):
                    target.lerp_(source, 1-settings.get('ema_decay', 0.995))
            step += 1
            end_epoch = batch_index == len(loader)
            completed_epochs = epoch if end_epoch else epoch-1
            hit_steps = settings.get('steps') is not None and step >= settings['steps']
            hit_epochs = settings.get('epochs') is not None and completed_epochs >= settings['epochs']
            due = (settings.get('epochs') is not None and end_epoch and epoch % settings['validate_every_epochs'] == 0 or
                   settings.get('steps') is not None and step % settings['validate_every'] == 0)
            if settings['log_every_steps'] and step % settings['log_every_steps'] == 0:
                print(json.dumps({'event': 'progress', 'step': step, 'epoch': epoch,
                                  'train_loss': interval_loss/interval_samples,
                                  'learning_rate': optimizer.param_groups[0]['lr'],
                                  'elapsed_seconds': time.monotonic()-started}), flush=True)
            hit_time = time.monotonic()-started >= budget_seconds
            if due or hit_steps or hit_epochs or hit_time:
                converged = validate_and_save(epoch, completed_epochs)
                if converged:
                    stop_reason = 'early_stopping'
            elif settings['checkpoint_every_steps'] and step % settings['checkpoint_every_steps'] == 0:
                save_checkpoint(last_path, checkpoint_state(completed_epochs))
            if hit_time:
                stop_reason = 'time_budget'
            if hit_steps or hit_epochs:
                stop_reason = stop_reason or ('max_steps' if hit_steps else 'max_epochs')
            if stop_reason:
                break
        if stop_reason is None and settings.get('epochs') is not None:
            print(f'Epoch {epoch}/{settings["epochs"]} complete; optimizer step {step}', flush=True)
    summary = {'stop_reason': stop_reason, 'step': step, 'epochs_completed': completed_epochs,
               'best_val_loss': best, 'batch_size': settings['batch_size'],
               'microbatch_size': settings['microbatch_size'], 'bad_checks': stopping['bad_checks'],
               'precision': precision, 'elapsed_seconds': time.monotonic()-started}
    write_json(output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)
    return best_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/diffraction_diffusion.json')
    parser.add_argument('--manifest', help='Override real-image manifest path')
    parser.add_argument('--output', help='Override checkpoint directory (use for an independent run)')
    parser.add_argument('--resume', action='store_true')
    add_training_arguments(parser)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    settings = dict(config['training'], **training_overrides(args))
    root = Path(config['workspace'])
    try:
        train(args.manifest or root/'real/manifest.json', args.output or root/config.get('checkpoint_dir', 'checkpoints'),
              settings, seed=config['seed'], resume=args.resume)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f'Training failed: {error}\n')


if __name__ == '__main__':
    main()
