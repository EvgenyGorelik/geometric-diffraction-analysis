"""Epoch accounting, early stopping, and large-batch gradient accumulation."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.utils.data import DataLoader

from data_processing.zenodo import write_json
from models.diffusion import DiffractionUNet, DiffusionSchedule, build_model
from training.train_diffusion import FrameDataset, train, validation_loss, training_options, learning_rate_at_step, resolve_precision, save_checkpoint
from pipeline.diffraction import main as pipeline_main


class DiffusionTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        torch.set_num_threads(1)
        rng = np.random.default_rng(9)
        rows = []
        for index in range(8):
            name = f'{index}.npy'
            np.save(self.root/name, rng.uniform(-1, 1, (16, 16)).astype(np.float32))
            rows.append({'path': name, 'split': 'train' if index < 5 else 'val',
                         'record_id': '100' if index < 5 else '200'})
        self.manifest = self.root/'manifest.json'
        write_json(self.manifest, {'size': 16, 'normalization': {}, 'frames': rows})
        self.settings = {'epochs': 3, 'batch_size': 4, 'microbatch_size': 3,
                         'validation_batch_size': 2, 'channels': 8, 'timesteps': 16,
                         'device': 'cpu', 'learning_rate': 0.001, 'cpu_threads': 1,
                         'validate_every_epochs': 1, 'patience': 0}

    def read(self, path):
        return json.loads((self.root/path).read_text())

    def checkpoint(self, name='run/last.pt'):
        return torch.load(self.root/name, weights_only=False)

    def test_complete_epochs_resume_and_checkpoint_counters(self):
        train(self.manifest, self.root/'run', self.settings)
        checkpoint = self.checkpoint()
        self.assertEqual((checkpoint['step'], checkpoint['epochs_completed']), (6, 3))
        self.assertEqual(self.read('run/summary.json')['stop_reason'], 'max_epochs')
        entries = [json.loads(line) for line in (self.root/'run/metrics.jsonl').read_text().splitlines()]
        self.assertEqual([entry['epoch'] for entry in entries], [1, 2, 3])
        train(self.manifest, self.root/'run', dict(self.settings, epochs=4, batch_size=8), resume=True)
        checkpoint = self.checkpoint()
        self.assertEqual((checkpoint['step'], checkpoint['epochs_completed']), (7, 4))
        train(self.manifest, self.root/'run', dict(self.settings, epochs=4), resume=True)
        self.assertEqual(self.read('run/summary.json')['stop_reason'], 'already_complete')

    def test_convergence_minimum_epochs_and_resume_disable_stopping(self):
        settings = dict(self.settings, epochs=10, patience=2, min_epochs=4)
        with patch('training.train_diffusion.validation_loss', return_value=0.5):
            train(self.manifest, self.root/'run', settings)
            summary = self.read('run/summary.json')
            self.assertEqual((summary['stop_reason'], summary['epochs_completed']), ('early_stopping', 4))
            self.assertEqual(self.checkpoint('run/best.pt')['step'], 2)
            self.assertEqual(self.checkpoint()['early_stopping']['bad_checks'], 3)
            train(self.manifest, self.root/'run', settings, resume=True)
            self.assertEqual(self.checkpoint()['step'], 8)
            train(self.manifest, self.root/'run', dict(settings, epochs=5, patience=0), resume=True)
            self.assertEqual(self.checkpoint()['step'], 10)
            self.assertEqual(self.read('run/summary.json')['stop_reason'], 'max_epochs')

    def test_min_delta_tracks_plateau_even_when_loss_improves_slightly(self):
        with patch('training.train_diffusion.validation_loss', side_effect=[1.0, 0.99996, 0.99992]):
            train(self.manifest, self.root/'run', dict(self.settings, epochs=10, patience=2, min_delta=0.0001))
        self.assertEqual(self.read('run/summary.json')['epochs_completed'], 3)
        self.assertEqual(self.read('run/summary.json')['stop_reason'], 'early_stopping')
        # best.pt still records the actual minimum, even below the convergence threshold.
        self.assertAlmostEqual(self.checkpoint('run/best.pt')['best_val_loss'], 0.99992)

    def test_microbatch_gradients_match_full_batch_including_short_chunk(self):
        def fixed_times(high, size, **kwargs):
            return torch.zeros(size, device=kwargs.get('device'), dtype=torch.long)
        snapshots = []
        original_step = torch.optim.AdamW.step
        def record_step(optimizer, *args, **kwargs):
            snapshots.append([p.grad.detach().clone() for group in optimizer.param_groups for p in group['params']])
            return original_step(optimizer, *args, **kwargs)
        settings = dict(self.settings, epochs=1, batch_size=5)
        with patch('torch.randint', side_effect=fixed_times), patch('torch.randn_like', side_effect=torch.ones_like), patch.object(torch.optim.AdamW, 'step', record_step):
            train(self.manifest, self.root/'full', dict(settings, microbatch_size=5))
            train(self.manifest, self.root/'micro', dict(settings, microbatch_size=2))
        self.assertEqual(len(snapshots), 2)
        for full, accumulated in zip(*snapshots):
            torch.testing.assert_close(full, accumulated, atol=2e-7, rtol=2e-5)
        full = self.read('full/summary.json')
        micro = self.read('micro/summary.json')
        self.assertEqual(full['step'], micro['step'])

    def test_fixed_validation_is_independent_of_batch_size(self):
        data = FrameDataset(self.manifest, 'val')
        model, schedule = DiffractionUNet(8), DiffusionSchedule(16)
        one = validation_loss(model, schedule, DataLoader(data, batch_size=1), torch.device('cpu'), 42)
        three = validation_loss(model, schedule, DataLoader(data, batch_size=3), torch.device('cpu'), 42)
        self.assertAlmostEqual(one, three, places=6)

    def test_legacy_checkpoint_migrates_and_rescores_validation(self):
        train(self.manifest, self.root/'run', self.settings)
        legacy = self.checkpoint()
        for key in ('epochs_completed', 'validation_signature', 'early_stopping', 'stopping_signature'):
            legacy.pop(key)
        legacy['version'] = 1
        legacy['settings']['batch_size'] = 4
        torch.save(legacy, self.root/'run/last.pt')
        with patch('training.train_diffusion.validation_loss', return_value=0.25) as validate:
            train(self.manifest, self.root/'run', dict(self.settings, epochs=4, batch_size=8), resume=True)
            self.assertEqual(validate.call_count, 2)  # old best re-scored, then new epoch evaluated
        self.assertEqual(self.checkpoint()['epochs_completed'], 4)
        self.assertEqual(self.checkpoint()['step'], 7)
        self.assertEqual(self.checkpoint()['version'], 3)
        self.assertEqual(self.checkpoint('run/best.pt')['best_val_loss'], 0.25)

    def test_options_and_pipeline_cli(self):
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            training_options(dict(self.settings, steps=5))
        with self.assertRaisesRegex(ValueError, 'microbatch_size'):
            training_options(dict(self.settings, microbatch_size=0))
        with patch('pipeline.diffraction.run', return_value=self.root) as run:
            pipeline_main(['train', '--resume', '--epochs', '100', '--batch-size', '512',
                           '--microbatch-size', '64', '--patience', '10'])
        self.assertEqual(run.call_args.kwargs['overrides'], {'epochs': 100, 'steps': None,
                                                            'batch_size': 512, 'microbatch_size': 64, 'patience': 10})
        self.assertTrue(run.call_args.kwargs['resume'])


    def large_settings(self):
        return dict(self.settings, architecture='attention_unet', channel_multipliers=[1, 2],
                    res_blocks=1, attention_levels=[1], attention_heads=2, dropout=0.1,
                    gradient_checkpointing=True, epochs=None, steps=2, validate_every=2)

    def test_attention_model_training_resume_and_inference_metadata(self):
        from inference.translate_diffraction import translate
        settings = self.large_settings()
        train(self.manifest, self.root/'run', settings)
        checkpoint = self.checkpoint()
        self.assertEqual(checkpoint['signature']['network']['architecture'], 'attention_unet')
        rebuilt = build_model(checkpoint['signature']['network'])
        rebuilt.load_state_dict(checkpoint['ema'])
        train(self.manifest, self.root/'run', dict(settings, steps=3), resume=True)
        self.assertEqual(self.checkpoint()['step'], 3)
        report = translate(self.manifest, self.root/'run/best.pt', self.root/'translated',
                           {'device': 'cpu', 'max_frames': 1, 'strength': 0.25, 'sampling_steps': 2})
        self.assertEqual(report['frames'], 1)
        with self.assertRaisesRegex(ValueError, 'differs'):
            train(self.manifest, self.root/'run', dict(settings, res_blocks=2), resume=True)

    def test_activation_checkpointing_matches_dense_forward_and_gradients(self):
        settings = dict(self.large_settings(), dropout=0)
        dense = build_model(settings)
        torch.nn.init.normal_(dense.output[-1].weight, std=0.02)
        checkpointed = copy.deepcopy(dense)
        checkpointed.gradient_checkpointing = True
        image = torch.randn(2, 1, 17, 19)
        times = torch.tensor([1, 5])
        target = torch.randn_like(image)
        first, second = dense(image, times), checkpointed(image, times)
        torch.testing.assert_close(first, second)
        (first-target).square().mean().backward()
        (second-target).square().mean().backward()
        for left, right in zip(dense.parameters(), checkpointed.parameters()):
            torch.testing.assert_close(left.grad, right.grad)

    def test_time_budget_saves_and_resumes_at_optimizer_boundary(self):
        with patch('training.train_diffusion.time.monotonic', side_effect=range(100)):
            train(self.manifest, self.root/'run', dict(self.settings, max_hours=1e-9))
        self.assertEqual(self.read('run/summary.json')['stop_reason'], 'time_budget')
        self.assertEqual(self.checkpoint()['step'], 1)
        self.assertTrue((self.root/'run/best.pt').exists())
        train(self.manifest, self.root/'run', dict(self.settings, epochs=1), resume=True)
        self.assertEqual(self.read('run/summary.json')['stop_reason'], 'max_epochs')
        self.assertEqual(self.checkpoint()['step'], 3)

    def test_periodic_recovery_checkpoint_precedes_validation(self):
        settings = dict(self.settings, epochs=2, validate_every_epochs=2, checkpoint_every_steps=1)
        with patch('training.train_diffusion.save_checkpoint', wraps=save_checkpoint) as save:
            train(self.manifest, self.root/'run', settings)
        last_steps = [call.args[1]['step'] for call in save.call_args_list if call.args[0].name == 'last.pt']
        best_steps = [call.args[1]['step'] for call in save.call_args_list if call.args[0].name == 'best.pt']
        self.assertEqual(last_steps, [1, 2, 3, 4])
        self.assertEqual(best_steps, [4])

    def test_large_pipeline_uses_separate_checkpoint_and_translation_paths(self):
        from pipeline.diffraction import run
        config = json.loads(Path('configs/diffraction_diffusion_large.json').read_text())
        config['workspace'] = str(self.root)
        path = self.root/'large.json'
        write_json(path, config)
        with patch('training.train_diffusion.train') as fit:
            run(path, 'train')
        self.assertEqual(fit.call_args.args[1], self.root/'checkpoints_large')
        self.assertEqual(fit.call_args.args[2]['architecture'], 'attention_unet')
        with patch('inference.translate_diffraction.translate') as render:
            run(path, 'translate')
        self.assertEqual(render.call_args.args[1], self.root/'checkpoints_large/best.pt')
        self.assertEqual(render.call_args.args[2], self.root/'translated_large')

    def test_warmup_cosine_decay_and_precision_validation(self):
        settings = dict(self.settings, warmup_steps=2, lr_decay_steps=6, min_learning_rate=0.0001)
        for step, expected in ((1, 0.0005), (2, 0.001), (4, 0.00055), (6, 0.0001), (10, 0.0001)):
            self.assertAlmostEqual(learning_rate_at_step(settings, step), expected)
        train(self.manifest, self.root/'run', dict(settings, epochs=1))
        self.assertAlmostEqual(self.checkpoint()['optimizer']['param_groups'][0]['lr'], 0.001)
        train(self.manifest, self.root/'run', dict(settings, epochs=2), resume=True)
        self.assertAlmostEqual(self.checkpoint()['optimizer']['param_groups'][0]['lr'], 0.00055)
        self.assertEqual(resolve_precision('auto', torch.device('cpu')), 'float32')
        with self.assertRaisesRegex(ValueError, 'supported CUDA'):
            resolve_precision('bfloat16', torch.device('cpu'))
        with self.assertRaisesRegex(ValueError, 'max_hours'):
            training_options(dict(settings, max_hours=0))
        with self.assertRaisesRegex(ValueError, 'lr_decay_steps'):
            training_options(dict(settings, warmup_steps=6))


if __name__ == '__main__':
    unittest.main()
