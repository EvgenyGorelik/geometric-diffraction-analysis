"""Small, offline end-to-end checks for unpaired diffraction diffusion."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import mrcfile
import numpy as np
import py7zr
import tifffile
import torch

from data_processing.diffraction_dataset import normalize_frame, prepare_real, read_smv
from data_processing.zenodo import download_file, extract_archive, write_json
from inference.translate_diffraction import translate
from models.diffusion import DiffractionUNet, DiffusionSchedule
from simulation.diffraction_sweep import generate_sweep
from training.train_diffusion import train


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        torch.set_num_threads(1)

    def test_normalization_preserves_aspect_and_monotonic_intensity(self):
        raw = np.zeros((4, 8), np.float32)
        raw[1, 3:6] = [10, 100, 1000]
        image, transform = normalize_frame(raw, 8)
        self.assertEqual(transform['pad_top_left'], [2, 0])
        self.assertTrue(-1 <= image.min() < image.max() <= 1)
        self.assertTrue(np.all(np.diff(image[3, 3:6]) > 0))
        with self.assertRaisesRegex(ValueError, 'Constant'):
            normalize_frame(np.zeros((8, 8)), 8)
        with self.assertRaisesRegex(ValueError, 'finite'):
            normalize_frame(np.full((8, 8), np.nan), 8)

    def test_download_checksums_and_range_resume(self):
        payload = b'numerical detector data'
        target = self.root/'stack.mrc'
        partial = target.with_name(target.name+'.part')
        partial.write_bytes(payload[:4])
        response = io.BytesIO(payload[4:])
        response.status = 206
        response.headers = {'Content-Range': f'bytes 4-{len(payload)-1}/{len(payload)}'}
        checksum = 'md5:'+hashlib.md5(payload).hexdigest()
        with patch('urllib.request.urlopen', return_value=response) as request:
            download_file('https://example.test/data', target, len(payload), checksum)
            self.assertEqual(request.call_args.args[0].get_header('Range'), 'bytes=4-')
        self.assertEqual(target.read_bytes(), payload)
        with patch('urllib.request.urlopen') as request:
            download_file('https://example.test/data', target, len(payload), checksum)
            request.assert_not_called()
        target.write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            download_file('https://example.test/data', target, len(payload), checksum)

    def test_ignored_range_restarts_and_bad_checksum_never_publishes(self):
        target = self.root/'data.bin'
        target.with_name('data.bin.part').write_bytes(b'old')
        payload = b'new detector data'
        response = io.BytesIO(payload)
        response.status, response.headers = 200, {}
        with patch('urllib.request.urlopen', return_value=response):
            download_file('https://example.test', target, len(payload), 'md5:'+hashlib.md5(payload).hexdigest())
        self.assertEqual(target.read_bytes(), payload)
        target.unlink()
        response = io.BytesIO(b'wrong')
        response.status, response.headers = 200, {}
        with patch('urllib.request.urlopen', return_value=response):
            with self.assertRaisesRegex(ValueError, 'mismatch'):
                download_file('https://example.test', target, 5, 'md5:'+'0'*32, retries=1)
        self.assertFalse(target.exists())

    def test_zip_and_7z_extraction_and_traversal_rejection(self):
        source = self.root/'data.zip'
        with zipfile.ZipFile(source, 'w') as archive:
            archive.writestr('stack/frame.txt', 'detector')
        extract_archive(source, self.root/'zip')
        self.assertEqual((self.root/'zip/stack/frame.txt').read_text(), 'detector')
        extract_archive(source, self.root/'zip')
        with zipfile.ZipFile(source, 'w') as archive:
            archive.writestr('../escape.txt', 'bad')
        with self.assertRaisesRegex(ValueError, 'Unsafe'):
            extract_archive(source, self.root/'bad')
        self.assertFalse((self.root/'escape.txt').exists())
        payload = self.root/'frame.txt'
        payload.write_text('detector')
        source = self.root/'data.7z'
        with py7zr.SevenZipFile(source, 'w') as archive:
            archive.write(payload, 'nested/frame.txt')
        extract_archive(source, self.root/'7z')
        self.assertEqual((self.root/'7z/nested/frame.txt').read_text(), 'detector')

    def test_missing_record_cannot_silently_enter_training(self):
        with self.assertRaisesRegex(ValueError, 'no readable detector frames'):
            prepare_real(self.root/'raw', self.root/'real', ['100', '200'], ['200'], size=16)
        manifest = json.loads((self.root/'real/manifest.json').read_text())
        self.assertEqual(manifest['coverage'], {'100': 0, '200': 0})

    def test_smv_types_byte_order_and_truncation(self):
        for byte_order, dtype, type_name in [('little_endian', '<u2', 'unsigned_short'),
                                            ('big_endian', '>i4', 'long_integer')]:
            expected = np.arange(48).reshape(6, 8).astype(dtype)
            source = self.root/'frame.img'
            header = ('{\nHEADER_BYTES=512;\nDIM=2;\nSIZE1=8;\nSIZE2=6;\n'
                      f'TYPE={type_name};\nBYTE_ORDER={byte_order};\n}}\n').encode()
            source.write_bytes(header.ljust(512, b' ') + expected.tobytes())
            np.testing.assert_array_equal(read_smv(source), expected)
            source.write_bytes(source.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, 'size'):
                read_smv(source)

    def test_diffusion_equations_and_strength_zero(self):
        schedule = DiffusionSchedule(16)
        clean = torch.rand(2, 1, 16, 16)*2-1
        noise = torch.randn_like(clean)
        times = torch.tensor([0, 15])
        noisy = schedule.add_noise(clean, times, noise)
        alpha = schedule.alpha_bar[times][:, None, None, None]
        recovered = (noisy - (1-alpha).sqrt()*noise)/alpha.sqrt()
        torch.testing.assert_close(recovered, clean, atol=1e-4, rtol=1e-4)
        model = DiffractionUNet(8)
        torch.testing.assert_close(schedule.translate(model, clean, strength=0), clean)
        result = schedule.translate(model, clean, strength=0.25, steps=3,
                                    generator=torch.Generator().manual_seed(4))
        self.assertEqual(result.shape, clean.shape)
        self.assertTrue(torch.isfinite(result).all())
        self.assertTrue((result.abs() <= 1).all())

    def test_real_sweep_training_resume_translation(self):
        raw_root = self.root/'raw'
        for record in ('100', '200'):
            (raw_root/record).mkdir(parents=True)
        rng = np.random.default_rng(5)
        stack = rng.poisson(4, (4, 16, 16)).astype(np.float32)
        stack[:, 7:9, 4:6] += 100
        with mrcfile.new(raw_root/'100/stack.mrc') as mrc:
            mrc.set_data(stack)
        tifffile.imwrite(raw_root/'200/stack.tif', stack, photometric='minisblack')
        real = prepare_real(raw_root, self.root/'real', ['100', '200', '300'], ['200'], size=16,
                            max_frames_per_record=4, excluded_records={'300': 'Known zero-filled source'})
        self.assertEqual(real['excluded_records'], {'300': 'Known zero-filled source'})
        self.assertEqual(real['coverage'], {'100': 4, '200': 4})
        self.assertEqual({r['record_id'] for r in real['frames'] if r['split']=='val'}, {'200'})
        base_path = self.root/'base.json'
        write_json(base_path, {'a': 8, 'b': 9, 'c': 10, 'alpha': 90, 'beta': 90, 'gamma': 90,
                              'image_size': 16, 'start_deg': 0, 'stop_deg': 2, 'step_deg': 1,
                              'excitation_error': 0.1, 'resolution': 2, 'spot_radius_px': 1,
                              'focal_length_px': 80})
        sweep_settings = {'experiments': 2, 'parameters': {'constant_intensity': {'uniform': [50, 100]}}}
        generated = generate_sweep(base_path, sweep_settings, self.root/'synthetic', size=16)
        again = generate_sweep(base_path, sweep_settings, self.root/'synthetic', size=16)
        self.assertEqual(generated, again)
        self.assertEqual(len(generated['frames']), 6)
        settings = {'device': 'cpu', 'steps': 2, 'batch_size': 2, 'channels': 8, 'timesteps': 16,
                    'learning_rate': 0.001, 'validate_every': 1, 'validation_batches': 1, 'cpu_threads': 1}
        torch.manual_seed(42)
        initial = DiffractionUNet(8).input.weight.detach().clone()
        train(self.root/'real/manifest.json', self.root/'checkpoints', settings)
        checkpoint = torch.load(self.root/'checkpoints/last.pt', weights_only=False)
        self.assertFalse(torch.equal(initial, checkpoint['model']['input.weight']))
        self.assertEqual(checkpoint['step'], 2)
        settings['steps'] = 3
        train(self.root/'real/manifest.json', self.root/'checkpoints', settings, resume=True)
        checkpoint = torch.load(self.root/'checkpoints/last.pt', weights_only=False)
        self.assertEqual(checkpoint['step'], 3)
        report = translate(self.root/'synthetic/manifest.json', self.root/'checkpoints/best.pt',
                           self.root/'translated', {'device': 'cpu', 'strength': 0.25, 'sampling_steps': 3,
                                                    'peak_anchor': 0.8, 'max_frames': 2},
                           real_manifest=self.root/'real/manifest.json')
        self.assertEqual(report['frames'], 2)
        self.assertTrue(np.isfinite(report['translated_feature_distance']))
        self.assertTrue((self.root/'translated/comparison.png').exists())
        with self.assertRaisesRegex(ValueError, 'exists'):
            train(self.root/'real/manifest.json', self.root/'checkpoints', settings)
        settings['timesteps'] = 32
        with self.assertRaisesRegex(ValueError, 'differs'):
            train(self.root/'real/manifest.json', self.root/'checkpoints', settings, resume=True)


if __name__ == '__main__':
    unittest.main()
