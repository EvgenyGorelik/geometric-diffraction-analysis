import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from diffraction import desktop_io
from diffraction.desktop_io import open_scan, run_index


class DesktopInputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)

    def mrc(self, name, data, mode, endian='<', extended=128, body=True):
        header = bytearray(1024)
        nz, ny, nx = data.shape
        struct.pack_into(endian + '4i', header, 0, nx, ny, nz, mode)
        struct.pack_into(endian + 'i', header, 92, extended)
        header[208:212] = b'MAP '
        header[212:214] = b'DD' if endian == '<' else b'\x11\x11'
        p = self.directory / name
        p.write_bytes(header + (b'\x00' * extended + data.tobytes() if body else b''))
        return p

    def test_mrc_modes_endian_and_flip(self):
        for mode, typ in ((0, 'i1'), (1, 'i2'), (2, 'f4'), (6, 'u2')):
            for endian in ('<', '>'):
                with self.subTest(mode=mode, endian=endian):
                    images = np.arange(2*9*9).astype(endian+typ).reshape(2, 9, 9)
                    path = self.mrc('pixels.mrc', images, mode, endian)
                    with open_scan(path, flip_y=True) as scan:
                        self.assertEqual(len(scan), 2)
                        self.assertEqual(scan.names, ['image_00000', 'image_00001'])
                        self.assertEqual(scan.size, 9)
                        np.testing.assert_array_equal(scan[-1], images[1][::-1])
                        self.assertIsInstance(scan._read.__self__, np.memmap)
                        with self.assertRaises(IndexError):
                            _ = scan[2]
                        with self.assertRaises(IndexError):
                            _ = scan[-3]

    def test_invalid_mrc_headers_and_payloads(self):
        a = np.zeros((2, 8, 8), dtype='<f4')
        path = self.mrc('bad.mrc', a, 2, extended=25, body=False)
        with self.assertRaisesRegex(ValueError, 'truncated MRC extended header'):
            open_scan(path)
        path = self.mrc('bad.mrc', a, 2, extended=0, body=False)
        with self.assertRaisesRegex(ValueError, 'truncated MRC image data'):
            open_scan(path)
        path = self.mrc('bad.mrc', a, 4)
        with self.assertRaisesRegex(ValueError, 'unsupported MRC mode'):
            open_scan(path)
        raw = bytearray(path.read_bytes())
        raw[212:214] = b'!!'
        path.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, 'unrecognized MRC machine stamp'):
            open_scan(path)

    def test_memory_mapped_npz_channel_and_nonfinite(self):
        a = np.zeros((2, 1, 8, 8), dtype=np.float32)
        a[0, 0, 0, 3] = 4
        a[1, 0, 0, 3] = np.inf
        p = self.directory / 'scan.npz'
        np.savez_compressed(p, images=a)
        with open_scan(p, flip_y=True) as scan:
            value = scan[0]
            self.assertEqual(value[-1, 3], 4)
            self.assertIsInstance(scan._read.__self__, np.memmap)
            with self.assertRaisesRegex(ValueError, 'NaN or infinite'):
                _ = scan[1]
        self.assertEqual(value[-1, 3], 4)
        np.savez_compressed(p, something_else=a)
        with self.assertRaisesRegex(ValueError, 'array named images'):
            open_scan(p)
        np.savez_compressed(p, images=np.zeros((0, 8, 8)))
        with self.assertRaisesRegex(ValueError, 'no detector frames'):
            open_scan(p)

    def test_multipage_tiff_and_natural_directory_order(self):
        a = np.arange(81, dtype=np.uint16).reshape(9, 9)
        p = self.directory / 'frame2.tiff'
        Image.fromarray(a).save(p, save_all=True, append_images=[Image.fromarray(a+100)])
        Image.fromarray(a.astype(np.uint8)).save(self.directory / 'frame2.png')
        np.save(self.directory / 'frame10.npy', a + 300)
        with open_scan(p) as scan:
            self.assertEqual(scan.names, ['frame2.tiff#1', 'frame2.tiff#2'])
            np.testing.assert_array_equal(scan[1], a+100)
        with open_scan(self.directory) as scan:
            self.assertEqual(scan.names, ['frame2.tiff#1', 'frame2.tiff#2', 'frame10.npy'])
            np.testing.assert_array_equal(scan[-1], a + 300)
        np.save(self.directory / 'frame11.npy', np.zeros((9, 10)))
        with self.assertRaisesRegex(ValueError, 'square detector frame'):
            open_scan(self.directory)


class DesktopRunTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / 'frames.npz'
        im = np.zeros((5, 16, 16), dtype=np.float32)
        im[:, 3, 5] = 100
        np.savez_compressed(self.path, images=im)
        self.request = dict(input=self.path, wavelength=.0251, detector_scale=.002,
                            resolution=.9, shell=.01, center=[7, 9], axis=[0, 2, 0],
                            holdout_every=5, method='precision-layer', flip_y=True)

    def test_forwarding_calibration_and_each_geometry(self):
        modes = [
            (dict(step_deg=.5), .5, np.arange(5) * .5, False),
            (dict(angles_deg=[3, 4, 5, 6, 8]), None, [3, 4, 5, 6, 8], False),
            (dict(rotations=np.repeat(np.eye(3)[None], 5, axis=0)), None, None, False),
            (dict(estimate_step=[1., 3.]), 1.5, np.arange(5) * 1.5, True),
        ]
        for detail, step, angles, estimated in modes:
            with self.subTest(detail=detail):
                progress = []
                with (patch.object(desktop_io.zone_index, 'configure_method') as select,
                      patch.object(desktop_io.zone_index, 'reconstruct',
                                   return_value={'scan_step_deg': 1.5}) as synth):
                    result = run_index(self.request | detail, lambda x, y: progress.append((x, y)))
                select.assert_called_once_with('precision-layer')
                pix, R, cal, holdout = synth.call_args.args
                self.assertAlmostEqual(cal['focal'], 1/(.0251*.002))
                self.assertAlmostEqual(synth.call_args.kwargs['grid_tol'], 3.2*.002)
                self.assertEqual(holdout, 5)
                self.assertEqual(progress, [(i, 5) for i in range(6)])
                self.assertEqual(len(result['images']), 5)
                self.assertEqual(result['method'], 'precision-layer')
                self.assertEqual(result['scan_step_deg'], step)
                np.testing.assert_array_equal(result['scan_axis'], [0, 1, 0])
                for points in pix:
                    np.testing.assert_allclose(points, [[5., 12.]], atol=.01)
                if angles is None:
                    self.assertIsNone(result['angles_deg'])
                    np.testing.assert_array_equal(R, detail['rotations'])
                else:
                    np.testing.assert_array_equal(result['angles_deg'], angles)
                if estimated:
                    self.assertIsNone(R)
                    axis, lo, hi = synth.call_args.kwargs['estimated_scan']
                    np.testing.assert_array_equal(axis, [0, 1, 0])
                    self.assertEqual((lo, hi), (1., 3.))
                else:
                    self.assertIsNone(synth.call_args.kwargs['estimated_scan'])

    def test_rejects_bad_calibration_and_geometry(self):
        cases = [
            (dict(), 'exactly one'),
            (dict(step_deg=1, estimate_step=[1, 3]), 'exactly one'),
            (dict(step_deg=0), 'nonzero'),
            (dict(estimate_step=[-1, 1]), 'excluding zero'),
            (dict(angles_deg=[1, 2]), 'angle per frame'),
            (dict(rotations=np.repeat(np.zeros((1, 3, 3)), 5, axis=0)), 'proper'),
            (dict(step_deg=1, center=[4]), 'x and y'),
            (dict(step_deg=1, axis=[0, 0, 0]), 'nonzero'),
            (dict(step_deg=1, holdout_every=1.5), 'holdout_every'),
            (dict(step_deg=1, detector_scale=float('nan')), 'detector_scale'),
        ]
        for args, message in cases:
            with self.subTest(args=args), self.assertRaisesRegex(ValueError, message):
                run_index(self.request | args)

    def test_empty_fitting_frames(self):
        np.savez_compressed(self.path, images=np.zeros((5, 16, 16), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, 'no diffraction spots'):
            run_index(self.request | dict(step_deg=1))
