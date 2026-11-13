import csv
import json
from PIL import Image
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from simulation.rotation_experiment import (load_config, reciprocal_basis, load_hkl,
    scan_angles, generate_hkl, run_experiment, png_preview, gaussian_background_multiplier)
from simulation.visualize_rotation import frame_points, write_html
from simulation.utils.camera_projection import camera_matrices, project_camera, rasterize_camera
from simulation.utils.simulate_diffraction_experiment import ewald_association, simulate_diffraction_experiment

CELL = dict(a=10, b=10, c=10, alpha=90, beta=90, gamma=90, wavelength=.0251)


class RotationTests(unittest.TestCase):
    def test_gaussian_background(self):
        gain = gaussian_background_multiplier(5, 2, 1)
        self.assertEqual(gain[2, 2], 3)
        self.assertAlmostEqual(gain[2, 3], 1 + 2*np.exp(-.5))
        np.testing.assert_array_equal(gain, gain[::-1, ::-1])
        self.assertEqual(gaussian_background_multiplier(5), 1)
        fading = gaussian_background_multiplier(33, 1, 4, 0)
        self.assertEqual(fading[16, 16], 1)
        self.assertAlmostEqual(fading[16, 28], np.exp(-4.5))
        self.assertLess(fading[0, 0], 1e-6)
        for edge in (-1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, 'edge_multiplier'):
                gaussian_background_multiplier(5, 1, 2, edge)
        for amplitude, sigma in ((-1, 1), (np.nan, 1), (1, 0), (1, np.inf)):
            with self.assertRaises(ValueError):
                gaussian_background_multiplier(5, amplitude, sigma)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = dict(CELL, start_deg=0, stop_deg=.2, step_deg=.1, sum_frames=2,
                       image_size=33, resolution=5, spot_radius_px=0)
            raw = run_experiment(cfg, root/'raw')
            frames = run_experiment(dict(cfg, background_gaussian_amplitude=2,
                                        background_gaussian_sigma_px=8,
                                        background_gaussian_edge_multiplier=0), root/'gain')
            multiplier = gaussian_background_multiplier(33, 2, 8, 0)
            for frame in frames:
                expected = np.load(root/'raw'/frame['image']) * multiplier
                actual = np.load(root/'gain'/frame['image'])
                np.testing.assert_array_equal(actual, expected)
                stem = Path(frame['image']).stem
                with Image.open(root/'gain'/f'{stem}.tif') as image:
                    np.testing.assert_array_equal(np.asarray(image), expected.astype(np.float32))
            self.assertEqual(len(raw), len(frames))
            saved = json.loads((root/'gain'/'config.json').read_text())
            self.assertEqual(saved['background_gaussian_amplitude'], 2)
            visualization = json.loads((root/'gain'/'visualization.json').read_text())
            for frame in frames:
                with Image.open(root/'gain'/frame['preview']) as image:
                    np.testing.assert_array_equal(np.asarray(image), png_preview(
                        np.load(root/'gain'/frame['image']), visualization['vmax']))

    def test_html_scatter(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/'scatter.html'
            lattice = np.array([[.1, .2, .3]])
            for selected, angles in ((lattice, np.array([10.])),
                                     (np.empty((0, 3)), np.empty(0))):
                write_html(path, lattice, selected, angles, dict(frame=0, angle_deg=10))
                html = path.read_text()
                payload = html.split('type="application/json">')[1].split('</script>')[0]
                figure = json.loads(payload)
                self.assertEqual(figure['data'][0]['x'], [.1])
                self.assertEqual(figure['data'][1]['customdata'], angles.tolist())
                self.assertEqual(figure['layout']['scene']['aspectmode'], 'cube')
                self.assertIn('Plotly.newPlot', html)

    def test_png_scaling(self):
        raw = np.array([[-10, 0, 100, 1000.]])
        original = raw.copy()
        np.testing.assert_array_equal(png_preview(raw, 1000, 'linear'), [[0, 0, 26, 255]])
        log = png_preview(raw, 1000)
        self.assertGreater(log[0, 2], 26)
        self.assertEqual(log[0, 3], 255)
        np.testing.assert_array_equal(png_preview(raw, 0), np.zeros_like(raw))
        np.testing.assert_array_equal(raw, original)
        with self.assertRaises(ValueError):
            png_preview(raw, 1000, 'unknown')

    def test_scan_interval(self):
        np.testing.assert_allclose(scan_angles(0, 1, .3), [0, .3, .6, .9])
        np.testing.assert_allclose(scan_angles(1, 0, -.5), [1, .5, 0])
        with self.assertRaises(ValueError):
            scan_angles(0, 1, -1)

    def test_sum_frames(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            hkl = root/'test.hkl'
            hkl.write_text('1 0 0 1000\n0 1 0 200.5\n')
            for step in (.1, -.1):
                cfg = dict(CELL, start_deg=0, stop_deg=step*20, step_deg=step,
                           image_size=33, spot_radius_px=0, excitation_error=.01,
                           intensity_mode='hkl')
                raw_dir = root/f'raw_{step}'
                summed_dir = root/f'summed_{step}'
                raw = run_experiment(cfg, raw_dir, hkl_path=hkl)
                frames = run_experiment(dict(cfg, sum_frames=10), summed_dir, hkl_path=hkl)
                self.assertEqual(len(frames), 3)
                self.assertEqual([f['sample_count'] for f in frames], [10, 10, 1])
                for index, frame in enumerate(frames):
                    group = raw[index*10:(index+1)*10]
                    expected = sum(np.load(raw_dir/f['image']) for f in group)
                    np.testing.assert_array_equal(np.load(summed_dir/frame['image']), expected)
                    self.assertEqual(frame['sample_angles_deg'], [f['angle_deg'] for f in group])
                    self.assertEqual(frame['reflections_on_detector'], sum(f['reflections_on_detector'] for f in group))
                    with (summed_dir/f'frame_{index:05d}.csv').open() as fp:
                        rows = list(csv.DictReader(fp))
                    self.assertEqual(len(rows), frame['reflections_on_detector'])
                    self.assertTrue(all(float(row['angle_deg']) in frame['sample_angles_deg'] for row in rows))
                    self.assertEqual(len(frame['sample_extrinsics']), len(group))
            self.assertEqual(len(scan_angles(-60, 60, .1)[::10]), 121)
            for value in (0, -1, 1.5, True, '10'):
                with self.assertRaisesRegex(ValueError, 'sum_frames'):
                    run_experiment(dict(cfg, sum_frames=value), root/'invalid', hkl_path=hkl)

    def test_rotation_geometry(self):
        point = Rotation.from_rotvec([0, np.pi/2, 0]).apply([[1, 0, 0]])
        np.testing.assert_allclose(point, [[0, 0, -1]], atol=1e-15)
        intrinsic, extrinsic = camera_matrices(1000, .0251)
        points = np.array([[1, 2, 0], [1, 0, 50], [0, 0, 1/.0251]])
        xy, depth, indices = project_camera(points, intrinsic, extrinsic)
        np.testing.assert_allclose(xy, [[751, -2]])
        np.testing.assert_allclose(depth, [1/.0251])
        homogeneous = np.column_stack((points[:1], np.ones(1)))
        expected = (intrinsic @ extrinsic @ homogeneous.T).T
        np.testing.assert_allclose(xy, expected[:, :2]/expected[:, 2, None])
        np.testing.assert_equal(indices, [0])

    def test_dynamic_and_static_association(self):
        g = np.array([[.1, 0, .01], [1, 0, .04]])
        static, _, _ = ewald_association(g, .0251, .015)
        dynamic, _, thresholds = ewald_association(g, .0251, .015, .05)
        self.assertEqual(static.tolist(), [True, False])
        self.assertEqual(dynamic.tolist(), [True, True])
        np.testing.assert_allclose(thresholds, .015+.05*np.linalg.norm(g, axis=1))
        empty = simulate_diffraction_experiment([[1, 0, 0]], [[0, 0, 1]], .0251, 0, include_sphere=False)
        self.assertEqual(empty[1].shape, (0, 3))

    def test_threshold_example_111_333(self):
        basis = reciprocal_basis(CELL)
        radius111 = np.linalg.norm(np.array([1, 1, 1]) @ basis)
        g = np.array([[1, 1, 1], [3, 3, 3]]) @ basis
        _, _, thresholds = ewald_association(g, .0251, .01, .04/(2*radius111), radius111)
        np.testing.assert_allclose(thresholds, [.01, .05])

    def test_intensities_and_collisions(self):
        xy = np.array([[2, 2], [3, 2], [3, 2], [5, 0]])
        image, _, valid = rasterize_camera(xy, np.array([1000, 4.5, 2, 8]), 5, 0)
        self.assertEqual(image[2, 2], 1000)
        self.assertEqual(image[2, 3], 6.5)
        self.assertEqual(image.sum(), 1006.5)
        self.assertFalse(valid[-1])

    def test_notebook_disc_rasterization(self):
        xy = np.array([[5.8, 5.2]])
        image, pixels, valid = rasterize_camera(xy, [1000], 12, 3)
        yy, xx = np.mgrid[:12, :12]
        expected = ((xx-5)**2+(yy-5)**2 < 9) * 1000
        np.testing.assert_array_equal(image, expected)
        self.assertEqual(pixels.tolist(), [[5, 5]])
        with self.assertRaises(ValueError):
            rasterize_camera(xy, [1], 12, -1)

    def test_config_hkl_and_end_to_end(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = root/'cell.cfg'
            cfg.write_text('a=9.68934\nb=8.41686\nc=35.6672\nalpha=90\nbeta=89.2448\ngamma=90\nlambda / wavelength=0.0251\n')
            config = load_config(cfg)
            self.assertEqual(config['beta'], 89.2448)
            self.assertTrue(np.isfinite(reciprocal_basis(config)).all())
            file = root/'test.hkl'
            file.write_text('1 0 0 1000 0\n0 1 0 200.5 0\n0 0 0 0 0\n')
            hkl, intensity = load_hkl(file)
            np.testing.assert_equal(intensity, [1000, 200.5])
            cfg = dict(CELL, start_deg=0, stop_deg=90, step_deg=90, image_size=33, focal_length_px=1000, spot_radius_px=0,
                       excitation_error=.01, intensity_mode='hkl')
            frames = run_experiment(cfg, root/'raw', hkl_path=file)
            image = np.load(root/'raw/frame_00000.npy')
            self.assertEqual(image.max(), 1000)
            self.assertEqual(image.sum(), 1200.5)
            visualization = json.loads((root/'raw/visualization.json').read_text())
            self.assertEqual(visualization['vmax'], 1000)
            for index in range(2):
                with Image.open(root/f'raw/frame_{index:05d}.png') as preview:
                    self.assertEqual(preview.mode, 'L')
                    self.assertEqual(preview.size, (33, 33))
                    raw = np.load(root/f'raw/frame_{index:05d}.npy')
                    np.testing.assert_array_equal(np.asarray(preview), png_preview(raw, 1000))
            # The 200.5 reflection stays equally bright as the stronger spot disappears.
            self.assertEqual(np.array(Image.open(root/'raw/frame_00001.png')).max(),
                             int(png_preview(np.array([200.5]), 1000)[0]))
            self.assertEqual(len(frames), 2)
            np.testing.assert_array_equal(np.asarray(Image.open(root/'raw/frame_00000.tif')), image.astype(np.float32))
            intrinsic = json.loads((root/'raw/intrinsics.json').read_text())
            extrinsics = json.loads((root/'raw/extrinsics.json').read_text())
            for frame_index in range(2):
                with (root/f'raw/frame_{frame_index:05d}.csv').open() as fp:
                    records = list(csv.DictReader(fp))
                points = np.array([[int(row[k]) for k in ('h', 'k', 'l')] for row in records]) @ reciprocal_basis(CELL)
                xy, _, _ = project_camera(points, intrinsic, extrinsics[frame_index])
                np.testing.assert_allclose(xy, [[float(r['x']), float(r['y'])] for r in records])
            lattice, selected, angles, info = frame_points(root/'raw', 1)
            np.testing.assert_allclose(angles, [90])
            np.testing.assert_allclose(selected, [[0, .1, 0]], atol=1e-15)
            self.assertEqual(lattice.shape, (2, 3))
            self.assertEqual(info['frame'], 1)
            with self.assertRaises(ValueError):
                frame_points(root/'raw', -1)
            self.assertEqual(frames[1]['reflections_on_detector'], 1)
            self.assertEqual(json.loads((root/'raw/config.json').read_text())['intensity_mode'], 'hkl')
            run_experiment(cfg, root/'constant', hkl_path=file, intensity_mode='constant')
            self.assertEqual(np.load(root/'constant/frame_00000.npy').sum(), 2000)
            with self.assertRaises(ValueError):
                run_experiment(cfg, root/'raw', hkl_path=file)
            file.write_text('1 0 0 5\n1 0 0 9\n')
            with self.assertRaisesRegex(ValueError, 'duplicate'):
                load_hkl(file)
            self.assertEqual(load_hkl(file, 'mean')[1][0], 7)

    def test_skew_cell_complete_enumeration(self):
        basis = reciprocal_basis(dict(CELL, gamma=25))
        generated = set(map(tuple, generate_hkl(basis, 2)))
        brute = { (h,k,l) for h in range(-7,8) for k in range(-7,8) for l in range(-7,8)
                 if 0 < np.linalg.norm(np.array([h,k,l]) @ basis) <= .5 }
        self.assertEqual(generated, brute)

    def test_invalid_inputs(self):
        for cfg in (dict(CELL, a=0), dict(CELL, gamma=180), dict(CELL, alpha=10, beta=10, gamma=170)):
            with self.assertRaises(ValueError):
                reciprocal_basis(cfg)
        with self.assertRaises(ValueError):
            ewald_association([], 0, .01)


if __name__ == '__main__':
    unittest.main()
