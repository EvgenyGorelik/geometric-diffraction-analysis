"""Verify the display uses the same reciprocal sites as the diffraction fit."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from diffraction.lattice_scene import LatticeScene, view_coordinates
from diffraction.zone_index import _predictions, score_frames


class LatticeViewTest(unittest.TestCase):
    def test_exact_assignments_in_fixed_crystal_coordinates(self):
        basis = np.diag([.10, .12, .17])
        cal = dict(wavelength=.0251, focal=20000., center=np.array([256., 256.]),
                   resolution=2., shell=.006, slope=.02, size=512)
        rotations = Rotation.from_rotvec([[0., 0., 0.], [0., np.deg2rad(18.), 0.]]).as_matrix()
        observations = []
        for rotation in rotations:
            _, predicted = _predictions(basis, rotation, cal)
            self.assertGreater(len(predicted), 4)
            observations.append(predicted[::3])
        reports = score_frames(basis, rotations, observations, cal, 1.)
        scene = LatticeScene(dict(reciprocal_basis_inv_angstrom=basis, calibration=cal,
                                  orientations=rotations, frames=reports))
        self.assertNotEqual(set(map(tuple, reports[0]["hkl"])), set(map(tuple, reports[1]["hkl"])))
        for i, report in enumerate(reports):
            unmatched, matched = scene.frame_sites(i)
            np.testing.assert_allclose(matched, report["hkl"] @ basis)
            self.assertEqual(len(unmatched)+len(matched), report["predicted"])
            self.assertFalse(set(map(tuple, unmatched)) & set(map(tuple, matched)))

    def test_rotation_preserves_3d_scale(self):
        points = np.array([[.2, .4, -.1], [-.3, .2, .5]])
        rotated = view_coordinates(points, .3, -.65)
        np.testing.assert_allclose(np.linalg.norm(rotated, axis=1), np.linalg.norm(points, axis=1))
        self.assertFalse(np.allclose(rotated[:, :2], points[:, :2]))


if __name__ == "__main__":
    unittest.main()
