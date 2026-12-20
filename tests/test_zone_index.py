import tempfile
import unittest
from pathlib import Path

import numpy as np

from diffraction.images import detect_peaks
from diffraction.zone_index import find_layers, lift, project, reconstruct
from scipy.spatial.transform import Rotation
from simulation.rotation_experiment import reciprocal_basis, run_experiment


class ZoneIndexTest(unittest.TestCase):
    def test_on_shell_round_trip(self):
        xy = np.array([[256,256],[380,211],[65,376]], dtype=float)
        q = lift(xy,11000,[256,256],.0251)
        np.testing.assert_array_equal(q[0],np.zeros(3))
        np.testing.assert_allclose(np.linalg.norm(q-[0,0,1/.0251],axis=1),1/.0251)
        np.testing.assert_allclose(project(q,11000,[256,256],.0251),xy)

    def test_two_interleaved_layers_do_not_share_neighbors(self):
        ij = np.array([(i,j) for i in range(-2,3) for j in range(-2,3) if (i,j)!=(0,0)])
        front = np.column_stack((ij * [.087,.102],np.zeros(len(ij))))
        back = front + [.038,.033,.019]
        q = np.stack((front,back),axis=1).reshape(-1,3)
        labels = np.tile([0,1],len(ij))
        layers = find_layers(q,.003,.004)
        self.assertEqual(len(layers),2)
        self.assertAlmostEqual(layers[0].offset,0.)
        self.assertEqual(sum(len(l.members) for l in layers),len(q))
        self.assertEqual({int(labels[l.members[0]]) for l in layers},{0,1})
        for l in layers:
            self.assertEqual(len(set(labels[l.members])),1)

    def test_rotation_series_holdout_and_equivalent_cell(self):
        cfg = dict(a=9.68934,b=8.41686,c=15.6672,alpha=90,beta=86.2448,gamma=90,
                   wavelength=.0251,resolution=1.6,start_deg=-60,stop_deg=60,step_deg=2,
                   excitation_error=.018,image_size=512,focal_length_px=11000.,spot_radius_px=1)
        with tempfile.TemporaryDirectory() as d:
            run_experiment(cfg,d)
            config = dict(image_size=512,principal_point_px=[256,256],max_peaks=250,peak_min_distance=2)
            px = [detect_peaks(np.load(f),config)[:,:2].astype(float)
                  for f in sorted(Path(d).glob('frame_*.npy'))]
        rots = Rotation.from_rotvec(np.deg2rad(2*np.arange(len(px)))[:, None]*[0, 1, 0]).as_matrix()
        cal = dict(wavelength=.0251,focal=11000.,center=np.array([256,256]),resolution=1.6,
                   shell=.018,slope=0.,size=512)
        ans = reconstruct(px,rots,cal,holdout=5)
        self.assertEqual(len(ans['holdout_indices']),12)
        self.assertFalse(any(ans['frames'][i]['layers'] for i in ans['holdout_indices']))
        self.assertGreater(ans['holdout']['recall'],.95)
        self.assertLess(ans['holdout']['rmse_px'],1.)
        truth = reciprocal_basis(cfg) @ Rotation.from_euler('y',-60,degrees=True).as_matrix().T
        U = ans['reciprocal_basis_inv_angstrom'] @ np.linalg.inv(truth)
        np.testing.assert_allclose(U,np.rint(U),atol=.008)
        self.assertEqual(abs(round(np.linalg.det(np.rint(U)))),1)
        np.testing.assert_allclose(ans['direct_basis_angstrom'] @ ans['reciprocal_basis_inv_angstrom'].T,np.eye(3),atol=1e-10)


if __name__ == '__main__':
    unittest.main()
