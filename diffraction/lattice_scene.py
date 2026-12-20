"""Reciprocal sites and camera-independent coordinates for the lattice viewer."""
import numpy as np

from diffraction.zone_index import _predictions, generate_hkl

MAX_BACKGROUND = 5000


class LatticeScene:
    """A fixed crystal coordinate system; frame selection only changes highlights."""

    def __init__(self, result):
        self.result = result
        self.basis = np.asarray(result["reciprocal_basis_inv_angstrom"], dtype=float)
        self.cal = result["calibration"]
        self.hkls = generate_hkl(self.basis, self.cal["resolution"])
        # Keep rendering responsive on dense scans, without sampling frame matches.
        count = min(MAX_BACKGROUND, len(self.hkls))
        rows = np.linspace(0, len(self.hkls)-1, count, dtype=int)
        self.background = self.hkls[rows] @ self.basis
        self.radius = 1. / self.cal["resolution"]

    def frame_sites(self, i):
        report = self.result["frames"][i]
        matched = np.asarray(report["hkl"], dtype=int).reshape(-1, 3)
        rotation = np.asarray(self.result["orientations"][i], dtype=float)
        predicted, _ = _predictions(self.basis, rotation, self.cal, self.hkls)
        found = set(map(tuple, matched))
        unmatched = np.asarray([h for h in predicted if tuple(h) not in found],
                               dtype=int).reshape(-1, 3)
        return unmatched @ self.basis, matched @ self.basis


def view_coordinates(points, azimuth, elevation):
    """Orthographic view; all axes use the same reciprocal-space scale."""
    ca, sa = np.cos(azimuth), np.sin(azimuth)
    ce, se = np.cos(elevation), np.sin(elevation)
    transform = np.array([[ca, sa, 0], [-sa*se, ca*se, ce], [sa*ce, -ca*ce, se]])
    return points @ transform.T
