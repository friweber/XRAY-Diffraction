import unittest
import numpy as np
from xray_diffraction import lattice, rsm

class TestXRayDiffraction(unittest.TestCase):

    def test_create_lattice_bcc(self):
        a0 = 3.0
        n_cells = 2
        pts = lattice.create_lattice('bcc', a0, n_cells)
        # n_cells=2 creates a 2x2x2 grid of origins (0, 1).
        # Corners: 2*2*2 = 8 atoms.
        # Body centers: 8 atoms (one for each corner origin).
        # Total = 16 atoms.
        self.assertEqual(len(pts), 16)
        self.assertEqual(pts.shape[1], 3)

    def test_create_lattice_fcc(self):
        a0 = 3.0
        n_cells = 2
        pts = lattice.create_lattice('fcc', a0, n_cells)
        # Corners: 8.
        # Face centers (3 types): 8 * 3 = 24.
        # Total = 32.
        self.assertEqual(len(pts), 32)
        self.assertEqual(pts.shape[1], 3)

    def test_rsm_numpy_backend(self):
        a0 = 3.5
        n_cells = 2
        pts = lattice.create_lattice('bcc', a0, n_cells)
        hkl_center = (1, 0, 0)
        
        # Small resolution for speed
        intensities, axes = rsm.calculate_rsm(
            pts, hkl_center, a0, span=0.1, res=10, backend='numpy'
        )
        self.assertEqual(intensities.shape, (10, 10, 10))
        self.assertEqual(len(axes), 3)

    def test_rsm_auto_backend(self):
        a0 = 3.5
        n_cells = 2
        pts = lattice.create_lattice('bcc', a0, n_cells)
        hkl_center = (1, 0, 0)
        
        # Should define backend automatically
        intensities, axes = rsm.calculate_rsm(
            pts, hkl_center, a0, span=0.1, res=10, backend='auto'
        )
        self.assertEqual(intensities.shape, (10, 10, 10))

if __name__ == '__main__':
    unittest.main()
