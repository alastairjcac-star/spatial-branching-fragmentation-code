"""Numerical checks for the direct solution of Harris's first moments."""

import unittest

import numpy as np

from harris_pde import solve_threshold


class TestHarrisPDE(unittest.TestCase):
    def test_photon_conversion_without_electron_radiation(self):
        theta = 0.17
        gamma0 = 1.3
        lengths = [0, 0.15, 0.15, 1.7]
        counts = solve_threshold(theta, lengths, mu=0, gamma0=gamma0, cells=16, max_step=0.01)
        survival = np.exp(-gamma0 * np.array(lengths))
        np.testing.assert_allclose(counts[:, 0, 0], 1)
        np.testing.assert_allclose(counts[:, 0, 1], 0, atol=1e-12)
        np.testing.assert_allclose(counts[:, 1, 0], 2 * (1 - theta) * (1 - survival), atol=1e-9)
        np.testing.assert_allclose(counts[:, 1, 1], survival, atol=1e-9)

    def test_singular_electron_term_and_type_coupling(self):
        # Independent Mellin inversion of the continuous equations at theta=0.1, ell=1.
        expected = np.array([[1.30262097, 1.09751265], [1.03178030, 0.92335336]])
        coarse = solve_threshold(0.1, [1.0], mu=1, gamma0=1, cells=128)[0]
        fine = solve_threshold(0.1, [1.0], mu=1, gamma0=1, cells=256)[0]
        np.testing.assert_allclose(fine, expected, rtol=0, atol=0.002)
        self.assertLess(np.max(abs(fine - expected)), 0.55 * np.max(abs(coarse - expected)))


if __name__ == "__main__":
    unittest.main()
