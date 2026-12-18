import unittest

import numpy as np
from tm import Optimal
from experiments.inverse_volatility import compare, demo_prices


class NormalizationTests(unittest.TestCase):
    def test_scale_excludes_inactive_dates(self):
        mu = np.tile([[0., 0.], [1., 2.], [3., 4.]], (30, 1))
        cov = np.tile(np.eye(2), (len(mu), 1, 1))
        for mode, expected in [("std", 2), ("mean", 5), ("rms", np.sqrt(29))]:
            alloc = Optimal(normalization=mode).estimate(mu, cov, active=mu != 0)
            self.assertAlmostEqual(alloc.k, 3 * expected)
        self.assertEqual(Optimal().normalization, "std")
        with self.assertRaises(ValueError):
            Optimal(normalization="unknown")

    def test_persistent_exposure_and_old_state(self):
        mu = np.full((60, 1), 12.)
        cov = np.ones((60, 1, 1))
        for mode in ("mean", "rms"):
            alloc = Optimal(normalization=mode).estimate(mu, cov)
            self.assertEqual(alloc.k, 36.)
        state = vars(alloc).copy()
        del state["normalization"]
        alloc = Optimal.__new__(Optimal)
        alloc.__setstate__(state)
        self.assertEqual(alloc.normalization, "std")
        self.assertEqual(alloc.estimate(mu, cov).k, 1.)

    def test_matched_portfolios(self):
        stats, net, weights = compare(demo_prices(), lag=1, sequential=True)
        self.assertTrue(np.isfinite(net.to_numpy()).all())
        for mode in ("mean", "rms"):
            self.assertLess(stats.loc[mode + "_uni", "share_L1"], .005)
            self.assertEqual(stats.loc[mode + "_uni", "cap_fraction"], 0)
        self.assertGreater(stats.loc["std_uni", "cap_fraction"], .9)
