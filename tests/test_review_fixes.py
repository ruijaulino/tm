import unittest

import numpy as np
import pandas as pd

import tm
from tm.base.rolling import predictive_rollcov
from tm.evaluation.paths import portfolio_report


class ReviewTests(unittest.TestCase):
    def test_covariance_scales_after_warmup(self):
        for value in (0., 9e-6, 1.1e-5):
            y = np.tile([value, -2 * value], (8, 1))
            for scale in (1., 10.):
                cov = predictive_rollcov(scale * y, np.ones(2))
                np.testing.assert_array_equal(cov[0], np.eye(2))
                np.testing.assert_allclose(cov[-1], scale**2 * np.outer(y[0], y[0]), atol=0.)

    def test_independent_models(self):
        shared = tm.Model(tm.base.LinearRegression())
        models = tm.ModelSet(sw_method="eq", sw_signed=False)
        models.add("a", shared)
        with self.assertRaisesRegex(ValueError, "copy"):
            models.add("b", shared)
        models.add("b", shared.copy())
        x = np.arange(60.)
        ds = tm.Dataset()
        for key, sign in zip(models, [1., -1.]):
            ds.add(key, pd.DataFrame({"y1": sign*x, "x1": x}, index=pd.bdate_range("2020", periods=60)))
        models.estimate(ds)
        np.testing.assert_allclose([models[k].base_model.w[1] for k in models], [1., -1.])

    def test_carried_position_uses_shared_return(self):
        ds = tm.Dataset()
        dates = pd.bdate_range("2020", periods=3)
        for key, indices, weight in [("a", [0, 2], 1.), ("b", [0, 1, 2], -0.5)]:
            ds.add(key, pd.DataFrame({"y1": [.01] * len(indices)}, index=dates[indices]))
            ds[key].w[:] = weight
            ds[key].s[:] = weight * .01
            ds[key].evaluated[:] = True
        report = portfolio_report(ds, net_assets=True, resample_to=None)
        np.testing.assert_allclose(report["returns"], .005)
        np.testing.assert_allclose(report["net"], .5)

    def test_sparse_bootstrap_and_resolution(self):
        result = tm.validate_strategy([0.] * 19 + [.01], n_boot=100, block_size=1, seed=2)
        self.assertEqual(result.status, "inconclusive")
        self.assertFalse(result.accepted)
        self.assertAlmostEqual(result.discarded_fraction, .34)
        y = np.linspace(.001, .01, 50)
        unresolved = tm.validate_strategy(y, n_boot=100, block_size=1, seed=2)
        self.assertEqual(unresolved.status, "inconclusive")
        resolved = tm.validate_strategy(y, n_boot=200, block_size=1, alpha_n=1, seed=2)
        self.assertEqual(resolved.status, "accepted")
        rejected = tm.validate_strategy(-y, n_boot=200, block_size=1, alpha_n=1, seed=2)
        self.assertEqual(rejected.status, "rejected")

    def test_covariance_and_scaling_contracts(self):
        optimal = tm.Optimal()
        mu = np.array([[1., -1.]])
        for bad in ([[1., 2.], [2., 1.]], [[1., .5], [0., 1.]]):
            with self.assertRaises(ValueError):
                optimal.get_weight(mu, np.array([bad]))
        rng = np.random.default_rng(42)
        y = rng.normal(size=(120, 2)) * [.01, .1]
        data = tm.Data.from_df(pd.DataFrame(y, columns=["y1", "y2"], index=pd.bdate_range("2020", periods=120)))
        model = tm.Model(tm.base.RollingInverseMultivariateVolatility()).estimate(data)
        model.evaluate(data)
        self.assertTrue(data.valid.all())
        data.y[-1] = tm.Y_LIVE_VALUE
        np.testing.assert_allclose(model.live(data), data.w[-1])
