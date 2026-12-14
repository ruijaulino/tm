import unittest

import numpy as np
import pandas as pd

import tm
from tm.models import estimators
from tm.models.estimators.rolling import predictive_rollcov
from tm.evaluation.paths import portfolio_report
from tm.transforms import DemeanTransform, ScaleTransform, Transforms


class ReviewTests(unittest.TestCase):
    # Check transform assigned after construction preserves input.
    def test_transform_assigned_after_construction_preserves_input(self):
        data = tm.Data(np.arange(2), np.array([[1.], [3.]]))
        transforms = Transforms()
        transforms.y_transform = DemeanTransform()
        transforms.estimate(data)

        result = transforms.transform(data)

        np.testing.assert_array_equal(data.y, [[1.], [3.]])
        np.testing.assert_array_equal(result.y, [[-1.], [1.]])
        self.assertIsNot(result, data)

    # Check history indices at sequence boundary.
    def test_history_indices_at_sequence_boundary(self):
        data = tm.Data(np.arange(5), np.arange(5.)[:, None], msidx=[0, 0, 1, 1, 1])
        for idx, expected in [(-1, [2, 3, 4]), (-4, [0, 1]), (None, [2, 3, 4])]:
            np.testing.assert_array_equal(data.at(idx).y[:, 0], expected)
            np.testing.assert_array_equal(data.input_at(idx)["y"][:, 0], expected)
        for lookup in (data.at, data.input_at):
            with self.assertRaises(IndexError):
                lookup(data.n)

    # Check dataset copy preserves folds.
    def test_dataset_copy_preserves_folds(self):
        ds = tm.Dataset()
        ds.add("a", tm.Data(np.arange(10), np.arange(10.)[:, None]))
        ds.split_ts(2)
        cloned = ds.copy()
        _, test = cloned.split(0, min_burn_points=0, burn_fraction=0)
        np.testing.assert_array_equal(test["a"].ts, np.arange(5))
        self.assertIsNot(cloned.folds_ts, ds.folds_ts)

    # Check components are owned by each strategy.
    def test_components_are_owned_by_each_strategy(self):
        estimator = estimators.LinearRegression()
        allocation = tm.Optimal()
        transforms = Transforms(x_transform=ScaleTransform())
        group = tm.ModelSet(sw_method="eq", sw_signed=False)
        ds = tm.Dataset()
        x = np.arange(60.)
        for key, sign, scale in (("a", 1, 1), ("b", -1, 3)):
            group.add(key, tm.Model(estimator, transforms, allocation))
            ds.add(key, pd.DataFrame({"y1": sign*x, "x1": scale*x},
                                     index=pd.bdate_range("2020", periods=len(x))))
        group.estimate(ds)
        for key, sign, scale in (("a", 1, 1), ("b", -1, 3)):
            member = group[key]
            np.testing.assert_allclose(member.base_model.w[1], sign*x.std())
            np.testing.assert_allclose(member.transforms.x_transform.scale, scale*x.std())
        group["a"].set_external_multiplier(0.)
        self.assertEqual(group["b"].allocation.external_multiplier, 1.)

    # Check flat asset does not change other positions.
    def test_flat_asset_does_not_change_other_positions(self):
        rng = np.random.default_rng(42)
        y = rng.normal(0., .01, 160)
        frame = pd.DataFrame({"y1": np.zeros_like(y), "y2": y},
                             index=pd.bdate_range("2020", periods=len(y)))
        # Fit ReviewTests to the supplied observations.
        def fit(columns):
            data = tm.Data.from_df(frame[columns])
            model = tm.Model(estimators.RollingInverseMultivariateVolatility(),
                             allocation=tm.Optimal(demean=True)).estimate(data)
            model.evaluate(data)
            return model, data
        full, both = fit(["y1", "y2"])
        single, one = fit(["y2"])
        np.testing.assert_allclose(both.w[:, 0], 0.)
        np.testing.assert_allclose(both.w[:, 1], one.w[:, 0], atol=1e-4)
        self.assertAlmostEqual(full.k, single.k)
        self.assertTrue(np.any(one.w != 0))
        frame.loc[frame.index[-1], "y1"] = .01
        frame.loc[frame.index[-1] + pd.offsets.BDay(), :] = tm.Y_LIVE_VALUE
        self.assertGreater(full.live(tm.Data.from_df(frame))[0], 0.)

    # Check inverse volatility rejects target scaling.
    def test_inverse_volatility_rejects_target_scaling(self):
        data = tm.Data.from_df(pd.DataFrame({"y1": np.arange(60.)},
                                             index=pd.bdate_range("2020", periods=60)))
        for estimator in (estimators.RollingInverseVolatility(),
                          estimators.RollingInverseMultivariateVolatility()):
            model = tm.Model(estimator, Transforms(y_transform=ScaleTransform()))
            with self.assertRaisesRegex(ValueError, "target transform"):
                model.estimate(data)
            model.set_transforms(Transforms())
            model.estimate(data)
            model.set_transforms(Transforms(y_transform=ScaleTransform()))
            with self.assertRaisesRegex(ValueError, "target transform"):
                model.evaluate(data)

    # Check covariance scales after warmup.
    def test_covariance_scales_after_warmup(self):
        for value in (0., 9e-6, 1.1e-5):
            y = np.tile([value, -2 * value], (8, 1))
            for scale in (1., 10.):
                cov = predictive_rollcov(scale * y, np.ones(2))
                np.testing.assert_array_equal(cov[0], np.eye(2))
                np.testing.assert_allclose(cov[-1], scale**2 * np.outer(y[0], y[0]), atol=0.)

    # Check independent models.
    def test_independent_models(self):
        shared = tm.Model(estimators.LinearRegression())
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

    # Check carried position uses shared return.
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

    # Check friday cutoff keeps entry trade and excludes weekend.
    def test_friday_cutoff_keeps_entry_trade_and_excludes_weekend(self):
        ds = tm.Dataset()
        dates = pd.date_range("2020-01-02", periods=4)
        ds.add("a", pd.DataFrame({"y1": [.1] * 4}, index=dates))
        data = ds["a"]
        data.w[:, 0] = [1., 3., 4., 5.]
        data.s[:] = data.w[:, 0] * .1
        data.evaluated[:] = True
        report = portfolio_report(ds, .01, True, start_date=dates[1], end_date=dates[1])
        np.testing.assert_allclose(report["fees"], [.02])
        np.testing.assert_allclose(report["returns"], [.28])
        np.testing.assert_allclose(report["gross"], [3.])

    # Check default validation can accept.
    def test_default_validation_can_accept(self):
        returns = np.random.default_rng(42).uniform(.01, .02, 100)
        result = tm.validate_strategy(returns, seed=2)
        self.assertEqual(result.status, "accepted")

    # Check sparse bootstrap and resolution.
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

    # Check covariance and scaling contracts.
    def test_covariance_and_scaling_contracts(self):
        optimal = tm.Optimal()
        mu = np.array([[1., -1.]])
        for bad in ([[1., 2.], [2., 1.]], [[1., .5], [0., 1.]]):
            with self.assertRaises(ValueError):
                optimal.get_weight(mu, np.array([bad]))
        rng = np.random.default_rng(42)
        y = rng.normal(size=(120, 2)) * [.01, .1]
        data = tm.Data.from_df(pd.DataFrame(y, columns=["y1", "y2"], index=pd.bdate_range("2020", periods=120)))
        model = tm.Model(estimators.RollingInverseMultivariateVolatility()).estimate(data)
        model.evaluate(data)
        self.assertTrue(data.valid.all())
        data.y[-1] = tm.Y_LIVE_VALUE
        np.testing.assert_allclose(model.live(data), data.w[-1])
