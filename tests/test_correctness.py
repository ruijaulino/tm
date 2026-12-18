"""Regression, portfolio, temporal, and numerical reference checks."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import tm
from tm.models import estimators
from tm.allocation.portfolio import compute_sw
from tm.evaluation.bootstrap import block_bootstrap_sharpe
from tm.evaluation.paths import portfolio_report
from tm.models.model_set import compute_oos_statistics
from tm.research.lin_models_search import linreg_ensemble
from tm.transforms import ScaleTransform


# Generate a reproducible dated frame for the test fixtures.
def frame(n=160, seed=7):
    rng = np.random.default_rng(seed)
    x, z, noise = rng.normal(size=(3, n))
    return pd.DataFrame({"y1": .01*x + .004*noise, "x1": x, "x2": z},
                        index=pd.bdate_range("2020-01-01", periods=n))


# Construct the model used by the test fixture.
def model():
    return tm.Model(estimators.LinearRegression())


# Build the test dataset from its component series.
def dataset():
    ds = tm.Dataset()
    ds.add("a", frame())
    ds.add("b", frame(seed=8)[["y1", "x2", "x1"]])
    return ds


class ModelTests(unittest.TestCase):
    def test_normalize_adjusted_strategy_weights(self):
        for factors, expected in [((1., 3.), (.25, .75)), ((0., 0.), (0., 0.))]:
            with self.subTest(factors=factors):
                group = tm.ModelSet(model=model(), sw_method="eq", sw_signed=False,
                                    sw_multipliers=dict(zip(("a", "b"), factors)))
                group.estimate(dataset())
                np.testing.assert_allclose([group.sw["a"], group.sw["b"]], expected)

    # Check pool is independent and aligned.
    def test_pool_is_independent_and_aligned(self):
        for config in (dict(model=model()), dict(models_map=[
                {"model": model(), "apply_to": ["a", "b"]}])):
            ds = dataset()
            original = ds.copy()
            group = tm.ModelSet(**config, sw_method="eq", sw_signed=False)
            group.estimate(ds)
            f = pd.concat([frame(), frame(seed=8)])
            design = np.column_stack((np.ones(len(f)), f[["x1", "x2"]]))
            expected = np.linalg.lstsq(design, f.y1, rcond=None)[0]
            for key in ds:
                pd.testing.assert_frame_equal(ds[key].to_df(), original[key].to_df())
                np.testing.assert_allclose(group[key].base_model.w, expected)
                self.assertEqual(group.sw[key], .5)
            group.evaluate(ds)
            self.assertTrue(ds["b"].valid.all())

    # Check incompatible pool.
    def test_incompatible_pool(self):
        ds = dataset()
        ds.add("b", frame().drop(columns="x2"))
        with self.assertRaises(ValueError):
            tm.ModelSet(model=model(), sw_signed=False).estimate(ds)

    # Check seeded nested validation.
    def test_seeded_nested_validation(self):
        group = tm.ModelSet(sw_method="sr", inner_cv_params={"burn_fraction": .3})
        group.add("a", model())
        group.add("b", model())
        first, second = [tm.cvbt(dataset(), group, n_paths=2, seed=12) for _ in range(2)]
        for a, b in zip(first, second):
            for key in a:
                np.testing.assert_array_equal(a[key].sw, b[key].sw)
                np.testing.assert_array_equal(a[key].s, b[key].s)
        self.assertFalse(np.array_equal(first[0]["a"].s, first[1]["a"].s))

    # Check skipped rows and minimum.
    def test_skipped_rows_and_minimum(self):
        ds = dataset()
        for d in ds.values():
            d.s[:] = 99
        group = tm.ModelSet(model=model(), sw_method="eq")
        stats = compute_oos_statistics(True, ds, group, seq_path=True, seed=13)
        self.assertEqual(stats["a"]["n"], 80)
        self.assertLess(abs(stats["a"]["mean"]), .1)
        with self.assertWarns(RuntimeWarning):
            stats = compute_oos_statistics(True, ds, group, min_points_oos=81,
                                           seq_path=True, seed=13)
        self.assertEqual(stats["a"]["mean"], 0.)

    # Check serialization.
    def test_serialization(self):
        group = tm.ModelSet(model=model(), sw_signed=False).estimate(dataset())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pkl"
            group.save(path)
            loaded = tm.load_model(path)
        a, b = group.evaluate(dataset()), loaded.evaluate(dataset())
        for key in a:
            np.testing.assert_equal(a[key].w, b[key].w)

    # Check constant features.
    def test_constant_features(self):
        for demean in (True, False):
            x = np.ones((100, 1))
            transform = ScaleTransform(demean=demean)
            transform.estimate(x)
            self.assertTrue(np.isfinite(transform.transform(x)).all())
            np.testing.assert_equal(transform.inverse_transform(transform.transform(x)), x)

    # Check invalid inputs.
    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            tm.Data.from_df(frame().assign(x1=np.inf))
        with self.assertRaises(ValueError):
            tm.Data(np.arange(4), np.ones((4, 1)), x=np.ones((3, 1)))
        for args in ({"phi": 1.}, {"lag": -1}, {"min_points": -2}):
            with self.assertRaises(ValueError):
                estimators.RollingMean(**args)

    # Check state shrinkage and effective size.
    def test_state_shrinkage_and_effective_size(self):
        state = estimators.StateModel(min_points=2, shrinkage=2, fallback_mean=-1,
                                   min_effective_points=1.5, use_var=True)
        state.estimate([1, 1, 5, 5], ["a","a","b","b"], v=[1, 1, 1, 100])
        np.testing.assert_allclose(state.posterior_predictive(["a", "b", "c"])[0], [2, -1, -1])
        with self.assertRaises(ValueError):
            state.posterior_predictive([None])

    # Check sequence isolation.
    def test_sequence_isolation(self):
        y = np.random.default_rng(42).normal(size=(140, 1))
        ids = np.repeat([0, 1], 70)
        for estimator in [estimators.RollingMean(), estimators.RollingPrecisionWeightedMean(),
                          estimators.RollingCovariance(estimators.RollingMean()),
                          estimators.RollingInverseVolatility(),
                          estimators.RollingInverseMultivariateVolatility()]:
            full = estimator.posterior_predictive(y=y, msidx=ids)
            isolated = estimator.posterior_predictive(y=y[70:])
            for a, b in zip(full, isolated):
                np.testing.assert_allclose(a[70:], b)

    # Check short live history.
    def test_short_live_history(self):
        data = tm.Data.from_df(frame(40))
        m = tm.Model(estimators.RollingPrecisionWeightedMean()).estimate(data)
        m.evaluate(data)
        data.y[-1] = tm.Y_LIVE_VALUE
        np.testing.assert_allclose(m.live(data), data.w[-1])

    # Check research inputs unchanged.
    def test_research_inputs_unchanged(self):
        y = np.arange(20.)
        y[1] = np.nan
        original = y.copy()
        s, count = linreg_ensemble(np.ones(20), y)
        np.testing.assert_equal(y, original)
        self.assertTrue(np.isfinite(s).all())
        self.assertEqual(count, 19)


class NumericalTests(unittest.TestCase):
    # Check posterior against precision matrix.
    def test_posterior_against_precision_matrix(self):
        f = frame()
        x, y = f[["x1","x2"]].values, f.y1.values
        design = np.column_stack((np.ones(len(f)), x))
        v = np.linspace(.7, 1.2, len(f))
        for prior in ("ols", "ridge", "ard"):
            reg = estimators.BayesianLinearRegression(prior=prior, standardize=False).fit(x, y, v)
            penalty = np.zeros(3)
            if prior != "ols":
                penalty[1:] = reg.a
            precision = reg.b * (design.T / v) @ design + np.diag(penalty)
            cov = np.linalg.inv(precision)
            weights = cov @ (reg.b * design.T @ (y/v))
            np.testing.assert_allclose(reg.w, weights, atol=1e-10)
            np.testing.assert_allclose(reg.S, cov, atol=1e-10)
            m, variance = reg.posterior_predictive(x, v=v)
            np.testing.assert_allclose(m, design @ weights, atol=1e-10)
            np.testing.assert_allclose(variance, v/reg.b + ((design @ cov)*design).sum(axis=1))

    # Check rank deficient and wide.
    def test_rank_deficient_and_wide(self):
        x = np.ones((12, 20))
        y = np.arange(12.)
        with self.assertRaises(ValueError):
            estimators.BayesianLinearRegression(prior="ols").fit(x, y)
        model = estimators.BayesianLinearRegression().fit(x, y)
        self.assertTrue(np.isfinite(model.predict(x)).all())

    # Check allocation refit.
    def test_allocation_refit(self):
        mu = np.linspace(-1., 1., 120)[:, None]
        cov = np.ones((len(mu), 1, 1))
        a = tm.Optimal(demean=True).estimate(.001*mu, cov).estimate(mu, cov)
        b = tm.Optimal(demean=True).estimate(mu, cov)
        np.testing.assert_equal(a.get_weight(mu, cov), b.get_weight(mu, cov))
        a.estimate(mu[:5], cov[:5])
        self.assertIsNone(a.quantiles)
        self.assertIsNone(a.w_mean)

    # Check singular risk and scaling.
    def test_singular_risk_and_scaling(self):
        alloc = tm.Optimal()
        m, c = np.ones((1, 2)), np.ones((1, 2, 2))
        np.testing.assert_allclose(alloc.get_weight(m, c), .5, atol=.00011)
        alloc.set_external_multiplier(0.)
        np.testing.assert_equal(alloc.get_weight(m, c), np.zeros_like(m))
        with self.assertRaises(ValueError):
            alloc.get_weight(m * np.nan, c)
        flat = tm.Data.from_df(frame().assign(y1=0.))
        tm.Model(estimators.ConstantRegression()).estimate(flat).evaluate(flat)
        np.testing.assert_equal(flat.w, np.zeros_like(flat.w))

    # Check portfolio scoring.
    def test_portfolio_scoring(self):
        stats = {"a": dict(mean=1., std=1., var=1., k=2.),
                 "b": dict(mean=1., std=2., var=4., k=1.)}
        for method, expected in (("eq", .5), ("k", 2/3), ("iv", 2/3), ("sr", 2/3), ("g", .8)):
            sw = compute_sw(stats, stats, method, True, {"a": 1., "b": 1.}, 1.)
            self.assertAlmostEqual(sw["a"], expected)


class EvaluationTests(unittest.TestCase):
    # Check allocation turnover and netting.
    def test_allocation_turnover_and_netting(self):
        ds = dataset()
        for key, sign in zip(ds, (1., -1.)):
            d = ds[key]
            d.evaluated[:] = True
            d.w[:] = sign
            d.sw[:] = .8
            d.sw[0] = .2
        report = portfolio_report(ds, .01, True, resample_to=None)
        np.testing.assert_allclose(report["fees"].iloc[:3], [0., .012, 0.])
        np.testing.assert_allclose(report["net"], 0.)
        self.assertAlmostEqual(report["gross"].iloc[1], 1.6)
        with self.assertRaisesRegex(ValueError, "Conflicting returns"):
            portfolio_report(ds, .01, True, net_assets=True)
        ds["b"].y[:] = ds["a"].y
        netted = portfolio_report(ds, .01, True, net_assets=True)
        np.testing.assert_allclose(netted["fees"], 0.)
        np.testing.assert_allclose(netted["gross"], 0.)

    # Check window mask and seed.
    def test_window_mask_and_seed(self):
        paths = tm.cvbt(tm.Data.from_df(frame()), model(), seq_path=True, n_paths=2, seed=42)
        d = paths[0]["data"]
        self.assertFalse(d.evaluated[:40].any())
        d.s[:40] = 100
        dates = d.index()
        for process in (paths.post_process, paths.portfolio_post_process):
            out = process(start_date=dates[10], end_date=dates[90], view=False, seed=1)
            self.assertEqual(list(out.index), list(dates[40:91]))
            self.assertEqual(list(paths.summary.n), [51, 51])
            self.assertEqual(paths.validation.n, 51)

    # Check bootstrap edge cases.
    def test_bootstrap_edge_cases(self):
        y = np.random.default_rng(15).normal(size=100)
        np.testing.assert_equal(block_bootstrap_sharpe(y, seed=17),
                                block_bootstrap_sharpe(y, seed=17))
        result = tm.validate_strategy(np.zeros(50))
        self.assertFalse(result.accepted)
        self.assertEqual(result.valid_draws, 0)
        self.assertTrue(np.isnan(result.sharpe))
        with self.assertRaises(ValueError):
            block_bootstrap_sharpe(y, block_size=101)
