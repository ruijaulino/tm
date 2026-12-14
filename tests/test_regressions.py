"""Run from the repository root with python -m pytest -q."""
import unittest
import numpy as np
import pandas as pd

import tm
from tm.models import estimators
from tm.containers import datetime_to_int, int_to_datetime
from tm.evaluation.costs import calculate_fees


def sample(n=12):
    return pd.DataFrame(
        {"y1": np.full(n, -0.02), "x1": np.ones(n), "x2": np.full(n, 2.)},
        index=pd.date_range("2020-01-01", periods=n, freq="D"),
    )


class FirstFeature:
    def estimate(self, **kwargs):
        pass

    def posterior_predictive(self, x, **kwargs):
        return x[:, :1], np.ones((len(x), 1, 1))


class Identity:
    def estimate(self, mu, cov):
        pass

    def get_weight(self, mu, cov, live=False):
        return mu[-1] if live else mu


def fitted(alpha=0):
    model = tm.Model(FirstFeature(), allocation=Identity(), performance_alpha=alpha)
    model.estimate(tm.Data.from_df(sample()))
    return model


class RegressionTests(unittest.TestCase):
    def test_microsecond_index(self):
        idx = sample().index.as_unit("us")
        self.assertEqual(datetime_to_int(idx)[0], 1577836800)
        self.assertTrue((int_to_datetime(datetime_to_int(idx)) == idx).all())

    def test_reject_unsorted(self):
        with self.assertRaises(ValueError):
            tm.Data.from_df(sample().iloc[::-1])

    def test_reject_colliding_seconds(self):
        df = sample(2)
        df.index = [df.index[0], df.index[0] + pd.Timedelta(milliseconds=1)]
        with self.assertRaises(ValueError):
            tm.Data.from_df(df)

    def test_reordered_features(self):
        data = tm.Data.from_df(sample()[["y1", "x2", "x1"]])
        fitted().evaluate(data)
        np.testing.assert_allclose(data.s, -0.02)

    def test_extra_feature(self):
        data = tm.Data.from_df(sample().assign(x3=3.))
        fitted().evaluate(data)
        np.testing.assert_allclose(data.w, 1.)

    def test_missing_feature(self):
        with self.assertRaises(ValueError):
            fitted().evaluate(tm.Data.from_df(sample().drop(columns="x2")))

    def test_live_feature_order(self):
        df = sample()[["y1", "x2", "x1"]]
        df.iloc[-1, 0] = tm.Y_LIVE_VALUE
        np.testing.assert_allclose(fitted().live(tm.Data.from_df(df)), [1.])

    def test_live_filter_uses_previous_losses(self):
        model = fitted(0.5)
        historical = model.evaluate(tm.Data.from_df(sample()))
        df = sample()
        df.iloc[-1, 0] = tm.Y_LIVE_VALUE
        np.testing.assert_allclose(model.live(tm.Data.from_df(df)), historical.w[-1])
        np.testing.assert_allclose(historical.w[-1], 0.)

    def test_live_filter_excludes_placeholder(self):
        df = sample(2).assign(y1=[0.02, tm.Y_LIVE_VALUE])
        np.testing.assert_allclose(fitted(0.5).live(tm.Data.from_df(df)), [1.])

    def test_invalid_live_target(self):
        with self.assertRaises(ValueError):
            fitted().live(tm.Data.from_df(sample()))

    def test_repeat_portfolio_evaluation(self):
        group = tm.ModelSet()
        group.add("a", fitted())
        group.sw = {"a": 0.4}
        ds = tm.Dataset()
        ds.add("a", sample())
        group.evaluate(ds)
        group.evaluate(ds)
        np.testing.assert_allclose(ds["a"].sw, 0.4)

    def test_walk_forward(self):
        data = tm.Data.from_df(sample())
        data.split_ts(3)
        train, test = data.split(1, seq_path=True, burn_fraction=0, min_burn_points=0)
        self.assertLess(train.ts.max(), test.ts.min())
        self.assertEqual((train.n, test.n), (4, 4))

    def test_default_backtests_evaluate_every_fold(self):
        opts = dict(k_folds=3, burn_fraction=0, min_burn_points=0)
        data = tm.Data.from_df(sample())
        paths = tm.cvbt(data, fitted(), n_paths=1, **opts)
        result = tm.cvbt_path(data, fitted(), **opts)
        np.testing.assert_allclose(paths[0]["data"].w, 1.)
        np.testing.assert_allclose(result.w, 1.)

    def test_walk_forward_skips_first_fold(self):
        data = tm.Data.from_df(sample())
        result = tm.cvbt_path(data, fitted(), k_folds=3, seq_path=True,
                              burn_fraction=0, min_burn_points=0)
        np.testing.assert_allclose(result.w[:4], 0.)
        np.testing.assert_allclose(result.w[4:], 1.)

    def test_insufficient_training(self):
        with self.assertRaises(ValueError):
            tm.cvbt_path(tm.Data.from_df(sample()), fitted(), k_folds=3,
                         seq_path=True, min_burn_points=3)

    def test_too_many_folds(self):
        with self.assertRaises(ValueError):
            tm.Data.from_df(sample(2)).split_ts(3)

    def test_gap_and_seed(self):
        class TrainingSize(FirstFeature):
            def estimate(self, y, **kwargs):
                self.size = len(y)

            def posterior_predictive(self, x, **kwargs):
                return np.full((len(x), 1), self.size), np.ones((len(x), 1, 1))

        def run(burn):
            ds = tm.Dataset()
            ds.add("a", sample(120))
            model = tm.Model(TrainingSize(), allocation=Identity())
            paths = tm.cvbt(ds["a"], model, n_paths=2, k_folds=3, seed=7,
                            gap=2, burn_fraction=burn, min_burn_points=0)
            np.testing.assert_allclose(ds["a"].w, 0.)
            return np.stack([path["data"].w for path in paths])

        # Two training folds of 40 rows, with a two-row gap on each side.
        np.testing.assert_allclose(run(0)[:, 40:80], 76)
        np.testing.assert_array_equal(run(0.3), run(0.3))

    def test_gap_counts_each_series_observations(self):
        ds = tm.Dataset()
        ds.add("daily", sample(24))
        ds.add("sparse", sample(24).iloc[::2])

        class CheckSizes:
            def estimate(self, train):
                self.sizes = {key: data.n for key, data in train.items()}

            def evaluate(self, test):
                for key, data in test.items():
                    data.s[:] = self.sizes[key]

        tm.cvbt_path(ds, CheckSizes(), k_folds=3, gap=2, seq_path=True,
                     burn_fraction=0, min_burn_points=0)
        np.testing.assert_array_equal(ds["daily"].s, np.repeat([0, 6, 14], 8))
        np.testing.assert_array_equal(ds["sparse"].s, np.repeat([0, 2, 6], 4))

    def test_duplicate_features(self):
        df = sample()
        df.columns = ["y1", "x1", "x1"]
        with self.assertRaises(ValueError):
            tm.Data.from_df(df)

    def test_target_order_must_match(self):
        df = sample().assign(y2=0.01)
        model = fitted()
        model.estimate(tm.Data.from_df(df))
        with self.assertRaisesRegex(ValueError, "Target names"):
            model.evaluate(tm.Data.from_df(df[["y2", "y1", "x1", "x2"]]))

    def test_real_gaussian_path(self):
        df = sample(240)
        df["y1"] = np.linspace(0.01, 0.02, len(df))
        data = tm.Data.from_df(df)
        tm.cvbt_path(data, tm.Model(estimators.uGaussian()), k_folds=3,
                     seq_path=True, burn_fraction=0, min_burn_points=0)
        self.assertTrue(np.isfinite(data.s).all())
        self.assertTrue((data.s[80:] > 0).all())

    def test_fee_conventions(self):
        weights = np.array([[1., -1.], [0., 1.]])[:, :, None]
        for sequential, expected in [(True, [0., -0.03]), (False, [-0.02, -0.01])]:
            result = calculate_fees(np.zeros((2, 1)), weights, sequential, 0.01)
            np.testing.assert_allclose(result[:, 0], expected)
