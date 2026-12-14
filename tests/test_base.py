"""Behavior checks for the maintained model families."""
import unittest

import numpy as np
import pandas as pd

import tm
from tm.models import estimators


class BaseModelTests(unittest.TestCase):
    # Check linear regression.
    def test_linear_regression(self):
        x = np.arange(60.)[:, None]
        model = estimators.LinearRegression().estimate(x=x, y=2 + 3 * x)
        mean, var = model.posterior_predictive(x=x)
        np.testing.assert_allclose(mean, 2 + 3 * x[:, 0])
        self.assertTrue((var > 0).all())

    # Check short rolling regression.
    def test_short_rolling_regression(self):
        x = np.arange(10.)[:, None]
        model = estimators.RollingVarianceLinearRegression()
        model.estimate(y=x, x=x)
        mean, var = model.posterior_predictive(y=x, x=x)
        np.testing.assert_array_equal(mean, np.zeros(len(x)))
        np.testing.assert_array_equal(var, np.ones(len(x)))

    # Check state fallback and mixture.
    def test_state_fallback_and_mixture(self):
        y = np.array([1., 3., 5., 7.])
        z = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
        model = estimators.EnsembleStateModel(min_points=2).estimate(y=y, z=z)
        mean, var = model.posterior_predictive(z=np.array([[0, 0], [2, 2]]))
        np.testing.assert_allclose(mean, [2.5, 0.])
        np.testing.assert_allclose(var, [2.75, 1.])

    # Check predictions exclude current and future returns.
    def test_predictions_exclude_current_and_future_returns(self):
        y = np.arange(1., 101.)[:, None]
        changed = y.copy()
        changed[70:] = -100.
        for model in (estimators.RollingMean(), estimators.RollingPrecisionWeightedMean(),
                      estimators.RollingInverseVolatility(), estimators.RollingCovariance(estimators.RollingMean())):
            with self.subTest(model=type(model).__name__):
                first = model.posterior_predictive(y=y)
                second = model.posterior_predictive(y=changed)
                for a, b in zip(first, second):
                    np.testing.assert_allclose(a[:71], b[:71])

    # Check rolling mean multivariate covariance.
    def test_rolling_mean_multivariate_covariance(self):
        y = np.arange(200.).reshape(100, 2)
        _, cov = estimators.RollingMean().posterior_predictive(y)
        np.testing.assert_array_equal(cov, np.broadcast_to(np.eye(2), (100, 2, 2)))

    # Check model integration.
    def test_model_integration(self):
        rng = np.random.default_rng(42)
        frame = pd.DataFrame(
            {"y1": rng.normal(size=150), "x1": rng.normal(size=150),
             "z1": rng.integers(0, 2, 150)},
            index=pd.bdate_range("2020-01-01", periods=150),
        )
        for estimator in (estimators.LinearRegression, estimators.BayesianLinearRegression,
                          estimators.StateModel, estimators.ThresholdStateModel, estimators.EnsembleStateModel,
                          estimators.RollingMean, estimators.RollingPrecisionWeightedMean,
                          estimators.RollingInverseVolatility, estimators.RollingVarianceLinearRegression,
                          estimators.RollingVarianceStateModel, estimators.RollingVarianceEnsembleStateModel,
                          estimators.RollingInverseMultivariateVolatility):
            with self.subTest(estimator=estimator.__name__):
                data = tm.Data.from_df(frame)
                model = tm.Model(estimator())
                model.estimate(data)
                model.evaluate(data)
                self.assertTrue(np.isfinite(data.s).all())
                data.y[-1] = tm.Y_LIVE_VALUE
                np.testing.assert_allclose(model.live(data), data.w[-1])
