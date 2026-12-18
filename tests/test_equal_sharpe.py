import numpy as np

from tm.allocation.strategy import Optimal
from tm.models.estimators import RollingEqualSharpe


def test_equal_sharpe_raw_allocation():
    y = np.array([[1., 2., 4.], [2., -1., 6.], [-1., 3., 1.], [9., 9., 9.]])
    model = RollingEqualSharpe(phi=.9, min_points=3, shrinkage=.3)
    mu, cov = model.posterior_predictive(y)
    moment = y[:3].T @ (model._weights[:3, None][::-1] / model._weights.sum() * y[:3])
    s = np.sqrt(moment.diagonal())
    r = .7 * moment / np.outer(s, s) + .3 * np.eye(3)
    np.testing.assert_allclose(mu[-1], s)
    np.testing.assert_allclose(cov[-1], r * np.outer(s, s))
    w = Optimal()._raw(mu, cov, model.risk_kind)
    np.testing.assert_allclose(w[-1], np.linalg.solve(r, np.ones(3)) / s)


def test_lag_and_sequence_reset():
    y = np.arange(1., 21.).reshape(10, 2)
    model = RollingEqualSharpe(min_points=2, lag=1, shrinkage=1)
    mu, cov = model.posterior_predictive(y, msidx=np.repeat([0, 1], 5))
    for start in (0, 5):
        np.testing.assert_array_equal(mu[start:start + 3], 0)
        s = np.sqrt(model._weights[:2] / model._weights.sum() @ (y[start:start + 2][::-1] ** 2))
        np.testing.assert_allclose(mu[start + 3], s)
        np.testing.assert_allclose(cov[start + 3], np.diag(s ** 2))


def test_separate_correlation_decay():
    y = np.random.default_rng(42).normal(size=(120, 3))
    def predict(phi, phi_corr=None, shrinkage=.3):
        return RollingEqualSharpe(phi=phi, phi_corr=phi_corr, lag=2,
                                  shrinkage=shrinkage).posterior_predictive(y)

    mu, cov = predict(.8, .96)
    baseline, old = predict(.8)
    np.testing.assert_allclose(mu, baseline)
    np.testing.assert_array_equal(predict(.8, .8)[1], old)
    assert not np.allclose(cov, old)
    scale, slow = predict(.96)
    def correlation(c, s):
        return c[12:] / (s[12:, :, None] * s[12:, None, :])
    np.testing.assert_allclose(correlation(cov, mu), correlation(slow, scale))
    np.testing.assert_array_equal(predict(.8, .96, 1)[1], predict(.8, None, 1)[1])
    with np.testing.assert_raises(ValueError):
        RollingEqualSharpe(phi_corr=1)


def test_multiple_decays():
    from tm.models.estimators import RollingInverseVolatility
    y = np.random.default_rng(42).normal(size=(140, 3))
    vol = [.7, .91]
    corr = [.8, .94, .98]

    def predict(phi, phi_corr=None):
        return RollingEqualSharpe(phi=phi, phi_corr=phi_corr, lag=1).posterior_predictive(y)

    def scale(p):
        return RollingInverseVolatility(phi=p, lag=1).posterior_predictive(y[:, 0])[1]

    np.testing.assert_allclose(scale(vol), np.mean([scale(p) for p in vol], axis=0))
    expected = np.mean([predict(p)[0] for p in vol], axis=0)
    for setting, ps in [(None, vol), (corr, corr), (.8, [.8])]:
        mu, cov = predict(vol, setting)
        np.testing.assert_allclose(mu, expected)
        correlations = []
        for p in ps:
            m, c = predict(p)
            correlations.append(c[11:] / (m[11:, :, None] * m[11:, None, :]))
        ref = np.mean(correlations, axis=0)
        np.testing.assert_allclose(cov[11:], ref * expected[11:, :, None] * expected[11:, None, :])
    np.testing.assert_array_equal(predict([.8])[1], predict(.8)[1])
    for bad in ([], [.9, 1], [0, .8]):
        with np.testing.assert_raises(ValueError):
            RollingInverseVolatility(phi=bad)
        with np.testing.assert_raises(ValueError):
            RollingEqualSharpe(phi_corr=bad)
