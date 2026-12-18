"""Exponentially weighted rolling models and risk wrappers.

Variance/covariance helpers estimate uncentered moments, not centered variance.
Legacy class names remain aliases for compatibility.
"""
from functools import wraps
from inspect import signature

import numpy as np
from ...containers import msidx_to_table
from .base import BaseModel
from .regression import LinearRegression
from .state_model import StateModel, EnsembleStateModel


# Find row ranges that can share rolling history.
def _segments(msidx, n):
    if msidx is None:
        return [slice(0, n)]
    ids = np.asarray(msidx)
    if ids.shape != (n,):
        raise ValueError("Expected one sequence identifier per row")
    return [slice(start, stop) for start, stop in msidx_to_table(ids)]


# Wrap a prediction method so its history restarts at each sequence boundary.
def _per_sequence(method):
    """Restart prediction state at each contiguous sequence boundary."""
    sig = signature(method)

    # Generate predictions for each sequence independently.
    @wraps(method)
    def predict(self, *args, **kwargs):
        bound = sig.bind(self, *args, **kwargs)
        fields = dict(bound.arguments)
        fields.pop("self")
        fields.update(fields.pop("kwargs", {}))
        n = len(fields["y"])
        segments = _segments(fields.get("msidx"), n)
        if len(segments) == 1:
            return method(self, *args, **kwargs)
        predictions = []
        for segment in segments:
            batch = fields.copy()
            for key in ("y", "x", "z", "t", "msidx", "v"):
                if batch.get(key) is not None:
                    batch[key] = batch[key][segment]
            batch["is_live"] = fields.get("is_live", False) and segment.stop == n
            predictions.append(method(self, **batch))
        return tuple(np.concatenate(parts) for parts in zip(*predictions))
    return predict


# Check the decay, coverage, minimum history and lag settings.
def _validate_window(phi, coverage, min_points, lag):
    if not 0 < phi < 1 or not 0 < coverage < 1:
        raise ValueError("Decay and coverage must be between zero and one")
    for value in (min_points, lag):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError("min_points and lag must be nonnegative integers")


# Wrap a rolling filter so each sequence is processed independently.
def _segmented_filter(function):
    # Apply the wrapped rolling filter to each contiguous sequence.
    @wraps(function)
    def apply(y, f, *args, msidx=None, **kwargs):
        if msidx is None:
            return function(y, f, *args, **kwargs)
        return np.concatenate([function(y[segment], f, *args, **kwargs)
                               for segment in _segments(msidx, len(y))])
    return apply


# Apply the rolling kernel along the observation axis.
def _filter(values, f):
    values, f = np.asarray(values, dtype=float), np.asarray(f, dtype=float)
    if values.ndim < 1 or not np.isfinite(values).all():
        raise ValueError('values must be a finite array with a time axis')
    if f.ndim != 1 or f.size == 0 or not np.isfinite(f).all() or np.any(f < 0) or not np.any(f > 0):
        raise ValueError('filter must be finite, nonnegative and have positive mass')
    if values.size == 0:
        return np.zeros_like(values)
    f = f / f.max()
    f = f / f.sum()
    return np.apply_along_axis(lambda v: np.convolve(v, f, mode='full')[:len(v)], 0, values)


apply_filter_vector = apply_filter_matrix = apply_filter_tensor = _filter


# Calculate the kernel-weighted uncentered second moment through the current observation.
@_segmented_filter
def rollvar(y, f):
    """Filtered uncentered second moment, assuming a zero mean."""
    y = np.asarray(y, dtype=float)
    return _filter(y * y, f)


# Calculate the kernel-weighted mean through the current observation.
@_segmented_filter
def rollmean(y, f):
    return _filter(y, f)


# Calculate rolling matrices of weighted cross-products through the current observation.
@_segmented_filter
def rollcov(y, f):
    """Filtered uncentered cross moment, assuming a zero mean."""
    y = np.asarray(y, dtype=float)
    return _filter(np.einsum('ni,nj->nij', y, y), f)


# Lag the observation axis and fill the leading rows with the initial value.
def _shift(values, lag, initial):
    if isinstance(lag, bool) or not isinstance(lag, (int, np.integer)) or lag < 0:
        raise ValueError('lag must be a nonnegative integer')
    result = np.empty_like(values)
    result[...] = initial
    shift = lag + 1
    if shift < len(values):
        result[shift:] = values[:-shift]
    return result


# Lag rolling second moments for use before the predicted observation.
@_segmented_filter
def predictive_rollvar(y, f, lag=0):
    return _shift(rollvar(y, f), lag, 1.0)


# Lag rolling cross-product matrices for use before the predicted observation.
@_segmented_filter
def predictive_rollcov(y, f, lag=0):
    c = rollcov(y, f)
    return _shift(c, lag, np.eye(c.shape[1]))


# Lag rolling means for use before the predicted observation.
@_segmented_filter
def predictive_rollmean(y, f, lag=0):
    return _shift(rollmean(y, f), lag, 0.0)


# Keep only the diagonal entries of each covariance matrix.
def diagonalize_covs(cov):
    """Keep the diagonal of each covariance matrix."""
    return np.eye(cov.shape[1]) * cov


# Build exponential filter weights for the requested decay and coverage.
def _kernel(phi, coverage):
    if not 0 < phi < 1 or not 0 < coverage < 1:
        raise ValueError("phi and phi_frac_cover must be between zero and one")
    length = max(1, int(np.log(1 - coverage) / np.log(phi) - 1) + 1)
    return (1 - phi) * np.power(phi, np.arange(length))


# Convert target observations to the array shape expected by the rolling estimator.
def _target(y):
    y = np.asarray(y, dtype=float)
    if y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    if y.ndim != 1:
        raise ValueError("Expected one target column")
    return y


class _Rolling(BaseModel):
    """Common decay, warm-up and lag settings for rolling predictions."""

    # Configure _Rolling with phi, phi_frac_cover, min_points and related settings.
    def __init__(self, phi=0.95, phi_frac_cover=0.95, min_points=10, lag=0):
        _validate_window(phi, phi_frac_cover, min_points, lag)
        self.phi = phi
        self.phi_frac_cover = min(phi_frac_cover, 0.9999)
        self.min_points = min_points
        self.lag = lag

    # Build the exponential kernel used by the rolling estimator.
    @property
    def _weights(self):
        return _kernel(self.phi, self.phi_frac_cover)

    # Use observation history directly without fitting additional parameters.
    def estimate(self, **kwargs):
        return self

    # Construct rolling risk matrices from lagged target history.
    def _risk(self, y, multiplier, inverse=False):
        """Scale only off-diagonals. Inverse volatility uses D R instead of D R D."""
        f = self._weights
        cov = predictive_rollcov(y, f, self.lag)
        cov[:self.min_points + self.lag] = np.eye(y.shape[1])
        if self.diagonalize:
            cov = diagonalize_covs(cov)
        elif multiplier != 1:
            diag = diagonalize_covs(cov)
            cov = diag + multiplier * (cov - diag)
        if inverse:
            std = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
            divisor = std[:, None, :]
            return np.divide(cov, divisor, out=np.zeros_like(cov), where=divisor > 0)
        return cov


class RollingMean(_Rolling):
    """Lagged exponentially weighted mean with optional direction filtering."""

    # Configure RollingMean with phi, phi_frac_cover, reversion and related settings.
    def __init__(self, phi=0.95, phi_frac_cover=0.95, reversion=False,
                 min_points=10, side=None, use_var=False, lag=0):
        super().__init__(phi, phi_frac_cover, min_points, lag)
        self.reversion = reversion
        self.side = side
        self.use_var = use_var

    # Compute predictive moments for RollingMean from y.
    @_per_sequence
    def posterior_predictive(self, y, **kwargs):
        f = self._weights
        mean = predictive_rollmean(y, f, self.lag)
        if self.reversion:
            mean *= -1
        if self.side is not None:
            mean[mean * self.side < 0] = 0
        mean[:self.min_points + self.lag] = 0
        if mean.ndim == 1:
            return mean, np.ones_like(mean)
        # Model allocation expects one covariance matrix per observation.
        n, d = mean.shape
        return mean, np.broadcast_to(np.eye(d), (n, d, d)).copy()


class RollingVariance(_Rolling):
    """Combine a single-target mean model with lagged second moments."""

    # Configure RollingVariance with base_model, phi, phi_frac_cover and related settings.
    def __init__(self, base_model, phi=0.95, phi_frac_cover=0.95, min_points=10, lag=0):
        super().__init__(phi, phi_frac_cover, min_points, lag)
        self.base_model = base_model

    # Display the configuration or fitted parameters of RollingVariance.
    def view(self, **kwargs):
        self.base_model.view(**kwargs)

    # Fit RollingVariance using y, x, t.
    def estimate(self, y, x=None, t=None, z=None, msidx=None, **kwargs):
        values = _target(y)
        f = self._weights
        v = np.ones_like(values)
        for segment in _segments(msidx, len(values)):
            if len(values[segment]) > len(f):
                v[segment] = rollvar(values[segment], f)
        v[v == 0] = 1e8
        self.base_model.estimate(y=values, x=x, t=t, z=z, msidx=msidx, v=v)
        return self

    # Compute predictive moments for RollingVariance from y, x, t.
    @_per_sequence
    def posterior_predictive(self, y, x=None, t=None, z=None, msidx=None, is_live=False, **kwargs):
        values = _target(y)
        if not len(values):
            return values.copy(), np.ones_like(values)
        f = self._weights
        v = predictive_rollvar(values, f, self.lag)
        v[v == 0] = 1e8
        mean, _ = self.base_model.posterior_predictive(
            y=values[:, None], x=x, t=t, z=z, msidx=msidx, v=v, is_live=is_live)
        v[:self.min_points + self.lag] = 1
        return mean, v


def _decays(value):
    values = tuple(value) if isinstance(value, (list, tuple)) else (value,)
    if not values or any(not isinstance(v, (int, float, np.integer, np.floating))
                         or not 0 < v < 1 for v in values):
        raise ValueError("Expected one or more decay factors strictly between zero and one")
    return values


class _RollingVolatility(_Rolling):
    def __init__(self, phi=0.95, phi_frac_cover=0.95, min_points=10, lag=0):
        decays = _decays(phi)
        super().__init__(decays[0], phi_frac_cover, min_points, lag)
        if len(decays) > 1:
            self.phi = decays

    def _volatility(self, y):
        decays = _decays(self.phi)
        return sum(np.sqrt(predictive_rollvar(y, _kernel(p, self.phi_frac_cover), self.lag))
                   for p in decays) / len(decays)


class RollingInverseVolatility(_RollingVolatility):
    """Unit signal scaled by the arithmetic mean of lagged RMS estimates across phi."""
    risk_kind = "scaling"
    zero_signal_is_inactive = True

    # Compute predictive moments for RollingInverseVolatility from y.
    @_per_sequence
    def posterior_predictive(self, y, **kwargs):
        scale = self._volatility(_target(y))
        mean = (scale > 0).astype(float)
        burn = self.min_points + self.lag
        scale[:burn] = 1
        mean[:burn] = 0
        return mean, scale
        # return np.abs(scale), scale*scale


class RollingCovariance(_Rolling):
    """Pair a mean model with a rolling cross-moment matrix."""

    # Configure RollingCovariance with base_model, phi, phi_frac_cover and related settings.
    def __init__(self, base_model, phi=0.95, phi_frac_cover=0.95, min_points=10,
                 lag=0, diagonalize=False, reg_corr=1):
        super().__init__(phi, phi_frac_cover, min_points, lag)
        self.base_model = base_model
        self.diagonalize = diagonalize
        if not 0 <= reg_corr <= 1:
            raise ValueError("reg_corr must be in [0, 1]")
        self.reg_corr = reg_corr

    # Display the configuration or fitted parameters of RollingCovariance.
    def view(self, **kwargs):
        self.base_model.view(**kwargs)

    # Fit RollingCovariance using y, x, t.
    def estimate(self, y, x=None, t=None, z=None, msidx=None, **kwargs):
        self.base_model.estimate(y=y, x=x, t=t, z=z, msidx=msidx)
        return self

    # Compute predictive moments for RollingCovariance from y, x, t.
    @_per_sequence
    def posterior_predictive(self, y, x=None, t=None, z=None, msidx=None, is_live=False, **kwargs):
        if not len(y):
            return np.zeros_like(y), self._risk(y, self.reg_corr)
        mean, _ = self.base_model.posterior_predictive(
            y=y, x=x, t=t, z=z, msidx=msidx, is_live=is_live)
        return mean, self._risk(y, self.reg_corr)


class RollingInverseMultivariateVolatility(_Rolling):
    """Inverse volatility with optional correlation adjustment."""
    risk_kind = "scaling"
    zero_signal_is_inactive = True

    # Configure RollingInverseMultivariateVolatility with phi, phi_frac_cover, min_points and related settings.
    def __init__(self, phi=0.95, phi_frac_cover=0.95, min_points=10,
                 lag=0, diagonalize=False, corr_mult=1):
        super().__init__(phi, phi_frac_cover, min_points, lag)
        self.diagonalize = diagonalize
        if not 0 <= corr_mult <= 1:
            raise ValueError("corr_mult must be in [0, 1]")
        self.corr_mult = corr_mult

    # Compute predictive moments for RollingInverseMultivariateVolatility from y.
    @_per_sequence
    def posterior_predictive(self, y, **kwargs):
        risk = self._risk(y, self.corr_mult, inverse=True)
        mean = (np.diagonal(risk, axis1=1, axis2=2) > 0).astype(float)
        mean[:self.min_points + self.lag] = 0
        return mean, risk


class RollingEqualSharpe(_RollingVolatility):
    """Rolling covariance and means for a common unit Sharpe ratio.

    At t, use aligned returns through t - 1 - lag for every asset.
    phi controls volatility. phi_corr defaults to phi and controls the
    cross moments and marginal scales used to estimate correlations.
    Lists average volatilities and correlations separately with equal weights.
    Shrink correlations toward identity while retaining marginal variances.
    With volatility matrix S the raw allocation is S^-1 R_shrunk^-1 1.
    """
    risk_kind = "covariance"
    zero_signal_is_inactive = True

    def __init__(self, phi=0.95, phi_frac_cover=0.95, min_points=10,
                 lag=0, shrinkage=0.2, phi_corr=None):
        super().__init__(phi, phi_frac_cover, min_points, lag)
        if phi_corr is not None:
            decays = _decays(phi_corr)
            phi_corr = decays[0] if len(decays) == 1 else decays
        self.phi_corr = phi_corr
        if not 0 <= shrinkage <= 1:
            raise ValueError("shrinkage must be in [0, 1]")
        self.shrinkage = shrinkage
        self.diagonalize = shrinkage == 1

    @_per_sequence
    def posterior_predictive(self, y, **kwargs):
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        phi_corr = getattr(self, "phi_corr", None)
        decays = _decays(self.phi if phi_corr is None else phi_corr)
        if np.isscalar(self.phi) and (decays == (self.phi,) or self.diagonalize):
            cov = self._risk(y, 1 - self.shrinkage)
            mean = np.sqrt(np.diagonal(cov, axis1=1, axis2=2))
        else:
            mean = self._volatility(y)
            cov = np.zeros((*y.shape, y.shape[1]))
            if not self.diagonalize:
                for p in decays:
                    moment = predictive_rollcov(y, _kernel(p, self.phi_frac_cover), self.lag)
                    std = np.sqrt(np.diagonal(moment, axis1=1, axis2=2))
                    ratio = np.divide(mean, std, out=np.zeros_like(std), where=std > 0)
                    moment *= ratio[:, :, None]
                    moment *= ratio[:, None, :]
                    cov += moment
                cov *= (1 - self.shrinkage) / len(decays)
            idx = np.arange(y.shape[1])
            cov[:, idx, idx] = mean ** 2
            cov[:self.min_points + self.lag] = np.eye(y.shape[1])
        mean[:max(1, self.min_points) + self.lag] = 0
        return mean, cov


class RollingVarianceLinearRegression(RollingVariance):
    # Configure RollingVarianceLinearRegression with phi, phi_frac_cover, intercept.
    def __init__(self, phi=0.95, phi_frac_cover=0.95, intercept=True):
        super().__init__(LinearRegression(intercept, min_points=51), phi, phi_frac_cover)


class RollingVarianceStateModel(RollingVariance):
    # Configure RollingVarianceStateModel with phi, phi_frac_cover, min_points and related settings.
    def __init__(self, phi=0.95, phi_frac_cover=0.95, min_points=10,
                 zero_states=None, use_var=False):
        model = StateModel(min_points, zero_states, use_var)
        super().__init__(model, phi, phi_frac_cover, min_points)


class RollingVarianceEnsembleStateModel(RollingVariance):
    # Configure RollingVarianceEnsembleStateModel with phi, phi_frac_cover, min_points and related settings.
    def __init__(self, phi=0.95, phi_frac_cover=0.95, min_points=10,
                 model_weights=None, use_var=False, base_models=None):
        model = EnsembleStateModel(model_weights, min_points, use_var, base_models)
        super().__init__(model, phi, phi_frac_cover, min_points)


class RollingPrecisionWeightedMean(BaseModel):
    """Exponentially weighted mean with observation-specific inverse variance.

    ``phi`` discounts mean observations; ``var_phi`` discounts squared returns.
    For each observation s, v_s includes y_s.
    The filtered mean is sum(phi**age * y_s / v_s) / sum(phi**age / v_s).
    Both outputs are shifted by 1 + lag, so row t uses data through t-1-lag.
    Variances are uncentered second moments, assuming small expected returns.

    Accepts one target with shape (n,) or (n, 1).
    Returns observation variance, not uncertainty in the estimated mean.
    ``use_var=False`` returns unit variances but still precision-weights the mean.
    ``var_floor`` is a positive floor in squared-return units.
    """

    # Configure RollingPrecisionWeightedMean with phi, var_phi, phi_frac_cover and related settings.
    def __init__(self, phi=0.95, var_phi=0.95, phi_frac_cover=0.95,
                 reversion=False, min_points=10, side=None,
                 use_var=True, lag=0, var_floor=1e-12):
        for name, value in (("phi", phi), ("var_phi", var_phi),
                            ("phi_frac_cover", phi_frac_cover)):
            if not np.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must be between 0 and 1")
        for name, value in (("lag", lag), ("min_points", min_points)):
            if not isinstance(value, (int, np.integer)) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if not np.isfinite(var_floor) or var_floor <= 0:
            raise ValueError("var_floor must be finite and positive")
        _validate_window(phi, phi_frac_cover, min_points, lag)
        self.phi = phi
        self.phi_frac_cover = phi_frac_cover
        self.reversion = reversion
        self.min_points = min_points
        self.side = side
        self.use_var = use_var
        self.lag = lag
        self.var_phi = var_phi
        self.var_floor = var_floor

    # Use observation history directly without fitting additional parameters.
    def estimate(self, **kwargs):
        return self

    # Compute predictive moments for RollingPrecisionWeightedMean from y, is_live.
    @_per_sequence
    def posterior_predictive(self, y, is_live=False, **kwargs):
        y = _target(y)
        if not np.all(np.isfinite(y)):
            raise ValueError("Expected finite returns")
        m, v = np.zeros_like(y), np.ones_like(y)
        if y.size == 0:
            return m, v
        f = _kernel(self.phi, self.phi_frac_cover)
        vf = _kernel(self.var_phi, self.phi_frac_cover)
        mass = _filter(np.ones_like(y), vf)
        variance = np.maximum(rollvar(y, vf) / mass, self.var_floor)
        precision = self.var_floor / variance
        filtered = _filter(precision * y, f) / _filter(precision, f)
        m = _shift(filtered, self.lag, 0.)
        if self.use_var:
            v = _shift(variance, self.lag, 1.)
        shift = 1 + self.lag
        if self.reversion:
            m *= -1
        if self.side is not None:
            m[m*self.side < 0] = 0
        # Require min_points available observations, including any extra lag.
        burn = max(shift, self.min_points + self.lag)
        m[:burn] = 0
        v[:burn] = 1


        return m, v


# Compatibility with existing callers and saved model references.
RollVarEnsembleStateModel = RollingVarianceEnsembleStateModel
RollVarStateModel = RollingVarianceStateModel
RollVarLinRegr = RollingVarianceLinearRegression
RollVarMean = RollingPrecisionWeightedMean
RollInvMultiVol = RollingInverseMultivariateVolatility
RollInvVol = RollingInverseVolatility
RollMean = RollingMean
RollCov = RollingCovariance
RollVar = RollingVariance
