from abc import ABC, abstractmethod

import numpy as np


class Allocation(ABC):

    w_norm = 1.

    # then this can be overridden
    # Provide a no-op display hook for Allocation.
    def view(self, **kwargs):
        pass

    # Define how implementations fit their parameters from training observations.
    @abstractmethod
    def estimate(self, mu, cov, **kwargs):
        '''
        mu: numpy (n, p) array with expected values
        cov: numpy (n, p, p) array with expected covariances
        '''
        """Subclasses must implement this method"""
        pass

    # Convert the predictive moments into positions using the allocation settings.
    @abstractmethod
    def get_weight(self, mu, cov, **kwargs):
        '''
        mu: numpy (n, p) array with expected values
        cov: numpy (n, p, p) array with expected covariances
        '''
        pass

    # Toggle the allocation's multiplier setting.
    def set_use_M(self, use_M = True):
        self.use_M = use_M


# Solve the scalar position update with a no-trade interval around the reference position.
def soft(m, v, c, b):
    '''
    Solution to the subproblem
    '''
    if m > b*v + c:
        return (m-c) / v
    elif m < b*v - c:
        return (m+c) / v
    else:
        return b



class Optimal(Allocation):
    """Scale clipped gross exposure by k_std times its std, RMS or mean.

    Fit on rows with at least one active asset. The default std preserves
    legacy sizing. RMS and mean include persistent exposure in the scale.
    """

    # Configure Optimal with clip_quantile, k_std, diagonal and related settings.
    def __init__(self, clip_quantile=0.99, k_std=3, diagonal=False, use_M=False,
                 max_w=1., demean=False, w_precision=0.0001, var_floor=1e-12,
                 regularization=0., min_k=1e-10, raw_only=False, normalization="std"):
        if normalization not in ("std", "rms", "mean"):
            raise ValueError("normalization must be std, rms or mean")
        self.normalization = normalization
        if not 0 <= clip_quantile <= 1 or not np.isfinite(regularization) or regularization < 0:
            raise ValueError("Invalid quantile or regularization")
        if not all(np.isfinite(v) and v > 0 for v in (k_std, max_w, w_precision, var_floor, min_k)):
            raise ValueError("Scale, limit, precision and floors must be finite and positive")
        self.clip_quantile, self.k_std = clip_quantile, k_std
        self.diagonal, self.use_M, self.demean = diagonal, use_M, demean
        self.max_w, self.w_precision = max_w, w_precision
        self.var_floor, self.regularization, self.min_k = var_floor, regularization, min_k
        self.raw_only = raw_only
        self.external_multiplier = 1.
        self._reset()

    # Restore saved attributes and supply defaults for older serialized objects.
    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__dict__.setdefault("var_floor", 1e-12)
        self.__dict__.setdefault("regularization", 0.)
        self.__dict__.setdefault("min_k", 1e-10)
        self.__dict__.setdefault("normalization", "std")
        if self.k < self.min_k:
            self.k = 1.

    # Reset the fitted allocation parameters before recalibration.
    def _reset(self):
        self.k = self.leverage_scale = 1.
        self.quantiles = self.w_mean = None

    # Set the external multiplier applied to position sizing.
    def set_external_multiplier(self, value):
        if not np.isfinite(value):
            raise ValueError("Multiplier must be finite")
        self.external_multiplier = value

    # Display the configuration or fitted parameters of Optimal.
    def view(self):
        print(f"k={self.k}, mean={self.w_mean}, multiplier={self.external_multiplier}, "
              f"leverage scale={self.leverage_scale}")

    # Compute positions from expected returns and the supplied risk matrices before position limits.
    def _raw(self, mu, cov, risk_kind):
        mu, risk = np.asarray(mu, dtype=float), np.array(cov, dtype=float, copy=True)
        if mu.ndim != 2 or risk.shape != (len(mu), mu.shape[1], mu.shape[1]):
            raise ValueError("Expected (n, d) means and (n, d, d) risk matrices")
        if not np.isfinite(mu).all() or not np.isfinite(risk).all():
            raise ValueError("Predictions must be finite")
        if risk_kind not in {"covariance", "scaling"}:
            raise ValueError("Unknown risk matrix kind")
        if risk_kind == "covariance" and mu.shape[1] > 1:
            scale = np.max(np.abs(risk), axis=(1, 2))
            tolerance = 64 * np.finfo(float).eps * mu.shape[1] * scale
            transposed = risk.transpose(0, 2, 1)
            if np.any(np.max(abs(risk - transposed), axis=(1, 2)) > tolerance):
                raise ValueError("Predicted covariance must be symmetric")
            risk = 0.5 * risk + 0.5 * transposed
            if np.any(np.linalg.eigvalsh(risk)[:, 0] < -tolerance):
                raise ValueError("Predicted covariance must be positive semidefinite")
        if self.use_M:
            risk += mu[:, :, None] * mu[:, None, :]
        idx = np.arange(mu.shape[1])
        diagonal = risk[:, idx, idx]
        if (diagonal < 0).any():
            raise ValueError("Negative predicted variance")
        diagonal = np.maximum(diagonal, self.var_floor) + self.regularization
        if self.diagonal or mu.shape[1] == 1:
            return mu / diagonal
        risk[:, idx, idx] = diagonal
        # A truncated SVD also supports nonsymmetric inverse-volatility risk matrices.
        u, singular, vh = np.linalg.svd(risk, full_matrices=False)
        cutoff = np.maximum(self.var_floor, singular[:, :1] * 1e-12)
        inv = np.divide(1., singular, out=np.zeros_like(singular), where=singular >= cutoff)
        projected = np.einsum("nji,nj->ni", u, mu)
        return np.einsum("nji,nj->ni", vh, projected * inv)

    # Fit Optimal using mu, cov, risk_kind.
    def estimate(self, mu, cov, risk_kind="covariance", active=None, **kwargs):
        w = self._raw(mu, cov, risk_kind)
        self._reset()
        if len(w) > 50:
            if active is None:
                active = np.ones(w.shape, dtype=bool)
            self.quantiles = np.full(w.shape[1], np.inf)
            self.w_mean = np.zeros(w.shape[1])
            for col in range(w.shape[1]):
                observed = w[active[:, col], col]
                if observed.size:
                    limit = np.quantile(abs(observed), self.clip_quantile, method="closest_observation")
                    self.quantiles[col] = limit
                    if self.demean:
                        self.w_mean[col] = np.clip(observed, -limit, limit).mean()
            centered = np.clip(w, -self.quantiles, self.quantiles) - self.w_mean
            gross = np.where(active, abs(centered), 0.).sum(axis=1)
            usable = active.any(axis=1)
            gross = gross[usable]
            if not gross.size:
                self.leverage_scale = 0.
            elif self.normalization == "rms":
                self.leverage_scale = np.sqrt(np.mean(gross ** 2))
            elif self.normalization == "mean":
                self.leverage_scale = gross.mean()
            else:
                self.leverage_scale = gross.std()
            k = self.k_std * self.leverage_scale
            self.k = k if k >= self.min_k else 1.
        return self

    # Convert the predictive moments into positions using the allocation settings.
    def get_weight(self, mu, cov, live=False, in_estimate=False, risk_kind="covariance", active=None, **kwargs):
        w = self._raw(mu, cov, risk_kind)
        if self.raw_only:
            return w[-1] if live else w    
        if in_estimate:
            return w
        if self.quantiles is not None:
            w = np.clip(w, -self.quantiles, self.quantiles)
        if self.w_mean is not None:
            w -= self.w_mean
        if active is not None:
            w = np.where(active, w, 0.)
        if not np.isfinite(self.k) or self.k < self.min_k:
            raise ValueError("Invalid allocation scale")
        w = np.clip(w * (self.external_multiplier / self.k), -self.max_w, self.max_w)
        w = np.trunc(w / self.w_precision) * self.w_precision
        return w[-1] if live else w


