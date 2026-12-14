"""Leave-one-out linear regression diagnostics."""
import numpy as np


# Fit regression coefficients and calculate leave-one-out predictions for usable rows.
def _fit(x, y, min_valid_points, use_qr=True):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("Expected one target vector")
    x = np.empty((len(y), 0)) if x is None else np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) != len(y):
        raise ValueError("Expected one feature row per target")
    valid = np.isfinite(x).all(axis=1) & np.isfinite(y)
    target = y[valid]
    if len(target) < min_valid_points:
        return None, None, valid
    design = np.column_stack((np.ones(len(target)), x[valid]))
    if use_qr and np.linalg.matrix_rank(design) == design.shape[1]:
        q, r = np.linalg.qr(design)
        coef = np.linalg.solve(r, q.T @ target)
        leverage = (q * q).sum(axis=1)
    else:
        inverse = np.linalg.pinv(design)
        coef = inverse @ target
        leverage = np.einsum("ij,ji->i", design, inverse)
    # Rows with leverage one need an explicit refit without that observation.
    stable = 1 - leverage > 1e-10
    pred = np.zeros(len(target))
    np.divide(design @ coef - target * leverage, 1 - leverage, out=pred, where=stable)
    for i in np.flatnonzero(~stable):
        keep = np.arange(len(target)) != i
        pred[i] = design[i] @ np.linalg.lstsq(design[keep], target[keep], rcond=None)[0]
    return coef, pred, valid


# Place leave-one-out regression predictions back on the original observation grid.
def base_linreg_w(x, y, min_valid_points=10):
    _, pred, valid = _fit(x, y, min_valid_points)
    if pred is None:
        return None
    w = np.zeros(len(valid))
    w[valid] = pred
    return w


# Combine positions from feature-specific regression fits.
def linreg_ensemble(x, y, fee=0., min_valid_points=10):
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or not x.shape[1]:
        raise ValueError("Expected at least one feature")
    weights = np.zeros(len(y))
    available = np.zeros(len(y), dtype=bool)
    for feature in x.T:
        _, pred, valid = _fit(feature, y, min_valid_points)
        if pred is not None:
            weights[valid] += pred / x.shape[1]
            available |= valid
    return np.where(available, y, 0.) * weights - fee * abs(weights), int(available.sum())


# Return coefficients, optional fee-adjusted returns and the valid observation count.
def linreg(x, y, calc_s=False, fee=0., use_qr=True, min_valid_points=10):
    coef, pred, valid = _fit(x, y, min_valid_points, use_qr)
    if coef is None:
        return None, None, None
    s = np.asarray(y)[valid] * pred - fee * abs(pred) if calc_s else None
    return coef, s, int(valid.sum())


# Calculate the fee-adjusted leave-one-out Sharpe ratio and sample size.
def linreg_oos_sharpe(x, y, fee, sharpe_mult=np.sqrt(260)):
    _, s, n = linreg(x, y, calc_s=True, fee=fee)
    if s is None or s.std() == 0:
        return np.nan, n or 0
    return sharpe_mult * s.mean() / s.std(), n
