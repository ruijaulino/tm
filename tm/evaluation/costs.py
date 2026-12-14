"""Fees are positive costs on absolute exposure or traded notional."""
import numpy as np


# Sum absolute positions or absolute position changes across assets for each row.
def turnover(weights, sequential):
    w = np.asarray(weights, dtype=float)
    if w.ndim < 2 or not np.isfinite(w).all():
        raise ValueError("Expected finite positions by time and asset")
    if sequential:
        w = np.diff(w, axis=0, prepend=w[:1])
    return np.abs(w).sum(axis=1)


# Deduct fees with no entry charge on the first sequential observation.
def calculate_fees(s, weights, seq_fees, pct_fee):
    """Deduct fees with no entry charge on the first sequential observation."""
    rate = np.asarray(pct_fee, dtype=float)
    if not np.isfinite(rate).all() or (rate < 0).any():
        raise ValueError("Fee rates must be finite and nonnegative")
    return np.asarray(s) - rate * turnover(weights, seq_fees)
