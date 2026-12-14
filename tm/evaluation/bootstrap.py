"""Seedable Sharpe diagnostics. Returns must already include fees."""
from dataclasses import dataclass

import numpy as np
from scipy.stats import beta, norm

from .metrics import performance_summary


DEFAULT_VALIDATION_DRAWS = 60_000


@dataclass(frozen=True)
class ValidationResult:
    accepted: bool
    path: object
    n: int
    sharpe: float
    interval: tuple
    probability_below_zero: float
    adjusted_alpha: float
    valid_draws: int
    block_size: int
    method: str = "Moving blocks, worst path, Gaussian tail approximation"
    status: str = "inconclusive"
    discarded_fraction: float = np.nan
    tail_upper_bound: float = np.nan


# Sample contiguous blocks. Undefined replicates are marked NaN.
def block_bootstrap_sharpe(s, n_boot=1000, block_size=10, seed=None):
    """Sample contiguous blocks. Undefined replicates are marked NaN."""
    values = np.asarray(s, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected a finite return vector")
    n = len(values)
    if not 1 <= block_size <= n or n_boot < 1:
        raise ValueError("Invalid block length or draw count")
    rng = np.random.default_rng(seed)
    result = np.full(n_boot, np.nan)
    blocks = (n + block_size - 1) // block_size
    batch = max(1, 1000000 // n)
    for i in range(0, n_boot, batch):
        size = min(batch, n_boot - i)
        starts = rng.integers(0, n - block_size + 1, (size, blocks))
        idx = (starts[..., None] + np.arange(block_size)).reshape(size, -1)[:, :n]
        draws = values[idx]
        std = draws.std(axis=1)
        std[np.ptp(draws, axis=1) == 0] = 0.
        np.divide(draws.mean(axis=1), std, out=result[i:i+size], where=std > 0)
    return result


# Resample individual observations to estimate the distribution of the Sharpe ratio.
def bootstrap_sharpe(s, n_boot=1000, seed=None):
    return block_bootstrap_sharpe(s, n_boot, 1, seed)


# Report an unadjusted percentile interval and a multiplicity-adjusted decision.
def validate_strategy(s, n_boot=DEFAULT_VALIDATION_DRAWS, sr_mult=np.sqrt(250), alpha=0.05, alpha_n=1000,
                      pct_fee=0, block_size=20, view=False, seed=None):
    """Report an unadjusted percentile interval and a multiplicity-adjusted decision."""
    import pandas as pd
    frame = pd.DataFrame(s)
    if not 0 < alpha < 1 or alpha_n < 1 or n_boot < 2 or block_size < 1:
        raise ValueError("Invalid bootstrap parameters")
    stats = performance_summary(frame, sr_mult, view=False)
    ratios = stats["sharpe"]
    key = ratios[ratios.isna()].index[0] if ratios.isna().any() else ratios.idxmin()
    values = frame[key].dropna().to_numpy()
    samples = np.array([])
    if np.isfinite(ratios[key]) and len(values) >= block_size:
        samples = sr_mult * block_bootstrap_sharpe(values, n_boot, block_size, seed)
        samples = samples[np.isfinite(samples)]
    p = np.nan
    ci = (np.nan, np.nan)
    if len(samples) >= 2:
        ci = tuple(np.quantile(samples, [alpha / 2, 1 - alpha / 2]))
        if samples.std() > 0 and np.ptp(samples) > 0:
            p = float(norm.cdf(0, loc=samples.mean(), scale=samples.std()))
    threshold = alpha / alpha_n
    discarded = n_boot - len(samples)
    # Treat undefined draws as adverse for the empirical tail check. The
    # one-sided Clopper-Pearson bound measures Monte Carlo sampling uncertainty.
    adverse = discarded + np.count_nonzero(samples <= 0)
    upper = 1. if adverse == n_boot else float(beta.ppf(1 - alpha, adverse + 1, n_boot - adverse))
    status = "inconclusive"
    if np.isfinite(p) and discarded / n_boot < threshold:
        if p >= threshold:
            status = "rejected"
        elif upper < threshold:
            status = "accepted"
    result = ValidationResult(status == "accepted", key, len(values), ratios[key],
                              ci, p, threshold, len(samples), block_size, status=status,
                              discarded_fraction=discarded / n_boot, tail_upper_bound=upper)
    if view:
        print(result)
        if len(samples):
            from .plots import plot_bootstrap
            plot_bootstrap(samples)
    return result


# Compatibility wrapper returning only the decision.
def valid_strategy(*args, **kwargs):
    """Compatibility wrapper returning only the decision."""
    if len(args) < 8:
        kwargs.setdefault("view", True)
    return validate_strategy(*args, **kwargs).accepted
