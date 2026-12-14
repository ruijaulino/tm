"""Cross-strategy weights from out-of-sample statistics."""
import numpy as np


# Calculate strategy allocations using the selected scoring and clipping rules.
def compute_sw(dataset, oos_stats, sw_method, sw_signed, sw, sw_clip_quantile):
    """Preserve the relative score of eligible strategies up to a quantile cap."""
    scores = []
    for key in dataset:
        stat = oos_stats.get(key)
        if stat is None or (sw_signed and stat["mean"] <= 0):
            scores.append(0.)
            continue
        mean = max(stat["mean"], 0.)
        scores.append(sw[key] * {
            "eq": 1., "k": stat["k"], "sr": mean / (stat["std"] + 1e-8),
            "iv": 1. / (stat["std"] + 1e-8), "g": mean / (stat["var"] + 1e-8),
        }[sw_method])
    weights = np.asarray(scores, dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("Portfolio scores must be finite and nonnegative")
    eligible = weights[weights > 0]
    if eligible.size:
        cap = np.quantile(eligible, sw_clip_quantile, method="closest_observation")
        weights = np.minimum(weights, cap)
        weights /= weights.sum()
    return dict(zip(dataset, weights))
