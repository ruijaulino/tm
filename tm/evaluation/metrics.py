"""Per-path arithmetic performance statistics."""
import numpy as np
import pandas as pd


# Summarize already fee-adjusted returns. Undefined Sharpes are NaN.
def performance_summary(s, sr_mult=np.sqrt(250), pct_fee=0, view=True):
    """Summarize already fee-adjusted returns. Undefined Sharpes are NaN."""
    frame = pd.DataFrame(s)
    if frame.empty or np.isinf(frame.to_numpy()).any():
        raise ValueError("Expected nonempty returns without infinities")
    mean, vol = frame.mean(), frame.std(ddof=0)
    vol = vol.mask(frame.max() == frame.min(), 0.)
    result = pd.DataFrame({"n": frame.count(), "return": mean * sr_mult**2,
                           "volatility": vol * sr_mult,
                           "sharpe": sr_mult * mean / vol.where(vol > 0)})
    if view:
        print(result)
    return result
