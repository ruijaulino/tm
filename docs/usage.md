# Using tm

The package fits trading models, converts predictive moments into positions and evaluates those positions over time. Start with [manual changes](manual-changes.md) for the proposed fixes and [cleanup](cleanup.md) for repository housekeeping.

## Installation and verification

From the repository root in PowerShell, use a fresh Python environment. Install dependencies explicitly until the project metadata is updated.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install "numpy>=1.22" "pandas>=2" scipy matplotlib tqdm pytest
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pytest -q tests
```

After updating the metadata, the two installation commands can be replaced with `.\.venv\Scripts\python.exe -m pip install -e ".[test]"`. The tests also run with `python -m unittest discover -s tests`. Run from the project root so imports resolve to this checkout.

## Input contract

Use one row per observation and a sorted DatetimeIndex. Keep timestamps unique at whole-second precision. Convert timezone-aware data to UTC before comparing with the timezone-naive output. Use floating-point values for returns and continuous features. Avoid duplicate labels and missing values.

| Column | Meaning |
| --- | --- |
| y1, y2 | Tradable returns for the period being predicted |
| x1, x2 | Features known before that period |
| z1 | Optional discrete state |
| t1 | Optional non-tradable target |
| msidx | Optional sequence identifier. A change starts a new segment. |

Keep target columns in training order. Before applying the fixes, keep every feature in training order too. Features derived from closing prices must be lagged if those prices are unavailable at decision time.

## Minimal walk-forward backtest

This example works with the original workflow arguments. The Gaussian estimator is a simple example for checking the pipeline.

```python
import numpy as np
import pandas as pd
import tm

rng = np.random.default_rng(42)
df = pd.DataFrame(
    {"y1": rng.normal(0.001, 0.01, 400)},
    index=pd.date_range("2020-01-01", periods=400, freq="B"),
)
data = tm.Data.from_df(df)
model = tm.Model(tm.base.uGaussian())
paths = tm.cvbt(data, model, n_paths=1, k_folds=4, seq_path=True,
                burn_fraction=0, min_burn_points=0)
result = paths[0]["data"].to_df()
print(result.iloc[100:][["s", "w_y1"]].head())
```

The first 100 rows form the initial training window. Exclude them from performance statistics. Skipped rows retain their input values, so start with fresh data. Each subsequent fold fits a copy of the model on earlier observations. A fold boundary restarts the evaluation history. The workflow does not automatically supply prior observations to rolling predictors.

- `cvbt_path` writes into its input. `cvbt` copies the input for each path. A single Data object appears under the key `data`. Dataset keys are preserved.
- The original default includes future training rows. Pass `seq_path=True` explicitly and leave `use_remaining_folds_on_seq_path=False`. After the edits, use `gap=5, seed=42` for five additional excluded observations and repeatable outer trimming. Set both burn parameters to zero to disable random trimming.
- For multiple series, use `Dataset.add(key, df)` and `ModelSet.add(key, model)` with matching keys. The inner validation settings are independent. If using sequential inner folds, account for skipped rows in inner statistics before interpreting the resulting weights.
- `s` is the row-wise sum of positions times returns before fees. `sw` is the strategy allocation. Sequential fees use absolute position changes and exempt the first row. Other fees use gross exposure each row. A fee of 0.001 represents 10 basis points.

## Live inference

Fit the original model separately because cross-validation fits copies. The following continues the example with one future row.

```python
model.estimate(data)
future = df.copy()
future.loc[df.index[-1] + pd.offsets.BDay(1), "y1"] = tm.Y_LIVE_VALUE
weights = model.live(tm.Data.from_df(future))
print(weights)
```

Supply real features for the prediction row and use `T_LIVE_VALUE` for any final auxiliary targets. The placeholders are not realized returns. For performance filtering after the changes, pass history starting at the same boundary as the corresponding evaluation. A single live row with filtering enabled produces zero exposure. This approach recomputes history with the fitted model and does not reconstruct positions from earlier model versions.

## Test scope

The regression suite exercises timestamp units, schema validation, historical and live alignment, filtering, repeated portfolio evaluation, fold boundaries, trimming, fees and a Gaussian backtest. The deterministic feature and allocation doubles isolate column and weight handling. The suite does not establish profitability, validate every estimator, or cover plotting, broker execution or transaction reconciliation.
