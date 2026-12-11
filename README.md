# tm

`tm` fits trading models, turns predictions into positions and evaluates strategies on historical data. Use `Data` and `Model` for one strategy, or pair a `Dataset` with a `ModelSet` to combine strategies.

## Install

Run these commands from the repository root in an activated Python environment.

```sh
python -m pip install -e ".[test]"
python -m pytest -q tests
```

For installation without test dependencies, use `python -m pip install -e .`.

## Choose a base model

Pass an estimator to `tm.Model(base_model=...)`. Import estimators from `tm.base`.

| Family | Examples | Inputs |
| --- | --- | --- |
| Regression | `ConstantRegression()`, `LinearRegression()`, `BayesianLinearRegression(prior="ridge")` | One target and, except for the constant baseline, features |
| State | `StateModel()`, `EnsembleStateModel()`, `ThresholdStateModel(th=0)` | One state column, multiple state columns, or one continuous feature for the threshold model |
| Rolling | `RollingMean()`, `RollingPrecisionWeightedMean()`, `RollingVariance(StateModel())`, `RollingCovariance(RollingMean())` | Return history plus any inputs required by the wrapped estimator |

Rolling predictions use observations through the previous row by default.
The low-level `rollmean`, `rollvar` and `rollcov` helpers in `tm.base.rolling`
include the current row. Use their `predictive_` versions for lagged output.
Variance and covariance helpers compute uncentered second moments.

The original source and research notebooks are preserved in `legacy/base/`
outside the installed package. The old converter classes are archived there.
Saved models that reference moved modules may require the original checkout.

## Prepare your data

Pass a pandas DataFrame with a strictly increasing datetime index. Use one observation per second at most. Timestamps are stored in whole seconds and returned as timezone-naive UTC dates. Use unique column names and finite, floating-point returns and features.

| Columns | What to provide |
| --- | --- |
| `y1`, `y2`, … | Returns earned during the predicted period, in decimal units |
| `x1`, `x2`, … | Features available when choosing the position |
| `z1` | Optional discrete state |
| `t1` | Optional auxiliary target that is not traded |
| `msidx` | Optional sequence identifier. A change starts a new segment. |

Keep targets in training order. Features are matched by name. If a closing price becomes available only after the trading decision, lag it before constructing the feature.

## Single strategy

This example uses a Bayesian linear regression to predict one asset's return from a signal. The synthetic signal is known before each return. Both examples run independently.

```python
import numpy as np
import pandas as pd
import tm

rng = np.random.default_rng(42)
dates = pd.bdate_range("2020-01-01", periods=400)
signal = rng.normal(size=len(dates))
returns = 0.002 * signal + rng.normal(0, 0.01, len(dates))
frame = pd.DataFrame({"y1": returns, "x1": signal}, index=dates)

data = tm.Data.from_df(frame)
model = tm.Model(base_model=tm.base.BayesianLinearRegression())
paths = tm.cvbt(
    data, model, n_paths=1, k_folds=4, seq_path=True,
    burn_fraction=0, min_burn_points=0,
)

# Four equal folds. The first 100 rows are training only.
result = paths[0]["data"].to_df().loc[dates[100]:]
print(result[["y1", "w_y1", "s"]].head())
print(f"Mean daily strategy return: {result['s'].mean():.4%}")
```

`w_y1` is the position in the asset. The strategy return `s` is the sum of positions times realized returns before fees. Here, `s = w_y1 × y1`.

### Get the next position

Continue from the single-strategy example. Cross-validation fits copies, so fit the original model before calling `live`. Supply the next known feature and mark the unknown return with the live placeholder.

```python
model.estimate(data)
future = frame.copy()
next_date = dates[-1] + pd.offsets.BDay(1)
future.loc[next_date, ["y1", "x1"]] = [tm.Y_LIVE_VALUE, 0.35]
position = model.live(tm.Data.from_df(future))
print(f"Next position: {position[0]:.4f}")
```

Use `tm.T_LIVE_VALUE` for unknown auxiliary targets. If you enable `performance_alpha`, include history from the same boundary used in evaluation. With only the prediction row, the filter starts at zero exposure.

## Strategy ensemble

Two models trade the same asset using different signals. Give each strategy a matching key in the dataset and model set. Both frames share the same returns and dates. Setting `sw_method="eq"` and `sw_signed=False` gives each strategy half the portfolio, without screening on inner backtest performance.

```python
import numpy as np
import pandas as pd
import tm

rng = np.random.default_rng(7)
dates = pd.bdate_range("2020-01-01", periods=400)
signals = {"value": rng.normal(size=400), "trend": rng.normal(size=400)}
returns = (0.0015 * signals["value"] + 0.002 * signals["trend"]
           + rng.normal(0, 0.01, len(dates)))

dataset = tm.Dataset()
models = tm.ModelSet(sw_method="eq", sw_signed=False)
for key, signal in signals.items():
    frame = pd.DataFrame({"y1": returns, "x1": signal}, index=dates)
    dataset.add(key, frame)
    models.add(key, tm.Model(base_model=tm.base.BayesianLinearRegression()))

paths = tm.cvbt(
    dataset, models, n_paths=1, k_folds=4, seq_path=True,
    burn_fraction=0, min_burn_points=0,
)

# Each contribution is the strategy return times its portfolio allocation.
contributions = pd.DataFrame(index=dates[100:])
for key, strategy in paths[0].items():
    result = strategy.to_df().loc[dates[100]:]
    contributions[key] = result["s"] * result["sw"]

portfolio = contributions.sum(axis=1, min_count=len(signals))
print(contributions.assign(portfolio=portfolio).head())
print(f"Mean daily portfolio return: {portfolio.mean():.4%}")
```

The allocation `sw` scales the whole strategy. The asset position `w_y1` is already reflected in `s`. Multiplying by the position again would double-count it. The example requires both contributions on each date. For different trading calendars, decide how to handle missing observations before combining returns.

## Backtest settings

- **Default validation** (`seq_path=False`) evaluates every fold and trains on the remaining folds, which can include later observations. Both examples explicitly use `seq_path=True` for walk-forward validation. This skips the first fold and trains only on earlier observations when `use_remaining_folds_on_seq_path=False`.
- **Training windows** restart evaluation history at each fold. Rolling models may need additional warm-up rows. Both examples exclude the initial training fold. Adjust the cutoff for other sample sizes, fold counts or starting folds.
- **Random trimming** is disabled in the examples. Set both burn parameters above zero to trim training windows. Use `seed=42` to reproduce outer trimming across paths. Estimators and inner validation may have separate random state.
- **Gap** excludes additional observations per series after trimming. For example, `gap=5` removes the five retained training observations nearest each side of the test window.
- **Results** from `cvbt` are copies. Each path is a dataset keyed by strategy name, or by `"data"` for a single strategy. `cvbt_path` writes into its input. Skipped rows retain their previous values.
- **Fees** are excluded from both examples. In post-processing, `pct_fee=0.001` means 10 basis points. Sequential fees use absolute changes in positions and exempt the first row. Otherwise the fee applies to gross exposure on each row.
