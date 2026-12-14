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

Pass an estimator to `tm.Model(base_model=...)`. Import estimators from `tm.models.estimators`.

| Family | Examples | Inputs |
| --- | --- | --- |
| Regression | `ConstantRegression()`, `LinearRegression()`, `BayesianLinearRegression(prior="ridge")` | One target and, except for the constant baseline, features |
| State | `StateModel()`, `EnsembleStateModel()`, `ThresholdStateModel(th=0)` | One state column, multiple state columns, or one continuous feature for the threshold model |
| Rolling | `RollingMean()`, `RollingPrecisionWeightedMean()`, `RollingVariance(StateModel())`, `RollingCovariance(RollingMean())` | Return history plus any inputs required by the wrapped estimator |

Rolling predictions use observations through the previous row by default.
The low-level `rollmean`, `rollvar` and `rollcov` helpers in `tm.models.estimators.rolling`
include the current row. Use their `predictive_` versions for lagged output.
Variance and covariance helpers compute uncentered second moments.

The original source and research notebooks are preserved in `legacy/base/`
outside the installed package. The old converter classes are archived there.
Load older saved models with the package version that created them.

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
model = tm.Model(base_model=tm.models.estimators.BayesianLinearRegression())
paths = tm.cvbt(
    data, model, n_paths=1, k_folds=4, seq_path=True,
    burn_fraction=0, min_burn_points=0,
)

# Four equal folds. The first 100 rows are training only.
result = paths[0]["data"].to_df().query("valid")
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
    models.add(key, tm.Model(base_model=tm.models.estimators.BayesianLinearRegression()))

paths = tm.cvbt(
    dataset, models, n_paths=1, k_folds=4, seq_path=True,
    burn_fraction=0, min_burn_points=0,
)

# Each contribution is the strategy return times its portfolio allocation.
contributions = pd.DataFrame(index=dates[100:])
for key, strategy in paths[0].items():
    result = strategy.to_df().query("valid")
    contributions[key] = result["s"] * result["sw"]

portfolio = contributions.sum(axis=1, min_count=len(signals))
print(contributions.assign(portfolio=portfolio).head())
print(f"Mean daily portfolio return: {portfolio.mean():.4%}")
```

The allocation `sw` scales the whole strategy. The asset position `w_y1` is already reflected in `s`. Multiplying by the position again would double-count it. The example requires both contributions on each date. For different trading calendars, decide how to handle missing observations before combining returns.

## Backtest settings

- **Default validation** (`seq_path=False`) evaluates every fold and trains on the remaining folds, which can include later observations. Both examples explicitly use `seq_path=True` for walk-forward validation. This skips the first fold and trains only on earlier observations when `use_remaining_folds_on_seq_path=False`.
- **Training windows** restart evaluation history at each fold. Rolling models may need additional warm-up rows. Both examples exclude the initial training fold. Use the returned `valid` mask to select evaluated rows for any fold count.
- **Random trimming** is disabled in the examples. Set both burn parameters above zero to trim training windows. Use `seed=42` to reproduce outer trimming, nested splits and the default reporting bootstrap. An explicit inner or reporting seed overrides its derived seed. Custom estimators must manage their own randomness.
- **Gap** excludes additional observations per series after trimming. For example, `gap=5` removes the five retained training observations nearest each side of the test window.
- **Results** from `cvbt` are copies. Each path is a dataset keyed by strategy name, or by `"data"` for a single strategy. `cvbt_path` writes into its input. Each run clears prior results. Skipped rows have `evaluated=False`. Evaluated rows with finite returns and positions have `valid=True`, including genuine zero positions.
- **Fees** are excluded from both examples. In post-processing, `pct_fee=0.001` means 10 basis points. Sequential fees use absolute changes in positions and exempt the first row. Otherwise the fee applies to gross exposure on each row.

## Portfolio reports

Continue from the ensemble example. Both reporting methods return one column per path. Use
`view=False` for numerical results without plots. Date bounds are inclusive and apply to
output dates after resampling. Fees are calculated before the date filter, retaining
turnover from the previous observation.

```python
net = paths.portfolio_post_process(
    pct_fee=0.001, seq_fees=True, net_assets=True,
    resample_to=None, view=False, seed=42,
)
print(paths.summary)
print(paths.validation)
report = paths.reports[0]
print(pd.concat([report["gross"], report["net"], report["fees"]],
                axis=1, keys=["gross", "net", "fees"]).head())
```

- Each strategy's traded position is its asset weight multiplied by its strategy allocation and the portfolio multiplier. Sequential fees apply to changes in that position, including allocation changes. The first observation has no entry fee. Nonsequential fees apply to gross exposure.
- By default each strategy trades separately. With `net_assets=True`, identical target labels identify one instrument and use a common fee rate. Overlapping returns must agree. On each reporting date, every carried position in that instrument earns the same observed return. An instrument with no observation on that date earns zero.
- On different calendars, the last positions and allocations carry forward with zero new return until the next observation. Include explicit zero positions to close a strategy. Gross exposure sums absolute positions and net exposure sums signed positions. Resampled returns and costs are additive. Exposures are end-of-bin snapshots.
- `paths.post_process(key="value", view=False)` selects one strategy before portfolio allocation. Both methods update `paths.summary` and `paths.validation`. Portfolio reporting additionally stores one dictionary per path in `paths.reports`.
- `tm.validate_strategy` reports the worst path's annualized Sharpe, evaluated sample size, moving-block percentile interval, usable draw count and Gaussian tail approximation. The decision compares the fitted probability below zero with `alpha / alpha_n`. The interval uses unadjusted `alpha`. Very small tail probabilities depend heavily on the normal approximation. Undefined or insufficient samples do not pass. `tm.valid_strategy` retains the boolean API.

## Fitting and allocation

Shared models align features by training name before pooling. They require matching input sets and target order. Per-series transforms and allocation scales are fitted independently. The pooled fit does not modify the supplied datasets.

Each independent strategy requires its own model instance. Use `model.copy()` when registering the same configuration under another key.
Each `Model` takes its own copies of the supplied estimator, transforms and allocation. Inspect the fitted components through the model.

Inverse-volatility models require targets in their original units. Feature transforms are supported. Assets with zero observed rolling risk receive zero exposure until positive risk is observable. Built-in allocation calibration uses active observations for each asset and excludes rows with no active assets.

Bootstrap validation exposes `status`, `discarded_fraction` and `tail_upper_bound`. For acceptance, both the fitted tail probability and the one-sided binomial upper bound must fall below the adjusted threshold. The bound counts undefined draws as adverse. With the default threshold of 0.00005, even 1,000 favorable draws give insufficient resolution for acceptance. Inspect `status` to distinguish an inconclusive result from rejection.

`Optimal` validates covariance predictions for symmetry and positive semidefiniteness before regularization. Estimators that intentionally return a general risk-scaling matrix declare `risk_kind = "scaling"`. Raw rolling covariance preserves small second moments after warm-up.

| Setting | Behavior |
| --- | --- |
| `ModelSet(min_points_oos=51)` | Warn and exclude signed strategies with fewer evaluated inner observations. Inspect `oos_stats` after fitting. |
| `sw_method` | `eq` equal, `k` proportional to allocation scale, `sr` positive Sharpe, `iv` inverse volatility, `g` positive mean divided by variance. Positive scores are quantile-capped and normalized. An all-zero portfolio remains in cash. |
| `sw_signed` | Screen out nonpositive inner means. The `sr`, `iv` and `g` methods always enable the screen. Set `inner_cv_params={"seq_path": True}` for chronological inner folds. |
| `Optimal(var_floor=1e-12, regularization=0, min_k=1e-10)` | Floor the risk diagonal, then add diagonal regularization. Multivariate solves discard singular values below the larger of the floor and 1e-12 times the largest singular value. A near-zero leverage scale uses unit normalization. |
| `model.set_external_multiplier(value)` | Scale positions before the absolute limit and rounding. A zero multiplier disables exposure. |
| `StateModel(shrinkage=0, min_effective_points=0)` | Optionally shrink state means toward the training mean using the effective observation count. Unknown, suppressed or insufficient states use `fallback_mean=0` and `fallback_var=1`. Missing states raise an error. |

The default `k` portfolio score partly offsets the within-strategy division by `k`.
Choose `eq` to preserve the relative effect of that scaling. Both historical and live
predictions restart rolling history and the performance filter at changes in `msidx`.
The low-level rolling helpers accept `msidx=` as a keyword. Inverse-volatility
estimators return a risk scaling matrix for allocation, which can be nonsymmetric.
Other covariance wrappers estimate uncentered cross moments.

Refitting clears learned clipping and centering values. Changes to scaling, sequence
boundaries, portfolio turnover and evaluated rows can change historical results.
Re-run earlier studies before comparing them. Load only trusted serialized models.
Older datasets without evaluation masks should be evaluated again before reporting.
