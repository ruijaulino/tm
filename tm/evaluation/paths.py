"""Align evaluated returns, account for portfolio trades, then aggregate."""
import numpy as np
import pandas as pd

from ..containers import Data, Dataset
from .bootstrap import DEFAULT_VALIDATION_DRAWS, validate_strategy
from .costs import calculate_fees
from .metrics import performance_summary


# Sort the reporting dates and select the requested date range.
def _window(frame, start, end):
    return frame.sort_index().loc[start or None:end or None]


# Extract returns, asset positions and strategy weights for valid dates.
def _observations(data):
    valid = data.valid
    dates = data.index()[valid]
    weights = pd.DataFrame(data.w[valid], index=dates, columns=data.y_cols)
    return pd.Series(data.s[valid], index=dates), weights, pd.Series(data.sw[valid], index=dates)


# Build one observed return per instrument and date on the reporting calendar.
def _asset_returns(dataset, index):
    """Build one observed return per instrument and date on the reporting calendar."""
    assets = {}
    for key, data in dataset.items():
        for column, values in zip(data.y_cols, data.y.T):
            observed = pd.Series(values, index=data.index()).reindex(index)
            if column in assets:
                previous = assets[column]
                overlap = previous.notna() & observed.notna()
                agree = np.isclose(previous[overlap], observed[overlap], rtol=1e-10, atol=1e-12)
                if not agree.all():
                    date = observed[overlap].index[np.flatnonzero(~agree)[0]]
                    raise ValueError(f"Conflicting returns for {column} on {date} in {key}")
                observed = previous.combine_first(observed)
            assets[column] = observed
    return pd.DataFrame(assets, index=index)


# Return one path's returns, exposures and allocations.
def portfolio_report(dataset, pct_fee=0., seq_fees=False, use_pw=True, multiplier=1.,
                     normalize_sw=False, resample_to="B", net_assets=False,
                     start_date="", end_date=""):
    """Return one path's returns, exposures and allocations.

    Between observations the last position is held and realized return is zero.
    Netting assumes identical target names denote identical instruments.
    """
    if net_assets and isinstance(pct_fee, dict):
        raise ValueError("Netted positions require one common fee rate")
    if not np.isfinite(multiplier):
        raise ValueError("Multiplier must be finite")
    items = {key: _observations(data) for key, data in dataset.items()}
    if not items:
        raise ValueError("Empty portfolio")
    returns = pd.DataFrame({k: item[0] for k, item in items.items()}).sort_index()
    if returns.empty:
        raise ValueError("No evaluated observations")
    weights = pd.DataFrame({k: item[2] for k, item in items.items()}).reindex(returns.index)
    if not use_pw:
        weights = weights.where(weights.isna(), 1.)
    weights = weights.ffill().fillna(0.)
    if normalize_sw:
        weights = weights.div(weights.abs().sum(axis=1).replace(0, 1), axis=0)
    weights *= multiplier
    gross_return = (returns.fillna(0.) * weights).sum(axis=1)
    positions = {}
    fees = pd.Series(0., index=returns.index)
    for key, (_, w, _) in items.items():
        aligned = w.reindex(returns.index).ffill().fillna(0.)
        position = aligned.mul(weights[key], axis=0)
        positions[key] = position
        if not net_assets:
            rate = pct_fee.get(key, 0.) if isinstance(pct_fee, dict) else pct_fee
            fees -= calculate_fees(np.zeros(len(position)), position.values, seq_fees, rate)
    exposure = pd.concat(positions, axis=1)
    if net_assets:
        exposure = exposure.T.groupby(level=1, sort=False).sum().T
        prices = _asset_returns(dataset, exposure.index)
        gross_return = (exposure * prices.fillna(0.)).sum(axis=1)
        fees -= calculate_fees(np.zeros(len(exposure)), exposure.values, seq_fees, pct_fee)
    report = {"returns": gross_return - fees, "fees": fees, "gross": exposure.abs().sum(axis=1),
              "net": exposure.sum(axis=1), "count": weights.ne(0).sum(axis=1),
              "allocations": weights}
    report = {name: _window(value, start_date, end_date) for name, value in report.items()}
    if resample_to is not None:
        for name, series in report.items():
            bins = series.resample(resample_to)
            # Do not introduce observations in periods with no evaluated rows.
            if name in ("returns", "fees"):
                report[name] = bins.sum(min_count=1).dropna()
            else:
                report[name] = bins.last().dropna()
    return report


class Paths(list):
    """Collection of datasets. Numeric methods can run without plots."""

    # Register the supplied item in the collection.
    def add(self, dataset):
        if isinstance(dataset, Data):
            wrapped = Dataset()
            wrapped.add("data", dataset)
            dataset = wrapped
        self.append(dataset)

    # Align path returns, calculate summary statistics and run bootstrap validation.
    def _finish(self, results, sr_mult, n_boot, block_size, alpha, alpha_n, seed, view, simple=False):
        if not results:
            raise ValueError("No paths to process")
        frame = pd.concat(results, axis=1).sort_index()
        frame.columns = [f"path_{i + 1}" for i in range(len(results))]
        if frame.empty:
            raise ValueError("No evaluated observations in the requested window")
        self.summary = performance_summary(frame, sr_mult, view=view)
        if seed is None:
            seed = getattr(self, "bootstrap_seed", None)
        self.validation = validate_strategy(frame, n_boot, sr_mult, alpha, alpha_n,
                                            block_size=block_size, view=view, seed=seed)
        if view:
            from .plots import equity_curve, returns_distribution
            equity_curve(frame.fillna(0.).values, frame.index)
            if not simple:
                returns_distribution(frame.stack().values)
        return frame

    # Deduct strategy fees and summarize the selected strategy across paths.
    def post_process(self, pct_fee=0., seq_fees=False, sr_mult=np.sqrt(250), n_boot=DEFAULT_VALIDATION_DRAWS,
                     block_size=20, alpha=0.05, alpha_n=1000, key=None, start_date="",
                     end_date="", simple_view=False, view=True, seed=None):
        if not self:
            raise ValueError("No paths to process")
        if key is None:
            key = next(iter(self[0]))
        results, positions = [], []
        for dataset in self:
            s, w, _ = _observations(dataset[key])
            adjusted = calculate_fees(s.values, w.values, seq_fees, pct_fee)
            results.append(_window(pd.Series(adjusted, index=s.index), start_date, end_date))
            positions.append(w)
        out = self._finish(results, sr_mult, n_boot, block_size, alpha, alpha_n, seed, view, simple_view)
        if view and not simple_view:
            from .plots import visualize_weights
            arrays = [w.reindex(out.index).to_numpy() for w in positions]
            visualize_weights(np.stack(arrays, axis=2), out.index, list(positions[0].columns))
        return out

    # Build one portfolio report per path and summarize the resulting returns.
    def portfolio_post_process(self, pct_fee=0., seq_fees=False, sr_mult=np.sqrt(250),
                               n_boot=DEFAULT_VALIDATION_DRAWS, block_size=20, alpha=0.05, alpha_n=1000,
                               view_weights=True, use_pw=True, multiplier=1, start_date="",
                               end_date="", resample_to="B", normalize_sw=False,
                               view_individual_weights=False, view=True, seed=None, net_assets=False):
        self.reports = [
            portfolio_report(dataset, pct_fee, seq_fees, use_pw, multiplier, normalize_sw,
                             resample_to, net_assets, start_date, end_date)
            for dataset in self
        ]
        out = self._finish([r["returns"] for r in self.reports], sr_mult, n_boot, block_size,
                           alpha, alpha_n, seed, view)
        if view and view_weights:
            from .plots import plot_portfolio
            combined = {k: pd.concat([r[k] for r in self.reports], axis=1, keys=out.columns)
                        for k in ("gross", "net", "count", "allocations")}
            plot_portfolio(combined, view_individual_weights)
        return out
