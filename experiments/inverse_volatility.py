"""Run from the repository root with python -m experiments.inverse_volatility.

In a notebook call compare(prices) on the original wide daily price frame.
Returns the summary, net daily returns and final asset weights by experiment.
"""
import numpy as np
import pandas as pd
import tm
from tm.evaluation.costs import calculate_fees, turnover
from tm.models.estimators import RollingEqualSharpe, RollingInverseVolatility


def compare(prices, *, fee=0.0001, lag=0, folds=5, sequential=False,
            sw_multipliers=None, sw_clip_quantile=0.9):
    if not prices.index.is_monotonic_increasing or not prices.index.is_unique:
        raise ValueError("Prices require unique, increasing dates")
    if not prices.columns.is_unique or prices.shape[1] < 2:
        raise ValueError("Expected at least two distinct assets")
    returns = prices.pct_change(fill_method=None).dropna()
    y = returns.to_numpy()
    print(f"{len(returns)} common returns from {len(prices)} price rows")
    params = dict(phi=.93, phi_frac_cover=.99, min_points=10, lag=lag)
    # Fixed burns ensure identical training dates across Dataset and Data.
    cv = dict(n_paths=1, k_folds=folds, seq_path=sequential, seed=42,
              burn_fraction=0., min_burn_points=10)
    many = tm.Dataset()
    for name in returns:
        many.add(name, returns[[name]].set_axis(["y"], axis=1))
    joint = tm.Data.from_df(returns.set_axis(
        [f"y{i+1}" for i in range(y.shape[1])], axis=1))

    def fit(mode, single, shrinkage=1., custom=False):
        alloc = tm.Optimal(normalization=mode, clip_quantile=.95, k_std=3, max_w=1)
        if single:
            model = tm.ModelSet(sw_method="k", sw_signed=False,
                                sw_clip_quantile=sw_clip_quantile if custom else 1.,
                                sw_multipliers=sw_multipliers if custom else None,
                                inner_cv_params={"k_folds": 3})
            for name in returns:
                model.add(name, model=tm.Model(RollingInverseVolatility(**params),
                                              allocation=alloc))
        else:
            model = tm.Model(RollingEqualSharpe(**params, shrinkage=shrinkage),
                             allocation=alloc)
        path = tm.cvbt(many if single else joint, model, **cv)[0]
        series = [path[name] for name in returns] if single else [path["data"]]
        valid = series[0].valid
        for d in series:
            np.testing.assert_array_equal(d.valid, valid)
        local = np.column_stack([d.w[valid] for d in series])
        w = local * np.column_stack([d.sw[valid] for d in series]) if single else local
        active = local != 0
        capped = np.mean(abs(local[active]) >= 1.) if active.any() else np.nan
        return pd.DataFrame(w, index=returns.index[valid], columns=returns.columns), capped

    # Compare pre-calibration positions on identical histories.
    raw = tm.Optimal(raw_only=True)
    mu, cov = RollingEqualSharpe(**params, shrinkage=1).posterior_predictive(y)
    multi = raw.get_weight(mu, cov)
    uni = RollingInverseVolatility(**params)
    separate = []
    for col in y.T:
        m, scale = uni.posterior_predictive(col)
        separate.append(raw.get_weight(m[:, None], scale[:, None, None],
                                       risk_kind="scaling")[:, 0])
    separate = np.column_stack(separate)
    print("Maximum raw weight difference:", np.max(abs(multi - separate)))
    np.testing.assert_allclose(multi, separate, rtol=1e-8, atol=1e-10)

    stats, net, weights = {}, {}, {}
    for mode in ("std", "mean", "rms"):
        cases = {"uni": fit(mode, True), "multi": fit(mode, False)}
        if mode == "rms":
            cases["uni_custom"] = fit(mode, True, custom=True)
            cases["multi_corr"] = fit(mode, False, shrinkage=.2)
        reference = cases["multi"][0]
        for case, (frame, capped) in cases.items():
            pd.testing.assert_index_equal(frame.index, reference.index)
            key = mode + "_" + case
            weights[key] = frame
            w = frame.to_numpy()
            pnl = (frame * returns.loc[frame.index]).sum(axis=1)
            net[key] = pd.Series(calculate_fees(pnl, w, True, fee), index=frame.index)
            gross = frame.abs().sum(axis=1)
            def shares(x):
                return x.div(x.abs().sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
            diff = (shares(frame) - shares(reference)).abs().sum(axis=1)
            vol = net[key].std()
            stats[key] = dict(cap_fraction=capped, gross=gross.mean(),
                              share_L1=diff.mean(), turnover=turnover(w, True).mean(),
                              annual_mean=250*net[key].mean(), annual_vol=np.sqrt(250)*vol,
                              sharpe=np.sqrt(250)*net[key].mean()/vol if vol else np.nan)
    return pd.DataFrame(stats).T, pd.DataFrame(net), weights


def demo_prices():
    rng = np.random.default_rng(42)
    shocks = rng.normal(size=(1500, 5)) + .5*rng.normal(size=(1500, 1))
    r = (shocks + .025) * np.geomspace(.003, .03, 5)
    return pd.DataFrame(100*(1+r).cumprod(axis=0), columns=list("ABCDE"),
                        index=pd.bdate_range("2018-01-01", periods=len(r)))


if __name__ == "__main__":
    summary, net, weights = compare(demo_prices(), sw_multipliers={"A": .5})
    print(summary.round(5).to_string())
