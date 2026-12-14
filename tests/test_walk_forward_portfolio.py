import numpy as np
import pandas as pd

import tm
from tm.models.estimators import LinearRegression


# Check walk forward live positions and netted portfolio.
def test_walk_forward_live_positions_and_netted_portfolio():
    dates = pd.bdate_range("2024-01-02", periods=12)
    training_signal = np.array([1, -1, 1, -1, 1, -1])
    asset_returns = np.r_[0.01 * training_signal, .02, .03, -.04, .05, .02, -.01]
    signals = {
        "a": np.r_[training_signal, 1, 1, -1, -1, 1, 1],
        "b": np.r_[-training_signal, -1, 1, -1, 1, 1, -1],
    }
    data = tm.Dataset()
    training = tm.Dataset()
    models = tm.ModelSet(sw_method="eq", sw_signed=False)
    for key, signal in signals.items():
        frame = pd.DataFrame({"y1": asset_returns, "x1": signal}, index=dates)
        data.add(key, frame)
        training.add(key, frame.iloc[:6])
        models.add(key, tm.Model(LinearRegression(intercept=False)))

    paths = tm.cvbt(data, models, n_paths=1, k_folds=2, seq_path=True,
                    min_burn_points=0, burn_fraction=0, seed=7)
    # Each regression fits the first six dates exactly (slopes +.01 and -.01).
    # With residual variance at the floor, Optimal caps each position at +/-1.
    positions = {"a": [1, 1, -1, -1, 1, 1], "b": [1, -1, 1, -1, -1, 1]}
    for key, expected in positions.items():
        backtest = paths[0][key]
        np.testing.assert_array_equal(backtest.valid, np.arange(12) >= 6)
        np.testing.assert_allclose(backtest.w[6:, 0], expected)
        np.testing.assert_allclose(backtest.sw[6:], .5)

    # Replay the same fit and fold history, hiding today's return at each decision.
    live_model = models.copy().estimate(training)
    for day in range(6):
        history = tm.Dataset()
        for key in signals:
            observed = data[key][6:7 + day].copy()
            observed.y[-1] = tm.Y_LIVE_VALUE
            history.add(key, observed)
        live = live_model.live(history)
        for key in signals:
            np.testing.assert_allclose(live[key]["w"], paths[0][key].w[6 + day])
            assert live[key]["sw"] == .5

    returns = paths.portfolio_post_process(
        pct_fee=.001, seq_fees=True, net_assets=True, resample_to=None,
        view=False, n_boot=20, block_size=2, seed=7,
    )
    report = paths.reports[0]
    # Each strategy has half the capital. On day three both reverse, but their
    # orders cancel. The first entry from cash is exempt from sequential fees.
    expected_net = [1, 0, 0, -1, 0, 1]
    expected_trades = [1, -1, 0, -1, 1, 1]
    expected_fees = [0, .001, 0, .001, .001, .001]
    expected_returns = [.02, -.001, 0, -.051, -.001, -.011]
    np.testing.assert_array_equal(returns.index.to_numpy(), dates[6:].to_numpy())
    np.testing.assert_allclose(report["net"], expected_net)
    np.testing.assert_allclose(np.diff(report["net"], prepend=0), expected_trades)
    np.testing.assert_allclose(report["fees"], expected_fees)
    np.testing.assert_allclose(returns["path_1"], expected_returns)
