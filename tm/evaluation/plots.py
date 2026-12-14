"""Optional presentation of computed results."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Plot cumulative strategy performance over the observation dates.
def equity_curve(s, ts, color='g', pct_fee=0, title: str='Equity curve'):
    """Plot cumulative additive returns for each path.

    pct_fee is retained for call compatibility; fees must already be in s."""
    s_df = pd.DataFrame(np.cumsum(s, axis=0), index=ts)
    s_df.plot(color=color, title=title, legend=False)
    plt.grid(True)
    plt.show()

# Plot the distribution of observed strategy returns.
def returns_distribution(s, pct_fee=0, bins=50):
    """Plot the pooled return distribution across all paths.

    pct_fee is retained for call compatibility and is not applied here."""
    title = 'Strategy returns distribution'
    plt.title(title)
    plt.hist(s.ravel(), bins=bins, density=True)
    plt.grid(True)
    plt.show()

# Plot asset positions over time across evaluation paths.
def visualize_weights(w, ts, cols=None, view_individual_weights=True):
    """Plot signed and absolute weight totals, then individual assets.

    w has shape (time, assets, paths). ts supplies the time index; cols optionally
    supplies asset labels. A single asset only produces the two total plots.
    Set view_individual_weights=False to show only the two aggregate plots."""
    aux = pd.DataFrame(np.sum(w, axis=1), index=ts)
    aux.plot(title='Weights sum', legend=False)
    plt.grid(True)
    plt.show()
    aux = pd.DataFrame(np.sum(np.abs(w), axis=1), index=ts)
    aux.plot(title='Total Leverage', legend=False)
    plt.grid(True)
    plt.show()
    p = w.shape[1]
    if view_individual_weights and p > 1:
        for i in range(p):
            title = 'Weight for asset %s' % (i + 1) if cols is None else 'Weight for ' + cols[i]
            aux = pd.DataFrame(w[:, i, :], index=ts)
            aux.plot(title=title, legend=False)
            plt.grid(True)
            plt.show()

# Plot the distribution of bootstrap Sharpe estimates.
def plot_bootstrap(samples):
    plt.hist(samples, bins=40, density=True)
    plt.axvline(0)
    plt.title("Worst path bootstrap Sharpe")
    plt.show()


# Plot portfolio exposures and strategy allocations.
def plot_portfolio(report, individual):
    for name in ("gross", "net", "count"):
        report[name].plot(title=name, legend=False)
        plt.show()
    if individual:
        report["allocations"].plot(title="Strategy allocations")
        plt.show()
