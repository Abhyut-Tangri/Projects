"""Dashboard plots. Each panel is its own function (draws on an axes) so the CLI image
and the Streamlit UI share the same plotting code."""
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from . import metrics as m


def make_context(prices, weights=None, risk_free=0.0):
    """Compute everything the panels need once."""
    rets = m.with_portfolio(m.daily_returns(prices), weights)
    names = list(rets.columns)
    colors = {n: plt.cm.tab10(i % 10) for i, n in enumerate(names)}
    colors["Portfolio"] = "black"
    return SimpleNamespace(
        rets=rets, names=names, colors=colors, stocks=[n for n in names if n != "Portfolio"],
        table=m.summary_table(rets, risk_free), prices=prices,
    )


def _lw(n):
    return 2.5 if n == "Portfolio" else 1.1


def _dates(ax):
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    ax.grid(alpha=0.3)


def plot_growth(ax, c):
    g = m.cumulative_growth(c.rets)
    for n in c.names:
        ax.plot(g.index, g[n], label=n, color=c.colors[n], lw=_lw(n))
    ax.set(title="Growth of $1 invested", ylabel="Value ($)")
    ax.legend(fontsize=8, ncol=2)
    _dates(ax)


def plot_rolling_vol(ax, c):
    rv = m.rolling_volatility(c.rets)
    for n in c.names:
        ax.plot(rv.index, rv[n] * 100, color=c.colors[n], lw=_lw(n), label=n)
    ax.set(title="Rolling 30-day volatility (annualized)", ylabel="%")
    _dates(ax)


def plot_correlation(ax, c, fig):
    corr = m.correlations(c.rets[c.stocks])
    k = len(c.stocks)
    im = ax.imshow(corr, cmap="RdYlGn_r", vmin=-1, vmax=1)
    ax.set_xticks(range(k), c.stocks, rotation=45)
    ax.set_yticks(range(k), c.stocks)
    for i in range(k):
        for j in range(k):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax.set_title("Correlation of daily returns")
    fig.colorbar(im, ax=ax, fraction=0.046)


def plot_drawdown(ax, c):
    dd = m.drawdowns(c.rets)
    for n in c.names:
        ax.plot(dd.index, dd[n] * 100, color=c.colors[n], lw=_lw(n), label=n)
    ax.fill_between(dd.index, dd["Portfolio"] * 100, 0, color="black", alpha=0.12)
    ax.set(title="Drawdown (% below previous peak)", ylabel="%")
    _dates(ax)


def plot_risk_return(ax, c):
    for n in c.names:
        x, y = c.table.loc[n, "Volatility"] * 100, c.table.loc[n, "Return"] * 100
        ax.scatter(x, y, s=140 if n == "Portfolio" else 70, color=c.colors[n], zorder=3)
        ax.annotate(n, (x, y), xytext=(6, 5), textcoords="offset points", fontsize=9)
    ax.axhline(0, color="grey", lw=0.8)
    ax.set(title="Risk vs return (up and left is better)", xlabel="Volatility (%/yr)", ylabel="Return (%/yr)")
    ax.grid(alpha=0.3)


def plot_summary(ax, c):
    ax.axis("off")
    cells = [[n, f"{r.Return:.1%}", f"{r.Volatility:.1%}", f"{r.Sharpe:.2f}", f"{r['Max Drawdown']:.1%}"]
             for n, r in c.table.iterrows()]
    t = ax.table(cellText=cells, colLabels=["", "Return", "Volatility", "Sharpe", "Max DD"],
                 loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(11)
    t.scale(1, 1.8)
    ax.set_title("Summary (annualized)")


def build_dashboard(prices, weights=None, risk_free=0.0):
    c = make_context(prices, weights, risk_free)
    fig, ax = plt.subplots(2, 3, figsize=(20, 11))
    label = "equal weight" if weights is None else "custom weights"
    fig.suptitle(
        f"Stock Portfolio Dashboard  |  {prices.index[0]:%b %Y} - {prices.index[-1]:%b %Y}  |  "
        f"Portfolio = {label}",
        fontsize=16, fontweight="bold",
    )
    plot_growth(ax[0, 0], c)
    plot_rolling_vol(ax[0, 1], c)
    plot_correlation(ax[0, 2], c, fig)
    plot_drawdown(ax[1, 0], c)
    plot_risk_return(ax[1, 1], c)
    plot_summary(ax[1, 2], c)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig
