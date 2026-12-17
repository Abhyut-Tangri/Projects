"""Builds the 6-panel dashboard figure from a prices DataFrame."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from . import metrics as m


def build_dashboard(prices):
    rets = m.with_portfolio(m.daily_returns(prices))
    names = list(rets.columns)
    colors = {n: plt.cm.tab10(i) for i, n in enumerate(names)}
    colors["Portfolio"] = "black"
    stocks = [n for n in names if n != "Portfolio"]
    table = m.summary_table(rets)

    fig, ax = plt.subplots(2, 3, figsize=(20, 11))
    fig.suptitle(
        f"Stock Portfolio Dashboard  |  {prices.index[0]:%b %Y} - {prices.index[-1]:%b %Y}  |  "
        "Portfolio = equal weight",
        fontsize=16, fontweight="bold",
    )

    # 1. Growth of $1
    g = m.cumulative_growth(rets)
    for n in names:
        ax[0, 0].plot(g.index, g[n], label=n, color=colors[n], lw=2.5 if n == "Portfolio" else 1.2)
    ax[0, 0].set(title="Growth of $1 invested", ylabel="Value ($)")
    ax[0, 0].legend(fontsize=8, ncol=2)

    # 2. Rolling volatility
    rv = m.rolling_volatility(rets)
    for n in names:
        ax[0, 1].plot(rv.index, rv[n] * 100, color=colors[n], lw=2.5 if n == "Portfolio" else 1.0)
    ax[0, 1].set(title="Rolling 30-day volatility (annualized)", ylabel="%")

    # 3. Correlation heatmap
    c = m.correlations(rets[stocks])
    im = ax[0, 2].imshow(c, cmap="RdYlGn_r", vmin=-1, vmax=1)
    ax[0, 2].set_xticks(range(len(stocks)), stocks, rotation=45)
    ax[0, 2].set_yticks(range(len(stocks)), stocks)
    for i in range(len(stocks)):
        for j in range(len(stocks)):
            ax[0, 2].text(j, i, f"{c.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
    ax[0, 2].set_title("Correlation of daily returns")
    fig.colorbar(im, ax=ax[0, 2], fraction=0.046)

    # 4. Drawdowns
    dd = m.drawdowns(rets)
    for n in names:
        ax[1, 0].plot(dd.index, dd[n] * 100, color=colors[n], lw=2.5 if n == "Portfolio" else 1.0)
    ax[1, 0].fill_between(dd.index, dd["Portfolio"] * 100, 0, color="black", alpha=0.12)
    ax[1, 0].set(title="Drawdown (% below previous peak)", ylabel="%")

    # 5. Risk vs return
    for n in names:
        x, y = table.loc[n, "Volatility"] * 100, table.loc[n, "Return"] * 100
        ax[1, 1].scatter(x, y, s=140 if n == "Portfolio" else 70, color=colors[n], zorder=3)
        ax[1, 1].annotate(n, (x, y), xytext=(6, 5), textcoords="offset points", fontsize=9)
    ax[1, 1].axhline(0, color="grey", lw=0.8)
    ax[1, 1].set(title="Risk vs return (up and left is better)", xlabel="Volatility (%/yr)", ylabel="Return (%/yr)")

    # 6. Summary table
    ax[1, 2].axis("off")
    cells = [[n, f"{r.Return:.1%}", f"{r.Volatility:.1%}", f"{r.Sharpe:.2f}", f"{r['Max Drawdown']:.1%}"]
             for n, r in table.iterrows()]
    t = ax[1, 2].table(cellText=cells, colLabels=["", "Return", "Volatility", "Sharpe", "Max DD"],
                       loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(11)
    t.scale(1, 1.8)
    ax[1, 2].set_title("Summary (annualized)")

    for a in (ax[0, 0], ax[0, 1], ax[1, 0], ax[1, 1]):
        a.grid(alpha=0.3)
    for a in (ax[0, 0], ax[0, 1], ax[1, 0]):
        a.xaxis.set_major_formatter(mdates.ConciseDateFormatter(a.xaxis.get_major_locator()))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    return fig
