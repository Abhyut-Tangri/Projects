"""Streamlit UI. Run: streamlit run app.py"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import streamlit as st

from src import dashboard as d
from src.data import fetch_prices

CACHE_DIR = Path(__file__).parent / "data" / "cache"
DEFAULT = "AAPL MSFT JNJ XOM JPM NVDA"

st.set_page_config(page_title="Stock Portfolio Dashboard", layout="wide")
st.title("Stock Portfolio Dashboard")


@st.cache_data(show_spinner="Downloading prices...", ttl=6 * 3600)
def load(tickers, years, refresh_token):
    cache = CACHE_DIR / f"{'_'.join(sorted(tickers))}_{years}y.csv"
    return fetch_prices(list(tickers), years=years, refresh=refresh_token > 0, cache=cache)


with st.sidebar:
    st.header("Controls")
    raw = st.text_input("Tickers (space or comma separated)", DEFAULT)
    years = st.slider("Years of history", 1, 10, 3)
    risk_free = st.number_input("Risk-free rate (%/yr)", 0.0, 20.0, 0.0, 0.25) / 100
    if "refresh" not in st.session_state:
        st.session_state.refresh = 0
    if st.button("Refresh prices"):
        st.session_state.refresh += 1
    tickers = list(dict.fromkeys(t.upper() for t in re.split(r"[,\s]+", raw) if t))
    custom = st.checkbox("Custom portfolio weights (default: equal)")
    weights = None
    if custom:
        weights = {t: st.slider(t, 0, 100, 100 // max(len(tickers), 1), key=f"w_{t}") for t in tickers}
        if sum(weights.values()) == 0:
            st.warning("All weights are 0, using equal weight.")
            weights = None

if len(tickers) < 2:
    st.info("Enter at least two tickers to see correlations.")
    st.stop()
try:
    prices = load(tuple(tickers), years, st.session_state.refresh)
except Exception as exc:
    st.error(f"{exc}")
    st.stop()

c = d.make_context(prices, weights, risk_free)
p = c.table.loc["Portfolio"]
cols = st.columns(4)
cols[0].metric("Portfolio return (yr)", f"{p.Return:.1%}")
cols[1].metric("Volatility (yr)", f"{p.Volatility:.1%}")
cols[2].metric("Sharpe ratio", f"{p.Sharpe:.2f}")
cols[3].metric("Max drawdown", f"{p['Max Drawdown']:.1%}")
st.caption(f"{prices.index[0]:%b %d, %Y} to {prices.index[-1]:%b %d, %Y} | {len(prices)} trading days | "
           f"Portfolio = {'custom' if weights else 'equal'} weights")


def show(plot_fn, needs_fig=False, size=(11, 5.5)):
    fig, ax = plt.subplots(figsize=size)
    plot_fn(ax, c, fig) if needs_fig else plot_fn(ax, c)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


tabs = st.tabs(["Growth", "Risk vs Return", "Correlation", "Drawdowns", "Rolling volatility", "Full dashboard"])
with tabs[0]:
    show(d.plot_growth)
with tabs[1]:
    show(d.plot_risk_return)
    st.dataframe(c.table.style.format({"Return": "{:.1%}", "Volatility": "{:.1%}", "Sharpe": "{:.2f}",
                                       "Max Drawdown": "{:.1%}"}), use_container_width=True)
with tabs[2]:
    show(d.plot_correlation, needs_fig=True, size=(7, 6))
with tabs[3]:
    show(d.plot_drawdown)
with tabs[4]:
    show(d.plot_rolling_vol)
with tabs[5]:
    st.pyplot(d.build_dashboard(prices, weights, risk_free))
