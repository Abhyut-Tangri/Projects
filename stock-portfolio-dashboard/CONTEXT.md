# Context (handoff note)
Stock portfolio dashboard: pandas/NumPy/Matplotlib + yfinance. Run `./run_all.sh` (or `python main.py --tickers ... --years N`).
- `src/data.py`  fetch_prices(): adj-close, CSV cache in data/prices.csv, 3 retries on yfinance 429s.
- `src/metrics.py`  pure functions on returns DataFrames (252 trading days, risk-free = 0).
- `src/dashboard.py`  build_dashboard(prices) -> 2x3 figure; equal-weight "Portfolio" column added.
- `tests/test_metrics.py`  synthetic-data tests (no network).
- `app.py`  Streamlit UI (sidebar controls + tabs), reuses src/dashboard.py panel functions. `./run_app.sh`.
Status: complete (CLI + UI). Ideas next: benchmark (SPY) line, risk-free rate option.
