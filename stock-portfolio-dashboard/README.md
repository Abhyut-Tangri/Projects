# Stock Portfolio Dashboard

One image that shows how a handful of stocks (and an equal-weight portfolio of them) have behaved: growth, volatility, correlation, drawdowns, and risk vs return. Built with pandas, NumPy, Matplotlib; prices from yfinance.

![dashboard](outputs/dashboard.png)

## Interactive UI (Streamlit)
```bash
./run_app.sh        # opens http://localhost:8501
```
Sidebar: type any tickers, pick 1-10 years, set a risk-free rate, optionally set custom portfolio weights, or refresh prices. The page shows portfolio metric cards plus tabs for Growth, Risk vs Return, Correlation, Drawdowns, Rolling volatility, and the Full dashboard. Bad tickers show a clear error. Per-request prices are cached in `data/cache/` (git-ignored).

## Static image (CLI)
```bash
./run_all.sh                                   # venv + tests + dashboard with default tickers
.venv/bin/python main.py --tickers AAPL TSLA KO --years 5
.venv/bin/python main.py --refresh             # ignore cached prices
```
Defaults: AAPL MSFT JNJ XOM JPM NVDA, last 3 years. Output: `outputs/dashboard.png`. Prices are cached in `data/prices.csv`.

## What each panel means
| Metric | Plain meaning |
|---|---|
| Growth of $1 | What $1 invested on day one would be worth now. |
| Volatility | How much daily returns swing (std dev x sqrt(252)). Higher = bumpier ride. |
| Rolling 30-day volatility | Same, over a moving 30-day window, to see calm vs stormy periods. |
| Correlation | -1 to 1. Near 1 = stocks move together; near 0 = independent. Low correlation is what makes diversification work. |
| Drawdown | How far a stock is below its previous peak. Max drawdown = worst peak-to-trough fall. |
| Risk vs return | Annualized return against volatility. Up and left is better. |
| Sharpe ratio | Annualized return / volatility (risk-free rate assumed 0). Higher = more return per unit of risk. |

Assumptions: 252 trading days/year, adjusted close prices, portfolio rebalanced to equal weights daily, past performance says nothing certain about the future.

## Layout
`src/data.py` (loading) · `src/metrics.py` (math) · `src/dashboard.py` (plots) · `tests/` (synthetic checks) · `main.py` (CLI image) · `app.py` (Streamlit UI)
