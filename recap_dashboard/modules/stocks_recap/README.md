# Stocks Recap Module

Daily market recap: major index trends, watchlist moves, and sector themes.

## Setup

### 1. Get a Finnhub API Key

Visit https://finnhub.io and sign up for a free account to get an API key.
Free tier: 60 API calls/minute, generous for daily recap use.

### 2. Configure the API Key

Set the `FINNHUB_API_KEY` environment variable:

```bash
export FINNHUB_API_KEY="your_api_key_here"
```

Or edit `config.json` to set the key directly (not recommended for version control).

### 3. Run the Dashboard

```bash
source .venv/bin/activate
python3 main.py
```

Visit http://127.0.0.1:8420 and click the "Stocks" tab.

## Sections & Thresholds

- **Watchlist:** every configured ticker shows daily with its move and a
  mini sparkline, whether or not it crossed a threshold.
- **Flagged by Trend Criteria:** index ETF proxies (SPY/QQQ/DIA) beyond
  ±1.0%, non-watchlist scan tickers beyond ±3.0%, and sector themes
  (3+ scan tickers, same sector, same direction). Thresholds configurable
  in `config.json`.
- Flag criteria are price-move only for now (no volume data on the quote
  endpoint) — see NOTES.md for deferred chart/volume work.

## Customization

Edit `config.json`:
- `watchlist`: Add or remove stock tickers
- `index_threshold_pct`: Adjust index move threshold
- `stock_threshold_pct`: Adjust individual stock move threshold
- `top_n`: Change how many items to display (default: 8)

## Compliance

This module presents **observational commentary only**, not financial advice:
- Uses hedged language: "moved", "notable", "worth watching"
- No directives: no "buy", "sell", or recommendations
- No price targets or prediction claims
