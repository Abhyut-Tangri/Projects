"""Price loading. Downloads adjusted close prices from yfinance and caches them to CSV."""
import time
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).resolve().parent.parent / "data" / "prices.csv"


def fetch_prices(tickers, years=3, refresh=False, cache=CACHE):
    """Return a DataFrame of adjusted close prices (rows = dates, columns = tickers).

    Adjusted close = price corrected for dividends and splits, so returns are accurate.
    Uses the CSV cache if it already has every requested ticker (unless refresh=True).
    """
    tickers = list(tickers)
    if cache.exists() and not refresh:
        cached = pd.read_csv(cache, index_col=0, parse_dates=True)
        if set(tickers) <= set(cached.columns):
            return cached[tickers]
    import yfinance as yf

    last = None
    for attempt in range(3):  # yfinance occasionally rate-limits (HTTP 429); back off and retry
        try:
            raw = yf.download(tickers, period=f"{years}y", auto_adjust=True, progress=False)["Close"]
            if isinstance(raw, pd.Series):
                raw = raw.to_frame(tickers[0])
            missing = [t for t in tickers if t not in raw or raw[t].isna().all()]
            if missing:  # unknown ticker: retrying won't help
                raise ValueError(f"No price data for: {', '.join(missing)}")
            prices = raw[tickers].dropna(how="all").ffill().dropna()
            if not prices.empty:
                break
            last = "no price data returned"
        except ValueError:
            raise
        except Exception as exc:
            last = exc
        time.sleep(10 * (attempt + 1))
    else:
        raise RuntimeError(f"Could not download prices ({last}). Check tickers/network.")
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache)
    return prices
