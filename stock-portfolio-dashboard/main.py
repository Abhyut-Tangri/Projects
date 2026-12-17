"""CLI: python main.py --tickers AAPL MSFT JNJ --years 3"""
import argparse
from pathlib import Path

from src.dashboard import build_dashboard
from src.data import fetch_prices

DEFAULT = "AAPL MSFT JNJ XOM JPM NVDA".split()

p = argparse.ArgumentParser(description="Build a stock portfolio dashboard PNG.")
p.add_argument("--tickers", nargs="+", default=DEFAULT)
p.add_argument("--years", type=int, default=3)
p.add_argument("--refresh", action="store_true", help="ignore the cached prices and re-download")
p.add_argument("--out", default="outputs/dashboard.png")
a = p.parse_args()

prices = fetch_prices([t.upper() for t in a.tickers], years=a.years, refresh=a.refresh)
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
build_dashboard(prices).savefig(out, dpi=110)
print(f"Saved {out} ({prices.shape[1]} stocks, {prices.shape[0]} days)")
