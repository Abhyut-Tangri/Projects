"""stocks_recap module: daily market trends and watchlist moves (SKILL.md §1-4, §6).

Two sections, rendered as grouped headers by the frontend via each item's
"section" field:
- "Watchlist": every configured watchlist ticker, every day, regardless of
  whether it crossed a threshold — a status snapshot, not news.
- "Flagged by Trend Criteria": index moves beyond ±1%, non-watchlist scan
  tickers beyond ±3%, and sector themes (3+ scan tickers, same sector, same
  direction). Deterministic thresholds, no ML.

Data source: Finnhub API (free tier). Finnhub /quote carries no volume or
history, so flag criteria are price-move only (volume confirmation deferred —
see NOTES.md) and sparklines use the few real points a quote provides
(prev close -> open -> current).

Compliance: observational language only — "moved notably", "worth watching" —
never directives; the word "recommended" must not appear in output or labels.
"""

import json
import logging
import os
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from core import dedup

logger = logging.getLogger(__name__)

MODULE_ID = "stocks_recap"
FINNHUB_API_BASE = "https://finnhub.io/api/v1"

# Item IDs are keyed to the US trading day, not UTC (which rolls over at 5pm PT)
MARKET_TZ = ZoneInfo("America/New_York")

# Ticker -> sector, for watchlist tags and scan-universe sector themes
SECTOR_MAP = {
    "AAPL": "Technology", "MSFT": "Technology", "GOOGL": "Technology",
    "NVDA": "Technology", "META": "Technology", "INTC": "Technology",
    "AMD": "Technology", "CRM": "Technology", "ORCL": "Technology",
    "PLTR": "Technology", "AVGO": "Technology",
    "AMZN": "Consumer Discretionary", "TSLA": "Consumer Discretionary",
    "NFLX": "Consumer Discretionary", "UBER": "Consumer Discretionary",
    "WMT": "Consumer Staples", "COST": "Consumer Staples",
    "HD": "Consumer Discretionary", "DIS": "Communication Services",
    "COIN": "Financials", "JPM": "Financials", "GS": "Financials",
    "BAC": "Financials",
    "XOM": "Energy", "CVX": "Energy",
    "UNH": "Health Care", "JNJ": "Health Care", "PFE": "Health Care",
    "BA": "Industrials", "CAT": "Industrials",
}

# Scores are derived from move magnitude plus a flat per-kind base — the shared
# rules scorer keys on keyword overlap, which has no signal for numeric market
# moves, so this module keeps scoring deterministic and explainable instead.
_KIND_BASE = {"index": 30, "sector": 25, "flagged": 15, "watchlist": 0}


def default_config() -> dict:
    return json.loads((Path(__file__).parent / "config.json").read_text())


def _get_api_key(config: dict) -> str:
    """Resolve API key from config or env var. Raises if missing."""
    key = config.get("finnhub_api_key", "").strip()
    if key.startswith("${") and key.endswith("}"):
        # e.g., "${FINNHUB_API_KEY}" -> read from env
        env_var = key[2:-1]
        key = os.environ.get(env_var, "").strip()
    if not key:
        raise ValueError(
            "Finnhub API key not configured. Set config['finnhub_api_key'] or "
            "FINNHUB_API_KEY env var."
        )
    return key


def _fetch_quote(symbol: str, api_key: str) -> dict | None:
    """Fetch current quote for a symbol. Returns None on error."""
    try:
        params = urllib.parse.urlencode({"symbol": symbol, "token": api_key})
        url = f"{FINNHUB_API_BASE}/quote?{params}"
        with urllib.request.urlopen(url, timeout=10) as resp:
            return json.loads(resp.read())
    except Exception as exc:
        logger.warning("failed to fetch quote for %s: %s", symbol, exc)
        return None


def _change_pct(quote: dict) -> float | None:
    """Day change % from a quote, or None if the quote is empty/invalid
    (Finnhub returns zeros for unknown symbols)."""
    if not quote or quote.get("d") is None or not quote.get("pc"):
        return None
    return quote["d"] / quote["pc"] * 100


def _sparkline(quote: dict) -> list[float]:
    """The time-ordered price points a single /quote actually provides:
    prev close -> open -> current. (High/low exist but carry no timestamps,
    so they can't be placed on a timeline honestly.)"""
    return [round(p, 2) for p in (quote.get("pc"), quote.get("o"), quote.get("c")) if p]


def _score(kind: str, move_pct: float) -> int:
    return min(100, _KIND_BASE[kind] + int(abs(move_pct) * 10))


def run(config: dict) -> list[dict]:
    cfg = {**default_config(), **(config or {})}
    try:
        api_key = _get_api_key(cfg)
    except ValueError as exc:
        logger.error("stocks_recap: %s", exc)
        return []

    surfaced = dedup.get_surfaced_ids(MODULE_ID)
    today = datetime.now(MARKET_TZ).date().isoformat()
    stock_threshold = cfg["stock_threshold_pct"]

    # --- Section 1: Watchlist — every ticker, every day. These are a daily
    # status snapshot, not one-time news, so they intentionally bypass the
    # surfaced-id exclusion (the shell still records them; per-day IDs mean
    # the NEW badge resets each trading day).
    watch_items = []
    for ticker in cfg["watchlist"]:
        quote = _fetch_quote(ticker, api_key)
        pct = _change_pct(quote)
        if pct is None:
            logger.warning("skipping watchlist ticker %s: invalid quote", ticker)
            continue
        sector = SECTOR_MAP.get(ticker, "Unknown")
        crossed = abs(pct) >= stock_threshold
        watch_items.append(
            {
                "id": f"stock:{ticker}:{today}",
                "title": f"{ticker} {pct:+.1f}% today",
                "source": "stocks",
                "summary": (
                    f"{ticker} is at {quote['c']:.2f}, {pct:+.1f}% versus the prior "
                    f"close (opened at {quote['o']:.2f}). Sector: {sector}."
                ),
                "why_it_matters": (
                    f"Moved notably today — beyond the ±{stock_threshold:.0f}% threshold."
                    if crossed
                    else "Routine daily check-in for a stock on your watchlist."
                ),
                "url": f"https://finance.yahoo.com/quote/{ticker}",
                "date": today,
                "score": _score("watchlist", pct),
                "tags": ["watchlist", sector.lower().replace(" ", "-")],
                "section": "Watchlist",
                "sparkline": _sparkline(quote),
            }
        )
    watch_items.sort(key=lambda x: x["score"], reverse=True)

    # --- Section 2: Flagged by Trend Criteria — threshold-crossing items only,
    # deduped like news (an index move or sector theme surfaces once per day).
    flagged = []

    for idx_sym in cfg["index_symbols"]:
        quote = _fetch_quote(idx_sym, api_key)
        pct = _change_pct(quote)
        if pct is None:
            logger.warning("skipping index %s: invalid quote", idx_sym)
            continue
        if abs(pct) < cfg["index_threshold_pct"]:
            continue
        item_id = f"index:{idx_sym}:{today}"
        if item_id in surfaced:
            continue
        name = cfg["index_names"].get(idx_sym, idx_sym)
        direction = "up" if pct > 0 else "down"
        flagged.append(
            {
                "id": item_id,
                "title": f"{name} {pct:+.1f}% on the day",
                "source": "stocks",
                "summary": (
                    f"The {name} moved {direction} {abs(pct):.1f}% in today's session, "
                    f"beyond the ±{cfg['index_threshold_pct']:.0f}% trend threshold."
                ),
                "why_it_matters": (
                    f"A {abs(pct):.1f}% daily move for a major index is notable and "
                    f"could signal broader market sentiment."
                ),
                "url": f"https://finance.yahoo.com/quote/{idx_sym}",
                "date": today,
                "score": _score("index", pct),
                "tags": ["market", "index"],
                "section": "Flagged by Trend Criteria",
                "sparkline": _sparkline(quote),
            }
        )

    # Non-watchlist scan universe: collect threshold-crossing movers first,
    # then promote 3+ same-sector same-direction movers into one theme item.
    movers = []
    for ticker in cfg["scan_tickers"]:
        quote = _fetch_quote(ticker, api_key)
        pct = _change_pct(quote)
        if pct is None:
            logger.warning("skipping scan ticker %s: invalid quote", ticker)
            continue
        if abs(pct) >= stock_threshold:
            movers.append(
                {
                    "ticker": ticker,
                    "pct": pct,
                    "quote": quote,
                    "sector": SECTOR_MAP.get(ticker, "Unknown"),
                    "direction": "up" if pct > 0 else "down",
                }
            )

    themes: dict[tuple[str, str], list[dict]] = {}
    for m in movers:
        themes.setdefault((m["sector"], m["direction"]), []).append(m)

    for (sector, direction), group in themes.items():
        if len(group) < 3:
            continue
        avg_pct = sum(m["pct"] for m in group) / len(group)
        tickers = [m["ticker"] for m in group]
        item_id = f"sector:{sector.replace(' ', '_')}:{direction}:{today}"
        for m in group:
            movers.remove(m)  # theme replaces the individual entries
        if item_id in surfaced:
            continue
        flagged.append(
            {
                "id": item_id,
                "title": f"{sector} moving {direction}: {', '.join(tickers[:3])}",
                "source": "stocks",
                "summary": (
                    f"{len(group)} {sector} stocks moved {direction} today, averaging "
                    f"{abs(avg_pct):.1f}%: {', '.join(tickers)}."
                ),
                "why_it_matters": (
                    f"Coordinated {direction} movement across {sector} could reflect "
                    f"sector-wide news or rotation — worth watching."
                ),
                "url": "https://finance.yahoo.com",
                "date": today,
                "score": _score("sector", avg_pct),
                "tags": [sector.lower().replace(" ", "-"), "sector-theme"],
                "section": "Flagged by Trend Criteria",
            }
        )

    for m in movers:
        item_id = f"flagged:{m['ticker']}:{today}"
        if item_id in surfaced:
            continue
        flagged.append(
            {
                "id": item_id,
                "title": f"{m['ticker']} {m['pct']:+.1f}% — crossed trend threshold",
                "source": "stocks",
                "summary": (
                    f"{m['ticker']} moved {m['direction']} {abs(m['pct']):.1f}% on the "
                    f"day, beyond the ±{stock_threshold:.0f}% criteria. "
                    f"Sector: {m['sector']}."
                ),
                "why_it_matters": (
                    f"Notable single-day move for a stock outside your watchlist — "
                    f"could be relevant if you track {m['sector']}."
                ),
                "url": f"https://finance.yahoo.com/quote/{m['ticker']}",
                "date": today,
                "score": _score("flagged", m["pct"]),
                "tags": ["flagged", m["sector"].lower().replace(" ", "-")],
                "section": "Flagged by Trend Criteria",
                "sparkline": _sparkline(m["quote"]),
            }
        )

    # top_n caps the flagged section only; the watchlist always shows in full.
    flagged.sort(key=lambda x: x["score"], reverse=True)
    return watch_items + flagged[: cfg["top_n"]]
