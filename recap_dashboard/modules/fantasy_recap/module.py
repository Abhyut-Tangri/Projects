"""fantasy_recap module: NFL fantasy-relevant news recap (SKILL.md §4, §6).

Fetches league news, classifies items as injury / trade / breakout / news via
deterministic keyword matching, filters to fantasy-relevant (skill-position)
items in a recent window, dedups via core.dedup, scores via core/scoring, and
returns standard items.

Data source: FantasyPros NFL news API (key via FANTASYPROS_API_KEY), isolated
behind fetch_raw_news_items() so the source can be swapped without touching
anything downstream. ESPN's injuries feed remains as a position-enrichment
fallback only — FantasyPros' free tier carries no player name/position on news
items (see NOTES.md).

Compliance: observational commentary only — "worth monitoring", "status
changed" — never roster/waiver directives.
"""

import json
import logging
import os
import re
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

from core import dedup
from core.scoring import get_scorer

logger = logging.getLogger(__name__)

MODULE_ID = "fantasy_recap"
# NOTE: the working path has a /public prefix — the bare /v2/... path in the
# original FantasyPros docs returns 403 (see NOTES.md).
FANTASYPROS_NEWS_URL = "https://api.fantasypros.com/public/v2/json/nfl/news"
ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries"

SKILL_POSITIONS = {"QB", "RB", "WR", "TE"}

# Classification terms are matched with word boundaries against title+desc,
# lowercased. Short terms like "out"/"ir" would false-positive on substring
# match ("about", "third"), hence regex \b anchors.
_TYPE_PATTERNS = {
    "injury": [
        r"\bquestionable\b", r"\bdoubtful\b", r"\bout\b", r"\bir\b",
        r"\binjured reserve\b", r"\bactivated\b", r"\breturn(s|ed|ing)?\b",
        r"\binjur(y|ies|ed)\b",
    ],
    "trade": [
        r"\btrade[sd]?\b", r"\bacquir(e|es|ed|ing)\b", r"\bwaiv(e|es|ed)\b",
        r"\bsigns? with\b", r"\breleas(e|es|ed)\b",
    ],
    "breakout": [
        r"\bcareer[- ]high\b", r"\bbreakout\b", r"\bemerg(e|es|ed|ing)\b",
        r"\bexpanded role\b", r"\bsnap count\b",
    ],
}
_TYPE_ORDER = ["injury", "trade", "breakout"]  # first match wins
_TYPE_WEIGHT = {"injury": 30, "trade": 25, "breakout": 20, "news": 10}

# For generic "news" items: keep only skill-position players. Positions come
# from the normalized item when the source provides them; otherwise fall back
# to position words in the text.
_POSITION_TEXT = re.compile(
    r"\b(qb|rb|wr|te|quarterback|running back|wide receiver|tight end)\b"
)

_TYPE_WHY = {
    "injury": "Injury-status change — worth monitoring if this player is on a roster you track.",
    "trade": "Roster move that can shift player value and usage — one to keep an eye on.",
    "breakout": "Performance signal that could point to a changing role — worth watching.",
    "news": "Skill-position news that could be relevant to lineups you follow.",
}


def default_config() -> dict:
    return json.loads((Path(__file__).parent / "config.json").read_text())


def _fetch_json(url: str, headers: dict | None = None) -> dict:
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read())


def _get_api_key(config: dict) -> str:
    """Resolve the FantasyPros API key from config or env var. Raises if missing."""
    key = config.get("fantasypros_api_key", "").strip()
    if key.startswith("${") and key.endswith("}"):
        # e.g., "${FANTASYPROS_API_KEY}" -> read from env
        env_var = key[2:-1]
        key = os.environ.get(env_var, "").strip()
    if not key:
        raise ValueError(
            "FantasyPros API key not configured. Set config['fantasypros_api_key'] "
            "or FANTASYPROS_API_KEY env var."
        )
    return key


def _fetch_position_lookup() -> dict[str, str]:
    """Player display name -> position abbreviation, from ESPN's injuries feed.
    Retained as the enrichment fallback: FantasyPros news items carry a
    player_id but no name/position, and its players/rankings endpoints are
    capped at 10 rows on the free tier, so they can't back a lookup (NOTES.md).
    Best-effort: empty on failure."""
    try:
        data = _fetch_json(ESPN_INJURIES_URL)
    except Exception as exc:
        logger.warning("espn injuries fetch failed (position lookup empty): %s", exc)
        return {}
    lookup = {}
    for team in data.get("injuries", []):
        for entry in team.get("injuries", []):
            athlete = entry.get("athlete", {})
            name = (athlete.get("displayName") or "").strip()
            pos = (athlete.get("position") or {}).get("abbreviation", "")
            if name and pos:
                lookup[name] = pos
    return lookup


def _to_iso8601(created: str) -> str:
    """FantasyPros 'created' is 'YYYY-MM-DD HH:MM:SS' in UTC (confirmed against
    the human-readable created_formated field). Returns input unchanged if it
    doesn't parse — run()'s own timestamp parse then discards the item."""
    try:
        parsed = datetime.strptime(created, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return created
    return parsed.replace(tzinfo=timezone.utc).isoformat()


def fetch_raw_news_items(max_articles: int = 50, config: dict | None = None) -> list[dict]:
    """Returns raw news items in a NORMALIZED internal shape:
        { "id": str,            # source-prefixed, stable run-to-run (dedup key)
          "title": str,
          "desc": str,
          "timestamp": str,     # ISO 8601
          "source": "fantasypros",
          "url": str,           # canonical article link
          "players": [str],     # display names of tagged players, may be []
          "positions": [str] }  # position abbrevs of tagged players, may be []
    Swap the implementation of this function to change data source; nothing
    downstream may reference source-specific field names.

    Graceful degradation: missing/invalid key, 403/429, or any fetch error
    logs a warning and returns [] (the tab renders its standard empty state).
    The free tier serves at most 10 items per request regardless of the limit
    param; it is still sent so a paid key benefits without a code change."""
    try:
        api_key = _get_api_key(config if config is not None else default_config())
        data = _fetch_json(
            f"{FANTASYPROS_NEWS_URL}?limit={max_articles}",
            headers={"x-api-key": api_key},
        )
    except Exception as exc:
        logger.warning("fantasypros news fetch failed: %s", exc)
        return []

    positions_by_name = _fetch_position_lookup()

    items = []
    for article in data.get("items", []):
        article_id = article.get("id")
        title = (article.get("title") or "").strip()
        created = article.get("created") or ""
        if not article_id or not title or not created:
            continue
        desc = (article.get("desc") or "").strip()
        # FantasyPros items name players only in the text, so enrichment scans
        # title+desc against the ESPN lookup's known names.
        text = f"{title} {desc}".lower()
        matched = {
            name: pos for name, pos in positions_by_name.items() if name.lower() in text
        }
        items.append(
            {
                "id": f"fantasypros:{article_id}",
                "title": title,
                "desc": desc,
                "timestamp": _to_iso8601(created),
                "source": "fantasypros",
                "url": article.get("link") or "https://www.fantasypros.com/nfl/",
                "players": sorted(matched),
                "positions": sorted(set(matched.values())),
            }
        )
    return items


def _is_priority(item: dict, priority_players: list[str]) -> bool:
    """True if a configured priority player is directly involved (tagged on the
    article or named in the text). Source-agnostic: normalized shape only."""
    text = f"{item['title']} {item['desc']}".lower()
    tagged = {p.lower() for p in item["players"]}
    return any(p.lower() in tagged or p.lower() in text for p in priority_players)


def _classify(item: dict, is_priority: bool) -> str | None:
    """Recap-worthy type for a normalized item, or None to discard as noise.
    Priority players bypass every gate; items whose tagged players are all
    non-skill (DEF/K/OL/DL/LB/DB) are excluded unless a priority player is
    involved. Source-agnostic: consumes only the normalized shape."""
    text = f"{item['title']} {item['desc']}".lower()
    typed = next(
        (t for t in _TYPE_ORDER if any(re.search(p, text) for p in _TYPE_PATTERNS[t])),
        None,
    )
    if is_priority:
        return typed or "news"
    # All tagged players known and none at a skill position -> defensive/ST/
    # line noise, out regardless of keyword hits. Unknown positions fall through.
    if item["positions"] and not (SKILL_POSITIONS & set(item["positions"])):
        return None
    if typed:
        return typed
    # Generic news survives only for skill-position players
    if SKILL_POSITIONS & set(item["positions"]) or _POSITION_TEXT.search(text):
        return "news"
    return None


def run(config: dict) -> list[dict]:
    cfg = {**default_config(), **(config or {})}
    surfaced = dedup.get_surfaced_ids(MODULE_ID)
    cutoff = datetime.now(timezone.utc) - timedelta(hours=cfg["lookback_hours"])

    # Stage 1: fetch (over-fetch so dedup exclusion still fills the list)
    raw_items = fetch_raw_news_items(cfg["max_articles"], cfg)

    # Stage 2: hard filter — already surfaced, stale, or not recap-worthy.
    # Priority players bypass the recap-worthy gate entirely (but not dedup).
    priority_players = cfg.get("priority_players", [])
    candidates = []
    for item in raw_items:
        if item["id"] in surfaced:
            continue
        try:
            published = datetime.fromisoformat(item["timestamp"].replace("Z", "+00:00"))
        except ValueError:
            continue
        if published < cutoff:
            continue
        is_priority = _is_priority(item, priority_players)
        item_type = _classify(item, is_priority)
        if item_type is None:
            continue
        candidates.append((item, item_type, published, is_priority))

    # Stage 3: score — rules backend keyword overlap plus a deterministic
    # type weight (injuries outrank generic news)
    scorer = get_scorer(cfg)
    items = []
    for item, item_type, published, is_priority in candidates:
        scored = scorer(
            {"title": item["title"], "summary": item["desc"], "tags": [item_type]},
            cfg,
        )
        why = _TYPE_WHY[item_type]
        if is_priority:
            why = "Involves a player on your priority list. " + why
        items.append(
            {
                "id": item["id"],
                "title": item["title"],
                "source": item["source"],
                "summary": item["desc"] or item["title"],
                "why_it_matters": why,
                "url": item["url"],
                "date": published.date().isoformat(),
                "score": min(100, scored["score"] + _TYPE_WEIGHT[item_type]),
                "tags": (["priority"] if is_priority else [])
                + [item_type]
                + sorted(set(item["positions"]) & SKILL_POSITIONS),
                "_priority": is_priority,
            }
        )

    # Stage 4: select — priority items above non-priority, score desc within
    # each group, top-N. Slicing after the sort guarantees priority items
    # survive the cut. Section labels render as grouped headers in the UI
    # (only when there's an actual priority group to separate).
    items.sort(key=lambda x: (not x["_priority"], -x["score"]))
    items = items[: cfg["top_n"]]
    if any(i["_priority"] for i in items):
        for i in items:
            i["section"] = "Priority Players" if i["_priority"] else "General"
    for i in items:
        del i["_priority"]
    return items
