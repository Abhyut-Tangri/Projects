"""arxiv reader module. Fetches from the real arxiv export API, filters, scores via
core/scoring, and returns standard items (SKILL.md §4, §6)."""

import json
import logging
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import feedparser

from core import dedup
from core.scoring import get_scorer
from core.scoring import rules as rules_backend

logger = logging.getLogger(__name__)

MODULE_ID = "arxiv_papers"
API_URL = "http://export.arxiv.org/api/query"

_VERSION_RE = re.compile(r"v\d+$")
_WS_RE = re.compile(r"\s+")


def default_config() -> dict:
    return json.loads((Path(__file__).parent / "config.json").read_text())


def _base_id(entry_id: str) -> str:
    """'http://arxiv.org/abs/2507.01234v2' -> '2507.01234' (dedup key, version-stripped)."""
    return _VERSION_RE.sub("", entry_id.rsplit("/abs/", 1)[-1])


def _clean(text: str) -> str:
    return _WS_RE.sub(" ", text or "").strip()


def _summarize(abstract: str, max_sentences: int = 4, max_chars: int = 650) -> str:
    """First few sentences of the abstract as the plain-language summary."""
    sentences = re.split(r"(?<=[.!?]) +", _clean(abstract))
    summary = " ".join(sentences[:max_sentences])
    if len(summary) > max_chars:
        summary = summary[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return summary


def _fetch_category(category: str, max_results: int) -> list:
    params = urllib.parse.urlencode(
        {
            "search_query": f"cat:{category}",
            "start": 0,
            "max_results": max_results,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
    )
    with urllib.request.urlopen(f"{API_URL}?{params}", timeout=30) as resp:
        return feedparser.parse(resp.read()).entries


def run(config: dict) -> list[dict]:
    cfg = {**default_config(), **(config or {})}
    surfaced = dedup.get_surfaced_ids(MODULE_ID)
    cutoff = datetime.now(timezone.utc) - timedelta(days=cfg["lookback_days"])

    # Stage 1: fetch (over-fetch per category so dedup exclusion still fills the list)
    candidates: dict[str, dict] = {}
    raw_count = 0
    unique_ids: set[str] = set()
    dropped_surfaced = 0
    dropped_date = 0
    for i, category in enumerate(cfg["categories"]):
        if i:
            time.sleep(3)  # arxiv asks for >=3s between API queries
        try:
            entries = _fetch_category(category, cfg["max_results_per_category"])
        except Exception as exc:
            logger.warning("arxiv fetch failed for %s: %s", category, exc)
            continue
        raw_count += len(entries)
        print(f"[debug] fetched {len(entries)} raw entries for {category}")

        for entry in entries:
            paper_id = _base_id(entry.id)
            entry_cats = [t.get("term", "") for t in entry.get("tags", [])]
            if paper_id in candidates:
                candidates[paper_id]["tags"] = sorted(
                    set(candidates[paper_id]["tags"]) | set(entry_cats)
                )
                continue
            if paper_id in unique_ids:
                continue  # already rejected once; don't double-count drops
            unique_ids.add(paper_id)
            # Stage 2: hard filter — already surfaced, or outside the lookback window
            if paper_id in surfaced:
                dropped_surfaced += 1
                continue
            published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
            if published < cutoff:
                dropped_date += 1
                continue
            candidates[paper_id] = {
                "id": paper_id,
                "title": _clean(entry.title),
                "summary": _clean(entry.summary),  # full abstract, used for scoring
                "url": f"https://arxiv.org/abs/{paper_id}",
                "date": published.date().isoformat(),
                "tags": sorted(set(entry_cats)),
            }

    print(f"[debug] raw fetch total: {raw_count} entries ({len(unique_ids)} unique papers)")
    print(f"[debug] after dedup exclusion: {len(unique_ids) - dropped_surfaced} "
          f"({dropped_surfaced} dropped as already surfaced)")
    print(f"[debug] after date/lookback filter (cutoff {cutoff.isoformat()}): "
          f"{len(candidates)} ({dropped_date} dropped as older than {cfg['lookback_days']} days)")

    # Stage 3a: cheap rules pre-filter to shrink the pool before any slower backend
    pool = sorted(
        candidates.values(),
        key=lambda c: rules_backend.score_item(c, cfg)["score"],
        reverse=True,
    )[: cfg["prefilter_pool"]]
    print(f"[debug] after keyword/category pre-filter (top {cfg['prefilter_pool']}): {len(pool)}")

    # Stage 3b: score survivors with the configured backend (rules by default)
    scorer = get_scorer(cfg)
    items = []
    for cand in pool:
        scored = scorer(cand, cfg)
        matched = rules_backend.matched_keywords(cand, cfg)
        display_tags = [t for t in cand["tags"] if t in cfg["categories"]] + matched[:3]
        items.append(
            {
                "id": cand["id"],
                "title": cand["title"],
                "source": "arxiv",
                "summary": _summarize(cand["summary"]),
                "why_it_matters": scored["why_it_matters"],
                "url": cand["url"],
                "date": cand["date"],
                "score": scored["score"],
                "tags": display_tags,
            }
        )

    # Stage 4: select — sort by score descending, take top-N, final display order
    items.sort(key=lambda x: x["score"], reverse=True)
    return items[: cfg["top_n"]]
