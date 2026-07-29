"""Optional scorer backend: local LLM via Ollama. $0, richer output, needs local setup.
Any failure (server down, bad model, malformed reply) falls back to rules per-item
rather than failing the run (SKILL.md §9)."""

import json
import logging
import urllib.request

from . import rules

logger = logging.getLogger(__name__)

DEFAULT_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3.1:8b"

_PROMPT = """You score research/news items for personal relevance.

The user's stated interests (keywords): {keywords}

Item title: {title}
Item text: {summary}

Respond with ONLY a JSON object, no other text:
{{"score": <integer 0-100, how relevant this item is to the user's interests>,
 "why_it_matters": "<1-2 specific sentences on why this matters for those interests>"}}"""


def base_url(config: dict) -> str:
    return (config or {}).get("ollama_url", DEFAULT_URL).rstrip("/")


def is_reachable(config: dict) -> bool:
    try:
        with urllib.request.urlopen(base_url(config) + "/api/tags", timeout=2):
            return True
    except Exception:
        return False


def score_item(item: dict, config: dict) -> dict:
    prompt = _PROMPT.format(
        keywords=", ".join(config.get("keywords", [])),
        title=item.get("title", ""),
        summary=(item.get("summary") or "")[:2000],
    )
    payload = json.dumps(
        {
            "model": config.get("ollama_model", DEFAULT_MODEL),
            "prompt": prompt,
            "stream": False,
            "format": "json",
        }
    ).encode()
    req = urllib.request.Request(
        base_url(config) + "/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read())
        result = json.loads(body["response"])
        score = max(0, min(100, int(result["score"])))
        why = str(result["why_it_matters"]).strip()
        if not why:
            raise ValueError("empty why_it_matters")
        return {"score": score, "why_it_matters": why}
    except Exception as exc:
        logger.warning("ollama scoring failed (%s) — falling back to rules for this item", exc)
        return rules.score_item(item, config)
