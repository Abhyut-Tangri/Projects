"""Scorer dispatcher (SKILL.md §9). Shared by every module — never duplicated per-module.

Every backend implements:
    def score_item(item: dict, config: dict) -> dict:
        '''Returns {"score": int (0-100), "why_it_matters": str}.'''
"""

import logging

logger = logging.getLogger(__name__)


def get_scorer(config: dict):
    """Reads config["scorer"] ("rules" | "ollama"), returns the matching score_item
    callable. Defaults to "rules" if unset or if "ollama" is requested but
    unreachable (log a warning, don't crash)."""
    backend = (config or {}).get("scorer", "rules")
    if backend == "ollama":
        from . import ollama

        if ollama.is_reachable(config):
            return ollama.score_item
        logger.warning(
            "scorer 'ollama' requested but %s is unreachable — falling back to 'rules'",
            ollama.base_url(config),
        )
    elif backend != "rules":
        logger.warning("unknown scorer %r — falling back to 'rules'", backend)

    from . import rules

    return rules.score_item
