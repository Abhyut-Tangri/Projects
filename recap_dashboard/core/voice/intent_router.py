"""Keyword intent router: transcribed text + current tab -> one Action.

Deliberately dumb — substring matching over a fixed verb list, no NLU. Tab
aliases come from config/roadmap.json (label + id), so a new tab is voice-
navigable without touching this file, per the shell's additive philosophy.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

_ROADMAP = Path(__file__).resolve().parents[2] / "config" / "roadmap.json"

# Order matters: "refresh"/"read" verbs are checked before the broader
# navigate verbs so "open and refresh stocks"-style overlaps resolve to the
# more specific action.
_VERBS = [
    ("refresh", ("refresh", "update", "reload")),
    ("speak", ("read", "summarize", "summarise", "speak")),
    ("navigate", ("show", "go to", "open", "switch to")),
]


@dataclass
class Action:
    action: str  # navigate | refresh | speak | none
    tab_id: str | None = None


def _tab_aliases() -> dict[str, str]:
    aliases: dict[str, str] = {}
    for entry in json.loads(_ROADMAP.read_text()):
        aliases[entry["label"].lower()] = entry["id"]
        aliases[entry["id"].lower().replace("_", " ")] = entry["id"]
    return aliases


def match(text: str, current_tab: str) -> Action:
    t = text.lower()
    for verb_action, verbs in _VERBS:
        if any(v in t for v in verbs):
            tab = next(
                (tid for alias, tid in _tab_aliases().items() if alias in t),
                None,
            )
            return Action(verb_action, tab or current_tab or None)
    return Action("none")
