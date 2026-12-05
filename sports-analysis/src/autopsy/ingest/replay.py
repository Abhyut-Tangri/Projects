"""Replay a recorded ESPN summary as if it were a live game (for offline, deterministic tests).

``ReplayFetcher`` is a drop-in ``Fetch`` for ``poll_game``: each call returns the next snapshot,
in which only the first N plays (by ``sequenceNumber``) have "happened" yet. The final snapshot
is the full recording marked final. Optional revisions simulate ESPN amending plays after the fact.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

from autopsy.ingest.poller import FetchResponse


def _plays_by_sequence(payload: dict[str, Any]) -> list[dict[str, Any]]:
    drives = payload.get("drives", {})
    flat = [
        pl
        for key in ("previous", "current")
        for d in ([drives[key]] if isinstance(drives.get(key), dict) else drives.get(key, []))
        for pl in d.get("plays", [])
    ]
    return sorted(flat, key=lambda pl: int(pl["sequenceNumber"]))


def snapshot(payload: dict[str, Any], n_plays: int, *, final: bool) -> dict[str, Any]:
    """Copy of ``payload`` containing only the first ``n_plays`` plays; state 'in' or 'post'."""
    p = copy.deepcopy(payload)
    keep = {id(pl) for pl in _plays_by_sequence(p)[:n_plays]}
    drives = p.get("drives", {})
    for key in ("previous", "current"):
        val = drives.get(key)
        ds = [val] if isinstance(val, dict) else (val or [])
        for d in ds:
            d["plays"] = [pl for pl in d.get("plays", []) if id(pl) in keep]
        if isinstance(val, list):
            drives[key] = [d for d in ds if d["plays"]]
    state = "post" if final else "in"
    for comp in p.get("header", {}).get("competitions", []):
        comp.setdefault("status", {}).setdefault("type", {})["state"] = state
    return p


class ReplayFetcher:
    def __init__(
        self,
        recording: dict[str, Any],
        *,
        step: int = 10,
        revise: Callable[[dict[str, Any], int], dict[str, Any]] | None = None,
    ) -> None:
        total = len(_plays_by_sequence(recording))
        counts = list(range(step, total, step)) + [total]
        self._snaps = [snapshot(recording, n, final=(n == total)) for n in counts]
        if revise is not None:
            self._snaps = [revise(s, i) for i, s in enumerate(self._snaps)]
        self.total_plays = total
        self.calls = 0

    def __call__(self, url: str) -> FetchResponse:
        snap = self._snaps[min(self.calls, len(self._snaps) - 1)]
        self.calls += 1
        return FetchResponse(200, json.dumps(snap, sort_keys=True).encode(), "application/json")
