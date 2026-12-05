"""The interface every sport implements. WP model, simulator and API depend only on this
and on the canonical schema, never on NFL specifics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol, TypeVar

import numpy as np

from autopsy.core.schema import Game, Play

S = TypeVar("S")  # sport-specific game state
D = TypeVar("D")  # sport-specific decision


class SportAdapter(Protocol[S, D]):
    name: str

    def state_at(self, game: Game, plays: Sequence[Play], play_index: int) -> S:
        """Game state at the START of ``plays[play_index]``, built from canonical rows."""

    def legal_decisions(self, state: S) -> Sequence[D]:
        """Decisions available in this state (e.g. NFL 4th down: go / punt / field goal)."""

    def step(self, state: S, decision: D, rng: np.random.Generator) -> tuple[S, dict[str, Any]]:
        """Sample one transition. Returns (next_state, event info). Must be pure given rng."""

    def features(self, state: S) -> np.ndarray:
        """Numeric feature vector for the win-probability model (home-perspective, see schema)."""

    def is_terminal(self, state: S) -> bool: ...

    def winner(self, state: S) -> int | None:
        """+1 home won, -1 away won, 0 tie, None if not terminal."""
