"""T2.1: win-probability features from canonical tables.

Perspective: everything is from the POSSESSION team's view (standard for WP models: the model
is symmetric so it needs no home/away flag). ``to_home_wp`` converts back to home perspective.

Scope of v1 (documented limitations):
- Regulation only (period <= 4). Overtime clocks are not a continuation of regulation and need
  their own state; the simulator handles OT explicitly later.
- Rows without a possession team, a clock, or scores are excluded (period markers, etc.).
- Tied final games are excluded (no binary label).
- No pregame spread in this model (nflfastR's plain ``wp`` is the like-for-like benchmark;
  our live source has no spread).
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np

FEATURE_NAMES = (
    "score_diff",  # posteam score - defteam score, before the play
    "game_seconds_remaining",
    "down",  # NaN on kickoffs / conversion tries
    "ydstogo",
    "yardline_100",
    "posteam_timeouts",
    "defteam_timeouts",
    "receives_2h_kickoff",  # 1 if posteam receives the 2nd-half kickoff (first half only)
)
# Monotone constraints: more lead / more timeouts / closer to the end zone never hurt posteam.
MONOTONE = (1, 0, 0, 0, -1, 1, -1, 0)
MONOTONE_AUG = (*MONOTONE, 1)  # + lead scaled by time remaining (more lead => never worse)


def augment(X: np.ndarray) -> np.ndarray:
    """Append a smooth composite: score lead divided by sqrt(minutes left + 1). It gives the trees
    one smooth axis carrying most of the score/time signal, reducing jagged steps in score_diff."""
    lead = X[:, 0] / np.sqrt(X[:, 1] / 60.0 + 1.0)
    return np.column_stack([X, lead])


_QUERY = """
SELECT
  g.season,
  p.game_id,
  p.play_index,
  s.posteam_is_home AS posteam_is_home,
  CASE WHEN s.posteam_is_home THEN p.home_score - p.away_score
       ELSE p.away_score - p.home_score END AS score_diff,
  p.game_seconds_remaining,
  s.down, s.ydstogo, s.yardline_100,
  s.posteam_timeouts, s.defteam_timeouts,
  CASE WHEN s.receives_second_half_kickoff THEN 1 ELSE 0 END AS receives_2h_kickoff,
  (g.home_score > g.away_score) = s.posteam_is_home AS posteam_won,
  CASE WHEN s.posteam_is_home THEN p.source_home_wp ELSE 1 - p.source_home_wp END AS source_wp
FROM plays p
JOIN nfl_play_state s USING (game_id, play_index)
JOIN games g USING (game_id)
WHERE NOT p.is_deleted
  AND p.kind <> 'period_marker'
  AND p.period <= 4
  AND s.posteam_is_home IS NOT NULL
  AND p.game_seconds_remaining IS NOT NULL
  AND p.home_score IS NOT NULL AND p.away_score IS NOT NULL
  AND g.home_score <> g.away_score
  AND g.season BETWEEN ? AND ?
ORDER BY g.season, p.game_id, p.play_index
"""


@dataclass(frozen=True)
class Dataset:
    season: np.ndarray
    game_id: np.ndarray
    play_index: np.ndarray
    posteam_is_home: np.ndarray
    X: np.ndarray  # (n, len(FEATURE_NAMES)) float, NaN = missing
    y: np.ndarray  # posteam won (0/1)
    source_wp: np.ndarray  # nflfastR wp, posteam perspective (benchmark only)

    def __len__(self) -> int:
        return len(self.y)

    def subset(self, mask: np.ndarray) -> Dataset:
        return Dataset(*(a[mask] for a in self._arrays()))

    def _arrays(self) -> tuple[np.ndarray, ...]:
        return (
            self.season,
            self.game_id,
            self.play_index,
            self.posteam_is_home,
            self.X,
            self.y,
            self.source_wp,
        )


def load_dataset(con: duckdb.DuckDBPyConnection, first: int, last: int) -> Dataset:
    cols = con.execute(_QUERY, [first, last]).fetchnumpy()

    def f(name: str) -> np.ndarray:
        a = cols[name]
        if np.ma.isMaskedArray(a):
            a = np.ma.filled(a.astype("float64"), np.nan)
        return np.asarray(a, dtype="float64")

    X = np.column_stack([f(n) for n in FEATURE_NAMES])
    return Dataset(
        season=np.asarray(cols["season"]),
        game_id=np.asarray(cols["game_id"]),
        play_index=np.asarray(cols["play_index"]),
        posteam_is_home=np.asarray(cols["posteam_is_home"], dtype=bool),
        X=X,
        y=np.asarray(cols["posteam_won"], dtype="int64"),
        source_wp=f("source_wp"),
    )


def to_home_wp(wp_posteam: np.ndarray, posteam_is_home: np.ndarray) -> np.ndarray:
    return np.where(posteam_is_home, wp_posteam, 1.0 - wp_posteam)
