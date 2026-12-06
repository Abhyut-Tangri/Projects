"""Shared loader: every non-deleted play of games in a range, in game order, as numpy arrays.

Unlike ``features.load_dataset`` this keeps ALL rows (markers, overtime, penalties...) because the
EP/WP chains need the full ordered sequence of scores. ``valid`` marks rows the models score.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np

_Q = """
SELECT g.season, p.game_id, p.play_index, p.period, p.clock_seconds,
       p.game_seconds_remaining, p.kind, p.play_type, p.home_score, p.away_score,
       s.posteam_is_home, s.down, s.ydstogo, s.yardline_100, s.posteam_timeouts,
       s.defteam_timeouts, s.receives_second_half_kickoff,
       s.yards_gained, s.is_touchdown, s.is_interception, s.is_fumble_lost, s.is_no_play,
       p.is_penalty, p.description, s.posteam, s.defteam, g.home_score AS final_home, g.away_score AS final_away, g.status
FROM plays p
JOIN nfl_play_state s USING (game_id, play_index)
JOIN games g USING (game_id)
WHERE NOT p.is_deleted AND {where}
ORDER BY g.season, p.game_id, p.play_index
"""


def _f(cols: dict, name: str) -> np.ndarray:
    a = cols[name]
    if np.ma.isMaskedArray(a):
        return np.ma.filled(a.astype("float64"), np.nan)
    return np.asarray(a, dtype="float64")


def _b(cols: dict, name: str) -> np.ndarray:
    a = cols[name]
    if np.ma.isMaskedArray(a):
        a = np.ma.filled(a.astype("float64"), 0.0)
    return np.asarray(a, dtype="float64") == 1.0


@dataclass(frozen=True)
class Rows:
    season: np.ndarray
    game_id: np.ndarray
    play_index: np.ndarray
    period: np.ndarray
    kind: np.ndarray
    play_type: np.ndarray
    description: np.ndarray  # raw play text (object array; may contain None)
    posteam: np.ndarray  # team abbreviations (object arrays; may contain None)
    defteam: np.ndarray
    home_score: np.ndarray
    away_score: np.ndarray
    posteam_is_home: np.ndarray  # float: 1 / 0 / NaN
    yards_gained: np.ndarray
    is_td: np.ndarray
    is_int: np.ndarray
    is_fumble_lost: np.ndarray
    is_no_play: np.ndarray
    is_penalty: np.ndarray
    final_home: np.ndarray
    final_away: np.ndarray
    is_final: np.ndarray
    X_wp: np.ndarray  # features.FEATURE_NAMES order
    X_ep: np.ndarray  # EP_FEATURE_NAMES order
    valid: np.ndarray  # rows the models can score (regulation, has possession/clock/scores)
    starts: np.ndarray  # start index of each game's slice
    ends: np.ndarray

    def __len__(self) -> int:
        return len(self.game_id)

    def games(self) -> list[tuple[int, int]]:
        return list(zip(self.starts.tolist(), self.ends.tolist(), strict=True))


EP_FEATURE_NAMES = (
    "score_diff",
    "half_seconds_remaining",
    "game_seconds_remaining",
    "down",
    "ydstogo",
    "yardline_100",
    "posteam_timeouts",
    "defteam_timeouts",
    "receives_2h_kickoff",
)


def load_rows(
    con: duckdb.DuckDBPyConnection, first: int = 0, last: int = 9999, game_id: str | None = None
) -> Rows:
    if game_id is not None:
        c = con.execute(_Q.format(where="p.game_id = ?"), [game_id]).fetchnumpy()
    else:
        c = con.execute(_Q.format(where="g.season BETWEEN ? AND ?"), [first, last]).fetchnumpy()
    period = np.asarray(c["period"], dtype="int64")
    clock, gsr = _f(c, "clock_seconds"), _f(c, "game_seconds_remaining")
    hs, as_ = _f(c, "home_score"), _f(c, "away_score")
    pih = _f(c, "posteam_is_home")
    sgn = np.where(pih == 1, 1.0, -1.0)
    score_diff = sgn * (hs - as_)
    half_secs = clock + np.where(np.isin(period, (1, 3)), 900.0, 0.0)
    rec2h = (
        np.where(
            np.ma.filled(c["receives_second_half_kickoff"].astype("float64"), 0.0) == 1.0, 1.0, 0.0
        )
        if np.ma.isMaskedArray(c["receives_second_half_kickoff"])
        else np.asarray(c["receives_second_half_kickoff"], dtype="float64")
    )
    down, ytg, yl = _f(c, "down"), _f(c, "ydstogo"), _f(c, "yardline_100")
    pto, dto = _f(c, "posteam_timeouts"), _f(c, "defteam_timeouts")
    X_wp = np.column_stack([score_diff, gsr, down, ytg, yl, pto, dto, rec2h])
    X_ep = np.column_stack([score_diff, half_secs, gsr, down, ytg, yl, pto, dto, rec2h])
    kind = np.asarray(c["kind"])
    valid = (
        (kind != "period_marker")
        & (period <= 4)
        & ~np.isnan(pih)
        & ~np.isnan(gsr)
        & ~np.isnan(hs)
        & ~np.isnan(as_)
    )
    gid = np.asarray(c["game_id"])
    if len(gid):
        _, starts = np.unique(gid, return_index=True)
        starts = np.sort(starts)
        ends = np.append(starts[1:], len(gid))
    else:
        starts = ends = np.array([], dtype="int64")
    return Rows(
        season=np.asarray(c["season"]),
        game_id=gid,
        play_index=np.asarray(c["play_index"], dtype="int64"),
        period=period,
        kind=kind,
        play_type=np.asarray(c["play_type"], dtype=object),
        description=np.asarray(c["description"], dtype=object),
        posteam=np.asarray(c["posteam"], dtype=object),
        defteam=np.asarray(c["defteam"], dtype=object),
        home_score=hs,
        away_score=as_,
        posteam_is_home=pih,
        yards_gained=_f(c, "yards_gained"),
        is_td=_b(c, "is_touchdown"),
        is_int=_b(c, "is_interception"),
        is_fumble_lost=_b(c, "is_fumble_lost"),
        is_no_play=_b(c, "is_no_play"),
        is_penalty=_b(c, "is_penalty"),
        final_home=_f(c, "final_home"),
        final_away=_f(c, "final_away"),
        is_final=np.asarray(c["status"]) == "final",
        X_wp=X_wp,
        X_ep=X_ep,
        valid=valid,
        starts=starts,
        ends=ends,
    )
