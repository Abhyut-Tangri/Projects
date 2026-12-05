"""T2.5: finding the pivotal moments of a game from ``play_values``.

- ``top_plays``: biggest single-play win-probability swings, by |WPA|.
- Leverage index: how much a typical play in this situation moves win probability, relative to
  the league average play. Built from the mean |WPA| of historical plays in (time, margin) bins
  (``build_leverage_table``; fit on seasons up to ``max_season`` only).
- ``momentum_runs``: stretches of consecutive drives that all shift win probability toward the
  same team. Defaults (min 3 drives, each moving WP by >= 1 point, total >= 20 points) are
  heuristics, not statistics: tune them with ``MomentumParams``.
- ``decision_points``: plays where a coach made a decision Phase 3 can evaluate (4th down,
  two-point try, timeout, kneel/spike), with leverage. Detection only: no judgement on quality.

All WP values are home-perspective; ``team`` fields name who benefited.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import duckdb

TIME_BIN_SECS = 300  # 12 bins over regulation
DIFF_BIN_PTS = 3
MAX_DIFF_BIN = 8  # |margin| of 24+ shares the last bin

_BIN_SQL = (
    f"CAST(least(floor(p.game_seconds_remaining / {TIME_BIN_SECS}), 11) AS INTEGER) AS time_bin, "
    "CAST(least(floor(abs(CASE WHEN s.posteam_is_home THEN p.home_score - p.away_score "
    f"ELSE p.away_score - p.home_score END) / {DIFF_BIN_PTS}), {MAX_DIFF_BIN}) AS INTEGER) AS diff_bin"
)

_PLAY_SQL = f"""
SELECT p.game_id, p.play_index, p.period, p.clock_seconds, p.game_seconds_remaining,
       p.home_score, p.away_score, p.kind, p.play_type, p.description, s.posteam,
       s.posteam_is_home, s.down, s.ydstogo, s.yardline_100, s.is_no_play,
       v.wp_home_before, v.wp_home_after, v.wpa_home, v.epa_home, g.home_team, g.away_team,
       {_BIN_SQL}
FROM play_values v
JOIN plays p USING (game_id, play_index)
JOIN nfl_play_state s USING (game_id, play_index)
JOIN games g USING (game_id)
"""


def build_leverage_table(con: duckdb.DuckDBPyConnection, max_season: int = 2022) -> int:
    """(Re)build leverage_table from play_values of seasons <= max_season. Returns bins."""
    con.execute("DELETE FROM leverage_table")
    con.execute(
        f"""
        INSERT INTO leverage_table
        WITH b AS (
          SELECT {_BIN_SQL}, abs(v.wpa_home) AS a
          FROM play_values v JOIN plays p USING (game_id, play_index)
          JOIN nfl_play_state s USING (game_id, play_index) JOIN games g USING (game_id)
          WHERE g.season <= ? AND v.wpa_home IS NOT NULL AND p.game_seconds_remaining IS NOT NULL
        ), overall AS (SELECT avg(a) AS m FROM b)
        SELECT time_bin, diff_bin, count(*), avg(a), avg(a) / (SELECT m FROM overall)
        FROM b GROUP BY 1, 2 HAVING count(*) >= 50
        """,
        [max_season],
    )
    return int(con.execute("SELECT count(*) FROM leverage_table").fetchone()[0])  # type: ignore[index]


def _rows(con: duckdb.DuckDBPyConnection, sql: str, params: list[Any]) -> list[dict[str, Any]]:
    cur = con.execute(sql, params)
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def _plays(con: duckdb.DuckDBPyConnection, game_id: str) -> list[dict[str, Any]]:
    sql = f"""
    SELECT q.*, l.leverage FROM ({_PLAY_SQL} WHERE p.game_id = ?) q
    LEFT JOIN leverage_table l USING (time_bin, diff_bin)
    ORDER BY q.play_index
    """
    rows = _rows(con, sql, [game_id])
    for r in rows:
        w = r["wpa_home"]
        r["team_benefited"] = (
            None if w is None or w == 0 else (r["home_team"] if w > 0 else r["away_team"])
        )
    return rows


def top_plays(con: duckdb.DuckDBPyConnection, game_id: str, n: int = 10) -> list[dict[str, Any]]:
    rows = [r for r in _plays(con, game_id) if r["wpa_home"] is not None]
    return sorted(rows, key=lambda r: abs(r["wpa_home"]), reverse=True)[:n]


@dataclass(frozen=True)
class MomentumParams:
    min_drives: int = 3
    min_drive_shift: float = 0.01  # each drive must move WP at least this far toward the team
    min_total_shift: float = 0.20


def momentum_runs(
    con: duckdb.DuckDBPyConnection, game_id: str, params: MomentumParams = MomentumParams()
) -> list[dict[str, Any]]:
    drives = _rows(
        con,
        """
        SELECT p.drive_index, min(p.play_index) AS first_play, max(p.play_index) AS last_play,
               sum(v.wpa_home) AS shift, any_value(g.home_team) AS home, any_value(g.away_team) AS away
        FROM play_values v JOIN plays p USING (game_id, play_index) JOIN games g USING (game_id)
        WHERE p.game_id = ? AND p.drive_index IS NOT NULL AND v.wpa_home IS NOT NULL
        GROUP BY p.drive_index ORDER BY min(p.play_index)
        """,
        [game_id],
    )
    runs: list[dict[str, Any]] = []
    cur: list[dict[str, Any]] = []

    def flush() -> None:
        total = sum(d["shift"] for d in cur)
        if len(cur) >= params.min_drives and abs(total) >= params.min_total_shift:
            runs.append(
                {
                    "team": cur[0]["home"] if total > 0 else cur[0]["away"],
                    "drives": len(cur),
                    "first_drive": cur[0]["drive_index"],
                    "last_drive": cur[-1]["drive_index"],
                    "first_play": cur[0]["first_play"],
                    "last_play": cur[-1]["last_play"],
                    "wp_shift_home": total,
                    "wp_shift_for_team": abs(total),
                }
            )

    for d in drives:
        ok = abs(d["shift"]) >= params.min_drive_shift
        if ok and cur and (d["shift"] > 0) == (cur[-1]["shift"] > 0):
            cur.append(d)
            continue
        flush()
        cur = [d] if ok else []
    flush()
    return sorted(runs, key=lambda r: -r["wp_shift_for_team"])


def decision_type(r: dict[str, Any]) -> tuple[str, str] | None:
    """(decision type, what the team actually did) or None if not an evaluable decision."""
    if r["is_no_play"]:
        return None
    if r["kind"] == "conversion":
        return "two_point", "go_for_two"
    if r["kind"] == "timeout":
        return "timeout", "timeout"
    pt = r["play_type"]
    if pt in ("qb_kneel", "qb_spike"):
        return "clock", pt
    if r["down"] == 4:
        if pt in ("run", "pass"):
            return "fourth_down", "go"
        if pt in ("punt", "field_goal"):
            return "fourth_down", pt
    return None


def decision_points(
    con: duckdb.DuckDBPyConnection, game_id: str, min_leverage: float = 0.0
) -> list[dict[str, Any]]:
    out = []
    for r in _plays(con, game_id):
        d = decision_type(r)
        if d is None or (r["leverage"] or 0.0) < min_leverage:
            continue
        sgn = 1.0 if r["posteam_is_home"] else -1.0
        out.append(
            {
                **r,
                "decision": d[0],
                "actual": d[1],
                "wpa_posteam": None if r["wpa_home"] is None else sgn * r["wpa_home"],
            }
        )
    return out
