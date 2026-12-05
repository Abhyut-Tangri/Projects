"""T3.5: judge every real 4th-down and extra-point/two-point decision, then rank missed
opportunities per team by win-probability cost.

Scope: 4th-down go/punt/field-goal and post-touchdown XP/2-pt. Timeout and clock-management
decisions are not covered yet (T3.4). Decisions outside the models' domain are skipped, not
guessed: yards-to-go > 20 (Hail Marys), under 8 seconds left (end-of-half heaves), overtime.

Cost = (best option's expected WP) - (chosen option's expected WP), in win-probability points
(0.02 = 2 points). It is >= 0 by construction, so summing it over many decisions overstates real
cost whenever the gaps are within model error. Rankings therefore use CLEAR mistakes only
(interval excludes 0, gap >= 1 point, robust to the sensitivity shifts); "all gaps" is shown as
an upper bound. See docs/decision-method.md for what the intervals do and do not cover.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
from threadpoolctl import threadpool_limits

from autopsy.analytics.rows import Rows, load_rows
from autopsy.decisions.cache import CachedWP
from autopsy.decisions.config import DEFAULT, DecisionConfig
from autopsy.decisions.fourth_down import judge_fourth_down
from autopsy.decisions.framework import State, WPLike
from autopsy.decisions.outcomes import OutcomeModels
from autopsy.decisions.two_point import judge_try

MAX_YTG = 20
MIN_SECS = 8.0


@dataclass
class Decision:
    row: int  # index into Rows
    kind: str  # "fourth_down" | "try"
    actual: str  # go | punt | field_goal | extra_point | two_point
    state: State


def _timeouts(v: float) -> int:
    return 3 if np.isnan(v) else int(v)  # ESPN lacks timeouts: assume 3 (documented)


def find_decisions(r: Rows) -> list[Decision]:
    out: list[Decision] = []
    X = r.X_wp
    for i_np in np.flatnonzero(r.valid & ~r.is_no_play):
        i = int(i_np)
        secs = X[i, 1]
        if secs < MIN_SECS:
            continue

        def st(down: int, ytg: float, yl: float, i: int = i) -> State:
            return State(
                score_diff=float(X[i, 0]),
                secs=float(X[i, 1]),
                down=down,
                ytg=ytg,
                yl=yl,
                to_off=_timeouts(X[i, 5]),
                to_def=_timeouts(X[i, 6]),
                rec2h=bool(X[i, 7] == 1.0),
            )

        pt, kind = r.play_type[i], r.kind[i]
        if kind == "conversion":
            out.append(Decision(i, "try", "two_point", st(0, 0, 2)))
        elif pt == "extra_point":
            out.append(Decision(i, "try", "extra_point", st(0, 0, 2)))
        elif X[i, 2] == 4.0 and not np.isnan(X[i, 3]) and X[i, 3] <= MAX_YTG:
            is_go = kind == "scrimmage" and pt in ("run", "pass")
            actual = "go" if is_go else (pt if pt in ("punt", "field_goal") else None)
            if actual and not np.isnan(X[i, 4]):
                out.append(
                    Decision(i, "fourth_down", actual, st(4, float(X[i, 3]), float(X[i, 4])))
                )
    return out


def _judge_chunk(
    items: list[tuple[int, Decision, str, int, str]],
    wp: WPLike,
    om: OutcomeModels,
    K: int,
    cfg: DecisionConfig,
) -> tuple[list[tuple[Any, ...]], int]:
    """Judge a batch of (seed, decision, game_id, play_index, team). Seeds are the decision's
    position in the season, so results do not depend on how the work is split."""
    rows: list[tuple[Any, ...]] = []
    skipped = 0
    with threadpool_limits(limits=1):  # tiny predictions are ~5-8x faster single-threaded
        for n, d, game_id, play_index, team in items:
            judge = judge_fourth_down if d.kind == "fourth_down" else judge_try
            try:
                res, cmp = judge(d.state, d.actual, wp, om, K, seed=n, cfg=cfg)
            except KeyError:  # chosen option is outside the model's domain (e.g. punt inside 30)
                skipped += 1
                continue
            rows.append(
                (
                    game_id,
                    play_index,
                    team,
                    d.kind,
                    d.actual,
                    cmp.best,
                    cmp.verdict,
                    res[d.actual].mean,
                    res[cmp.best].mean,
                    cmp.delta_mean,
                    cmp.delta_lo,
                    cmp.delta_hi,
                    d.state.secs,
                    d.state.score_diff,
                    d.state.ytg,
                    d.state.yl,
                    json.dumps({k: round(v.mean, 4) for k, v in res.items()}),
                    cmp.robust,
                )
            )
    return rows, skipped


def _chunk_worker(
    items: list[tuple[int, Decision, str, int, str]],
    wp: CachedWP,
    om: OutcomeModels,
    K: int,
    cfg: DecisionConfig,
) -> tuple[list[tuple[Any, ...]], int, dict[bytes, float]]:
    wp.reset_new()
    rows, skipped = _judge_chunk(items, wp, om, K, cfg)
    return rows, skipped, wp.new_entries()


def evaluate_decisions(
    con: duckdb.DuckDBPyConnection,
    wp: WPLike,
    om: OutcomeModels,
    first: int,
    last: int,
    K: int = 200,
    progress: Any = None,
    cfg: DecisionConfig = DEFAULT,
    workers: int = 1,
) -> int:
    """Judge every decision in seasons first..last and store in decision_evals. Returns count.

    ``workers`` > 1 splits decisions across processes (only with a CachedWP, whose new entries
    are merged back); verdicts are identical to a single-process run."""
    r = load_rows(con, first, last)
    teams = {
        g: (h, a)
        for g, h, a in con.execute(
            "SELECT game_id, home_team, away_team FROM games WHERE season BETWEEN ? AND ?",
            [first, last],
        ).fetchall()
    }
    decisions = find_decisions(r)
    items = []
    for n, d in enumerate(decisions):
        home, away = teams[r.game_id[d.row]]
        team = home if r.posteam_is_home[d.row] == 1 else away
        items.append((n, d, str(r.game_id[d.row]), int(r.play_index[d.row]), team))
    if workers > 1 and isinstance(wp, CachedWP):
        from joblib import Parallel, delayed

        step = 100
        chunks = [items[i : i + step] for i in range(0, len(items), step)]
        done = Parallel(n_jobs=workers, backend="loky", return_as="generator")(
            delayed(_chunk_worker)(c, wp, om, K, cfg) for c in chunks
        )
        rows: list[tuple[Any, ...]] = []
        skipped = 0
        for k, (cr, cs, new) in enumerate(done):
            rows += cr
            skipped += cs
            wp.merge(new)
            if progress:
                progress(min((k + 1) * step, len(items)), len(items))
    else:
        rows, skipped = [], 0
        for k in range(0, len(items), 200):
            cr, cs = _judge_chunk(items[k : k + 200], wp, om, K, cfg)
            rows += cr
            skipped += cs
            if progress:
                progress(min(k + 200, len(items)), len(items))
    con.execute("BEGIN")
    try:
        con.executemany(
            "DELETE FROM decision_evals WHERE game_id = ?",
            [[g] for g in sorted(set(r.game_id.tolist()))],
        )
        con.executemany(f"INSERT INTO decision_evals VALUES ({', '.join('?' * 18)})", rows)
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise
    if skipped and progress:
        progress(-skipped, len(decisions))
    return len(rows)


def team_table(con: duckdb.DuckDBPyConnection, season: int) -> list[dict[str, Any]]:
    """Per-team summary for a season, ranked by clear-mistake cost."""
    cur = con.execute(
        """
        SELECT e.team, count(*) AS decisions,
               count(*) FILTER (WHERE verdict = 'optimal') AS optimal,
               count(*) FILTER (WHERE verdict = 'clear_mistake' AND coalesce(robust, TRUE)) AS clear,
               count(*) FILTER (WHERE verdict = 'assumption_sensitive'
                                  OR (verdict = 'clear_mistake' AND NOT coalesce(robust, TRUE)))
                   AS lowconf,
               count(*) FILTER (WHERE verdict = 'within_noise') AS noise,
               coalesce(sum(cost) FILTER (WHERE verdict = 'clear_mistake'
                                          AND coalesce(robust, TRUE)), 0) AS clear_cost,
               coalesce(sum(cost) FILTER (WHERE verdict = 'assumption_sensitive'
                                          OR (verdict = 'clear_mistake'
                                              AND NOT coalesce(robust, TRUE))), 0) AS lowconf_cost,
               coalesce(sum(cost), 0) AS all_gaps
        FROM decision_evals e JOIN games g USING (game_id)
        WHERE g.season = ? GROUP BY e.team ORDER BY clear_cost DESC
        """,
        [season],
    )
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def team_missed(
    con: duckdb.DuckDBPyConnection, team: str, season: int, top: int = 10
) -> list[dict[str, Any]]:
    cur = con.execute(
        """
        SELECT e.*, p.period, p.clock_seconds, p.description, g.week
        FROM decision_evals e JOIN plays p USING (game_id, play_index) JOIN games g USING (game_id)
        WHERE g.season = ? AND e.team = ? AND e.verdict = 'clear_mistake' AND coalesce(e.robust, TRUE)
        ORDER BY e.cost DESC LIMIT ?
        """,
        [season, team, top],
    )
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]


def league_go_rates(con: duckdb.DuckDBPyConnection, season: int) -> list[dict[str, Any]]:
    """How often the model's best option is 'go' vs how often coaches went, by yards-to-go."""
    cur = con.execute(
        """
        SELECT CASE WHEN ytg <= 1 THEN '1' WHEN ytg <= 2 THEN '2' WHEN ytg <= 4 THEN '3-4'
                    WHEN ytg <= 7 THEN '5-7' ELSE '8+' END AS ytg_bucket,
               CASE WHEN yl <= 40 THEN 'opp 40 or closer' WHEN yl <= 60 THEN 'midfield'
                    ELSE 'own half' END AS field,
               count(*) AS n,
               avg((best = 'go')::INT) AS model_go,
               avg((actual = 'go')::INT) AS coaches_go
        FROM decision_evals e JOIN games g USING (game_id)
        WHERE g.season = ? AND decision = 'fourth_down' GROUP BY 1, 2 HAVING count(*) >= 15
        ORDER BY 1, 2
        """,
        [season],
    )
    cols = [d[0] for d in cur.description]
    return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]
