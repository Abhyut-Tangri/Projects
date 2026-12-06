"""T4.3: does the simulator reproduce real football? Three checks, all on seasons the kernel
never saw (2023), with the kernel fitted on seasons <= 2022.

1. Whole games: simulate full games from kickoff and compare points per team, total points, margin
   spread and plays per game with the real 2023 games.
2. Win probability: simulate from real 2023 game states and compare the simulator's win
   probability with the win-probability model's (correlation, bias, RMSE).
3. Outcomes: score both against what actually happened on the same states (Brier). The simulator
   should be about as sharp and calibrated as the WP model; it is not expected to beat it, and the
   WP model's own calibration slope (1.076) is inherited by any comparison against it.
"""

from __future__ import annotations

import itertools
from typing import Any

import duckdb
import numpy as np

from autopsy.analytics.rows import load_rows
from autopsy.decisions.framework import State, WPLike
from autopsy.sim.game import Simulator


def _real_games(con: duckdb.DuckDBPyConnection, season: int) -> dict[str, float]:
    h, a = np.array(
        con.execute(
            "SELECT home_score, away_score FROM games WHERE season = ? AND status = 'final'"
            " AND home_score IS NOT NULL",
            [season],
        ).fetchall(),
        dtype=float,
    ).T
    plays = con.execute(
        "SELECT avg(n) FROM (SELECT count(*) n FROM plays p JOIN games g USING (game_id) "
        "JOIN nfl_play_state s USING (game_id, play_index) WHERE g.season = ? AND NOT p.is_deleted "
        "AND p.kind IN ('scrimmage', 'kick') AND p.period <= 4 AND NOT s.is_no_play AND NOT p.is_penalty "
        "AND p.play_type IN ('run','pass','punt','field_goal') GROUP BY p.game_id)",
        [season],
    ).fetchone()
    return {
        "plays_per_game_run_pass_punt_fg": float(plays[0]) if plays else float("nan"),
        "n_games": len(h),
        "points_per_team": float(np.concatenate([h, a]).mean()),
        "total_points_mean": float((h + a).mean()),
        "total_points_sd": float((h + a).std()),
        "margin_sd": float((h - a).std()),
    }


def validate(
    con: duckdb.DuckDBPyConnection,
    sim: Simulator,
    wp: WPLike,
    season: int = 2023,
    n_states: int = 500,
    trials: int = 1000,
    seed: int = 0,
) -> dict[str, Any]:
    out: dict[str, Any] = {"season": season, "real": _real_games(con, season)}

    # 1. whole games: the decider starts with the ball and the opponent gets the 2nd-half kickoff
    full = sim.run(State(0, 3600, 1, 10, 75, 3, 3, False), n=20000, seed=seed)
    out["sim_games"] = {
        "points_per_team": float(full.points.mean() / 2),
        "total_points_mean": float(full.points.mean()),
        "total_points_sd": float(full.points.std()),
        "margin_sd": float(full.final_diff.std()),
        "margin_mean": float(full.final_diff.mean()),
        "plays_per_game": float(full.plays.mean()),
        "opening_possession_wp": float(full.wp),
    }

    # 2 + 3. states from real games
    r = load_rows(con, season, season)
    X = r.X_wp
    ok = (
        r.valid
        & (r.kind == "scrimmage")
        & ~r.is_no_play
        & ~np.isnan(X[:, 2])
        & ~np.isnan(X[:, 3])
        & ~np.isnan(X[:, 4])
        & (X[:, 1] > 30)
        & r.is_final
        & (r.final_home != r.final_away)
    )
    idx = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx, size=min(n_states, len(idx)), replace=False)
    sim_wp, y = [], []
    for j, i in enumerate(pick):
        st = State(
            score_diff=float(X[i, 0]),
            secs=float(X[i, 1]),
            down=int(X[i, 2]),
            ytg=float(X[i, 3]),
            yl=float(X[i, 4]),
            to_off=3 if np.isnan(X[i, 5]) else int(X[i, 5]),
            to_def=3 if np.isnan(X[i, 6]) else int(X[i, 6]),
            rec2h=bool(X[i, 7] == 1.0),
        )
        sim_wp.append(sim.run(st, n=trials, seed=seed + j).wp)
        home_won = r.final_home[i] > r.final_away[i]
        y.append(float(home_won == (r.posteam_is_home[i] == 1)))
    sim_wp_a, y_a = np.array(sim_wp), np.array(y)
    wp_a = wp.predict(X[pick])
    out["states"] = {
        "n": len(pick),
        "trials_per_state": trials,
        "corr_sim_vs_wp": float(np.corrcoef(sim_wp_a, wp_a)[0, 1]),
        "mean_bias_sim_minus_wp": float((sim_wp_a - wp_a).mean()),
        "rmse_sim_vs_wp": float(np.sqrt(np.mean((sim_wp_a - wp_a) ** 2))),
        "brier_sim": float(np.mean((sim_wp_a - y_a) ** 2)),
        "brier_wp_model": float(np.mean((wp_a - y_a) ** 2)),
        "brier_constant_half": 0.25,
    }
    d_brier = (sim_wp_a - y_a) ** 2 - (wp_a - y_a) ** 2
    out["states"]["brier_sim_minus_wp_model"] = float(d_brier.mean())
    out["states"]["brier_diff_se"] = float(d_brier.std() / np.sqrt(len(d_brier)))
    secs_a = X[pick, 1]
    phases = {
        "first_half": secs_a > 1800,
        "third_quarter": (secs_a <= 1800) & (secs_a > 900),
        "fourth_q_to_last_5min": (secs_a <= 900) & (secs_a > 300),
        "last_5_min": secs_a <= 300,
    }
    out["states"]["by_phase"] = {
        k: {
            "n": int(m.sum()),
            "bias_sim_minus_wp": float((sim_wp_a - wp_a)[m].mean()),
            "rmse_sim_vs_wp": float(np.sqrt(np.mean((sim_wp_a - wp_a)[m] ** 2))),
        }
        for k, m in phases.items()
        if m.sum() >= 10
    }
    bins = np.linspace(0, 1, 6)
    rel = []
    for lo, hi in itertools.pairwise(bins):
        m = (sim_wp_a >= lo) & (sim_wp_a < hi + (hi == 1.0) * 1e-9)
        if m.sum() >= 5:
            rel.append(
                {
                    "lo": float(lo),
                    "hi": float(hi),
                    "n": int(m.sum()),
                    "mean_sim": float(sim_wp_a[m].mean()),
                    "frac_won": float(y_a[m].mean()),
                }
            )
    out["states"]["reliability"] = rel
    return out


def _sim_chunk(
    sim: Simulator, states: list[State], trials: int, seed0: int, off: int
) -> list[float]:
    return [sim.run(st, n=trials, seed=seed0 + off + j).wp for j, st in enumerate(states)]


def _sim_states(
    sim: Simulator, states: list[State], trials: int, seed0: int, workers: int
) -> list[float]:
    """Win probability from each state; seeds depend on the state's position, not the split."""
    if workers <= 1:
        return _sim_chunk(sim, states, trials, seed0, 0)
    from joblib import Parallel, delayed

    k = max(len(states) // (workers * 4), 1)
    parts = Parallel(n_jobs=workers)(
        delayed(_sim_chunk)(sim, states[a : a + k], trials, seed0, a)
        for a in range(0, len(states), k)
    )
    return [v for p in parts for v in p]  # type: ignore[union-attr]


def validate_late(
    con: duckdb.DuckDBPyConnection,
    sim: Simulator,
    wp: WPLike,
    season: int = 2023,
    n_states: int = 2400,
    trials: int = 1000,
    seed: int = 7,
    window: tuple[float, float] = (30.0, 300.0),
    workers: int = 6,
) -> dict[str, Any]:
    """Late-game accuracy: scrimmage states in the last five minutes of EITHER half (2023 by
    default). The simulator's win probability is compared with (a) what actually happened and
    (b) the WP model, separately for the possession team trailing, tied and leading. The error
    reported against outcomes has a binomial standard error of roughly 1.5 points at 1,000
    states, so the paired comparison with the WP model is the sharper of the two."""
    r = load_rows(con, season, season)
    X = r.X_wp
    in_half = np.where(X[:, 1] > 1800.0, X[:, 1] - 1800.0, X[:, 1])
    ok = (
        r.valid
        & (r.kind == "scrimmage")
        & ~r.is_no_play
        & ~np.isnan(X[:, 2])
        & ~np.isnan(X[:, 3])
        & ~np.isnan(X[:, 4])
        & (in_half > window[0])
        & (in_half <= window[1])
        & r.is_final
        & (r.final_home != r.final_away)
    )
    idx = np.flatnonzero(ok)
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx, size=min(n_states, len(idx)), replace=False)
    states = [
        State(
            score_diff=float(X[i, 0]),
            secs=float(X[i, 1]),
            down=int(X[i, 2]),
            ytg=float(X[i, 3]),
            yl=float(X[i, 4]),
            to_off=3 if np.isnan(X[i, 5]) else int(X[i, 5]),
            to_def=3 if np.isnan(X[i, 6]) else int(X[i, 6]),
            rec2h=bool(X[i, 7] == 1.0),
        )
        for i in pick
    ]
    s = _sim_states(sim, states, trials, seed * 100003, workers)
    y = [float((r.final_home[i] > r.final_away[i]) == (r.posteam_is_home[i] == 1)) for i in pick]
    S, Y = np.array(s), np.array(y)
    W = wp.predict(X[pick])
    d, ih, gs = X[pick, 0], in_half[pick], X[pick, 1]
    to_p = np.nan_to_num(X[pick, 5], nan=3.0)
    to_d = np.nan_to_num(X[pick, 6], nan=3.0)

    def stats(m: np.ndarray) -> dict[str, float]:
        n = int(m.sum())
        e = (S - Y)[m]
        return {
            "n": n,
            "bias_vs_outcome": float(e.mean()),
            "bias_vs_outcome_se": float(e.std() / np.sqrt(n)),
            "bias_vs_wp_model": float((S - W)[m].mean()),
            "bias_vs_wp_model_se": float((S - W)[m].std() / np.sqrt(n)),
            "rmse_vs_wp_model": float(np.sqrt(np.mean((S - W)[m] ** 2))),
            "brier_sim": float(np.mean((S - Y)[m] ** 2)),
            "brier_wp_model": float(np.mean((W - Y)[m] ** 2)),
            "mean_sim": float(S[m].mean()),
            "mean_wp_model": float(W[m].mean()),
            "mean_outcome": float(Y[m].mean()),
        }

    groups = {
        "all": np.ones(len(pick), dtype=bool),
        "possession_team_trailing": d < 0,
        "possession_team_tied": d == 0,
        "possession_team_leading": d > 0,
        "trailing_last_2min": (d < 0) & (ih <= 120),
        "leading_last_2min": (d > 0) & (ih <= 120),
        "trailing_has_timeouts": (d < 0) & (to_p >= 2),
        "leading_defense_has_timeouts": (d > 0) & (to_d >= 2),
        "end_of_game": gs <= 300,
        "end_of_first_half": gs > 1800,
    }
    return {
        "_arrays": {
            "pdiff": d,
            "secs": gs,
            "in_half": ih,
            "down": X[pick, 2],
            "to_pos": to_p,
            "to_def": to_d,
            "sim": S,
            "wp": W,
            "outcome": Y,
        },
        "season": season,
        "window_in_half_secs": list(window),
        "trials_per_state": trials,
        "groups": {k: stats(m) for k, m in groups.items() if m.sum() >= 20},
        "brier_sim_minus_wp_model": float(np.mean((S - Y) ** 2 - (W - Y) ** 2)),
        "brier_diff_se": float(((S - Y) ** 2 - (W - Y) ** 2).std() / np.sqrt(len(S))),
    }
