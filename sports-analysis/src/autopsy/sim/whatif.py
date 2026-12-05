"""T4.4: counterfactual "what if" on a real play.

Takes a real 4th-down decision from a stored game, re-simulates the rest of the game N times
under the alternative (and, as the comparator, under what the team actually chose), and reports
win probability for the alternative, for the actual choice, and the difference with intervals.

Both runs use the SAME seed (common random numbers), so asking for the choice the team really
made returns a difference of exactly 0, and the paired bootstrap interval for the difference is
tighter than two independent runs would give. The output is always an estimate with an interval
and the trial count, never a single number.

The interval covers Monte Carlo noise only (the simulator's parameters are held fixed); parameter
uncertainty and everything in docs/simulator.md "what this does not cover" sit on top of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np

from autopsy.analytics.rows import load_rows
from autopsy.decisions.framework import State
from autopsy.decisions.shortcomings import find_decisions
from autopsy.sim.game import Simulator

OPTIONS = ("go", "punt", "field_goal")


@dataclass
class WhatIfResult:
    game_id: str
    play_index: int
    state: State
    team: str
    actual: str
    alternative: str
    n: int
    seed: int
    wp_alt: float
    wp_actual: float
    delta: float  # alternative minus actual, win-probability points / 100
    delta_ci80: tuple[float, float]
    delta_ci95: tuple[float, float]
    p_alt_better: float  # share of bootstrap resamples where the alternative wins more
    wp_alt_ci95: tuple[float, float]
    real_outcome: float  # 1 win / 0.5 tie / 0 loss for the deciding team in the real game


def _decision_at(
    con: duckdb.DuckDBPyConnection, game_id: str, play_index: int
) -> tuple[State, str, str, float]:
    season = int(con.execute("SELECT season FROM games WHERE game_id = ?", [game_id]).fetchone()[0])  # type: ignore[index]
    r = load_rows(con, season, season)
    for d in find_decisions(r):
        if r.game_id[d.row] == game_id and int(r.play_index[d.row]) == play_index:
            if d.kind != "fourth_down":
                raise ValueError("what-if currently supports 4th-down decisions")
            home, away = con.execute(
                "SELECT home_team, away_team FROM games WHERE game_id = ?", [game_id]
            ).fetchone()  # type: ignore[misc]
            team = home if r.posteam_is_home[d.row] == 1 else away
            fh, fa = r.final_home[d.row], r.final_away[d.row]
            mine, theirs = (fh, fa) if r.posteam_is_home[d.row] == 1 else (fa, fh)
            outcome = 1.0 if mine > theirs else 0.0 if mine < theirs else 0.5
            return d.state, d.actual, team, outcome
    raise ValueError(f"no 4th-down decision at {game_id} play {play_index}")


def whatif(
    con: duckdb.DuckDBPyConnection,
    sim: Simulator,
    game_id: str,
    play_index: int,
    alternative: str,
    n: int = 5000,
    seed: int = 0,
    n_boot: int = 2000,
) -> WhatIfResult:
    if alternative not in OPTIONS:
        raise ValueError(f"alternative must be one of {OPTIONS}")
    state, actual, team, outcome = _decision_at(con, game_id, play_index)
    alt = sim.run(state, n=n, seed=seed, first=alternative)
    act = sim.run(state, n=n, seed=seed, first=actual)
    diff = alt.win - act.win  # paired per trial (common random numbers)
    rng = np.random.default_rng(seed + 1)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    bd = diff[boot_idx].mean(axis=1)
    ba = alt.win[boot_idx].mean(axis=1)
    return WhatIfResult(
        game_id=game_id,
        play_index=play_index,
        state=state,
        team=team,
        actual=actual,
        alternative=alternative,
        n=n,
        seed=seed,
        wp_alt=float(alt.win.mean()),
        wp_actual=float(act.win.mean()),
        delta=float(diff.mean()),
        delta_ci80=(float(np.percentile(bd, 10)), float(np.percentile(bd, 90))),
        delta_ci95=(float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))),
        p_alt_better=float((bd > 0).mean()),
        wp_alt_ci95=(float(np.percentile(ba, 2.5)), float(np.percentile(ba, 97.5))),
        real_outcome=outcome,
    )
