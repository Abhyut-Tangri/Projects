"""T4.4: counterfactual "what if" on a real play.

Takes a real 4th-down decision from a stored game, re-simulates the rest of the game N times
under the alternative (and, as the comparator, under what the team actually chose), and reports
win probability for the alternative, for the actual choice, and the difference with intervals.

Both runs use the SAME seed (common random numbers), so asking for the choice the team really
made returns a difference of exactly 0, and the paired bootstrap interval for the difference is
tighter than two independent runs would give. The output is always an estimate with an interval
and the trial count, never a single number.

``delta_ci*`` cover Monte Carlo noise only (parameters held fixed). Pass ``params`` (from
``uncertainty.bootstrap_params``) to also vary the simulator's parameters: ``param_ci*`` is the
spread of the difference across parameter draws and is the interval to quote. Everything in
docs/simulator.md "what this does not cover" sits on top of it.
"""

from __future__ import annotations

from dataclasses import dataclass

import duckdb
import numpy as np

from autopsy.analytics.rows import load_rows
from autopsy.decisions.framework import State
from autopsy.decisions.outcomes import OutcomeModels
from autopsy.decisions.shortcomings import find_decisions
from autopsy.sim.game import Simulator
from autopsy.sim.kernel import Kernel
from autopsy.sim.lategame import LateGameModel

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
    # parameter uncertainty (T4.5); None when param_draws == 0
    param_draws: int = 0
    param_ci80: tuple[float, float] | None = None  # delta across parameter draws (incl. MC noise)
    param_ci95: tuple[float, float] | None = None
    param_mean: float | None = None  # mean difference across draws (n_draw trials each)
    param_sd: float | None = None  # sd of delta due to parameters alone (MC noise removed)
    param_p_alt_better: float | None = None  # share of parameter draws where the alternative wins
    param_wp_alt_ci95: tuple[float, float] | None = None
    # 41 quantiles (0, 2.5, ..., 100 %) of the bootstrap distribution of the difference
    delta_quantiles: tuple[float, ...] = ()

    @property
    def late_game_caveat(self) -> str | None:
        """Label for decisions in the last ten minutes of a half, where the simulator's late-game
        behavior model is used (docs/late-game-model.md): lowest confidence under 3 minutes."""
        in_half = self.state.secs - 1800.0 if self.state.secs > 1800.0 else self.state.secs
        if in_half <= 180.0:
            return (
                "LOW CONFIDENCE: under 3 minutes left in the half. Late-game behavior is the "
                "simulator's weakest region (trailing teams ~1.6 pts too pessimistic vs the WP "
                "model) and parameter intervals UNDERSTATE uncertainty: the call, timeout and "
                "clock models are not resampled."
            )
        if in_half <= 600.0:
            return (
                "Late in a half: parameter intervals understate uncertainty (the late-game call, "
                "timeout and clock models are not resampled)."
            )
        return None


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
    n: int = 20000,
    seed: int = 0,
    n_boot: int = 2000,
    params: list[tuple[Kernel, OutcomeModels, LateGameModel | None]] | None = None,
    n_draw: int = 8000,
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
    pd: dict[str, object] = {}
    if params:
        d_b, a_b, v_b = [], [], []
        for b, (k_b, om_b, lm_b) in enumerate(params):
            sb = Simulator(k_b, om_b, lm_b)
            ra = sb.run(state, n=n_draw, seed=seed + 1000 + b, first=alternative)
            rc = sb.run(state, n=n_draw, seed=seed + 1000 + b, first=actual)
            dd = ra.win - rc.win
            d_b.append(float(dd.mean()))
            a_b.append(float(ra.win.mean()))
            v_b.append(float(dd.var() / n_draw))  # Monte Carlo variance of this draw's delta
        d_arr = np.array(d_b)
        pd = {
            "param_draws": len(params),
            "param_ci80": (float(np.percentile(d_arr, 10)), float(np.percentile(d_arr, 90))),
            "param_ci95": (float(np.percentile(d_arr, 2.5)), float(np.percentile(d_arr, 97.5))),
            "param_mean": float(d_arr.mean()),
            "param_sd": float(np.sqrt(max(d_arr.var() - np.mean(v_b), 0.0))),
            "param_p_alt_better": float((d_arr > 0).mean()),
            "param_wp_alt_ci95": (
                float(np.percentile(a_b, 2.5)),
                float(np.percentile(a_b, 97.5)),
            ),
        }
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
        delta_quantiles=tuple(float(x) for x in np.percentile(bd, np.linspace(0, 100, 41))),
        **pd,  # type: ignore[arg-type]
    )
