"""Timeout evaluator (T3.4, first of the late-game clock decisions).

Question: at this point in the game, was it better for the team to call a timeout before the next
snap, or to let the clock run? Both options are simulated from the same post-play state:

* **call**: the clock stops; the team has one fewer timeout.
* **no call**: the same state, one more timeout for the caller, and the clock keeps running for the
  seconds a timeout would have saved. Those seconds are drawn per simulated game from the learned
  clock model (clock used without a timeout minus with one, same residual), not a constant.

The simulated late-game behavior (calls, kneels, spikes, timeouts, clock) is what teams actually do
(``lategame``); the evaluator only changes this one choice, so the other team's and the later
choices are not assumed optimal or foolish.

CONFIDENCE. Under 3 minutes left in a half is the simulator's weakest region (trailing teams were
~1.3 points too pessimistic against the win-probability model on the tuning season) and the
parameter-uncertainty intervals understate the real uncertainty: the call, timeout and clock
models are not resampled. Every result is labeled, and these decisions are NOT added to the
per-team shortcoming totals (they are not written to ``decision_evals``) until both trailing and
leading bias are under about one point against the win-probability model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np

from autopsy.analytics.rows import Rows, load_rows
from autopsy.decisions.framework import State
from autopsy.sim.game import Simulator
from autopsy.sim.kernel import Kernel
from autopsy.sim.lategame import (
    PASS_IN,
    RUN_IN,
    LateData,
    LateGameModel,
    build_late_data,
    snap_links,
)

EXCLUDED_FROM_TIMEOUT_TOTALS_NOTE = (
    "timeout decisions are not counted in per-team shortcoming totals until trailing and leading "
    "late-game bias are both under ~1 point against the win-probability model"
)
BIAS_TARGET_MET = False  # flip only when the late-game validation meets the ~1 pt target


@dataclass(frozen=True)
class TimeoutDecision:
    game_id: str
    play_index: int  # the play after which the timeout decision was made
    next_index: int  # the next snap
    team: str  # the team making the decision
    caller: str  # "offense" or "defense" (relative to the team with the ball at the next snap)
    actual: str  # "call" or "no_call"
    state: State  # the REAL state at the next snap (timeout counts as they really were)
    in_half: float
    F: np.ndarray  # late-game features of the previous play's snap
    cls: int
    yards: float
    first_down: bool
    ends: bool


@dataclass
class TimeoutEval:
    decision: TimeoutDecision
    n: int
    seed: int
    wp_call: float  # win probability of the deciding team if it calls the timeout
    wp_no_call: float
    delta: float  # call minus no call, win-probability points / 100
    delta_ci80: tuple[float, float]
    delta_ci95: tuple[float, float]
    p_call_better: float
    mean_runoff_secs: float  # clock the timeout saves, on average
    param_draws: int = 0
    param_ci95: tuple[float, float] | None = None
    param_ci80: tuple[float, float] | None = None
    param_mean: float | None = None
    param_sd: float | None = None
    in_team_totals: bool = False  # never counted in per-team shortcoming totals for now

    @property
    def confidence(self) -> str:
        if self.decision.in_half <= 180.0:
            return "low (under 3 minutes: the simulator's weakest region)"
        return "reduced (late in a half)"

    @property
    def caveat(self) -> str:
        return (
            f"Confidence {self.confidence}. Intervals UNDERSTATE uncertainty: the late-game call, "
            "timeout and clock models are not resampled. Not counted in per-team totals."
        )


def find_timeout_decisions(
    r: Rows,
    d: LateData | None = None,
    include_missed: bool = False,
    max_in_half: float = 300.0,
) -> list[TimeoutDecision]:
    """Timeout calls in the last ``max_in_half`` seconds of a half (and, with ``include_missed``,
    points in the last two minutes where the trailing team had a timeout, the clock was running
    after an in-bounds play, and it did not call one)."""
    d = d or build_late_data(r)
    X = r.X_wp
    nxt = snap_links(r)
    out: list[TimeoutDecision] = []
    for k, i in enumerate(d.idx):
        nx = int(nxt[i])
        if nx < 0 or d.to_lab[k] < 0:
            continue
        same = r.posteam_is_home[nx] == r.posteam_is_home[i]
        if not same:
            continue
        in_half_next = X[nx, 1] - 1800.0 if X[nx, 1] > 1800.0 else X[nx, 1]
        if in_half_next > max_in_half or in_half_next <= 0:
            continue
        called = int(d.to_lab[k])
        kind = None
        if called > 0:
            kind = ("call", "offense" if called == 1 else "defense")
        elif include_missed and in_half_next <= 120.0 and d.cls[k] in (RUN_IN, PASS_IN):
            pdiff, pto, dto = X[nx, 0], X[nx, 5], X[nx, 6]
            if pdiff < 0 and pto >= 1:
                kind = ("no_call", "offense")  # trailing team with the ball could stop the clock
            elif pdiff > 0 and dto >= 1:
                kind = ("no_call", "defense")  # trailing defense could stop the clock
        if kind is None or np.any(np.isnan(X[nx, [0, 1, 2, 3, 4, 5, 6]])):
            continue
        actual, caller = kind
        team = r.posteam[nx] if caller == "offense" else r.defteam[nx]
        state = State(
            score_diff=float(X[nx, 0]),
            secs=float(X[nx, 1]),
            down=int(X[nx, 2]),
            ytg=float(X[nx, 3]),
            yl=float(X[nx, 4]),
            to_off=int(X[nx, 5]),
            to_def=int(X[nx, 6]),
            rec2h=bool(X[nx, 7] == 1.0),
        )
        out.append(
            TimeoutDecision(
                game_id=str(r.game_id[i]),
                play_index=int(r.play_index[i]),
                next_index=int(r.play_index[nx]),
                team=str(team),
                caller=caller,
                actual=actual,
                state=state,
                in_half=float(in_half_next),
                F=d.F[k : k + 1].copy(),
                cls=int(d.cls[k]),
                yards=float(d.yards[k]),
                first_down=bool(d.first_down[k]),
                ends=bool(d.td[k] or d.turnover[k]),
            )
        )
    return out


def _states(
    dec: TimeoutDecision, late: LateGameModel, n: int, rng: np.random.Generator
) -> tuple[State, np.ndarray, State, np.ndarray]:
    """(state, per-trial clock) for CALL and for NO CALL, both from the decider-with-the-ball view
    of the next snap."""
    s = dec.state
    code = 1 if dec.caller == "offense" else 2
    r = late.runoff_draws(dec.F, dec.cls, dec.yards, dec.first_down, dec.ends, code, n, rng)
    if dec.actual == "call":
        s_call, secs_call = s, np.full(n, s.secs)
        no = State(
            s.score_diff,
            s.secs,
            s.down,
            s.ytg,
            s.yl,
            s.to_off + (dec.caller == "offense"),
            s.to_def + (dec.caller == "defense"),
            s.rec2h,
        )
        secs_no = np.maximum(s.secs - r, 0.0)
        return s_call, secs_call, no, secs_no
    # the real choice was not to call: calling costs a timeout and saves the runoff
    call = State(
        s.score_diff,
        s.secs,
        s.down,
        s.ytg,
        s.yl,
        s.to_off - (dec.caller == "offense"),
        s.to_def - (dec.caller == "defense"),
        s.rec2h,
    )
    return call, s.secs + r, s, np.full(n, s.secs)


def _caller_wp(wp_decider: float, dec: TimeoutDecision) -> float:
    return wp_decider if dec.caller == "offense" else 1.0 - wp_decider


def evaluate_timeout(
    sim: Simulator,
    dec: TimeoutDecision,
    n: int = 10000,
    seed: int = 0,
    n_boot: int = 500,
    params: list[tuple[Kernel, Any, LateGameModel | None]] | None = None,
    n_draw: int = 4000,
) -> TimeoutEval:
    assert sim.late is not None, "the timeout evaluator needs the late-game model"
    rng = np.random.default_rng(seed + 7)
    s_call, t_call, s_no, t_no = _states(dec, sim.late, n, rng)
    a = sim.run(s_call, n=n, seed=seed, start_secs=np.minimum(t_call, 3600.0))
    b = sim.run(s_no, n=n, seed=seed, start_secs=t_no)
    sign = 1.0 if dec.caller == "offense" else -1.0
    # per-trial caller outcome: win is the decider's; the defense's is 1 - win
    wa = a.win if sign > 0 else 1.0 - a.win
    wb = b.win if sign > 0 else 1.0 - b.win
    diff = wa - wb
    brng = np.random.default_rng(seed + 1)
    bd = diff[brng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    extra: dict[str, Any] = {}
    if params:
        d_b, v_b = [], []
        for k, (k_b, om_b, lm_b) in enumerate(params):
            sb = Simulator(k_b, om_b, lm_b, sim.beh)
            r2 = np.random.default_rng(seed + 5000 + k)
            sc, tc, sn, tn = _states(dec, lm_b or sim.late, n_draw, r2)
            ra = sb.run(sc, n=n_draw, seed=seed + 1000 + k, start_secs=np.minimum(tc, 3600.0))
            rb = sb.run(sn, n=n_draw, seed=seed + 1000 + k, start_secs=tn)
            xa = ra.win if sign > 0 else 1.0 - ra.win
            xb = rb.win if sign > 0 else 1.0 - rb.win
            dd = xa - xb
            d_b.append(float(dd.mean()))
            v_b.append(float(dd.var() / n_draw))
        arr = np.array(d_b)
        extra = {
            "param_draws": len(params),
            "param_ci80": (float(np.percentile(arr, 10)), float(np.percentile(arr, 90))),
            "param_ci95": (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))),
            "param_mean": float(arr.mean()),
            "param_sd": float(np.sqrt(max(arr.var() - np.mean(v_b), 0.0))),
        }
    return TimeoutEval(
        decision=dec,
        n=n,
        seed=seed,
        wp_call=float(wa.mean()),
        wp_no_call=float(wb.mean()),
        delta=float(diff.mean()),
        delta_ci80=(float(np.percentile(bd, 10)), float(np.percentile(bd, 90))),
        delta_ci95=(float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))),
        p_call_better=float((bd > 0).mean()),
        mean_runoff_secs=float(np.mean(np.abs(t_call - t_no))),
        **extra,
    )


def timeouts_in_game(
    con: duckdb.DuckDBPyConnection, game_id: str, include_missed: bool = False
) -> list[TimeoutDecision]:
    season = int(con.execute("SELECT season FROM games WHERE game_id = ?", [game_id]).fetchone()[0])  # type: ignore[index]
    r = load_rows(con, season, season, game_id=game_id)
    return find_timeout_decisions(r, include_missed=include_missed)
