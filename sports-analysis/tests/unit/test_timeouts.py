"""Timeout evaluator: decision finding, determinism, identity-like and directional checks."""

from __future__ import annotations

import numpy as np
import pyarrow.parquet as pq
import pytest
from test_shortcomings import FIX
from toys import toy_kernel, toy_late, toy_models

from autopsy.analytics.rows import load_rows
from autopsy.core.db import connect
from autopsy.decisions.framework import State
from autopsy.sim.game import Simulator
from autopsy.sim.lategame import PASS_IN, late_features
from autopsy.sim.timeouts import (
    EXCLUDED_FROM_TIMEOUT_TOTALS_NOTE,
    TimeoutDecision,
    evaluate_timeout,
    find_timeout_decisions,
)
from autopsy.sports.nfl.adapters import nflverse as nv


@pytest.fixture(scope="module")
def sim() -> Simulator:
    return Simulator(toy_kernel(), toy_models(), toy_late())


def _dec(state: State, caller: str = "offense", actual: str = "no_call") -> TimeoutDecision:
    in_half = state.secs - 1800.0 if state.secs > 1800.0 else state.secs
    F = late_features(
        np.array([state.score_diff]),
        np.array([in_half + 25.0]),
        np.array([state.secs <= 1800]),
        np.array([float(state.to_off)]),
        np.array([float(state.to_def)]),
        np.array([1.0]),
        np.array([10.0]),
        np.array([state.yl + 4.0]),
    )
    return TimeoutDecision(
        "g", 10, 11, "T", caller, actual, state, float(in_half), F, PASS_IN, 4.0, False, False
    )


def test_a_timeout_that_saves_clock_helps_a_trailing_offense(sim) -> None:  # type: ignore[no-untyped-def]
    dec = _dec(State(-2, 40, 3, 6, 30, 3, 3, False))
    e = evaluate_timeout(sim, dec, n=6000, seed=1, n_boot=200)
    assert e.mean_runoff_secs > 5
    assert e.delta > 0.02 and e.delta_ci95[0] > 0  # stopping the clock is worth a lot here


def test_early_in_the_half_a_timeout_is_worth_almost_nothing(sim) -> None:  # type: ignore[no-untyped-def]
    """Identity-like check: far from any clock pressure, calling vs not calling is ~ a wash."""
    dec = _dec(State(0, 3000, 1, 10, 60, 3, 3, False))
    e = evaluate_timeout(sim, dec, n=6000, seed=2, n_boot=200)
    assert abs(e.delta) < 0.03


def test_same_seed_same_result(sim) -> None:  # type: ignore[no-untyped-def]
    dec = _dec(State(-3, 90, 2, 6, 55, 2, 2, False))
    a = evaluate_timeout(sim, dec, n=1500, seed=3, n_boot=100)
    b = evaluate_timeout(sim, dec, n=1500, seed=3, n_boot=100)
    assert a == b


def test_call_and_no_call_directions_are_antisymmetric(sim) -> None:  # type: ignore[no-untyped-def]
    """Evaluating from the real 'call' state or from the real 'no call' state of the same
    situation estimates the same quantity (call minus no call)."""
    s_call = State(-2, 40, 3, 6, 30, 2, 3, False)  # offense has 2 left after calling
    s_no = State(-2, 40, 3, 6, 30, 3, 3, False)
    a = evaluate_timeout(sim, _dec(s_call, actual="call"), n=6000, seed=4, n_boot=100)
    b = evaluate_timeout(sim, _dec(s_no, actual="no_call"), n=6000, seed=4, n_boot=100)
    assert a.delta > 0 and b.delta > 0
    assert abs(a.delta - b.delta) < 0.08  # different clock reference points, same sign and size


def test_decisions_found_in_a_real_game_and_never_counted_in_team_totals(sim) -> None:  # type: ignore[no-untyped-def]
    con = connect()
    nv.load_normalized(
        con, [nv.normalize_game(pq.read_table(FIX / "2023_01_DET_KC.parquet"), "2023_01_DET_KC")]
    )
    decs = find_timeout_decisions(load_rows(con, 2023, 2023))
    kc = [d for d in decs if d.team == "KC" and d.actual == "call" and d.caller == "defense"]
    assert len(kc) >= 2  # KC's three late defensive timeouts while Detroit kneeled
    e = evaluate_timeout(sim, kc[0], n=800, seed=0, n_boot=50)
    assert (
        e.in_team_totals is False and "LOW" not in e.confidence.upper() or e.decision.in_half <= 180
    )
    assert "Not counted in per-team totals" in e.caveat and "UNDERSTATE" in e.caveat
    # nothing is written to the shortcomings table
    assert con.execute("SELECT count(*) FROM decision_evals").fetchone()[0] == 0
    assert EXCLUDED_FROM_TIMEOUT_TOTALS_NOTE


def test_the_simulator_does_not_modify_the_start_clock_it_is_given(sim) -> None:  # type: ignore[no-untyped-def]
    start = np.full(300, 120.0)
    sim.run(State(-3, 120, 1, 10, 60, 3, 3, False), n=300, seed=0, start_secs=start)
    assert (start == 120.0).all()
    dec = _dec(State(-2, 40, 3, 6, 30, 3, 3, False))
    e = evaluate_timeout(sim, dec, n=1500, seed=0, n_boot=50)
    assert 0 < e.mean_runoff_secs <= 50
