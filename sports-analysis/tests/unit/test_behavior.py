"""Onside-kick and two-point behavior: fitting, and how the simulator uses it (stub models with
fixed probabilities so the assertions are exact)."""

from __future__ import annotations

import numpy as np
import pytest
from toys import toy_kernel, toy_late, toy_models

from autopsy.decisions.framework import State
from autopsy.sim.behavior import (
    Behavior,
    BehaviorData,
    evaluate_behavior,
    fit_behavior_data,
    onside_features,
    try_features,
)
from autopsy.sim.game import Simulator


class Const:
    """predict_proba that always says P(class 1) = p."""

    classes_ = np.array([0, 1])

    def __init__(self, p: float) -> None:
        self.p = p

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack([np.full(len(X), 1 - self.p), np.full(len(X), self.p)])


def _behavior(p_two: float, p_onside: float, p_recover: float) -> Behavior:
    return Behavior(
        try_clf=Const(p_two),
        onside_clf=Const(p_onside),
        p_recover=p_recover,
        n_onside=100,
        n_recovered=int(100 * p_recover),
        recover_yl=np.array([48.0]),
        fail_yl=np.array([55.0]),
    )


def _data(n: int = 3000) -> BehaviorData:
    rng = np.random.default_rng(0)
    margin = rng.integers(-20, 20, n).astype(float)
    secs = rng.uniform(5, 3600, n)
    second = secs <= 1800
    F_try = try_features(margin, secs, second, rng.integers(0, 4, n), rng.integers(0, 4, n))
    y_try = ((margin == -2) & (rng.random(n) < 0.8)).astype(int)  # go for two when down 2
    in_half = rng.uniform(5, 600, n)
    rm = rng.integers(-14, 15, n).astype(float)
    F_ko = onside_features(
        rm, in_half, rng.random(n) < 0.5, rng.integers(0, 4, n), rng.integers(0, 4, n)
    )
    y_ko = ((rm > 0) & (rm <= 8) & (in_half < 120) & (rng.random(n) < 0.7)).astype(int)
    rec = np.where(y_ko == 1, (rng.random(n) < 0.12).astype(float), np.nan)
    return BehaviorData(
        np.where(np.arange(n) % 2 == 0, 2019, 2020),
        F_try,
        y_try,
        np.where(np.arange(n) % 2 == 0, 2019, 2020),
        F_ko,
        y_ko,
        rec,
        np.where(y_ko == 1, rng.uniform(30, 60, n), np.nan),
    )


def test_fit_learns_the_structure_and_reports_holdout() -> None:
    d = _data()
    b = fit_behavior_data(d, 2019)  # fit on 2019, score on 2020
    p_two = b.p_two(
        try_features(
            np.array([-2.0, 7.0]),
            np.array([300.0, 300.0]),
            np.array([True, True]),
            np.array([2.0, 2.0]),
            np.array([2.0, 2.0]),
        )
    )
    assert p_two[0] > 0.5 > p_two[1]  # goes for two when down 2, not when up 7
    p_on = b.p_onside(
        onside_features(
            np.array([4.0, -4.0]),
            np.array([60.0, 60.0]),
            np.array([True, True]),
            np.array([2.0, 2.0]),
            np.array([2.0, 2.0]),
        )
    )
    assert p_on[0] > 0.3 > p_on[1]  # a trailing kicker late tries; a leading one does not
    assert 0.05 < b.p_recover < 0.2 and len(b.fail_yl) > 0
    ev = evaluate_behavior(b, d, 2020)
    assert ev["two_point"]["logloss_model"] < ev["two_point"]["logloss_prior"]
    assert ev["onside"]["logloss_model"] < ev["onside"]["logloss_prior"]


def _scored_state(sim: Simulator, first_half: bool = False):  # type: ignore[no-untyped-def]
    """Run one touchdown through ``_apply_play`` for n trials; return (diff, tot, pos, yl)."""
    n = 400
    idx = np.arange(n)
    diff, tot = np.full(n, -6.0), np.zeros(n)
    pos = np.ones(n, dtype=bool)
    down, ytg, yl = np.ones(n), np.full(n, 2.0), np.full(n, 2.0)
    secs = np.full(n, 90.0 if not first_half else 1890.0)
    sim._apply_play(
        idx,
        np.full(n, 2.0),
        np.zeros(n, dtype=bool),
        np.zeros(n, dtype=bool),
        diff,
        pos,
        down,
        ytg,
        yl,
        np.random.default_rng(0),
        tot,
        secs,
        np.full(n, 3.0),
        np.full(n, 3.0),
        np.full(n, first_half),
    )
    return diff, tot, pos, yl


def test_two_point_attempts_follow_the_behavior_model_and_conversion_rate() -> None:
    om = toy_models()
    always = Simulator(toy_kernel(), om, None, _behavior(1.0, 0.0, 0.0))
    object.__setattr__(always.om, "p_two", 1.0)  # certain conversion
    diff, tot, _, _ = _scored_state(always)
    assert (tot == 8.0).all() and (diff == 2.0).all()  # 6 + 2, trailing by 6 -> leads by 2
    never = Simulator(toy_kernel(), toy_models(), None, _behavior(0.0, 0.0, 0.0))
    _, tot2, _, _ = _scored_state(never)
    assert set(np.unique(tot2)) <= {6.0, 7.0}  # the extra point at the league rate


def test_trailing_kicker_onside_recovery_keeps_the_ball_at_the_pooled_spot() -> None:
    sim = Simulator(toy_kernel(), toy_models(), None, _behavior(0.0, 1.0, 1.0))
    _, _, pos, yl = _scored_state(sim)
    # the scoring team (the decider) trailed by 6, scored, and (after the extra point) still
    # trails or leads by a point; it tries an onside kick and recovers it every time
    assert pos.all() and (yl == 48.0).all()


def test_failed_onside_gives_the_receiver_the_pooled_spot_and_no_attempt_when_leading() -> None:
    fail = Simulator(toy_kernel(), toy_models(), None, _behavior(0.0, 1.0, 0.0))
    _, _, pos, yl = _scored_state(fail)
    assert (~pos).all() and (yl == 55.0).all()
    # outside the last ten minutes of a half no onside kick is attempted
    far = Simulator(toy_kernel(), toy_models(), None, _behavior(0.0, 1.0, 1.0))
    n = 200
    pos2 = np.ones(n, dtype=bool)
    down, ytg, yl2 = np.ones(n), np.full(n, 2.0), np.full(n, 2.0)
    far._kickoff(
        np.arange(n),
        np.zeros(n, dtype=bool),
        np.ones(n, dtype=bool),
        np.full(n, 3.0),
        np.full(n, 2900.0),
        pos2,
        down,
        ytg,
        yl2,
        np.full(n, 3.0),
        np.full(n, 3.0),
        np.zeros(n, dtype=bool),
        np.random.default_rng(1),
    )
    assert not pos2.any()  # the receiver (opponent) has the ball: ordinary kickoff


def test_field_goal_by_a_trailing_team_can_be_followed_by_an_onside_kick() -> None:
    sim = Simulator(toy_kernel(), toy_models(), toy_late(), _behavior(0.0, 1.0, 1.0))
    base = Simulator(toy_kernel(), toy_models(), toy_late())
    s = State(
        -5, 60, 4, 3, 12, 3, 3, False
    )  # down 5 with 1:00 left: a field goal leaves a TD to get
    a = sim.run(s, n=3000, seed=4, first="field_goal").wp
    b = base.run(s, n=3000, seed=4, first="field_goal").wp
    assert a > b + 0.01  # recovering the onside kick makes a made field goal worth more


def test_without_a_behavior_model_nothing_changes() -> None:
    a = Simulator(toy_kernel(), toy_models(), toy_late())
    b = Simulator(toy_kernel(), toy_models(), toy_late(), None)
    s = State(-3, 150, 1, 10, 70, 2, 3, False)
    assert (a.run(s, n=500, seed=1).win == b.run(s, n=500, seed=1).win).all()


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_const_stub_is_a_valid_classifier(p: float) -> None:
    assert Const(p).predict_proba(np.zeros((3, 2)))[:, 1].tolist() == [p] * 3
