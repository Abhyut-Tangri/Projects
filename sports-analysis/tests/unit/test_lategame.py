"""Late-game behavior model: rules enforced, determinism, mirror symmetry, identity what-if."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from toys import toy_kernel, toy_late, toy_models

from autopsy.decisions.framework import State
from autopsy.sim.clockrules import kneel_out
from autopsy.sim.game import Simulator
from autopsy.sim.lategame import (
    INCOMPLETE,
    KNEEL,
    PASS_IN,
    PASS_OOB,
    RUN_IN,
    RUN_OOB,
    SPIKE,
    class_labels,
    late_features,
    predict_unique,
    snap_links,
)


@pytest.fixture(scope="module")
def late():  # type: ignore[no-untyped-def]
    return toy_late()


@pytest.fixture(scope="module")
def sim(late) -> Simulator:  # type: ignore[no-untyped-def]
    return Simulator(toy_kernel(), toy_models(), late)


def test_kneel_left_feature_is_the_hard_coded_rule() -> None:
    down, ih, dto = np.array([1.0, 2.0, 3.0]), np.array([90.0, 90.0, 30.0]), np.array([0, 1, 2.0])
    F = late_features(
        np.array([3.0, 3, 3]),
        ih,
        np.array([True] * 3),
        np.full(3, 3.0),
        dto,
        down,
        np.full(3, 10.0),
        np.full(3, 50.0),
    )
    assert np.allclose(F[:, 8], kneel_out(down, ih, dto).secs_left)


def test_class_labels_read_the_play_text() -> None:
    desc = np.array(
        [
            "(2:00) J.Doe left end pushed ob at KC 40 for 5 yards",
            "(1:50) J.Doe up the middle for 3 yards",
            "(1:40) P.Q pass incomplete short left to X",
            "(1:30) P.Q pass short right to X ran ob at KC 35 for 6 yards",
            "(1:20) P.Q pass short right to X for 6 yards",
            "(1:10) P.Q kneels to KC 21 for -1 yards.",
            "(1:00) P.Q spiked the ball to stop the clock.",
        ],
        dtype=object,
    )
    pt = np.array(["run", "run", "pass", "pass", "pass", "qb_kneel", "qb_spike"], dtype=object)
    r = SimpleNamespace(description=desc, play_type=pt)
    got = class_labels(r, np.arange(7))  # type: ignore[arg-type]
    assert got.tolist() == [RUN_OOB, RUN_IN, INCOMPLETE, PASS_OOB, PASS_IN, KNEEL, SPIKE]


class _Rows(SimpleNamespace):
    def __len__(self) -> int:
        return len(self.kind)


def test_snap_links_stop_at_punts_and_skip_non_snaps() -> None:
    kinds = ["scrimmage", "kick", "kick", "scrimmage", "scrimmage"]
    plays = ["run", "punt", "kickoff", "pass", "run"]
    r = _Rows(
        play_type=np.array(plays, dtype=object),
        valid=np.ones(5, dtype=bool),
        is_no_play=np.zeros(5, dtype=bool),
        kind=np.array(kinds),
        period=np.array([1, 1, 1, 1, 3]),
        games=lambda: [(0, 5)],
    )
    nxt = snap_links(r)  # type: ignore[arg-type]
    # the run is followed by the punt snap (not the next scrimmage play); the pass has no snap
    # left in its half (the next one is in the 3rd quarter)
    assert nxt.tolist()[:4] == [1, 3, 3, -1]


def test_hard_rules_on_calls_and_timeouts(late) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(0)
    n = 4000
    down = rng.integers(1, 5, n).astype(float)
    ih = rng.integers(1, 300, n).astype(float)
    F = late_features(
        rng.integers(-10, 10, n).astype(float),
        ih,
        rng.random(n) < 0.5,
        np.zeros(n),
        np.zeros(n),
        down,
        np.full(n, 8.0),
        np.full(n, 40.0),
    )
    cls = late.draw_class(F, down, ih, rng)
    assert not ((cls == KNEEL) & (down == 4)).any()  # no kneel or spike on 4th down
    assert not ((cls == SPIKE) & (down == 4)).any()
    yards = np.zeros(n)
    to = late.draw_timeout(F, cls, yards, yards >= 8, np.zeros(n, dtype=bool), rng)
    assert (to == 0).all()  # nobody has a timeout left -> nobody calls one
    ends = np.ones(n, dtype=bool)
    F2 = late_features(
        np.full(n, -3.0),
        ih,
        np.ones(n, dtype=bool),
        np.full(n, 3.0),
        np.full(n, 3.0),
        down,
        np.full(n, 8.0),
        np.full(n, 40.0),
    )
    to2 = late.draw_timeout(F2, cls, yards, yards >= 8, ends, rng)
    assert (to2 == 0).all()  # a play that ended in a score or turnover has no timeout after it


def test_elapsed_is_whole_seconds_and_within_the_play_clock(late) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(1)
    n = 3000
    F = late_features(
        np.full(n, -3.0),
        np.full(n, 100.0),
        np.ones(n, dtype=bool),
        np.full(n, 2.0),
        np.full(n, 2.0),
        np.full(n, 1.0),
        np.full(n, 10.0),
        np.full(n, 50.0),
    )
    cls = rng.integers(0, 7, n)
    el = late.draw_elapsed(
        F, cls, np.zeros(n), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool), np.zeros(n), rng
    )
    assert (el == np.rint(el)).all() and el.min() >= 0 and el.max() <= 50


def test_predict_unique_matches_direct_prediction(late) -> None:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(2)
    X = np.repeat(
        late_features(
            rng.integers(-7, 7, 40).astype(float),
            rng.integers(5, 290, 40).astype(float),
            rng.random(40) < 0.5,
            np.full(40, 2.0),
            np.full(40, 1.0),
            rng.integers(1, 5, 40).astype(float),
            np.full(40, 7.0),
            np.full(40, 45.0),
        ),
        20,
        axis=0,
    )
    assert np.allclose(predict_unique(late.clf.predict_proba, X), late.clf.predict_proba(X))


def test_same_seed_same_result_with_the_late_model(sim) -> None:  # type: ignore[no-untyped-def]
    st = State(-3, 150, 1, 10, 70, 2, 3, False)
    a, b, c = sim.run(st, n=1500, seed=5), sim.run(st, n=1500, seed=5), sim.run(st, n=1500, seed=6)
    assert (a.win == b.win).all() and (a.final_diff == b.final_diff).all()
    assert not (a.final_diff == c.final_diff).all()


def test_team_swap_mirror_symmetry_of_the_late_play(sim) -> None:  # type: ignore[no-untyped-def]
    """The same real situation seen from the other team's side gives the mirrored result."""
    n = 800

    def one(pos_a: bool):  # type: ignore[no-untyped-def]
        sgn = 1.0 if pos_a else -1.0
        diff = np.full(n, sgn * 4.0)  # decider-minus-opponent margin
        secs = np.full(n, 95.0)
        pos = np.full(n, pos_a)
        down, ytg, yl = np.full(n, 2.0), np.full(n, 7.0), np.full(n, 35.0)
        to_dec = np.full(n, 3.0 if pos_a else 1.0)  # the same two teams, labels swapped
        to_opp = np.full(n, 1.0 if pos_a else 3.0)
        tot = np.zeros(n)
        pdiff = np.where(pos, diff, -diff)
        rng = np.random.default_rng(11)
        sim._late_play(
            np.ones(n, dtype=bool),
            diff,
            secs,
            pos,
            down,
            ytg,
            yl,
            pdiff,
            rng,
            tot,
            to_dec,
            to_opp,
            np.zeros(n, dtype=bool),
        )
        return diff, secs, pos, down, yl, to_dec, to_opp

    d1, s1, p1, dn1, y1, td1, to1 = one(True)
    d2, s2, p2, dn2, y2, td2, to2 = one(False)
    assert np.array_equal(s1, s2) and np.array_equal(dn1, dn2) and np.array_equal(y1, y2)
    assert np.array_equal(d1, -d2) and np.array_equal(p1, ~p2)
    assert np.array_equal(td1, to2) and np.array_equal(to1, td2)


def test_timeouts_never_go_negative_and_only_late_plays_use_the_model(sim) -> None:  # type: ignore[no-untyped-def]
    n = 600
    diff, secs = np.full(n, -3.0), np.full(n, 200.0)
    pos = np.ones(n, dtype=bool)
    to_dec, to_opp = np.full(n, 1.0), np.full(n, 0.0)
    for _ in range(10):
        sim._late_play(
            np.ones(n, dtype=bool),
            diff,
            secs,
            pos,
            np.ones(n),
            np.full(n, 10.0),
            np.full(n, 60.0),
            np.where(pos, diff, -diff),
            np.random.default_rng(3),
            np.zeros(n),
            to_dec,
            to_opp,
            np.zeros(n, dtype=bool),
        )
        secs[:] = 200.0
    assert to_dec.min() >= 0 and to_opp.min() >= 0


def test_a_leader_who_can_kneel_the_half_out_wins(sim) -> None:  # type: ignore[no-untyped-def]
    res = sim.run(State(3, 60, 1, 10, 60, 3, 0, False), n=1500, seed=2)  # opponent has no timeouts
    assert res.wp > 0.97
    assert res.plays.max() <= 6


def test_identity_counterfactual_is_exactly_zero_in_the_late_game(sim) -> None:  # type: ignore[no-untyped-def]
    st = State(-2, 100, 4, 5, 60, 2, 2, False)
    a = sim.run(st, n=3000, seed=9, first="punt")
    b = sim.run(st, n=3000, seed=9, first="punt")
    assert (a.win - b.win).mean() == 0.0
    c = sim.run(st, n=3000, seed=9, first="go")
    assert (a.win == c.win).mean() < 1.0  # a different forced play changes outcomes


def test_bootstrap_refit_of_pools_keeps_the_model_usable(late) -> None:  # type: ignore[no-untyped-def]
    import pyarrow.parquet as pq
    from test_shortcomings import FIX

    from autopsy.analytics.rows import load_rows
    from autopsy.core.db import connect
    from autopsy.sim.lategame import refit_pools
    from autopsy.sim.uncertainty import resample_games
    from autopsy.sports.nfl.adapters import nflverse as nv

    con = connect()
    nv.load_normalized(
        con, [nv.normalize_game(pq.read_table(FIX / "2023_01_DET_KC.parquet"), "2023_01_DET_KC")]
    )
    r = resample_games(load_rows(con, 2023, 2023), np.random.default_rng(0))
    m2 = refit_pools(late, r, 2023)
    assert m2.clf is late.clf and m2.el_reg is late.el_reg  # boosted models held fixed
    rng = np.random.default_rng(0)
    cls = np.array([RUN_IN, PASS_IN, PASS_OOB, RUN_OOB] * 50)
    y, _, _ = m2.draw_play(
        cls,
        np.zeros(len(cls), dtype=int),
        np.full(len(cls), 2.0),
        np.full(len(cls), 8.0),
        np.full(len(cls), 40.0),
        rng,
    )
    assert len(y) == len(cls) and np.isfinite(y).all()


def test_late_game_what_ifs_carry_the_understated_label() -> None:
    from autopsy.sim.whatif import WhatIfResult

    def res(secs: float) -> WhatIfResult:
        return WhatIfResult(
            "g",
            1,
            State(0, secs, 4, 2, 50, 3, 3, False),
            "T",
            "go",
            "punt",
            10,
            0,
            0.5,
            0.5,
            0.0,
            (0, 0),
            (0, 0),
            0.5,
            (0, 0),
            1.0,
        )

    assert "LOW CONFIDENCE" in (res(100.0).late_game_caveat or "")
    assert "LOW CONFIDENCE" in (res(1800.0 + 150.0).late_game_caveat or "")  # end of first half
    assert "understate" in (res(500.0).late_game_caveat or "")
    assert res(3000.0).late_game_caveat is None
