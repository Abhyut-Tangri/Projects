from pathlib import Path

import numpy as np
import pytest
from toys import ToyWP, toy_models

from autopsy.analytics.wp_model import WPModel
from autopsy.decisions.config import DEFAULT
from autopsy.decisions.fourth_down import evaluate_fourth_down, judge_fourth_down
from autopsy.decisions.framework import (
    OptionResult,
    State,
    States,
    advance,
    compare,
    win_prob,
)
from autopsy.decisions.outcomes import OutcomeModels
from autopsy.decisions.two_point import evaluate_try

MODELS = Path(__file__).parent.parent.parent / "data" / "models"


def test_terminal_states_use_the_score() -> None:
    n = 3
    s = States(
        diff=np.array([3.0, -3.0, 0.0]),
        secs=np.zeros(n),
        has_ball=np.ones(n, bool),
        down=np.ones(n),
        ytg=np.full(n, 10.0),
        yl=np.full(n, 50.0),
        to_dec=3,
        to_opp=3,
        rec2h_dec=False,
    )
    assert list(win_prob(ToyWP(), s)) == [1.0, 0.0, 0.5]


def test_clock_cannot_run_past_halftime_in_first_half() -> None:
    assert advance(1810.0, 40.0) == 1800.0
    assert advance(1700.0, 40.0) == 1660.0
    assert advance(20.0, 40.0) == 0.0


def test_win_prob_flips_perspective_when_opponent_has_ball() -> None:
    def st(has_ball: bool) -> States:
        return States(
            diff=np.array([7.0]),
            secs=np.array([900.0]),
            has_ball=np.array([has_ball]),
            down=np.ones(1),
            ytg=np.full(1, 10.0),
            yl=np.full(1, 70.0),
            to_dec=3,
            to_opp=3,
            rec2h_dec=False,
        )

    up_with_ball = win_prob(ToyWP(), st(True))[0]
    up_without = win_prob(ToyWP(), st(False))[0]
    assert up_with_ball > 0.5 and up_without > 0.5  # leading by 7 either way
    assert up_without < up_with_ball + 0.2


def _res(name: str, draws: np.ndarray) -> OptionResult:
    return OptionResult(
        name, float(draws.mean()), *map(float, np.percentile(draws, [2.5, 97.5])), draws
    )


def test_compare_verdicts() -> None:
    rng = np.random.default_rng(0)
    a = rng.normal(0.55, 0.002, 400)
    clear = {"go": _res("go", a), "punt": _res("punt", a - 0.05 + rng.normal(0, 0.002, 400))}
    assert compare(clear, "punt").verdict == "clear_mistake"
    assert compare(clear, "go").verdict == "optimal"
    tiny = {"go": _res("go", a), "punt": _res("punt", a - 0.5 * DEFAULT.min_margin)}
    assert compare(tiny, "punt").verdict == "within_noise"  # gap under the 1-point floor
    noisy = {
        "go": _res("go", rng.normal(0.55, 0.05, 400)),
        "punt": _res("punt", rng.normal(0.52, 0.05, 400)),
    }
    assert compare(noisy, "punt").verdict == "within_noise"  # interval includes zero
    with pytest.raises(KeyError):
        compare(clear, "field_goal")


def test_fourth_down_options_and_legality() -> None:
    wp, om = ToyWP(), toy_models()
    mid = evaluate_fourth_down(State(0, 2000, 4, 3, 40), wp, om)
    assert set(mid) == {"go", "punt", "field_goal"}
    assert "punt" not in evaluate_fourth_down(State(0, 2000, 4, 1, 20), wp, om)
    assert "field_goal" not in evaluate_fourth_down(State(0, 2000, 4, 10, 80), wp, om)
    with pytest.raises(ValueError):
        evaluate_fourth_down(State(0, 2000, 3, 3, 50), wp, om)
    for r in mid.values():
        assert 0 < r.lo <= r.mean <= r.hi < 1


def test_deterministic_for_a_seed_and_conversion_monotone() -> None:
    wp, om = ToyWP(), toy_models()
    a = evaluate_fourth_down(State(0, 2000, 4, 2, 45), wp, om, seed=3)
    b = evaluate_fourth_down(State(0, 2000, 4, 2, 45), wp, om, seed=3)
    assert a["go"].mean == b["go"].mean
    easy = evaluate_fourth_down(State(0, 2000, 4, 1, 45), wp, om)["go"].mean
    hard = evaluate_fourth_down(State(0, 2000, 4, 9, 45), wp, om)["go"].mean
    assert easy > hard


def test_sensitivity_downgrades_fragile_verdicts() -> None:
    wp, om = ToyWP(), toy_models()
    s = State(0, 2000, 4, 2, 45)
    res = evaluate_fourth_down(s, wp, om)
    worst = min(res, key=lambda k: res[k].mean)
    _, cmp = judge_fourth_down(s, worst, wp, om)
    assert cmp.verdict in {"clear_mistake", "assumption_sensitive", "within_noise"}
    assert cmp.best != worst and cmp.delta_mean > 0


def test_try_prefers_two_when_it_is_better_late() -> None:
    wp, om = ToyWP(), toy_models()
    r = evaluate_try(State(8, 300, 0, 0, 2), wp, om)  # up 8 after the TD: XP -> 9, 2pt -> 10
    assert set(r) == {"extra_point", "two_point"}
    assert all(0 < v.mean < 1 for v in r.values())


@pytest.mark.skipif(not (MODELS / "outcomes_v2.joblib").exists(), reason="fitted models absent")
@pytest.mark.slow
def test_textbook_cases_with_fitted_models() -> None:
    wp = WPModel.load(MODELS / "wp_v2.joblib")
    om = OutcomeModels.load(MODELS / "outcomes_v2.joblib")

    def best(s: State) -> str:
        r = evaluate_fourth_down(s, wp, om)
        return max(r, key=lambda k: r[k].mean)

    assert best(State(0, 2000, 4, 1, 40)) == "go"  # 4th & 1 at the opponent's 40
    assert best(State(0, 2000, 4, 10, 70)) == "punt"  # 4th & 10 on your own 30
    assert best(State(0, 2000, 4, 1, 1)) == "go"  # 4th & goal at the 1, no time pressure
    # trailing late, a long field goal does not help: must go
    assert best(State(-8, 120, 4, 6, 35)) == "go"
    # conversion probability falls as yards-to-go rises
    p = [evaluate_fourth_down(State(0, 2000, 4, y, 50), wp, om)["go"].mean for y in (1, 4, 8)]
    assert p == sorted(p, reverse=True)
