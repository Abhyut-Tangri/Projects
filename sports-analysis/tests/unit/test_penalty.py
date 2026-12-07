import numpy as np

from autopsy.sim.kernel import N_DOWN, N_YTG, N_ZONE
from autopsy.sim.penalty import PenaltyModel, apply_penalty

N = N_DOWN * N_YTG * N_ZONE


def model(rate: float, dy: float, first: bool) -> PenaltyModel:
    return PenaltyModel(
        rate=np.full(N, rate),
        dy=np.array([dy]),
        first=np.array([first]),
        cell_idx={k: np.array([0]) for k in range(N)},
    )


def state(down=2.0, ytg=10.0, yl=50.0):
    return np.array([down]), np.array([ytg]), np.array([yl])


def test_no_penalty_changes_nothing() -> None:
    d, t, y = state()
    hit = apply_penalty(
        model(0.0, -5.0, False), np.array([True]), d, t, y, np.random.default_rng(0)
    )
    assert not hit[0] and (d[0], t[0], y[0]) == (2.0, 10.0, 50.0)


def test_false_start_moves_back_and_keeps_the_down() -> None:
    d, t, y = state()
    apply_penalty(model(1.0, -5.0, False), np.array([True]), d, t, y, np.random.default_rng(0))
    assert (d[0], t[0], y[0]) == (2.0, 15.0, 55.0)


def test_defensive_penalty_with_first_down_resets() -> None:
    d, t, y = state(down=3.0, ytg=8.0, yl=40.0)
    apply_penalty(model(1.0, 5.0, True), np.array([True]), d, t, y, np.random.default_rng(0))
    assert (d[0], t[0], y[0]) == (1.0, 10.0, 35.0)


def test_gain_past_the_line_to_gain_is_a_first_down() -> None:
    d, t, y = state(down=3.0, ytg=3.0, yl=40.0)
    apply_penalty(model(1.0, 5.0, False), np.array([True]), d, t, y, np.random.default_rng(0))
    assert d[0] == 1.0 and y[0] == 35.0


def test_half_the_distance_to_the_goal_and_masked_trials_untouched() -> None:
    d, t, y = np.array([1.0, 1.0]), np.array([10.0, 10.0]), np.array([4.0, 4.0])
    hit = apply_penalty(
        model(1.0, 15.0, True), np.array([True, False]), d, t, y, np.random.default_rng(0)
    )
    assert list(hit) == [True, False]
    assert y[0] == 2.0 and t[0] == 2.0 and y[1] == 4.0
