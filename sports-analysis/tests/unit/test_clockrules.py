"""Kneel clock math and the hard limits of the late-game rules (no data, no models)."""

from __future__ import annotations

import numpy as np
import pytest

from autopsy.sim.clockrules import (
    cap_play_secs,
    kneel_allowed,
    kneel_out,
    spike_allowed,
    timeout_allowed,
)


def _can(down: int, secs: float, to: int, **kw: float | bool) -> bool:
    return bool(kneel_out(np.array([down]), np.array([secs]), np.array([to]), **kw).can_end_half[0])


# 1st down, defaults: 3 kneels at 40 s (or 3 s after a timeout) plus a 2 s 4th-down kneel.
@pytest.mark.parametrize(
    ("opp_timeouts", "max_secs"),
    [(0, 120.0), (1, 85.0), (2, 48.0), (3, 11.0)],
)
def test_kneel_out_thresholds_by_opponent_timeouts(opp_timeouts: int, max_secs: float) -> None:
    assert _can(1, max_secs, opp_timeouts)
    assert not _can(1, max_secs + 1.0, opp_timeouts)


def test_zero_timeouts_matches_the_textbook_two_minutes() -> None:
    """With the ball on 1st down and no opposing timeouts, two minutes is exactly enough."""
    assert _can(1, 120.0, 0)
    assert not _can(1, 125.0, 0)


def test_each_opponent_timeout_costs_the_leader_clock() -> None:
    cap = [
        float(
            kneel_out(
                np.array([1]), np.array([300.0]), np.array([k]), two_min_warning=False
            ).capacity[0]
        )
        for k in range(4)
    ]
    assert cap == sorted(cap, reverse=True)
    assert cap[0] - cap[1] == pytest.approx(37.0)  # one kneel goes from 40 s to 3 s


def test_later_downs_have_fewer_kneels() -> None:
    assert _can(3, 42.0, 0)  # kneel (40) + 4th-down kneel (2)
    assert not _can(3, 43.0, 0)
    assert _can(2, 82.0, 0) and not _can(2, 83.0, 0)
    assert _can(4, 2.0, 0) and not _can(4, 3.0, 0)


def test_two_minute_warning_costs_the_leader_clock() -> None:
    a = kneel_out(np.array([1]), np.array([150.0]), np.array([0]), two_min_warning=True)
    b = kneel_out(np.array([1]), np.array([150.0]), np.array([0]), two_min_warning=False)
    assert a.capacity[0] <= b.capacity[0]
    # starting at 2:01 the first kneel's burn is cut at the warning, so 2:01 is NOT enough
    assert not _can(1, 121.0, 0)
    assert _can(1, 121.0, 0, two_min_warning=False)


def test_secs_left_is_zero_when_the_half_ends() -> None:
    k = kneel_out(np.array([1, 1]), np.array([60.0, 300.0]), np.array([0, 0]))
    assert k.secs_left[0] == 0 and k.can_end_half[0]
    assert k.secs_left[1] > 0 and not k.can_end_half[1]


def test_vectorized_matches_scalar() -> None:
    rng = np.random.default_rng(0)
    d = rng.integers(1, 5, size=200)
    s = rng.uniform(1, 200, size=200)
    k = rng.integers(0, 4, size=200)
    v = kneel_out(d, s, k).can_end_half
    one = np.array([_can(int(d[i]), float(s[i]), int(k[i])) for i in range(200)])
    assert (v == one).all()


def test_kneel_allowed_needs_a_lead_a_spare_down_and_a_clock_ending_sequence() -> None:
    down = np.array([1, 3, 4, 1, 1, 1])
    pdiff = np.array([3.0, 3.0, 3.0, 0.0, -3.0, 3.0])
    can = np.array([True, True, True, True, True, False])
    ih = np.full(6, 60.0)
    assert kneel_allowed(down, pdiff, can, ih).tolist() == [True, True, False, False, False, False]


def test_spike_and_timeout_limits() -> None:
    assert spike_allowed(np.array([1, 3, 4]), np.array([50.0, 50.0, 50.0])).tolist() == [
        True,
        True,
        False,
    ]
    assert timeout_allowed(np.array([0.0, 1.0, np.nan])).tolist() == [False, True, True]
    assert cap_play_secs(np.array([-1.0, 20.0, 99.0])).tolist() == [0.0, 20.0, 50.0]
