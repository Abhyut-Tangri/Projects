"""Hard-coded late-game clock rules (no learning here).

These are the parts of late-game football that are arithmetic, not behavior, so they are written
as rules and unit-tested rather than learned from plays:

* **Kneel math.** A leading team with the ball can kneel on every remaining down. Each kneel costs
  the play itself plus the rest of the play clock, so it burns about ``CLOCK_BURN`` seconds, unless
  the defense calls a timeout right after it, which stops the clock and leaves only
  ``TIMEOUT_BURN``. The defense gets at most one timeout per kneel, the two-minute warning stops
  the clock for free at 2:00 of each half, and the kneel on 4th down hands the ball over after
  burning only the play itself (``KNEEL_PLAY``). ``kneel_out`` says whether that sequence ends the
  half. If it cannot, a leading team has to run, and getting a first down is its incentive.
* **Limits.** A team cannot call a timeout it does not have; a spike or a kneel is not possible on
  4th down (a 4th-down kneel is a turnover on downs, modeled by the empirical 4th-down policy
  instead); no play takes longer than ``MAX_PLAY_SECS`` of game clock (40-second play clock plus
  the play, a little slack for the rare long one).

The three burn constants are measured from 2010-2022 kneels (see ``docs/late-game-model.md``) and
passed in as arguments, so the tests can use round numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CLOCK_BURN = 40.0  # snap-to-snap game clock of a kneel with the clock running (play clock = 40 s)
TIMEOUT_BURN = 3.0  # a kneel followed immediately by a defensive timeout
KNEEL_PLAY = (
    2.0  # the 4th-down kneel: the clock the play itself takes before the ball changes sides
)
TWO_MIN = 120.0
MAX_PLAY_SECS = 50.0
HALF_SECS = 1800.0


@dataclass(frozen=True)
class KneelOut:
    can_end_half: np.ndarray  # bool: the sequence of kneels runs the half out
    secs_left: np.ndarray  # clock left after all kneels (0 when can_end_half)
    capacity: np.ndarray  # seconds the kneels burn when started at ``secs`` (see kneel_out)


def kneel_out(
    down: np.ndarray,
    secs: np.ndarray,
    opp_timeouts: np.ndarray,
    *,
    clock_burn: float = CLOCK_BURN,
    timeout_burn: float = TIMEOUT_BURN,
    kneel_play: float = KNEEL_PLAY,
    two_min_warning: bool = True,
) -> KneelOut:
    """Can a team kneel the half out from this state?

    ``secs`` is the clock left IN THE HALF; ``down`` 1-4 is the current down; ``opp_timeouts`` is
    the defense's remaining timeouts. Kneels go on downs ``down`` .. 4 (the last one on 4th down is
    a turnover on downs that burns only ``kneel_play``). The defense spends a timeout after each of
    the first kneels (up to the number it has, never after the 4th-down kneel). When a kneel's
    clock would cross 2:00 the clock stops there (two-minute warning) and the next kneel starts
    from 2:00 with a fresh play clock, so part of that kneel's burn is lost to the leader.
    """
    down = np.atleast_1d(np.asarray(down, dtype=float))
    t = np.atleast_1d(np.asarray(secs, dtype=float)).copy()
    k = np.clip(np.atleast_1d(np.asarray(opp_timeouts, dtype=float)), 0, 3)
    start = t.copy()
    n_kneels = np.clip(5 - down, 1, 4)  # kneels on downs d..4
    for j in range(4):
        active = (j < n_kneels) & (t > 0)
        last = j == n_kneels - 1
        used_to = (j < k) & ~last  # the defense stops the clock after this kneel
        burn = np.where(last, kneel_play, np.where(used_to, timeout_burn, clock_burn))
        end = t - burn
        if two_min_warning:
            crosses = (t > TWO_MIN) & (end < TWO_MIN)
            end = np.where(crosses, TWO_MIN, end)
        t = np.where(active, np.maximum(end, 0.0), t)
    return KneelOut(can_end_half=t <= 0, secs_left=t, capacity=start - t)


def timeout_allowed(timeouts: np.ndarray) -> np.ndarray:
    """A team can call a timeout only while it has one left."""
    return np.nan_to_num(np.asarray(timeouts, dtype=float), nan=3.0) > 0


def kneel_allowed(
    down: np.ndarray, pdiff: np.ndarray, can_end_half: np.ndarray, in_half: np.ndarray
) -> np.ndarray:
    """A kneel needs a down to spare (1-3), a lead, and a sequence of kneels that ends the half.
    Leaders who cannot kneel the half out run instead (and so need first downs)."""
    return (down <= 3) & (pdiff > 0) & can_end_half & (in_half > 0)


def spike_allowed(down: np.ndarray, in_half: np.ndarray) -> np.ndarray:
    """A spike stops the clock at the cost of a down, so it needs a down to spare."""
    return (down <= 3) & (in_half > 0)


def cap_play_secs(elapsed: np.ndarray) -> np.ndarray:
    """No play burns more than a play clock's worth of game clock."""
    return np.clip(elapsed, 0.0, MAX_PLAY_SECS)
