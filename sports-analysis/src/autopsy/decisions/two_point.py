"""T3.3: after a touchdown, kick the extra point or go for two?

State is taken AFTER the touchdown (``score_diff`` already includes the 6 points). Each option
scores 0/1/2 more points, then the opponent receives the kickoff. Success rates are the empirical
league rates (XP from 2015, when the kick moved back; two-point tries from the 2-yard line), with
Beta posterior draws for their sampling uncertainty. They are league averages: no team-specific
kicker or offense, which is the main limit on how much weight a verdict deserves.
"""

from __future__ import annotations

import numpy as np

from autopsy.decisions.config import DEFAULT, DecisionConfig
from autopsy.decisions.fourth_down import M, _pick, _states
from autopsy.decisions.framework import (
    Branch,
    Comparison,
    OptionResult,
    State,
    WPLike,
    advance,
    compare,
    summarize,
    win_prob,
)
from autopsy.decisions.outcomes import OutcomeModels

TRY_SENSITIVITY = ((0.0, -0.05), (0.0, 0.05), (-0.03, 0.0), (0.03, 0.0))  # (xp shift, 2pt shift)


def build_try_options(
    s: State,
    wp: WPLike,
    om: OutcomeModels,
    K: int,
    rng: np.random.Generator,
    xp_shift: float = 0.0,
    two_shift: float = 0.0,
) -> dict[str, list[Branch]]:
    p_xp = np.clip(
        rng.beta(1 + om.p_xp * om.n_xp, 1 + (1 - om.p_xp) * om.n_xp, size=K) + xp_shift, 0.01, 0.99
    )
    p_two = np.clip(
        rng.beta(1 + om.p_two * om.n_two, 1 + (1 - om.p_two) * om.n_two, size=K) + two_shift,
        0.01,
        0.99,
    )
    secs = advance(s.secs, om.elapsed_secs("go_td", s.score_diff, s.secs))
    kick = _pick(om.kick_opp_yl, M, rng, 75.0)

    def after(points: float) -> np.ndarray:
        st = _states(s, np.full(M, s.score_diff + points), secs, False, kick)
        return win_prob(wp, st)

    return {
        "extra_point": [Branch(p_xp, after(1.0)), Branch(1 - p_xp, after(0.0))],
        "two_point": [Branch(p_two, after(2.0)), Branch(1 - p_two, after(0.0))],
    }


def evaluate_try(
    s: State,
    wp: WPLike,
    om: OutcomeModels,
    K: int = 400,
    seed: int = 0,
    xp_shift: float = 0.0,
    two_shift: float = 0.0,
) -> dict[str, OptionResult]:
    rng = np.random.default_rng(seed)
    return summarize(build_try_options(s, wp, om, K, rng, xp_shift, two_shift), K, seed + 1)


def judge_try(
    s: State,
    actual: str,
    wp: WPLike,
    om: OutcomeModels,
    K: int = 400,
    seed: int = 0,
    cfg: DecisionConfig = DEFAULT,
) -> tuple[dict[str, OptionResult], Comparison]:
    res = evaluate_try(s, wp, om, K, seed)
    cmp = compare(res, actual, cfg.min_margin)
    if cmp.verdict == "clear_mistake":
        for xs, ts in TRY_SENSITIVITY:
            alt = evaluate_try(s, wp, om, K, seed, xs, ts)
            if max(alt, key=lambda k: alt[k].mean) != cmp.best:
                cmp.verdict = "assumption_sensitive"
                break
    return res, cmp
