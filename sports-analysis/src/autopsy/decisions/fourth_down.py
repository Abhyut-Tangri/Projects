"""T3.2: fourth-down evaluator: go for it / punt / field goal, by expected win probability."""

from __future__ import annotations

import numpy as np

from autopsy.decisions.config import DEFAULT, DecisionConfig
from autopsy.decisions.framework import (
    Branch,
    Comparison,
    OptionResult,
    State,
    States,
    WPLike,
    advance,
    compare,
    summarize,
    win_prob,
)
from autopsy.decisions.outcomes import (
    OutcomeModels,
    fg_features,
    ytg_bucket,
)

M = 200  # sampled resulting states per branch
PUNT_MIN_YL = 30  # punting from closer than this is not modeled
FG_MAX_DIST = 66


def _first_down_ytg(yl: np.ndarray) -> np.ndarray:
    return np.minimum(10.0, yl)


def _pick(arr: np.ndarray, size: int, rng: np.random.Generator, fallback: float) -> np.ndarray:
    return rng.choice(arr, size=size, replace=True) if len(arr) else np.full(size, fallback)


def _states(s: State, diff: np.ndarray, secs: np.ndarray, has_ball: bool, yl: np.ndarray) -> States:
    n = len(diff)
    return States(
        diff=diff,
        secs=np.broadcast_to(np.asarray(secs, dtype=float), (n,)).copy(),
        has_ball=np.full(n, has_ball),
        down=np.ones(n),
        ytg=_first_down_ytg(yl),
        yl=yl,
        to_dec=s.to_off,
        to_opp=s.to_def,
        rec2h_dec=s.rec2h,
    )


def _score_then_kickoff(
    s: State, om: OutcomeModels, rng: np.random.Generator, points: float, kind: str
) -> States:
    yl = _pick(om.kick_opp_yl, M, rng, 75.0)
    diff = np.full(M, s.score_diff + points)
    secs = advance(s.secs, om.elapsed_secs(kind, s.score_diff, s.secs))
    return _states(s, diff, secs, False, yl)


def build_options(
    s: State,
    wp: WPLike,
    om: OutcomeModels,
    K: int,
    rng: np.random.Generator,
    conv_shift: float = 0.0,
    fg_shift: float = 0.0,
    shrink_k: float = DEFAULT.shrink_k,
) -> dict[str, list[Branch]]:
    if s.down != 4:
        raise ValueError("fourth-down evaluator needs down == 4")
    opts: dict[str, list[Branch]] = {}

    # ---- go for it
    betas = om.conv.draw(K, rng)
    p_conv = np.clip(om.conv_prob(s.ytg, s.yl, betas, shrink_k) + conv_shift, 0.01, 0.99)
    b = ytg_bucket(s.ytg)
    sy = om.succ_yards[b]
    sy = sy[sy >= s.ytg]
    gain = np.minimum(_pick(sy, M, rng, s.ytg), s.yl)
    td = gain >= s.yl
    yl_new = np.where(td, 75.0, s.yl - gain)
    d_conv = om.elapsed_secs("go_conv", s.score_diff, s.secs)
    d_td = om.elapsed_secs("go_td", s.score_diff, s.secs)
    secs_new = advance(s.secs, np.where(td, d_td, d_conv))
    kick = _pick(om.kick_opp_yl, M, rng, 75.0)
    succ = States(
        diff=np.where(td, s.score_diff + 7.0, s.score_diff),
        secs=secs_new,
        has_ball=~td,
        down=np.ones(M),
        ytg=np.where(td, _first_down_ytg(kick), _first_down_ytg(yl_new)),
        yl=np.where(td, kick, yl_new),
        to_dec=s.to_off,
        to_opp=s.to_def,
        rec2h_dec=s.rec2h,
    )
    fy = om.fail_yards[b]
    fy = fy[fy < s.ytg]
    fgain = _pick(fy, M, rng, 0.0)
    opp_yl = np.clip(100.0 - (s.yl - fgain), 1.0, 99.0)
    fail = _states(
        s,
        np.full(M, s.score_diff),
        advance(s.secs, om.elapsed_secs("go_fail", s.score_diff, s.secs)),
        False,
        opp_yl,
    )
    opts["go"] = [Branch(p_conv, win_prob(wp, succ)), Branch(1 - p_conv, win_prob(wp, fail))]

    # ---- field goal
    dist = s.yl + 17.0
    if dist <= FG_MAX_DIST:
        pf = np.clip(
            om.fg.p(fg_features(np.array([dist])), om.fg.draw(K, rng))[0] + fg_shift, 0.01, 0.99
        )
        made = _score_then_kickoff(s, om, rng, 3.0, "fg_made")
        miss_yl = np.full(M, min(80.0, 93.0 - s.yl))
        miss = _states(
            s,
            np.full(M, s.score_diff),
            advance(s.secs, om.elapsed_secs("fg_miss", s.score_diff, s.secs)),
            False,
            miss_yl,
        )
        opts["field_goal"] = [Branch(pf, win_prob(wp, made)), Branch(1 - pf, win_prob(wp, miss))]

    # ---- punt
    if s.yl >= PUNT_MIN_YL:
        opp = _pick(om.punt_samples(s.yl), M, rng, 80.0)
        punt = _states(
            s,
            np.full(M, s.score_diff),
            advance(s.secs, om.elapsed_secs("punt", s.score_diff, s.secs)),
            False,
            opp,
        )
        opts["punt"] = [Branch(np.ones(K), win_prob(wp, punt))]
    return opts


def evaluate_fourth_down(
    s: State,
    wp: WPLike,
    om: OutcomeModels,
    K: int = 400,
    seed: int = 0,
    conv_shift: float = 0.0,
    fg_shift: float = 0.0,
    shrink_k: float = DEFAULT.shrink_k,
) -> dict[str, OptionResult]:
    rng = np.random.default_rng(seed)
    opts = build_options(s, wp, om, K, rng, conv_shift, fg_shift, shrink_k)
    return summarize(opts, K, seed + 1)


# Plausible bias in the fitted probabilities (selection bias, matchup): used for robustness only.
SENSITIVITY = ((-0.05, 0.0), (0.05, 0.0), (0.0, -0.03), (0.0, 0.03))


def judge_fourth_down(
    s: State,
    actual: str,
    wp: WPLike,
    om: OutcomeModels,
    K: int = 400,
    seed: int = 0,
    cfg: DecisionConfig = DEFAULT,
) -> tuple[dict[str, OptionResult], Comparison]:
    """Verdicts: optimal | clear_mistake | within_noise | assumption_sensitive.

    clear_mistake needs the sampling interval to exclude 0, a gap of at least ``cfg.min_margin``,
    AND the same option to stay best when conversion is shifted +-5 points, field goals +-3
    points, or the conversion-shrinkage strength moves across ``cfg.shrink_range``."""
    res = evaluate_fourth_down(s, wp, om, K, seed, shrink_k=cfg.shrink_k)
    cmp = compare(res, actual, cfg.min_margin)
    if cmp.verdict == "clear_mistake":
        h = cfg.robust_haircut
        if cmp.best == "go":
            alt = evaluate_fourth_down(s, wp, om, K, seed, -h, 0.0, cfg.shrink_k)
            cmp.robust = max(alt, key=lambda o: alt[o].mean) == "go"
        alts = [(cs, fs, cfg.shrink_k) for cs, fs in SENSITIVITY]
        alts += [(0.0, 0.0, k) for k in cfg.shrink_range]
        if cfg.extrapolated(s.yl, s.ytg):
            alts += [(-h, 0.0, cfg.shrink_k), (h, 0.0, cfg.shrink_k)]
        for cs, fs, k in alts:
            alt = evaluate_fourth_down(s, wp, om, K, seed, cs, fs, k)
            if max(alt, key=lambda o: alt[o].mean) != cmp.best:
                cmp.verdict = "assumption_sensitive"
                break
    return res, cmp
