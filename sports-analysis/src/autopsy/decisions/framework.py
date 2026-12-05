"""T3.1: decision framework. Compare options by expected win probability WITH uncertainty.

An option is a set of ``Branch``es. A branch has a probability (K draws, reflecting parameter
uncertainty) and a sample of resulting win probabilities (resampled to reflect empirical-outcome
uncertainty). Per draw k, option value = sum over branches of prob_k * bootstrap-mean(wp). The
spread over draws gives an interval.

What the interval covers: uncertainty in the fitted probabilities (conversion, field-goal) and
sampling noise in the empirical outcome distributions. What it does NOT cover: error in the win-
probability model itself, matchup/personnel/weather effects, and selection bias in who attempted
what historically. So "within noise" is a conservative statement about THIS model, and a "clear
mistake" verdict means "the model is confident", not "certain".

All win probabilities here are from the decision-making team's perspective.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from autopsy.decisions.config import DEFAULT

HALF_END = 1800.0


class WPLike(Protocol):
    def predict(self, X: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class State:
    """Situation at the start of a play, from the possession team's view (the decider)."""

    score_diff: float
    secs: float  # game seconds remaining (regulation, 0-3600)
    down: int
    ytg: float
    yl: float  # yardline_100: yards to the opponent's goal line
    to_off: int = 3
    to_def: int = 3
    rec2h: bool = False  # possession team receives the 2nd-half kickoff (first half only)


@dataclass
class States:
    """Batch of resulting states, all from the DECIDER's perspective."""

    diff: np.ndarray  # decider score minus opponent score
    secs: np.ndarray
    has_ball: np.ndarray  # bool: decider is on offense in the new state
    down: np.ndarray
    ytg: np.ndarray
    yl: np.ndarray  # new possession team's yardline_100
    to_dec: float
    to_opp: float
    rec2h_dec: bool


def advance(secs: float, elapsed: np.ndarray | float) -> np.ndarray:
    """Run the clock; a first-half play cannot run past halftime (approximation: clip there)."""
    new = secs - np.asarray(elapsed, dtype=float)
    if secs > HALF_END:
        new = np.maximum(new, HALF_END)
    return np.maximum(new, 0.0)


def win_prob(wp: WPLike, s: States) -> np.ndarray:
    """Decider's win probability in each resulting state (terminal when the clock hits 0)."""
    n = len(s.diff)
    first_half = s.secs > HALF_END
    rec_dec = float(s.rec2h_dec) * first_half
    pos_diff = np.where(s.has_ball, s.diff, -s.diff)
    to_pos = np.where(s.has_ball, s.to_dec, s.to_opp)
    to_neg = np.where(s.has_ball, s.to_opp, s.to_dec)
    rec_pos = np.where(s.has_ball, rec_dec, first_half - rec_dec)
    X = np.column_stack([pos_diff, s.secs, s.down, s.ytg, s.yl, to_pos, to_neg, rec_pos])
    p_pos = wp.predict(X)
    p = np.where(s.has_ball, p_pos, 1.0 - p_pos)
    over = s.secs <= 0
    if over.any():
        p = np.where(over, np.where(s.diff > 0, 1.0, np.where(s.diff < 0, 0.0, 0.5)), p)
    assert p.shape == (n,)
    return p


@dataclass
class Branch:
    prob: np.ndarray  # (K,) probability of this branch under each parameter draw
    wp: np.ndarray  # (m,) decider win probability for sampled resulting states


@dataclass
class OptionResult:
    name: str
    mean: float
    lo: float
    hi: float
    draws: np.ndarray


def option_draws(branches: list[Branch], K: int, rng: np.random.Generator) -> np.ndarray:
    total = np.zeros(K)
    for b in branches:
        m = len(b.wp)
        idx = rng.integers(0, m, size=(K, m))
        total += b.prob * b.wp[idx].mean(axis=1)
    return total


def summarize(
    options: dict[str, list[Branch]], K: int = 400, seed: int = 0
) -> dict[str, OptionResult]:
    rng = np.random.default_rng(seed)
    out = {}
    for name, branches in options.items():
        d = option_draws(branches, K, rng)
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[name] = OptionResult(name, float(d.mean()), float(lo), float(hi), d)
    return out


@dataclass
class Comparison:
    best: str
    actual: str
    delta_mean: float  # best - actual, in win probability (0.03 = 3 points)
    delta_lo: float
    delta_hi: float
    p_best_better: float  # fraction of draws where best beats actual
    verdict: str  # optimal | clear_mistake | within_noise | assumption_sensitive
    diff_draws: np.ndarray | None = None  # paired draws of (best - actual), for aggregation
    robust: bool = True  # False: best is "go" but it loses under the conversion haircut


def compare(
    results: dict[str, OptionResult], actual: str, min_margin: float = DEFAULT.min_margin
) -> Comparison:
    best = max(results, key=lambda k: results[k].mean)
    if actual not in results:
        raise KeyError(f"actual option {actual!r} not among evaluated options {sorted(results)}")
    if best == actual:
        return Comparison(
            best, actual, 0.0, 0.0, 0.0, 0.0, "optimal", np.zeros(len(results[best].draws))
        )
    diff = results[best].draws - results[actual].draws
    lo, hi = np.percentile(diff, [2.5, 97.5])
    mean = float(diff.mean())
    verdict = "clear_mistake" if (lo > 0 and mean >= min_margin) else "within_noise"
    return Comparison(
        best, actual, mean, float(lo), float(hi), float((diff > 0).mean()), verdict, diff
    )
