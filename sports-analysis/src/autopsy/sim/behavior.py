"""Learned behavior for two things the first simulator did not do: onside kicks and two-point tries.

Both are BEHAVIOR (what teams do), fitted from real games and used only to make simulated games
realistic. They are not recommendations: the evaluators force or search over these choices and
compare win probability, so they do not inherit coaches' habits.

* **Two-point tries.** After a touchdown, P(go for two | the scoring team's margin after the six
  points, clock, half, both teams' timeouts), a regularized boosted classifier fit on every
  extra-point and conversion attempt. The conversion rate is the league two-point rate in
  ``OutcomeModels`` (it already exists and has its own uncertainty draw).
* **Onside kicks.** After a score in the last ten minutes of a half, P(onside | the receiving
  team's margin, clock, half, both teams' timeouts), fit on every kickoff in that window. The
  recovery rate is the observed share where the kicking team kept the ball; recovered kicks start
  from the empirical kicking-team field-position pool, failed ones from the receiving team's.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from autopsy.analytics.rows import Rows
from autopsy.sim.lategame import snap_links

ONSIDE_WINDOW = 600.0  # last ten minutes of a half
TRY_FEATURES = (
    "scorer_margin_after_td",
    "game_secs",
    "in_half",
    "second_half",
    "scorer_to",
    "other_to",
)
ONSIDE_FEATURES = ("receiver_margin", "in_half", "second_half", "receiver_to", "kicker_to")


def try_features(
    margin: np.ndarray,
    game_secs: np.ndarray,
    second_half: np.ndarray,
    scorer_to: np.ndarray,
    other_to: np.ndarray,
) -> np.ndarray:
    in_half = np.where(game_secs > 1800.0, game_secs - 1800.0, game_secs)
    return np.column_stack(
        [
            np.clip(margin, -35, 35),
            game_secs,
            in_half,
            np.asarray(second_half, dtype=float),
            np.nan_to_num(scorer_to, nan=3.0),
            np.nan_to_num(other_to, nan=3.0),
        ]
    )


def onside_features(
    recv_margin: np.ndarray,
    in_half: np.ndarray,
    second_half: np.ndarray,
    recv_to: np.ndarray,
    kick_to: np.ndarray,
) -> np.ndarray:
    return np.column_stack(
        [
            np.clip(recv_margin, -35, 35),
            in_half,
            np.asarray(second_half, dtype=float),
            np.nan_to_num(recv_to, nan=3.0),
            np.nan_to_num(kick_to, nan=3.0),
        ]
    )


@dataclass
class Behavior:
    try_clf: Any
    onside_clf: Any
    p_recover: float  # kicking team keeps an attempted onside kick
    n_onside: int
    n_recovered: int
    recover_yl: np.ndarray  # kicking team's yardline_100 at its first snap after a recovery
    fail_yl: np.ndarray  # receiving team's yardline_100 after a failed attempt
    meta: dict[str, Any] = field(default_factory=dict)

    def p_two(self, F: np.ndarray) -> np.ndarray:
        return _p1(self.try_clf, F)

    def p_onside(self, F: np.ndarray) -> np.ndarray:
        return _p1(self.onside_clf, F)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> Behavior:
        b = joblib.load(path)
        assert isinstance(b, Behavior)
        return b


def _p1(clf: Any, F: np.ndarray) -> np.ndarray:
    if len(F) == 0:
        return np.zeros(0)
    p = np.asarray(clf.predict_proba(F))
    if p.shape[1] == 1:  # only one class seen in training
        return np.zeros(len(F)) if int(clf.classes_[0]) == 0 else np.ones(len(F))
    return p[:, 1]


@dataclass
class BehaviorData:
    season_try: np.ndarray
    F_try: np.ndarray
    y_try: np.ndarray
    season_ko: np.ndarray
    F_ko: np.ndarray
    y_ko: np.ndarray  # onside attempt
    recovered: np.ndarray  # kicking team kept it (NaN: unknown)
    snap_yl: np.ndarray  # first-snap yardline_100 of the team that got the ball (NaN: unknown)


def build_behavior_data(r: Rows) -> BehaviorData:
    X = r.X_wp
    play = r.play_type.astype(str)
    in_half = np.where(X[:, 1] > 1800.0, X[:, 1] - 1800.0, X[:, 1])
    second = X[:, 1] <= 1800.0
    base = r.valid & (r.period <= 4) & ~np.isnan(X[:, 0])
    tr = base & ((r.kind == "conversion") | ((r.kind == "kick") & (play == "extra_point")))
    ti = np.flatnonzero(tr)
    F_try = try_features(X[ti, 0], X[ti, 1], second[ti], X[ti, 5], X[ti, 6])
    y_try = (r.kind[ti] == "conversion").astype(int)

    ko = (
        base & (r.kind == "kick") & (play == "kickoff") & (in_half <= ONSIDE_WINDOW) & (in_half > 0)
    )
    ki = np.flatnonzero(ko)
    desc = np.array([(d or "").lower() for d in r.description[ki]], dtype=object)
    y_ko = np.array(["onside" in d for d in desc]).astype(int)
    F_ko = onside_features(X[ki, 0], in_half[ki], second[ki], X[ki, 5], X[ki, 6])
    nxt = snap_links(r)[ki]
    has = nxt >= 0
    nn = np.maximum(nxt, 0)
    kept = r.posteam_is_home[nn] != r.posteam_is_home[ki]  # posteam on a kickoff row = receiver
    recovered = np.where(has, kept.astype(float), np.nan)
    scrim = has & (r.kind[nn] == "scrimmage")
    snap_yl = np.where(scrim, X[nn, 4], np.nan)
    return BehaviorData(r.season[ti], F_try, y_try, r.season[ki], F_ko, y_ko, recovered, snap_yl)


def fit_behavior(r: Rows, max_season: int, seed: int = 0) -> Behavior:
    return fit_behavior_data(build_behavior_data(r), max_season, seed)


def fit_behavior_data(d: BehaviorData, max_season: int, seed: int = 0) -> Behavior:
    t = d.season_try <= max_season
    try_clf = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.08,
        max_iter=200,
        l2_regularization=5.0,
        min_samples_leaf=40,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=seed,
    ).fit(d.F_try[t], d.y_try[t])
    k = d.season_ko <= max_season
    onside_clf = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.08,
        max_iter=200,
        l2_regularization=5.0,
        min_samples_leaf=40,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=seed,
    ).fit(d.F_ko[k], d.y_ko[k])
    att = k & (d.y_ko == 1) & ~np.isnan(d.recovered)
    rec = att & (d.recovered == 1.0)
    n_att, n_rec = int(att.sum()), int(rec.sum())
    return Behavior(
        try_clf=try_clf,
        onside_clf=onside_clf,
        p_recover=n_rec / max(n_att, 1),
        n_onside=n_att,
        n_recovered=n_rec,
        recover_yl=d.snap_yl[rec & ~np.isnan(d.snap_yl)],
        fail_yl=d.snap_yl[att & ~rec & ~np.isnan(d.snap_yl)],
        meta={"max_season": max_season, "n_tries": int(t.sum()), "n_kickoffs": int(k.sum())},
    )


def _ll(p: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def evaluate_behavior(b: Behavior, d: BehaviorData, season: int) -> dict[str, Any]:
    """Holdout fit on ``season`` (the model was fit on earlier seasons only)."""
    tr_try, te_try = d.season_try < season, d.season_try == season
    tr_ko, te_ko = d.season_ko < season, d.season_ko == season
    out: dict[str, Any] = {"season": season}
    p = b.p_two(d.F_try[te_try])
    y = d.y_try[te_try]
    prior = d.y_try[tr_try].mean()
    m = d.F_try[te_try, 0]
    out["two_point"] = {
        "n_tries": int(te_try.sum()),
        "rate_observed": float(y.mean()),
        "rate_predicted": float(p.mean()),
        "logloss_model": _ll(p, y),
        "logloss_prior": _ll(np.full(len(y), prior), y),
        "by_scorer_margin_after_td": {
            name: {
                "n": int(sel.sum()),
                "observed": float(y[sel].mean()),
                "predicted": float(p[sel].mean()),
            }
            for name, sel in {
                "down 2 after the TD (a two-pointer ties)": m == -2,
                "down 1 (a two-pointer leads)": m == -1,
                "down 8 (one score either way)": m == -8,
                "up 1 to 2": (m >= 1) & (m <= 2),
                "tied": m == 0,
                "down 9 to 16": (m <= -9) & (m >= -16),
                "all other": ~np.isin(m, (-8, -2, -1, 0, 1, 2)) & ~((m <= -9) & (m >= -16)),
            }.items()
            if sel.sum() >= 15
        },
    }
    p = b.p_onside(d.F_ko[te_ko])
    y = d.y_ko[te_ko]
    prior = d.y_ko[tr_ko].mean()
    rm, ih = d.F_ko[te_ko, 0], d.F_ko[te_ko, 1]
    out["onside"] = {
        "n_kickoffs": int(te_ko.sum()),
        "attempts_observed": int(y.sum()),
        "attempts_predicted": float(p.sum()),
        "logloss_model": _ll(p, y),
        "logloss_prior": _ll(np.full(len(y), prior), y),
        "recovery_rate_fit": b.p_recover,
        "recovery_n": b.n_onside,
        "by_group": {
            name: {
                "n": int(sel.sum()),
                "attempts_observed": int(y[sel].sum()),
                "attempts_predicted": float(p[sel].sum()),
            }
            for name, sel in {
                "kicker trailing 1-8, last 2 min": (rm > 0) & (rm <= 8) & (ih <= 120),
                "kicker trailing 1-8, 2-5 min": (rm > 0) & (rm <= 8) & (ih > 120) & (ih <= 300),
                "kicker trailing 9+, last 5 min": (rm >= 9) & (ih <= 300),
                "kicker leading or tied": rm <= 0,
            }.items()
            if sel.sum() >= 15
        },
    }
    return out
