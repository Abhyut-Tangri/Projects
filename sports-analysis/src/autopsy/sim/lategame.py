"""Shared late-game behavior model: what teams DO in the last minutes of a half.

One pooled model replaces the per-cell late-game pools. Given the state (score margin, clock,
both teams' timeouts, down, distance, field position, which half) it predicts:

* **the call and how the clock reacts**: run / pass kept in bounds, run / pass out of bounds,
  incomplete pass, QB kneel, QB spike (7 classes, a regularized gradient-boosted multinomial). The
  out-of-bounds and incomplete classes are what stop the clock, and the classifier learns the
  defensive effect: a defense protecting a lead keeps plays in the middle of the field, a trailing
  defense does not get to.
* **timeouts**: nobody / offense / defense calls a timeout after the play (also pooled), masked by
  the hard rule that a team needs one left;
* **clock used**: seconds until the next snap (a pooled gradient-boosted regression on log
  seconds, plus resampled residuals by call type). A kneel followed by a defensive timeout burns 3
  seconds, one without burns about 40, because the timeout and class are inputs.

Yards, turnovers and touchdowns for the run/pass classes are resampled from real plays keyed by
(class, trailing or not, down, distance, field zone), coarsening when a cell is thin.

The kneel clock arithmetic (can the leader kneel the half out?) is NOT learned. It lives in
``clockrules`` and enters the model as a feature (``kneel_left``: clock still left after the
leader kneels on every down), so kneel tendencies are learned conditional on the rule.

This module only models BEHAVIOR (what coaches do). The decision evaluators search over options
and compare win probability, so they do not inherit coaches' mistakes from it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from autopsy.analytics.rows import Rows
from autopsy.sim.clockrules import (
    MAX_PLAY_SECS,
    kneel_out,
    spike_allowed,
    timeout_allowed,
)
from autopsy.sim.kernel import N_YTG, N_ZONE, ytg_bin, zone_bin

CLASSES = ("run_in", "run_oob", "pass_in", "pass_oob", "incomplete", "kneel", "spike")
RUN_IN, RUN_OOB, PASS_IN, PASS_OOB, INCOMPLETE, KNEEL, SPIKE = range(7)
N_CLASS = len(CLASSES)
TRAIN_SECS = 600.0  # train on the last ten minutes of each half
KNEEL_END_SECS = 45.0  # a kneel this close to the end of a half with no later snap ended it
APPLY_SECS = 300.0  # the simulator uses the model in the last five minutes of each half
MIN_POOL = 60
MIN_RESID = 40
SCORING_MAX_SECS = 120.0  # a scoring / turnover play's clock includes the kickoff and return
FEATURES = (
    "pdiff",
    "in_half",
    "second_half",
    "pto",
    "dto",
    "down",
    "ytg",
    "yl",
    "kneel_left",
    "inside_two",
)
TO_NAMES = ("none", "offense", "defense")


def late_features(
    pdiff: np.ndarray,
    in_half: np.ndarray,
    second_half: np.ndarray,
    pto: np.ndarray,
    dto: np.ndarray,
    down: np.ndarray,
    ytg: np.ndarray,
    yl: np.ndarray,
) -> np.ndarray:
    """Feature matrix in ``FEATURES`` order. ``kneel_left`` is the hard-coded kneel arithmetic."""
    pto = np.nan_to_num(np.asarray(pto, dtype=float), nan=3.0)
    dto = np.nan_to_num(np.asarray(dto, dtype=float), nan=3.0)
    left = kneel_out(down, in_half, dto).secs_left
    return np.column_stack(
        [
            np.clip(pdiff, -35.0, 35.0),
            in_half,
            np.asarray(second_half, dtype=float),
            pto,
            dto,
            np.clip(down, 1, 4),
            np.clip(ytg, 1, 30),
            yl,
            np.minimum(left, 400.0),
            (in_half <= 120.0).astype(float),
        ]
    )


def second_stage_features(
    F: np.ndarray,
    cls: np.ndarray,
    yards: np.ndarray,
    first_down: np.ndarray,
    ends_poss: np.ndarray,
    to_lab: np.ndarray | None = None,
) -> np.ndarray:
    cols = [F, cls[:, None], np.clip(yards, -10, 30)[:, None]]
    cols += [first_down[:, None].astype(float), ends_poss[:, None].astype(float)]
    if to_lab is not None:
        cols.append(to_lab[:, None].astype(float))
    return np.hstack(cols)


# ------------------------------------------------------------------ data
def snap_links(r: Rows) -> np.ndarray:
    """For every row: the next SNAP row in the same game and half (a scrimmage play, or a punt /
    field-goal snap; -1 if none). Unlike the kernel's link this stops at punts and field goals, so a failed
    third down is not charged for the punt that follows it."""
    n = len(r)
    play = r.play_type.astype(str)
    snap = (
        r.valid
        & ~r.is_no_play
        & ((r.kind == "scrimmage") | ((r.kind == "kick") & np.isin(play, ("punt", "field_goal"))))
    )
    pos = np.flatnonzero(snap)
    gidx = np.zeros(n, dtype="int64")
    for g, (s, e) in enumerate(r.games()):
        gidx[s:e] = g
    half = np.where(r.period <= 2, 0, 1)
    key = gidx * 2 + half
    k = np.searchsorted(pos, np.arange(n), side="right")
    ok = k < len(pos)
    nxt = np.full(n, -1, dtype="int64")
    cand = pos[np.minimum(k, max(len(pos) - 1, 0))] if len(pos) else np.zeros(n, dtype="int64")
    same = ok & (key[cand] == key) if len(pos) else ok
    nxt[same] = cand[same]
    return nxt


def class_labels(r: Rows, idx: np.ndarray) -> np.ndarray:
    desc = np.array([(d or "").lower() for d in r.description[idx]], dtype=object)
    pt = r.play_type[idx].astype(str)
    oob = np.array([("ran ob" in d) or ("pushed ob" in d) or ("out of bounds" in d) for d in desc])
    inc = np.array(["incomplete" in d for d in desc])
    out = np.full(len(idx), RUN_IN, dtype=int)
    out[(pt == "run") & oob] = RUN_OOB
    out[pt == "pass"] = PASS_IN
    out[(pt == "pass") & oob] = PASS_OOB
    out[(pt == "pass") & inc] = INCOMPLETE
    out[pt == "qb_kneel"] = KNEEL
    out[pt == "qb_spike"] = SPIKE
    return out


@dataclass
class LateData:
    idx: np.ndarray
    season: np.ndarray
    F: np.ndarray
    cls: np.ndarray
    yards: np.ndarray
    turnover: np.ndarray
    td: np.ndarray
    posture: np.ndarray  # 0 offense trailing, 1 tied or leading
    first_down: np.ndarray
    el: np.ndarray  # seconds to the next snap, NaN when unknown (end of half)
    to_lab: np.ndarray  # 0 none / 1 offense / 2 defense timeout before the next snap; -1 unknown


def build_late_data(r: Rows) -> LateData:
    X = r.X_wp
    in_half = np.where(X[:, 1] > 1800.0, X[:, 1] - 1800.0, X[:, 1])
    pt = r.play_type.astype(str)
    ok = (
        r.valid
        & (r.kind == "scrimmage")
        & ~r.is_no_play
        & ~r.is_penalty
        & np.isin(pt, ("run", "pass", "qb_kneel", "qb_spike"))
        & ~np.isnan(X[:, 2])
        & ~np.isnan(X[:, 3])
        & ~np.isnan(X[:, 4])
        & (in_half > 0)
        & (in_half <= TRAIN_SECS)
    )
    idx = np.flatnonzero(ok)
    F = late_features(
        X[idx, 0],
        in_half[idx],
        X[idx, 1] <= 1800.0,
        X[idx, 5],
        X[idx, 6],
        X[idx, 2],
        X[idx, 3],
        X[idx, 4],
    )
    cls = class_labels(r, idx)
    nxt = snap_links(r)
    nx = nxt[idx]
    has = nx >= 0
    el = np.where(has, X[idx, 1] - X[np.maximum(nx, 0), 1], np.nan)
    el = np.where((el >= 0) & (el <= 120.0), el, np.nan)
    # timeouts between this snap and the next: whose count dropped?
    same_poss = r.posteam_is_home[idx] == r.posteam_is_home[np.maximum(nx, 0)]
    off_next = np.where(same_poss, X[np.maximum(nx, 0), 5], X[np.maximum(nx, 0), 6])
    def_next = np.where(same_poss, X[np.maximum(nx, 0), 6], X[np.maximum(nx, 0), 5])
    used_off = (X[idx, 5] - off_next) > 0
    used_def = (X[idx, 6] - def_next) > 0
    # Counts are right at every snap in all seasons. (Timeout ROWS are not usable for this: from
    # 2022 they are listed after the snap they precede.) Both teams' counts dropping = glitch.
    to_lab = np.where(used_off & used_def, -1, np.where(used_off, 1, np.where(used_def, 2, 0)))
    to_lab = np.where(has & ~np.isnan(X[idx, 5]) & ~np.isnan(X[idx, 6]), to_lab, -1)
    # A kneel with no later snap in its half and under a kneel's burn left ran the clock out: no
    # timeout followed and the clock used is what was left. Dropping these (next snap unknown) kept
    # only kneels the defense stopped with a timeout, so the models learned that late kneels get
    # timeouts and short clock use, and the simulator played too many kneels.
    ended = (cls == KNEEL) & ~has & (in_half[idx] <= KNEEL_END_SECS)
    el = np.where(ended, in_half[idx], el)
    to_lab = np.where(ended, 0, to_lab)
    turnover = (r.is_int | r.is_fumble_lost)[idx]
    yards = np.where(np.isnan(r.yards_gained[idx]), 0.0, r.yards_gained[idx])
    yards = np.where(np.isin(cls, (KNEEL, SPIKE, INCOMPLETE)), 0.0, yards)
    return LateData(
        idx=idx,
        season=r.season[idx],
        F=F,
        cls=cls,
        yards=np.where(turnover, 0.0, yards),
        turnover=turnover,
        td=r.is_td[idx],
        posture=(X[idx, 0] >= 0).astype(int),
        first_down=(yards >= X[idx, 3]) & ~turnover,
        el=el,
        to_lab=to_lab,
    )


# ------------------------------------------------------------------ model
def predict_unique(fn: Any, X: np.ndarray) -> np.ndarray:
    """``fn(X)`` evaluated once per distinct row (late-game states repeat a lot across trials)."""
    if len(X) < 256:
        return np.asarray(fn(X))
    u, inv = np.unique(X, axis=0, return_inverse=True)
    return np.asarray(fn(u))[inv.reshape(-1)]


def full_proba(model: Any, X: np.ndarray, n_out: int) -> np.ndarray:
    """``predict_proba`` as an (n, n_out) array even if some class never occurred in training."""
    p = predict_unique(model.predict_proba, X)
    if p.shape[1] == n_out:
        return p.copy()
    out = np.zeros((len(p), n_out))
    out[:, np.asarray(model.classes_, dtype=int)] = p
    return out


def _resid_group(
    cls: np.ndarray, ends: np.ndarray, inside2: np.ndarray, to: np.ndarray
) -> np.ndarray:
    return ((cls * 2 + ends.astype(int)) * 2 + inside2.astype(int)) * 3 + to.astype(int)


def _pool_key(
    cls: np.ndarray, posture: np.ndarray, down: np.ndarray, yb: np.ndarray, zb: np.ndarray
) -> np.ndarray:
    d = np.clip(down.astype(int) - 1, 0, 3)
    return (((cls * 2 + posture) * 4 + d) * N_YTG + yb) * N_ZONE + zb


@dataclass
class LateGameModel:
    clf: Any
    to_clf: Any
    el_reg: Any
    # play pools (CSR) for run/pass classes, keyed by _pool_key
    start: np.ndarray
    length: np.ndarray
    pool: np.ndarray
    p_yards: np.ndarray
    p_turnover: np.ndarray
    p_td: np.ndarray
    # residuals of log1p(elapsed) by (class, ends-possession) group
    resid: dict[int, np.ndarray]
    meta: dict[str, Any] = field(default_factory=dict)

    # ---- sampling API used by the simulator
    def class_probs(self, F: np.ndarray, down: np.ndarray, in_half: np.ndarray) -> np.ndarray:
        p = full_proba(self.clf, F, N_CLASS)
        # hard rules: no kneel or spike without a down to spare
        p[:, KNEEL] = np.where(down <= 3, p[:, KNEEL], 0.0)
        p[:, SPIKE] = np.where(spike_allowed(down, in_half), p[:, SPIKE], 0.0)
        return p / p.sum(axis=1, keepdims=True)

    def draw_class(
        self, F: np.ndarray, down: np.ndarray, in_half: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        p = self.class_probs(F, down, in_half)
        u = rng.random(len(p))[:, None]
        return np.minimum((u > np.cumsum(p, axis=1)).sum(axis=1), N_CLASS - 1)

    def draw_play(
        self,
        cls: np.ndarray,
        posture: np.ndarray,
        down: np.ndarray,
        ytg: np.ndarray,
        yl: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(yards, turnover, td) for run/pass classes; zeros for incomplete / kneel / spike."""
        n = len(cls)
        yards, turnover, td = np.zeros(n), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        m = cls <= PASS_OOB
        if m.any():
            k = _pool_key(cls[m], posture[m], down[m], ytg_bin(ytg[m]), zone_bin(yl[m]))
            j = self.start[k] + (rng.random(len(k)) * self.length[k]).astype(int)
            i = self.pool[j]
            yards[m], turnover[m], td[m] = self.p_yards[i], self.p_turnover[i], self.p_td[i]
        return yards, turnover, td

    def draw_timeout(
        self,
        F: np.ndarray,
        cls: np.ndarray,
        yards: np.ndarray,
        first_down: np.ndarray,
        ends_poss: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """0 none / 1 offense / 2 defense timeout after the play. Zero when the team has none
        left (hard rule) and when the play scored or turned the ball over."""
        S = second_stage_features(F, cls, yards, first_down, ends_poss)
        p = full_proba(self.to_clf, S, 3)
        p[:, 1] = np.where(timeout_allowed(F[:, 3]) & ~ends_poss, p[:, 1], 0.0)
        p[:, 2] = np.where(timeout_allowed(F[:, 4]) & ~ends_poss, p[:, 2], 0.0)
        p[:, 0] = np.clip(1.0 - p[:, 1] - p[:, 2], 0.0, 1.0)
        p = p / p.sum(axis=1, keepdims=True)
        u = rng.random(len(p))[:, None]
        return np.minimum((u > np.cumsum(p, axis=1)).sum(axis=1), 2)

    def draw_elapsed(
        self,
        F: np.ndarray,
        cls: np.ndarray,
        yards: np.ndarray,
        first_down: np.ndarray,
        ends_poss: np.ndarray,
        to_lab: np.ndarray,
        rng: np.random.Generator,
    ) -> np.ndarray:
        S = second_stage_features(F, cls, yards, first_down, ends_poss, to_lab)
        mu = predict_unique(self.el_reg.predict, S)
        g = _resid_group(cls, ends_poss, F[:, 9], to_lab)
        g2 = 10_000 + cls * 2 + ends_poss.astype(int)
        r = np.empty(len(mu))
        for k in np.unique(g):
            sel = g == k
            pool = self.resid.get(int(k))
            if pool is None or len(pool) < MIN_RESID:  # thin group: this call type, any clock
                pool = self.resid.get(int(g2[sel][0]))
            if pool is None or len(pool) < MIN_RESID:
                pool = self.resid[-1]
            r[sel] = rng.choice(pool, size=int(sel.sum()))
        el = np.rint(np.expm1(mu + r))  # the game clock runs in whole seconds
        return np.clip(el, 0.0, np.where(ends_poss, SCORING_MAX_SECS, MAX_PLAY_SECS))

    def runoff_draws(
        self,
        F: np.ndarray,
        cls: int,
        yards: float,
        first_down: bool,
        ends_poss: bool,
        caller: int,
        n: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """Game-clock seconds a timeout (``caller`` 1 offense / 2 defense) saves after this play:
        clock used until the next snap without a timeout minus clock used with one, from the
        learned clock model with the same residual draw. One state ``F`` (1, n_features)."""
        c = np.array([cls])
        y = np.array([yards])
        fd = np.array([first_down])
        en = np.array([ends_poss])
        mu0 = float(self.el_reg.predict(second_stage_features(F, c, y, fd, en, np.array([0])))[0])
        mu1 = float(
            self.el_reg.predict(second_stage_features(F, c, y, fd, en, np.array([caller])))[0]
        )
        key = int(_resid_group(c, en, F[:, 9], np.array([0]))[0])
        pool = self.resid.get(key)
        if pool is None or len(pool) < MIN_RESID:
            pool = self.resid.get(10_000 + cls * 2 + int(ends_poss), self.resid[-1])
        res = rng.choice(pool, size=n)
        return np.clip(np.rint(np.expm1(mu0 + res) - np.expm1(mu1 + res)), 0.0, MAX_PLAY_SECS)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> LateGameModel:
        m = joblib.load(path)
        assert isinstance(m, LateGameModel)
        return m


def _build_pools(
    d: LateData, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CSR pools of (yards, turnover, td) for the four run/pass-in-play classes."""
    use = mask & (d.cls <= PASS_OOB)
    cls, post = d.cls[use], d.posture[use]
    down, ytg, yl = d.F[use, 5], d.F[use, 6], d.F[use, 7]
    yb, zb = ytg_bin(ytg), zone_bin(yl)
    dn = np.clip(down.astype(int) - 1, 0, 3)
    key = _pool_key(cls, post, down, yb, zb)
    n_key = 4 * 2 * 4 * N_YTG * N_ZONE
    start = np.zeros(n_key, dtype="int64")
    length = np.zeros(n_key, dtype="int64")
    chunks: list[np.ndarray] = []
    pos = 0
    for k in range(n_key):
        m = np.flatnonzero(key == k)
        if len(m) < MIN_POOL:
            rest, _ = divmod(k, N_ZONE)
            rest2, yk = divmod(rest, N_YTG)
            rest3, dk = divmod(rest2, 4)
            ck, pk = divmod(rest3, 2)
            m = np.flatnonzero((cls == ck) & (post == pk) & (dn == dk) & (yb == yk))
            if len(m) < MIN_POOL:
                m = np.flatnonzero((cls == ck) & (post == pk) & (dn == dk))
            if len(m) < MIN_POOL:
                m = np.flatnonzero((cls == ck) & (post == pk))
            if len(m) < MIN_POOL:
                m = np.flatnonzero(cls == ck)
            if len(m) == 0:  # this call type never occurred in the sample (tiny bootstrap)
                m = np.arange(len(cls))
        start[k], length[k] = pos, len(m)
        chunks.append(m)
        pos += len(m)
    pool = np.concatenate(chunks)
    return start, length, pool, d.yards[use], d.turnover[use], d.td[use]


def _residuals(d: LateData, mask: np.ndarray, reg: Any) -> dict[int, np.ndarray]:
    use = mask & ~np.isnan(d.el)
    ends = (d.td | d.turnover)[use]
    S = second_stage_features(
        d.F[use], d.cls[use], d.yards[use], d.first_down[use], ends, d.to_lab[use].clip(0)
    )
    res = np.log1p(d.el[use]) - reg.predict(S)
    g = _resid_group(d.cls[use], ends, d.F[use, 9], d.to_lab[use].clip(0))
    out = {int(k): res[g == k] for k in np.unique(g)}
    g2 = 10_000 + d.cls[use] * 2 + ends.astype(int)
    out.update({int(k): res[g2 == k] for k in np.unique(g2)})
    out[-1] = res
    return out


def fit_late(r: Rows, max_season: int = 2022, seed: int = 0) -> LateGameModel:
    return fit_late_data(build_late_data(r), max_season, seed)


def fit_late_data(d: LateData, max_season: int = 2022, seed: int = 0) -> LateGameModel:
    tr = d.season <= max_season
    # ---- call / clock-stop classes
    clf = HistGradientBoostingClassifier(
        max_depth=4,
        learning_rate=0.2,
        max_iter=70,
        l2_regularization=2.0,
        min_samples_leaf=80,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=25,
        random_state=seed,
    ).fit(d.F[tr], d.cls[tr])
    ends = d.td | d.turnover
    # ---- timeouts after the play (plays that kept the ball and did not score)
    tmask = tr & (d.to_lab >= 0) & ~ends
    to_clf = HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.15,
        max_iter=100,
        l2_regularization=2.0,
        min_samples_leaf=80,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=25,
        random_state=seed,
    ).fit(
        second_stage_features(
            d.F[tmask], d.cls[tmask], d.yards[tmask], d.first_down[tmask], ends[tmask]
        ),
        d.to_lab[tmask],
    )
    # ---- clock used until the next snap
    emask = tr & ~np.isnan(d.el)
    el_reg = HistGradientBoostingRegressor(
        max_depth=4,
        learning_rate=0.15,
        max_iter=120,
        l2_regularization=2.0,
        min_samples_leaf=80,
        early_stopping=True,
        validation_fraction=0.12,
        n_iter_no_change=25,
        random_state=seed,
    ).fit(
        second_stage_features(
            d.F[emask],
            d.cls[emask],
            d.yards[emask],
            d.first_down[emask],
            ends[emask],
            d.to_lab[emask].clip(0),
        ),
        np.log1p(d.el[emask]),
    )
    start, length, pool, py, pt_, ptd = _build_pools(d, tr)
    return LateGameModel(
        clf=clf,
        to_clf=to_clf,
        el_reg=el_reg,
        start=start,
        length=length,
        pool=pool,
        p_yards=py,
        p_turnover=pt_,
        p_td=ptd,
        resid=_residuals(d, tr, el_reg),
        meta={
            "max_season": max_season,
            "n_plays": int(tr.sum()),
            "n_iter": [int(clf.n_iter_), int(to_clf.n_iter_), int(el_reg.n_iter_)],
            "features": list(FEATURES),
            "classes": list(CLASSES),
        },
    )


def refit_pools(model: LateGameModel, r: Rows, max_season: int) -> LateGameModel:
    """Bootstrap helper: re-estimate the play pools and clock residuals on (resampled) rows with
    the three boosted models held fixed. A draw therefore carries uncertainty about yardage and
    clock-use noise but NOT about the call/timeout/clock-mean models themselves."""
    from dataclasses import replace

    d = build_late_data(r)
    tr = d.season <= max_season
    start, length, pool, py, pt_, ptd = _build_pools(d, tr)
    return replace(
        model,
        start=start,
        length=length,
        pool=pool,
        p_yards=py,
        p_turnover=pt_,
        p_td=ptd,
        resid=_residuals(d, tr, model.el_reg),
    )
