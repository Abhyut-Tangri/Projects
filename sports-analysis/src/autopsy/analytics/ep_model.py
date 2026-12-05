"""T2.3: expected points (EP), nflfastR-style "next score in the half".

For each play we find the next scoring event in the same half and who scored it, giving 7
classes relative to the possession team (touchdown / field goal / safety for either side, or no
score before the half ends). EP = sum(class probability x class points), with a touchdown valued
at 7. Plays that are extra points / two-point tries are not modeled; they use the empirical
points those plays produce (``pat_ep``).

Splits are by season, same as the win-probability model (see wp_model.py).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

from autopsy.analytics.rows import EP_FEATURE_NAMES, Rows

# class index -> signed points for the possession team
CLASS_POINTS = np.array([7.0, 3.0, 2.0, 0.0, -2.0, -3.0, -7.0])
CLASS_NAMES = ("off_td", "off_fg", "off_safety", "no_score", "def_safety", "def_fg", "def_td")
NO_SCORE = 3


def points_scored(r: Rows, s: int, e: int) -> tuple[np.ndarray, np.ndarray]:
    """Points scored by (home, away) ON each row of a game slice: next row's score minus own.
    The last row uses the final score when known (otherwise it is treated as no score)."""
    hs, as_ = r.home_score[s:e], r.away_score[s:e]
    last_h = r.final_home[s] if r.is_final[s] else hs[-1]
    last_a = r.final_away[s] if r.is_final[s] else as_[-1]
    dh = np.nan_to_num(np.append(hs[1:], last_h) - hs, nan=0.0)
    da = np.nan_to_num(np.append(as_[1:], last_a) - as_, nan=0.0)
    return dh, da


def is_pat_row(r: Rows) -> np.ndarray:
    """Extra points and two-point tries: not modeled, valued by their empirical points."""
    return np.asarray((r.play_type == "extra_point") | (r.kind == "conversion"))


def next_score_labels(r: Rows) -> np.ndarray:
    """Class per row (-1 where not modeled): the next scoring event in the same half, counting
    the row's own play, from the possession team's view. Overtime rows are skipped."""
    y = np.full(len(r), -1, dtype="int64")
    pat = is_pat_row(r)
    for s, e in r.games():
        dh, da = points_scored(r, s, e)
        half = np.where(r.period[s:e] <= 2, 1, np.where(r.period[s:e] <= 4, 2, 3))
        pending: tuple[bool, int] | None = None  # (home scored?, 7/3/2 points)
        for k in range(e - s - 1, -1, -1):
            i = s + k
            if k < e - s - 1 and half[k] != half[k + 1]:
                pending = None
            if not pat[i] and half[k] != 3 and (dh[k] >= 2 or da[k] >= 2):
                m = max(dh[k], da[k])
                pending = (bool(dh[k] > da[k]), 7 if m >= 6 else (3 if m == 3 else 2))
            if not r.valid[i] or pat[i] or half[k] == 3:
                continue
            if pending is None:
                y[i] = NO_SCORE
                continue
            home_scored, mag = pending
            base = {7: 0, 3: 1, 2: 2}[mag]
            y[i] = base if home_scored == (r.posteam_is_home[i] == 1) else 6 - base
    return y


def pat_expected_points(r: Rows) -> tuple[float, float]:
    """Empirical points (possession team's view) on extra-point rows and two-point-try rows."""
    out: dict[str, list[float]] = {"pat": [], "conv": []}
    for s, e in r.games():
        dh, da = points_scored(r, s, e)
        for k in range(e - s):
            i = s + k
            if r.posteam_is_home[i] != r.posteam_is_home[i] or not r.valid[i]:
                continue
            sg = 1.0 if r.posteam_is_home[i] == 1 else -1.0
            if r.play_type[i] == "extra_point":
                out["pat"].append(sg * (dh[k] - da[k]))
            elif r.kind[i] == "conversion":
                out["conv"].append(sg * (dh[k] - da[k]))
    return float(np.mean(out["pat"])), float(np.mean(out["conv"]))


@dataclass
class EPModel:
    booster: HistGradientBoostingClassifier
    n_rounds: int
    pat_ep: float
    conv_ep: float
    meta: dict[str, Any] = field(default_factory=dict)

    def class_probs(self, X: np.ndarray) -> np.ndarray:
        if self.booster.n_iter_ == self.n_rounds:
            return np.asarray(self.booster.predict_proba(X))
        for i, p in enumerate(self.booster.staged_predict_proba(X), start=1):
            if i == self.n_rounds:
                return np.asarray(p)
        return np.asarray(self.booster.predict_proba(X))

    def ep(self, X: np.ndarray) -> np.ndarray:
        """Expected next-score points for the possession team (before the play)."""
        probs = self.class_probs(X)
        full = np.zeros((len(X), 7))
        full[:, self.booster.classes_] = probs
        return full @ CLASS_POINTS

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> EPModel:
        m = joblib.load(path)
        assert isinstance(m, EPModel)
        return m


SPLITS = {"train": (2010, 2020), "select": (2021, 2021), "test": (2023, 2023)}


def train_and_evaluate_ep(r: Rows, max_rounds: int = 250) -> tuple[EPModel, dict[str, Any]]:
    y = next_score_labels(r)
    ok = y >= 0

    def part(lo: int, hi: int) -> np.ndarray:
        return ok & (r.season >= lo) & (r.season <= hi)

    tr, sel, te = (part(*SPLITS[k]) for k in ("train", "select", "test"))
    clf = HistGradientBoostingClassifier(
        max_iter=max_rounds,
        learning_rate=0.1,
        max_leaf_nodes=31,
        min_samples_leaf=200,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    ).fit(r.X_ep[tr], y[tr])
    labels = list(range(7))
    losses = [log_loss(y[sel], p, labels=labels) for p in clf.staged_predict_proba(r.X_ep[sel])]
    n_rounds = int(np.argmin(losses)) + 1
    clf = HistGradientBoostingClassifier(
        max_iter=n_rounds,
        learning_rate=0.1,
        max_leaf_nodes=31,
        min_samples_leaf=200,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=0,
    ).fit(r.X_ep[tr], y[tr])  # refit at the selected size (deterministic) for fast prediction
    pat_ep, conv_ep = pat_expected_points(_train_slice(r, tr))
    model = EPModel(clf, n_rounds, pat_ep, conv_ep)

    probs = np.zeros((te.sum(), 7))
    probs[:, clf.classes_] = model.class_probs(r.X_ep[te])
    ep_hat = probs @ CLASS_POINTS
    realized = CLASS_POINTS[y[te]]
    prior = np.bincount(y[tr], minlength=7) / tr.sum()
    result = {
        "splits": SPLITS,
        "features": list(EP_FEATURE_NAMES),
        "n_rounds": n_rounds,
        "n_rows": {"train": int(tr.sum()), "select": int(sel.sum()), "test": int(te.sum())},
        "test_multiclass_log_loss": float(log_loss(y[te], np.clip(probs, 1e-9, 1), labels=labels)),
        "test_baseline_log_loss_class_priors": float(
            log_loss(y[te], np.tile(prior, (te.sum(), 1)), labels=labels)
        ),
        "test_rmse_ep_vs_realized_next_score": float(np.sqrt(np.mean((ep_hat - realized) ** 2))),
        "test_rmse_constant_mean_baseline": float(
            np.sqrt(np.mean((realized.mean() - realized) ** 2))
        ),
        "test_mean_bias_points": float(np.mean(ep_hat - realized)),
        "pat_ep": pat_ep,
        "conv_ep": conv_ep,
        "class_names": list(CLASS_NAMES),
        "class_share_test": [float((y[te] == c).mean()) for c in labels],
    }
    model.meta = {"features": list(EP_FEATURE_NAMES), "splits": SPLITS}
    return model, result


def _train_slice(r: Rows, mask: np.ndarray) -> Rows:
    """Rows restricted to whole games whose rows are in ``mask`` (for pat_expected_points)."""
    keep = [(s, e) for s, e in r.games() if mask[s:e].any()]
    idx = np.concatenate([np.arange(s, e) for s, e in keep])
    starts = np.cumsum([0] + [e - s for s, e in keep[:-1]])
    ends = starts + np.array([e - s for s, e in keep])
    fields = {
        k: (v[idx] if isinstance(v, np.ndarray) and len(v) == len(r) else v)
        for k, v in r.__dict__.items()
    }
    fields.update(starts=starts, ends=ends)
    return Rows(**fields)
