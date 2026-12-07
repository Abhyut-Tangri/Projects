"""T2.2: win-probability model (possession-team perspective).

Pipeline: gradient boosting with monotone constraints -> isotonic calibration -> evaluation.
Splits are by SEASON (never by play: plays in a game are strongly correlated, so random splits
leak and make every metric look better than it is):
  train      2010-2020  fit the booster
  select     2021       pick the number of boosting rounds (log-loss)
  calibrate  2022       fit isotonic regression on the booster's raw probabilities
  test       2023       reported metrics; never used for any choice
Benchmark: nflfastR's plain ``wp`` on the same rows (like-for-like: neither uses the spread).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

from autopsy.analytics.features import FEATURE_NAMES, MONOTONE, MONOTONE_AUG, Dataset, augment

EPS = 1e-6
# Averaging predictions over small score shifts removes jagged steps in the score margin (trees fit
# noise at rare margins such as +1/+2). The width shrinks as time runs out, because late in a game a
# single point really matters. Chosen using 2021 only (see docs/model-card.md).
BLUR_SIGMA0 = 3.0
BLUR_SHIFTS = np.arange(-4, 5)
SPLITS = {
    "train": (2010, 2020),
    "select": (2021, 2021),
    "calibrate": (2022, 2022),
    "test": (2023, 2023),
}


class PlattCalibrator:
    """Two-parameter logistic recalibration on logit(p). Low variance, so it is safe on the
    few hundred correlated games available per season (isotonic overfit; see train_and_evaluate)."""

    def __init__(self) -> None:
        self.lr = LogisticRegression(C=1e6, max_iter=1000)

    def fit(self, p: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        self.lr.fit(_logit(p).reshape(-1, 1), y)
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        return np.asarray(self.lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1])


class Calibrator(Protocol):
    def predict(self, p: np.ndarray) -> np.ndarray: ...


def _make_calibrator(kind: str, p: np.ndarray, y: np.ndarray) -> Calibrator | None:
    if kind == "none":
        return None
    if kind == "platt":
        return PlattCalibrator().fit(p, y)
    if kind == "isotonic":
        return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
    raise ValueError(kind)


def _apply(cal: Calibrator | None, p: np.ndarray) -> np.ndarray:
    return np.clip(p if cal is None else cal.predict(p), EPS, 1 - EPS)


@dataclass
class WPModel:
    booster: HistGradientBoostingClassifier
    calibrator: Calibrator | None
    n_rounds: int
    meta: dict[str, Any]
    blur_sigma0: float = BLUR_SIGMA0

    def _base(self, X: np.ndarray) -> np.ndarray:
        Xa = augment(X)
        if self.booster.n_iter_ == self.n_rounds:  # fitted at exactly the chosen size: fast path
            return np.asarray(self.booster.predict_proba(Xa)[:, 1])
        # otherwise staged prediction lets us use fewer rounds than were fitted (slow)
        for i, p in enumerate(self.booster.staged_predict_proba(Xa), start=1):
            if i == self.n_rounds:
                return np.asarray(p[:, 1])
        return np.asarray(self.booster.predict_proba(Xa)[:, 1])

    def _raw(self, X: np.ndarray) -> np.ndarray:
        if self.blur_sigma0 <= 0:
            return self._base(X)
        sig = np.maximum(self.blur_sigma0 * np.sqrt(np.clip(X[:, 1], 0, 3600) / 3600.0), 1e-3)
        out, wsum = np.zeros(len(X)), np.zeros(len(X))
        for k in BLUR_SHIFTS:
            w = np.exp(-0.5 * (k / sig) ** 2)
            Xk = X.copy()
            Xk[:, 0] = X[:, 0] + k
            out += w * self._base(Xk)
            wsum += w
        return out / wsum

    def predict(self, X: np.ndarray) -> np.ndarray:
        """P(possession team wins), clipped away from 0/1 so logs stay finite."""
        p = self._raw(X)
        if self.calibrator is not None:
            p = self.calibrator.predict(p)
        return np.clip(p, EPS, 1 - EPS)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> WPModel:
        m = joblib.load(path)
        assert isinstance(m, WPModel)
        return m


def _fit_booster(ds: Dataset, max_iter: int) -> HistGradientBoostingClassifier:
    clf = HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.05,
        max_depth=3,
        max_leaf_nodes=8,
        min_samples_leaf=5000,
        l2_regularization=10.0,
        monotonic_cst=list(MONOTONE_AUG),
        early_stopping=False,
        random_state=0,
    )
    return clf.fit(augment(ds.X), ds.y)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def calibration_slope_intercept(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Logistic recalibration of y on logit(p). Perfect calibration: slope 1, intercept 0."""
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def reliability(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict[str, float]]:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    return [
        {
            "bin_lo": float(edges[b]),
            "bin_hi": float(edges[b + 1]),
            "n": int((idx == b).sum()),
            "mean_pred": float(p[idx == b].mean()),
            "frac_won": float(y[idx == b].mean()),
        }
        for b in range(bins)
        if (idx == b).any()
    ]


def metrics(p: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    slope, intercept = calibration_slope_intercept(p, y)
    return {
        "n": len(y),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "cal_slope": slope,
        "cal_intercept": intercept,
    }


def brier_by_time(p: np.ndarray, y: np.ndarray, secs: np.ndarray) -> dict[str, float]:
    out = {}
    for name, lo, hi in (("Q1", 2700, 3601), ("Q2", 1800, 2700), ("Q3", 900, 1800), ("Q4", 0, 900)):
        m = (secs >= lo) & (secs < hi)
        out[name] = float(brier_score_loss(y[m], p[m])) if m.any() else float("nan")
    return out


def paired_game_bootstrap(
    p_a: np.ndarray,
    p_b: np.ndarray,
    y: np.ndarray,
    games: np.ndarray,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """Brier(a) - Brier(b), resampling whole GAMES (plays within a game are correlated, so a
    play-level bootstrap would give intervals that are too narrow). Negative => a is better."""
    d = (p_a - y) ** 2 - (p_b - y) ** 2
    _, inv = np.unique(games, return_inverse=True)
    n_games = inv.max() + 1
    d_g = np.bincount(inv, weights=d, minlength=n_games)
    n_g = np.bincount(inv, minlength=n_games).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_games, size=(n_boot, n_games))
    diffs = d_g[idx].sum(axis=1) / n_g[idx].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "n_games": int(n_games),
        "mean_diff": float(d.mean()),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "frac_boot_a_worse": float((diffs > 0).mean()),
    }


def _by_season(ds: Dataset, lo: int, hi: int) -> Dataset:
    return ds.subset((ds.season >= lo) & (ds.season <= hi))


def train_and_evaluate(
    ds: Dataset, max_rounds: int = 2500, splits: dict[str, tuple[int, int]] | None = None
) -> tuple[WPModel, dict[str, Any]]:
    splits = splits or SPLITS
    tr = _by_season(ds, *splits["train"])
    sel = _by_season(ds, *splits["select"])
    cal = _by_season(ds, *splits["calibrate"])
    te = _by_season(ds, *splits["test"])
    if min(len(tr), len(sel), len(cal), len(te)) == 0:
        raise ValueError("dataset is missing one of the train/select/calibrate/test seasons")

    booster = _fit_booster(tr, max_rounds)
    losses = [
        log_loss(sel.y, np.clip(p[:, 1], EPS, 1 - EPS), labels=[0, 1])
        for p in booster.staged_predict_proba(augment(sel.X))
    ]
    n_rounds = int(np.argmin(losses)) + 1
    # Refit at exactly the selected size (boosting is deterministic and sequential, so this equals
    # the first n_rounds stages) so predictions use the fast path instead of staged replay.
    booster = _fit_booster(tr, n_rounds)

    # Choose the calibration method WITHOUT touching the test season: fit on one of
    # {select, calibrate} seasons, score log-loss on the other, both directions.
    base = WPModel(booster, None, n_rounds, {})
    raw_sel, raw_cal = base.predict(sel.X), base.predict(cal.X)
    cal_scores: dict[str, float] = {}
    for kind in ("none", "platt", "isotonic"):
        a = log_loss(sel.y, _apply(_make_calibrator(kind, raw_cal, cal.y), raw_sel))
        b = log_loss(cal.y, _apply(_make_calibrator(kind, raw_sel, sel.y), raw_cal))
        cal_scores[kind] = float((a + b) / 2)
    kind = min(cal_scores, key=lambda k: cal_scores[k])
    pooled_p, pooled_y = np.concatenate([raw_sel, raw_cal]), np.concatenate([sel.y, cal.y])
    model = WPModel(booster, _make_calibrator(kind, pooled_p, pooled_y), n_rounds, {})

    uncal = WPModel(booster, None, n_rounds, {})
    p_unc, p_cal = uncal.predict(te.X), model.predict(te.X)
    have = ~np.isnan(te.source_wp)
    bench = np.clip(te.source_wp[have], EPS, 1 - EPS)

    result: dict[str, Any] = {
        "splits": splits,
        "features": list(FEATURE_NAMES),
        "monotone": list(MONOTONE),
        "n_rounds": n_rounds,
        "calibration_choice": kind,
        "calibration_cv_log_loss_select_vs_calibrate": cal_scores,
        "n_rows": {
            k: len(v) for k, v in {"train": tr, "select": sel, "calibrate": cal, "test": te}.items()
        },
        "test_uncalibrated": metrics(p_unc, te.y),
        "test_calibrated": metrics(p_cal, te.y),
        "test_calibrated_same_rows_as_benchmark": metrics(p_cal[have], te.y[have]),
        "test_nflfastR_wp_benchmark": metrics(bench, te.y[have]),
        "brier_diff_ours_minus_nflfastR_game_bootstrap": paired_game_bootstrap(
            p_cal[have], bench, te.y[have], te.game_id[have]
        ),
        "brier_by_quarter_ours": brier_by_time(p_cal, te.y, te.X[:, 1]),
        "brier_by_quarter_nflfastR": brier_by_time(bench, te.y[have], te.X[have, 1]),
        "reliability_test_calibrated": reliability(p_cal, te.y),
    }
    h = hashlib.sha256(f"v2{FEATURE_NAMES}{n_rounds}{result['n_rows']}".encode()).hexdigest()[:10]
    result["model_version"] = f"wp-v2-{h}"
    model.meta = {
        "version": result["model_version"],
        "features": list(FEATURE_NAMES),
        "splits": splits,
        "n_rounds": n_rounds,
        "calibration_choice": kind,
        "calibration_cv_log_loss_select_vs_calibrate": cal_scores,
    }
    return model, result
