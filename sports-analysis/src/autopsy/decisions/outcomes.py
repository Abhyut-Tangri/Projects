"""Outcome models for decision analysis, fitted from history (seasons <= max_season).

Probabilities that need conditioning (conversion, field-goal success) are logistic regressions
whose coefficient uncertainty is kept (Laplace approximation: beta ~ N(beta_hat, inverse Fisher
information)) so downstream results carry an interval. Everything else (yards gained, punt and
kickoff field position, elapsed time) is the EMPIRICAL distribution of comparable historical
plays, resampled; that handles penalties, returns and odd outcomes without modeling each one.

Known bias (documented, not fixed): teams only go for it when it looks favorable, so 4th-down
attempts over-represent easy situations. We pool 3rd- and 4th-down plays with a 4th-down
indicator to borrow strength from the much larger 3rd-down sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from autopsy.analytics.ep_model import points_scored
from autopsy.analytics.rows import Rows

LATE_SECS = 600


def ytg_bucket(ytg: float) -> int:
    return int(ytg) if ytg <= 5 else (6 if ytg <= 7 else 7 if ytg <= 10 else 8)


def lead_class(diff: float) -> str:
    return "behind" if diff < 0 else ("tied" if diff == 0 else "ahead")


def conv_features(ytg: np.ndarray, yl: np.ndarray, is4th: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(len(ytg)), np.log(ytg), yl / 100.0, is4th.astype(float)])


def conv_cell(ytg: float, yl: float) -> tuple[int, int]:
    """(yards-to-go capped at 10, field zone) cell used for conversion shrinkage."""
    y = min(max(int(np.ceil(ytg)), 1), 10)
    return y, (0 if yl <= 40 else 1 if yl <= 60 else 2)


def fg_features(dist: np.ndarray) -> np.ndarray:
    z = (dist - 40.0) / 10.0
    return np.column_stack([np.ones(len(dist)), z, z**2])


@dataclass
class LogisticPosterior:
    beta: np.ndarray
    cov: np.ndarray
    n: int

    def p(self, X: np.ndarray, beta: np.ndarray | None = None) -> np.ndarray:
        b = self.beta if beta is None else beta
        return np.asarray(1.0 / (1.0 + np.exp(-(X @ b.T))))

    def draw(self, k: int, rng: np.random.Generator) -> np.ndarray:
        return rng.multivariate_normal(self.beta, self.cov, size=k)


def fit_logistic(X: np.ndarray, y: np.ndarray) -> LogisticPosterior:
    lr = LogisticRegression(C=1e6, fit_intercept=False, max_iter=5000).fit(X, y)
    beta = lr.coef_[0]
    p = 1.0 / (1.0 + np.exp(-(X @ beta)))
    info = X.T @ (X * (p * (1 - p))[:, None])
    return LogisticPosterior(beta, np.linalg.inv(info + 1e-9 * np.eye(X.shape[1])), len(y))


@dataclass
class OutcomeModels:
    conv: LogisticPosterior
    fg: LogisticPosterior
    p_xp: float
    n_xp: int
    p_two: float
    n_two: int
    succ_yards: dict[int, np.ndarray]
    fail_yards: dict[int, np.ndarray]
    punt_start: np.ndarray  # yardline_100 where the punt was taken
    punt_opp_yl: np.ndarray  # receiving team's first scrimmage yardline_100
    kick_opp_yl: np.ndarray  # receiving team's first scrimmage yardline_100 after kickoffs
    elapsed: dict[tuple[Any, ...], float]
    cell_n4: dict[tuple[int, int], int]  # historical 4th-down attempts per (ytg, zone) cell
    cell_p3: dict[tuple[int, int], float]  # 3rd-down conversion rate per cell (unselected prior)
    meta: dict[str, Any] = field(default_factory=dict)

    def elapsed_secs(self, kind: str, diff: float, gsr: float) -> float:
        lead, late = lead_class(diff), gsr <= LATE_SECS
        for key in ((kind, lead, late), (kind, lead), (kind,)):
            if key in self.elapsed:
                return self.elapsed[key]
        return 30.0

    def conv_prob(
        self, ytg: float, yl: float, beta: np.ndarray | None = None, shrink_k: float = 0.0
    ) -> np.ndarray:
        """4th-down conversion probability for each coefficient draw in ``beta`` (or the point
        estimate), shrunk toward the league-wide 3rd-down rate of the same cell with weight
        n_cell : shrink_k (Beta-binomial posterior mean). shrink_k = 0 disables shrinkage."""
        xc = conv_features(np.array([ytg]), np.array([yl]), np.array([True]))
        p = self.conv.p(xc, beta)[0] if beta is not None else self.conv.p(xc)[0]
        if shrink_k <= 0 or not self.cell_p3:  # nothing to shrink toward
            return np.asarray(p)
        cell = conv_cell(ytg, yl)
        n = self.cell_n4.get(cell, 0)
        prior = self.cell_p3.get(cell, float(np.mean(list(self.cell_p3.values()))))
        return np.asarray((n * p + shrink_k * prior) / (n + shrink_k))

    def punt_samples(self, yl: float, min_n: int = 100) -> np.ndarray:
        """Opponent starting yardline_100 for historical punts taken from near ``yl``."""
        for w in (5, 10, 20, 40):
            m = np.abs(self.punt_start - yl) <= w
            if m.sum() >= min_n:
                return self.punt_opp_yl[m]
        return self.punt_opp_yl

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> OutcomeModels:
        m = joblib.load(path)
        assert isinstance(m, OutcomeModels)
        return m


def _per_game_links(r: Rows) -> tuple[np.ndarray, np.ndarray]:
    """For each row: points scored by the possession team on it, and the index of the next
    scrimmage row in the same half (-1 if none)."""
    n = len(r)
    pts = np.zeros(n)
    nxt = np.full(n, -1, dtype="int64")
    half = np.where(r.period <= 2, 1, np.where(r.period <= 4, 2, 3))
    scrim = (r.kind == "scrimmage") & r.valid
    for s, e in r.games():
        dh, da = points_scored(r, s, e)
        sg = np.where(r.posteam_is_home[s:e] == 1, 1.0, -1.0)
        pts[s:e] = np.nan_to_num(sg * (dh - da))
        nxt_i = -1
        for k in range(e - s - 1, -1, -1):
            i = s + k
            if nxt_i != -1 and half[nxt_i] == half[i]:
                nxt[i] = nxt_i
            if scrim[i]:
                nxt_i = i
    return pts, nxt


def fit_outcomes(r: Rows, max_season: int = 2022) -> OutcomeModels:
    pts, nxt = _per_game_links(r)
    X = r.X_wp  # score_diff, gsr, down, ytg, yl, pto, dto, rec2h
    train = r.season <= max_season
    ok = r.valid & train & ~r.is_no_play & ~r.is_penalty

    # ---- go-for-it on 3rd/4th down (run/pass). Success = gain >= yards-to-go without a turnover
    scrim = ok & (r.kind == "scrimmage") & np.isin(r.play_type, ("run", "pass"))
    d34 = scrim & np.isin(X[:, 2], (3.0, 4.0)) & ~np.isnan(r.yards_gained)
    turnover = r.is_int | r.is_fumble_lost
    success = ~turnover & (r.is_td | (r.yards_gained >= X[:, 3]))
    # a touchdown scored on a turnover return is not the offense converting
    cf = conv_features(X[d34, 3], X[d34, 4], X[d34, 2] == 4.0)
    conv = fit_logistic(cf, success[d34].astype(float))
    succ_yards: dict[int, np.ndarray] = {}
    fail_yards: dict[int, np.ndarray] = {}
    d4 = d34 & (X[:, 2] == 4.0)
    ytg = np.nan_to_num(X[:, 3], nan=0.0)
    bucket = np.where(ytg <= 5, ytg, np.where(ytg <= 7, 6, np.where(ytg <= 10, 7, 8))).astype(int)
    for b in range(1, 9):
        inb = bucket == b
        sy = r.yards_gained[d34 & inb & success]
        fy = r.yards_gained[d34 & inb & ~success]
        succ_yards[b], fail_yards[b] = sy, fy
    # ---- shrinkage prior: 3rd-down conversion rate per (ytg, zone) cell (not selected: every team
    # must run 3rd down), and the number of 4th-down attempts per cell
    cell_n4: dict[tuple[int, int], int] = {}
    s3: dict[tuple[int, int], list[float]] = {}
    for i in np.flatnonzero(d34):
        c = conv_cell(float(X[i, 3]), float(X[i, 4]))
        if X[i, 2] == 4.0:
            cell_n4[c] = cell_n4.get(c, 0) + 1
        else:
            s3.setdefault(c, []).append(float(success[i]))
    cell_p3 = {c: float(np.mean(v)) for c, v in s3.items() if len(v) >= 100}
    # ---- field goals (distance = yardline + 17); made = kicking team gains 3 on the play
    fgm = ok & (r.play_type == "field_goal") & (r.season >= 2014)
    dist = X[fgm, 4] + 17.0
    fg = fit_logistic(fg_features(dist), (pts[fgm] == 3).astype(float))
    # ---- extra points / two-point tries
    xp = ok & (r.play_type == "extra_point") & (r.season >= 2015)
    two = ok & (r.kind == "conversion")
    # ---- punts: receiving team's first scrimmage position
    pu = ok & (r.play_type == "punt") & (nxt >= 0)
    ps, po = [], []
    for i in np.flatnonzero(pu):
        j = nxt[i]
        if r.posteam_is_home[j] != r.posteam_is_home[i] and not np.isnan(X[j, 4]):
            ps.append(X[i, 4])
            po.append(X[j, 4])
    # ---- kickoffs (touchback-to-25 era)
    ko = ok & (r.play_type == "kickoff") & (r.season >= 2018) & (nxt >= 0)
    ko_yl = np.array(
        [
            X[nxt[i], 4]
            for i in np.flatnonzero(ko)
            if r.posteam_is_home[nxt[i]] == r.posteam_is_home[i] and not np.isnan(X[nxt[i], 4])
        ]
    )
    # ---- elapsed seconds from decision play to next scrimmage start, by outcome kind
    buckets: dict[tuple[Any, ...], list[float]] = {}
    fgmake = pts == 3
    for i in np.flatnonzero(ok & (nxt >= 0) & ~np.isnan(X[:, 1])):
        kind: str | None = None
        if d34[i] and X[i, 2] == 4.0:
            kind = (
                "go_td" if (success[i] and r.is_td[i]) else "go_conv" if success[i] else "go_fail"
            )
        elif r.play_type[i] == "punt":
            kind = "punt"
        elif r.play_type[i] == "field_goal":
            kind = "fg_made" if fgmake[i] else "fg_miss"
        if kind is None:
            continue
        el = X[i, 1] - X[nxt[i], 1]
        if not (0 <= el <= 200):
            continue
        lead, late = lead_class(X[i, 0]), bool(X[i, 1] <= LATE_SECS)
        for key in ((kind, lead, late), (kind, lead), (kind,)):
            buckets.setdefault(key, []).append(el)
    elapsed = {k: float(np.median(v)) for k, v in buckets.items() if len(v) >= 30}

    return OutcomeModels(
        conv=conv,
        fg=fg,
        p_xp=float((pts[xp] == 1).mean()),
        n_xp=int(xp.sum()),
        p_two=float((pts[two] == 2).mean()),
        n_two=int(two.sum()),
        succ_yards=succ_yards,
        fail_yards=fail_yards,
        punt_start=np.array(ps),
        punt_opp_yl=np.array(po),
        kick_opp_yl=ko_yl,
        elapsed=elapsed,
        cell_n4=cell_n4,
        cell_p3=cell_p3,
        meta={
            "max_season": max_season,
            "n_conv": conv.n,
            "n_fg": fg.n,
            "n_punt": len(ps),
            "n_kick": len(ko_yl),
            "n_fourth_attempts": int(d4.sum()),
        },
    )
