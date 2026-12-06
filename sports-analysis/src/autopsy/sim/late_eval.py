"""Holdout fit of the late-game behavior model (fit on seasons <= 2022, scored on 2023).

Each of the three boosted models is compared with two baselines that need no learning across
states: the overall prior, and a cell table (the structure the old per-cell pools implied:
down x margin bucket x clock bucket x trailing team's timeouts), fit on the same training seasons
with light smoothing. Subgroup tables compare predicted and observed rates where the late game is
decided: kneels given the kneel arithmetic, timeouts by who trails, clock used by call type.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from autopsy.analytics.rows import Rows
from autopsy.sim.kernel import mode_of, trail_has_timeout
from autopsy.sim.lategame import (
    CLASSES,
    KNEEL,
    N_CLASS,
    LateData,
    LateGameModel,
    build_late_data,
    second_stage_features,
)


def _logloss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-9, 1.0))))


def _cells(d: LateData) -> np.ndarray:
    """Cell id like the old pools: down x clock mode (margin sign x late tempo x trailing team's
    timeout) x yards-to-go bucket."""
    pdiff, in_half = d.F[:, 0], d.F[:, 1]
    secs = np.where(d.F[:, 2] > 0, in_half, in_half + 1800.0)
    trail = trail_has_timeout(pdiff, d.F[:, 3], d.F[:, 4])
    mode = mode_of(pdiff, secs, trail)
    down = d.F[:, 5].astype(int) - 1
    yb = np.searchsorted([1, 3, 6, 10], np.ceil(d.F[:, 6]), side="left")
    return (down * 9 + mode) * 5 + yb + 10_000 * d.F[:, 2].astype(int)


def _cell_probs(
    train: LateData, test: LateData, n_out: int, y_tr: np.ndarray, alpha: float = 2.0
) -> np.ndarray:
    ct, cs = _cells(train), _cells(test)
    prior = np.bincount(y_tr, minlength=n_out) / len(y_tr)
    out = np.tile(prior, (len(cs), 1))
    for c in np.unique(cs):
        sel = np.flatnonzero(ct == c)
        counts = np.bincount(y_tr[sel], minlength=n_out)
        out[cs == c] = (counts + alpha * n_out * prior) / (counts.sum() + alpha * n_out)
    return out


def evaluate_late_model(
    model: LateGameModel, r: Rows, season: int = 2023, seed: int = 0
) -> dict[str, Any]:
    d = build_late_data(r)
    tr = d.season < season
    te = d.season == season
    out: dict[str, Any] = {"season": season, "n_train": int(tr.sum()), "n_test": int(te.sum())}
    dtr = _slice(d, tr)
    dte = _slice(d, te)
    in_half = dte.F[:, 1]

    # ---- 1. call / clock-stop class
    p = np.asarray(model.clf.predict_proba(dte.F))
    prior = np.bincount(dtr.cls, minlength=N_CLASS) / len(dtr.cls)
    p_cell = _cell_probs(dtr, dte, N_CLASS, dtr.cls)
    out["class"] = {
        "logloss_model": _logloss(p, dte.cls),
        "logloss_cell_table": _logloss(p_cell, dte.cls),
        "logloss_prior": _logloss(np.tile(prior, (len(dte.cls), 1)), dte.cls),
        "accuracy_model": float((p.argmax(axis=1) == dte.cls).mean()),
        "by_class": {
            c: {
                "observed": float((dte.cls == i).mean()),
                "predicted": float(p[:, i].mean()),
                "predicted_cell_table": float(p_cell[:, i].mean()),
            }
            for i, c in enumerate(CLASSES)
        },
    }
    groups = _groups(dte)
    out["class"]["by_group"] = {
        g: {
            "n": int(m.sum()),
            **{
                f"{c}_obs_pred": [float((dte.cls[m] == i).mean()), float(p[m, i].mean())]
                for i, c in enumerate(CLASSES)
            },
        }
        for g, m in groups.items()
        if m.sum() >= 50
    }
    # the defensive effect on the clock: how often a play stops it, by who trails and how late
    stop = np.isin(dte.cls, (1, 3, 4))  # run_oob, pass_oob, incomplete
    oob = np.isin(dte.cls, (1, 3))
    inb = np.isin(dte.cls, (0, 1, 2, 3))  # run/pass plays that were not incomplete
    p_stop = p[:, [1, 3, 4]].sum(axis=1)
    p_oob_given_inb = p[:, [1, 3]].sum(axis=1) / np.maximum(p[:, [0, 1, 2, 3]].sum(axis=1), 1e-9)
    out["clock_stopping"] = {
        g: {
            "n": int(m.sum()),
            "stop_share_obs_pred": [float(stop[m].mean()), float(p_stop[m].mean())],
            "oob_share_of_inbounds_plays_obs_pred": [
                float(oob[m & inb].mean()) if (m & inb).any() else float("nan"),
                float(p_oob_given_inb[m & inb].mean()) if (m & inb).any() else float("nan"),
            ],
        }
        for g, m in groups.items()
        if m.sum() >= 50
    }
    # kneels given the rule: P(kneel) by whether the kneel arithmetic ends the half
    kl = dte.F[:, 8]
    lead = dte.F[:, 0] > 0
    kn = {}
    for name, m in (
        ("leader_can_kneel_out", lead & (kl <= 0) & (dte.F[:, 5] <= 3)),
        ("leader_cannot_kneel_out", lead & (kl > 0) & (dte.F[:, 5] <= 3)),
        ("leader_cannot_by_60s_or_more", lead & (kl > 60) & (dte.F[:, 5] <= 3)),
    ):
        if m.sum() >= 30:
            kn[name] = {
                "n": int(m.sum()),
                "observed": float((dte.cls[m] == KNEEL).mean()),
                "predicted": float(p[m, KNEEL].mean()),
            }
    out["kneel_given_rule"] = kn

    # ---- 2. timeouts after the play
    ends = dte.td | dte.turnover
    tm = (dte.to_lab >= 0) & ~ends
    S = second_stage_features(dte.F[tm], dte.cls[tm], dte.yards[tm], dte.first_down[tm], ends[tm])
    pt = np.asarray(model.to_clf.predict_proba(S))
    y = dte.to_lab[tm]
    ytr = dtr.to_lab[(dtr.to_lab >= 0) & ~(dtr.td | dtr.turnover)]
    pri = np.bincount(ytr, minlength=3) / len(ytr)
    sub_tr = _slice(dtr, (dtr.to_lab >= 0) & ~(dtr.td | dtr.turnover))
    sub_te = _slice(dte, tm)
    pcell = _cell_probs(sub_tr, sub_te, 3, ytr)
    out["timeout"] = {
        "logloss_model": _logloss(pt, y),
        "logloss_cell_table": _logloss(pcell, y),
        "logloss_prior": _logloss(np.tile(pri, (len(y), 1)), y),
        "observed_rates": [float((y == k).mean()) for k in range(3)],
        "predicted_rates": [float(pt[:, k].mean()) for k in range(3)],
    }
    g2 = _groups(sub_te)
    out["timeout"]["by_group"] = {
        g: {
            "n": int(m.sum()),
            "offense_obs_pred": [float((y[m] == 1).mean()), float(pt[m, 1].mean())],
            "defense_obs_pred": [float((y[m] == 2).mean()), float(pt[m, 2].mean())],
        }
        for g, m in g2.items()
        if m.sum() >= 50
    }
    kn_m = sub_te.cls == KNEEL
    if kn_m.sum() >= 30:
        out["timeout"]["defense_timeout_after_kneel_obs_pred"] = [
            float((y[kn_m] == 2).mean()),
            float(pt[kn_m, 2].mean()),
        ]

    # ---- 3. clock used (log seconds), then the simulated mean by call type
    em = ~np.isnan(dte.el)
    ends_e = (dte.td | dte.turnover)[em]
    S = second_stage_features(
        dte.F[em], dte.cls[em], dte.yards[em], dte.first_down[em], ends_e, dte.to_lab[em].clip(0)
    )
    mu = np.asarray(model.el_reg.predict(S))
    t = np.log1p(dte.el[em])
    etr = ~np.isnan(dtr.el)
    gtr = dtr.cls[etr] * 2 + (dtr.td | dtr.turnover)[etr]
    gm = {int(k): float(np.log1p(dtr.el[etr][gtr == k]).mean()) for k in np.unique(gtr)}
    base = np.array(
        [gm.get(int(k), float(np.mean(list(gm.values())))) for k in dte.cls[em] * 2 + ends_e]
    )
    out["clock"] = {
        "rmse_log_model": float(np.sqrt(np.mean((mu - t) ** 2))),
        "rmse_log_class_mean": float(np.sqrt(np.mean((base - t) ** 2))),
        "rmse_log_overall_mean": float(np.sqrt(np.mean((np.log1p(dtr.el[etr]).mean() - t) ** 2))),
    }
    # simulated draws from the model's own sampler vs real seconds, by group
    rng = np.random.default_rng(seed)
    sub = _slice(dte, em)
    fd = sub.first_down
    el_s = model.draw_elapsed(
        sub.F, sub.cls, sub.yards, fd, sub.td | sub.turnover, sub.to_lab.clip(0), rng
    )
    g3 = _groups(sub)
    out["clock"]["by_group_mean_secs_obs_sim"] = {
        g: {
            "n": int(m.sum()),
            "observed": float(sub.el[m].mean()),
            "simulated": float(el_s[m].mean()),
        }
        for g, m in g3.items()
        if m.sum() >= 50
    }
    out["clock"]["by_class_mean_secs_obs_sim"] = {
        c: {
            "observed": float(sub.el[sub.cls == i].mean()),
            "simulated": float(el_s[sub.cls == i].mean()),
        }
        for i, c in enumerate(CLASSES)
        if (sub.cls == i).sum() >= 30
    }
    _ = in_half
    return out


def _groups(d: LateData) -> dict[str, np.ndarray]:
    pdiff, ih = d.F[:, 0], d.F[:, 1]
    return {
        "trailing_last_2min": (pdiff < 0) & (ih <= 120),
        "trailing_2_to_5min": (pdiff < 0) & (ih > 120) & (ih <= 300),
        "leading_last_2min": (pdiff > 0) & (ih <= 120),
        "leading_2_to_5min": (pdiff > 0) & (ih > 120) & (ih <= 300),
        "tied_last_5min": (pdiff == 0) & (ih <= 300),
        "last_5min_all": ih <= 300,
        "5_to_10min": (ih > 300),
    }


def _slice(d: LateData, m: np.ndarray) -> LateData:
    return LateData(
        idx=d.idx[m],
        season=d.season[m],
        F=d.F[m],
        cls=d.cls[m],
        yards=d.yards[m],
        turnover=d.turnover[m],
        td=d.td[m],
        posture=d.posture[m],
        first_down=d.first_down[m],
        el=d.el[m],
        to_lab=d.to_lab[m],
    )
