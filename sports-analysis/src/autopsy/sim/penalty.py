"""Accepted penalties that nullify a snap (about 9 per game), as a pre-snap event in the simulator.

The kernel and late-game pools only contain plays that counted, so before this model the
simulator never moved the ball back or forward for a penalty and never awarded an automatic first
down. The CLOCK is not modeled here: a nullified snap's time is already inside the elapsed time of
the play before it (the pools measure snap-to-next-counted-snap), so adding it again would double
count it.

Each penalty row (kind ``penalty_only``, a no-play) is paired with the next counted snap in the same
half; the change in field position and whether the down reset to 1 are the observed effect. The
chance of a penalty before a snap is estimated per (down, yards-to-go bucket, zone) as penalty rows
per counted snap, shrunk toward the (down, yards-to-go) rate. Effects are resampled from the same
cell, with fallbacks to coarser cells.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from autopsy.analytics.rows import Rows
from autopsy.sim.kernel import N_DOWN, N_YTG, N_ZONE, ytg_bin, zone_bin
from autopsy.sim.lategame import snap_links

MIN_EFFECT_POOL = 30
SHRINK = 100.0


def _cell(down: np.ndarray, ytg: np.ndarray, yl: np.ndarray) -> np.ndarray:
    d = np.clip(down.astype(int) - 1, 0, N_DOWN - 1)
    return (d * N_YTG + ytg_bin(ytg)) * N_ZONE + zone_bin(yl)


@dataclass
class PenaltyModel:
    rate: np.ndarray  # (N_DOWN * N_YTG * N_ZONE,) P(a penalty nullifies the next snap)
    dy: np.ndarray  # yards gained by the offense (negative = pushed back), per observed penalty
    first: np.ndarray  # True when the penalty awarded a first down
    cell_idx: dict[int, np.ndarray]  # cell -> indices into dy / first (coarsened when thin)

    def probability(self, down: np.ndarray, ytg: np.ndarray, yl: np.ndarray) -> np.ndarray:
        return self.rate[_cell(down, ytg, yl)]

    def draw(
        self, down: np.ndarray, ytg: np.ndarray, yl: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        c = _cell(down, ytg, yl)
        j = np.empty(len(c), dtype="int64")
        for k in np.unique(c):
            sel = c == k
            j[sel] = rng.choice(self.cell_idx[int(k)], size=int(sel.sum()))
        return self.dy[j], self.first[j]


def apply_penalty(
    pm: PenaltyModel,
    m: np.ndarray,
    down: np.ndarray,
    ytg: np.ndarray,
    yl: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Maybe apply a penalty before the snap, in place, for trials in mask ``m``. Returns the mask
    of trials where one was applied."""
    idx = np.flatnonzero(m)
    hit = rng.random(len(idx)) < pm.probability(down[idx], ytg[idx], yl[idx])
    h = idx[hit]
    if len(h) == 0:
        return np.zeros(len(m), dtype=bool)
    dy, first = pm.draw(down[h], ytg[h], yl[h], rng)
    # half the distance to the goal line / to one's own goal line is the most a penalty moves it
    dy = np.where(
        dy > 0, np.minimum(dy, np.floor(yl[h] / 2.0)), np.maximum(dy, -(99.0 - yl[h]) / 2.0)
    )
    new_yl = np.clip(yl[h] - dy, 1.0, 99.0)
    new_ytg = ytg[h] - dy
    first = first | (new_ytg <= 0)
    down[h] = np.where(first, 1.0, down[h])
    ytg[h] = np.minimum(np.where(first, 10.0, new_ytg), new_yl)
    yl[h] = new_yl
    out = np.zeros(len(m), dtype=bool)
    out[h] = True
    return out


def fit_penalty(r: Rows, max_season: int = 2022) -> PenaltyModel:
    X = r.X_wp
    nxt = snap_links(r)
    seasonal = r.season <= max_season
    known = ~np.isnan(X[:, 2]) & ~np.isnan(X[:, 3]) & ~np.isnan(X[:, 4])
    pen = (
        seasonal
        & known
        & r.valid
        & (r.kind == "penalty_only")
        & r.is_no_play
        & np.isin(X[:, 2], (1.0, 2.0, 3.0, 4.0))
        & (nxt >= 0)
    )
    pi = np.flatnonzero(pen)
    nx = nxt[pi]
    ok = (
        (r.posteam_is_home[pi] == r.posteam_is_home[nx]) & ~np.isnan(X[nx, 4]) & ~np.isnan(X[nx, 2])
    )
    pi, nx = pi[ok], nx[ok]
    dy = X[pi, 4] - X[nx, 4]
    first = (X[nx, 2] == 1.0) & (X[pi, 2] != 1.0)
    keep = np.abs(dy) <= 50  # drop data glitches
    pi, dy, first = pi[keep], dy[keep], first[keep]

    play = r.play_type.astype(str)
    snaps = (
        seasonal
        & known
        & r.valid
        & ~r.is_no_play
        & (
            ((r.kind == "scrimmage") & np.isin(play, ("run", "pass", "qb_kneel", "qb_spike")))
            | ((r.kind == "kick") & np.isin(play, ("punt", "field_goal")))
        )
        & np.isin(X[:, 2], (1.0, 2.0, 3.0, 4.0))
    )
    si = np.flatnonzero(snaps)
    n_cells = N_DOWN * N_YTG * N_ZONE
    cp = _cell(X[pi, 2], X[pi, 3], X[pi, 4])
    cs = _cell(X[si, 2], X[si, 3], X[si, 4])
    n_p = np.bincount(cp, minlength=n_cells).astype(float)
    n_s = np.bincount(cs, minlength=n_cells).astype(float)
    coarse_p = n_p.reshape(N_DOWN * N_YTG, N_ZONE).sum(axis=1)
    coarse_s = n_s.reshape(N_DOWN * N_YTG, N_ZONE).sum(axis=1)
    coarse_rate = np.repeat(coarse_p / np.maximum(coarse_s, 1.0), N_ZONE)
    rate = (n_p + SHRINK * coarse_rate) / (n_s + SHRINK)

    # effect pools by cell, coarsened (down, ytg) then everything when thin
    cell_idx: dict[int, np.ndarray] = {}
    everything = np.arange(len(dy))
    for k in range(n_cells):
        m = np.flatnonzero(cp == k)
        if len(m) < MIN_EFFECT_POOL:
            m = np.flatnonzero(cp // N_ZONE == k // N_ZONE)
        if len(m) < MIN_EFFECT_POOL:
            m = everything
        cell_idx[k] = m
    return PenaltyModel(rate=rate, dy=dy.astype(float), first=first, cell_idx=cell_idx)
