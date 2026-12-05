"""T4.1: play-outcome kernel for the game simulator.

Scrimmage plays are RESAMPLED from history (seasons <= max_season): given (down, yards-to-go
bucket, field zone, clock mode) we draw one real play and take its net yards, seconds elapsed
until the next snap, whether it was a turnover, and whether it was a touchdown. That keeps the
real mix of runs, passes, sacks, big plays and clock use without modeling each separately.

Clock mode: "late behind" / "late ahead" (last 5 minutes of a half, from the possession team's
view) have their own pools, so trailing teams hurry and leading teams run the clock as they
really do. Sparse cells fall back to coarser ones, down to (down, yards-to-go).

Fourth-down behavior in the simulation follows the EMPIRICAL league policy for the same cell
(share who went / punted / kicked), so a what-if changes one decision and the rest of the game
plays out the way teams typically behave.

Not modeled (documented, see docs/simulator.md): penalties (excluded from the pools), kneels and
spikes, timeouts as decisions, team strength and matchups, overtime, injuries, weather.
Special teams (punt, kickoff, field goal, extra point) come from ``OutcomeModels``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from autopsy.analytics.rows import Rows
from autopsy.decisions.outcomes import _per_game_links

N_DOWN, N_YTG, N_ZONE, N_MODE = 4, 7, 6, 3
MIN_POOL = 100
MIN_POLICY = 50
YTG_EDGES = np.array([1, 2, 3, 6, 10, 15])  # buckets: 1, 2, 3, 4-6, 7-10, 11-15, 16+
ZONE_EDGES = np.array([10, 20, 40, 60, 80])  # yardline_100: <=10, <=20, <=40, <=60, <=80, >80
LATE_HALF_SECS = 300.0


def ytg_bin(ytg: np.ndarray) -> np.ndarray:
    return np.searchsorted(YTG_EDGES, np.ceil(ytg), side="left").clip(0, N_YTG - 1)


def zone_bin(yl: np.ndarray) -> np.ndarray:
    return np.searchsorted(ZONE_EDGES, yl, side="left").clip(0, N_ZONE - 1)


def mode_of(diff: np.ndarray, secs: np.ndarray) -> np.ndarray:
    """0 normal, 1 late in a half and behind, 2 late in a half and ahead (possession view)."""
    in_half = np.where(secs > 1800.0, secs - 1800.0, secs)
    late = in_half <= LATE_HALF_SECS
    return np.where(late & (diff < 0), 1, np.where(late & (diff > 0), 2, 0))


def fine_id(down: np.ndarray, ytg: np.ndarray, yl: np.ndarray, mode: np.ndarray) -> np.ndarray:
    d = np.clip(down.astype(int) - 1, 0, N_DOWN - 1)
    return ((d * N_YTG + ytg_bin(ytg)) * N_ZONE + zone_bin(yl)) * N_MODE + mode


@dataclass
class Kernel:
    # CSR pools: for fine id k, indices pool[start[k] : start[k] + length[k]] into the play arrays
    start: np.ndarray
    length: np.ndarray
    pool: np.ndarray
    yards: np.ndarray
    elapsed: np.ndarray
    turnover: np.ndarray
    td: np.ndarray
    # 4th-down behavior: share [go, punt, field_goal] per (ytg bin, zone, mode)
    policy: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    def sample(
        self,
        down: np.ndarray,
        ytg: np.ndarray,
        yl: np.ndarray,
        mode: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k = fine_id(down, ytg, yl, mode)
        j = self.start[k] + (rng.random(len(k)) * self.length[k]).astype(int)
        i = self.pool[j]
        return self.yards[i], self.elapsed[i], self.turnover[i], self.td[i]

    def fourth_choice(
        self, ytg: np.ndarray, yl: np.ndarray, mode: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """0 go, 1 punt, 2 field goal, drawn from the empirical league policy."""
        p = self.policy[ytg_bin(ytg), zone_bin(yl), mode]
        u = rng.random(len(p))[:, None]
        return (u > np.cumsum(p, axis=1)).sum(axis=1).clip(0, 2)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> Kernel:
        k = joblib.load(path)
        assert isinstance(k, Kernel)
        return k


def fit_kernel(
    r: Rows, max_season: int = 2022, el_cap: float = 300.0, half_end: bool = False
) -> Kernel:
    X = r.X_wp  # score_diff, gsr, down, ytg, yl, pto, dto, rec2h
    _, nxt = _per_game_links(r)
    base = r.valid & (r.season <= max_season) & ~r.is_no_play & ~r.is_penalty
    scrim = (
        base
        & (r.kind == "scrimmage")
        & np.isin(r.play_type, ("run", "pass"))
        & np.isin(X[:, 2], (1.0, 2.0, 3.0, 4.0))
        & ~np.isnan(X[:, 3])
        & ~np.isnan(X[:, 4])
        & ~np.isnan(r.yards_gained)
        & ((nxt >= 0) | half_end)
    )
    idx = np.flatnonzero(scrim)
    nx = nxt[idx]
    # last play of a half: charge the clock left until the half ends (a lower bound on its length)
    boundary = np.where(X[idx, 1] > 1800.0, 1800.0, 0.0)
    el = X[idx, 1] - np.where(nx >= 0, X[np.maximum(nx, 0), 1], boundary)
    keep = (el >= 0) & (el <= el_cap)
    idx, el = idx[keep], el[keep]
    turnover = (r.is_int | r.is_fumble_lost)[idx]
    td = r.is_td[idx]
    yards = np.where(turnover, 0.0, r.yards_gained[idx])
    mode = mode_of(X[idx, 0], X[idx, 1])
    fid = fine_id(X[idx, 2], X[idx, 3], X[idx, 4], mode)

    # coarser fallbacks for sparse cells
    d = X[idx, 2].astype(int) - 1
    yb, zb = ytg_bin(X[idx, 3]), zone_bin(X[idx, 4])
    mid = (d * N_YTG + yb) * N_ZONE + zb
    coarse = d * N_YTG + yb
    n_fine = N_DOWN * N_YTG * N_ZONE * N_MODE
    start = np.zeros(n_fine, dtype="int64")
    length = np.zeros(n_fine, dtype="int64")
    chunks: list[np.ndarray] = []
    pos = 0
    for k in range(n_fine):
        m = np.flatnonzero(fid == k)
        if len(m) < MIN_POOL:
            dk, rest = divmod(k // N_MODE, N_YTG * N_ZONE)
            yk, zk = divmod(rest, N_ZONE)
            m = np.flatnonzero(mid == (dk * N_YTG + yk) * N_ZONE + zk)
            if len(m) < MIN_POOL:
                m = np.flatnonzero(coarse == dk * N_YTG + yk)
            if len(m) == 0:  # nothing at all (e.g. 4th & 16+): use the whole down
                m = np.flatnonzero(d == dk)
        start[k], length[k] = pos, len(m)
        chunks.append(m)
        pos += len(m)
    pool = np.concatenate(chunks)

    # ---- 4th-down policy from every 4th-down decision (go / punt / field goal)
    dec = base & (X[:, 2] == 4.0) & ~np.isnan(X[:, 3]) & ~np.isnan(X[:, 4])
    go = dec & (r.kind == "scrimmage") & np.isin(r.play_type, ("run", "pass"))
    punt, fg = dec & (r.play_type == "punt"), dec & (r.play_type == "field_goal")
    counts = np.zeros((N_YTG, N_ZONE, N_MODE, 3))
    di = np.flatnonzero(go | punt | fg)
    choice = np.where(go[di], 0, np.where(punt[di], 1, 2))
    np.add.at(
        counts,
        (ytg_bin(X[di, 3]), zone_bin(X[di, 4]), mode_of(X[di, 0], X[di, 1]), choice),
        1,
    )
    coarse_c = counts.sum(axis=2)  # (ytg, zone, 3)
    policy = np.zeros_like(counts)
    for y in range(N_YTG):
        for z in range(N_ZONE):
            cz = coarse_c[y, z]
            for md in range(N_MODE):
                c = counts[y, z, md]
                src = c if c.sum() >= MIN_POLICY else cz
                if src.sum() < MIN_POLICY:  # cell with almost no history: punt unless close
                    src = np.array([0.0, 1.0, 0.0]) if z >= 3 else np.array([0.2, 0.0, 0.8])
                policy[y, z, md] = src / src.sum()

    return Kernel(
        start=start,
        length=length,
        pool=pool,
        yards=yards.astype(float),
        elapsed=el.astype(float),
        turnover=turnover,
        td=td,
        policy=policy,
        meta={"max_season": max_season, "n_plays": len(idx), "n_decisions": len(di)},
    )
