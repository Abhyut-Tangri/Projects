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

Penalties come from ``sim/penalty.py`` (field position and downs only; their clock is already in the
pooled elapsed times). Not modeled (documented, see docs/simulator.md): spikes and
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

N_DOWN, N_YTG, N_ZONE, N_MODE = 4, 7, 6, 9
MIN_POOL = 100
MIN_POLICY = 50
YTG_EDGES = np.array([1, 2, 3, 6, 10, 15])  # buckets: 1, 2, 3, 4-6, 7-10, 11-15, 16+
ZONE_EDGES = np.array([10, 20, 40, 60, 80])  # yardline_100: <=10, <=20, <=40, <=60, <=80, >80
LATE_HALF_SECS = 300.0
TWO_MINUTES = 120.0
KNEEL_SECS_EDGES = np.array([60.0, 120.0, 180.0, 240.0, 300.0])  # secs left in the half
KNEEL_LEAD_EDGES = np.array([8.0, 16.0])  # lead buckets: 1-8, 9-16, 17+
N_KNEEL_SECS, N_KNEEL_LEAD = 5, 3
MIN_KNEEL_CELL = 30


def kneel_secs_bin(in_half_secs: np.ndarray) -> np.ndarray:
    return np.searchsorted(KNEEL_SECS_EDGES, in_half_secs, side="left").clip(0, N_KNEEL_SECS - 1)


def kneel_lead_bin(lead: np.ndarray) -> np.ndarray:
    return np.searchsorted(KNEEL_LEAD_EDGES, lead, side="left").clip(0, N_KNEEL_LEAD - 1)


def ytg_bin(ytg: np.ndarray) -> np.ndarray:
    return np.searchsorted(YTG_EDGES, np.ceil(ytg), side="left").clip(0, N_YTG - 1)


def zone_bin(yl: np.ndarray) -> np.ndarray:
    return np.searchsorted(ZONE_EDGES, yl, side="left").clip(0, N_ZONE - 1)


def trail_has_timeout(pdiff: np.ndarray, pto: np.ndarray, dto: np.ndarray) -> np.ndarray:
    """Does the trailing team still have a timeout? (possession view; unknown counts = yes.)"""
    pto, dto = np.nan_to_num(pto, nan=3.0), np.nan_to_num(dto, nan=3.0)
    return np.where(pdiff < 0, pto > 0, np.where(pdiff > 0, dto > 0, True))


def mode_of(
    diff: np.ndarray, secs: np.ndarray, trail_has_to: np.ndarray | None = None
) -> np.ndarray:
    """Clock mode from the possession team's view. 0 normal; late in a half (last 5 minutes):
    1 behind / 2 ahead while the trailing team has a timeout, 3 behind / 4 ahead without one;
    +4 inside the final two minutes of the half (hurry-up tempo differs sharply there)."""
    in_half = np.where(secs > 1800.0, secs - 1800.0, secs)
    late = in_half <= LATE_HALF_SECS
    has = np.ones(len(diff), dtype=bool) if trail_has_to is None else trail_has_to
    behind = np.where(has, 1, 3)
    ahead = np.where(has, 2, 4)
    base = np.where(late & (diff < 0), behind, np.where(late & (diff > 0), ahead, 0))
    return np.where((base > 0) & (in_half <= TWO_MINUTES), base + 4, base)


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
    # QB kneels by the leading team late in a half: P(kneel | down 1-3, secs bucket, lead bucket)
    # and the elapsed-time pool by secs bucket. None disables kneels (e.g. in toy kernels).
    kneel_p: np.ndarray | None = None
    kneel_el: dict[int, np.ndarray] | None = None
    # per play: 0 none / 1 offense / 2 defense timeout between this snap and the next (None: off)
    to_used: np.ndarray | None = None
    # accepted pre-snap penalties (None: not modeled, e.g. kernels fitted before this existed)
    penalty: Any = None

    def kneel_prob(
        self, down: np.ndarray, in_half_secs: np.ndarray, lead: np.ndarray
    ) -> np.ndarray:
        assert self.kneel_p is not None
        d = np.clip(down.astype(int) - 1, 0, 2)
        return self.kneel_p[d, kneel_secs_bin(in_half_secs), kneel_lead_bin(lead)]

    def kneel_elapsed(self, in_half_secs: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        assert self.kneel_el is not None
        b = kneel_secs_bin(in_half_secs)
        out = np.empty(len(b))
        for k in np.unique(b):
            sel = b == k
            out[sel] = rng.choice(self.kneel_el[int(k)], size=int(sel.sum()))
        return out

    def sample(
        self,
        down: np.ndarray,
        ytg: np.ndarray,
        yl: np.ndarray,
        mode: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        k = fine_id(down, ytg, yl, mode)
        j = self.start[k] + (rng.random(len(k)) * self.length[k]).astype(int)
        i = self.pool[j]
        used = self.to_used[i] if self.to_used is not None else np.zeros(len(i), dtype=np.int8)
        return self.yards[i], self.elapsed[i], self.turnover[i], self.td[i], used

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
    trail = trail_has_timeout(X[idx, 0], X[idx, 5], X[idx, 6])
    mode = mode_of(X[idx, 0], X[idx, 1], trail)
    # who called a timeout between this snap and the next: from the change in each team's count
    # (counts are right at every snap in every season; timeout ROWS are listed late from 2022)
    nk = np.maximum(nx[keep], 0)
    same_poss = r.posteam_is_home[idx] == r.posteam_is_home[nk]
    off_next = np.where(same_poss, X[nk, 5], X[nk, 6])
    def_next = np.where(same_poss, X[nk, 6], X[nk, 5])
    u_off = (X[idx, 5] - off_next) > 0
    u_def = (X[idx, 6] - def_next) > 0
    to_used = np.where(
        nx[keep] < 0, 0, np.where(u_off & u_def, 0, np.where(u_off, 1, np.where(u_def, 2, 0)))
    )
    to_used = to_used.astype(np.int8)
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
            mk = k % N_MODE
            # stay in the same clock mode while coarsening: late-game tempo matters more than
            # exact field position, so drop zone, then yards-to-go, before dropping the mode
            m = np.flatnonzero((d == dk) & (yb == yk) & (mode == mk))
            if len(m) < MIN_POOL:
                m = np.flatnonzero((d == dk) & (mode == mk))
            if len(m) < MIN_POOL:  # (almost) no plays in this mode at all: ignore the mode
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
        (
            ytg_bin(X[di, 3]),
            zone_bin(X[di, 4]),
            mode_of(X[di, 0], X[di, 1], trail_has_timeout(X[di, 0], X[di, 5], X[di, 6])),
            choice,
        ),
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

    kneel_p, kneel_el = _fit_kneels(r, X, base, nxt)
    from autopsy.sim.penalty import fit_penalty  # local: penalty imports this module

    return Kernel(
        penalty=fit_penalty(r, max_season),
        kneel_p=kneel_p,
        kneel_el=kneel_el,
        to_used=to_used,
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


def _fit_kneels(
    r: Rows, X: np.ndarray, base: np.ndarray, nxt: np.ndarray
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Kneel frequency and clock use for the leading team late in a half (from history)."""
    pdiff, secs = X[:, 0], X[:, 1]
    in_half = np.where(secs > 1800.0, secs - 1800.0, secs)
    late_ahead = (
        base
        & (r.kind == "scrimmage")
        & np.isin(X[:, 2], (1.0, 2.0, 3.0))
        & (pdiff > 0)
        & (in_half <= LATE_HALF_SECS)
        & (in_half > 0)
    )
    kneel = late_ahead & (r.play_type == "qb_kneel")
    normal = late_ahead & np.isin(r.play_type, ("run", "pass", "qb_kneel"))
    di = np.flatnonzero(normal)
    d = X[di, 2].astype(int) - 1
    sb, lb = kneel_secs_bin(in_half[di]), kneel_lead_bin(pdiff[di])
    n = np.zeros((3, N_KNEEL_SECS, N_KNEEL_LEAD))
    k = np.zeros_like(n)
    np.add.at(n, (d, sb, lb), 1.0)
    np.add.at(k, (d, sb, lb), kneel[di].astype(float))
    # sparse cells fall back to the same (secs, lead) bucket pooled over downs
    n2, k2 = n.sum(axis=0), k.sum(axis=0)
    p = np.where(n >= MIN_KNEEL_CELL, k / np.maximum(n, 1), (k2 / np.maximum(n2, 1))[None])
    # time used: to the next snap, or for the last play of a half, the clock left (lower bound)
    ki = np.flatnonzero(kneel)
    boundary = np.where(secs[ki] > 1800.0, 1800.0, 0.0)
    el = secs[ki] - np.where(nxt[ki] >= 0, secs[np.maximum(nxt[ki], 0)], boundary)
    ok = (el >= 0) & (el <= 300)
    ki, el = ki[ok], el[ok]
    kb = kneel_secs_bin(in_half[ki])
    pools: dict[int, np.ndarray] = {}
    for b in range(N_KNEEL_SECS):
        v = el[kb == b]
        pools[b] = v if len(v) >= 10 else el  # thin bucket: use all kneels
    return p, pools
