# ruff: noqa: ISC004
"""Service layer shared by the CLI and the API.

Every number a user sees comes from here as a plain, JSON-able dict, so the command line, the API
and the web UI cannot disagree. What-if and timeout results are cached on disk, keyed by their
inputs and a signature of the model files, so the same request returns the same numbers instantly.

Every what-if / timeout result carries the label that it is a MODEL-BASED ESTIMATE, the number of
simulated games, its intervals, and (where they apply) the late-game LOW CONFIDENCE and
"intervals understate uncertainty" notes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import duckdb
import numpy as np

from autopsy.analytics import swings
from autopsy.analytics.rows import load_rows
from autopsy.analytics.values import compute_and_store
from autopsy.decisions.shortcomings import find_decisions
from autopsy.sim.game import Simulator
from autopsy.sim.timeouts import evaluate_timeout, find_timeout_decisions
from autopsy.sim.uncertainty import bootstrap_params
from autopsy.sim.whatif import WhatIfResult
from autopsy.sim.whatif import whatif as run_whatif

LABEL = "Model-based estimate from simulated games, not an observation."
UNDERSTATED = (
    "Intervals are a lower bound on the real uncertainty (the simulator ignores matchup, "
    "penalties, team strength and win-probability-model error)."
)
OPTIONS = ("go", "punt", "field_goal")


class NotFound(LookupError):
    pass


def game_key(game_id: str) -> str:
    return game_id if game_id.startswith("nfl:") else f"nfl:{game_id}"


def model_signature(models_dir: Path) -> str:
    """Changes whenever any model file changes (so cached results are not reused across fits)."""
    h = hashlib.sha256()
    for name in sorted(("kernel_v1", "late_v1", "behavior_v1", "outcomes_v2", "wp_v2", "ep_v1")):
        f = models_dir / f"{name}.joblib"
        h.update(f"{name}:{f.stat().st_size if f.exists() else 0}:".encode())
        if f.exists():
            h.update(hashlib.sha256(f.read_bytes()).digest()[:8])
    return h.hexdigest()[:12]


@dataclass
class Engine:
    con: duckdb.DuckDBPyConnection
    sim: Simulator
    wp: Any
    ep: Any
    cache_dir: Path
    signature: str = "dev"
    param_first: int = 2010  # seasons used to resample simulator parameters
    param_last: int = 2022
    _params: dict[tuple[int, int], Any] = field(default_factory=dict, repr=False)

    # ------------------------------------------------------------------ games
    def games(self) -> list[dict[str, Any]]:
        cur = self.con.execute(
            "SELECT game_id, season, week, home_team, away_team, home_score, away_score, status "
            "FROM games ORDER BY season, week, game_id"
        )
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, r, strict=True)) for r in cur.fetchall()]

    def _game(self, game_id: str) -> dict[str, Any]:
        gid = game_key(game_id)
        row = self.con.execute(
            "SELECT game_id, season, week, home_team, away_team, home_score, away_score, status "
            "FROM games WHERE game_id = ?",
            [gid],
        ).fetchone()
        if row is None:
            raise NotFound(f"{gid} is not ingested")
        keys = (
            "game_id",
            "season",
            "week",
            "home_team",
            "away_team",
            "home_score",
            "away_score",
            "status",
        )
        return dict(zip(keys, row, strict=True))

    def _ensure_values(self, gid: str) -> None:
        n = self.con.execute("SELECT count(*) FROM play_values WHERE game_id = ?", [gid]).fetchone()
        if n and n[0] == 0:
            compute_and_store(self.con, self.wp, self.ep, game_id=gid)

    # ------------------------------------------------------------------ analytics
    def wp_series(self, game_id: str) -> dict[str, Any]:
        g = self._game(game_id)
        self._ensure_values(g["game_id"])
        cur = self.con.execute(
            "SELECT p.play_index, p.period, p.clock_seconds, p.game_seconds_remaining, "
            "v.wp_home_before, v.wp_home_after, p.home_score, p.away_score "
            "FROM plays p JOIN play_values v USING (game_id, play_index) "
            "WHERE p.game_id = ? AND NOT p.is_deleted AND v.wp_home_after IS NOT NULL "
            "AND p.game_seconds_remaining IS NOT NULL ORDER BY p.play_index",
            [g["game_id"]],
        )
        pts = [
            {
                "play_index": int(r[0]),
                "period": int(r[1]),
                "clock_seconds": r[2],
                "game_seconds_remaining": float(r[3]),
                "elapsed_seconds": 3600.0 - float(r[3]),
                "wp_home_before": float(r[4]),
                "wp_home_after": float(r[5]),
                "home_score": r[6],
                "away_score": r[7],
            }
            for r in cur.fetchall()
        ]
        return {"game": g, "points": pts, "note": "wp_home_* is the HOME team's win probability."}

    def key_plays(self, game_id: str, top: int = 10) -> dict[str, Any]:
        g = self._game(game_id)
        self._ensure_values(g["game_id"])
        plays = [
            {
                "play_index": int(r["play_index"]),
                "period": int(r["period"]),
                "clock_seconds": r["clock_seconds"],
                "team_benefited": r["team_benefited"],
                "wpa_home": float(r["wpa_home"]),
                "wp_home_before": float(r["wp_home_before"]),
                "wp_home_after": float(r["wp_home_after"]),
                "description": r["description"],
            }
            for r in swings.top_plays(self.con, g["game_id"], top)
        ]
        return {"game": g, "plays": plays}

    def fourth_down_decisions(self, game_id: str) -> list[dict[str, Any]]:
        g = self._game(game_id)
        r = load_rows(self.con, g["season"], g["season"], game_id=g["game_id"])
        out = []
        for d in find_decisions(r):
            if d.kind != "fourth_down":
                continue
            home = r.posteam_is_home[d.row] == 1
            out.append(
                {
                    "play_index": int(r.play_index[d.row]),
                    "team": g["home_team"] if home else g["away_team"],
                    "period": int(r.period[d.row]),
                    "actual": d.actual,
                    "alternatives": [o for o in OPTIONS if o != d.actual],
                    "ytg": d.state.ytg,
                    "yardline_100": d.state.yl,
                    "score_diff": d.state.score_diff,
                    "secs_remaining": d.state.secs,
                }
            )
        return out

    def report(self, game_id: str, top: int = 10) -> dict[str, Any]:
        g = self._game(game_id)
        self._ensure_values(g["game_id"])
        kp = self.key_plays(game_id, top)["plays"]
        runs = swings.momentum_runs(self.con, g["game_id"]) or []
        dps = sorted(
            swings.decision_points(self.con, g["game_id"]), key=lambda r: -(r["leverage"] or 0)
        )[:10]
        return {
            "game": g,
            "top_plays": kp,
            "momentum_runs": [
                {
                    "team": m["team"],
                    "wp_shift_for_team": float(m["wp_shift_for_team"]),
                    "first_drive": int(m["first_drive"]),
                    "last_drive": int(m["last_drive"]),
                }
                for m in runs
            ],
            "decision_points": [
                {
                    "play_index": int(r["play_index"]),
                    "period": int(r["period"]),
                    "clock_seconds": r["clock_seconds"],
                    "team": r["posteam"],
                    "decision": r["decision"],
                    "actual": r["actual"],
                    "leverage": float(r["leverage"] or 0.0),
                    "judged": False,
                }
                for r in dps
            ],
            "fourth_down_decisions": self.fourth_down_decisions(game_id),
            "note": "Decision points are detected, not judged; run a what-if to evaluate one.",
        }

    # ------------------------------------------------------------------ caching
    def _cache_path(self, kind: str, key: dict[str, Any]) -> Path:
        blob = json.dumps({"kind": kind, "sig": self.signature, **key}, sort_keys=True)
        return self.cache_dir / kind / f"{hashlib.sha256(blob.encode()).hexdigest()[:20]}.json"

    def _cached(self, kind: str, key: dict[str, Any], compute: Any) -> dict[str, Any]:
        path = self._cache_path(kind, key)
        if path.exists():
            out = json.loads(path.read_text())
            out["cached"] = True
            return out  # type: ignore[no-any-return]
        out = compute()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(out, sort_keys=True))
        out = json.loads(json.dumps(out))  # identical types on first call and cache hits
        out["cached"] = False
        return out  # type: ignore[no-any-return]

    def _param_draws(self, seed: int, draws: int) -> Any:
        if draws <= 0:
            return None
        k = (seed, draws)
        if k not in self._params:
            self._params[k] = bootstrap_params(
                self.con,
                self.sim.om,
                draws,
                seed,
                first=self.param_first,
                last=self.param_last,
                late=self.sim.late,
            )
        return self._params[k]

    # ------------------------------------------------------------------ what-if
    def whatif(
        self,
        game_id: str,
        play: int,
        decision: str,
        n: int = 20000,
        seed: int = 0,
        param_draws: int = 30,
    ) -> dict[str, Any]:
        g = self._game(game_id)
        if decision not in OPTIONS:
            raise ValueError(f"decision must be one of {OPTIONS}")
        key = {
            "game": g["game_id"],
            "play": play,
            "decision": decision,
            "n": n,
            "seed": seed,
            "draws": param_draws,
        }

        def compute() -> dict[str, Any]:
            try:
                r = run_whatif(
                    self.con,
                    self.sim,
                    g["game_id"],
                    play,
                    decision,
                    n,
                    seed,
                    params=self._param_draws(seed, param_draws),
                )
            except ValueError as e:
                raise NotFound(str(e)) from e
            return whatif_dict(r)

        return self._cached("whatif", key, compute)

    # ------------------------------------------------------------------ timeouts
    def timeouts(
        self,
        game_id: str,
        missed: bool = False,
        n: int = 10000,
        seed: int = 0,
        param_draws: int = 10,
    ) -> dict[str, Any]:
        g = self._game(game_id)
        key = {"game": g["game_id"], "missed": missed, "n": n, "seed": seed, "draws": param_draws}

        def compute() -> dict[str, Any]:
            r = load_rows(self.con, g["season"], g["season"], game_id=g["game_id"])
            decs = find_timeout_decisions(r, include_missed=missed)
            params = self._param_draws(seed, param_draws)
            items = []
            for dc in decs:
                e = evaluate_timeout(self.sim, dc, n=n, seed=seed, params=params)
                lo, hi = e.param_ci80 or e.delta_ci80
                items.append(
                    {
                        "play_index": dc.play_index,
                        "next_index": dc.next_index,
                        "team": dc.team,
                        "caller": dc.caller,
                        "actual": dc.actual,
                        "clock_in_half": dc.in_half,
                        "margin": dc.state.score_diff,
                        "wp_call": e.wp_call,
                        "wp_no_call": e.wp_no_call,
                        "delta": e.delta,
                        "delta_ci80": list(e.delta_ci80),
                        "delta_ci95": list(e.delta_ci95),
                        "param_ci80": list(e.param_ci80) if e.param_ci80 else None,
                        "param_ci95": list(e.param_ci95) if e.param_ci95 else None,
                        "interval80": [lo, hi],
                        "clock_saved_seconds": e.mean_runoff_secs,
                        "confidence": e.confidence,
                        "caveat": e.caveat,
                        "low_confidence": dc.in_half <= 180.0,
                        "in_team_totals": False,
                    }
                )
            return {
                "game": g,
                "n": n,
                "seed": seed,
                "param_draws": param_draws,
                "label": LABEL,
                "understated": "Intervals understate uncertainty (late-game call, timeout and "
                "clock models are not resampled). " + UNDERSTATED,
                "excluded_from_team_totals": True,
                "decisions": items,
            }

        return self._cached("timeouts", key, compute)


def whatif_dict(r: WhatIfResult) -> dict[str, Any]:
    d = asdict(r)
    s = d.pop("state")
    notes = [LABEL]
    if r.param_ci95 is None:
        notes.append("Interval is Monte Carlo noise only: too narrow; request parameter draws.")
    else:
        notes.append(UNDERSTATED)
    if r.late_game_caveat:
        notes.append(r.late_game_caveat)
    d["state"] = {
        "down": s["down"],
        "ytg": s["ytg"],
        "yardline_100": s["yl"],
        "score_diff": s["score_diff"],
        "secs_remaining": s["secs"],
        "timeouts_offense": s["to_off"],
        "timeouts_defense": s["to_def"],
    }
    d["headline_interval80"] = list(r.param_ci80 or r.delta_ci80)
    d["headline_interval95"] = list(r.param_ci95 or r.delta_ci95)
    d["label"] = LABEL
    d["notes"] = notes
    d["late_game_caveat"] = r.late_game_caveat
    d["delta_quantiles"] = list(r.delta_quantiles)
    return json.loads(
        json.dumps(d, default=lambda o: list(o) if isinstance(o, tuple) else float(o))
    )


# ---------------------------------------------------------------------- text formatting (CLI)
def _clock(secs: float) -> str:
    return f"{int(secs // 60)}:{int(secs % 60):02d}"


def format_whatif(d: dict[str, Any]) -> list[str]:
    s = d["state"]
    p = lambda v: f"{v * 100:+.1f}"
    out = [
        f"{d['team']}: 4th & {s['ytg']:.0f} at yardline {s['yardline_100']:.0f}, margin "
        f"{s['score_diff'] + 0.0:+.0f}, {_clock(s['secs_remaining'])} left. They chose: {d['actual']}.",
        f"Simulated {d['n']:,} games per option (seed {d['seed']}); model-based estimate.",
        f"  win prob if {d['alternative']:<10} {d['wp_alt'] * 100:5.1f}%  95% interval "
        f"[{d['wp_alt_ci95'][0] * 100:.1f}, {d['wp_alt_ci95'][1] * 100:.1f}]",
        f"  win prob if {d['actual']:<10} {d['wp_actual'] * 100:5.1f}%  (what they did)",
        f"  difference        {d['delta'] * 100:+5.1f} pts  80% [{p(d['delta_ci80'][0])}, "
        f"{p(d['delta_ci80'][1])}]  95% [{p(d['delta_ci95'][0])}, {p(d['delta_ci95'][1])}]  "
        f"P(alternative better) {d['p_alt_better'] * 100:.0f}%",
    ]
    if d.get("param_ci95"):
        out.append(
            f"  with parameter uncertainty ({d['param_draws']} draws): difference "
            f"{(d['param_mean'] or 0) * 100:+.1f} pts  80% [{p(d['param_ci80'][0])}, "
            f"{p(d['param_ci80'][1])}]  95% [{p(d['param_ci95'][0])}, {p(d['param_ci95'][1])}]  "
            f"alternative better in {(d['param_p_alt_better'] or 0) * 100:.0f}% of draws; "
            f"parameter sd {(d['param_sd'] or 0) * 100:.1f} pts"
        )
        out.append(
            "Quote the parameter-uncertainty interval; it is still a lower bound (see docs)."
        )
    else:
        out.append("Interval is Monte Carlo noise only: too narrow; rerun with --param-draws.")
    if d.get("late_game_caveat"):
        out.append(d["late_game_caveat"])
    ro = d["real_outcome"]
    out.append(f"What really happened: {'won' if ro == 1 else 'lost' if ro == 0 else 'tied'}.")
    return out


def format_timeouts(d: dict[str, Any]) -> list[str]:
    out = ["clock  team caller   did       call - no call (80% interval)   clock saved"]
    for x in d["decisions"]:
        lo, hi = x["interval80"]
        out.append(
            f"{_clock(x['clock_in_half'])}  {x['team']:<4} {x['caller']:<8} {x['actual']:<8} "
            f"{x['delta'] * 100:+5.1f} pts [{lo * 100:+.1f}, {hi * 100:+.1f}]   "
            f"{x['clock_saved_seconds']:4.1f} s   "
            f"{'LOW CONFIDENCE' if x['low_confidence'] else 'reduced'}"
        )
    out.append(f"{LABEL} {d['n']:,} simulated games per option (seed {d['seed']}).")
    out.append(
        "Intervals understate uncertainty (call/timeout/clock models are not resampled). "
        "These decisions are not counted in per-team shortcoming totals."
    )
    return out


__all__ = [
    "Engine",
    "NotFound",
    "format_timeouts",
    "format_whatif",
    "game_key",
    "model_signature",
    "np",
]
