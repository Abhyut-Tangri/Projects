"""Small sanity check of the timeout evaluator (no tuning): a fixed-seed sample of 2023 timeout
decisions by situation type, run once. Expectations are written in docs/timeout-sanity.md BEFORE
the results. Output: docs/timeout_sanity.json."""

import json
from pathlib import Path

import duckdb
import numpy as np
from joblib import Parallel, delayed

from autopsy.analytics.rows import load_rows
from autopsy.cli import _load_sim
from autopsy.decisions.outcomes import OutcomeModels
from autopsy.sim.lategame import INCOMPLETE, PASS_IN, RUN_IN
from autopsy.sim.timeouts import evaluate_timeout, find_timeout_decisions
from autopsy.sim.uncertainty import bootstrap_params

models = Path("data/models")
con = duckdb.connect("data/autopsy.duckdb", read_only=True)
sim = _load_sim(models)
r = load_rows(con, 2023, 2023)
decs = find_timeout_decisions(r, include_missed=True, max_in_half=300.0)
om = OutcomeModels.load(models / "outcomes_v2.joblib")
params = bootstrap_params(con, om, 8, seed=11, late=sim.late)
con.close()

inb = (RUN_IN, PASS_IN)
cats = {
    "A defense stops clock while leader runs (last 2 min)": [
        d
        for d in decs
        if d.actual == "call"
        and d.caller == "defense"
        and d.state.score_diff > 0
        and d.in_half <= 120
        and d.cls in inb
    ],
    "B trailing offense calls after in-bounds play (last 2 min)": [
        d
        for d in decs
        if d.actual == "call"
        and d.caller == "offense"
        and d.state.score_diff < 0
        and d.in_half <= 120
        and d.cls in inb
    ],
    "C timeout after incomplete pass (clock already stopped)": [
        d for d in decs if d.actual == "call" and d.cls == INCOMPLETE
    ],
    "D missed: trailing team could have stopped the clock (last 2 min)": [
        d for d in decs if d.actual == "no_call"
    ],
}
rng = np.random.default_rng(0)
take = {k: 7 for k in cats}
take["C timeout after incomplete pass (clock already stopped)"] = 5
take["D missed: trailing team could have stopped the clock (last 2 min)"] = 8
chosen = []
for k, v in cats.items():
    pick = rng.choice(len(v), size=min(take[k], len(v)), replace=False)
    chosen += [(k, v[i]) for i in pick]


def run(i: int, k: str, d):  # type: ignore[no-untyped-def]
    e = evaluate_timeout(sim, d, n=6000, seed=i, n_boot=200, params=params, n_draw=3000)
    lo, hi = e.param_ci80 or e.delta_ci80
    return {
        "category": k,
        "game": d.game_id,
        "team": d.team,
        "caller": d.caller,
        "actual": d.actual,
        "clock_in_half": d.in_half,
        "margin_decider_view": d.state.score_diff,
        "delta_pts": e.delta * 100,
        "mc_ci80": [e.delta_ci80[0] * 100, e.delta_ci80[1] * 100],
        "param_mean_pts": (e.param_mean or 0) * 100,
        "param_ci80": [lo * 100, hi * 100],
        "param_ci95": [
            (e.param_ci95 or e.delta_ci95)[0] * 100,
            (e.param_ci95 or e.delta_ci95)[1] * 100,
        ],
        "clock_saved_s": e.mean_runoff_secs,
        "wp_call": e.wp_call * 100,
        "wp_no_call": e.wp_no_call * 100,
    }


out = Parallel(n_jobs=6)(delayed(run)(i, k, d) for i, (k, d) in enumerate(chosen))
Path("docs/timeout_sanity.json").write_text(json.dumps(out, indent=1))
print("done", len(out))
