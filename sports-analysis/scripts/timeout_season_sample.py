"""Sampled season-level timeout analysis (2023): 150 timeouts that were called and 150 that could
have been called in the last two minutes (fixed seed), 4,000 simulated games per option, no
parameter draws (Monte Carlo interval only, so intervals are narrower than the truth). The point is
the pattern by situation, not any single decision. Output: docs/backtests/timeout_season_sample.json"""

import json
from pathlib import Path

import duckdb
import numpy as np
from joblib import Parallel, delayed

from autopsy.analytics.rows import load_rows
from autopsy.cli import _load_sim
from autopsy.sim.timeouts import evaluate_timeout, find_timeout_decisions

sim = _load_sim(Path("data/models"))
con = duckdb.connect("data/autopsy.duckdb", read_only=True)
decs = find_timeout_decisions(load_rows(con, 2023, 2023), include_missed=True, max_in_half=300.0)
con.close()
called = [d for d in decs if d.actual == "call"]
missed = [d for d in decs if d.actual == "no_call"]
rng = np.random.default_rng(0)
pick = [called[i] for i in rng.choice(len(called), 150, replace=False)] + [
    missed[i] for i in rng.choice(len(missed), 150, replace=False)
]


def run(i, d):  # type: ignore[no-untyped-def]
    e = evaluate_timeout(sim, d, n=4000, seed=i, n_boot=200)
    return {
        "actual": d.actual,
        "caller": d.caller,
        "clock_in_half": d.in_half,
        "margin": d.state.score_diff,
        "delta_pts": e.delta * 100,
        "ci95": [e.delta_ci95[0] * 100, e.delta_ci95[1] * 100],
        "clock_saved_s": e.mean_runoff_secs,
        "wp_no_call_pts": e.wp_no_call * 100,
    }


out = Parallel(n_jobs=6)(delayed(run)(i, d) for i, d in enumerate(pick))
Path("docs/backtests/timeout_season_sample.json").write_text(json.dumps(out, indent=1))
print("done", len(out), "of", len(called), "called and", len(missed), "missed decisions in 2023")
