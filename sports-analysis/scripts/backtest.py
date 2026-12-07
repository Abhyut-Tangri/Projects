"""Run the Phase 6 backtests (long: tens of minutes). Resumable: finished pieces are skipped.
Usage: uv run python scripts/backtest.py [wp|decisions|sim]..."""

import json
import sys
import time
from pathlib import Path

from autopsy.analytics.features import load_dataset
from autopsy.analytics.rows import load_rows
from autopsy.analytics.wp_model import WPModel
from autopsy.backtest import decision_calibration, rolling_wp
from autopsy.core.db import connect
from autopsy.decisions.outcomes import fit_outcomes
from autopsy.sim.behavior import fit_behavior
from autopsy.sim.game import Simulator
from autopsy.sim.kernel import fit_kernel
from autopsy.sim.lategame import fit_late
from autopsy.sim.validate import validate, validate_late

OUT = Path("docs/backtests")
ROLL = Path("data/models/rolling")
WP_SEASONS = [2018, 2019, 2020, 2021, 2022, 2023]
SIM_SEASONS = [2021, 2022, 2023]
stages = sys.argv[1:] or ["wp", "decisions", "sim"]
con = connect("data/autopsy.duckdb")
ROLL.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

if "wp" in stages:
    t0 = time.time()
    ds = load_dataset(con, 2010, 2023)
    todo = [t for t in WP_SEASONS if not (ROLL / f"wp_{t}.joblib").exists()]
    prev = (
        json.loads((OUT / "rolling_wp.json").read_text())
        if (OUT / "rolling_wp.json").exists()
        else []
    )
    for t in todo:
        rows, models = rolling_wp(ds, [t])
        models[t].save(ROLL / f"wp_{t}.joblib")
        prev = [p for p in prev if p["test_season"] != t] + rows
        (OUT / "rolling_wp.json").write_text(
            json.dumps(sorted(prev, key=lambda r: r["test_season"]), indent=1)
        )
        print(f"wp {t} done {time.time() - t0:.0f}s", flush=True)

if "decisions" in stages:
    out = [decision_calibration(con, s) for s in (2023,)]
    (OUT / "decision_calibration.json").write_text(json.dumps(out, indent=1))
    print("decisions done", flush=True)

if "sim" in stages:
    res = (
        json.loads((OUT / "rolling_sim.json").read_text())
        if (OUT / "rolling_sim.json").exists()
        else {}
    )
    for t in SIM_SEASONS:
        if str(t) in res:
            continue
        t0 = time.time()
        r = load_rows(con, 2010, t - 1)
        sim = Simulator(
            fit_kernel(r, t - 1), fit_outcomes(r, t - 1), fit_late(r, t - 1), fit_behavior(r, t - 1)
        )
        wp = WPModel.load(ROLL / f"wp_{t}.joblib")
        v = validate(con, sim, wp, t, n_states=400, trials=500)
        lv = validate_late(con, sim, wp, t, n_states=1200, trials=600)
        lv.pop("_arrays", None)
        res[str(t)] = {"whole_game_and_states": v, "late": lv, "seconds": time.time() - t0}
        (OUT / "rolling_sim.json").write_text(json.dumps(res, indent=1))
        print(f"sim {t} done {time.time() - t0:.0f}s", flush=True)
con.close()
