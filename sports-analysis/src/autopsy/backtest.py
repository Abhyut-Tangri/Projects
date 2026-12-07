"""Phase 6 backtests. Everything here trains on EARLIER seasons than it is scored on.

1. ``rolling_wp``: for each test season T, a win-probability model trained on seasons <= T-3, rounds
   selected on T-2, calibrated on T-1, scored on T against nflfastR's own WP (paired game bootstrap).
2. ``decision_calibration``: for the 4th-down and try decisions already evaluated, does the decision
   layer's predicted win probability under the option the team ACTUALLY chose match the win
   probability the WP model assigns right after the real play? A mean gap near zero says the
   outcome models are not systematically optimistic or pessimistic. (Not an independent test of the
   recommendations themselves, which have no ground truth.)
3. ``rolling_sim``: for each test season T, kernel, late-game, behavior and outcome models refit on
   seasons <= T-1 and checked against real games of season T (whole-game scoring and plays, and
   late-game win probability against the season's WP model).
"""

from __future__ import annotations

from typing import Any

import duckdb
import numpy as np

from autopsy.analytics.features import Dataset
from autopsy.analytics.wp_model import WPModel, train_and_evaluate


def rolling_wp(
    ds: Dataset, seasons: list[int], max_rounds: int = 2500
) -> tuple[list[dict[str, Any]], dict[int, WPModel]]:
    rows, models = [], {}
    for t in seasons:
        splits = {
            "train": (2010, t - 3),
            "select": (t - 2, t - 2),
            "calibrate": (t - 1, t - 1),
            "test": (t, t),
        }
        model, res = train_and_evaluate(ds, max_rounds=max_rounds, splits=splits)
        models[t] = model
        ours = res["test_calibrated_same_rows_as_benchmark"]
        bench = res["test_nflfastR_wp_benchmark"]
        diff = res["brier_diff_ours_minus_nflfastR_game_bootstrap"]
        rows.append(
            {
                "test_season": t,
                "train": splits["train"],
                "n_rounds": res["n_rounds"],
                "calibration": res["calibration_choice"],
                "brier_ours": ours["brier"],
                "brier_nflfastR": bench["brier"],
                "brier_diff": diff,
                "cal_slope_ours": ours["cal_slope"],
                "cal_slope_nflfastR": bench["cal_slope"],
                "n_test": res["n_rows"]["test"],
            }
        )
    return rows, models


def decision_calibration(con: duckdb.DuckDBPyConnection, season: int) -> dict[str, Any]:
    """Predicted E[WP] of the option actually chosen vs what the WP model says happened, from the
    chooser's side, in two ways: right after the real play (for kicks this is the kickoff state,
    before the return) and at the next real snap (includes the return; this matches what the
    decision layer's option values are defined on). Bias = realized minus predicted."""
    q = """
    SELECT e.decision, e.actual, e.wp_actual, e.secs, s.posteam_is_home, v.wp_home_after,
           (SELECT v2.wp_home_before FROM plays p2
              JOIN play_values v2 USING (game_id, play_index)
             WHERE p2.game_id = e.game_id AND p2.play_index > e.play_index
               AND p2.kind = 'scrimmage' AND NOT p2.is_deleted
               AND (p2.period <= 2) = (p0.period <= 2)
             ORDER BY p2.play_index LIMIT 1) AS wp_home_next_snap
    FROM decision_evals e
    JOIN games g USING (game_id)
    JOIN plays p0 USING (game_id, play_index)
    JOIN nfl_play_state s USING (game_id, play_index)
    JOIN play_values v USING (game_id, play_index)
    WHERE g.season = ? AND v.wp_home_after IS NOT NULL AND e.wp_actual IS NOT NULL
    """
    rows = con.execute(q, [season]).fetchall()
    if not rows:
        return {"season": season, "n": 0}
    dec = np.array([r[0] for r in rows])
    act = np.array([r[1] for r in rows])
    pred = np.array([r[2] for r in rows], dtype=float)
    secs = np.array([r[3] for r in rows], dtype=float)
    home = np.array([bool(r[4]) for r in rows])
    after_home = np.array([r[5] for r in rows], dtype=float)
    next_home = np.array([np.nan if r[6] is None else r[6] for r in rows], dtype=float)
    realized = {
        "after_row": np.where(home, after_home, 1.0 - after_home),
        "next_snap": np.where(home, next_home, 1.0 - next_home),
    }

    def stat(m: np.ndarray) -> dict[str, float]:
        out: dict[str, float] = {"n": int(m.sum()), "predicted": float(pred[m].mean())}
        for name, real in realized.items():
            ok = m & ~np.isnan(real)
            gap = real[ok] - pred[ok]
            out[f"realized_{name}"] = float(real[ok].mean())
            out[f"bias_{name}"] = float(gap.mean())
            out[f"se_{name}"] = float(gap.std() / np.sqrt(max(int(ok.sum()), 1)))
            out[f"n_{name}"] = int(ok.sum())
        return out

    groups = {
        "all": np.ones(len(rows), dtype=bool),
        "4th down: go": (dec == "fourth_down") & (act == "go"),
        "4th down: punt": (dec == "fourth_down") & (act == "punt"),
        "4th down: field goal": (dec == "fourth_down") & (act == "field_goal"),
        "tries: extra point": (dec == "try") & (act == "extra_point"),
        "tries: two-point": (dec == "try") & (act == "two_point"),
        "last 5 min of game": secs <= 300,
    }
    return {
        "season": season,
        "note": "realized = WP model value from the chooser's side; one noisy draw per decision, "
        "so the mean over many decisions is what matters (se is not clustered by game). "
        "Bias = realized minus predicted, in win-probability units.",
        "groups": {k: stat(m) for k, m in groups.items() if m.sum() >= 20},
    }
