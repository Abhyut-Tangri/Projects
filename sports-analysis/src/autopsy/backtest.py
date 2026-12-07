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
    """Predicted E[WP] of the option actually chosen vs the WP model's value right after the real
    play, from the chooser's side. Bias = realized minus predicted (points of win probability)."""
    q = """
    SELECT e.decision, e.actual, e.wp_actual, e.verdict, e.ytg, e.score_diff,
           e.secs, s.posteam_is_home, v.wp_home_after
    FROM decision_evals e
    JOIN games g USING (game_id)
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
    home = np.array([bool(r[7]) for r in rows])
    after_home = np.array([r[8] for r in rows], dtype=float)
    # the value right after the play, from the chooser's side; after a punt/kick/turnover the
    # chooser's side is still the original posteam
    realized = np.where(home, after_home, 1.0 - after_home)
    gap = realized - pred
    secs = np.array([r[6] for r in rows], dtype=float)

    def stat(m: np.ndarray) -> dict[str, float]:
        n = int(m.sum())
        return {
            "n": n,
            "predicted": float(pred[m].mean()),
            "realized": float(realized[m].mean()),
            "bias_realized_minus_predicted": float(gap[m].mean()),
            "se": float(gap[m].std() / np.sqrt(n)),
        }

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
        "note": "realized = WP model value right after the real play; one noisy draw per decision, "
        "so the mean over many decisions is what matters (se is not clustered by game)",
        "groups": {k: stat(m) for k, m in groups.items() if m.sum() >= 20},
    }
