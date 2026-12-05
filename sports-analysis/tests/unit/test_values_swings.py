from pathlib import Path
from typing import ClassVar

import numpy as np
import pyarrow.parquet as pq
import pytest

from autopsy.analytics import swings
from autopsy.analytics.ep_model import CLASS_NAMES, next_score_labels
from autopsy.analytics.rows import load_rows
from autopsy.analytics.values import compute_values, write_values
from autopsy.core.db import connect
from autopsy.sports.nfl.adapters import nflverse as nv

FIX = Path(__file__).parent.parent / "fixtures" / "nflverse"


class FakeWP:
    """Monotone toy model: logistic in lead, sharpening as time runs out."""

    meta: ClassVar[dict[str, str]] = {"version": "fake"}

    def predict(self, X: np.ndarray) -> np.ndarray:
        scale = 0.05 + 0.4 * (1 - X[:, 1] / 3600)
        return np.clip(1 / (1 + np.exp(-scale * X[:, 0])), 1e-4, 1 - 1e-4)


class FakeEP:
    pat_ep, conv_ep = 0.95, 0.9
    meta: ClassVar[dict[str, str]] = {"version": "fake"}

    def ep(self, X: np.ndarray) -> np.ndarray:
        return (100 - X[:, 5]) / 100 * 5 - 1  # closer to opp end zone => more points


def _load(*names):
    con = connect()
    for name, gid in names:
        nv.load_normalized(con, [nv.normalize_game(pq.read_table(FIX / name), gid)])
    return con


@pytest.fixture(scope="module")
def det_kc():
    con = _load(("2023_01_DET_KC.parquet", "2023_01_DET_KC"))
    r = load_rows(con, 2023, 2023)
    vals = compute_values(r, FakeWP(), FakeEP())
    write_values(con, r, vals, "fake", "fake")
    swings.build_leverage_table(con, max_season=2023)
    return con, r, vals


def test_wpa_and_epa_telescope_to_game_result(det_kc) -> None:
    _, r, v = det_kc
    ok = r.valid
    wpa, epa = v["wpa_home"][ok], v["epa_home"][ok]
    assert not np.isnan(wpa).any() and not np.isnan(epa).any()
    wp0 = v["wp_home_before"][ok][0]
    assert wpa.sum() == pytest.approx(0.0 - wp0)  # DET (away) won 21-20 -> home WP ends at 0
    phi0 = v["ep_home_before"][ok][0] + (r.home_score[ok][0] - r.away_score[ok][0])
    assert epa.sum() == pytest.approx((20 - 21) - phi0)  # EP value ends at final margin


def test_overtime_game_ends_regulation_at_half(tmp_path) -> None:
    con = _load(("2023_01_BUF_NYJ_ot.parquet", "2023_01_BUF_NYJ"))
    r = load_rows(con, 2023, 2023)
    v = compute_values(r, FakeWP(), FakeEP())
    ok = r.valid
    assert v["wp_home_after"][ok][-1] == 0.5  # tied at end of regulation
    assert np.isnan(v["wpa_home"][r.period >= 5]).all()  # OT plays get no values


def test_not_final_game_leaves_last_play_open(det_kc) -> None:
    _, r, _ = det_kc
    live = type(r)(**{**r.__dict__, "is_final": np.zeros(len(r), dtype=bool)})
    v = compute_values(live, FakeWP(), FakeEP())
    assert np.isnan(v["wpa_home"][r.valid][-1])
    assert not np.isnan(v["wpa_home"][r.valid][:-1]).any()


def test_next_score_labels_on_real_game(det_kc) -> None:
    _, r, _ = det_kc
    y = next_score_labels(r)
    names = [CLASS_NAMES[c] for c in y[y >= 0]]
    assert {"off_td", "def_td", "off_fg", "no_score"} <= set(names)
    first_scrimmage = int(np.flatnonzero(y >= 0)[0])
    assert CLASS_NAMES[y[first_scrimmage]] in ("def_td", "off_td")  # someone scores first: a TD
    assert (y[r.kind == "period_marker"] == -1).all()
    assert (y[r.play_type == "extra_point"] == -1).all()


def test_top_plays_sorted_and_attributed(det_kc) -> None:
    con, _, _ = det_kc
    top = swings.top_plays(con, "nfl:2023_01_DET_KC", 5)
    mags = [abs(t["wpa_home"]) for t in top]
    assert mags == sorted(mags, reverse=True) and len(top) == 5
    for t in top:
        assert t["team_benefited"] == (t["home_team"] if t["wpa_home"] > 0 else t["away_team"])


def test_decision_points_cover_fourth_downs(det_kc) -> None:
    con, _, _ = det_kc
    dps = swings.decision_points(con, "nfl:2023_01_DET_KC")
    kinds = {d["decision"] for d in dps}
    assert "fourth_down" in kinds and "clock" in kinds  # DET kneeled at the end
    fourth = [d for d in dps if d["decision"] == "fourth_down"]
    assert {d["actual"] for d in fourth} <= {"go", "punt", "field_goal"}
    assert any(d["actual"] == "go" and d["ydstogo"] == 2 for d in fourth)  # the famous 4th&2


def test_momentum_params_gate_runs(det_kc) -> None:
    con, _, _ = det_kc
    loose = swings.momentum_runs(con, "nfl:2023_01_DET_KC", swings.MomentumParams(2, 0.0, 0.05))
    strict = swings.momentum_runs(con, "nfl:2023_01_DET_KC", swings.MomentumParams(3, 0.01, 0.99))
    assert len(loose) >= 1 and strict == []
