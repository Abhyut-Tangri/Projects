from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from autopsy.analytics.features import FEATURE_NAMES, load_dataset, to_home_wp
from autopsy.analytics.wp_model import (
    PlattCalibrator,
    WPModel,
    calibration_slope_intercept,
    reliability,
)
from autopsy.core.db import connect
from autopsy.sports.nfl.adapters import nflverse as nv

FIX = Path(__file__).parent.parent / "fixtures" / "nflverse"
MODEL = Path(__file__).parent.parent.parent / "data" / "models" / "wp_v2.joblib"


@pytest.fixture(scope="module")
def ds():
    con = connect()
    for name, gid in (
        ("2023_01_DET_KC", "2023_01_DET_KC"),
        ("2023_01_BUF_NYJ_ot", "2023_01_BUF_NYJ"),
    ):
        nv.load_normalized(con, [nv.normalize_game(pq.read_table(FIX / f"{name}.parquet"), gid)])
    return load_dataset(con, 2023, 2023)


def test_dataset_scope_and_labels(ds) -> None:
    assert ds.X.shape[1] == len(FEATURE_NAMES)
    assert set(np.unique(ds.season)) == {2023}
    assert (ds.X[:, 1] >= 0).all() and (ds.X[:, 1] <= 3600).all()  # regulation clock only
    # DET (away) won 21-20; BUF (away) beat NYJ in OT, so label is the final winner
    det = ds.subset(ds.game_id == "nfl:2023_01_DET_KC")
    assert len(det) > 100
    assert (det.y[~det.posteam_is_home] == 1).all()  # DET possessions: won
    assert (det.y[det.posteam_is_home] == 0).all()  # KC possessions: lost


def test_score_diff_is_posteam_relative(ds) -> None:
    det = ds.subset(ds.game_id == "nfl:2023_01_DET_KC")
    last = det.X[-1]
    assert abs(last[0]) <= 3  # one-score game at the end of regulation


def test_to_home_wp_flips_for_away_possession() -> None:
    p = np.array([0.8, 0.8])
    assert list(to_home_wp(p, np.array([True, False]))) == pytest.approx([0.8, 0.2])


def test_platt_and_slope_on_perfect_probs() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    slope, intercept = calibration_slope_intercept(p, y)
    assert slope == pytest.approx(1.0, abs=0.08) and intercept == pytest.approx(0, abs=0.08)
    cal = PlattCalibrator().fit(p, y)
    assert cal.predict(np.array([0.2, 0.8])) == pytest.approx([0.2, 0.8], abs=0.03)
    assert sum(b["n"] for b in reliability(p, y)) == p.size


@pytest.mark.skipif(not MODEL.exists(), reason="trained model not present")
@pytest.mark.slow
def test_trained_model_sanity() -> None:
    m = WPModel.load(MODEL)

    def x(diff, secs, down=1, ydstogo=10, yl=75, to=3, dto=3, r2=0):
        return np.array([[diff, secs, down, ydstogo, yl, to, dto, r2]], dtype=float)

    assert m.predict(x(0, 3600))[0] == pytest.approx(0.5, abs=0.1)
    assert m.predict(x(14, 600))[0] > 0.9
    assert m.predict(x(-14, 600))[0] < 0.1
    # monotone in lead and field position (constraints), holding the rest fixed
    leads = [m.predict(x(d, 1500))[0] for d in (-10, -3, 0, 3, 10)]
    assert leads == sorted(leads)
    pos = [m.predict(x(0, 1500, yl=y))[0] for y in (90, 60, 30, 5)]
    assert pos == sorted(pos)
    p = m.predict(np.vstack([x(3, t) for t in range(0, 3600, 120)]))
    assert ((p > 0) & (p < 1)).all()


@pytest.mark.skipif(not MODEL.exists(), reason="trained model not present")
def test_wp_is_smooth_in_the_score_margin() -> None:
    """Regression test for jagged steps (v1 jumped 8 points between tied and +1 early on)."""
    m = WPModel.load(MODEL)
    limits = {3300: 5.0, 1800: 6.0, 600: 8.0}  # max win-prob points per 1-point change in margin
    for secs, limit in limits.items():
        d = np.arange(-10, 11, dtype=float)
        n = len(d)
        X = np.column_stack(
            [
                d,
                np.full(n, secs),
                np.ones(n),
                np.full(n, 10),
                np.full(n, 75),
                np.full(n, 3),
                np.full(n, 3),
                np.zeros(n),
            ]
        )
        steps = np.diff(m.predict(X)) * 100
        assert (steps >= -1e-9).all()  # monotone in the lead
        assert steps.max() < limit, (secs, steps.max())
