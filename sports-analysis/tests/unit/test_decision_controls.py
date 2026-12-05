"""Decision-layer controls: WP cache, conversion shrinkage, margin, robust flag, invariances."""

import itertools

import numpy as np
import pyarrow.parquet as pq
import pytest
from test_shortcomings import FIX
from toys import ToyWP, toy_models

from autopsy.core.db import connect
from autopsy.decisions import shortcomings as sc
from autopsy.decisions.cache import CachedWP
from autopsy.decisions.config import DEFAULT, DecisionConfig
from autopsy.decisions.fourth_down import evaluate_fourth_down
from autopsy.decisions.framework import OptionResult, State, compare
from autopsy.decisions.outcomes import conv_cell
from autopsy.sports.nfl.adapters import nflverse as nv


def _X(n: int = 50) -> np.ndarray:
    rng = np.random.default_rng(0)
    X = np.column_stack(
        [
            rng.integers(-14, 14, n),
            rng.integers(100, 3500, n),
            np.ones(n) * 4,
            np.ones(n) * 2,
            rng.integers(5, 95, n),
            np.ones(n) * 3,
            np.ones(n) * 3,
            np.zeros(n),
        ]
    ).astype(float)
    return np.vstack([X, X[:10]])  # duplicates on purpose


def test_cached_wp_matches_the_model_and_persists(tmp_path) -> None:
    wp, X = ToyWP(), _X()
    c = CachedWP(wp, "v1", tmp_path / "c.npz")
    assert np.allclose(c.predict(X), wp.predict(X))
    assert c.misses == len(np.unique(X.astype(np.float32), axis=0))  # duplicates predicted once
    c.save()
    c2 = CachedWP(wp, "v1", tmp_path / "c.npz")
    assert np.allclose(c2.predict(X), wp.predict(X)) and c2.misses == 0
    c3 = CachedWP(wp, "other-model", tmp_path / "c.npz")
    c3.predict(X[:5])
    assert c3.misses > 0  # a different model version never reuses another version's values


def test_cached_decisions_are_identical_to_uncached() -> None:
    wp, om = ToyWP(), toy_models()
    s = State(-3, 1500, 4, 2, 45)
    a = evaluate_fourth_down(s, wp, om, K=60, seed=5)
    b = evaluate_fourth_down(s, CachedWP(wp, "t"), om, K=60, seed=5)
    assert {k: v.mean for k, v in a.items()} == pytest.approx({k: v.mean for k, v in b.items()})


def test_shrinkage_moves_thin_cells_toward_the_prior_and_leaves_thick_cells() -> None:
    om = toy_models()
    thin, thick = conv_cell(1, 75), conv_cell(1, 30)
    om.cell_n4 = {thin: 50, thick: 5000}
    om.cell_p3 = {thin: 0.55, thick: 0.55}
    raw_thin = float(om.conv_prob(1, 75, None, 0.0))
    raw_thick = float(om.conv_prob(1, 30, None, 0.0))
    assert float(om.conv_prob(1, 75, None, 300.0)) == pytest.approx(
        (50 * raw_thin + 300 * 0.55) / 350
    )
    assert abs(float(om.conv_prob(1, 75, None, 300.0)) - 0.55) < abs(raw_thin - 0.55)
    assert (
        abs(float(om.conv_prob(1, 30, None, 300.0)) - raw_thick)
        < 0.02 * abs(raw_thick - 0.55) + 0.02
    )
    # more prior strength never moves a cell away from the prior
    ps = [float(om.conv_prob(1, 75, None, k)) for k in (0, 100, 300, 900)]
    assert all(abs(a - 0.55) >= abs(b - 0.55) for a, b in itertools.pairwise(ps))


def _opt(name: str, mean: float, spread: float = 0.002) -> OptionResult:
    d = mean + spread * np.random.default_rng(len(name)).standard_normal(400)
    return OptionResult(name, float(d.mean()), 0, 0, d)


def test_margin_below_threshold_is_within_noise() -> None:
    small = {"go": _opt("go", 0.50), "punt": _opt("punt", 0.50 - 0.012)}  # 1.2 pt, tight interval
    big = {"go": _opt("go", 0.50), "punt": _opt("punt", 0.50 - 0.030)}
    assert compare(small, "punt", DEFAULT.min_margin).verdict == "within_noise"
    assert compare(small, "punt", 0.01).verdict == "clear_mistake"  # the old 1-point floor
    assert compare(big, "punt", DEFAULT.min_margin).verdict == "clear_mistake"


def test_extrapolated_region_is_own_half_short_yardage() -> None:
    cfg = DecisionConfig()
    assert cfg.extrapolated(75, 1) and cfg.extrapolated(60, 4)
    assert not cfg.extrapolated(50, 1) and not cfg.extrapolated(75, 8)


def test_robust_flag_is_stored_and_headline_excludes_nonrobust() -> None:
    con = connect()
    nv.load_normalized(
        con, [nv.normalize_game(pq.read_table(FIX / "2023_01_DET_KC.parquet"), "2023_01_DET_KC")]
    )
    sc.evaluate_decisions(con, ToyWP(), toy_models(), 2023, 2023, K=60)
    con.execute("UPDATE decision_evals SET robust = FALSE WHERE verdict = 'clear_mistake'")
    for t in sc.team_table(con, 2023):
        assert t["clear"] == 0 and t["clear_cost"] == 0
        assert t["decisions"] == t["optimal"] + t["clear"] + t["lowconf"] + t["noise"]
    assert sc.team_missed(con, "DET", 2023) == []


def test_team_swap_invariance() -> None:
    """Relabel home <-> away everywhere: every verdict is identical with teams swapped."""

    def build(swap: bool):
        con = connect()
        nv.load_normalized(
            con,
            [nv.normalize_game(pq.read_table(FIX / "2023_01_DET_KC.parquet"), "2023_01_DET_KC")],
        )
        if swap:
            con.execute(
                "UPDATE games SET home_team = away_team, away_team = home_team,"
                " home_score = away_score, away_score = home_score"
            )
            con.execute("UPDATE plays SET home_score = away_score, away_score = home_score")
            con.execute("UPDATE nfl_play_state SET posteam_is_home = NOT posteam_is_home")
        sc.evaluate_decisions(con, ToyWP(), toy_models(), 2023, 2023, K=60)
        return {
            (g, i): (team, best, verdict, round(cost, 9))
            for g, i, team, best, verdict, cost in con.execute(
                "SELECT game_id, play_index, team, best, verdict, cost FROM decision_evals"
            ).fetchall()
        }

    a, b = build(False), build(True)
    assert a.keys() == b.keys() and len(a) > 10
    for k in a:
        assert a[k][1:] == b[k][1:]  # same best option, verdict, cost
    assert {v[0] for v in a.values()} == {v[0] for v in b.values()}  # same two teams either way


def test_interval_coverage_on_a_known_probability() -> None:
    """Simulate histories from a KNOWN conversion curve, refit, and check that the 95% interval
    from the posterior draws covers the true probability about 95% of the time."""
    from autopsy.decisions.outcomes import conv_features, fit_logistic

    beta_true = np.array([0.9, -0.85, 0.2, -0.1])
    rng = np.random.default_rng(7)
    probe = conv_features(np.array([2.0]), np.array([60.0]), np.array([True]))
    p_true = float(1 / (1 + np.exp(-(probe @ beta_true)))[0])
    hits, trials = 0, 200
    for _ in range(trials):
        n = 400
        ytg = rng.integers(1, 11, n).astype(float)
        yl = rng.uniform(5, 95, n)
        is4 = rng.random(n) < 0.3
        X = conv_features(ytg, yl, is4)
        y = (rng.random(n) < 1 / (1 + np.exp(-(X @ beta_true)))).astype(float)
        post = fit_logistic(X, y)
        draws = post.p(probe, post.draw(400, rng))[0]
        lo, hi = np.percentile(draws, [2.5, 97.5])
        hits += lo <= p_true <= hi
    assert 0.90 <= hits / trials <= 0.99
