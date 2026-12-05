import numpy as np
import pyarrow.parquet as pq
import pytest
from test_shortcomings import FIX
from toys import toy_kernel, toy_models

from autopsy.core.db import connect
from autopsy.decisions.framework import State
from autopsy.sim.game import Simulator
from autopsy.sim.kernel import fit_kernel, mode_of, ytg_bin, zone_bin
from autopsy.sim.whatif import whatif
from autopsy.sports.nfl.adapters import nflverse as nv


@pytest.fixture(scope="module")
def sim() -> Simulator:
    return Simulator(toy_kernel(), toy_models())


def test_bins_and_modes() -> None:
    assert list(ytg_bin(np.array([1.0, 2, 3, 5, 9, 14, 30]))) == [0, 1, 2, 3, 4, 5, 6]
    assert list(zone_bin(np.array([5.0, 15, 30, 55, 70, 95]))) == [0, 1, 2, 3, 4, 5]
    # late in the half: behind -> 1, ahead -> 2, tied or early -> 0
    m = mode_of(np.array([-3.0, 3.0, 0.0, -3.0]), np.array([200.0, 200.0, 200.0, 1000.0]))
    assert list(m) == [1, 2, 0, 0]
    # 1st half clock (secs > 1800) is measured to halftime
    assert mode_of(np.array([-3.0]), np.array([2000.0]))[0] == 1


def test_same_seed_same_result_and_seed_matters(sim) -> None:
    s = State(0, 1800, 1, 10, 75)
    a, b = sim.run(s, n=500, seed=4), sim.run(s, n=500, seed=4)
    assert np.array_equal(a.win, b.win) and np.array_equal(a.final_diff, b.final_diff)
    assert not np.array_equal(a.final_diff, sim.run(s, n=500, seed=5).final_diff)


def test_more_lead_means_more_wins_and_the_clock_ends_games(sim) -> None:
    wps = [sim.run(State(d, 1500, 1, 10, 70), n=1500, seed=1).wp for d in (-14, -7, 0, 7, 14)]
    assert wps == sorted(wps) and wps[0] < 0.35 and wps[-1] > 0.65
    done = sim.run(State(3, 0.5, 1, 10, 50), n=200, seed=0)
    assert (done.win == 1.0).all()  # essentially no time left: the lead holds
    assert (sim.run(State(0, 3600, 1, 10, 75, rec2h=False), n=300, seed=2).plays > 40).all()


def test_forced_first_play_is_applied(sim) -> None:
    s = State(0, 10, 4, 5, 10)  # 4th & 5 from the 10 with 10 seconds left, tied
    kick = sim.run(s, n=800, seed=3, first="field_goal").wp  # 27-yard kick wins it
    punt = sim.run(s, n=800, seed=3, first="punt").wp
    assert kick > 0.9 and punt < 0.7 and kick > punt


def test_points_and_margin_are_consistent(sim) -> None:
    r = sim.run(State(0, 3000, 1, 10, 60), n=800, seed=7)
    assert (r.points >= 0).all() and (np.abs(r.final_diff) <= r.points).all()
    assert r.points.mean() > 5  # scoring happens


def test_whatif_identity_determinism_and_interval(sim) -> None:
    con = connect()
    nv.load_normalized(
        con, [nv.normalize_game(pq.read_table(FIX / "2023_01_DET_KC.parquet"), "2023_01_DET_KC")]
    )
    gid = con.execute("SELECT game_id FROM games").fetchone()[0]
    r = con.execute(
        "SELECT p.play_index FROM plays p JOIN nfl_play_state s USING (game_id, play_index) "
        "WHERE s.down = 4 AND p.play_type = 'punt' AND p.game_seconds_remaining > 600 LIMIT 1"
    ).fetchone()
    assert r is not None
    same = whatif(con, sim, gid, r[0], "punt", n=400, seed=1, n_boot=200)
    assert same.delta == 0.0 and same.delta_ci95 == (0.0, 0.0)  # the choice they made: no change
    a = whatif(con, sim, gid, r[0], "go", n=400, seed=1, n_boot=200)
    b = whatif(con, sim, gid, r[0], "go", n=400, seed=1, n_boot=200)
    assert a == b
    assert a.delta_ci95[0] <= a.delta_ci80[0] <= a.delta <= a.delta_ci80[1] <= a.delta_ci95[1]
    wide = whatif(con, sim, gid, r[0], "go", n=100, seed=1, n_boot=200)
    assert (wide.delta_ci95[1] - wide.delta_ci95[0]) > (a.delta_ci95[1] - a.delta_ci95[0]) * 1.3
    with pytest.raises(ValueError):
        whatif(con, sim, gid, 1, "go")


def test_fit_kernel_needs_real_history_but_runs_on_a_fixture() -> None:
    from autopsy.analytics.rows import load_rows

    con = connect()
    nv.load_normalized(
        con, [nv.normalize_game(pq.read_table(FIX / "2023_01_DET_KC.parquet"), "2023_01_DET_KC")]
    )
    k = fit_kernel(load_rows(con, 2023, 2023), max_season=2023)
    assert k.meta["n_plays"] > 50
    assert np.allclose(k.policy.sum(axis=3), 1.0)
    assert (k.length > 0).all()  # every cell falls back to something usable


@pytest.mark.slow
def test_fitted_simulator_tracks_the_wp_model_on_real_states() -> None:
    from pathlib import Path

    import duckdb

    from autopsy.analytics.wp_model import WPModel
    from autopsy.decisions.outcomes import OutcomeModels
    from autopsy.sim.kernel import Kernel
    from autopsy.sim.validate import validate

    models = Path(__file__).parent.parent.parent / "data" / "models"
    db = Path(__file__).parent.parent.parent / "data" / "autopsy.duckdb"
    if not (models / "kernel_v1.joblib").exists() or not db.exists():
        pytest.skip("fitted models / database absent")
    sim = Simulator(
        Kernel.load(models / "kernel_v1.joblib"), OutcomeModels.load(models / "outcomes_v2.joblib")
    )
    res = validate(
        duckdb.connect(str(db), read_only=True),
        sim,
        WPModel.load(models / "wp_v2.joblib"),
        n_states=150,
        trials=600,
    )
    st = res["states"]
    assert st["corr_sim_vs_wp"] > 0.97 and abs(st["mean_bias_sim_minus_wp"]) < 0.02
    assert abs(res["sim_games"]["total_points_mean"] - res["real"]["total_points_mean"]) < 3.0


def test_parameter_draws_vary_and_widen_the_whatif_interval(sim) -> None:
    from autopsy.analytics.rows import load_rows
    from autopsy.sim.uncertainty import bootstrap_params, resample_games

    con = connect()
    nv.load_normalized(
        con, [nv.normalize_game(pq.read_table(FIX / "2023_01_DET_KC.parquet"), "2023_01_DET_KC")]
    )
    r = load_rows(con, 2023, 2023)
    boot = resample_games(r, np.random.default_rng(0))  # one game: resampled copy has same size
    assert len(boot) == len(r) and boot.games()[-1][1] == len(r)

    om = toy_models()
    draws = bootstrap_params(con, om, 4, seed=3, first=2023, last=2023)
    fgs = {tuple(np.round(o.fg.beta, 6)) for _, o in draws}
    assert len(draws) == 4 and len(fgs) == 4  # field-goal curve differs draw to draw
    assert len({o.p_xp for _, o in draws}) == 4

    gid = con.execute("SELECT game_id FROM games").fetchone()[0]
    pi = con.execute(
        "SELECT p.play_index FROM plays p JOIN nfl_play_state s USING (game_id, play_index) "
        "WHERE s.down = 4 AND p.play_type = 'punt' AND p.game_seconds_remaining > 600 LIMIT 1"
    ).fetchone()[0]
    res = whatif(con, sim, gid, pi, "go", n=300, seed=1, n_boot=100, params=draws, n_draw=300)
    again = whatif(con, sim, gid, pi, "go", n=300, seed=1, n_boot=100, params=draws, n_draw=300)
    assert res == again and res.param_draws == 4
    assert res.param_ci95 is not None and res.param_sd is not None and res.param_sd >= 0
    assert res.param_ci95[0] <= res.param_mean <= res.param_ci95[1]  # type: ignore[operator]
    plain = whatif(con, sim, gid, pi, "go", n=300, seed=1, n_boot=100)
    assert plain.param_ci95 is None and plain.param_draws == 0
