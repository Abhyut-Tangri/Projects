from pathlib import Path

import pyarrow.parquet as pq
import pytest
from toys import ToyWP, toy_models

from autopsy.analytics.rows import load_rows
from autopsy.core.db import connect
from autopsy.decisions import shortcomings as sc
from autopsy.sports.nfl.adapters import nflverse as nv

FIX = Path(__file__).parent.parent / "fixtures" / "nflverse"


@pytest.fixture(scope="module")
def con():
    c = connect()
    nv.load_normalized(
        c, [nv.normalize_game(pq.read_table(FIX / "2023_01_DET_KC.parquet"), "2023_01_DET_KC")]
    )
    return c


def test_find_decisions_covers_the_game(con) -> None:
    r = load_rows(con, 2023, 2023)
    ds = sc.find_decisions(r)
    kinds = {(d.kind, d.actual) for d in ds}
    assert ("fourth_down", "go") in kinds and ("fourth_down", "punt") in kinds
    assert ("fourth_down", "field_goal") in kinds and ("try", "extra_point") in kinds
    assert all(d.state.secs >= sc.MIN_SECS for d in ds)
    assert all(d.state.ytg <= sc.MAX_YTG for d in ds if d.kind == "fourth_down")
    # the famous DET 4th & 2 at KC 45 late in the 4th is found and read correctly
    famous = [
        d
        for d in ds
        if d.kind == "fourth_down" and d.state.ytg == 2 and d.state.yl == 45 and d.state.secs < 200
    ]
    assert (
        len(famous) == 1 and famous[0].actual == "go" and famous[0].state.score_diff == 1
    )  # DET led 21-20


def test_no_kneels_spikes_or_penalty_replays_are_decisions(con) -> None:
    r = load_rows(con, 2023, 2023)
    for d in sc.find_decisions(r):
        assert r.play_type[d.row] not in ("qb_kneel", "qb_spike", "no_play")


def test_evaluate_store_and_rank(con) -> None:
    n = sc.evaluate_decisions(con, ToyWP(), toy_models(), 2023, 2023, K=60)
    assert n > 10
    again = sc.evaluate_decisions(con, ToyWP(), toy_models(), 2023, 2023, K=60)
    assert again == n
    assert con.execute("SELECT count(*) FROM decision_evals").fetchone() == (n,)  # idempotent
    rows = con.execute("SELECT cost, verdict, actual, best FROM decision_evals").fetchall()
    assert all(c >= 0 for c, *_ in rows)
    assert all((c == 0) == (v == "optimal") for c, v, *_ in rows)
    assert all((v == "optimal") == (a == b) for _, v, a, b in rows)
    table = sc.team_table(con, 2023)
    assert {t["team"] for t in table} == {"DET", "KC"}
    for t in table:
        assert t["decisions"] == t["optimal"] + t["clear"] + t["lowconf"] + t["noise"]
        assert t["clear_cost"] <= t["all_gaps"] + 1e-12
    missed = sc.team_missed(con, "DET", 2023)
    assert all(m["verdict"] == "clear_mistake" for m in missed)
    assert [m["cost"] for m in missed] == sorted((m["cost"] for m in missed), reverse=True)
