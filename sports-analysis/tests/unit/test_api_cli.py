"""API contract tests, CLI/API parity, and CLI golden output (toy models, offline, deterministic)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pyarrow.parquet as pq
import pytest
from fastapi.testclient import TestClient
from test_shortcomings import FIX
from test_values_swings import FakeEP, FakeWP
from toys import toy_kernel, toy_late, toy_models
from typer.testing import CliRunner

from autopsy import cli
from autopsy.analytics import swings
from autopsy.api.app import create_app
from autopsy.core.db import connect
from autopsy.service import Engine, format_timeouts, format_whatif
from autopsy.sim.game import Simulator
from autopsy.sports.nfl.adapters import nflverse as nv

GOLDEN = Path(__file__).parent.parent / "golden"
GID = "nfl:2023_01_DET_KC"


@pytest.fixture(scope="module")
def engine(tmp_path_factory) -> Engine:  # type: ignore[no-untyped-def]
    con = connect()
    nv.load_normalized(
        con, [nv.normalize_game(pq.read_table(FIX / "2023_01_DET_KC.parquet"), "2023_01_DET_KC")]
    )
    swings.build_leverage_table(con, max_season=2023)
    return Engine(
        con=con,
        sim=Simulator(toy_kernel(), toy_models(), toy_late()),
        wp=FakeWP(),
        ep=FakeEP(),
        cache_dir=tmp_path_factory.mktemp("cache"),
        signature="toy",
        param_first=2023,
        param_last=2023,
    )


@pytest.fixture(scope="module")
def client(engine: Engine) -> TestClient:
    return TestClient(create_app(engine))


@pytest.fixture(scope="module")
def decision(engine: Engine) -> dict:  # type: ignore[type-arg]
    ds = engine.fourth_down_decisions(GID)
    assert ds
    return ds[0]


@pytest.fixture(scope="module")
def cli_engine(engine: Engine):  # type: ignore[no-untyped-def]
    mp = pytest.MonkeyPatch()
    mp.setattr(cli, "_engine", lambda db, models_dir, cache_dir=None: engine)
    yield CliRunner()
    mp.undo()


# ------------------------------------------------------------------ contract
def test_openapi_lists_the_contract(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    for p in (
        "/games",
        "/games/{game_id}/wp",
        "/games/{game_id}/key-plays",
        "/games/{game_id}/report",
        "/games/{game_id}/decisions",
        "/whatif",
        "/timeouts",
    ):
        assert p in paths


def test_games_and_wp_series(client: TestClient) -> None:
    games = client.get("/games").json()
    assert games[0]["game_id"] == GID and games[0]["home_team"] == "KC"
    wp = client.get(f"/games/{GID}/wp").json()
    pts = wp["points"]
    assert len(pts) > 100 and all(0 <= p["wp_home_after"] <= 1 for p in pts)
    assert [p["play_index"] for p in pts] == sorted(p["play_index"] for p in pts)
    assert "HOME" in wp["note"]
    assert client.get("/games/2023_01_DET_KC/wp").status_code == 200  # id without prefix


def test_key_plays_and_report(client: TestClient) -> None:
    kp = client.get(f"/games/{GID}/key-plays", params={"top": 5}).json()["plays"]
    assert len(kp) == 5
    assert [abs(p["wpa_home"]) for p in kp] == sorted(
        (abs(p["wpa_home"]) for p in kp), reverse=True
    )
    rep = client.get(f"/games/{GID}/report").json()
    assert {"top_plays", "momentum_runs", "decision_points", "fourth_down_decisions"} <= set(rep)
    assert all(d["judged"] is False for d in rep["decision_points"])
    assert client.get(f"/games/{GID}/key-plays", params={"top": 0}).status_code == 422


def test_unknown_game_is_404_and_bad_input_is_422(client: TestClient, decision) -> None:  # type: ignore[no-untyped-def]
    assert client.get("/games/nfl:nope/wp").status_code == 404
    assert (
        client.post(
            "/whatif", json={"game_id": "nfl:nope", "play": 1, "decision": "go"}
        ).status_code
        == 404
    )
    bad = {"game_id": GID, "play": decision["play_index"], "decision": "kneel"}
    assert client.post("/whatif", json=bad).status_code == 422
    assert client.post("/whatif", json={**bad, "decision": "go", "n": 5}).status_code == 422
    assert client.post("/whatif", json={**bad, "decision": "go", "play": 99999}).status_code == 404


def test_whatif_contract_label_interval_n_and_cache(client: TestClient, decision) -> None:  # type: ignore[no-untyped-def]
    alt = decision["alternatives"][0]
    body = {
        "game_id": GID,
        "play": decision["play_index"],
        "decision": alt,
        "n": 600,
        "seed": 3,
        "param_draws": 2,
    }
    a = client.post("/whatif", json=body)
    assert a.status_code == 200
    a = a.json()
    assert a["n"] == 600 and a["seed"] == 3 and a["param_draws"] == 2
    assert "Model-based estimate" in a["label"] and a["label"] in a["notes"]
    lo, hi = a["headline_interval95"]
    assert lo <= hi and a["param_ci95"] is not None  # parameter interval is the headline
    assert a["headline_interval95"] == a["param_ci95"]
    assert len(a["delta_quantiles"]) == 41 and a["delta_quantiles"] == sorted(a["delta_quantiles"])
    assert a["cached"] is False
    b = client.post("/whatif", json=body).json()
    assert b["cached"] is True
    assert {k: v for k, v in a.items() if k != "cached"} == {
        k: v for k, v in b.items() if k != "cached"
    }
    mc_only = client.post("/whatif", json={**body, "param_draws": 0}).json()
    assert mc_only["param_ci95"] is None and any(
        "Monte Carlo noise only" in n for n in mc_only["notes"]
    )


def test_late_game_what_ifs_carry_the_low_confidence_note(
    engine: Engine, client: TestClient
) -> None:
    late = [
        d
        for d in engine.fourth_down_decisions(GID)
        if d["secs_remaining"] % 1800 <= 180 and d["secs_remaining"] < 1800 + 181
    ]
    if not late:
        pytest.skip("no late 4th-down decision in the fixture game")
    d = late[0]
    body = {
        "game_id": GID,
        "play": d["play_index"],
        "decision": d["alternatives"][0],
        "n": 400,
        "param_draws": 0,
    }
    r = client.post("/whatif", json=body).json()
    assert r["late_game_caveat"] and any("LOW CONFIDENCE" in n for n in r["notes"])


def test_timeouts_contract(client: TestClient) -> None:
    r = client.post("/timeouts", json={"game_id": GID, "n": 500, "param_draws": 0}).json()
    assert r["excluded_from_team_totals"] is True and "Model-based estimate" in r["label"]
    assert len(r["decisions"]) >= 2
    assert all(x["in_team_totals"] is False and x["caveat"] for x in r["decisions"])
    assert any(x["low_confidence"] for x in r["decisions"])
    assert "understate" in r["understated"].lower()


def test_ui_is_served(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and "Game Autopsy" in r.text


# ------------------------------------------------------------------ CLI / API parity
def test_cli_and_api_give_identical_whatif_numbers(
    client: TestClient, cli_engine, decision
) -> None:  # type: ignore[no-untyped-def]
    alt = decision["alternatives"][0]
    args = [
        "whatif",
        GID.removeprefix("nfl:"),
        "--play",
        str(decision["play_index"]),
        "--decision",
        alt,
        "--n",
        "700",
        "--seed",
        "5",
        "--param-draws",
        "2",
    ]
    cli_json = json.loads(cli_engine.invoke(cli.app, [*args, "--json"]).output)
    api = client.post(
        "/whatif",
        json={
            "game_id": GID,
            "play": decision["play_index"],
            "decision": alt,
            "n": 700,
            "seed": 5,
            "param_draws": 2,
        },
    ).json()
    strip = lambda d: {k: v for k, v in d.items() if k != "cached"}
    assert strip(cli_json) == strip(api)
    text = cli_engine.invoke(cli.app, args).output.strip().splitlines()
    assert text == format_whatif(api)


def test_cli_and_api_give_identical_timeout_numbers(client: TestClient, cli_engine) -> None:  # type: ignore[no-untyped-def]
    args = ["timeouts", GID.removeprefix("nfl:"), "--n", "500", "--seed", "1", "--param-draws", "0"]
    cli_json = json.loads(cli_engine.invoke(cli.app, [*args, "--json"]).output)
    api = client.post(
        "/timeouts", json={"game_id": GID, "n": 500, "seed": 1, "param_draws": 0}
    ).json()
    strip = lambda d: {k: v for k, v in d.items() if k != "cached"}
    assert strip(cli_json) == strip(api)
    assert cli_engine.invoke(cli.app, args).output.strip().splitlines() == format_timeouts(api)


# ------------------------------------------------------------------ golden output
def _golden(name: str, text: str) -> None:
    f = GOLDEN / name
    if os.environ.get("UPDATE_GOLDEN") or not f.exists():
        f.write_text(text)
    assert text == f.read_text(), f"{name} changed; rerun with UPDATE_GOLDEN=1 if intended"


def test_golden_whatif(cli_engine, decision) -> None:  # type: ignore[no-untyped-def]
    out = cli_engine.invoke(
        cli.app,
        [
            "whatif",
            "2023_01_DET_KC",
            "--play",
            str(decision["play_index"]),
            "--decision",
            decision["alternatives"][0],
            "--n",
            "800",
            "--seed",
            "7",
            "--param-draws",
            "3",
        ],
    ).output
    _golden("whatif_det_kc.txt", out)


def test_golden_timeouts(cli_engine) -> None:  # type: ignore[no-untyped-def]
    out = cli_engine.invoke(
        cli.app, ["timeouts", "2023_01_DET_KC", "--n", "600", "--seed", "2", "--param-draws", "0"]
    ).output
    _golden("timeouts_det_kc.txt", out)


def test_golden_report(cli_engine) -> None:  # type: ignore[no-untyped-def]
    out = cli_engine.invoke(cli.app, ["report", "2023_01_DET_KC", "--top", "5"]).output
    _golden("report_det_kc.txt", out)


def test_recomputation_without_the_cache_gives_identical_numbers(
    engine: Engine, decision, tmp_path
) -> None:  # type: ignore[no-untyped-def]
    """Parity must not depend on the cache: two cold engines compute the same numbers."""
    from dataclasses import replace

    a = replace(engine, cache_dir=tmp_path / "a", _params={})
    b = replace(engine, cache_dir=tmp_path / "b", _params={})
    args = (GID, decision["play_index"], decision["alternatives"][0], 500, 9, 2)
    ra, rb = a.whatif(*args), b.whatif(*args)
    assert ra["cached"] is False and rb["cached"] is False and ra == rb
    ta, tb = a.timeouts(GID, False, 400, 3, 0), b.timeouts(GID, False, 400, 3, 0)
    assert ta == tb


def test_concurrent_requests_do_not_share_a_busy_connection(client: TestClient) -> None:
    """The UI loads wp, decisions and key plays at once; a shared DuckDB connection used to fail
    with 'connection is busy' (HTTP 500)."""
    from concurrent.futures import ThreadPoolExecutor

    gid = client.get("/games").json()[0]["game_id"]
    paths = ["wp", "key-plays", "decisions", "report"] * 6
    with ThreadPoolExecutor(8) as ex:
        codes = list(ex.map(lambda p: client.get(f"/games/{gid}/{p}").status_code, paths))
    assert set(codes) == {200}
