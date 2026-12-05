import json
from pathlib import Path

import pyarrow.parquet as pq
from typer.testing import CliRunner

from autopsy.cli import app
from autopsy.core.db import connect
from autopsy.ingest.poller import poll_game
from autopsy.ingest.raw_store import RawStore
from autopsy.ingest.replay import ReplayFetcher
from autopsy.sports.nfl.adapters import nflverse as nv
from autopsy.sports.nfl.adapters.espn_live import normalize_summary

FIX = Path(__file__).parent.parent / "fixtures"
ESPN = json.loads((FIX / "espn" / "summary_401671889_trimmed.json").read_text())
GID = "nfl:espn_401671889"


def _replay(tmp_path, **kw):
    con = connect()
    store = RawStore(tmp_path / "raw", con)
    rf = ReplayFetcher(ESPN, **kw)
    res = poll_game("401671889", rf, store, con, lambda s: None, interval_jitter=0.0)
    return con, rf, res


def test_replay_converges_to_full_recording(tmp_path) -> None:
    con, rf, res = _replay(tmp_path, step=15)
    assert rf.calls > 2 and res.polls == rf.calls
    _, _, plays, _ = normalize_summary(ESPN, "x")
    got = con.execute(
        "SELECT source_play_id FROM plays WHERE game_id=? ORDER BY play_index", [GID]
    ).fetchall()
    assert [g[0] for g in got] == [p.source_play_id for p in plays]
    assert con.execute("SELECT count(*) FROM plays WHERE is_deleted").fetchone() == (0,)


def test_rescinded_play_is_tombstoned_not_dropped(tmp_path) -> None:
    dropped: dict[str, str] = {}

    def revise(snap, i):
        if i == 0:
            ids = [pl["id"] for d in snap["drives"]["previous"] for pl in d["plays"]]
            dropped["id"] = ids[3]  # exists in the first snapshot, absent afterwards
        else:  # every later snapshot omits it (rescinded)
            for d in snap["drives"]["previous"]:
                d["plays"] = [pl for pl in d["plays"] if pl["id"] != dropped["id"]]
        return snap

    con, _, _ = _replay(tmp_path, step=15, revise=revise)
    row = con.execute(
        "SELECT is_deleted FROM plays WHERE game_id=? AND source_play_id=?",
        [GID, dropped["id"]],
    ).fetchone()
    assert row == (True,)


def test_overtime_fixture_maps_period_five() -> None:
    table = pq.read_table(FIX / "nflverse" / "2023_01_BUF_NYJ_ot.parquet")
    game, _, plays, _ = nv.normalize_game(table, "2023_01_BUF_NYJ")
    ot = [p for p in plays if p.period == 5]
    assert len(ot) >= 7
    assert all(p.game_seconds_remaining is None for p in ot if p.clock_seconds is not None)
    assert game.game_id == "nfl:2023_01_BUF_NYJ"


def test_cli_ingest_is_idempotent(tmp_path, monkeypatch) -> None:
    src = FIX / "nflverse" / "2023_01_DET_KC.parquet"
    monkeypatch.setattr(
        nv, "download_bytes", lambda url, client=None: (src.read_bytes(), None, 200)
    )
    args = [
        "ingest",
        "2023_01_DET_KC",
        "--db",
        str(tmp_path / "a.duckdb"),
        "--data-dir",
        str(tmp_path),
    ]
    snaps = []
    for _ in range(2):
        r = CliRunner().invoke(app, args)
        assert r.exit_code == 0, r.output
        con = connect(tmp_path / "a.duckdb")
        snaps.append(con.execute("SELECT * FROM plays ORDER BY play_index").fetchall())
        con.close()
    assert snaps[0] == snaps[1] and len(snaps[0]) == 179
    bad = CliRunner().invoke(
        app,
        [
            "ingest",
            "2023_01_XXX_YYY",
            "--db",
            str(tmp_path / "a.duckdb"),
            "--data-dir",
            str(tmp_path),
        ],
    )
    assert bad.exit_code == 1
