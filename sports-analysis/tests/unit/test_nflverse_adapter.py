from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from autopsy.core.db import connect
from autopsy.core.schema import PlayKind, Source
from autopsy.ingest.raw_store import RawStore
from autopsy.sports.nfl.adapters import nflverse as nv

FIXTURE = Path(__file__).parent.parent / "fixtures" / "nflverse" / "2023_01_DET_KC.parquet"
GID = "2023_01_DET_KC"


@pytest.fixture(scope="module")
def table() -> pa.Table:
    return pq.read_table(FIXTURE)


@pytest.fixture(scope="module")
def norm(table):
    return nv.normalize_game(table, GID)


def test_counts_and_game(table, norm) -> None:
    game, drives, plays, states = norm
    assert table.num_rows == 179
    assert len(plays) == len(states) == 179
    assert game.game_id == "nfl:2023_01_DET_KC"
    assert (game.home_team, game.away_team, game.season, game.week) == ("KC", "DET", 2023, 1)
    assert (game.home_score, game.away_score) == (20, 21)
    assert drives and [d.drive_index for d in drives] == sorted(d.drive_index for d in drives)
    assert sum(d.plays or 0 for d in drives) <= 179


def test_play_index_contiguous_and_ordered(norm) -> None:
    plays = norm[2]
    assert [p.play_index for p in plays] == list(range(len(plays)))
    ids = [int(p.source_play_id) for p in plays]
    assert ids == sorted(ids)


def test_known_fourth_and_two(norm) -> None:
    _, _, plays, states = norm
    i = next(k for k, p in enumerate(plays) if p.source_play_id == "386")
    p, s = plays[i], states[i]
    assert (p.period, p.clock_seconds, p.game_seconds_remaining) == (1, 567.0, 3267.0)
    assert p.kind == PlayKind.SCRIMMAGE
    assert (p.home_score, p.away_score) == (0, 0)
    assert (s.posteam, s.defteam, s.down, s.ydstogo, s.yardline_100) == ("DET", "KC", 4, 2, 83)
    assert s.fourth_down_converted is True
    assert s.posteam_is_home is False
    assert s.yards_gained == 3.0
    assert s.is_no_play is False


def test_scores_before_play(norm) -> None:
    game, _, plays, _ = norm
    hs = [p.home_score for p in plays]
    as_ = [p.away_score for p in plays]
    assert hs == sorted(hs) and as_ == sorted(as_)
    assert (plays[0].home_score, plays[0].away_score) == (0, 0)
    # DET's first TD (play 621) is not yet in the "before" score; the extra point sees 6.
    by_id = {p.source_play_id: p for p in plays}
    assert by_id["621"].away_score == 0 and by_id["621"].is_scoring
    assert by_id["647"].away_score == 6
    last = plays[-1]
    assert (last.home_score, last.away_score) == (game.home_score, game.away_score) == (20, 21)
    # Score before each scoring play plus its points never exceeds the final score.
    assert all(p.home_score <= 20 and p.away_score <= 21 for p in plays)


def test_spread_home_positive(norm) -> None:
    assert norm[0].pregame_spread_home == 4.0


def test_null_spread_stays_null(table) -> None:
    rows = [{**r, "spread_line": None} for r in table.to_pylist()]
    assert nv.normalize_game(rows, GID)[0].pregame_spread_home is None
    nan_rows = [{**r, "spread_line": float("nan")} for r in table.to_pylist()]
    assert nv.normalize_game(nan_rows, GID)[0].pregame_spread_home is None


def test_period_markers_and_kinds(norm) -> None:
    _, _, plays, states = norm
    markers = [p for p in plays if p.kind == PlayKind.PERIOD_MARKER]
    assert len(markers) == 5
    assert all(p.play_type is None for p in markers)
    assert plays[0].kind == PlayKind.PERIOD_MARKER  # "GAME" row
    kinds = {p.kind for p in plays}
    assert {PlayKind.KICK, PlayKind.SCRIMMAGE, PlayKind.TIMEOUT} <= kinds
    assert sum(p.kind == PlayKind.KICK for p in plays) == 9 + 10 + 2 + 5
    # no_play rows are kept and flagged, never dropped
    no_plays = [s for s in states if s.is_no_play]
    assert len(no_plays) == 16
    for s, p in zip(states, plays, strict=True):
        if s.is_no_play:
            assert p.kind in (PlayKind.TIMEOUT, PlayKind.PENALTY_ONLY, PlayKind.OTHER)


def test_overtime_row(table) -> None:
    rows = table.to_pylist()
    base = next(r for r in rows if r["play_type"] == "pass")
    ot = {**base, "play_id": 9999.0, "qtr": 5.0, "time": "10:00", "game_seconds_remaining": 600.0}
    p = nv.normalize_game([*rows, ot], GID)[2][-1]
    assert p.period == 5
    assert p.game_seconds_remaining is None
    assert p.clock_seconds == 600.0


def test_parse_clock() -> None:
    assert nv.parse_clock("09:27") == 567.0
    assert nv.parse_clock("15:00") == 900.0
    assert nv.parse_clock(None) is None
    assert nv.parse_clock("xx") is None


def test_stale_totals_do_not_decrease_scores() -> None:
    def row(pid, h, a, pt="run"):
        return {
            "game_id": "g",
            "play_id": float(pid),
            "qtr": 1.0,
            "play_type": pt,
            "home_team": "H",
            "away_team": "A",
            "total_home_score": h,
            "total_away_score": a,
        }

    rows = [row(1, 0.0, 0.0), row(2, 0.0, 6.0), row(3, 0.0, 0.0, "no_play"), row(4, 0.0, 7.0)]
    plays = nv.normalize_game(rows, "g")[2]
    assert [p.away_score for p in plays] == [0, 0, 6, 6]


def _dump(con):
    return {
        t: con.execute(f"SELECT * FROM {t} ORDER BY ALL").fetchall()
        for t in ("games", "drives", "plays", "nfl_play_state")
    }


def test_load_idempotent(table) -> None:
    con = connect()
    nv.load_normalized(con, [nv.normalize_game(table, GID)])
    first = _dump(con)
    assert len(first["plays"]) == 179 and len(first["games"]) == 1
    nv.load_normalized(con, [nv.normalize_game(table, GID)])
    assert _dump(con) == first
    assert con.execute("SELECT pregame_spread_home, sport, source FROM games").fetchone() == (
        4.0,
        "nfl",
        "nflverse",
    )


def test_normalize_season_from_bytes_and_path() -> None:
    games = list(nv.normalize_season(FIXTURE.read_bytes()))
    assert [g[0].game_id for g in games] == ["nfl:2023_01_DET_KC"]
    assert len(next(iter(nv.normalize_season(FIXTURE)))[2]) == 179


def test_fetch_season_offline(tmp_path) -> None:
    import httpx

    body = FIXTURE.read_bytes()
    seen: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(str(req.url))
        return httpx.Response(
            200, content=body, headers={"content-type": "application/octet-stream"}
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    con = connect()
    store = RawStore(tmp_path / "raw", con)
    rec = nv.fetch_season(2023, store, cache_dir=tmp_path / "cache", client=client)
    assert seen == [nv.season_url(2023)] and rec.source == Source.NFLVERSE
    assert store.load(rec.payload_id) == body
    nv.fetch_season(2023, store, cache_dir=tmp_path / "cache", client=client)
    assert len(seen) == 1  # second call served from cache


@pytest.mark.network
def test_full_2023_season(tmp_path) -> None:
    con = connect()
    store = RawStore(tmp_path / "raw", con)
    rec = nv.fetch_season(2023, store, cache_dir=tmp_path / "cache")
    games = list(nv.normalize_season(store.load(rec.payload_id), raw_payload_id=rec.payload_id))
    assert len(games) == 285
    assert sum(len(g[2]) for g in games) == 49_665
    nv.load_normalized(con, games)
    assert con.execute("SELECT count(*) FROM plays").fetchone() == (49_665,)
