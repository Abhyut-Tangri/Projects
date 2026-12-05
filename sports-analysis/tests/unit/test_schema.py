import pytest
from pydantic import ValidationError

from autopsy.core.db import connect
from autopsy.core.schema import Game, GameStatus, Play, PlayKind, Source, Sport
from autopsy.sports.nfl.schema import NflPlayState


def _game() -> Game:
    return Game(
        game_id="nfl:2023_01_DET_KC",
        sport=Sport.NFL,
        source=Source.NFLVERSE,
        source_game_id="2023_01_DET_KC",
        season=2023,
        week=1,
        season_type="REG",
        home_team="KC",
        away_team="DET",
        home_score=20,
        away_score=21,
        pregame_spread_home=4.0,
    )


def _play(i: int = 0) -> Play:
    return Play(
        game_id="nfl:2023_01_DET_KC",
        play_index=i,
        source_play_id="386",
        period=1,
        clock_seconds=567.0,
        kind=PlayKind.SCRIMMAGE,
        play_type="run",
    )


def test_models_are_frozen_and_strict() -> None:
    p = _play()
    with pytest.raises(ValidationError):
        p.period = 2  # type: ignore[misc]
    with pytest.raises(ValidationError):
        Play(game_id="x", play_index=0, source_play_id="1", period=1, kind=PlayKind.OTHER, bogus=1)  # type: ignore[call-arg]


def test_spread_unknown_stays_none() -> None:
    g = _game().model_copy(update={"pregame_spread_home": None})
    assert g.pregame_spread_home is None


def test_ddl_roundtrip_matches_models() -> None:
    con = connect()
    g, p = _game(), _play()
    s = NflPlayState(
        game_id=p.game_id, play_index=0, posteam="DET", down=4, ydstogo=2, yardline_100=83
    )
    for table, row in (("games", g), ("plays", p), ("nfl_play_state", s)):
        data = row.model_dump(mode="python")
        cols = ", ".join(data)
        marks = ", ".join("?" for _ in data)
        con.execute(f"INSERT INTO {table} ({cols}) VALUES ({marks})", list(data.values()))
    assert con.execute("SELECT count(*) FROM plays").fetchone() == (1,)
    assert con.execute("SELECT down FROM nfl_play_state").fetchone() == (4,)
    assert g.status is GameStatus.FINAL


def test_primary_key_blocks_duplicate_plays() -> None:
    import duckdb

    con = connect()
    data = _play().model_dump(mode="python")
    q = f"INSERT INTO plays ({', '.join(data)}) VALUES ({', '.join('?' for _ in data)})"
    con.execute(q, list(data.values()))
    with pytest.raises(duckdb.ConstraintException):
        con.execute(q, list(data.values()))
