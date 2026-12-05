"""nflverse play-by-play adapter: parquet -> canonical Game/Drive/Play/NflPlayState.

Quirks handled here (verified on 2023, see docs/source-eval-nflverse.md):
- IDs and flags are floats; cast on ingest.
- ``total_home_score`` / ``total_away_score`` are scores AFTER the play, and are stale on some
  non-play rows (e.g. timeouts after a touchdown). Scores BEFORE a play are therefore the running
  maximum of the totals over strictly earlier rows (starting 0-0); this is monotone by
  construction and matched ``posteam_score``/``defteam_score`` on all but 3 of ~47k rows in 2023.
- ``spread_line`` is home-positive; missing stays None (nflfastR would silently use 1.5).
- Overtime clock is not a continuation of regulation, so ``game_seconds_remaining`` is None there.
"""

from __future__ import annotations

import io
import math
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]

from autopsy.core.schema import (
    Drive,
    Game,
    GameStatus,
    Play,
    PlayKind,
    RawPayload,
    Source,
    Sport,
)
from autopsy.ingest.raw_store import RawStore
from autopsy.sports.nfl.schema import NflPlayState

PBP_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet"
)
USER_AGENT = "autopsy-research/0.1 (nflverse historical ingest)"

NormalizedGame = tuple[Game, list[Drive], list[Play], list[NflPlayState]]

KICK_TYPES = frozenset({"kickoff", "punt", "field_goal", "extra_point"})

# Columns we read from the (372-column) parquet; missing ones are treated as null.
COLUMNS = [
    "game_id",
    "play_id",
    "season",
    "week",
    "season_type",
    "home_team",
    "away_team",
    "home_score",
    "away_score",
    "spread_line",
    "qtr",
    "time",
    "game_seconds_remaining",
    "drive",
    "fixed_drive_result",
    "posteam",
    "defteam",
    "total_home_score",
    "total_away_score",
    "down",
    "ydstogo",
    "yardline_100",
    "goal_to_go",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "home_opening_kickoff",
    "yards_gained",
    "sack",
    "interception",
    "fumble_lost",
    "touchdown",
    "safety",
    "play_type",
    "penalty",
    "penalty_yards",
    "timeout",
    "two_point_attempt",
    "two_point_conv_result",
    "qb_kneel",
    "qb_spike",
    "fourth_down_converted",
    "desc",
    "home_wp",
    "epa",
    "field_goal_result",
    "extra_point_result",
]

Row = dict[str, Any]


# --------------------------------------------------------------------------- network


def season_url(season: int) -> str:
    return PBP_URL.format(season=int(season))


def download_bytes(url: str, client: httpx.Client | None = None) -> tuple[bytes, str | None, int]:
    """GET ``url`` (following redirects). Returns (body, content_type, status). Network-only."""
    own = client is None
    c = client or httpx.Client(
        follow_redirects=True, headers={"User-Agent": USER_AGENT}, timeout=120.0
    )
    try:
        resp = c.get(url)
        resp.raise_for_status()
        return resp.content, resp.headers.get("content-type"), resp.status_code
    finally:
        if own:
            c.close()


def fetch_season(
    season: int,
    store: RawStore,
    *,
    cache_dir: Path | None = None,
    client: httpx.Client | None = None,
) -> RawPayload:
    """Download one season's play-by-play parquet and save the untouched bytes in ``store``.

    If ``cache_dir`` is given and already holds the season file, it is used instead of the
    network; otherwise the download is also written there. The cache is outside the raw store.
    """
    url = season_url(season)
    cached = Path(cache_dir) / f"play_by_play_{int(season)}.parquet" if cache_dir else None
    content_type: str | None = None
    status: int | None = None
    if cached is not None and cached.exists():
        body = cached.read_bytes()
    else:
        body, content_type, status = download_bytes(url, client)
        if cached is not None:
            cached.parent.mkdir(parents=True, exist_ok=True)
            cached.write_bytes(body)
    if body[:4] != b"PAR1":
        raise ValueError(f"{url} did not return a parquet file")
    return store.save(Source.NFLVERSE, url, body, content_type=content_type, http_status=status)


# --------------------------------------------------------------------------- value casts


def _num(v: Any) -> float | None:
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    return float(v)


def _int(v: Any) -> int | None:
    n = _num(v)
    return None if n is None else int(n)


def _flag(v: Any) -> bool:
    n = _num(v)
    return bool(n) if n is not None else False


def _opt_flag(v: Any) -> bool | None:
    n = _num(v)
    return None if n is None else bool(n)


def _str(v: Any) -> str | None:
    return None if v is None or v == "" else str(v)


def parse_clock(s: Any) -> float | None:
    """'09:27' -> 567.0; None/garbage -> None."""
    if not isinstance(s, str) or ":" not in s:
        return None
    m, _, sec = s.partition(":")
    try:
        return float(int(m) * 60 + int(sec))
    except ValueError:
        return None


# --------------------------------------------------------------------------- normalization


def _kind(r: Row) -> PlayKind:
    pt = _str(r.get("play_type"))
    if pt is None:
        return PlayKind.PERIOD_MARKER
    if pt == "no_play":
        if _flag(r.get("timeout")):
            return PlayKind.TIMEOUT
        desc = (_str(r.get("desc")) or "").upper()
        if _flag(r.get("penalty")) or "PENALTY" in desc:
            return PlayKind.PENALTY_ONLY
        return PlayKind.OTHER
    if _flag(r.get("two_point_attempt")):
        return PlayKind.CONVERSION
    if pt in KICK_TYPES:
        return PlayKind.KICK
    return PlayKind.SCRIMMAGE


def _is_scoring(r: Row) -> bool:
    return (
        _flag(r.get("touchdown"))
        or _flag(r.get("safety"))
        or r.get("field_goal_result") == "made"
        or r.get("extra_point_result") == "good"
        or r.get("two_point_conv_result") == "success"
    )


def _rows_for_game(data: Any, game_id: str) -> list[Row]:
    if isinstance(data, pa.Table):
        rows: list[Row] = data.to_pylist()
    elif hasattr(data, "to_dict") and hasattr(data, "columns"):  # pandas-like
        rows = data.to_dict("records")
    else:
        rows = list(data)
    out = [r for r in rows if r.get("game_id") == game_id]
    out.sort(key=lambda r: _num(r["play_id"]) or 0.0)
    return out


def _first(rows: list[Row], key: str) -> Any:
    for r in rows:
        v = r.get(key)
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            return v
    return None


def _normalize_rows(
    rows: list[Row], source_game_id: str, raw_payload_id: str | None
) -> NormalizedGame:
    if not rows:
        raise ValueError(f"no rows for game {source_game_id}")
    gid = f"nfl:{source_game_id}"
    home = str(_first(rows, "home_team"))
    away = str(_first(rows, "away_team"))
    opening_home = _opt_flag(_first(rows, "home_opening_kickoff"))

    plays: list[Play] = []
    states: list[NflPlayState] = []
    hs = as_ = 0  # running scores before the current play
    for i, r in enumerate(rows):
        qtr = _int(r.get("qtr")) or 1
        pid = _int(r["play_id"])
        pt = _str(r.get("play_type"))
        kind = _kind(r)
        gsr = None if qtr >= 5 else _num(r.get("game_seconds_remaining"))
        posteam = _str(r.get("posteam"))
        plays.append(
            Play(
                game_id=gid,
                play_index=i,
                source_play_id=str(pid),
                source_sequence=pid,
                drive_index=_int(r.get("drive")),
                period=qtr,
                clock_seconds=parse_clock(r.get("time")),
                game_seconds_remaining=gsr,
                team_acting=posteam,
                home_score=hs,
                away_score=as_,
                kind=kind,
                play_type=pt,
                description=_str(r.get("desc")),
                is_scoring=_is_scoring(r),
                is_turnover=_flag(r.get("interception")) or _flag(r.get("fumble_lost")),
                is_penalty=_flag(r.get("penalty")),
                source_home_wp=_num(r.get("home_wp")),
                source_epa=_num(r.get("epa")),
                raw_payload_id=raw_payload_id,
            )
        )
        # Receives-2H-kickoff: first half only, posteam is the team that kicked off the game.
        recv2h: bool | None = None
        if opening_home is not None and posteam is not None:
            opening_receiver = home if opening_home else away
            recv2h = qtr <= 2 and posteam != opening_receiver
        states.append(
            NflPlayState(
                game_id=gid,
                play_index=i,
                posteam=posteam,
                defteam=_str(r.get("defteam")),
                down=_int(r.get("down")),
                ydstogo=_int(r.get("ydstogo")),
                yardline_100=_int(r.get("yardline_100")),
                goal_to_go=_opt_flag(r.get("goal_to_go")),
                posteam_timeouts=_int(r.get("posteam_timeouts_remaining")),
                defteam_timeouts=_int(r.get("defteam_timeouts_remaining")),
                posteam_is_home=None if posteam is None else posteam == home,
                receives_second_half_kickoff=recv2h,
                yards_gained=_num(r.get("yards_gained")),
                is_sack=_flag(r.get("sack")),
                is_interception=_flag(r.get("interception")),
                is_fumble_lost=_flag(r.get("fumble_lost")),
                is_touchdown=_flag(r.get("touchdown")),
                is_safety=_flag(r.get("safety")),
                is_no_play=pt == "no_play",
                fourth_down_converted=_opt_flag(r.get("fourth_down_converted")),
                two_point_result=_str(r.get("two_point_conv_result")),
                is_qb_kneel=_flag(r.get("qb_kneel")),
                is_qb_spike=_flag(r.get("qb_spike")),
                penalty_yards=_num(r.get("penalty_yards")),
            )
        )
        # Totals are post-play (and stale on some non-play rows): running max, never decreases.
        th, ta = _int(r.get("total_home_score")), _int(r.get("total_away_score"))
        if th is not None:
            hs = max(hs, th)
        if ta is not None:
            as_ = max(as_, ta)

    drives = _build_drives(rows, gid)
    final_home = _int(_first(rows, "home_score"))
    final_away = _int(_first(rows, "away_score"))
    game = Game(
        game_id=gid,
        sport=Sport.NFL,
        source=Source.NFLVERSE,
        source_game_id=source_game_id,
        season=int(_num(_first(rows, "season")) or 0),
        week=_int(_first(rows, "week")),
        season_type=_str(_first(rows, "season_type")),
        home_team=home,
        away_team=away,
        home_score=final_home if final_home is not None else hs,
        away_score=final_away if final_away is not None else as_,
        status=GameStatus.FINAL,
        pregame_spread_home=_num(_first(rows, "spread_line")),
    )
    return game, drives, plays, states


def _build_drives(rows: list[Row], gid: str) -> list[Drive]:
    groups: dict[int, list[Row]] = {}
    for r in rows:
        d = _int(r.get("drive"))
        if d is not None:
            groups.setdefault(d, []).append(r)
    drives: list[Drive] = []
    for d in sorted(groups):
        g = groups[d]
        first, last = g[0], g[-1]
        team = next((_str(r.get("posteam")) for r in g if _str(r.get("posteam"))), None)
        result = next(
            (_str(r.get("fixed_drive_result")) for r in reversed(g) if r.get("fixed_drive_result")),
            None,
        )
        drives.append(
            Drive(
                game_id=gid,
                drive_index=d,
                team=team,
                start_period=_int(first.get("qtr")),
                start_clock_seconds=parse_clock(first.get("time")),
                end_period=_int(last.get("qtr")),
                # Clock at the START of the drive's last play (no after-play clock in source).
                end_clock_seconds=parse_clock(last.get("time")),
                plays=len(g),
                result=result,
            )
        )
    return drives


def normalize_game(data: Any, game_id: str, *, raw_payload_id: str | None = None) -> NormalizedGame:
    """Normalize one game from a pyarrow Table / list of row dicts / pandas-like frame.

    ``game_id`` is the nflverse id (``2023_01_DET_KC``); a ``nfl:`` prefix is tolerated.
    """
    sgid = game_id.removeprefix("nfl:")
    return _normalize_rows(_rows_for_game(data, sgid), sgid, raw_payload_id)


def normalize_season(
    source: bytes | str | Path | pa.Table, *, raw_payload_id: str | None = None
) -> Iterator[NormalizedGame]:
    """Yield normalized games for a whole season parquet (bytes, path or Table)."""
    if isinstance(source, pa.Table):
        table = source
    else:
        handle: Any = io.BytesIO(source) if isinstance(source, bytes) else str(source)
        names = set(pq.read_schema(handle).names)
        if isinstance(source, bytes):
            handle = io.BytesIO(source)
        table = pq.read_table(handle, columns=[c for c in COLUMNS if c in names])
    by_game: dict[str, list[Row]] = {}
    for r in table.to_pylist():
        gid = r.get("game_id")
        if gid:
            by_game.setdefault(gid, []).append(r)
    for gid, rows in by_game.items():
        rows.sort(key=lambda r: _num(r["play_id"]) or 0.0)
        yield _normalize_rows(rows, gid, raw_payload_id)


# --------------------------------------------------------------------------- loading

_TABLES = ("nfl_play_state", "plays", "drives", "games")


def _insert(con: duckdb.DuckDBPyConnection, table: str, models: Iterable[Any]) -> None:
    dumped = [m.model_dump() for m in models]
    if not dumped:
        return
    cols = list(dumped[0])
    con.executemany(
        f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
        [[str(v) if hasattr(v, "value") else v for v in d.values()] for d in dumped],
    )


def load_normalized(con: duckdb.DuckDBPyConnection, games: Iterable[NormalizedGame]) -> int:
    """Idempotently write games into the canonical tables (delete-then-insert per game_id,
    one transaction per game). Returns the number of games written."""
    n = 0
    for game, drives, plays, states in games:
        con.begin()
        try:
            for t in _TABLES:
                con.execute(f"DELETE FROM {t} WHERE game_id = ?", [game.game_id])
            _insert(con, "games", [game])
            _insert(con, "drives", drives)
            _insert(con, "plays", plays)
            _insert(con, "nfl_play_state", states)
            con.commit()
        except BaseException:
            con.rollback()
            raise
        n += 1
    return n
