"""Live ESPN poller: fetch -> store raw -> (if changed) normalise -> upsert canonical rows.

Storage decision: plays are stored LATEST-ONLY. ESPN revises plays after publication; we keep, per
(game_id, source_play_id), the version with the newest ``source_modified_at`` (a payload that is
strictly older than the stored play, e.g. a stale cached response, never overwrites it). Revision
history is not duplicated in the canonical tables: every fetched body is kept untouched in
``raw_payloads``, so any past state can be rebuilt by re-normalising old payloads.

Every ESPN summary payload is a full snapshot of the game, so each normalisation yields all plays;
we merge them with the plays already stored (plays that vanish from a later payload, e.g. rescinded,
are tombstoned via ``plays.is_deleted``, never dropped). ``play_index`` is then reassigned deterministically
as the rank by (source_sequence, source_play_id) over the merged set, so it is stable under
appends and shifts correctly when a play arrives out of order or is inserted before existing ones.

ESPN's terms restrict automated access: keep the poll interval at 5-10 s, one game at a time,
and the User-Agent generic.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import duckdb
import httpx

from autopsy.core.schema import Drive, Game, Play, Source
from autopsy.ingest.raw_store import RawStore
from autopsy.sports.nfl.adapters.espn_live import normalize_summary
from autopsy.sports.nfl.schema import NflPlayState

SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event={event_id}"
USER_AGENT = "game-autopsy/0.1 (personal local analytics)"


class PollError(RuntimeError):
    """Polling gave up (non-retryable HTTP status or retries exhausted)."""


@dataclass(frozen=True)
class FetchResponse:
    status: int
    body: bytes
    content_type: str | None = None


Fetch = Callable[[str], FetchResponse]


def http_fetch(url: str, timeout: float = 15.0) -> FetchResponse:
    """Default fetcher. Timeouts/connection errors propagate and are retried by the poller."""
    r = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
    return FetchResponse(r.status_code, r.content, r.headers.get("content-type"))


@dataclass
class PollResult:
    polls: int = 0
    normalized: int = 0
    skipped_unchanged: int = 0
    final: bool = False


def _backoff_delay(
    attempt: int, base: float, cap: float, jitter: float, rng: random.Random
) -> float:
    delay = min(cap, base * (2**attempt))
    return float(delay * (1 + jitter * (2 * rng.random() - 1)))


def _fetch_with_retry(
    url: str,
    fetch: Fetch,
    sleep: Callable[[float], None],
    *,
    max_attempts: int,
    base: float,
    cap: float,
    jitter: float,
    rng: random.Random,
) -> FetchResponse:
    last = "no attempt"
    for attempt in range(max_attempts):
        try:
            resp = fetch(url)
        except (TimeoutError, OSError, httpx.TransportError) as e:
            last = f"{type(e).__name__}: {e}"
        else:
            if resp.status == 200:
                return resp
            if resp.status != 429 and resp.status < 500:
                raise PollError(f"non-retryable HTTP {resp.status} from {url}")
            last = f"HTTP {resp.status}"
        if attempt < max_attempts - 1:
            sleep(_backoff_delay(attempt, base, cap, jitter, rng))
    raise PollError(f"giving up on {url} after {max_attempts} attempts (last error: {last})")


def _is_final(payload: dict[str, Any]) -> bool:
    try:
        state = payload["header"]["competitions"][0]["status"]["type"]["state"]
    except (KeyError, IndexError, TypeError):
        state = (payload.get("meta") or {}).get("gameState")
    return state == "post"


def _play_from_row(row: dict[str, Any]) -> Play:
    return Play(**row)


def upsert_game(
    con: duckdb.DuckDBPyConnection,
    game: Game,
    drives: list[Drive],
    plays: list[Play],
    states: list[NflPlayState],
) -> None:
    """Merge a normalised snapshot into the DB (see module docstring). One transaction."""
    gid = game.game_id
    play_cols = list(Play.model_fields)
    state_cols = list(NflPlayState.model_fields)
    rows = con.execute(
        f"SELECT {', '.join(play_cols)} FROM plays WHERE game_id = ?", [gid]
    ).fetchall()
    merged: dict[str, tuple[Play, NflPlayState | None]] = {}
    st_rows = con.execute(
        f"SELECT {', '.join(state_cols)} FROM nfl_play_state WHERE game_id = ?", [gid]
    ).fetchall()
    st_by_idx = {r[1]: NflPlayState(**dict(zip(state_cols, r, strict=True))) for r in st_rows}
    for r in rows:
        p = _play_from_row(dict(zip(play_cols, r, strict=True)))
        merged[p.source_play_id] = (p, st_by_idx.get(p.play_index))
    for p, s in zip(plays, states, strict=True):
        old = merged.get(p.source_play_id)
        if old is not None:
            o, n = old[0].source_modified_at, p.source_modified_at
            if o is not None and (n is None or n < o):
                continue  # stored version is newer: keep it
        merged[p.source_play_id] = (p, s)

    seen = {p.source_play_id for p in plays}
    for sid, (p, st) in list(merged.items()):
        gone = sid not in seen
        if p.is_deleted != gone:
            merged[sid] = (p.model_copy(update={"is_deleted": gone}), st)

    ordered = sorted(
        merged.values(), key=lambda ps: (ps[0].source_sequence or 0, ps[0].source_play_id)
    )
    con.execute("BEGIN")
    try:
        con.execute("DELETE FROM nfl_play_state WHERE game_id = ?", [gid])
        con.execute("DELETE FROM plays WHERE game_id = ?", [gid])
        con.execute("DELETE FROM drives WHERE game_id = ?", [gid])
        con.execute("DELETE FROM games WHERE game_id = ?", [gid])
        gcols = list(Game.model_fields)
        con.execute(
            f"INSERT INTO games ({', '.join(gcols)}) VALUES ({', '.join('?' * len(gcols))})",
            [_val(getattr(game, c)) for c in gcols],
        )
        for d in drives:
            dcols = list(Drive.model_fields)
            con.execute(
                f"INSERT INTO drives ({', '.join(dcols)}) VALUES ({', '.join('?' * len(dcols))})",
                [_val(getattr(d, c)) for c in dcols],
            )
        for i, (p, st) in enumerate(ordered):
            p2 = p.model_copy(update={"play_index": i})
            s2 = (st or NflPlayState(game_id=gid, play_index=i)).model_copy(
                update={"play_index": i}
            )
            con.execute(
                f"INSERT INTO plays ({', '.join(play_cols)}) "
                f"VALUES ({', '.join('?' * len(play_cols))})",
                [_val(getattr(p2, c)) for c in play_cols],
            )
            con.execute(
                f"INSERT INTO nfl_play_state ({', '.join(state_cols)}) "
                f"VALUES ({', '.join('?' * len(state_cols))})",
                [_val(getattr(s2, c)) for c in state_cols],
            )
        con.execute("COMMIT")
    except BaseException:
        con.execute("ROLLBACK")
        raise


def _val(v: Any) -> Any:
    return v.value if hasattr(v, "value") and not isinstance(v, datetime) else v


def poll_game(
    event_id: str,
    fetch: Fetch,
    store: RawStore,
    con: duckdb.DuckDBPyConnection,
    sleep: Callable[[float], None],
    *,
    interval: float = 7.5,
    interval_jitter: float = 0.3,
    max_attempts: int = 6,
    backoff_base: float = 2.0,
    backoff_cap: float = 60.0,
    backoff_jitter: float = 0.25,
    max_polls: int | None = None,
    clock: Callable[[], datetime] | None = None,
    rng: random.Random | None = None,
) -> PollResult:
    """Poll one game until it is final (plus one confirming poll). Returns counts.

    ``interval`` is the nominal seconds between polls (jittered by +-``interval_jitter`` fraction).
    ``max_polls`` bounds the loop (None = until final). Raises PollError on failures.
    """
    rng = rng or random.Random()
    now = clock or (lambda: datetime.now(UTC).replace(tzinfo=None))
    url = SUMMARY_URL.format(event_id=event_id)
    result = PollResult()
    last_hash: str | None = None
    final_streak = 0
    bad_bodies = 0
    last_final = False
    while max_polls is None or result.polls < max_polls:
        resp = _fetch_with_retry(
            url,
            fetch,
            sleep,
            max_attempts=max_attempts,
            base=backoff_base,
            cap=backoff_cap,
            jitter=backoff_jitter,
            rng=rng,
        )
        result.polls += 1
        record = store.save(
            Source.ESPN,
            url,
            resp.body,
            source_game_id=event_id,
            content_type=resp.content_type,
            http_status=resp.status,
            fetched_at=now(),
        )
        digest = hashlib.sha256(resp.body).hexdigest()
        if digest == last_hash:
            result.skipped_unchanged += 1
        else:
            try:
                payload = json.loads(resp.body)
                game, drives, plays, states = normalize_summary(payload, record.payload_id)
            except (ValueError, TypeError, KeyError) as e:
                bad_bodies += 1
                if bad_bodies >= max_attempts:
                    raise PollError(
                        f"{bad_bodies} consecutive unusable payloads for event {event_id}: {e}"
                    ) from e
                sleep(
                    _backoff_delay(bad_bodies - 1, backoff_base, backoff_cap, backoff_jitter, rng)
                )
                continue
            bad_bodies = 0
            upsert_game(con, game, drives, plays, states)
            last_hash = digest
            last_final = _is_final(payload)
            result.normalized += 1
        if last_final:
            final_streak += 1
            if final_streak >= 2:
                result.final = True
                return result
        else:
            final_streak = 0
        sleep(interval * (1 + interval_jitter * (2 * rng.random() - 1)))
    return result
