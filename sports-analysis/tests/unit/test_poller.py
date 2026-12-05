from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import pytest

from autopsy.core.db import connect
from autopsy.ingest.poller import FetchResponse, PollError, poll_game
from autopsy.ingest.raw_store import RawStore

FIXTURE = Path(__file__).parent.parent / "fixtures" / "espn" / "summary_401671889_trimmed.json"
GID = "nfl:espn_401671889"


def base() -> dict:
    return json.loads(FIXTURE.read_text())


def set_state(p: dict, state: str) -> dict:
    p["header"]["competitions"][0]["status"]["type"]["state"] = state
    return p


def truncated(n: int, state: str = "in") -> dict:
    """Payload containing only the first n plays (by sequence)."""
    p = base()
    flat = sorted(
        (
            (int(pl["sequenceNumber"]), di, pl)
            for di, d in enumerate(p["drives"]["previous"])
            for pl in d["plays"]
        ),
        key=lambda t: t[0],
    )
    keep = {id(pl) for _, _, pl in flat[:n]}
    for d in p["drives"]["previous"]:
        d["plays"] = [pl for pl in d["plays"] if id(pl) in keep]
    p["drives"]["previous"] = [d for d in p["drives"]["previous"] if d["plays"]]
    return set_state(p, state)


def body(p: dict) -> bytes:
    return json.dumps(p, sort_keys=True).encode()


class Env:
    def __init__(self, tmp_path: Path, responses: list):
        self.con = connect()
        self.store = RawStore(tmp_path / "raw", self.con)
        self.responses = list(responses)
        self.urls: list[str] = []
        self.sleeps: list[float] = []

    def fetch(self, url: str) -> FetchResponse:
        self.urls.append(url)
        r = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(r, BaseException):
            raise r
        return r if isinstance(r, FetchResponse) else FetchResponse(200, r)

    def run(self, **kw):
        kw.setdefault("backoff_jitter", 0.0)
        kw.setdefault("interval_jitter", 0.0)
        return poll_game(
            "401671889",
            self.fetch,
            self.store,
            self.con,
            self.sleeps.append,
            rng=random.Random(0),
            **kw,
        )

    def plays(self):
        return self.con.execute(
            "SELECT play_index, source_play_id, description, source_modified_at, home_score, "
            "away_score FROM plays WHERE game_id=? ORDER BY play_index",
            [GID],
        ).fetchall()


def test_progression_then_final_stops(tmp_path):
    final = base()
    env = Env(tmp_path, [body(truncated(10)), body(truncated(30)), body(final), body(final)])
    res = env.run()
    assert res.final and res.polls == 4  # final + one confirming poll
    assert res.normalized == 3 and res.skipped_unchanged == 1
    assert len(env.plays()) == 64
    assert [r[0] for r in env.plays()] == list(range(64))
    assert env.urls[0].endswith("summary?event=401671889")
    status = env.con.execute("SELECT status FROM games WHERE game_id=?", [GID]).fetchone()
    assert status == ("final",)
    assert env.con.execute("SELECT count(*) FROM nfl_play_state").fetchone() == (64,)
    assert env.con.execute("SELECT count(*) FROM raw_payloads").fetchone()[0] == 3
    assert len(env.sleeps) == 3  # between polls only


def test_duplicate_body_skips_normalize(tmp_path, monkeypatch):
    calls = []
    from autopsy.ingest import poller

    real = poller.normalize_summary
    monkeypatch.setattr(poller, "normalize_summary", lambda *a: calls.append(1) or real(*a))
    b = body(truncated(10))
    env = Env(tmp_path, [b, b, b])
    env.run(max_polls=3)
    assert len(calls) == 1
    assert len(env.plays()) == 10


def test_revised_play_replaces_old(tmp_path):
    first = truncated(10)
    revised = copy.deepcopy(first)
    target = revised["drives"]["previous"][0]["plays"][1]
    target["text"] = "REVISED TEXT"
    target["modified"] = "2030-01-01T00:00Z"
    env = Env(tmp_path, [body(first), body(revised)])
    env.run(max_polls=2)
    rows = env.plays()
    assert len(rows) == 10
    row = next(r for r in rows if r[1] == target["id"])
    assert row[2] == "REVISED TEXT" and row[3].year == 2030
    # a stale (older modified) payload arriving later must not overwrite
    stale = copy.deepcopy(first)
    env2 = Env(tmp_path / "b", [body(revised), body(stale)])
    env2.run(max_polls=2)
    row = next(r for r in env2.plays() if r[1] == target["id"])
    assert row[2] == "REVISED TEXT"


def test_out_of_order_and_insert_before_existing(tmp_path):
    full = truncated(10)
    # payload 1 lacks play #3 (live feed gap); payload 2 adds it before existing later plays
    gap = copy.deepcopy(full)
    missing = gap["drives"]["previous"][0]["plays"].pop(2)
    env = Env(tmp_path, [body(gap), body(full)])
    env.run(max_polls=1)
    before = {r[1]: r[0] for r in env.plays()}
    assert missing["id"] not in before and len(before) == 9
    env.responses = [body(full)]
    env.run(max_polls=1)
    after = {r[1]: r[0] for r in env.plays()}
    assert len(after) == 10 and after[missing["id"]] == 2
    # later plays shifted by one, deterministically; indices contiguous and sequence-ordered
    seqs = [
        r[0]
        for r in env.con.execute(
            "SELECT source_sequence FROM plays WHERE game_id=? ORDER BY play_index", [GID]
        ).fetchall()
    ]
    assert seqs == sorted(seqs)
    assert sorted(after.values()) == list(range(10))
    assert env.con.execute("SELECT count(*) FROM nfl_play_state").fetchone() == (10,)


def test_scores_before_play_persisted(tmp_path):
    env = Env(tmp_path, [body(base())])
    env.run(max_polls=1)
    rows = env.con.execute(
        "SELECT home_score, away_score FROM plays WHERE game_id=? AND source_sequence=59400", [GID]
    ).fetchone()
    assert rows == (0, 0)


def test_429_then_success_backs_off_exponentially(tmp_path):
    ok = body(truncated(5))
    env = Env(tmp_path, [FetchResponse(429, b""), FetchResponse(503, b""), TimeoutError(), ok])
    env.run(max_polls=1, backoff_base=2.0)
    assert env.sleeps[:3] == [2.0, 4.0, 8.0]  # then the normal inter-poll interval
    assert len(env.plays()) == 5


def test_backoff_capped(tmp_path):
    env = Env(
        tmp_path,
        [
            FetchResponse(500, b""),
            FetchResponse(500, b""),
            FetchResponse(500, b""),
            body(truncated(5)),
        ],
    )
    env.run(max_polls=1, backoff_base=10.0, backoff_cap=15.0)
    assert env.sleeps[:3] == [10.0, 15.0, 15.0]


def test_persistent_500_raises_clear_error(tmp_path):
    env = Env(tmp_path, [FetchResponse(500, b"")])
    with pytest.raises(PollError, match="after 4 attempts.*HTTP 500"):
        env.run(max_attempts=4)
    assert len(env.urls) == 4 and len(env.sleeps) == 3
    assert env.con.execute("SELECT count(*) FROM raw_payloads").fetchone() == (0,)


def test_404_not_retried(tmp_path):
    env = Env(tmp_path, [FetchResponse(404, b"")])
    with pytest.raises(PollError, match="404"):
        env.run()
    assert len(env.urls) == 1


def test_raw_bytes_saved_unchanged(tmp_path):
    raw = b'{"header": {"id":"401671889"}}  \n'  # unusable payload but must still be kept verbatim
    good = body(truncated(5))
    env = Env(tmp_path, [raw, good])
    env.run(max_polls=2)
    import hashlib

    pid = hashlib.sha256(raw).hexdigest()
    assert env.store.load(pid) == raw
    assert env.store.load(hashlib.sha256(good).hexdigest()) == good


def test_garbage_payloads_give_up(tmp_path):
    env = Env(tmp_path, [b"<html>nope</html>"])
    with pytest.raises(PollError, match="unusable payloads"):
        env.run(max_attempts=3)


def test_unfinished_game_keeps_polling_until_max(tmp_path):
    env = Env(tmp_path, [body(truncated(5)), body(truncated(6))])
    res = env.run(max_polls=2)
    assert not res.final and res.polls == 2


@pytest.mark.network
def test_live_endpoint_completed_game(tmp_path):
    from autopsy.ingest.poller import http_fetch

    env = Env(tmp_path, [])
    env.fetch = http_fetch  # type: ignore[method-assign]
    res = poll_game(
        "401671889", http_fetch, env.store, env.con, lambda s: None, interval=0, max_polls=None
    )
    assert res.final and res.polls == 2
    assert env.con.execute("SELECT count(*) FROM plays").fetchone()[0] > 150
