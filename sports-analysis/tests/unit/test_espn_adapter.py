from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from autopsy.core.schema import GameStatus, PlayKind, Source
from autopsy.sports.nfl.adapters.espn_live import EspnSchemaError, normalize_summary, parse_clock

FIXTURE = Path(__file__).parent.parent / "fixtures" / "espn" / "summary_401671889_trimmed.json"


@pytest.fixture
def payload() -> dict:
    return json.loads(FIXTURE.read_text())


def test_game_fields(payload):
    game, drives, plays, states = normalize_summary(payload, "pid")
    assert game.game_id == "nfl:espn_401671889"
    assert game.source is Source.ESPN
    assert (game.home_team, game.away_team) == ("PHI", "KC")
    assert (game.home_score, game.away_score) == (40, 22)
    assert game.status is GameStatus.FINAL
    assert game.season == 2024 and game.week == 5 and game.season_type == "POST"
    assert game.pregame_spread_home is None
    assert len(plays) == len(states) == 64
    assert drives and [d.drive_index for d in drives] == list(range(len(drives)))


def test_sorted_by_numeric_sequence_and_contiguous(payload):
    _, _, plays, states = normalize_summary(payload, "pid")
    seqs = [p.source_sequence for p in plays]
    assert seqs == sorted(seqs)
    assert [p.play_index for p in plays] == list(range(len(plays)))
    assert [s.play_index for s in states] == list(range(len(plays)))
    # reversed input order of drives/plays gives the same result
    rev = copy.deepcopy(payload)
    rev["drives"]["previous"].reverse()
    for d in rev["drives"]["previous"]:
        d["plays"].reverse()
    assert normalize_summary(rev, "pid")[2] == plays


def test_numeric_not_lexicographic_sequence(payload):
    p = copy.deepcopy(payload)
    plays = p["drives"]["previous"][0]["plays"]
    plays[0]["sequenceNumber"] = "900"  # lexicographically after "4000", numerically before
    plays[0]["id"] = "x900"
    out = normalize_summary(p, "pid")[2]
    assert out[0].source_play_id == "x900"


def test_scores_are_before_the_play(payload):
    _, _, plays, _ = normalize_summary(payload, "pid")
    by_seq = {p.source_sequence: (i, p) for i, p in enumerate(plays)}
    assert (plays[0].home_score, plays[0].away_score) == (0, 0)
    i, td = by_seq[59400]  # PHI rushing TD: ESPN shows 0-7 AFTER
    assert td.is_scoring and (td.home_score, td.away_score) == (0, 0)
    assert (plays[i + 1].home_score, plays[i + 1].away_score) == (7, 0)
    i, pick6 = by_seq[146800]  # PHI 10 -> 17 (after)
    assert (pick6.home_score, pick6.away_score) == (10, 0)
    assert plays[i + 1].home_score == 17
    for p in plays:
        assert p.home_score is not None and p.away_score is not None


def test_home_away_not_assumed_from_order(payload):
    swapped = copy.deepcopy(payload)
    comps = swapped["header"]["competitions"][0]["competitors"]
    comps.reverse()
    g1 = normalize_summary(payload, "p")[0]
    g2 = normalize_summary(swapped, "p")[0]
    assert (g1.home_team, g2.home_team) == ("PHI", "PHI")
    # and when homeAway labels flip, home flips even though list order is unchanged
    flipped = copy.deepcopy(payload)
    for c in flipped["header"]["competitions"][0]["competitors"]:
        c["homeAway"] = "away" if c["homeAway"] == "home" else "home"
    game, _, _, states = normalize_summary(flipped, "p")
    assert game.home_team == "KC" and game.home_score == 22
    first_scrimmage = next(s for s in states if s.posteam == "KC")
    assert first_scrimmage.posteam_is_home is True


def test_play_fields(payload):
    _, _, plays, states = normalize_summary(payload, "pid")
    scrimmage = next(i for i, p in enumerate(plays) if p.source_sequence == 6000)
    p, s = plays[scrimmage], states[scrimmage]
    assert p.kind is PlayKind.SCRIMMAGE and p.play_type == "run"
    assert p.period == 1 and p.clock_seconds == 900 and p.game_seconds_remaining == 3600
    assert (s.down, s.ydstogo) == (1, 10)
    assert s.yardline_100 is not None
    assert s.posteam_timeouts is None and s.defteam_timeouts is None
    assert p.raw_payload_id == "pid"
    kick = plays[0]
    assert kick.kind is PlayKind.KICK and kick.play_type == "kickoff"
    assert states[0].down is None and states[0].ydstogo is None
    assert any(x.kind is PlayKind.PENALTY_ONLY for x in plays)
    assert any(x.kind is PlayKind.TIMEOUT for x in plays)
    assert any(x.source_modified_at is not None for x in plays)
    assert any(x.is_touchdown for x in states) and any(x.is_interception for x in states)


def test_win_probability_matched_by_play_id(payload):
    _, _, plays, _ = normalize_summary(payload, "pid")
    wp = {w["playId"]: w["homeWinPercentage"] for w in payload["winprobability"]}
    assert len(plays) == len(wp) - 1  # extra leading entry has no play
    for p in plays:
        assert p.source_home_wp == wp[p.source_play_id]


def test_current_drive_included(payload):
    p = copy.deepcopy(payload)
    cur = p["drives"]["previous"].pop()
    p["drives"]["current"] = cur
    assert len(normalize_summary(p, "pid")[2]) == 64


def test_required_keys(payload):
    p = copy.deepcopy(payload)
    del p["drives"]["previous"][0]["plays"][0]["sequenceNumber"]
    with pytest.raises(EspnSchemaError, match="sequenceNumber"):
        normalize_summary(p, "x")
    p = copy.deepcopy(payload)
    del p["drives"]["previous"][0]["plays"][0]["period"]
    with pytest.raises(EspnSchemaError, match="number"):
        normalize_summary(p, "x")
    p = copy.deepcopy(payload)
    del p["drives"]["previous"][0]["plays"][0]["id"]
    with pytest.raises(EspnSchemaError, match="'id'"):
        normalize_summary(p, "x")


def test_lenient_on_missing_optional(payload):
    p = copy.deepcopy(payload)
    del p["winprobability"]
    for pl in p["drives"]["previous"][0]["plays"]:
        pl.pop("start", None)
        pl.pop("clock", None)
        pl.pop("modified", None)
    _, _, plays, states = normalize_summary(p, None)
    assert plays[0].clock_seconds is None and plays[0].source_home_wp is None
    assert states[0].yardline_100 is None


def test_no_drives_pregame(payload):
    p = copy.deepcopy(payload)
    del p["drives"]
    p["header"]["competitions"][0]["status"]["type"]["state"] = "pre"
    game, drives, plays, _ = normalize_summary(p, None)
    assert game.status is GameStatus.SCHEDULED and not drives and not plays


def test_parse_clock():
    assert parse_clock("6:08") == 368
    assert parse_clock("0:00") == 0
    assert parse_clock(None) is None
    assert parse_clock("junk") is None
