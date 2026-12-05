"""ESPN live adapter: summary-endpoint JSON -> canonical Game/Drive/Play/NflPlayState.

ESPN payloads are untrusted data. We only read plain values; `$ref` links are never followed.

Key decisions (see docs/source-eval-espn.md):
- Plays are flattened from ``drives.previous`` (+ ``drives.current``) and ordered by NUMERIC
  ``sequenceNumber`` (a string like "12900"), never by id string or drive order.
- ESPN ``awayScore``/``homeScore`` on a play are the scores AFTER the play. Canonical scores are
  BEFORE the play, so a play's pre-play score is the previous play's post-play score (0-0 for the
  first). Gaps in a live feed therefore still yield the last known score.
- Home/away comes from each competitor's ``homeAway``, never from list order.
- Timeouts remaining are not provided by ESPN: left NULL (derive later from timeout plays).
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

from autopsy.core.schema import Drive, Game, GameStatus, Play, PlayKind, Source, Sport
from autopsy.sports.nfl.schema import NflPlayState

# TODO(cross-source ids): game_id here is `nfl:espn_{eventId}`; nflverse ids look like
# `nfl:2023_01_DET_KC`. Mapping between them is a later task.


class EspnSchemaError(ValueError):
    """The payload lacks a key we cannot proceed without."""


_STATE_TO_STATUS = {
    "pre": GameStatus.SCHEDULED,
    "in": GameStatus.IN_PROGRESS,
    "post": GameStatus.FINAL,
}
_SEASON_TYPES = {1: "PRE", 2: "REG", 3: "POST", 4: "OFF"}

# ESPN play type id -> (PlayKind, nflverse-like play_type)
_TYPE_BY_ID: dict[str, tuple[PlayKind, str | None]] = {
    "5": (PlayKind.SCRIMMAGE, "run"),  # Rush
    "68": (PlayKind.SCRIMMAGE, "run"),  # Rushing Touchdown
    "9": (PlayKind.SCRIMMAGE, "run"),  # Fumble Recovery (Own)
    "24": (PlayKind.SCRIMMAGE, "pass"),  # Pass Reception
    "3": (PlayKind.SCRIMMAGE, "pass"),  # Pass Incompletion
    "7": (PlayKind.SCRIMMAGE, "pass"),  # Sack
    "67": (PlayKind.SCRIMMAGE, "pass"),  # Passing Touchdown
    "26": (PlayKind.SCRIMMAGE, "pass"),  # Pass Interception Return
    "36": (PlayKind.SCRIMMAGE, "pass"),  # Interception Return Touchdown
    "53": (PlayKind.KICK, "kickoff"),
    "32": (PlayKind.KICK, "kickoff"),  # Kickoff Return Touchdown
    "52": (PlayKind.KICK, "punt"),
    "59": (PlayKind.KICK, "field_goal"),  # Field Goal Good
    "8": (PlayKind.PENALTY_ONLY, "no_play"),
    "21": (PlayKind.TIMEOUT, "timeout"),
    "74": (PlayKind.TIMEOUT, "timeout"),  # Official Timeout
    "2": (PlayKind.PERIOD_MARKER, "end_period"),
    "65": (PlayKind.PERIOD_MARKER, "end_period"),  # End of Half
    "66": (PlayKind.PERIOD_MARKER, "end_game"),
    "75": (PlayKind.PERIOD_MARKER, "two_minute_warning"),
}
_CLOCK_RE = re.compile(r"^(\d+):(\d{1,2})(?:\.\d+)?$")


def _req(d: dict[str, Any], key: str, where: str) -> Any:
    if not isinstance(d, dict) or d.get(key) is None:
        raise EspnSchemaError(f"ESPN payload missing required key '{key}' in {where}")
    return d[key]


def _dt(s: Any) -> datetime | None:
    if not isinstance(s, str):
        return None
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def _int(v: Any) -> int | None:
    try:
        return None if v is None else int(v)
    except (TypeError, ValueError):
        return None


def parse_clock(display: Any) -> float | None:
    if not isinstance(display, str):
        return None
    m = _CLOCK_RE.match(display.strip())
    return None if m is None else int(m.group(1)) * 60 + int(m.group(2))


def classify(type_id: str | None, type_text: str, text: str) -> tuple[PlayKind, str | None]:
    """Map an ESPN play type to (PlayKind, play_type); falls back to type text then OTHER."""
    if type_id in _TYPE_BY_ID:
        kind, ptype = _TYPE_BY_ID[type_id]
    else:
        t = type_text.lower()
        if "field goal" in t:
            kind, ptype = PlayKind.KICK, "field_goal"
        elif "punt" in t:
            kind, ptype = PlayKind.KICK, "punt"
        elif "kickoff" in t:
            kind, ptype = PlayKind.KICK, "kickoff"
        elif "extra point" in t:
            kind, ptype = PlayKind.KICK, "extra_point"
        elif "two-point" in t or "two point" in t:
            kind, ptype = PlayKind.CONVERSION, "two_point"
        elif "timeout" in t:
            kind, ptype = PlayKind.TIMEOUT, "timeout"
        elif "end " in t or t.startswith("end"):
            kind, ptype = PlayKind.PERIOD_MARKER, "end_period"
        elif "pass" in t or "sack" in t or "interception" in t:
            kind, ptype = PlayKind.SCRIMMAGE, "pass"
        elif "rush" in t or "fumble" in t:
            kind, ptype = PlayKind.SCRIMMAGE, "run"
        else:
            kind, ptype = PlayKind.OTHER, None
    low = text.lower()
    if kind is PlayKind.SCRIMMAGE and " kneels" in low:
        ptype = "qb_kneel"
    elif kind is PlayKind.SCRIMMAGE and " spike" in low:
        ptype = "qb_spike"
    return kind, ptype


def _competitors(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    header = _req(payload, "header", "payload")
    comps = _req(header, "competitions", "header")
    if not comps:
        raise EspnSchemaError("ESPN payload header.competitions is empty")
    comp = comps[0]
    by_side: dict[str, dict[str, Any]] = {}
    for c in _req(comp, "competitors", "competition"):
        side = c.get("homeAway")
        if side in ("home", "away"):
            by_side[side] = c
    if set(by_side) != {"home", "away"}:
        raise EspnSchemaError("ESPN competitors lack distinct homeAway home/away entries")
    return header, comp, by_side


def _abbr(competitor: dict[str, Any]) -> str:
    team = _req(competitor, "team", "competitor")
    return str(_req(team, "abbreviation", "competitor.team"))


def _iter_drives(payload: dict[str, Any]) -> list[dict[str, Any]]:
    drives = payload.get("drives") or {}
    out: list[dict[str, Any]] = []
    for key in ("previous", "current"):
        val = drives.get(key)
        if isinstance(val, dict):
            out.append(val)
        elif isinstance(val, list):
            out.extend(d for d in val if isinstance(d, dict))
    return out


def normalize_summary(
    payload: dict[str, Any], payload_id: str | None
) -> tuple[Game, list[Drive], list[Play], list[NflPlayState]]:
    """Normalise a full ESPN summary payload. Plays get play_index 0..n-1 in sequence order."""
    header, comp, sides = _competitors(payload)
    event_id = str(_req(header, "id", "header"))
    game_id = f"nfl:espn_{event_id}"
    home, away = sides["home"], sides["away"]
    home_abbr, away_abbr = _abbr(home), _abbr(away)
    team_abbr = {str(c["id"]): _abbr(c) for c in (home, away) if c.get("id") is not None}

    state = (comp.get("status") or {}).get("type", {}).get("state")
    if state is None:
        state = (payload.get("meta") or {}).get("gameState")
    status = _STATE_TO_STATUS.get(str(state), GameStatus.IN_PROGRESS)
    season = header.get("season") or {}
    game = Game(
        game_id=game_id,
        sport=Sport.NFL,
        source=Source.ESPN,
        source_game_id=event_id,
        season=int(_req(season, "year", "header.season")),
        week=_int(header.get("week")),
        season_type=_SEASON_TYPES.get(_int(season.get("type")) or 0),
        start_time=_dt(comp.get("date")),
        home_team=home_abbr,
        away_team=away_abbr,
        home_score=_int(home.get("score")),
        away_score=_int(away.get("score")),
        status=status,
        pregame_spread_home=None,  # TODO: odds not parsed; never defaulted
    )

    wp: dict[str, float] = {}
    for w in payload.get("winprobability") or []:
        pid, val = w.get("playId"), w.get("homeWinPercentage")
        if pid is not None and isinstance(val, int | float):
            wp[str(pid)] = float(val)

    # Flatten plays, tagging each with its drive; later duplicates (same id) win.
    raw: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for drive in _iter_drives(payload):
        for p in drive.get("plays") or []:
            pid = str(_req(p, "id", "play"))
            raw[pid] = (p, drive)
    seq_of: dict[str, int] = {}
    for pid, (p, _) in raw.items():
        s = _int(_req(p, "sequenceNumber", f"play {pid}"))
        if s is None:
            raise EspnSchemaError(f"play {pid} has non-numeric sequenceNumber")
        _req(p.get("period") or {}, "number", f"play {pid}.period")
        seq_of[pid] = s
    ordered = sorted(raw, key=lambda pid: (seq_of[pid], pid))

    # Drive index: order drives by their first play's sequence.
    drive_first: dict[str, int] = {}
    drive_obj: dict[str, dict[str, Any]] = {}
    for pid in ordered:
        d = raw[pid][1]
        did = str(d.get("id"))
        drive_first.setdefault(did, seq_of[pid])
        drive_obj[did] = d
    drive_ids = sorted(drive_first, key=lambda k: drive_first[k])
    drive_idx = {did: i for i, did in enumerate(drive_ids)}

    drives: list[Drive] = []
    for did in drive_ids:
        d = drive_obj[did]
        start, end = d.get("start") or {}, d.get("end") or {}
        tid = (d.get("team") or {}).get("id")
        drives.append(
            Drive(
                game_id=game_id,
                drive_index=drive_idx[did],
                team=team_abbr.get(str(tid)) if tid is not None else None,
                start_period=_int((start.get("period") or {}).get("number")),
                start_clock_seconds=parse_clock((start.get("clock") or {}).get("displayValue")),
                end_period=_int((end.get("period") or {}).get("number")),
                end_clock_seconds=parse_clock((end.get("clock") or {}).get("displayValue")),
                plays=_int(d.get("offensivePlays")),
                result=d.get("result"),
            )
        )

    plays: list[Play] = []
    states: list[NflPlayState] = []
    prev_home, prev_away = 0, 0  # score BEFORE the next play = AFTER the previous one
    for idx, pid in enumerate(ordered):
        p, d = raw[pid]
        period = int(p["period"]["number"])
        clock = parse_clock((p.get("clock") or {}).get("displayValue"))
        ptype = p.get("type") or {}
        text = p.get("text") or ""
        kind, play_type = classify(
            None if ptype.get("id") is None else str(ptype["id"]), ptype.get("text") or "", text
        )
        start = p.get("start") or {}
        offense_id = (start.get("team") or {}).get("id")
        if offense_id is None:
            for tp in p.get("teamParticipants") or []:
                if tp.get("type") == "offense":
                    offense_id = tp.get("id")
        posteam = team_abbr.get(str(offense_id)) if offense_id is not None else None
        defteam = None if posteam is None else (away_abbr if posteam == home_abbr else home_abbr)
        scoring_type = ((p.get("scoringType") or {}).get("name") or "").lower()
        type_text = (ptype.get("text") or "").lower()
        is_int = "interception" in type_text
        is_td = "touchdown" in type_text or scoring_type == "touchdown"
        down = _int(start.get("down")) or None  # ESPN uses 0 for no down
        gsr = (4 - period) * 900 + clock if period <= 4 and clock is not None else None
        plays.append(
            Play(
                game_id=game_id,
                play_index=idx,
                source_play_id=pid,
                source_sequence=seq_of[pid],
                drive_index=drive_idx[str(d.get("id"))],
                period=period,
                clock_seconds=clock,
                game_seconds_remaining=gsr,
                team_acting=posteam,
                home_score=prev_home,
                away_score=prev_away,
                kind=kind,
                play_type=play_type,
                description=text or None,
                is_scoring=bool(p.get("scoringPlay")),
                is_turnover=bool(p.get("isTurnover")),
                is_penalty=bool(p.get("isPenalty")),
                source_home_wp=wp.get(pid),
                source_epa=None,
                source_modified_at=_dt(p.get("modified")),
                raw_payload_id=payload_id,
            )
        )
        dist = _int(start.get("distance"))
        states.append(
            NflPlayState(
                game_id=game_id,
                play_index=idx,
                posteam=posteam,
                defteam=defteam,
                down=down,
                ydstogo=dist if down else None,
                yardline_100=_int(start.get("yardsToEndzone")),
                goal_to_go=("goal" in str(start.get("shortDownDistanceText", "")).lower())
                if down
                else None,
                posteam_timeouts=None,
                defteam_timeouts=None,
                posteam_is_home=None if posteam is None else posteam == home_abbr,
                yards_gained=_int(p.get("statYardage")),
                is_sack=type_text == "sack",
                is_interception=is_int,
                is_fumble_lost="fumble" in type_text and bool(p.get("isTurnover")),
                is_touchdown=is_td,
                is_safety=scoring_type == "safety",
                is_no_play=kind is PlayKind.PENALTY_ONLY,
                is_qb_kneel=play_type == "qb_kneel",
                is_qb_spike=play_type == "qb_spike",
            )
        )
        # ESPN scores on the play are AFTER it; carry forward for the next play.
        ah, aa = _int(p.get("homeScore")), _int(p.get("awayScore"))
        if ah is not None:
            prev_home = ah
        if aa is not None:
            prev_away = aa
    return game, drives, plays, states
