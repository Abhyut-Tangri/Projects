"""Canonical, sport-agnostic schema.

Generic tables (games, drives, plays) hold what every sport has: teams, periods, a clock,
scores, an event type and text. Sport-specific typed fields live in extension models
(e.g. ``autopsy.sports.nfl.schema.NflPlayState``) keyed 1:1 by (game_id, play_index).

Conventions (see docs/schema.md):
- ``game_id`` is ``"{sport}:{source_game_id}"`` for the canonical copy, e.g. ``nfl:2023_01_DET_KC``.
- Scores on a Play are the scores BEFORE the play, absolute (home/away), never possession-relative.
- ``clock_seconds`` is seconds remaining in the period at the START of the play.
- ``play_index`` is our own 0-based contiguous ordering within a game; ``source_play_id`` is opaque.
- Home-perspective everywhere unless a field name says otherwise.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Sport(StrEnum):
    NFL = "nfl"


class GameStatus(StrEnum):
    SCHEDULED = "scheduled"
    IN_PROGRESS = "in_progress"
    FINAL = "final"


class Source(StrEnum):
    NFLVERSE = "nflverse"
    ESPN = "espn"


class PlayKind(StrEnum):
    """Coarse, sport-agnostic event category. Sport adapters map their own types onto this."""

    SCRIMMAGE = "scrimmage"  # a normal offensive play
    KICK = "kick"  # kickoff, punt, field goal, extra point
    CONVERSION = "conversion"  # two-point try (or analogous)
    TIMEOUT = "timeout"
    PENALTY_ONLY = "penalty_only"  # play nullified by penalty
    PERIOD_MARKER = "period_marker"  # end of quarter/half/game; not a real play
    OTHER = "other"


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Game(_Model):
    game_id: str
    sport: Sport
    source: Source
    source_game_id: str
    season: int
    week: int | None = None
    season_type: str | None = None  # e.g. REG / POST
    start_time: datetime | None = None
    home_team: str
    away_team: str
    home_score: int | None = None  # final (or current, if in progress)
    away_score: int | None = None
    status: GameStatus = GameStatus.FINAL
    # Pregame spread, HOME-POSITIVE (positive => home favoured). None means unknown;
    # never substitute a default (nflfastR silently uses 1.5).
    pregame_spread_home: float | None = None
    updated_at: datetime | None = None  # when we last refreshed this game from its source


class Drive(_Model):
    game_id: str
    drive_index: int
    team: str | None = None
    start_period: int | None = None
    start_clock_seconds: float | None = None
    end_period: int | None = None
    end_clock_seconds: float | None = None
    plays: int | None = None
    result: str | None = None  # free text from source, e.g. "PUNT", "TOUCHDOWN"


class Play(_Model):
    game_id: str
    play_index: int
    source_play_id: str
    source_sequence: int | None = None
    drive_index: int | None = None
    period: int  # 1-4 regulation; 5+ overtime
    clock_seconds: float | None = None
    game_seconds_remaining: float | None = None  # regulation-scale; None when unknowable (OT)
    team_acting: str | None = None  # team with the ball / initiating the event
    home_score: int | None = None  # BEFORE the play
    away_score: int | None = None  # BEFORE the play
    kind: PlayKind
    play_type: str | None = None  # source-normalised sport-specific type (e.g. "pass", "punt")
    description: str | None = None
    is_scoring: bool = False
    is_turnover: bool = False
    is_penalty: bool = False
    # Values supplied by the source, kept for benchmarking only. Our own models are authoritative.
    source_home_wp: float | None = None
    source_epa: float | None = None
    source_modified_at: datetime | None = None
    # Tombstone: a later source snapshot no longer contains this play (e.g. rescinded).
    # Excluded from modeling; kept so history stays explainable.
    is_deleted: bool = False
    raw_payload_id: str | None = None  # -> raw_payloads.payload_id


class RawPayload(_Model):
    """An untouched fetched payload. Bytes live on disk; this row indexes them."""

    payload_id: str  # sha256 hex of the bytes
    source: Source
    source_game_id: str | None = None
    url: str
    fetched_at: datetime
    byte_length: int
    path: str  # relative path under data/raw/
    content_type: str | None = None
    http_status: int | None = None
    extra: dict[str, str] = Field(default_factory=dict)
