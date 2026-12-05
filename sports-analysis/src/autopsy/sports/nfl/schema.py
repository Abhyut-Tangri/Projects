"""NFL extension of the canonical schema (typed, queryable columns for modeling)."""

from __future__ import annotations

from autopsy.core.schema import _Model


class NflPlayState(_Model):
    """NFL situation at the START of a play. Keyed 1:1 with Play by (game_id, play_index)."""

    game_id: str
    play_index: int
    posteam: str | None = None
    defteam: str | None = None
    down: int | None = None  # 1-4; None for kickoffs, PATs, 2-pt tries
    ydstogo: int | None = None
    yardline_100: int | None = None  # yards to opponent end zone, from the offense's view
    goal_to_go: bool | None = None
    posteam_timeouts: int | None = None  # None when source lacks it (ESPN): derive, don't guess
    defteam_timeouts: int | None = None
    posteam_is_home: bool | None = None
    receives_second_half_kickoff: bool | None = None
    yards_gained: float | None = None
    # Result flags (outcome of the play)
    is_sack: bool = False
    is_interception: bool = False
    is_fumble_lost: bool = False
    is_touchdown: bool = False
    is_safety: bool = False
    is_no_play: bool = False  # nullified by penalty/timeout; the down is replayed
    fourth_down_converted: bool | None = None
    two_point_result: str | None = None  # success / failure / ...
    is_qb_kneel: bool = False
    is_qb_spike: bool = False
    penalty_yards: float | None = None
