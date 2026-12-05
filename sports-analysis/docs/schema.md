# Canonical schema (T1.1)

Code: `src/autopsy/core/schema.py` (generic), `src/autopsy/sports/nfl/schema.py` (NFL extension), `src/autopsy/core/db.py` (DuckDB DDL), `src/autopsy/core/sport.py` (sport interface).

## Tables
| Table | Key | Purpose |
|---|---|---|
| `raw_payloads` | `payload_id` (sha256) | Index of untouched fetched bytes stored under `data/raw/` |
| `games` | `game_id` = `nfl:2023_01_DET_KC` | Teams, season, status, pregame spread |
| `drives` | (`game_id`, `drive_index`) | Drive start/end, result |
| `plays` | (`game_id`, `play_index`) | Generic play: period, clock, pre-play scores, kind, text |
| `nfl_play_state` | (`game_id`, `play_index`) | NFL typed state: down, distance, yardline_100, timeouts, result flags |

## Conventions (the traps from Phase 0, pinned here)
- **Scores are absolute home/away and measured BEFORE the play.** Never possession-relative in storage; features derive that.
- **Spread is home-positive** (`pregame_spread_home`). `NULL` means unknown. Never default it (nflfastR silently uses 1.5).
- **`clock_seconds`** = seconds left in the period at the play's start. **Overtime is `period >= 5`**; its clock is not a continuation of regulation, so `game_seconds_remaining` is NULL there unless an adapter sets it deliberately.
- **`play_index`** is our contiguous 0-based order. `source_play_id` is opaque (ESPN: sort by numeric `sequenceNumber`, not id string).
- **`kind`** is a coarse sport-agnostic category; non-plays (`PERIOD_MARKER`) are stored but excluded from modeling. `no_play` (penalty/timeout, down replayed) is flagged, not dropped.
- **Source WP/EPA** (`source_home_wp`, `source_epa`) are for benchmarking only; our own models are authoritative so live and history are consistent.
- **Timeouts remaining** are NULL when a source lacks them (ESPN); derive from timeout plays, don't guess.
- Models are frozen and `extra="forbid"` so adapter typos fail loudly.
- **Tombstones:** `plays.is_deleted` is set when a later source snapshot omits a play (rescinded). Modeling must filter `NOT is_deleted`.
- **ESPN extra points** are folded into the touchdown play (no separate PAT row), so `CONVERSION`/`two_point_result` are only populated from nflverse.
- `games.updated_at` records the last refresh from the source.

## Sport interface
`SportAdapter` (`core/sport.py`) defines `state_at`, `legal_decisions`, `step`, `features`, `is_terminal`, `winner`. WP model, simulator and API depend only on this plus the canonical schema.

## Known open design points
- `GameState` / `Decision` concrete NFL types arrive with T2.1/T3.1; the protocol is generic over them.
- ESPN revisions are stored latest-only (T1.4); history is rebuildable from `raw_payloads`.
