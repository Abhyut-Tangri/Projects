# T0.1 Source evaluation: nflverse / nflfastR play-by-play

Verdict: ADOPT as the historical source of truth. All columns we need exist in a verified 2023 download. Main risks are attribution, provenance of the underlying NFL feed, and a few schema quirks (listed in section 5).

Evaluated 2026-12-04. Probe scripts live outside the repo (session scratchpad `probe/probe.py`, `probe/probe2.py`). The parquet was downloaded into its own empty dir and read with `uv run --no-project --with duckdb python -I`. No deps were added to pyproject.

## 1. Where and how to get data

- Release tag: https://github.com/nflverse/nflverse-data/releases/tag/pbp
- Direct URL pattern (parquet; csv, csv.gz and rds are also published):
  `https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{season}.parquet`
  - Example: https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_2023.parquet
  - The URL 302-redirects to the GitHub release CDN. No auth is needed.
- Python client: `nflreadpy` (https://nflreadpy.nflverse.com/, MIT). `pip install nflreadpy` or `uv add nflreadpy`. `nfl.load_pbp(seasons)` returns a **Polars** DataFrame, with memory or filesystem caching built in. It is a port of R `nflreadr` (https://nflreadr.nflverse.com/reference/load_pbp.html). The older `nfl-data-py` also exists.
- Option for us: skip the client and fetch the parquet URLs directly (httpx + duckdb/pyarrow). That avoids a Polars dependency and gives us pinned, cacheable files.
- Coverage (GitHub API listing of the `pbp` release): **1999 through 2026** (2026 is in progress, 14.4 MB). Seasons 1999-2000 are 13 MB; 2006 onward is about 20-22 MB each.
- 2023 file: 22,380,522 bytes (22.4 MB), 49,665 rows, 372 columns, 285 games (272 REG + 13 POST).
- All seasons together are roughly 550 MB of parquet.
- Related releases (not evaluated here): schedules (`games`), rosters, participation, nextgen_stats, etc., under https://github.com/nflverse/nflverse-data/releases. The `games` file may be useful for schedule and spread data.

## 2. License and ToS

- nflverse-data repo is licensed **CC-BY-4.0** (GitHub license API: spdx `CC-BY-4.0`; https://github.com/nflverse/nflverse-data/blob/master/LICENSE.md). nflreadpy and nflreadr code are MIT. The nflreadpy docs say "most nflverse data is CC-BY 4.0" (FTN data is CC-BY-SA 4.0, but we do not use it).
- **Attribution is required**: credit nflverse / nflfastR, link the license and say if we changed the data. Put this in the app footer and README.
- Caveats:
  - CC-BY covers nflverse's contribution (derived models, cleaning). It does not grant rights in the underlying NFL game data or trademarks. The CC text itself says trademark and patent rights are not licensed. The NFL feed that nflfastR scrapes is not licensed by the NFL for redistribution. nflverse has long been used for non-commercial analytics, but **I found no explicit NFL authorization**.
  - If Game Autopsy becomes commercial, this needs legal review. Avoid shipping raw `desc` text, team logos or NFL marks.
  - `spread_line` is sourced from Pro-Football-Reference, which has its own ToS (per the data dictionary). Treat it as a third-party field.
  - Not legal advice.

## 3. Latency and update cadence

- Per https://nflreadr.nflverse.com/articles/nflverse_data_schedule.html: PBP is updated "on a nightly basis after each game day (and additionally at specific points on game days) during the season". It also says to expect a refresh overnight Wednesday to Thursday to pick up NFL stat corrections.
- The same page says the raw data is "usually available within 15 minutes after a game has ended". I read that as the raw feed, not the processed nflfastR file. Treat processed PBP as **same night to next morning**.
- Evidence from asset timestamps: `play_by_play_2026.parquet` updated 2026-12-04T05:31Z. 2001-2025 files were rewritten 2026-11-28 to 12-01, so a full rebuild happens occasionally. Historical values (epa, wp) can change on rebuild. **Pin by download date or checksum** for reproducibility.
- Automation status table: https://nflreadr.nflverse.com/articles/nflverse_data_schedule.html#automation-status
- Implication: nflverse is fine for historical data and for a post-game autopsy the next day. It is not suitable for live in-game data (that needs a separate source).

## 4. Schema verification (2023, downloaded and inspected)

All columns below were confirmed present, with dtype notes. Almost everything is numeric (DOUBLE), including `play_id`, `qtr`, `down` and the flags. Cast on ingest.

| Need | Column(s) | Status / notes |
|---|---|---|
| Game key | `game_id` (VARCHAR), `old_game_id`, `season`, `week`, `season_type` (REG/POST), `game_date` (string) | OK |
| Play key | `play_id` (DOUBLE) | OK. Unique within a game, ordered, not contiguous. |
| Drive | `drive`, `fixed_drive`, `series`, `series_success` | OK. `drive` is null on 1.1% of rows (non-plays). |
| Clock | `qtr` (5 = OT), `time` ("14:21" string), `game_seconds_remaining`, `half_seconds_remaining`, `quarter_seconds_remaining`, `game_half` | OK. No column named `clock`; it is `time`. |
| Situation | `down`, `ydstogo`, `yardline_100`, `yrdln`, `goal_to_go` | OK. `down` is null on 15.6% of rows (kickoffs, PATs, 2-pt, end markers). |
| Teams | `posteam`, `defteam`, `posteam_type`, `home_team`, `away_team` | OK. `posteam` is null on 5.3% of rows. |
| Score | `score_differential` (posteam perspective), `posteam_score`, `defteam_score`, `total_home_score`, `total_away_score`, `*_post` variants | OK |
| Timeouts | `posteam_timeouts_remaining`, `defteam_timeouts_remaining`, `home_/away_timeouts_remaining`, `timeout`, `timeout_team` | OK |
| Play result | `play_type`, `play_type_nfl`, `yards_gained`, `pass`, `rush`, `sack`, `touchdown`, `interception`, `fumble_lost`, `safety`, `field_goal_attempt`, `punt_attempt`, `kickoff_attempt`, `extra_point_attempt`, `qb_kneel`, `qb_spike` | OK |
| 4th down | `fourth_down_converted`, `fourth_down_failed` (also 3rd-down equivalents) | OK. 2023: 4,490 rows with down=4; 433 converted, 407 failed. |
| Penalty | `penalty`, `penalty_type`, `penalty_yards`, `penalty_team` | OK |
| 2-pt | `two_point_attempt`, `two_point_conv_result` (success/failure/safety/return), `defensive_two_point_*` | OK. No `two_point_converted` column; use `two_point_conv_result`. |
| Value | `epa`, `ep`, `wp`, `wpa`, `home_wp`, `away_wp`, `vegas_wp`, `vegas_home_wp`, `vegas_wpa`, `home_wp_post`, `away_wp_post` | OK. No `wp_after`; use `home_wp_post` / `away_wp_post`. |
| Pregame line | `spread_line` (no nulls in 2023), `total_line`, `result` (home - away), `roof`, `surface`, `temp`, `wind` | OK. `spread_line` is constant within each game (checked). |
| Misc | `desc`, `div_game`, `no_huddle`, `shotgun`, `play_deleted` | OK |

Definitions from the data dictionary (https://raw.githubusercontent.com/nflverse/nflreadr/main/data-raw/dictionary_pbp.csv):
- `qtr`: "5 is overtime".
- `wp`: win probability for the posteam at the start of the play.
- `vegas_wp`: same, "incorporating pre-game Vegas line".
- `spread_line`: "closing spread... positive number means the home team was favored" (source: Pro-Football-Reference).
- `play_type` "pass (includes sacks), run (includes scrambles), punt, field_goal, kickoff, extra_point, qb_kneel, qb_spike, no_play (timeouts and penalties), and missing for rows indicating end of play."

## 5. Gaps and quirks

Measured on 2023 (49,665 rows).
- **Non-play rows.** `play_type` is null on 1,443 rows (2.9%). These are `END QUARTER n`, `GAME` and `END GAME` markers, with null `wp`/`epa` (about 285 per game-end marker). Filter them (`play_type is not null`) before modeling. `wp` is null on 0.6% of rows, almost all of these markers.
- **Penalties.** `penalty=1` on 3,229 rows. 2,455 of these have `play_type='no_play'` (the play is nullified, so yards and down do not count as a normal play). The other 774 are penalties on completed plays (accepted or declined, offsetting). Decision analysis must handle `no_play` (replayed down) separately. `play_type='no_play'` is 4,553 rows including timeouts.
- **2-pt plays.** 132 attempts in 2023, `play_type` is run/pass with `two_point_attempt=1`. Do not mistake them for scrimmage plays: `down` is null and `yardline_100` is 2.
- **Overtime.** `qtr=5`, 267 plays in 2023. Verified: in OT `game_seconds_remaining` and `half_seconds_remaining` both run 900 down to 0, so the clock is a 15-minute period that does not encode the 10-minute RS OT length. Do not treat OT seconds as continuing from regulation. OT rules changed over the years (e.g. 2010 playoffs, 2012 regular season, 2022 playoffs), so the OT WP model is approximate across eras. These rule-change years are from my memory and were not verified.
- **Nulls in key fields.** `down` 15.6%, `yardline_100` 7.0%, `posteam` 5.3%, `score_differential` 5.3%, `posteam_timeouts_remaining` 5.3%, `epa` 1.1%, `yards_gained` 3.0%. One row had null `game_seconds_remaining` with a non-null play type.
- **Kickoffs and special teams.** Kickoffs (2,838), punts, FGs and PATs are included and have `wp`. Kickoff and PAT rules changed across eras (touchback spot, PAT distance, the 2024 dynamic kickoff), so do not compare kickoff `epa` across rule eras without care (rule dates not verified here).
- **Clock.** The `time` string and `game_seconds_remaining` are present on essentially all play rows. Clock is the time at the start of the play, so we do not get after-play clock or time elapsed directly. Compute elapsed from consecutive rows. The values are scraped, so they can be off by a few seconds.
- **Spread availability.** `spread_line` had 0% null in 2023. nflfastR code falls back to a **1.5 home-team spread** when spread_line is missing (R/helper_add_ep_wp.R), so a defaulted spread would silently look real. Check older seasons for this. Spread sign is home-positive (KC home, `spread_line=4.0`) while `score_differential` is posteam-relative. Flip with care.
- **Types.** Floats for IDs and booleans, `game_date` as string.
- **Rule changes across seasons.** Season length (17 games from 2021), playoff field size, PAT distance and kickoff rules all changed. I did not verify how nflfastR models handle eras, so validate by season.
- **WP model.** nflfastR's `wp` is a gradient-boosted model (xgboost) trained on historical situations, with features including score differential, time remaining, field position, down and distance, timeouts, and whether the team receives the second-half kickoff. The `spread_line` feature is blended in as `posteam_spread * exp(-4 * elapsed_share)` for `vegas_wp`, so the line's influence decays over the game (from nflfastR source R/helper_add_ep_wp.R). The plain `wp` ignores the line. For our own WP model (needed for counterfactual simulation), nflfastR `wp` and `vegas_wp` serve as a benchmark, not the model itself. Details of the model are in the nflfastR docs: https://www.nflfastr.com/articles/field_descriptions.html and the author's write-up https://www.opensourcefootball.com/posts/2020-09-28-nflfastr-ep-wp-and-cp-models/ (I did not fully read these two; verify before citing details).

## 6. Sample game (2023, verified)

- `game_id` format: `{season}_{week:02d}_{away_team}_{home_team}`. Example: **`2023_01_DET_KC`** (Detroit at Kansas City, 2023-09-07, `old_game_id=2023090700`). The home team is last. Note that `2023_01_KC_DET` returns nothing.
- Rows: **179** (play_id 1 to 4226). 174 have a non-null `play_type`; 5 are end-of-quarter/game markers.
- By type: pass 74, run 54, no_play 16, punt 10, kickoff 9, extra_point 5, qb_kneel 3, field_goal 2, qb_spike 1, null 5. Scrimmage plays (pass or rush flag) = 132.
- Header values: home KC, spread_line 4.0 (KC -4), total_line 53.0, result -1 (DET won 21-20).
- Sample 4th-down row: play_id 386, qtr 1, 09:27, `game_seconds_remaining` 3267, 4th and 2 at yardline_100 83, DET, run for 3 yards, `fourth_down_converted=1`, epa 2.024, wp 0.367, wpa 0.053.

## Recommendation and next steps

1. Ingest the parquet by direct URL, cache locally, record sha256 and download date.
2. Filter `play_type is not null`, cast numeric columns, and keep `no_play` rows flagged.
3. Add nflverse CC-BY attribution (and a note about PFR spreads).
4. Check older seasons for null or defaulted `spread_line`, and OT `game_seconds_remaining`.
5. Open a legal question on commercial use of the underlying NFL data.
