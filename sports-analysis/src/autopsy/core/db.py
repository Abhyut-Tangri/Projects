"""DuckDB DDL and helpers. Parquet is the on-disk interchange; DuckDB is the query layer."""

from __future__ import annotations

from pathlib import Path

import duckdb

DDL = """
CREATE TABLE IF NOT EXISTS raw_payloads (
    payload_id VARCHAR PRIMARY KEY,
    source VARCHAR NOT NULL,
    source_game_id VARCHAR,
    url VARCHAR NOT NULL,
    fetched_at TIMESTAMP NOT NULL,
    byte_length BIGINT NOT NULL,
    path VARCHAR NOT NULL,
    content_type VARCHAR,
    http_status INTEGER
);

CREATE TABLE IF NOT EXISTS games (
    game_id VARCHAR PRIMARY KEY,
    sport VARCHAR NOT NULL,
    source VARCHAR NOT NULL,
    source_game_id VARCHAR NOT NULL,
    season INTEGER NOT NULL,
    week INTEGER,
    season_type VARCHAR,
    start_time TIMESTAMP,
    home_team VARCHAR NOT NULL,
    away_team VARCHAR NOT NULL,
    home_score INTEGER,
    away_score INTEGER,
    status VARCHAR NOT NULL,
    pregame_spread_home DOUBLE,
    updated_at TIMESTAMP
);

CREATE TABLE IF NOT EXISTS drives (
    game_id VARCHAR NOT NULL,
    drive_index INTEGER NOT NULL,
    team VARCHAR,
    start_period INTEGER,
    start_clock_seconds DOUBLE,
    end_period INTEGER,
    end_clock_seconds DOUBLE,
    plays INTEGER,
    result VARCHAR,
    PRIMARY KEY (game_id, drive_index)
);

CREATE TABLE IF NOT EXISTS plays (
    game_id VARCHAR NOT NULL,
    play_index INTEGER NOT NULL,
    source_play_id VARCHAR NOT NULL,
    source_sequence BIGINT,
    drive_index INTEGER,
    period INTEGER NOT NULL,
    clock_seconds DOUBLE,
    game_seconds_remaining DOUBLE,
    team_acting VARCHAR,
    home_score INTEGER,
    away_score INTEGER,
    kind VARCHAR NOT NULL,
    play_type VARCHAR,
    description VARCHAR,
    is_scoring BOOLEAN NOT NULL,
    is_turnover BOOLEAN NOT NULL,
    is_penalty BOOLEAN NOT NULL,
    source_home_wp DOUBLE,
    source_epa DOUBLE,
    source_modified_at TIMESTAMP,
    is_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    raw_payload_id VARCHAR,
    PRIMARY KEY (game_id, play_index)
);

CREATE TABLE IF NOT EXISTS nfl_play_state (
    game_id VARCHAR NOT NULL,
    play_index INTEGER NOT NULL,
    posteam VARCHAR,
    defteam VARCHAR,
    down INTEGER,
    ydstogo INTEGER,
    yardline_100 INTEGER,
    goal_to_go BOOLEAN,
    posteam_timeouts INTEGER,
    defteam_timeouts INTEGER,
    posteam_is_home BOOLEAN,
    receives_second_half_kickoff BOOLEAN,
    yards_gained DOUBLE,
    is_sack BOOLEAN NOT NULL,
    is_interception BOOLEAN NOT NULL,
    is_fumble_lost BOOLEAN NOT NULL,
    is_touchdown BOOLEAN NOT NULL,
    is_safety BOOLEAN NOT NULL,
    is_no_play BOOLEAN NOT NULL,
    fourth_down_converted BOOLEAN,
    two_point_result VARCHAR,
    is_qb_kneel BOOLEAN NOT NULL,
    is_qb_spike BOOLEAN NOT NULL,
    penalty_yards DOUBLE,
    PRIMARY KEY (game_id, play_index)
);

CREATE TABLE IF NOT EXISTS play_values (
    game_id VARCHAR NOT NULL,
    play_index INTEGER NOT NULL,
    wp_home_before DOUBLE,
    wp_home_after DOUBLE,
    wpa_home DOUBLE,
    ep_home_before DOUBLE,
    epa_home DOUBLE,
    wp_model_version VARCHAR,
    ep_model_version VARCHAR,
    PRIMARY KEY (game_id, play_index)
);

CREATE TABLE IF NOT EXISTS decision_evals (
    game_id VARCHAR NOT NULL,
    play_index INTEGER NOT NULL,
    team VARCHAR,
    decision VARCHAR NOT NULL,
    actual VARCHAR NOT NULL,
    best VARCHAR NOT NULL,
    verdict VARCHAR NOT NULL,
    wp_actual DOUBLE,
    wp_best DOUBLE,
    cost DOUBLE,
    cost_lo DOUBLE,
    cost_hi DOUBLE,
    secs DOUBLE,
    score_diff DOUBLE,
    ytg DOUBLE,
    yl DOUBLE,
    options_json VARCHAR,
    robust BOOLEAN,
    PRIMARY KEY (game_id, play_index)
);

CREATE TABLE IF NOT EXISTS leverage_table (
    time_bin INTEGER NOT NULL,
    diff_bin INTEGER NOT NULL,
    n BIGINT NOT NULL,
    mean_abs_wpa DOUBLE NOT NULL,
    leverage DOUBLE NOT NULL,
    PRIMARY KEY (time_bin, diff_bin)
);
"""


def connect(path: str | Path = ":memory:") -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection and ensure the schema exists."""
    con = duckdb.connect(str(path))
    con.execute(DDL)
    cols = {r[0] for r in con.execute("DESCRIBE decision_evals").fetchall()}
    if "robust" not in cols:  # databases created before the robust-go flag
        con.execute("ALTER TABLE decision_evals ADD COLUMN robust BOOLEAN")
    return con
