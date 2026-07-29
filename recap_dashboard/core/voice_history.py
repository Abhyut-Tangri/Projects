"""Sole owner of voice_history.db — no other code may open this SQLite file.

Mirrors dedup.py's ownership pattern (SKILL.md §5) without extending it: a
separate database file so dedup.py's recap_state.db exclusivity contract is
never touched. Any trigger that lands in POST /api/voice/command (hotkey,
button, future wake-word) gets logged here through that one route.
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "voice_history.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS voice_commands (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT NOT NULL,
    transcript      TEXT NOT NULL,
    action          TEXT NOT NULL,
    tab_id          TEXT,
    result_summary  TEXT
);
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(_SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def log_command(
    transcript: str,
    action: str,
    tab_id: str | None,
    result_summary: str | None,
) -> None:
    """Shell-only: called once per voice command, matched or not."""
    with _connect() as conn:
        conn.execute(
            "INSERT INTO voice_commands (ts, transcript, action, tab_id, result_summary) "
            "VALUES (?, ?, ?, ?, ?)",
            (_now(), transcript, action, tab_id, result_summary),
        )


def get_recent(limit: int = 20) -> list[dict]:
    """Newest first."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT id, ts, transcript, action, tab_id, result_summary "
            "FROM voice_commands ORDER BY id DESC LIMIT ?",
            (max(1, min(limit, 100)),),
        ).fetchall()
    keys = ("id", "ts", "transcript", "action", "tab_id", "result_summary")
    return [dict(zip(keys, row)) for row in rows]


def clear_history() -> None:
    with _connect() as conn:
        conn.execute("DELETE FROM voice_commands")
