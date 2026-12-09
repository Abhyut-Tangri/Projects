"""Sole owner of recap_state.db — no other code may open the SQLite file (SKILL.md §5)."""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "recap_state.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS surfaced_items (
    module_id   TEXT NOT NULL,
    item_id     TEXT NOT NULL,
    surfaced_at TEXT NOT NULL,
    viewed_at   TEXT,
    PRIMARY KEY (module_id, item_id)
);
"""


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.execute(_SCHEMA)
    return conn


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_surfaced_ids(module_id: str) -> set[str]:
    """Modules call this in their filter stage to exclude anything already shown."""
    with _connect() as conn:
        rows = conn.execute(
            "SELECT item_id FROM surfaced_items WHERE module_id = ?", (module_id,)
        ).fetchall()
    return {r[0] for r in rows}


def mark_surfaced(module_id: str, item_ids: list[str]) -> None:
    """Shell-only: called once right after a module's run() returns."""
    now = _now()
    with _connect() as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO surfaced_items (module_id, item_id, surfaced_at) "
            "VALUES (?, ?, ?)",
            [(module_id, item_id, now) for item_id in item_ids],
        )


def mark_viewed(module_id: str, item_id: str) -> None:
    """Shell-only: called when the frontend reports a card click."""
    with _connect() as conn:
        conn.execute(
            "UPDATE surfaced_items SET viewed_at = ? "
            "WHERE module_id = ? AND item_id = ? AND viewed_at IS NULL",
            (_now(), module_id, item_id),
        )


def get_view_state(module_id: str, item_ids: list[str]) -> dict[str, str | None]:
    """Shell-only: viewed_at per item id, for merging dedup state into the current list."""
    if not item_ids:
        return {}
    placeholders = ",".join("?" for _ in item_ids)
    with _connect() as conn:
        rows = conn.execute(
            f"SELECT item_id, viewed_at FROM surfaced_items "
            f"WHERE module_id = ? AND item_id IN ({placeholders})",
            [module_id, *item_ids],
        ).fetchall()
    return {r[0]: r[1] for r in rows}
