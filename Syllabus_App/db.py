import os
import sqlite3
from contextlib import contextmanager

import config


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(config.DB_PATH) or ".", exist_ok=True)
    conn = sqlite3.connect(config.DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


@contextmanager
def get_conn():
    conn = _connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        with open("schema.sql", "r", encoding="utf-8") as f:
            conn.executescript(f.read())


# --- courses ---

def list_courses():
    with get_conn() as conn:
        return conn.execute("SELECT * FROM courses ORDER BY name").fetchall()


def get_course(course_id: int):
    with get_conn() as conn:
        return conn.execute("SELECT * FROM courses WHERE id = ?", (course_id,)).fetchone()


def get_course_by_name(name: str):
    with get_conn() as conn:
        return conn.execute("SELECT * FROM courses WHERE name = ?", (name,)).fetchone()


def create_course(name: str, color_id: int):
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO courses (name, color_id) VALUES (?, ?)", (name, color_id)
        )
        return cur.lastrowid


def update_course(course_id: int, name: str, color_id: int):
    with get_conn() as conn:
        conn.execute(
            "UPDATE courses SET name = ?, color_id = ? WHERE id = ?",
            (name, color_id, course_id),
        )


# --- assignments ---

def upsert_assignment(course_id: int, title: str, due_at: str, type_: str):
    """Reconcile an extracted item against an existing (course_id, title) row.

    Existing rows keep their calendar_event_id/last_seen_hash so the push-time
    hash comparison can detect what actually changed.
    """
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM assignments WHERE course_id = ? AND title = ?",
            (course_id, title),
        ).fetchone()
        if existing:
            conn.execute(
                """UPDATE assignments
                   SET due_at = ?, type = ?, status = 'pending_review',
                       updated_at = datetime('now')
                   WHERE id = ?""",
                (due_at, type_, existing["id"]),
            )
            return existing["id"]
        cur = conn.execute(
            """INSERT INTO assignments
               (course_id, title, due_at, type, status, calendar_event_id, last_seen_hash)
               VALUES (?, ?, ?, ?, 'pending_review', NULL, '')""",
            (course_id, title, due_at, type_),
        )
        return cur.lastrowid


def list_assignments_by_status(*statuses: str):
    placeholders = ",".join("?" for _ in statuses)
    with get_conn() as conn:
        return conn.execute(
            f"""SELECT a.*, c.name AS course_name, c.color_id AS course_color_id
                FROM assignments a JOIN courses c ON c.id = a.course_id
                WHERE a.status IN ({placeholders})
                ORDER BY a.due_at""",
            statuses,
        ).fetchall()


def get_assignment(assignment_id: int):
    with get_conn() as conn:
        return conn.execute(
            """SELECT a.*, c.name AS course_name, c.color_id AS course_color_id
               FROM assignments a JOIN courses c ON c.id = a.course_id
               WHERE a.id = ?""",
            (assignment_id,),
        ).fetchone()


def update_assignment_fields(assignment_id: int, title: str, due_at: str, type_: str, course_id: int):
    with get_conn() as conn:
        conn.execute(
            """UPDATE assignments
               SET title = ?, due_at = ?, type = ?, course_id = ?, status = 'reviewed',
                   updated_at = datetime('now')
               WHERE id = ?""",
            (title, due_at, type_, course_id, assignment_id),
        )


def delete_assignment(assignment_id: int):
    with get_conn() as conn:
        conn.execute("DELETE FROM assignments WHERE id = ?", (assignment_id,))


def mark_pushed(assignment_id: int, calendar_event_id: str, last_seen_hash: str):
    with get_conn() as conn:
        conn.execute(
            """UPDATE assignments
               SET calendar_event_id = ?, last_seen_hash = ?, status = 'pushed',
                   updated_at = datetime('now')
               WHERE id = ?""",
            (calendar_event_id, last_seen_hash, assignment_id),
        )
