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
        _apply_migrations(conn)


def _apply_migrations(conn):
    course_cols = {row["name"] for row in conn.execute("PRAGMA table_info(courses)")}
    if "canvas_course_id" not in course_cols:
        conn.execute("ALTER TABLE courses ADD COLUMN canvas_course_id INTEGER")
    assignment_cols = {row["name"] for row in conn.execute("PRAGMA table_info(assignments)")}
    if "external_id" not in assignment_cols:
        conn.execute("ALTER TABLE assignments ADD COLUMN external_id TEXT")
    conn.execute(
        """CREATE UNIQUE INDEX IF NOT EXISTS idx_assignments_source_external_id
           ON assignments(source, external_id) WHERE external_id IS NOT NULL"""
    )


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


def create_course(name: str, color_id: int, canvas_course_id: int | None = None):
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO courses (name, color_id, canvas_course_id) VALUES (?, ?, ?)",
            (name, color_id, canvas_course_id),
        )
        return cur.lastrowid


def update_course(course_id: int, name: str, color_id: int, canvas_course_id: int | None = None):
    with get_conn() as conn:
        conn.execute(
            "UPDATE courses SET name = ?, color_id = ?, canvas_course_id = ? WHERE id = ?",
            (name, color_id, canvas_course_id, course_id),
        )


def list_canvas_mapped_courses():
    with get_conn() as conn:
        return conn.execute(
            "SELECT * FROM courses WHERE canvas_course_id IS NOT NULL ORDER BY name"
        ).fetchall()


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


def get_assignment_by_external_id(source: str, external_id: str):
    with get_conn() as conn:
        return conn.execute(
            "SELECT id FROM assignments WHERE source = ? AND external_id = ?",
            (source, external_id),
        ).fetchone()


def get_assignment_by_course_title(course_id: int, title: str):
    with get_conn() as conn:
        return conn.execute(
            "SELECT id FROM assignments WHERE course_id = ? AND title = ?",
            (course_id, title),
        ).fetchone()


def upsert_assignment_from_canvas(course_id: int, external_id: str, title: str, due_at: str, type_: str):
    """Reconcile a Canvas-synced item, adopting a matching syllabus-sourced row if one exists.

    Keys first on (source='canvas', external_id); if not found, falls back to the
    (course_id, title) unique index so a Canvas sync adopts a matching syllabus-sourced
    row (source becomes 'canvas', external_id set) instead of duplicating it. Existing
    rows keep their calendar_event_id/last_seen_hash, identical to upsert_assignment.
    """
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM assignments WHERE source = 'canvas' AND external_id = ?",
            (external_id,),
        ).fetchone()
        if not existing:
            existing = conn.execute(
                "SELECT id FROM assignments WHERE course_id = ? AND title = ?",
                (course_id, title),
            ).fetchone()
        if existing:
            conn.execute(
                """UPDATE assignments
                   SET due_at = ?, type = ?, source = 'canvas', external_id = ?,
                       status = 'pending_review', updated_at = datetime('now')
                   WHERE id = ?""",
                (due_at, type_, external_id, existing["id"]),
            )
            return existing["id"]
        cur = conn.execute(
            """INSERT INTO assignments
               (course_id, title, due_at, type, source, external_id, status,
                calendar_event_id, last_seen_hash)
               VALUES (?, ?, ?, ?, 'canvas', ?, 'pending_review', NULL, '')""",
            (course_id, title, due_at, type_, external_id),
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
