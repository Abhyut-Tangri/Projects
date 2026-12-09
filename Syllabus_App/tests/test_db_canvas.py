import pytest

import config
import db


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "test.db"))
    db.init_db()


def test_migration_adds_new_columns_idempotently(isolated_db):
    with db.get_conn() as conn:
        course_cols = {row["name"] for row in conn.execute("PRAGMA table_info(courses)")}
        assignment_cols = {row["name"] for row in conn.execute("PRAGMA table_info(assignments)")}
    assert "canvas_course_id" in course_cols
    assert "external_id" in assignment_cols

    # Re-running init_db (as if the app restarted) must not error.
    db.init_db()


def test_canvas_sync_adopts_matching_syllabus_row(isolated_db):
    course_id = db.create_course("CS 101", 1)
    syllabus_id = db.upsert_assignment(course_id, "HW1", "2026-09-15T23:59", "assignment")

    adopted_id = db.upsert_assignment_from_canvas(course_id, "999", "HW1", "2026-09-15T23:59", "assignment")

    assert adopted_id == syllabus_id
    row = db.get_assignment(adopted_id)
    assert row["source"] == "canvas"
    assert row["external_id"] == "999"

    with db.get_conn() as conn:
        count = conn.execute("SELECT COUNT(*) AS n FROM assignments").fetchone()["n"]
    assert count == 1


def test_canvas_sync_creates_new_row_when_no_match(isolated_db):
    course_id = db.create_course("CS 101", 1)
    new_id = db.upsert_assignment_from_canvas(course_id, "555", "Quiz 1", "2026-09-20T23:59", "assignment")

    row = db.get_assignment(new_id)
    assert row["source"] == "canvas"
    assert row["external_id"] == "555"


def test_canvas_sync_preserves_calendar_event_id_on_update(isolated_db):
    course_id = db.create_course("CS 101", 1)
    assignment_id = db.upsert_assignment_from_canvas(course_id, "555", "Quiz 1", "2026-09-20T23:59", "assignment")
    db.mark_pushed(assignment_id, "gcal-event-1", "somehash")

    db.upsert_assignment_from_canvas(course_id, "555", "Quiz 1", "2026-09-21T23:59", "assignment")

    row = db.get_assignment(assignment_id)
    assert row["calendar_event_id"] == "gcal-event-1"
    assert row["last_seen_hash"] == "somehash"
    assert row["due_at"] == "2026-09-21T23:59"
