import pytest

import canvas_sync
import config
import db


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", str(tmp_path / "test.db"))
    db.init_db()

    import app as app_module

    app_module.app.config["TESTING"] = True
    with app_module.app.test_client() as c:
        yield c


def test_canvas_sync_route_flashes_no_mapped_courses(client):
    resp = client.post("/canvas/sync", follow_redirects=True)
    assert resp.status_code == 200
    assert b"No courses are mapped to a Canvas course ID yet." in resp.data


def test_canvas_sync_route_adopts_row_and_lands_in_review(client, monkeypatch):
    course_id = db.create_course("CS 101", 1, canvas_course_id=42)
    db.upsert_assignment(course_id, "HW1", "2026-09-15T23:59", "assignment")

    def fake_list_canvas_assignments(canvas_course_id):
        assert canvas_course_id == 42
        return [{"id": 999, "name": "HW1", "due_at": "2026-09-16T04:59:00Z"}]

    monkeypatch.setattr(canvas_sync, "list_canvas_assignments", fake_list_canvas_assignments)
    monkeypatch.setattr(config, "TIMEZONE", "America/Chicago")

    resp = client.post("/canvas/sync", follow_redirects=True)
    assert resp.status_code == 200
    assert b"CS 101" in resp.data
    assert b"1 updated" in resp.data or b"updated" in resp.data

    assignments = db.list_assignments_by_status("pending_review", "reviewed")
    assert len(assignments) == 1
    assert assignments[0]["source"] == "canvas"
    assert assignments[0]["external_id"] == "999"


def test_canvas_sync_route_isolates_per_course_errors(client, monkeypatch):
    db.create_course("Good Course", 1, canvas_course_id=1)
    db.create_course("Bad Course", 2, canvas_course_id=2)

    def fake_list_canvas_assignments(canvas_course_id):
        if canvas_course_id == 2:
            raise canvas_sync.CanvasAPIError("401 Unauthorized")
        return [{"id": 1, "name": "Quiz", "due_at": "2026-09-16T04:59:00Z"}]

    monkeypatch.setattr(canvas_sync, "list_canvas_assignments", fake_list_canvas_assignments)
    monkeypatch.setattr(config, "TIMEZONE", "America/Chicago")

    resp = client.post("/canvas/sync", follow_redirects=True)
    assert resp.status_code == 200
    assert b"Good Course" in resp.data
    assert b"Bad Course" in resp.data
    assert b"error" in resp.data

    assignments = db.list_assignments_by_status("pending_review", "reviewed")
    assert len(assignments) == 1
    assert assignments[0]["course_name"] == "Good Course"
