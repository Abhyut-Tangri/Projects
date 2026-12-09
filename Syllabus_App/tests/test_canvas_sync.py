import config
from canvas_sync import classify_type, parse_canvas_due_at


def test_parse_canvas_due_at_converts_utc_to_local_naive_string(monkeypatch):
    monkeypatch.setattr(config, "TIMEZONE", "America/Chicago")
    # CDT is UTC-5 in September.
    assert parse_canvas_due_at("2026-09-16T04:59:00Z") == "2026-09-15T23:59"


def test_parse_canvas_due_at_returns_none_when_missing():
    assert parse_canvas_due_at(None) is None
    assert parse_canvas_due_at("") is None


def test_classify_type_detects_exam_keywords():
    assert classify_type("Midterm 1") == "exam"
    assert classify_type("Final Exam") == "exam"
    assert classify_type("Final") == "exam"


def test_classify_type_defaults_to_assignment():
    assert classify_type("Homework 3") == "assignment"
    assert classify_type("Reflection essay") == "assignment"
