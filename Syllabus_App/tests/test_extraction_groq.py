import json

import pytest

import extraction


class _FakeMessage:
    def __init__(self, content):
        self.content = content


class _FakeChoice:
    def __init__(self, content):
        self.message = _FakeMessage(content)


class _FakeResponse:
    def __init__(self, content):
        self.choices = [_FakeChoice(content)]


class _FakeCompletions:
    def __init__(self, content):
        self._content = content

    def create(self, **kwargs):
        return _FakeResponse(self._content)


class _FakeChat:
    def __init__(self, content):
        self.completions = _FakeCompletions(content)


class _FakeGroqClient:
    def __init__(self, content):
        self.chat = _FakeChat(content)


def _patch_groq(monkeypatch, content):
    monkeypatch.setattr(extraction, "Groq", lambda api_key: _FakeGroqClient(content))


def test_extract_assignments_parses_valid_json(monkeypatch):
    payload = {
        "items": [
            {
                "course": "CS 101",
                "title": "HW1",
                "due_date": "2026-09-15",
                "due_time": "23:59",
                "type": "assignment",
            }
        ]
    }
    _patch_groq(monkeypatch, json.dumps(payload))

    result = extraction.extract_assignments("some syllabus text", "CS 101")

    assert len(result.items) == 1
    assert result.items[0].title == "HW1"
    assert result.items[0].type == "assignment"


def test_extract_assignments_raises_on_malformed_json(monkeypatch):
    _patch_groq(monkeypatch, "not json at all")

    with pytest.raises(extraction.ExtractionError):
        extraction.extract_assignments("some syllabus text", "CS 101")


def test_extract_assignments_raises_on_schema_mismatch(monkeypatch):
    _patch_groq(monkeypatch, json.dumps({"items": [{"course": "CS 101"}]}))

    with pytest.raises(extraction.ExtractionError):
        extraction.extract_assignments("some syllabus text", "CS 101")
