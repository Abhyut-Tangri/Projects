import pytest

from extraction import InvalidDueDate, combine_due_at


def test_combine_due_at_with_explicit_time():
    assert combine_due_at("2026-09-15", "14:30") == "2026-09-15T14:30"


def test_combine_due_at_defaults_to_2359_when_no_time():
    assert combine_due_at("2026-09-15", None) == "2026-09-15T23:59"


def test_combine_due_at_rejects_invalid_date():
    with pytest.raises(InvalidDueDate):
        combine_due_at("not-a-date", None)


def test_combine_due_at_rejects_invalid_time():
    with pytest.raises(InvalidDueDate):
        combine_due_at("2026-09-15", "25:99")
