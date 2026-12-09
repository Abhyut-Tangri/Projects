from hashing import compute_hash


def test_hash_stable_for_same_input():
    assert compute_hash(1, "HW1", "2026-09-15T23:59", "assignment") == compute_hash(
        1, "HW1", "2026-09-15T23:59", "assignment"
    )


def test_hash_changes_when_due_at_changes():
    h1 = compute_hash(1, "HW1", "2026-09-15T23:59", "assignment")
    h2 = compute_hash(1, "HW1", "2026-09-16T23:59", "assignment")
    assert h1 != h2


def test_hash_changes_when_course_changes():
    h1 = compute_hash(1, "HW1", "2026-09-15T23:59", "assignment")
    h2 = compute_hash(2, "HW1", "2026-09-15T23:59", "assignment")
    assert h1 != h2
