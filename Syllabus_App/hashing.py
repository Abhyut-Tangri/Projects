import hashlib


def compute_hash(course_id: int, title: str, due_at: str, type_: str) -> str:
    raw = f"{course_id}|{title}|{due_at}|{type_}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()
