"""Validates a module's output against the standard item shape (SKILL.md §4)."""

_STRING_FIELDS = ("id", "title", "source", "summary", "why_it_matters", "url", "date")


def validate_items(module_id: str, items: list) -> list[dict]:
    if not isinstance(items, list):
        raise ValueError(f"{module_id}: run() must return a list, got {type(items).__name__}")
    seen_ids: set[str] = set()
    for i, item in enumerate(items):
        where = f"{module_id}: item {i}"
        if not isinstance(item, dict):
            raise ValueError(f"{where} is not a dict")
        for field in _STRING_FIELDS:
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError(f"{where} missing/empty string field {field!r}")
        score = item.get("score")
        if not isinstance(score, int) or not 0 <= score <= 100:
            raise ValueError(f"{where} score must be an int 0-100, got {score!r}")
        tags = item.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ValueError(f"{where} tags must be a list of strings")
        if item["id"] in seen_ids:
            raise ValueError(f"{where} duplicate id {item['id']!r}")
        seen_ids.add(item["id"])
    return items
