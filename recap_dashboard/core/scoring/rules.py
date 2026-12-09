"""Default scorer backend: deterministic keyword/category overlap. Zero setup, $0,
no network call beyond the module's own data fetch (SKILL.md §9)."""

_KEYWORD_POINTS = 16       # per distinct keyword matched in title+summary
_TITLE_BONUS = 8           # extra when the keyword appears in the title itself
_CATEGORY_BONUS = 12       # flat bonus for any category/tag match


def matched_keywords(item: dict, config: dict) -> list[str]:
    """Distinct configured keywords found in the item's title+summary (case-insensitive)."""
    title = (item.get("title") or "").lower()
    text = title + " " + (item.get("summary") or "").lower()
    return [kw for kw in config.get("keywords", []) if kw.lower() in text]


def score_item(item: dict, config: dict) -> dict:
    title = (item.get("title") or "").lower()
    matches = matched_keywords(item, config)

    score = 0
    for kw in matches:
        score += _KEYWORD_POINTS
        if kw.lower() in title:
            score += _TITLE_BONUS

    categories = {c.lower() for c in config.get("categories", [])}
    tags = {t.lower() for t in item.get("tags", [])}
    category_hit = bool(categories & tags)
    if category_hit:
        score += _CATEGORY_BONUS

    score = min(100, score)

    if matches:
        shown = ", ".join(matches[:3])
        why = f"Directly touches {shown} — topics you follow."
    elif category_hit:
        why = "No direct keyword match, but it sits in a category you follow."
    else:
        why = "Broadly adjacent to your interests; no direct keyword or category match."
    return {"score": score, "why_it_matters": why}
