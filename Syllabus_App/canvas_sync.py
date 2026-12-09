import re
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

import config
import db

EXAM_RE = re.compile(r"\b(exam|midterm|final)\b", re.IGNORECASE)


class CanvasAPIError(Exception):
    pass


def list_canvas_assignments(canvas_course_id):
    """Fetch all assignments for a Canvas course, following pagination via Link headers."""
    url = f"{config.CANVAS_BASE_URL}/api/v1/courses/{canvas_course_id}/assignments"
    headers = {"Authorization": f"Bearer {config.CANVAS_ACCESS_TOKEN}"}
    params = {"per_page": 100}

    items = []
    try:
        while url:
            resp = requests.get(url, headers=headers, params=params, timeout=20)
            resp.raise_for_status()
            items.extend(resp.json())
            next_link = resp.links.get("next")
            url = next_link["url"] if next_link else None
            params = None  # pagination URL already carries query params
    except requests.RequestException as e:
        raise CanvasAPIError(str(e)) from e

    return items


def parse_canvas_due_at(due_at_utc):
    """Convert Canvas's UTC ISO8601 due_at into the same naive local-datetime string
    convention extraction.combine_due_at produces. Returns None when there's no due date."""
    if not due_at_utc:
        return None
    dt_utc = datetime.fromisoformat(due_at_utc.replace("Z", "+00:00"))
    dt_local = dt_utc.astimezone(ZoneInfo(config.TIMEZONE))
    return dt_local.replace(tzinfo=None).isoformat(timespec="minutes")


def classify_type(name):
    return "exam" if EXAM_RE.search(name or "") else "assignment"


def sync_course_from_canvas(course):
    """Sync one Canvas-mapped course. Returns {"created", "updated", "skipped"} counts."""
    counts = {"created": 0, "updated": 0, "skipped": 0}
    assignments = list_canvas_assignments(course["canvas_course_id"])

    for item in assignments:
        due_at = parse_canvas_due_at(item.get("due_at"))
        if due_at is None:
            counts["skipped"] += 1
            continue

        external_id = str(item["id"])
        title = item["name"]
        type_ = classify_type(title)
        existing = db.get_assignment_by_external_id(
            "canvas", external_id
        ) or db.get_assignment_by_course_title(course["id"], title)

        db.upsert_assignment_from_canvas(course["id"], external_id, title, due_at, type_)
        if existing:
            counts["updated"] += 1
        else:
            counts["created"] += 1

    return counts


def sync_all_canvas_courses():
    """Sync every Canvas-mapped course. One bad token/course doesn't abort the rest."""
    results = {}
    for course in db.list_canvas_mapped_courses():
        try:
            results[course["name"]] = sync_course_from_canvas(course)
        except CanvasAPIError as e:
            results[course["name"]] = {"error": str(e)}
    return results
