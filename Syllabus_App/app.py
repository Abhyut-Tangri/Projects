import os
import uuid

from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

import config
import db
from calendar_sync import get_calendar_service, push_assignment
from canvas_sync import sync_all_canvas_courses
from extraction import (
    ExtractionError,
    InvalidDueDate,
    combine_due_at,
    extract_assignments,
    pdf_to_text,
)

app = Flask(__name__)
app.secret_key = config.FLASK_SECRET_KEY

UPLOAD_DIR = "data/uploads"

# Google Calendar's actual eventColor palette, keyed by colorId (1-11), so the UI's
# course color swatches match what the pushed events will really look like.
GOOGLE_CALENDAR_COLORS = {
    1: "#7986cb",   # Lavender
    2: "#33b679",   # Sage
    3: "#8e24aa",   # Grape
    4: "#e67c73",   # Flamingo
    5: "#f6bf26",   # Banana
    6: "#f4511e",   # Tangerine
    7: "#039be5",   # Peacock
    8: "#616161",   # Graphite
    9: "#3f51b5",   # Blueberry
    10: "#0b8043",  # Basil
    11: "#d60000",  # Tomato
}


@app.context_processor
def inject_calendar_colors():
    return {"calendar_colors": GOOGLE_CALENDAR_COLORS}


@app.route("/")
def index():
    courses = db.list_courses()
    pending_count = len(db.list_assignments_by_status("pending_review", "reviewed"))
    return render_template("index.html", courses=courses, pending_count=pending_count)


@app.route("/courses")
def courses_list():
    return render_template("courses.html", courses=db.list_courses())


def _parse_canvas_course_id():
    raw = request.form.get("canvas_course_id", "").strip()
    return int(raw) if raw else None


@app.route("/courses", methods=["POST"])
def courses_create():
    name = request.form["name"].strip()
    color_id = int(request.form["color_id"])
    canvas_course_id = _parse_canvas_course_id()
    if not name:
        flash("Course name is required.")
        return redirect(url_for("courses_list"))
    if db.get_course_by_name(name):
        flash(f"A course named '{name}' already exists.")
        return redirect(url_for("courses_list"))
    db.create_course(name, color_id, canvas_course_id)
    return redirect(url_for("courses_list"))


@app.route("/courses/<int:course_id>/edit", methods=["POST"])
def courses_edit(course_id):
    name = request.form["name"].strip()
    color_id = int(request.form["color_id"])
    canvas_course_id = _parse_canvas_course_id()
    db.update_course(course_id, name, color_id, canvas_course_id)
    return redirect(url_for("courses_list"))


@app.route("/extract", methods=["POST"])
def extract():
    course_id = int(request.form["course_id"])
    course = db.get_course(course_id)
    if course is None:
        flash("Select a valid course before extracting.")
        return redirect(url_for("index"))

    uploaded = request.files.get("syllabus")
    if not uploaded or not uploaded.filename:
        flash("Choose a PDF file to upload.")
        return redirect(url_for("index"))

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    filename = f"{uuid.uuid4().hex}_{secure_filename(uploaded.filename)}"
    path = os.path.join(UPLOAD_DIR, filename)
    uploaded.save(path)

    try:
        text = pdf_to_text(path)
        result = extract_assignments(text, course["name"])
    except ExtractionError as e:
        flash(f"Extraction failed: {e}")
        return redirect(url_for("index"))
    finally:
        os.remove(path)

    existing_titles = {
        a["title"]
        for a in db.list_assignments_by_status("pending_review", "reviewed", "pushed")
        if a["course_id"] == course_id
    }

    created, updated, skipped = 0, 0, 0
    for item in result.items:
        try:
            due_at = combine_due_at(item.due_date, item.due_time)
        except InvalidDueDate as e:
            flash(f"Skipped '{item.title}': {e}")
            skipped += 1
            continue
        db.upsert_assignment(course_id, item.title, due_at, item.type)
        if item.title in existing_titles:
            updated += 1
        else:
            created += 1

    flash(f"Extraction complete: {created} new, {updated} updated, {skipped} skipped.")
    return redirect(url_for("review"))


@app.route("/canvas/sync", methods=["POST"])
def canvas_sync():
    results = sync_all_canvas_courses()
    if not results:
        flash("No courses are mapped to a Canvas course ID yet.")
        return redirect(url_for("review"))

    summary_parts = []
    for course_name, counts in results.items():
        if "error" in counts:
            summary_parts.append(f"{course_name}: error ({counts['error']})")
        else:
            summary_parts.append(
                f"{course_name}: {counts['created']} new, {counts['updated']} updated, "
                f"{counts['skipped']} skipped"
            )
    flash("Canvas sync complete — " + "; ".join(summary_parts))
    return redirect(url_for("review"))


@app.route("/review")
def review():
    assignments = db.list_assignments_by_status("pending_review", "reviewed")
    courses = db.list_courses()
    return render_template("review.html", assignments=assignments, courses=courses)


def _save_review_form():
    """Persist edits submitted from the review table. Shared by /review and /push."""
    ids = request.form.getlist("assignment_id")
    for assignment_id in ids:
        if request.form.get(f"discard_{assignment_id}"):
            db.delete_assignment(int(assignment_id))
            continue
        title = request.form[f"title_{assignment_id}"].strip()
        due_at = request.form[f"due_at_{assignment_id}"]
        type_ = request.form[f"type_{assignment_id}"]
        course_id = int(request.form[f"course_id_{assignment_id}"])
        db.update_assignment_fields(int(assignment_id), title, due_at, type_, course_id)


@app.route("/review", methods=["POST"])
def review_save():
    _save_review_form()
    flash("Changes saved.")
    return redirect(url_for("review"))


@app.route("/push", methods=["POST"])
def push():
    _save_review_form()
    reviewed = db.list_assignments_by_status("reviewed")

    service = get_calendar_service()
    results = {"created": [], "updated": [], "skipped": []}
    for assignment in reviewed:
        outcome = push_assignment(service, assignment)
        results[outcome].append(dict(assignment))

    return render_template("push_result.html", results=results)


if __name__ == "__main__":
    db.init_db()
    app.run(debug=True)
