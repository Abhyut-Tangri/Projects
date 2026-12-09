import os
import uuid

from flask import Flask, flash, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

import config
import db
from calendar_sync import get_calendar_service, push_assignment
from extraction import InvalidDueDate, combine_due_at, extract_assignments, pdf_to_text

app = Flask(__name__)
app.secret_key = config.FLASK_SECRET_KEY

UPLOAD_DIR = "data/uploads"


@app.route("/")
def index():
    courses = db.list_courses()
    pending_count = len(db.list_assignments_by_status("pending_review", "reviewed"))
    return render_template("index.html", courses=courses, pending_count=pending_count)


@app.route("/courses")
def courses_list():
    return render_template("courses.html", courses=db.list_courses())


@app.route("/courses", methods=["POST"])
def courses_create():
    name = request.form["name"].strip()
    color_id = int(request.form["color_id"])
    if not name:
        flash("Course name is required.")
        return redirect(url_for("courses_list"))
    if db.get_course_by_name(name):
        flash(f"A course named '{name}' already exists.")
        return redirect(url_for("courses_list"))
    db.create_course(name, color_id)
    return redirect(url_for("courses_list"))


@app.route("/courses/<int:course_id>/edit", methods=["POST"])
def courses_edit(course_id):
    name = request.form["name"].strip()
    color_id = int(request.form["color_id"])
    db.update_course(course_id, name, color_id)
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
