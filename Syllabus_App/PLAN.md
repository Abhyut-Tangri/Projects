# Syllabus App — Phase 4 (Canvas LMS ingestion) + Phase 6 (iOS widget)

> Status: v1 (PDF syllabus → Claude extraction → review UI → idempotent Google Calendar
> push) is already built and working — see `README.md`. Everything below is **planned but
> not yet implemented**: Canvas ingestion and the iOS widget.

## Context

The v1 app is already built and verified at `C:\Users\abhyu\dev\Projects\Syllabus_App`. Two follow-on pieces from the original project brief were deferred at the time and are now in scope:

- **Phase 4 — Canvas LMS integration**: not every course hands out a PDF syllabus with all due dates; Canvas's REST API is a more reliable, always-current source for courses that use it. Canvas assignments should merge into the exact same `assignments` table and the exact same review→push pipeline already built — Canvas becomes the source of truth for an item when both a syllabus-extracted and a Canvas-synced version of it exist.
- **Phase 6 — iOS home-screen widget**: a "what's due soon" glance without opening Calendar. Per the project's own non-goals (no custom app, no custom notification infra), this leans entirely on Google Calendar's existing free secret-ICS-feed feature — the only new code is a Scriptable widget script that reads it. No new Flask/DB work at all for this half.

Both pieces are additive to the existing app; neither touches the syllabus-PDF extraction path.

---

## Part A — Canvas LMS ingestion

### Schema change + idempotent migration

Add `canvas_course_id` (nullable INTEGER) to `courses` and `external_id` (nullable TEXT) to `assignments` in `schema.sql`'s `CREATE TABLE` statements (fresh installs get it for free). Since `schema.sql` only runs `CREATE TABLE IF NOT EXISTS` (a no-op against an already-existing table), `db.py::init_db()` must also apply an idempotent migration for the already-running database:

```python
def init_db():
    with get_conn() as conn:
        with open("schema.sql", "r", encoding="utf-8") as f:
            conn.executescript(f.read())
        _apply_migrations(conn)

def _apply_migrations(conn):
    course_cols = {row["name"] for row in conn.execute("PRAGMA table_info(courses)")}
    if "canvas_course_id" not in course_cols:
        conn.execute("ALTER TABLE courses ADD COLUMN canvas_course_id INTEGER")
    assignment_cols = {row["name"] for row in conn.execute("PRAGMA table_info(assignments)")}
    if "external_id" not in assignment_cols:
        conn.execute("ALTER TABLE assignments ADD COLUMN external_id TEXT")
    conn.execute(
        """CREATE UNIQUE INDEX IF NOT EXISTS idx_assignments_source_external_id
           ON assignments(source, external_id) WHERE external_id IS NOT NULL"""
    )
```
(The new index must be created here, not in `schema.sql`, since it references `external_id`, which won't exist yet on an unmigrated DB when `executescript` runs.)

### New `canvas_sync.py`

- `list_canvas_assignments(canvas_course_id)`: `GET {CANVAS_BASE_URL}/api/v1/courses/{id}/assignments`, `Authorization: Bearer {CANVAS_ACCESS_TOKEN}`, `per_page=100`, follows `resp.links["next"]["url"]` (via `requests`) until exhausted.
- `parse_canvas_due_at(due_at_utc)`: converts Canvas's UTC ISO8601 `due_at` into the same naive local-datetime string convention `extraction.combine_due_at` already produces, via stdlib `zoneinfo.ZoneInfo(config.TIMEZONE)`; returns `None` (caller skips) when Canvas has no due date.
- `classify_type(name)`: regex `\b(exam|midterm|final)\b` → `"exam"`, else `"assignment"`. Canvas readings are explicitly out of scope this pass (readings still only come from the syllabus PDF path).
- `sync_course_from_canvas(course)` / `sync_all_canvas_courses()`: iterates Canvas-mapped courses (`canvas_course_id` set), calls `db.upsert_assignment_from_canvas` per item, catches `CanvasAPIError` **per course** so one bad token/course doesn't abort the rest, returns per-course `{"created", "updated", "skipped"}` counts (or `{"error": msg}`).

### New `db.upsert_assignment_from_canvas(course_id, external_id, title, due_at, type_)`

Mirrors `upsert_assignment`: key first on `(source='canvas', external_id)`; if not found, fall back to the existing `(course_id, title)` unique index so a Canvas sync **adopts** a matching syllabus-sourced row (sets `source='canvas'`, `external_id`) instead of duplicating it — this is the "Canvas as source of truth" behavior. Preserves `calendar_event_id`/`last_seen_hash` on update, identical to `upsert_assignment`. Also extend `create_course`/`update_course` to accept an optional `canvas_course_id` param (default `None`, backward compatible).

### Config, deps, UI

- `config.py`: `CANVAS_BASE_URL = os.environ.get(...)`, `CANVAS_ACCESS_TOKEN = os.environ.get(...)` — both optional; app runs fine with Canvas unconfigured.
- `.env.example`: add `CANVAS_BASE_URL` / `CANVAS_ACCESS_TOKEN` placeholders.
- `requirements.txt`: add `requests>=2.31`.
- `app.py`: extend `courses_create`/`courses_edit` to parse an optional `canvas_course_id` form field and pass through to `db`. New route `POST /canvas/sync` calls `sync_all_canvas_courses()`, flashes a per-course created/updated/skipped (or error) summary mirroring the existing `/extract` flash pattern, redirects to `/review` — Canvas items land as `status='pending_review'` and flow through the **unmodified** review/push UI.
- `templates/courses.html`: add a "Canvas Course ID" field to both the per-row edit form and the "Add a course" form.
- `templates/index.html`: add a "Sync Canvas" button (its own small POST form) next to the existing upload form.
- `templates/review.html`: add a read-only `Source` column (`{{ a.source }}`) so `syllabus` vs `canvas` rows are visually distinguishable during review — purely additive, doesn't touch the save path.
- `calendar_sync.py` needs **no changes** — it already pushes generically over any `assignments` row regardless of `source`.

### Verification

1. Set `CANVAS_BASE_URL`/`CANVAS_ACCESS_TOKEN` in `.env`, restart the app, confirm `PRAGMA table_info` shows the new columns on the existing `data/app.db` (migration ran) and a second restart doesn't error (idempotent).
2. Map a real course to a Canvas course ID, click "Sync Canvas", confirm the flash summary and that items appear in `/review` with `source='canvas'`.
3. **Adoption test**: pre-create a syllabus-sourced assignment whose title exactly matches a real Canvas assignment name; after syncing, confirm the *same row id* now has `source='canvas'` + `external_id` set (no duplicate).
4. **Idempotency test**: sync again with no Canvas-side changes — counts show "updated", row count unchanged, `calendar_event_id`/`last_seen_hash` on any already-pushed row preserved.
5. Confirm a Canvas assignment with no due date is skipped (not created).
6. Push a synced Canvas item through `/push` — confirm it creates a Calendar event exactly like a syllabus-sourced item (proves `calendar_sync.py` needed no changes).
7. Temporarily break one course's Canvas mapping (bad token or bad id) while another course is correctly mapped — confirm the flash shows an error for the broken course while the other still syncs.

---

## Part B — iOS "Due Soon" widget (Scriptable)

Google Calendar already provides a free, secret, read-only ICS feed per calendar (Settings → the calendar → Integrate calendar → "Secret address in iCal format") — no Flask endpoint should be built to duplicate this. `calendar_sync.py::build_event_body` already writes `description: "{Type} — {CourseName}"` into every event, so the widget can recover course/type from the feed with no app changes.

### New files (both net-new; nothing in the Flask app is touched)

- **`widget/syllabus_widget.js`** — self-contained Scriptable script (no npm, no deps):
  - **Secret handling**: the ICS URL is never hardcoded. `getIcsUrl()` reads from iOS `Keychain` (`Keychain.contains/get/set("syllabus_ics_url")`); if empty and running inside the Scriptable app (`!config.runsInWidget`), prompts once via `Alert` (text field + Save/Cancel) and caches the result. If empty while actually running *as* a widget (no UI context available), renders a static "open the script in Scriptable to finish setup" tile instead of attempting a prompt.
  - **Fetch**: `new Request(url)` with `timeoutInterval = 20`, `await req.loadString()`, wrapped in try/catch so a network failure renders an error message tile instead of a crash/blank widget.
  - **Minimal RFC 5545 parser** (plain JS): line-unfolding per §3.1, `BEGIN:VEVENT`/`END:VEVENT` block extraction, property/parameter splitting (first `:`, then `;`), text unescaping (`\,` `\;` `\n` `\\`), and `DTSTART` parsing for both all-day (`YYYYMMDD`) and date-time (`YYYYMMDDTHHMMSS[Z]`) forms. Since this is a personal, single-timezone tool, a floating/`TZID` timestamp is treated as the device's local wall-clock time (documented simplification in `widget/README.md`) rather than doing full IANA tz conversion in the widget script.
  - **Course/type split**: parses `DESCRIPTION` on the exact `" — "` separator `build_event_body` writes.
  - **Filter/sort/render**: keep events with `dtstart >= now`, sort ascending, take top `MAX_ITEMS` (constant, default 3). Build a `ListWidget` — header "Due Soon", one `WidgetStack` per item (title, course, and a live-updating relative due time via `stack.addDate(dtstart).applyRelativeStyle()`), empty state "Nothing due soon." (plain text, no emoji).
  - **Entry point**: `Script.setWidget(widget)` when `config.runsInWidget`, else `await widget.presentSmall()` for in-app preview — the standard Scriptable pattern, confirmed against the official docs.
- **`widget/README.md`** — manual setup: install Scriptable from the App Store; get the calendar's secret ICS URL (with an explicit warning never to commit it to git); paste `syllabus_widget.js` into a new Scriptable script (or sync via the Scriptable iCloud Drive folder); run it once manually in-app to trigger the Keychain prompt and confirm the preview renders real data; add a small/medium home-screen widget pointed at the script; note that iOS — not the script — controls widget refresh timing (typically 15–60+ min), so Calendar changes won't appear instantly; to point at a different calendar later, run `Keychain.remove("syllabus_ics_url")` once in Scriptable's console.
- `README.md`: add a one-line pointer to `widget/README.md`.

### Verification

1. Run the script manually in Scriptable with an empty Keychain → confirm the Alert prompt appears, paste the real secret ICS URL → confirm the preview renders real upcoming items (title, course, relative due date) from the calendar the Flask app already populated.
2. Run again → confirm no prompt (Keychain fast path), same correct render.
3. Feed a bad/garbage URL → confirm a graceful error tile, not a crash.
4. Confirm the empty-state render ("Nothing due soon.") when there's nothing upcoming.
5. Add the actual home-screen widget (small and medium) and confirm it renders without opening the app.
6. `grep -r "calendar.google.com/calendar/ical" widget/` (or equivalent) before ever committing, to confirm the secret URL never ended up literally in a tracked file.

---

## Critical files

- `schema.sql`
- `db.py`
- `canvas_sync.py` (new)
- `app.py`
- `config.py`
- `templates/courses.html`, `index.html`, `review.html`
- `widget/syllabus_widget.js` (new)
- `widget/README.md` (new)
