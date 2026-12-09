# Syllabus → Calendar Auto-Scheduler

Upload a syllabus PDF, extract assignments/exams/readings with Groq, review and correct them,
then push them into a single Google Calendar with type-specific reminders.

## One-time setup

1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and fill in:
   - `GROQ_API_KEY` (get one free at [console.groq.com](https://console.groq.com))
   - `GOOGLE_CALENDAR_ID` (see step 5 below)
   - `TIMEZONE` (IANA name, e.g. `America/Chicago`)
3. Google Cloud Console (do this once):
   - Create/select a project, enable the **Google Calendar API**.
   - OAuth consent screen → External → add your own Google account as a **Test user**.
   - Credentials → Create Credentials → OAuth client ID → **Desktop app** → download the JSON,
     save it as `credentials/client_secret.json`.
4. After your first successful push (step below triggers a browser OAuth consent), go back to
   the OAuth consent screen and switch publishing status to **"In production"** — otherwise the
   refresh token can expire after 7 days. You'll still see an "unverified app" warning on future
   re-consents; click "Advanced → Go to app" to proceed.
5. In Google Calendar, manually create one dedicated calendar (e.g. "Syllabus Auto-Scheduler"),
   open its Settings, and copy the Calendar ID into `.env` as `GOOGLE_CALENDAR_ID`.

## Running

```
python app.py
```

Open `http://127.0.0.1:5000`, create your courses (each gets a Google Calendar `colorId` 1-11),
then upload a syllabus PDF for a course.

## Flow

1. **Upload** a PDF for a course → Claude extracts assignments/exams/readings.
2. **Review** the extracted table — fix any bad extractions, change type/course, or discard rows.
3. **Push** to Calendar — creates new events, updates changed ones, and skips unchanged ones
   (safe to re-run after editing or re-uploading a syllabus).

## iOS "Due Soon" widget

See `widget/README.md` for a Scriptable home-screen widget that shows upcoming due dates
via the calendar's free secret ICS feed.

## Tests

```
pip install -r requirements-dev.txt
pytest
```

## Manual end-to-end verification

1. Prepare one sample syllabus PDF with: some rows with explicit times, some without, at least
   one exam and one reading item, and one deliberately malformed/ambiguous date.
2. Create two courses with visibly distinct colors.
3. Upload the PDF, check the review table looks sane, hand-fix the one bad extraction.
4. Push — first push opens a browser for OAuth consent.
5. In Google Calendar, confirm colorId per course and reminders per type (assignment: 24h+1h,
   exam: 3d+1d, reading: 24h).
6. Restart the app and push again — no OAuth popup (token reused).
7. Re-upload the same PDF unchanged → push → `0 created, 0 updated`, no duplicate events.
8. Edit one due date in Review → push → `1 updated`, same Calendar event (moved date, not
   duplicated), reminders still intact.
9. Add one new due date and re-run → `1 created`, prior events untouched.
