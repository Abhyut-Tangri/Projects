CREATE TABLE IF NOT EXISTS courses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    color_id INTEGER NOT NULL CHECK (color_id BETWEEN 1 AND 11),
    canvas_course_id INTEGER,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS assignments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    course_id INTEGER NOT NULL REFERENCES courses(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    due_at TEXT NOT NULL,
    type TEXT NOT NULL CHECK (type IN ('assignment','exam','reading')),
    source TEXT NOT NULL DEFAULT 'syllabus',
    external_id TEXT,
    status TEXT NOT NULL DEFAULT 'pending_review'
        CHECK (status IN ('pending_review','reviewed','pushed')),
    calendar_event_id TEXT,
    last_seen_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (datetime('now')),
    updated_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE INDEX IF NOT EXISTS idx_assignments_course ON assignments(course_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_assignments_course_title
    ON assignments(course_id, title);
-- idx_assignments_source_external_id is created in db.py::_apply_migrations, not here:
-- it references external_id, which doesn't exist yet on an unmigrated existing DB when
-- executescript runs this file, and executescript aborts the whole script on that error.
