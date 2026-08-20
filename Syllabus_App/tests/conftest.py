import os

# Config module reads these at import time; set dummy values before any
# test module imports app/extraction/config so tests don't need a real .env.
os.environ.setdefault("ANTHROPIC_API_KEY", "test-key")
os.environ.setdefault("GOOGLE_CALENDAR_ID", "test-calendar-id")
