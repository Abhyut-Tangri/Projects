import os
from datetime import datetime, timedelta

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

import config
from hashing import compute_hash
from reminders import REMINDERS

SCOPES = ["https://www.googleapis.com/auth/calendar.events"]

_service = None


def get_calendar_service():
    global _service
    if _service is not None:
        return _service

    creds = None
    if os.path.exists(config.TOKEN_PATH):
        creds = Credentials.from_authorized_user_file(config.TOKEN_PATH, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(config.CLIENT_SECRETS_PATH, SCOPES)
            creds = flow.run_local_server(port=0)
        os.makedirs(os.path.dirname(config.TOKEN_PATH) or ".", exist_ok=True)
        with open(config.TOKEN_PATH, "w") as f:
            f.write(creds.to_json())

    _service = build("calendar", "v3", credentials=creds)
    return _service


def build_event_body(assignment, course_name: str, color_id: int) -> dict:
    due_at = datetime.fromisoformat(assignment["due_at"])
    end_at = due_at + timedelta(minutes=30)
    return {
        "summary": assignment["title"],
        "description": f"{assignment['type'].title()} — {course_name}",
        "start": {"dateTime": due_at.isoformat(), "timeZone": config.TIMEZONE},
        "end": {"dateTime": end_at.isoformat(), "timeZone": config.TIMEZONE},
        "colorId": str(color_id),
        "reminders": {"useDefault": False, "overrides": REMINDERS[assignment["type"]]},
    }


def push_assignment(service, assignment) -> str:
    """Create, update, or skip a single reviewed assignment against Calendar.

    Returns one of "created", "updated", "skipped".
    """
    import db

    new_hash = compute_hash(
        assignment["course_id"], assignment["title"], assignment["due_at"], assignment["type"]
    )
    event_body = build_event_body(assignment, assignment["course_name"], assignment["course_color_id"])

    if assignment["calendar_event_id"] is None:
        event = service.events().insert(calendarId=config.GOOGLE_CALENDAR_ID, body=event_body).execute()
        db.mark_pushed(assignment["id"], event["id"], new_hash)
        return "created"

    if new_hash == assignment["last_seen_hash"]:
        return "skipped"

    try:
        event = service.events().update(
            calendarId=config.GOOGLE_CALENDAR_ID,
            eventId=assignment["calendar_event_id"],
            body=event_body,
        ).execute()
        db.mark_pushed(assignment["id"], event["id"], new_hash)
        return "updated"
    except HttpError as e:
        if e.resp.status == 404:
            event = service.events().insert(calendarId=config.GOOGLE_CALENDAR_ID, body=event_body).execute()
            db.mark_pushed(assignment["id"], event["id"], new_hash)
            return "created"
        raise
