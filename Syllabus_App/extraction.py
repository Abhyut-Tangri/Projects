from datetime import date, datetime, time

import anthropic
import pdfplumber

import config
from models import ExtractionResult

EXTRACTION_SYSTEM = """You extract graded deliverables and required-reading due dates from a
university syllabus. Return every assignment, project, homework, quiz, exam, midterm, final,
and required reading that has an explicit due/exam date. Do not invent items that aren't in
the text. Classify each item's type as exactly one of: assignment, exam, reading (quizzes and
projects count as assignment; midterms/finals count as exam). Normalize dates to ISO
YYYY-MM-DD. Only set due_time if the syllabus states a specific time (e.g., "in class 2pm",
"11:59pm") - otherwise leave it null; do not guess a time."""


def pdf_to_text(path: str) -> str:
    chunks = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                chunks.append(text)
    return "\n\n".join(chunks)


def extract_assignments(syllabus_text: str, course_hint: str) -> ExtractionResult:
    client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)
    response = client.messages.parse(
        model="claude-opus-5",
        max_tokens=16000,
        system=EXTRACTION_SYSTEM,
        messages=[{
            "role": "user",
            "content": f"Course: {course_hint}\n\nSyllabus text:\n\n{syllabus_text}",
        }],
        output_format=ExtractionResult,
    )
    return response.parsed_output


class InvalidDueDate(ValueError):
    pass


def combine_due_at(due_date: str, due_time: str | None) -> str:
    """Combine an ISO date and optional HH:MM time into an ISO local datetime,
    defaulting to 23:59 when no time was extracted."""
    try:
        parsed_date = date.fromisoformat(due_date)
    except ValueError as e:
        raise InvalidDueDate(f"Invalid due_date {due_date!r}: {e}") from e

    if due_time:
        try:
            hour, minute = due_time.split(":")
            parsed_time = time(int(hour), int(minute))
        except (ValueError, TypeError) as e:
            raise InvalidDueDate(f"Invalid due_time {due_time!r}: {e}") from e
    else:
        parsed_time = time(23, 59)

    return datetime.combine(parsed_date, parsed_time).isoformat(timespec="minutes")
