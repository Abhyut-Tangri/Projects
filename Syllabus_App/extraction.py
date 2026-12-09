import json
from datetime import date, datetime, time

import pdfplumber
from groq import Groq
from pydantic import ValidationError

import config
from models import ExtractionResult

EXTRACTION_SYSTEM = """You extract graded deliverables and required-reading due dates from a
university syllabus. Return every assignment, project, homework, quiz, exam, midterm, final,
and required reading that has an explicit due/exam date. Do not invent items that aren't in
the text. Classify each item's type as exactly one of: assignment, exam, reading (quizzes and
projects count as assignment; midterms/finals count as exam). Normalize dates to ISO
YYYY-MM-DD. Only set due_time if the syllabus states a specific time (e.g., "in class 2pm",
"11:59pm") - otherwise leave it null; do not guess a time.

Respond with JSON only, matching exactly this schema and nothing else:
{"items": [{"course": string, "title": string, "due_date": "YYYY-MM-DD",
"due_time": "HH:MM" or null, "type": "assignment" | "exam" | "reading"}]}"""


def pdf_to_text(path: str) -> str:
    chunks = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                chunks.append(text)
    return "\n\n".join(chunks)


class ExtractionError(Exception):
    pass


def extract_assignments(syllabus_text: str, course_hint: str) -> ExtractionResult:
    client = Groq(api_key=config.GROQ_API_KEY)
    response = client.chat.completions.create(
        model=config.GROQ_MODEL,
        max_tokens=3000,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": EXTRACTION_SYSTEM},
            {
                "role": "user",
                "content": f"Course: {course_hint}\n\nSyllabus text:\n\n{syllabus_text}",
            },
        ],
    )
    raw = response.choices[0].message.content
    try:
        return ExtractionResult.model_validate_json(raw)
    except (json.JSONDecodeError, ValidationError) as e:
        raise ExtractionError(f"Groq returned an invalid extraction response: {e}") from e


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
