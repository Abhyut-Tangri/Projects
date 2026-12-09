from typing import Literal, Optional

from pydantic import BaseModel


class ExtractedItem(BaseModel):
    course: str
    title: str
    due_date: str  # "YYYY-MM-DD"
    due_time: Optional[str] = None  # "HH:MM" 24h, or None if syllabus gives no time
    type: Literal["assignment", "exam", "reading"]


class ExtractionResult(BaseModel):
    items: list[ExtractedItem]
