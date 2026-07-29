"""Turn a TranscriptionResult into a saved, timestamped markdown transcript."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from voicecore import TranscriptionResult


def _fmt_timestamp(ms: int) -> str:
    total_s = ms // 1000
    h, rem = divmod(total_s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:d}:{s:02d}"


def render_markdown(result: TranscriptionResult, recorded_at: datetime) -> str:
    """Render the transcript as markdown: a header, then one timestamped line
    per whisper segment. Falls back to a single block if the backend returned
    no segment timing."""
    lines = [
        f"# Lecture transcript — {recorded_at.strftime('%Y-%m-%d %H:%M')}",
        "",
        f"- Duration: {_fmt_timestamp(int(result.duration_s * 1000))}",
        f"- Language: {result.language}",
        f"- Transcribed in {result.latency_s:.0f}s (local, whisper.cpp)",
        "",
        "Paste this into Claude (or your notes tool) to format into study notes.",
        "",
        "## Transcript",
        "",
    ]

    if result.segments:
        for seg in result.segments:
            offset = (seg.get("offsets") or {}).get("from", 0)
            text = seg.get("text", "").strip()
            if text:
                lines.append(f"**[{_fmt_timestamp(offset)}]** {text}")
                lines.append("")
    else:
        lines.append(result.text or "_(no speech detected)_")
        lines.append("")

    return "\n".join(lines)


def save_transcript(
    result: TranscriptionResult,
    notes_dir: str | Path,
    recorded_at: datetime | None = None,
) -> Path:
    """Write the rendered transcript to notes/<timestamp>_lecture.md and return
    the path."""
    recorded_at = recorded_at or datetime.now()
    notes_dir = Path(notes_dir)
    notes_dir.mkdir(parents=True, exist_ok=True)
    out_path = notes_dir / f"{recorded_at.strftime('%Y-%m-%d_%H%M')}_lecture.md"
    out_path.write_text(render_markdown(result, recorded_at))
    return out_path
