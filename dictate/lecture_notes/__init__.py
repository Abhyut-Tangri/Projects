"""lecture_notes — capture a long lecture and save a local transcript.

Hotkey toggles one long recording (streamed to disk), transcribes it locally
with whisper.cpp, and writes a timestamped markdown transcript. No LLM, no
network — formatting into study notes happens afterward by hand.

Consumes voicecore for recording + transcription; all lecture-specific glue
(hotkey, indicator, output file) lives here so voicecore stays app-agnostic.
"""
