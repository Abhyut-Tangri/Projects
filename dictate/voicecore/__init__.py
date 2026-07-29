"""voicecore — offline speech-to-text pipeline for macOS.

Audio in (float32 mono 16 kHz numpy buffer) → text out, fully local.
Trigger-agnostic: no hotkeys, no UI, no clipboard — those belong to callers.
"""

from .backends.whispercpp import WhisperCppBackend
from .pipeline import record_and_transcribe, transcribe_file
from .recorder import FileRecorder, Recorder
from .types import (
    SAMPLE_RATE,
    TranscriptionBackend,
    TranscriptionResult,
    validate_audio,
)

__all__ = [
    "SAMPLE_RATE",
    "FileRecorder",
    "Recorder",
    "TranscriptionBackend",
    "TranscriptionResult",
    "WhisperCppBackend",
    "record_and_transcribe",
    "transcribe_file",
    "validate_audio",
]
