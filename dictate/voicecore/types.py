"""Core types for the voice transcription pipeline.

The contract (from SKILL.md): audio flows through this module as an in-memory
numpy buffer — float32, mono, 16 kHz, range [-1.0, 1.0]. No file paths, no
devices, no OS integration at this layer.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

SAMPLE_RATE = 16_000  # Hz — Whisper models expect exactly this


@dataclass
class TranscriptionResult:
    text: str                       # the primary output everything else consumes
    language: str
    duration_s: float               # length of input audio
    latency_s: float                # wall-clock time to transcribe
    segments: list | None = None    # optional segment timing, backend-permitting


@runtime_checkable
class TranscriptionBackend(Protocol):
    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = "en",
    ) -> TranscriptionResult: ...


def validate_audio(audio: np.ndarray) -> np.ndarray:
    """Enforce the audio contract at the pipeline boundary. Fails loudly.

    An ndarray carries no sample rate, so 16 kHz is enforced where audio
    enters the module (Recorder captures at 16 kHz; transcribe_file
    resamples). This checks everything the array itself can prove.
    """
    if not isinstance(audio, np.ndarray):
        raise TypeError(f"audio must be a numpy array, got {type(audio).__name__}")
    if audio.ndim != 1:
        raise ValueError(
            f"audio must be 1-D mono, got shape {audio.shape}; "
            "downmix stereo before calling transcribe()"
        )
    if audio.dtype != np.float32:
        raise ValueError(
            f"audio must be float32, got {audio.dtype}; "
            "convert with (audio.astype(np.float32) / scale) first"
        )
    if audio.size == 0:
        raise ValueError("audio buffer is empty")
    peak = float(np.abs(audio).max())
    if peak > 1.5:  # small headroom for clipped-but-honest float capture
        raise ValueError(
            f"audio peak {peak:.1f} is outside [-1, 1] — looks like unscaled "
            "integer PCM; divide by the integer type's max first"
        )
    return audio
