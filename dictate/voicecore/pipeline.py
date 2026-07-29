"""Convenience entry points that tie recording and transcription together."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from .recorder import Recorder
from .types import SAMPLE_RATE, TranscriptionBackend, TranscriptionResult


def record_and_transcribe(
    backend: TranscriptionBackend,
    stop_event: threading.Event,
    max_seconds: float = 30,
    language: str | None = "en",
) -> str:
    """Record until the caller sets stop_event (or max_seconds elapses),
    then return the transcribed text."""
    with Recorder() as r:
        stop_event.wait(timeout=max_seconds)
    return backend.transcribe(r.buffer, language=language).text


def transcribe_file(
    backend: TranscriptionBackend,
    path: str | Path,
    language: str | None = "en",
) -> TranscriptionResult:
    """Load an audio file, normalize to the pipeline contract
    (float32 mono 16 kHz), and transcribe it."""
    audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)  # downmix if stereo
    if rate != SAMPLE_RATE:
        mono = _resample(mono, rate, SAMPLE_RATE)
    return backend.transcribe(mono.astype(np.float32, copy=False), language=language)


def _resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Linear-interpolation resample — adequate for speech-to-16k conversion."""
    n_dst = round(audio.size * dst_rate / src_rate)
    src_t = np.linspace(0.0, 1.0, num=audio.size, endpoint=False)
    dst_t = np.linspace(0.0, 1.0, num=n_dst, endpoint=False)
    return np.interp(dst_t, src_t, audio).astype(np.float32)
