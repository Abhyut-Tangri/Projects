"""Microphone capture: mic → in-memory 16 kHz mono float32 buffer.

This is the only part of voicecore that touches an I/O device. Transcription
never imports it — callers with their own audio source (e.g. a VAD-driven
assistant) skip Recorder entirely and call transcribe() directly.
"""

from __future__ import annotations

import threading
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd

from .types import SAMPLE_RATE


class Recorder:
    """Push-to-talk style capture.

    start() begins capture, stop() returns everything captured since start()
    as a float32 mono 16 kHz array. Also usable as a context manager; the
    buffer is then available as .buffer after the block exits.
    """

    def __init__(self, device: int | str | None = None):
        self._device = device
        self._stream: sd.InputStream | None = None
        self._chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self.buffer: np.ndarray | None = None

    def start(self) -> None:
        if self._stream is not None:
            raise RuntimeError("Recorder is already running")
        self._chunks = []

        def callback(indata, frames, time_info, status):
            if status:
                # over/underruns are worth surfacing but shouldn't kill capture
                print(f"[voicecore] audio stream status: {status}", flush=True)
            with self._lock:
                self._chunks.append(indata[:, 0].copy())

        # CoreAudio resamples to the requested rate for us on macOS, so
        # asking for 16 kHz directly works even when the hardware runs at 48k.
        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=self._device,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> np.ndarray:
        if self._stream is None:
            raise RuntimeError("Recorder is not running")
        self._stream.stop()
        self._stream.close()
        self._stream = None
        with self._lock:
            chunks, self._chunks = self._chunks, []
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def __enter__(self) -> "Recorder":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.buffer = self.stop()


class FileRecorder:
    """Long-form capture: mic → WAV file on disk, written as audio arrives.

    For recordings measured in minutes-to-hours (lectures, meetings), holding
    the whole buffer in RAM is fragile; streaming int16 frames to disk keeps
    memory flat regardless of duration and survives a crash mid-session —
    everything captured so far is already on disk.

    start() begins capture, stop() finalizes the WAV header and returns the
    path. elapsed_s is derived from frames actually written, so it reflects
    real captured audio, not wall-clock time.
    """

    def __init__(self, path: str | Path, device: int | str | None = None):
        self._path = Path(path)
        self._device = device
        self._stream: sd.InputStream | None = None
        self._wav: wave.Wave_write | None = None
        self._frames_written = 0
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def elapsed_s(self) -> float:
        with self._lock:
            return self._frames_written / SAMPLE_RATE

    def start(self) -> None:
        if self._stream is not None:
            raise RuntimeError("FileRecorder is already running")
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._wav = wave.open(str(self._path), "wb")
        self._wav.setnchannels(1)
        self._wav.setsampwidth(2)
        self._wav.setframerate(SAMPLE_RATE)
        self._frames_written = 0

        def callback(indata, frames, time_info, status):
            if status:
                print(f"[voicecore] audio stream status: {status}", flush=True)
            pcm = (np.clip(indata[:, 0], -1.0, 1.0) * 32767.0).astype(np.int16)
            with self._lock:
                if self._wav is not None:
                    self._wav.writeframes(pcm.tobytes())
                    self._frames_written += frames

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            device=self._device,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> Path:
        if self._stream is None:
            raise RuntimeError("FileRecorder is not running")
        self._stream.stop()
        self._stream.close()
        self._stream = None
        with self._lock:
            self._wav.close()
            self._wav = None
        return self._path
