"""whisper.cpp backend: subprocess to the `whisper-cli` binary.

Chosen as the default because whisper.cpp runs on Metal on Apple Silicon
(faster-whisper/CTranslate2 is CPU-only on Mac). The subprocess approach is
the most reliable day-one path: no C build flags, and the brew-installed
binary is already verified.

Limitation of the subprocess model: each call reloads the model from disk
(a Python-bindings backend could hold it in RAM). base.en loads in a few
hundred ms with Metal; the warm run at init pre-caches the file so even the
first real transcription pays only that.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

from ..types import SAMPLE_RATE, TranscriptionResult, validate_audio

DEFAULT_MODEL = "models/ggml-base.en.bin"
# Accuracy upgrades if base.en disappoints: models/ggml-small.en.bin (best
# balance) or models/ggml-large-v3-turbo.bin (near-large quality, still fast).


class WhisperCppBackend:
    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        binary: str = "whisper-cli",
        threads: int | None = None,
        warm: bool = True,
    ):
        resolved = shutil.which(binary)
        if resolved is None:
            raise FileNotFoundError(
                f"'{binary}' not found on PATH — install with: brew install whisper-cpp"
            )
        self._binary = resolved
        self._model_path = Path(model_path)
        if not self._model_path.is_file():
            raise FileNotFoundError(f"model file not found: {self._model_path}")
        self._threads = threads
        if warm:
            self._warm()

    def _warm(self) -> None:
        """Run a throwaway transcription so the model file is in the OS cache
        before the first real dictation."""
        silence = np.zeros(SAMPLE_RATE // 2, dtype=np.float32)
        self.transcribe(silence)

    def transcribe(
        self,
        audio: np.ndarray,
        language: str | None = "en",
    ) -> TranscriptionResult:
        validate_audio(audio)
        duration_s = audio.size / SAMPLE_RATE

        with tempfile.TemporaryDirectory(prefix="voicecore-") as tmpdir:
            wav_path = Path(tmpdir) / "input.wav"
            _write_wav_16k(wav_path, audio)
            return self._run(wav_path, duration_s, language)

    def transcribe_wav(
        self,
        path: str | Path,
        language: str | None = "en",
    ) -> TranscriptionResult:
        """Transcribe a 16 kHz mono WAV file directly, without loading it
        into memory.

        This is the long-recording path: whisper-cli reads the file itself
        and segments internally (with per-segment timestamps), so an hour of
        audio never has to round-trip through a numpy buffer. The file must
        already match the pipeline contract; for arbitrary audio files use
        pipeline.transcribe_file(), which resamples.
        """
        wav_path = Path(path)
        with wave.open(str(wav_path), "rb") as wf:
            if wf.getframerate() != SAMPLE_RATE or wf.getnchannels() != 1:
                raise ValueError(
                    f"{wav_path} is {wf.getframerate()} Hz / "
                    f"{wf.getnchannels()} ch — transcribe_wav requires "
                    f"{SAMPLE_RATE} Hz mono (use transcribe_file to resample)"
                )
            duration_s = wf.getnframes() / SAMPLE_RATE
        return self._run(wav_path, duration_s, language)

    def _run(
        self,
        wav_path: Path,
        duration_s: float,
        language: str | None,
    ) -> TranscriptionResult:
        with tempfile.TemporaryDirectory(prefix="voicecore-out-") as tmpdir:
            out_base = Path(tmpdir) / "result"
            cmd = [
                self._binary,
                "--model", str(self._model_path),
                "--file", str(wav_path),
                "--language", language or "auto",
                "--output-json",
                "--output-file", str(out_base),
                "--no-prints",
            ]
            if self._threads:
                cmd += ["--threads", str(self._threads)]

            start = time.monotonic()
            proc = subprocess.run(cmd, capture_output=True, text=True)
            latency_s = time.monotonic() - start
            if proc.returncode != 0:
                raise RuntimeError(
                    f"whisper-cli failed (exit {proc.returncode}): "
                    f"{proc.stderr.strip() or proc.stdout.strip()}"
                )

            payload = json.loads(out_base.with_suffix(".json").read_text())

        segments = payload.get("transcription") or []
        text = "".join(seg.get("text", "") for seg in segments).strip()
        detected = (
            payload.get("result", {}).get("language") or language or "unknown"
        )
        return TranscriptionResult(
            text=text,
            language=detected,
            duration_s=duration_s,
            latency_s=latency_s,
            segments=segments or None,
        )


def _write_wav_16k(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())
