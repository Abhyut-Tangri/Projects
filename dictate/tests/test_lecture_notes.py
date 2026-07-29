"""Tests for the lecture_notes app and its voicecore additions.

No microphone and no hotkey: the WAV-file transcription path and the output
rendering are exercised directly against fixtures, the same way the dictation
tests exercise the in-memory path.

    .venv/bin/python -m unittest discover tests -v
"""

import sys
import unittest
import wave
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lecture_notes.models import ensure_model  # noqa: E402
from lecture_notes.output import (  # noqa: E402
    _fmt_timestamp,
    render_markdown,
    save_transcript,
)
from voicecore import SAMPLE_RATE, TranscriptionResult, WhisperCppBackend  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures"
MODELS = Path(__file__).resolve().parent.parent / "models"
FIXTURE_TEXT_WORDS = ("quick", "brown", "fox", "lazy", "dog")


def _write_wav(path: Path, audio: np.ndarray, rate: int = SAMPLE_RATE) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())


class TestTranscribeWav(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = WhisperCppBackend(
            model_path=MODELS / "ggml-base.en.bin", warm=False
        )

    def test_transcribes_16k_mono_wav(self):
        # fox.wav is already 16 kHz mono per the dictation fixtures
        result = self.backend.transcribe_wav(FIXTURES / "fox.wav")
        text = result.text.lower()
        for word in FIXTURE_TEXT_WORDS:
            self.assertIn(word, text)
        self.assertTrue(result.segments)
        seg = result.segments[0]
        self.assertIn("offsets", seg)
        self.assertIn("from", seg["offsets"])

    def test_rejects_wrong_sample_rate(self):
        with TemporaryDirectory() as d:
            bad = Path(d) / "wrong.wav"
            _write_wav(bad, np.zeros(44_100, dtype=np.float32), rate=44_100)
            with self.assertRaises(ValueError):
                self.backend.transcribe_wav(bad)


class TestOutputRendering(unittest.TestCase):
    def _result(self, segments):
        return TranscriptionResult(
            text=" ".join(s["text"].strip() for s in (segments or [])),
            language="en",
            duration_s=95.0,
            latency_s=12.0,
            segments=segments,
        )

    def test_timestamp_formatting(self):
        self.assertEqual(_fmt_timestamp(0), "0:00")
        self.assertEqual(_fmt_timestamp(65_000), "1:05")
        self.assertEqual(_fmt_timestamp(3_661_000), "1:01:01")

    def test_renders_segments_with_timestamps(self):
        segments = [
            {"offsets": {"from": 0, "to": 2000}, "text": " Hello there."},
            {"offsets": {"from": 65_000, "to": 67_000}, "text": " Later point."},
        ]
        md = render_markdown(self._result(segments), datetime(2026, 7, 5, 14, 30))
        self.assertIn("# Lecture transcript — 2026-07-05 14:30", md)
        self.assertIn("**[0:00]** Hello there.", md)
        self.assertIn("**[1:05]** Later point.", md)
        self.assertIn("## Transcript", md)

    def test_renders_without_segments(self):
        result = TranscriptionResult(
            text="Plain text fallback.",
            language="en",
            duration_s=10.0,
            latency_s=1.0,
            segments=None,
        )
        md = render_markdown(result, datetime(2026, 7, 5, 14, 30))
        self.assertIn("Plain text fallback.", md)

    def test_save_writes_timestamped_file(self):
        segments = [{"offsets": {"from": 0, "to": 1000}, "text": " Hi."}]
        with TemporaryDirectory() as d:
            out = save_transcript(
                self._result(segments), d, datetime(2026, 7, 5, 14, 30)
            )
            self.assertEqual(out.name, "2026-07-05_1430_lecture.md")
            self.assertIn("**[0:00]** Hi.", out.read_text())


class TestEnsureModel(unittest.TestCase):
    def test_existing_file_returned_as_is(self):
        # base.en is already present; must not attempt any download
        path = ensure_model(MODELS / "ggml-base.en.bin")
        self.assertTrue(path.is_file())

    def test_rejects_non_ggml_name(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                ensure_model(Path(d) / "not-a-model.txt")


if __name__ == "__main__":
    unittest.main()
