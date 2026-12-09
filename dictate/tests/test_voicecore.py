"""Unit tests for voicecore — no microphone, no hotkey, no permissions.

Feeds WAV fixtures (synthesized with macOS `say`) straight to the backend,
proving the module is independently reusable. Run with:

    .venv/bin/python -m unittest discover tests -v
"""

import sys
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from voicecore import (  # noqa: E402
    SAMPLE_RATE,
    TranscriptionBackend,
    TranscriptionResult,
    WhisperCppBackend,
    transcribe_file,
    validate_audio,
)

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_TEXT_WORDS = ("quick", "brown", "fox", "lazy", "dog")


class TestVoicecorePurity(unittest.TestCase):
    """The reusability guarantee: importing voicecore must not drag in any
    hotkey/UI/clipboard machinery."""

    def test_no_app_layer_imports(self):
        forbidden = ("pynput", "pyperclip", "AppKit", "Quartz")
        loaded = [m for m in sys.modules if m.split(".")[0] in forbidden]
        self.assertEqual(loaded, [], f"voicecore pulled in app-layer modules: {loaded}")


class TestAudioContract(unittest.TestCase):
    def test_rejects_stereo(self):
        with self.assertRaises(ValueError):
            validate_audio(np.zeros((100, 2), dtype=np.float32))

    def test_rejects_int16(self):
        with self.assertRaises(ValueError):
            validate_audio(np.zeros(100, dtype=np.int16))

    def test_rejects_unscaled_pcm_as_float(self):
        with self.assertRaises(ValueError):
            validate_audio(np.full(100, 3000.0, dtype=np.float32))

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            validate_audio(np.zeros(0, dtype=np.float32))

    def test_accepts_valid_buffer(self):
        buf = np.zeros(SAMPLE_RATE, dtype=np.float32)
        self.assertIs(validate_audio(buf), buf)


class TestWhisperCppBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.backend = WhisperCppBackend(
            model_path=Path(__file__).parent.parent / "models" / "ggml-base.en.bin"
        )

    def test_satisfies_protocol(self):
        self.assertIsInstance(self.backend, TranscriptionBackend)

    def test_transcribe_in_memory_buffer(self):
        audio, rate = sf.read(FIXTURES / "fox.wav", dtype="float32")
        self.assertEqual(rate, SAMPLE_RATE)
        result = self.backend.transcribe(audio)

        self.assertIsInstance(result, TranscriptionResult)
        text = result.text.lower()
        for word in FIXTURE_TEXT_WORDS:
            self.assertIn(word, text)
        self.assertAlmostEqual(result.duration_s, audio.size / SAMPLE_RATE, places=3)
        self.assertGreater(result.latency_s, 0)
        self.assertTrue(result.segments)

    def test_transcribe_file_resamples_stereo_44k(self):
        result = transcribe_file(self.backend, FIXTURES / "fox_44k_stereo.wav")
        text = result.text.lower()
        for word in FIXTURE_TEXT_WORDS:
            self.assertIn(word, text)


if __name__ == "__main__":
    unittest.main()
