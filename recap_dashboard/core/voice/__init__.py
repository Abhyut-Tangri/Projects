"""Voice control for the dashboard shell — wraps the reusable voicecore
pipeline (dictate project). Not a recap module: it produces no scored items,
so it lives in core/, outside the modules/ contract.

voicecore is imported from the sibling dictate project rather than vendored,
so pipeline fixes land here for free. Heavy deps (numpy/sounddevice) load
lazily on the first command, keeping shell startup independent of them.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

_DICTATE_ROOT = Path(__file__).resolve().parents[3] / "dictate"
_MODEL_PATH = _DICTATE_ROOT / "models" / "ggml-base.en.bin"

_backend = None
_backend_lock = threading.Lock()


def _get_backend():
    global _backend
    with _backend_lock:
        if _backend is None:
            if not _DICTATE_ROOT.is_dir():
                raise FileNotFoundError(
                    f"voice pipeline project not found at {_DICTATE_ROOT}"
                )
            if str(_DICTATE_ROOT) not in sys.path:
                sys.path.insert(0, str(_DICTATE_ROOT))
            from voicecore import WhisperCppBackend

            # warm=True: pays the model-cache cost once here, not on a real command
            _backend = WhisperCppBackend(model_path=_MODEL_PATH)
        return _backend


def listen(max_seconds: float = 8) -> str:
    """Record from the mic for up to max_seconds and return transcribed text.

    Short cap: these are commands, not dictation. The stop_event is never set,
    so the cap alone ends the recording (push-to-talk stop is a Day 2+ concern).
    """
    backend = _get_backend()  # also bootstraps sys.path for the import below
    from voicecore import record_and_transcribe

    return record_and_transcribe(backend, threading.Event(), max_seconds=max_seconds)
