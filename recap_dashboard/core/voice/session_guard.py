"""In-process "is a voice command in flight" guard.

Substitute for the (unavailable) session-state hook skill: in-memory only, no
persistence, resets on restart. Prevents a repeated hotkey press from stacking
recordings; also tracks the pipeline phase for anyone who wants to report it.
"""

from __future__ import annotations

import threading

_lock = threading.Lock()
_state = "idle"  # idle | listening | thinking


def try_acquire() -> bool:
    """Claim the voice pipeline; False if a command is already running."""
    return _lock.acquire(blocking=False)


def release() -> None:
    global _state
    _state = "idle"
    _lock.release()


def set_state(state: str) -> None:
    global _state
    _state = state


def get_state() -> str:
    return _state
