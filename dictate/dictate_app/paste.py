"""Insert text at the cursor: clipboard + synthesized Cmd+V.

Clipboard-paste is more robust than char-by-char typing for a block of text.
The previous clipboard contents are saved and restored around the paste.
Only plain-text clipboard contents survive the round-trip (rich content like
images is not preserved) — acceptable for v1.
"""

from __future__ import annotations

import subprocess
import time

from pynput.keyboard import Controller, Key

_keyboard = Controller()


def _get_clipboard() -> str:
    return subprocess.run(
        ["pbpaste"], capture_output=True, text=True
    ).stdout


def _set_clipboard(text: str) -> None:
    subprocess.run(["pbcopy"], input=text, text=True, check=True)


def insert_text(text: str) -> None:
    if not text:
        return
    previous = _get_clipboard()
    _set_clipboard(text)
    time.sleep(0.05)  # let the pasteboard settle before synthesizing the keystroke
    with _keyboard.pressed(Key.cmd):
        _keyboard.press("v")
        _keyboard.release("v")
    # give the frontmost app time to read the pasteboard before restoring
    time.sleep(0.3)
    _set_clipboard(previous)
