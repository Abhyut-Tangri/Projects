"""Server-side text-to-speech via the macOS `say` command.

Simplest zero-dependency choice (no skill covers TTS); swap the internals if
`say` proves too robotic. Fire-and-forget so the HTTP response isn't held
open for the duration of the speech.
"""

from __future__ import annotations

import subprocess


def speak(text: str) -> None:
    if not text.strip():
        return
    subprocess.Popen(
        ["say", text],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
