"""dictate — global hotkey → record → local Whisper → paste at cursor.

Thin OS-integration glue only. All record/transcribe logic lives in
voicecore; if audio or Whisper code appears here, it's in the wrong place.
"""

from __future__ import annotations

import threading

from pynput import keyboard

from voicecore import Recorder, WhisperCppBackend

from .config import Config
from .paste import insert_text

FIRST_RUN_NOTICE = """\
─────────────────────────────────────────────────────────────────────
 dictate — local, offline voice dictation
─────────────────────────────────────────────────────────────────────
 macOS permissions required (System Settings → Privacy & Security):

   • Microphone        — prompted on first recording
   • Accessibility     — for synthesizing the paste keystroke
   • Input Monitoring  — for the global hotkey

 The OS will NOT always prompt for the last two. Grant them to the
 process hosting Python — your terminal (Terminal / iTerm) or editor —
 not to a "dictate" app; that's who is really listening and typing.

 If the hotkey does nothing or text never appears, missing permissions
 are the cause. Note: secure input fields (password boxes) block
 synthesized paste by design.
─────────────────────────────────────────────────────────────────────"""


class DictateApp:
    def __init__(self, config: Config):
        self.config = config
        self.recorder = Recorder()
        self.recording = False
        self._busy = threading.Lock()
        self._auto_stop: threading.Timer | None = None
        print(FIRST_RUN_NOTICE)
        print(f"Loading model: {config.model_path} …", flush=True)
        self.backend = WhisperCppBackend(model_path=config.model_path, warm=True)
        print(f"Ready. Toggle recording with: {config.hotkey}  (Ctrl+C quits)\n")

    def on_hotkey(self) -> None:
        if not self.recording:
            self.recorder.start()
            self.recording = True
            self._auto_stop = threading.Timer(
                self.config.max_seconds, self._on_auto_stop
            )
            self._auto_stop.daemon = True
            self._auto_stop.start()
            print("● recording — press the hotkey again to stop…", flush=True)
        else:
            if self._auto_stop:
                self._auto_stop.cancel()
            self.recording = False
            audio = self.recorder.stop()
            # transcribe off the listener thread so the hotkey stays responsive
            threading.Thread(target=self._finish, args=(audio,), daemon=True).start()

    def _on_auto_stop(self) -> None:
        if self.recording:
            print(f"⏱ hit {self.config.max_seconds:.0f}s cap, stopping", flush=True)
            self.on_hotkey()

    def _finish(self, audio) -> None:
        with self._busy:
            seconds = audio.size / 16_000
            if seconds < 0.3:
                print("○ too short, discarded", flush=True)
                return
            print(f"○ transcribing {seconds:.1f}s…", flush=True)
            try:
                result = self.backend.transcribe(audio, language=self.config.language)
            except Exception as e:
                print(f"✗ transcription failed: {e}", flush=True)
                return
            if not result.text:
                print("○ heard nothing", flush=True)
                return
            print(f"→ {result.text}   ({result.latency_s:.2f}s)", flush=True)
            insert_text(result.text)

    def run(self) -> None:
        with keyboard.GlobalHotKeys({self.config.hotkey: self.on_hotkey}) as listener:
            listener.join()
