"""lecture_notes — global hotkey → long recording → local transcript file.

Thin OS-integration glue only. Recording and transcription live in voicecore;
this module owns the hotkey, the elapsed-time indicator, and writing the
markdown transcript. If audio or whisper code shows up here, it's misplaced.
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from pynput import keyboard

from voicecore import FileRecorder, WhisperCppBackend

from .config import LectureConfig
from .models import ensure_model
from .output import save_transcript

FIRST_RUN_NOTICE = """\
─────────────────────────────────────────────────────────────────────
 lecture notes — local, offline lecture capture
─────────────────────────────────────────────────────────────────────
 Consent: recording others may require their permission depending on
 your jurisdiction. Get it before you record.

 macOS permissions required (System Settings → Privacy & Security):

   • Microphone        — prompted on first recording
   • Input Monitoring  — for the global hotkey

 Grant them to the process hosting Python — your terminal (Terminal /
 iTerm) or editor — not to a "lecture_notes" app.

 Accuracy depends heavily on mic distance and room noise. A built-in
 laptop mic struggles with a voice across a room — point the laptop at
 the speaker, or use an external USB mic.
─────────────────────────────────────────────────────────────────────"""


class LectureApp:
    def __init__(self, config: LectureConfig):
        self.config = config
        self.recording = False
        self._recorder: FileRecorder | None = None
        self._indicator_stop: threading.Event | None = None
        self._auto_stop: threading.Timer | None = None
        self._busy = threading.Lock()

        print(FIRST_RUN_NOTICE)
        ensure_model(config.model_path)
        print(f"Loading model: {config.model_path} …", flush=True)
        # warm=False: lecture mode makes one transcription per session, so the
        # per-call model load is negligible against a multi-minute transcribe,
        # and a warm-up run would just delay startup.
        self.backend = WhisperCppBackend(model_path=config.model_path, warm=False)
        print(
            f"Ready. Toggle recording with: {config.hotkey}  (Ctrl+C quits)\n",
            flush=True,
        )

    def on_hotkey(self) -> None:
        if not self.recording:
            self._start_recording()
        else:
            self._stop_recording()

    def _start_recording(self) -> None:
        wav_path = (
            Path(self.config.notes_dir)
            / f".recording_{datetime.now():%Y-%m-%d_%H%M%S}.wav"
        )
        self._recorder = FileRecorder(wav_path)
        self._recorder.start()
        self.recording = True

        self._indicator_stop = threading.Event()
        threading.Thread(target=self._indicator, daemon=True).start()

        self._auto_stop = threading.Timer(
            self.config.max_minutes * 60, self._on_auto_stop
        )
        self._auto_stop.daemon = True
        self._auto_stop.start()
        print(f"\n● recording → {wav_path.name}", flush=True)
        print("  press the hotkey again to stop…", flush=True)

    def _stop_recording(self) -> None:
        if self._auto_stop:
            self._auto_stop.cancel()
        if self._indicator_stop:
            self._indicator_stop.set()
        self.recording = False
        wav_path = self._recorder.stop()
        elapsed = self._recorder.elapsed_s
        self._recorder = None
        print(f"\n■ stopped — captured {_fmt_elapsed(elapsed)}", flush=True)
        # transcribe off the listener thread so the hotkey stays responsive
        threading.Thread(
            target=self._finish, args=(wav_path,), daemon=True
        ).start()

    def _on_auto_stop(self) -> None:
        if self.recording:
            print(
                f"\n⏱ hit {self.config.max_minutes:.0f} min cap, stopping",
                flush=True,
            )
            self._stop_recording()

    def _indicator(self) -> None:
        rec = self._recorder
        stop = self._indicator_stop
        while rec is not None and stop is not None and not stop.wait(1.0):
            print(
                f"\r● recording — {_fmt_elapsed(rec.elapsed_s)} elapsed ",
                end="",
                flush=True,
            )

    def _finish(self, wav_path: Path) -> None:
        with self._busy:
            recorded_at = datetime.now()
            print("○ transcribing (this can take a while for long audio)…",
                  flush=True)
            try:
                result = self.backend.transcribe_wav(
                    wav_path, language=self.config.language
                )
            except Exception as e:
                # The raw WAV is the only copy of the lecture — never delete it
                # on failure. Tell the user exactly where it is.
                print(f"✗ transcription failed: {e}", flush=True)
                print(f"  Your recording is safe at: {wav_path}", flush=True)
                print("  Re-run transcription later with:", flush=True)
                print(
                    f"    python -m lecture_notes.transcribe {wav_path}",
                    flush=True,
                )
                return

            try:
                out_path = save_transcript(
                    result, self.config.notes_dir, recorded_at
                )
            except Exception as e:
                print(f"✗ saving transcript failed: {e}", flush=True)
                print(f"  Your recording is safe at: {wav_path}", flush=True)
                return

            # Only now that the transcript is on disk is the WAV redundant.
            wav_path.unlink(missing_ok=True)
            if not result.text:
                print("○ heard nothing — empty transcript saved", flush=True)
            print(f"✓ transcript saved: {out_path}", flush=True)

    def run(self) -> None:
        with keyboard.GlobalHotKeys({self.config.hotkey: self.on_hotkey}) as listener:
            listener.join()


def _fmt_elapsed(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h:d}:{m:02d}:{s:02d}"
    return f"{m:d}:{s:02d}"
