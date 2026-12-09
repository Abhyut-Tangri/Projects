"""Recover a transcript from a saved WAV, out of band.

If live transcription failed (or you just have a WAV lying around), run:

    python -m lecture_notes.transcribe path/to/recording.wav

It transcribes the file with the configured model and writes the timestamped
markdown transcript into notes/. The WAV is left in place.
"""

from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

from voicecore import WhisperCppBackend

from .config import load_config
from .models import ensure_model
from .output import save_transcript


def main(argv: list[str]) -> int:
    if not argv:
        print("usage: python -m lecture_notes.transcribe <recording.wav>")
        return 2
    wav_path = Path(argv[0])
    if not wav_path.is_file():
        print(f"file not found: {wav_path}")
        return 1

    cfg = load_config()
    ensure_model(cfg.model_path)
    backend = WhisperCppBackend(model_path=cfg.model_path, warm=False)

    # Use the WAV's own modification time as the "recorded at" stamp so the
    # output filename reflects when the lecture happened, not now.
    recorded_at = datetime.fromtimestamp(wav_path.stat().st_mtime)
    print(f"Transcribing {wav_path} …", flush=True)
    result = backend.transcribe_wav(wav_path, language=cfg.language)
    out_path = save_transcript(result, cfg.notes_dir, recorded_at)
    print(f"✓ transcript saved: {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
