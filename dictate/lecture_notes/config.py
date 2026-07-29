"""Config loading for the lecture_notes app.

Reads a `[lecture]` table from the shared config.toml. The dictation app's
loader only looks at its own flat top-level keys, so the two coexist in one
file without interfering.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass
class LectureConfig:
    hotkey: str = "<cmd>+<shift>+l"     # pynput GlobalHotKeys syntax
    # Larger model than dictation on purpose: lecture audio is a distant,
    # possibly noisy voice across a room, and processing is post-hoc so speed
    # doesn't matter. small.en balances accuracy/size; ggml-medium.en.bin is a
    # drop-in upgrade if accuracy still disappoints.
    model_path: str = str(PROJECT_ROOT / "models" / "ggml-small.en.bin")
    language: str = "en"
    max_minutes: float = 120.0          # safety cap per recording
    notes_dir: str = str(PROJECT_ROOT / "notes")


def load_config(path: str | Path | None = None) -> LectureConfig:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg = LectureConfig()
    if config_path.is_file():
        data = tomllib.loads(config_path.read_text())
        section = data.get("lecture", {})
        for field in ("hotkey", "model_path", "language", "max_minutes", "notes_dir"):
            if field in section:
                setattr(cfg, field, section[field])
        # resolve relative paths against the project root, not the cwd
        model = Path(cfg.model_path)
        if not model.is_absolute():
            cfg.model_path = str(PROJECT_ROOT / model)
        notes = Path(cfg.notes_dir)
        if not notes.is_absolute():
            cfg.notes_dir = str(PROJECT_ROOT / notes)
    return cfg
