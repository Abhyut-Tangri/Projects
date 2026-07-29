"""Config loading for the dictate app."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.toml"


@dataclass
class Config:
    hotkey: str = "<cmd>+<shift>+d"     # pynput GlobalHotKeys syntax
    model_path: str = str(PROJECT_ROOT / "models" / "ggml-base.en.bin")
    backend: str = "whispercpp"         # only backend wired up in v1
    language: str = "en"
    max_seconds: float = 120.0          # safety cap per recording


def load_config(path: str | Path | None = None) -> Config:
    config_path = Path(path) if path else DEFAULT_CONFIG_PATH
    cfg = Config()
    if config_path.is_file():
        data = tomllib.loads(config_path.read_text())
        for field in ("hotkey", "model_path", "backend", "language", "max_seconds"):
            if field in data:
                setattr(cfg, field, data[field])
        # resolve a relative model path against the project root, not the cwd
        model = Path(cfg.model_path)
        if not model.is_absolute():
            cfg.model_path = str(PROJECT_ROOT / model)
    if cfg.backend != "whispercpp":
        raise ValueError(
            f"unknown backend {cfg.backend!r} — only 'whispercpp' exists in v1"
        )
    return cfg
