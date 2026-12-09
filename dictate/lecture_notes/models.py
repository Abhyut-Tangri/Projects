"""Ensure the chosen whisper model file is present, downloading if needed."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# whisper.cpp ggml models are published here; the filename maps directly.
_BASE_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"


def ensure_model(model_path: str | Path) -> Path:
    """Return the model path, fetching the ggml file from Hugging Face if it
    isn't already on disk. Raises if the name isn't a recognizable ggml model
    or the download fails."""
    path = Path(model_path)
    if path.is_file():
        return path

    name = path.name
    if not (name.startswith("ggml-") and name.endswith(".bin")):
        raise FileNotFoundError(
            f"model file not found and can't auto-download: {path} "
            "(expected a ggml-*.bin name)"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{_BASE_URL}/{name}"
    tmp = path.with_suffix(path.suffix + ".part")
    print(f"Model {name} not found — downloading from Hugging Face…", flush=True)
    print(f"  {url}", flush=True)
    try:
        subprocess.run(
            ["curl", "-fL", "--progress-bar", "-o", str(tmp), url],
            check=True,
        )
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"failed to download {name}: {e}. Download it manually from "
            f"{url} and place it at {path}."
        ) from e
    tmp.rename(path)
    print(f"Saved model to {path}", flush=True)
    return path


if __name__ == "__main__":
    # `python -m lecture_notes.models models/ggml-small.en.bin`
    target = sys.argv[1] if len(sys.argv) > 1 else "models/ggml-small.en.bin"
    ensure_model(target)
