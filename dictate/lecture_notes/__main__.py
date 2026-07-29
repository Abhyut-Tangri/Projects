"""Entry point: python -m lecture_notes"""

from __future__ import annotations

from .app import LectureApp
from .config import load_config


def main() -> None:
    config = load_config()
    app = LectureApp(config)
    try:
        app.run()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
