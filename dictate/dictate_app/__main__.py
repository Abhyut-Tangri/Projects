import argparse

from .app import DictateApp
from .config import load_config


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="dictate", description="Local offline voice dictation"
    )
    parser.add_argument("--config", help="path to config.toml", default=None)
    args = parser.parse_args()

    app = DictateApp(load_config(args.config))
    try:
        app.run()
    except KeyboardInterrupt:
        print("\nbye")


if __name__ == "__main__":
    main()
