#!/usr/bin/env bash
# Set up, check, and (if the data is present) reproduce every result.
set -euo pipefail
cd "$(dirname "$0")"
uv sync -q
uv run ruff check .
uv run pytest -q
if [ ! -f data/raw/labeled_anomalies.csv ]; then
  echo "No data yet: see README.md"
  exit 0
fi
uv run python scripts/check_data.py
if [ -f scripts/run.py ]; then
  uv run python scripts/run.py
  uv run python scripts/report.py
fi
