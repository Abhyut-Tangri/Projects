#!/usr/bin/env bash
# One command: set up venv, run tests, build the dashboard.
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
.venv/bin/python -m pytest -q tests
.venv/bin/python main.py "$@"
