#!/usr/bin/env bash
# One command: set up venv if needed, then launch the interactive UI at http://localhost:8501
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt
.venv/bin/streamlit run app.py
