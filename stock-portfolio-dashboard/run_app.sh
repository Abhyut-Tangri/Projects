#!/usr/bin/env bash
# One command: set up venv if needed, then launch the interactive UI at http://localhost:8501
set -e
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
.venv/bin/pip install -q -r requirements.txt 2>&1 | grep -v notice || true
URL=http://localhost:8501
# headless skips Streamlit's first-run email prompt (which otherwise blocks startup); open the browser ourselves
(sleep 3; open "$URL" 2>/dev/null || xdg-open "$URL" 2>/dev/null || true) &
echo "Starting dashboard at $URL  (Ctrl+C to stop)"
exec .venv/bin/streamlit run app.py --server.headless true --server.port 8501 --browser.gatherUsageStats false
