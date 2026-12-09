#!/bin/sh
# One-line pointer if a handoff exists; prints nothing otherwise.
f=$(ls -t .claude-branches/*.md 2>/dev/null | head -1)
[ -n "$f" ] && echo "Handoff found: $(basename "$f" .md) - run /resume-branch"
exit 0
