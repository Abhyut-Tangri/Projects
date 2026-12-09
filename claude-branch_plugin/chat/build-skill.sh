#!/bin/sh
# Zips the skill for upload (claude.ai Settings > Capabilities > Skills, if available on your plan).
cd "$(dirname "$0")" && mkdir -p dist && zip -qr dist/claude-branch-skill.zip claude-branch-skill && echo dist/claude-branch-skill.zip
