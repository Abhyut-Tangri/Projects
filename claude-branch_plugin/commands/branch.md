---
description: Save a compact handoff (max ~60 lines) so a fresh session can resume this work
argument-hint: [name] [--fork]
allowed-tools: Bash(git status:*), Bash(git diff --stat:*), Bash(git branch:*), Bash(mkdir:*), Bash(echo:*), Write
---
Write a handoff to `.claude-branches/<name>.md` (name = $ARGUMENTS first word, default `latest`).

Rules (token-conservative): summarize from current context only; do NOT re-read files; max 60 lines; reference code as `path:line`, never paste it.

Sections: Goal / Done / In progress / Next steps (ordered) / Key files / Decisions & gotchas / Commands to run & test / Git state (use `git branch --show-current`, `git status --short`, `git diff --stat` only).

Then run `mkdir -p .claude-branches && echo ".claude-branches/" >> .git/info/exclude` (skip echo if already present) so it is never committed.

If `--fork` was given, finish by printing: `claude "/resume-branch <name>"` for the user to run in a new terminal. Otherwise reply with one line: the file path.
