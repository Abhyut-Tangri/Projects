# claude-branch

Claude Code plugin: save a compact handoff when context is running low, resume it in a fresh session.

- `/branch [name] [--fork]` writes `.claude-branches/<name>.md` (git-excluded, ~60 lines max).
- `/resume-branch [name]` reads only that file and continues from "Next steps".
- SessionStart hook prints a one-line pointer if a handoff exists.

Try it: `claude --plugin-dir ./claude-branch_plugin`
Design notes: see PLAN.md.
