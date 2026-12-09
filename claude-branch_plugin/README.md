# claude-branch

Claude Code plugin: save a compact handoff when context is running low, resume it in a fresh session.

- `/branch [name] [--fork]` writes `.claude-branches/<name>.md` (git-excluded, ~60 lines max).
- `/resume-branch [name]` reads only that file and continues from "Next steps".
- SessionStart hook prints a one-line pointer if a handoff exists.

Try it: `claude --plugin-dir ./claude-branch_plugin`
Design notes: see PLAN.md.

## One-click button (Claude Code desktop/terminal)
`button-mod/` adds a **Branch** button above the prompt and a `/branch-now` command. It writes `.claude-branches/<timestamp>.md` from the session and git state with no model tokens, and copies the `/resume-branch <name>` line.
Try it: `claude --plugin-dir ./claude-branch_plugin/button-mod`
(Plugin names can't start with "claude-", so they are `branch-handoff` and `branch-handoff-button`.)
