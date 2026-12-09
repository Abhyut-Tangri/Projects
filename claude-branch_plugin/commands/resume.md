---
description: Resume work from a saved handoff in .claude-branches/
argument-hint: [name]
allowed-tools: Read, Bash(ls:*)
---
Read ONLY `.claude-branches/$ARGUMENTS.md` (if no name given, the most recently modified file there via `ls -t .claude-branches | head -1`). Do not explore the repo. Reply with a 3-line recap, then continue with the first item under "Next steps" unless the user says otherwise.
