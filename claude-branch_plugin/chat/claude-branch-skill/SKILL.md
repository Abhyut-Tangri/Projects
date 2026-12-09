---
name: claude-branch
description: Save or resume a compact handoff of unfinished work to conserve context. Use when the user says "branch this", "handoff", "save my progress for a new chat", or "resume branch".
---
# claude-branch

**Save** ("branch this"/"handoff"): output ONE code block, max 40 lines, from the current conversation only (no questions, no re-reading). Sections: Goal / Done / In progress / Next steps (ordered) / Key files (path:line) / Decisions & gotchas / Commands to run & test / State. Nothing outside the block except one line: "Paste this into a new chat and say 'resume branch'."

**Resume** ("resume branch" with a handoff pasted or attached): reply with a 3-line recap, then continue from the first "Next steps" item. Do not ask the user to re-explain.
