---
name: claude-branch
description: Save or resume a rolling project handoff so a long chat can continue in a fresh one with small context. Use when the user says "branch", "branch this", "handoff", or "resume".
---
# claude-branch

**Branch** (user says "branch"): output ONE code block, max 40 lines, built from this chat only (no questions, no tools). If the user pasted a previous STATE block, MERGE it with new progress and rewrite it; never let it grow past 40 lines (drop what is obsolete).

Template:
```
STATE: <project name> (updated <date>)
Goal:
Hypotheses & status:
Data & files:
Results so far:
Decisions & why:
Open questions:
Next steps (ordered):
```
After the block add one line: "Replace the STATE in your Project knowledge with this, then start a new chat and say 'resume'."

**Resume** (user says "resume", STATE is in Project knowledge or pasted): reply with a 3-line recap, then continue from the first Next step. Do not ask the user to re-explain.
