# claude-branch plugin: plan

## Context
When a project is unfinished and the context window is filling up, you want to "branch": save the essential state compactly, start a fresh session, and resume with almost no re-explaining. Yes, this fits the **Claude Code plugin** model (a plugin is a folder with `.claude-plugin/plugin.json` plus slash commands/skills and optional hooks). No custom software is needed.

## Where it lives
New subproject: `/Users/abhyuttangri/dev/Projects/claude-branch_plugin/` (nothing outside it is touched, except this plan being copied in as `PLAN.md`).

## Layout
```
claude-branch_plugin/
  PLAN.md                      <- this file (reference copy)
  README.md                    <- install + usage, short
  .claude-plugin/plugin.json   <- name, version, description, author
  commands/branch.md           <- /branch  : write the handoff
  commands/resume.md           <- /resume-branch : load the handoff in a fresh session
  hooks/hooks.json             <- optional SessionStart hook: if a handoff exists, print a one-line pointer
  scripts/                     <- tiny shell helpers (find handoff, list branches)
```

## Behavior
1. **`/branch [name]`** — Claude writes `.claude-branches/<name>.md` in the current repo, capped (~60 lines): goal, done, in-progress, next steps (ordered), key files (`path:line`), decisions and gotchas, exact commands to run/test, git state (branch, uncommitted files). Uses `git status`/`git diff --stat` only, never full file dumps, to keep tokens low. Adds `.claude-branches/` to `.git/info/exclude` so it is never committed by accident.
2. **`/resume-branch [name]`** — in a new session, reads only that one file (latest if no name) and continues from "next steps". Does not re-explore the repo.
3. **Optional "fork"**: `/branch --fork` also prints the exact `claude` command to start the fresh session (and copies the handoff path), so the switch is one step.
4. **SessionStart hook** (opt-in): prints "Handoff found: <name>, run /resume-branch" — one line, no file contents, zero token cost until used.

## Token-conservation rules (built into the command prompts)
- Summarize from current context; do not re-read files.
- Hard length cap on the handoff; link to code by path instead of pasting.
- Resume reads one file, nothing else, until the user asks.

## Git: you are the author
- `git init` is not needed; the parent repo (`Projects`, branch master) is reused. Commits use your configured identity (Abhyut Tangri / your GitHub noreply email), checked with `git config user.name user.email` before committing.
- Per your saved preference: **no Claude co-author trailer** on any commit.
- Commit only `claude-branch_plugin/` paths (`git add claude-branch_plugin`), so the other untracked folders are not swept in. Push happens only when you say so.
- Suggested commits: (1) scaffold + plugin.json, (2) `/branch` command, (3) `/resume-branch` + hook, (4) README.

## Steps after approval
1. Create the folder, copy this file to `PLAN.md`.
2. Write plugin.json and the two command files (small, ~40 lines each).
3. Add hook + scripts, README.
4. Verify: run `claude --plugin-dir ./claude-branch_plugin`, run `/branch test` in a scratch repo, confirm file is created, capped, and git-excluded; open a new session, run `/resume-branch`, confirm it continues without re-exploring.
5. Commit as you, show you `git log --format='%an <%ae>'` for confirmation, then wait for your go-ahead to push.

## UPDATE: Chat support (same task, now a first-class target)
The Claude Code plugin above does NOT work in claude.ai / desktop-app chat (no plugins, slash commands, hooks, filesystem or git there). Chat gets its own deliverable in the same subproject; both share one handoff format so a handoff from either can resume in the other.

Added files:
```
claude-branch_plugin/chat/
  HANDOFF_PROMPT.md           <- paste-anywhere prompts: "write handoff" + "resume from handoff" (always works)
  claude-branch-skill/SKILL.md <- Claude Skill (name, description, instructions) with the same two behaviors
  build-skill.sh              <- zips the skill folder to dist/claude-branch-skill.zip for upload
  README.md                   <- how to use in chat + how to hand off between Code and chat
```
Chat behavior (no files, so output is the storage):
1. "branch this" / "handoff": Claude outputs ONE copyable code block, max ~40 lines, same sections as the Code handoff (Goal / Done / In progress / Next steps / Key files / Decisions / Commands / State). Built from the current conversation only; no re-asking questions.
2. New chat: paste the block (or say "resume branch" with the Skill installed) and Claude recaps in 3 lines, then continues from Next steps.
3. Optional: store the block in a claude.ai Project's knowledge/instructions so it is available in every new chat of that project.
4. Code <-> chat: the Code `/branch` file can be pasted into chat, and a chat block can be saved as `.claude-branches/<name>.md` for `/resume-branch`.

Caveats to verify during build (not assumed): Skill upload availability depends on the claude.ai plan/app version; the paste prompt is the guaranteed fallback. Skill auto-trigger wording is tested by saying "branch this" in a fresh chat.

Updated commits: add (5) chat prompts, (6) chat Skill + build script + README. Same git rules: authored as you, no Claude trailer, only `claude-branch_plugin/` staged, push only on your go-ahead (the earlier scaffold commit is still unpushed).

## Open items (defaults chosen, tell me to change)
- Handoff stored per-repo in `.claude-branches/` (not global).
- Command names `/branch` and `/resume-branch` (plugin namespace may show as `/claude-branch:branch`).
