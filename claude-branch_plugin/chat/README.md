# claude-branch for chat
Guaranteed way: use `HANDOFF_PROMPT.md` (save prompt, then resume prompt in a new chat).
Skill way (if your plan supports Skills): run `./build-skill.sh`, upload `dist/claude-branch-skill.zip`, then say "branch this" / "resume branch".
Tip: keep the handoff in a claude.ai Project's knowledge so every new chat in it has it.
Code <-> chat: same format. Paste a Code `.claude-branches/<name>.md` into chat, or save a chat block as that file for `/resume-branch`.
