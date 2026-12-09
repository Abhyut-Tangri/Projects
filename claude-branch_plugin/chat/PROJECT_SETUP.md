# 2-minute setup (Claude desktop chat / claude.ai)
There is no real button in chat, so "branch" is a one-word trigger and a Project holds the memory.
1. Create a **Project** per science project (sidebar > Projects > New).
2. Project instructions, add: `If I say "branch", write the STATE block (max 40 lines, merge the old one). If I say "resume", recap in 3 lines and continue from Next steps.`
3. (Optional) Upload `dist/claude-branch-skill.zip` in Settings > Capabilities > Skills, if your plan shows Skills. Build it with `sh build-skill.sh`.
4. When the chat gets long: say **branch**. Copy the block, open the Project's knowledge, replace the old STATE file/text with it.
5. Start a new chat in the same Project and say **resume**.
Optional: with the Notion connector, say "branch and save to Notion page <name>" instead of pasting.
