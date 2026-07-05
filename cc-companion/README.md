# cc-companion — Waker Upper + Status Widget for Claude Code (macOS)

Two small local tools that tell you what your Claude Code session is doing —
audibly (the **waker**) and visually (a **menu-bar widget**). Both are pure
*consumers* of the `claude-code-state-detection` contract: they read
`~/.claude/cc-state/state.json` (plus `events.jsonl` and `sessions/<id>.json`)
and never capture events themselves.

```
cc-companion/
├── detection/cc-state-writer      # hook writer (source of the state files)
├── waker/
│   ├── waker                      # daemon + stop/snooze/status CLI (bash)
│   └── com.local.ccwaker.plist    # LaunchAgent
├── widget/
│   ├── Sources/main.m             # AppKit NSStatusItem app (the build used)
│   ├── Sources/main.swift         # SwiftUI MenuBarExtra variant (see note)
│   ├── build.sh                   # builds build/CCStatus.app, ad-hoc signs it
│   └── com.local.ccwidget.plist   # LaunchAgent
└── README.md
```

## What you'll hear / see

| Session state | Meaning | Waker sound | Widget icon (from `~/.claude/cc-companion/assets/`) + label |
|---|---|---|---|
| `working` | Claude is generating / running tools | — (any alarm is cut) | `cc_working.png`, "Working" |
| `idle` (turn done) | Code is done, waiting for you | **Glass**, once | `cc_idle.png`, "Idle" |
| `idle` + `question` | Claude *asked you something* | **Hero**, twice | `cc_idle.png`, "Answer?" |
| `waiting_for_input` | Blocked on you (permission prompt / idle nudge) | **Submarine, looping every 2 s until stopped/snoozed** | `cc_waiting.png`, "Waiting" |
| `error` | Stop failure | **Sosumi**, once | `cc_waiting.png`, "Error" |
| `ended` | Session closed | — | `cc_idle.png`, "Ended" |

Icons are PNGs rendered at ~18 pt (aspect preserved) with `isTemplate = false`,
so they keep their own color (coral) instead of being tinted monochrome by the
menu bar. They are loaded uncached — overwrite the files and the next state
change picks them up. If a PNG is missing the widget falls back to text-only.
The text label next to the icon can be hidden via the menu's **Show Label**
toggle (persisted).

The `question` flag is a best-effort hint (last assistant message ends in "?").
If more than one session is active, the widget shows a count ("Working (2)")
and reflects the most recent one.

## Install

### 0. Detection layer (prerequisite)

Per the `claude-code-state-detection` skill: the writer is installed at
`~/.claude/cc-companion/bin/cc-state-writer` (a copy of
`detection/cc-state-writer`) and registered in `~/.claude/settings.json` on
`SessionStart`, `UserPromptSubmit`, `PreToolUse`, `PostToolUse`,
`Notification`, `Stop`, `SessionEnd`. Restart Claude Code after (re)wiring
hooks. Verify:

```sh
tail -f ~/.claude/cc-state/events.jsonl   # then interact with a session
```

### 1. Waker

```sh
cp waker/waker ~/.claude/cc-companion/bin/waker && chmod +x ~/.claude/cc-companion/bin/waker
cp waker/com.local.ccwaker.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.local.ccwaker.plist
```

CLI (also symlinked at `~/.claude/cc-state/bin/waker`; add to PATH if you like):

```sh
waker stop          # silence a looping alarm
waker snooze [10]   # silence + suppress all ringing for N minutes
waker status        # current state, question flag, snooze, alarm pid
```

Optional config, `~/.claude/cc-state/waker.conf` (KEY=VALUE; defaults built in):
`RING_STATES`, `SOUND_IDLE`, `SOUND_QUESTION`, `SOUND_WAITING`, `SOUND_ERROR`,
`LOOP_INTERVAL`, `QUESTION_REPEATS`, `SNOOZE_DEFAULT_MIN`, `POLL_MS`.

### 2. Widget

```sh
cd widget && ./build.sh        # ObjC/AppKit build via clang; ad-hoc signs
cp com.local.ccwidget.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.local.ccwidget.plist
```

The plist launches the app from `widget/build/CCStatus.app` — rebuild then
`launchctl kickstart -k gui/$(id -u)/com.local.ccwidget` to pick up changes.

The menu shows state, project (cwd basename), last message, time since update,
and **Silence Alarm / Snooze 10 min** items that shell out to the `waker` CLI —
the one intentional cross-tool touch, so all alarm logic stays in the waker.

> **Note on the Swift variant:** `Sources/main.swift` is the SwiftUI
> `MenuBarExtra` version from the spec. On this machine the Command Line Tools
> currently have a compiler/SDK mismatch that breaks *all* `swiftc` builds, so
> `build.sh` compiles the functionally identical AppKit version with clang.
> After repairing CLT (`sudo rm -rf /Library/Developer/CommandLineTools &&
> xcode-select --install`), `./build.sh --swift` builds the SwiftUI one.

### Unload / reload

```sh
launchctl bootout gui/$(id -u)/com.local.ccwaker     # stop + unload
launchctl bootout gui/$(id -u)/com.local.ccwidget
# re-load with the bootstrap commands above
```

Both agents have `RunAtLoad`, so they survive logout/login. The waker has
`KeepAlive=true`; the widget intentionally does not (its menu has Quit).
Logs: `/tmp/ccwaker.log`, `/tmp/ccwidget.log`.

## Permissions

**None.** By design both tools only read files under `~/.claude` and play
sound via `afplay` — so **no Accessibility, no Input Monitoring, no
Notification Center** prompts. That is exactly why the file-based contract
exists; don't replace it with screen scraping or global event taps.

Gatekeeper: `build.sh` ad-hoc signs the app (`codesign -s -`), which is enough
for a personal local build. If macOS still complains after copying the app
elsewhere: right-click → Open once, or
`xattr -dr com.apple.quarantine path/to/CCStatus.app`. No notarization.

## Quick test

1. Send a prompt to a Claude Code session → widget flips to **Working**.
2. Let it finish → **Glass** chime, widget shows **Idle** (or **Hero ×2** and
   "Answer?" if Claude ended with a question).
3. Trigger a permission prompt → **Submarine** loops, widget shows **Waiting**
   in orange. `waker stop` (or menu → Silence Alarm) kills it;
   `waker snooze 10` also suppresses ringing for 10 minutes.
4. `waker status` shows state / question / snooze / alarm at any time.

## Out of scope for v1 (deliberate)

Transcript-tailing fallback for un-hooked sessions; question detection beyond
the ends-with-"?" heuristic; per-session dashboard (the contract already
supports it via `sessions/*.json`); Notification Center banners with action
buttons; global hotkeys (would require Input Monitoring); floating panel
variant; signing/notarization/distribution; Windows/Linux.
