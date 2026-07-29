# Build spec for Fable 5 (paste into Claude Code)

## Step 0 — Read the SKILL.md first

Before writing any code, read `SKILL.md` (the local voice transcription pipeline
doc) in full. It defines the module boundary, the `TranscriptionBackend` /
`TranscriptionResult` / `Recorder` interfaces, the audio format contract (16 kHz
mono float32), and the backend tradeoffs. Treat that interface as fixed. Do not
inline transcription logic into the app.

## Goal

A local, offline macOS voice-dictation tool: **global hotkey → record → local
Whisper transcription → insert text at the cursor.** No cloud, no telemetry.

Non-negotiable architecture constraint: the audio→text pipeline is a **standalone,
reusable module**. A future voice-assistant project will import this same module
and feed it audio from a different trigger. So the module must not import or depend
on anything hotkey-, UI-, or clipboard-related.

## Environment (already set up — don't redo)

- macOS on Apple Silicon.
- Homebrew installed. `portaudio` and `whisper-cpp` already installed via brew.
- The whisper.cpp binary runs as **`whisper-cli`** (verified). Call it by that name.
- Model file already present at `models/ggml-base.en.bin`. Use it; don't re-download.
- A `.gitignore` already excludes `models/`, `*.bin`, `.venv/`, `__pycache__/`,
  `.DS_Store`. Keep model weights and venvs out of git.
- This project lives at `~/dev/projects/dictate`, a subfolder of the `projects`
  repo. Do not run `git init` here — the parent `projects` folder is the repo root.

## Deliverable 1 — Standalone module: `voicecore`

Package layout:

```
voicecore/
  __init__.py
  types.py          # TranscriptionResult dataclass, TranscriptionBackend Protocol
  backends/
    __init__.py
    whispercpp.py    # concrete backend (default)
  recorder.py       # Recorder class (sounddevice, 16kHz mono float32)
  pipeline.py       # record_and_transcribe() convenience + transcribe_file()
```

Requirements:
- Implement `TranscriptionBackend` exactly as specified in SKILL.md:
  `transcribe(audio: np.ndarray, language="en") -> TranscriptionResult`.
- Input audio is an **in-memory float32 mono 16 kHz numpy array**, never a file
  path (except in the `transcribe_file()` helper, which loads + resamples + calls
  `transcribe()`).
- Assert/normalize sample rate to 16 kHz at the boundary. Fail loudly on mismatch.
- `Recorder` captures 16 kHz mono float32 via `sounddevice`, with `start()`,
  `stop() -> np.ndarray`, and context-manager support.
- **`voicecore` must not import `pynput`, clipboard libs, or any UI/hotkey code.**
  Enforce this — it's what makes the module reusable.
- Warm-load the model on backend init so the first real transcription isn't a cold
  start.
- Populate `latency_s` and `duration_s` in the result (useful for tuning).

### Backend choice

Default backend: **whisper.cpp**, because it uses Metal on Apple Silicon (faster
than faster-whisper, which is CPU-only on Mac since CTranslate2 has no Metal
support). Implement it the most reliable way for a first build:

- Preferred: subprocess to the `whisper-cli` binary (write the buffer to a temp
  16 kHz WAV, invoke `whisper-cli` pointed at `models/ggml-base.en.bin`, parse the
  text out). Dead simple, no C build flags. The binary is already installed.
- Keep the backend fully behind the `TranscriptionBackend` interface so
  `mlx-whisper` or `faster-whisper` can be added later as a config flag without
  touching callers.
- Do **not** implement more than one backend today — just leave the seam clean.

Default model: `base.en` at `models/ggml-base.en.bin` (feels instant for
push-to-talk). Make model path/size a config value; document `small.en` and
`large-v3-turbo` as accuracy upgrades.

## Deliverable 2 — Thin wrapper app: `dictate`

A minimal app that consumes `voicecore` and adds only the OS-integration glue:

- **Global hotkey** via `pynput` (e.g. a toggle: press once to start, again to
  stop; or push-to-talk hold). Toggle is simpler and more reliable for v1.
- On start signal: call `voicecore.Recorder`. On stop signal: `stop()` → pass the
  buffer to the backend's `transcribe()` → get `.text`.
- **Insert text at cursor** via clipboard + synthesized ⌘V (`pynput` keyboard
  controller). Save and restore the previous clipboard contents around the paste.
  (Typing char-by-char is the fallback; clipboard-paste is more robust for a block
  of text.)
- Read config (hotkey, model path, backend, language) from a small config file.
- First-run message explaining required macOS permissions: **Microphone**,
  **Accessibility**, and **Input Monitoring** (global hotkeys + key synthesis won't
  work without them, and the OS won't always prompt). Note that the permissions are
  granted to the *host* process running Python (Terminal / iTerm / the editor),
  not to a "dictate" app.

The app must call into `voicecore` for all record/transcribe logic. If you find
yourself writing audio-capture or Whisper code inside `dictate`, stop — it belongs
in the module.

## Setup the build should produce

- A `requirements.txt` (or `pyproject.toml`) listing: `numpy`, `sounddevice`,
  `pynput`, plus whatever WAV I/O helper you use (e.g. `soundfile`).
- A `.venv` created and dependencies installed into it. (venv is gitignored.)
- A short `README.md` with: how to activate the venv, how to run `dictate`, the
  permissions checklist, and how to run the module unit test.

## Library choices summary (with the one tradeoff that matters)

- **Capture:** `sounddevice` (clean 16 kHz mono).
- **Transcription:** **whisper.cpp** via the installed `whisper-cli` binary
  (Metal-accelerated on Apple Silicon). Chosen over `faster-whisper` specifically
  because faster-whisper's CTranslate2 backend has no Metal support and runs
  CPU-only on Mac — slower on exactly the hardware we're targeting. `mlx-whisper`
  is a strong Apple-Silicon-only alternative; keep it as a future backend behind
  the interface.
- **Hotkey + insertion:** `pynput` (+ clipboard). App layer only.

## Scope: realistic for one day vs defer

**Do today (achievable, end-to-end working):**
- `voicecore` module with `Recorder`, one whisper.cpp backend, the interfaces from
  SKILL.md, warm model load.
- `dictate` app: toggle hotkey → record → transcribe → clipboard-paste at cursor.
- Config file for hotkey/model. First-run permissions notice.
- venv + requirements + README. Acceptance test below passing.

**Defer (do not attempt in v1):**
- Streaming / partial (live) transcription as you speak.
- VAD / silence auto-stop and wake-word triggering (the assistant project's job;
  the module is already ready for it via direct `transcribe()`).
- Menu-bar UI, status indicator, notarized `.app` packaging.
- Multiple backends wired up, model-download-manager UI.
- Punctuation/formatting post-processing, custom vocabulary, per-app behavior,
  secure-input handling.

## Acceptance test

1. Launch `dictate`; grant permissions when prompted.
2. Put the cursor in TextEdit.
3. Trigger the hotkey, say "the quick brown fox jumps over the lazy dog," trigger
   again to stop.
4. Within ~1–2 seconds, that sentence appears at the cursor.
5. Separately, unit-test `voicecore` by feeding a WAV fixture straight to
   `transcribe()` with **no** microphone or hotkey involved — proving the module is
   independently reusable.

## Before you start

Show me your plan (file tree + what each file does + the order you'll build in)
before writing any code. Build `voicecore` first and get its unit test passing
before touching the `dictate` app.
