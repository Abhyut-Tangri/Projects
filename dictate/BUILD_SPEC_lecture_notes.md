# Build spec for Fable 5 — Lecture Notes mode

## Context

Read `SKILL.md` and the existing `voicecore/` module first. This is an EXTENSION
of the existing project, not a rewrite. The dictation app already works. We are
adding a SECOND app for a different use case: capturing a live lecture and turning
it into structured bullet-point notes.

The core principle from SKILL.md still holds: `voicecore` stays trigger-agnostic
and app-agnostic. All new lecture-specific logic goes in a new app package that
CONSUMES voicecore. Do not put lecture/formatting/LLM code inside voicecore.

## What's different from the dictation app

Dictation = short push-to-talk bursts, paste raw text at cursor.
Lecture notes = ONE long continuous recording, then transcribe, then reshape into
notes, then save to a file. Different trigger, different output, plus a new
LLM formatting step.

## Deliverable — new app: `lecture_notes/`

### 1. Long-form recording
- Hotkey (configurable, default a DIFFERENT key from dictation's ⌘⇧D — suggest
  ⌘⇧L) to START recording. Press again to STOP.
- Must handle long continuous capture (45–90 minutes) without holding the entire
  raw buffer in a way that risks memory blowup — stream to a temp WAV on disk as
  it records, or chunk in memory. Recording reliability over the full session is
  the priority.
- Show a simple "● recording — 12:34 elapsed" indicator in the terminal so the
  user knows it's running.

### 2. Transcription of long audio (voicecore change allowed here)
- The current whispercpp backend reloads the model per call and targets short
  clips. For a 50-minute file this is inefficient and the per-call reload is
  wasteful. Improve the backend to:
  - Transcribe long audio by chunking (e.g. 30–60s segments) and concatenating,
    OR pass the whole file to whisper-cli which already segments internally —
    whichever gives cleaner output. Preserve segment timestamps.
  - Keep a persistent model where practical so repeated transcriptions in one
    session don't reload from scratch.
- This is still behind the `TranscriptionBackend` interface. Don't break the
  existing dictation app's use of it.

### 3. Model size
- Default to a LARGER model for lecture mode: `small.en` or `medium.en`, NOT
  base.en. The audio is a distant, possibly noisy voice across a room, so accuracy
  matters more than speed (processing happens after the lecture, so latency is a
  non-issue). Make the model configurable. Download the chosen model file to
  `models/` if not already present (base.en is already there).

### 4. Notes formatting (the actual "notes" step)
- After transcription, send the transcript to an LLM to convert it into structured
  notes: headings where the topic shifts, bullet points for key points, sub-bullets
  for supporting detail, condensing rambling and filler into clean lines. Preserve
  technical terms and any definitions.
- Use a clear prompt, e.g.: "You are turning a raw lecture transcript into clean,
  organized study notes. Produce markdown with section headings for topic changes
  and concise bullet points. Do not invent content that isn't in the transcript."
- Keep this formatting step in the lecture_notes app, isolated in its own module
  (e.g. `formatter.py`) so it can be swapped or disabled.

### 5. Output
- Save the result as a timestamped markdown file, e.g.
  `notes/2026-07-05_lecture.md`, containing: the formatted notes at top, and the
  full raw transcript below under a "Raw transcript" heading (so nothing is lost if
  the formatting drops something).
- Print the saved file path when done. Add `notes/` to .gitignore (personal data).

## Scope for now vs defer

**Do now:**
- lecture_notes app: start/stop long recording, transcribe with small/medium model,
  LLM-format into bullets, save timestamped markdown with raw transcript appended.
- Recording indicator, config for hotkey + model, notes/ gitignored.

**Defer:**
- Live/real-time notes as the lecture happens (batch-after-stop is fine and more
  reliable).
- Speaker diarization (who said what).
- Auto-detecting slide changes, integrating slides.
- Summary/flashcard generation on top of the notes.

## Realistic expectations note (put this in the README)

- Transcription quality depends heavily on mic distance and room noise. Built-in
  laptop mics struggle with a voice across a room. Recommend: position laptop
  toward the speaker, or use an external USB mic; use small.en or medium.en.
- Recording others may require their consent depending on jurisdiction — the app
  should print a one-line reminder to get permission on first run.

## Before you start

Show me the plan: what changes in voicecore (if any), the new lecture_notes file
tree, and how the LLM formatting call is made. Build and test transcription of a
long audio file BEFORE wiring up the formatting and output.
