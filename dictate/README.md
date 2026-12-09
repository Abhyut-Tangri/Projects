# dictate

Local, offline voice dictation for macOS: **global hotkey → record → local
Whisper transcription → text appears at your cursor.** No cloud, no telemetry;
audio never leaves the machine.

There's also a second app, **`lecture_notes/`**, for capturing a whole lecture
and saving a local transcript — see below.

Parts, deliberately separate:

- **`voicecore/`** — reusable audio→text pipeline (mic capture + whisper.cpp
  transcription). No hotkey, UI, or clipboard code; both apps import this same
  module and feed it audio their own way.
- **`dictate_app/`** — thin OS glue: pynput hotkey, clipboard paste, config.
- **`lecture_notes/`** — thin OS glue for long-form capture: pynput hotkey,
  disk-streamed recording, timestamped transcript file.

## Prerequisites (already installed on this machine)

- `brew install portaudio whisper-cpp` (the binary is `whisper-cli`)
- Model file at `models/ggml-base.en.bin`

## Setup

```sh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```sh
source .venv/bin/activate
python -m dictate_app
```

Put your cursor in any text field, press **⌘⇧D** to start recording, speak,
press **⌘⇧D** again — the text pastes at the cursor a moment later. Edit
`config.toml` to change the hotkey, model, or language.

## macOS permissions checklist (the #1 "it silently does nothing" cause)

System Settings → Privacy & Security. Grant these to the app **hosting
Python** — Terminal, iTerm, or your editor — not to "dictate":

| Permission | Needed for | Prompted? |
|---|---|---|
| Microphone | recording | yes, on first record |
| Accessibility | synthesizing the ⌘V paste | often **not** — add manually |
| Input Monitoring | the global hotkey | often **not** — add manually |

Also expected: secure input fields (password boxes, some terminals) block
synthesized paste by design.

## Tests

The module unit test feeds a WAV fixture straight to the transcriber — no
microphone, no hotkey, no permissions — proving `voicecore` is independently
reusable:

```sh
.venv/bin/python -m unittest discover tests -v
```

## Accuracy vs speed

Default model is `base.en` (feels instant for push-to-talk). If accuracy
disappoints, download `ggml-small.en.bin` (best balance) or
`ggml-large-v3-turbo.bin` (near-large quality, still fast) into `models/`
and point `model_path` in `config.toml` at it.

---

# lecture_notes

Capture a whole lecture and save it as a **local, timestamped transcript** —
then paste that into Claude (or any notes tool) to format into study notes
yourself. There is **no LLM and no network** in this app; it only records and
transcribes.

**Different from dictation:** one long continuous recording (not push-to-talk
bursts), streamed to a WAV on disk as it records so a 90-minute session never
risks a memory blowup, then transcribed in one pass and saved to a file.

## Run

```sh
source .venv/bin/activate
python -m lecture_notes
```

Press **⌘⇧L** to start recording — you'll see a live `● recording — 12:34
elapsed` indicator. Press **⌘⇧L** again to stop. Transcription runs (a few
minutes for a long lecture) and the transcript lands in
`notes/2026-07-05_1430_lecture.md`, one timestamped line per segment.

The lecture model is **`small.en`** by default (more accurate than dictation's
`base.en`, which matters for a distant voice; speed is irrelevant since
transcription happens after the lecture). It auto-downloads to `models/` on
first run if missing. Edit the `[lecture]` table in `config.toml` to change the
hotkey, model (`ggml-medium.en.bin` for still more accuracy), or `max_minutes`
cap.

## Permissions

Same as dictation but simpler — **Microphone** and **Input Monitoring** only
(no Accessibility, since nothing is pasted). Grant them to the terminal/editor
hosting Python.

## Getting a usable recording (read this first)

Transcription quality depends heavily on **mic distance and room noise.** A
built-in laptop mic struggles with a voice across a room:

- Point the laptop toward the speaker, or use an **external USB mic**.
- Use `small.en` or `medium.en`, not `base.en`.

**Consent:** recording others may require their permission depending on your
jurisdiction — get it before you record. The app prints this reminder on start.

## If something goes wrong mid-session

The recording WAV is kept until the transcript is written successfully. If
transcription fails, the app prints the WAV path and you can recover it later:

```sh
python -m lecture_notes.transcribe notes/.recording_2026-07-05_1430.wav
```
