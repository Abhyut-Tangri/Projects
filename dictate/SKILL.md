---
name: local-voice-transcription
description: >
  Reusable, offline speech-to-text pipeline for macOS. Captures microphone audio
  and returns a transcribed text string using a local Whisper model — no network,
  no cloud, no data leaves the machine. Use for push-to-talk dictation, a
  voice-activated assistant, meeting note capture, or any feature that needs
  "audio in → text out" locally. The pipeline is trigger-agnostic: it does not
  own the hotkey, the UI, or the text-insertion step. Those belong to the calling
  app.
---

# Local Voice Transcription Pipeline

## What this is

A standalone module that turns spoken audio into text, fully offline, on Apple
Silicon Macs (works on Intel too, slower). It is the shared core for:

- **Dictation app** (v1): global hotkey → record → transcribe → insert at cursor.
- **Voice assistant** (future): wake word / VAD → record → transcribe → feed to
  an intent layer.

Both consumers use the *same* module. The only difference is what triggers a
recording and what happens to the returned string. Keep that boundary strict.

## The interface (this is the contract — don't break it)

Two independent concerns, kept separate so callers can mix and match:

### 1. Transcription (pure function, no I/O device access)

```python
class TranscriptionBackend(Protocol):
    def transcribe(
        self,
        audio: np.ndarray,          # float32, mono, 16 kHz, range [-1.0, 1.0]
        language: str | None = "en",
    ) -> TranscriptionResult: ...

@dataclass
class TranscriptionResult:
    text: str                       # the primary output everything else consumes
    language: str
    duration_s: float               # length of input audio
    latency_s: float                # wall-clock time to transcribe
    segments: list | None = None    # optional word/segment timing, backend-permitting
```

- **Input:** an in-memory audio buffer (NOT a file path — keep it in memory so the
  assistant can stream/chunk without touching disk). Provide a `transcribe_file()`
  convenience that just loads + resamples + calls `transcribe()`.
- **Output:** `TranscriptionResult`. 95% of callers only touch `.text`.
- **No microphone, no hotkey, no clipboard.** This layer is testable with a WAV
  fixture and zero permissions.

### 2. Recording (mic → buffer)

```python
class Recorder:
    def start(self) -> None: ...          # begins capture (16 kHz mono float32)
    def stop(self) -> np.ndarray: ...     # returns the captured buffer
    # context-manager sugar for push-to-talk:
    def __enter__(self): self.start(); return self
    def __exit__(self, *exc): self._buffer = self.stop()
```

Recording is separate from transcription on purpose: the assistant will supply
its own audio source (continuous stream + VAD/wake word) and will call
`transcribe()` directly, bypassing `Recorder`. The dictation app uses both.

### Convenience entry point

```python
def record_and_transcribe(backend, max_seconds=30) -> str:
    with Recorder() as r:
        ...  # caller signals stop
    return backend.transcribe(r.buffer).text
```

## Audio format (get this right or accuracy tanks)

Whisper models expect **16 kHz, mono, float32 in [-1, 1]**. Capture at 16 kHz
directly if the device supports it; otherwise resample. Don't feed 44.1/48 kHz
raw — you'll get garbage or silent failures. `sounddevice` can request 16 kHz mono
straight from the device on most Macs.

## Backend / model choices

The pipeline defines `TranscriptionBackend` as an interface with interchangeable
implementations. Pick a default, keep the seam.

| Backend | Accel on Apple Silicon | Install pain | Notes |
|---|---|---|---|
| **whisper.cpp** (via `pywhispercpp`, or subprocess to `whisper-cli`) | Metal GPU | Low–med | Portable, battle-tested, tiny footprint. Subprocess-to-prebuilt-binary is the most robust day-one path; bindings keep audio in-memory but the build can be finicky. **Default recommendation.** |
| **mlx-whisper** | Apple GPU (MLX) | Low | Easiest high-perf path on Apple Silicon; `pip install`, models auto-download. **Apple Silicon only** (no Intel). Strong alternative default if you never need Intel. |
| **faster-whisper** (CTranslate2) | ❌ CPU only on Mac | Low | Nicest Python API, built-in VAD + word timestamps. But CTranslate2 has **no Metal support**, so on Apple Silicon it's CPU-bound and slower than the two above. Fine as a portable fallback. |

Net: on a modern Mac, **whisper.cpp (Metal)** or **mlx-whisper** will beat
faster-whisper because faster-whisper can't use the GPU here. Wire one behind the
interface; the others become a config flag.

## Model size tradeoffs

Whisper sizes, roughly, on M-series with GPU acceleration. RTF = real-time factor
(processing time ÷ audio length; lower is faster; <1 = faster than realtime).
Numbers are ballpark and vary a lot by chip generation — measure on your machine.

| Model | RTF (approx) | Quality | Use for |
|---|---|---|---|
| `tiny.en` | ~0.05–0.1× | Low | Short commands, latency-critical |
| `base.en` | ~0.1–0.2× | Decent | **Dictation default** — feels instant |
| `small.en` | ~0.3–0.5× | Good | Best balance when accuracy matters |
| `medium.en` | ~0.7–1.0× | High | Accuracy over speed |
| `large-v3` | ~1.5–2.5× | Best | Batch / non-interactive |
| `large-v3-turbo` | ~0.4–0.7× | Near-large | **Best quality/speed combo** if hardware has headroom |

Practical notes:
- **`.en` variants** are more accurate for English-only; drop the suffix only if you
  need multilingual.
- For **short push-to-talk utterances**, even "slow" models finish in well under a
  second of wall-clock, because absolute audio length is tiny. RTF matters most for
  long recordings. Start at `base.en`, jump to `small.en` or `large-v3-turbo` if
  accuracy disappoints.
- `distil-*` models (English) trade a sliver of accuracy for extra speed — worth a
  look if you want small.en accuracy at base.en speed.
- Model files download once and cache locally. First run pulls weights; after that
  it's fully offline. (Grab current model files at build time — newer turbo/distil
  variants may exist beyond what's listed here.)

## Dependencies

- `sounddevice` (PortAudio) for capture — clean 16 kHz mono API.
- `numpy` for the audio buffer.
- One transcription backend from the table above.
- (App layer only, NOT this module: `pynput` for hotkey + key synthesis,
  `pyperclip`/`pbcopy` for clipboard.)

## macOS permissions (the #1 source of "it silently does nothing")

- **Microphone** — for recording. Prompted on first capture.
- **Accessibility** and/or **Input Monitoring** — required for global hotkeys and
  for synthesizing the paste keystroke. The app must be granted these in System
  Settings → Privacy & Security; the OS will not always prompt. Document this in
  the app's first-run message.
- Transcription itself needs no permissions — another reason to keep it separate
  and unit-testable.

## Known gotchas

- **Secure input fields** (password boxes, some terminals) block synthesized
  keystrokes and clipboard paste. Expected; don't try to defeat it.
- **Clipboard clobbering:** if inserting via copy+paste, save and restore the prior
  clipboard contents.
- **Cold start:** the first transcription after launch loads the model into memory
  (hundreds of ms to seconds). Warm the model at app start so the first real
  dictation isn't laggy.
- **Sample rate mismatch** is the most common silent-failure cause — assert 16 kHz
  at the pipeline boundary.

## Environment notes (this machine)

- Prereqs installed via Homebrew: `portaudio`, `whisper-cpp`.
- The whisper.cpp binary is invoked as **`whisper-cli`** (confirmed working). Use
  that exact command name in the subprocess backend.
- Model file present at `models/ggml-base.en.bin` (base.en).
