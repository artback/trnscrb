# Trnscrb Swift App

Signed macOS menu bar app for meeting transcription and dictation. No Python,
no pip, no torch. Built with Swift 5.10 / SwiftPM.

## Features

- **Meeting transcription** — hold "Start Transcribing", record, "Stop"
  auto-transcribes and saves to `~/meeting-notes`
- **Dictation** — mic-only capture for short voice notes
  - *Message to Clipboard* — transcribes, copies text to pasteboard
  - *Brain Dump* — transcribes, saves as a note
- **Push-to-talk** — hold a hotkey to dictate (CGEvent tap)
- **System audio** — captures meeting participants natively via ScreenCaptureKit
  (no BlackHole driver needed)
- **Speaker diarization** — pyannote models exported to ONNX, CPU clustering
- **Semantic search** — ONNX sentence-transformers vector index
- **Voiceprints** — speaker identification from voice samples
- **Voice glossary** — Whisper hotword biasing from a glossary
- **Obsidian vault** — atomic note creation with Dataview frontmatter
- **Action items** — parse/record/resolve/jira-link from transcripts
- **Live captions** — real-time transcription overlay

## Requirements

- macOS 14.0+ (Sonoma)
- Apple Silicon (M1/M2/M3/M4) — CTranslate2 has no x86_64 release yet

## Install

### Quick install (recommended)

```bash
# Download the .app from the latest release
# or build from source (see below)

# Add the whisper model
mkdir -p ~/.config/trnscrb/models
# Download a whisper model (e.g. tiny.en for English-only, tiny for multilingual)
# See: https://github.com/ggerganov/whisper.cpp/tree/master/models

# Run
open /Applications/Trnscrb.app
```

### Build from source

```bash
# 1. Install Swift toolchain 6.0.3
#    Download from: https://www.swift.org/download/
#    Or use Xcode 15.x (includes Swift 5.9+)

# 2. Install inference runtimes
pip install ctranslate2 onnxruntime

# 3. Build
cd swift
./build-app.sh
```

### Add to Applications

```bash
cp -R swift/build/Trnscrb.app /Applications/
```

## Usage

### Menu bar icon
- **Left-click** — opens the menu
- **Right-click** — opens the menu
- **🔴 MM:SS** — elapsed recording time (during recording)

### States

| State | Icon | Start | Stop |
|-------|------|-------|------|
| Idle | 🎤 | ✓ | ✗ |
| Recording | 🔴 | ✗ | ✓ |
| Transcribing | 🔴 | ✗ | Transcribing… |

### Dictation
1. *Dictation → Message to Clipboard* — mic capture, transcribe, paste to active app
2. *Dictation → Brain Dump* — mic capture, transcribe, save to `~/meeting-notes`
3. *Dictation → Stop Dictation* — stops recording and transcribes

### Hotkeys
- *Dictation → PTT: on* — enables push-to-talk (requires Input Monitoring permission)
- *Dictation → Stop Dictation* — stops dictation

### Settings
- *Settings → Provider* — set transcription backend (CTranslate2 / OpenAI / …)
- *Settings → Endpoint* — API endpoint (for cloud backends)
- *Settings → API Key* — API key (for cloud backends)
- *Settings → Test Endpoint & Load Models* — verify backend and load models
- *Open Notes Folder* — opens `~/meeting-notes`
- *Quit* — exits the app

## File locations

| Item | Path |
|------|------|
| Notes | `~/meeting-notes` |
| Settings | `~/.config/trnscrb/settings.json` |
| Voiceprints | `~/.config/trnscrb/voiceprints.json` |
| Glossary | `~/.config/trnscrb/glossary.json` |
| Model cache | `~/.config/trnscrb/models/` |
| Logs | `~/Library/Logs/trnscrb.log` (rotating, 5 MB × 3) |
| State | `~/.config/trnscrb/state.json` |

## Models

The app needs a Whisper model in CTranslate2 format.

```bash
# Tiny model (fastest, least accurate)
# Download: https://huggingface.co/ctranslate/whisper-tiny

# Install model (unzip, place in ~/.config/trnscrb/models/whisper/)
mkdir -p ~/.config/trnscrb/models
unzip whisper-tiny.zip -d ~/.config/trnscrb/models/whisper/
```

Available models (smallest → largest):
- `whisper-tiny` / `whisper-tiny.en` — fast, English-only (tiny.en)
- `whisper-base` / `whisper-base.en` — basic quality
- `whisper-small` / `whisper-small.en` — good quality
- `whisper-medium` / `whisper-medium.en` — high quality
- `whisper-large` — best quality (slower)

## Permissions

The app requests:
- **Microphone** — to capture audio for transcription
- **Input Monitoring** — for push-to-talk (PTT) key recognition
- **Screen Recording** — for system audio capture (meeting participants)

Grant these in: System Settings → Privacy & Security

## Troubleshooting

### "No audio input device"
- Check that the microphone is connected and selected
- Verify in System Settings → Sound → Input

### "Model not found"
- Check that the CTranslate2 model is at `~/.config/trnscrb/models/whisper/`
- The directory should contain `consolidated.pt`, `vocabulary.json`, etc.

### "Transcription failed"
- Check logs: `tail -f ~/Library/Logs/trnscrb.log`
- Try a smaller model (tiny → base → small)

### App won't open
- The app is self-signed; macOS will show a warning. Go to System Settings
  → Privacy & Security and click "Open Anyway".
- If needed, re-sign locally:
  ```bash
  codesign --force --sign - /Applications/Trnscrb.app
  ```

## CI / Development

```bash
# Build (from swift/)
swift build -c release

# Test
swift test

# Build .app
./build-app.sh
```

## Architecture

```
TrnscrbApp/    — macOS menu bar app (AppKit, AVFAudio, ScreenCaptureKit)
├── main.swift — @main entry, NSApplicationDelegate, NSStatusItem
├── Recorder   — AVAudioEngine mic capture + ScreenCaptureKit system audio
│              — mixed via ring buffer, 16kHz mono, 16-bit PCM WAV
├── Dictation  — message/brain-dump presets, command matching, clipboard
├── PTT*       — push-to-talk: hotkey parsing, state machine, CGEvent tap,
│              — one-shot key capture (Record PTT Key menu)
├── SystemAudio — ScreenCaptureKit stream (SCK → ring buffer → Recorder)

TrnscrbCT2/    — CTranslate2 transcription FFI (C++ shim, links libctranslate2)
├── ct2_shim_real.cpp — WAV reader, log-Mel, Whisper encode+generate
├── ct2_shim.h          — C-only facade for Swift import
└── module.modulemap    — C module definition

TrnscrbONNX/   — ONNX Runtime FFI (dlopen + OrtApi vtable, no link dependency)
├── onnx_shim_real.c  — runtime session, tensor run
├── include/          — vendored ONNX Runtime C API headers
└── onnxruntime_c_api.h

TrnscrbCore/   — portable logic (builds on Linux + macOS)
├── Transcript      — header formatting, filler removal, stutter collapse
├── Settings        — JSON settings with deep-merge, corrupt-file fallback
├── Storage         — notes-dir layout, filename parsing, retention
├── Search          — keyword + vector hybrid search (RRF)
├── Obsidian        — vault note creation with Dataview frontmatter
├── ActionItems     — parse/record/resolve/jira-link from transcripts
├── Attribution     — speech floor, speaker detection
├── Voiceprints     — speaker identification, voice enrollment
├── Glossary        — Whisper hotword biasing, fuzzy correction
├── ONNXVectorIndex — incremental vector index with .npy storage
├── Diarizer        — speaker diarization protocol (Noop + ONNX impl)
├── ONNXDiarizer    — pyannote segmentation + embedding via ONNX, CPU clustering
├── Backlog         — WAV header finalization, backlog store
├── Health          — component health tracking
├── Catalog         — model cache management
├── Analytics       — talk time, capture health, header formatting
├── Diff/JSON       — SequenceMatcher, JSON tree model
└── Log             — rotating file logger
```

## License

Same as the Python trnscrb project.

## Acknowledgements

- CTranslate2: [OpenNMT/CTranslate2](https://github.com/OpenNMT/CTranslate2)
- ONNX Runtime: [onnxruntime](https://github.com/microsoft/onnxruntime)
- Whisper: [OpenAI Whisper](https://github.com/openai/whisper)
- pyannote: [pyannote.audio](https://github.com/pyannote/pyannote-audio)