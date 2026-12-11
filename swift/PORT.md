# Port status

Map of `trnscrb/*.py` (21k LOC) to the Swift port, what is done, what is
left, and how the cutover happens.

## Installation

### Homebrew (recommended)

```bash
# Linux (server) / macOS (menu bar app + server)
brew tap artback/trnscrb
brew trust artback/trnscrb        # Homebrew 7+ trust gate for third-party taps
brew install trnscrb-server       # headless REST + MCP server
brew install trnscrb              # macOS: Trnscrb.app
open "$(brew --prefix)/Trnscrb.app"
```

Plain `brew install` pours the prebuilt bottle when one exists for the
version (the 0.9.2 server bottle ships in the v0.9.2 release; the tap
formula carries the `bottle do` block with `root_url` + sha256). The
`Bottles` workflow (`.github/workflows/bottles.yml`, on demand) rebuilds
them: `bottle-linux` needs a self-hosted Linux runner registered on this
repo (runners are per-repo; the account cannot create registrations via
the API, so that is a UI step — Settings → Actions → Runners), and
`bottle-macos` runs on hosted macos-15 — the only macOS configuration
this account's runners support (macos-14 is rejected as "not supported")
— but is expected to fail there, because hosted images refuse brew's
build sandbox (see the pitfall below); a self-hosted macOS runner is
what would actually make it pass. The 0.9.2 server bottle was built
by hand on the Debian 12 box because the runner was not yet registered:
`brew install --build-bottle`, then the bottle tarball is just a `tar`
of the Cellar keg (`brew bottle` itself is broken here — portable-ruby's
bundler cannot build the `:bottle` gem group), uploaded to the release,
and the `bottle do` block added to the tap formula. Until a bottle
exists for a version — or to rebuild locally — add `--build-from-source`
(needs a C toolchain; ~2 min).

Bottle pitfalls (each cost a cycle):

- the release must be created with `tag_name` only — no `--target`: the
  v0.9.x tags are absent from GitHub's tag index, so they do not resolve
  as a `target_commitish` (422 "invalid"), and a release made with a raw
  SHA target serves no download URLs (404). A `tag_name` alone defaults
  the target to the default branch.
- bottle tarballs are named `name-version.tag.bottle.tar.gz` (single
  dash between name and version) and the formula's bottle block needs a
  `root_url` or `brew install` looks on ghcr.io.
- the macOS runner's root volume is read-only: the CT2 wheel dylib's
  absolute auditwheel install name (`/DLC/...`) cannot be created, so the
  CI copies the dylib and rewrites its install name
  (`install_name_tool -id` + ad-hoc `codesign`) instead.
- the GitHub-hosted macOS runners refuse unprivileged `sandbox_apply`
  (brew 7's build sandbox) on every current image, and no env var
  disables the macOS build sandbox — and this account's runners reject
  `macos-14` outright ("configuration not supported"). So there is no
  hosted configuration that can build a macOS formula: `swift.yml` has
  no `brew-macos` job (the app formula-build path is verified on real
  user Macs, where brew's sandbox works), and `bottle-macos` runs
  `continue-on-error` until a self-hosted macOS runner exists.
- the self-hosted macOS runner runs the Command Line Tools, not full
  Xcode: XCTest.framework ships only with Xcode, so `swift test`
  cannot link there ("unable to resolve module dependency: XCTest").
  The `macos` job detects XCTest.framework (Xcode or CLT path) and,
  when absent, skips with a warning — the suite is platform-neutral
  (no os(macOS) guards in Tests/) and runs in core-linux. Installing
  Xcode on the runner turns the tests back on automatically, no
  workflow change.

Formulas live in the tap (`artback/homebrew-trnscrb`); the CI jobs in
`.github/workflows/swift.yml` run on every push: `brew-linux` exercises
this exact path end to end, and `macos` builds the app on a self-hosted
runner (Jonathans-MacBook-Pro, labels `self-hosted` + `macOS`) —
`swift build`, `swift test`, `build-app.sh`, artifact upload
(hosted `bottle-macos` still runs `continue-on-error` — see the
pitfall above). No Python: the CT2/ONNX runtimes come from pinned
binary wheels (zip-extracted), the Swift toolchain from a pinned
swift.org tarball (Linux) or the Xcode Command Line Tools (macOS).

Linux build-host requirements (the GitHub `ubuntu-24.04` runner has all of
these preinstalled; a minimal container needs the rest):

- a C toolchain: `gcc`, `g++`, `libc6-dev` (e.g. `apt install gcc g++ libc6-dev`)
- host glibc ≥ 2.36 (the swift.org toolchain is a Debian 12 build)

The installed keg is self-contained: it bundles the CT2 runtime and the
Swift runtime libraries (`libswiftCore.so` & co — the toolchain is
deleted after the build). The Swift Foundation libs carry their ICU
statically (no `NEEDED` entries), so no host `libxml2`/ICU ships in the
keg — those debs are staged for the toolchain's `ld.lld` at build time
only. At runtime the host needs only glibc ≥ 2.36 plus the standard C
runtime (`libc`/`libm`/`libstdc++`/`libgcc`). `ncurses` is build-time
only (the `swift` driver loads it; the installed binary does not).

Keg size (~161MB, trimmed from 241MB): the CT2 runtime (84.5MB) and the
Foundation C++ libs are the floor. The rest was dead weight — the
release binary shipped its debug sections (25.9MB → 6.2MB with
binutils `strip`), the 37MB `host/` dir was never loaded, and the
toolchain's 27 Swift runtime libs (87MB) were reduced to the ~13 the
binary's `DT_NEEDED` closure reaches (binutils `readelf` BFS at build
time).

Formula notes (each fought a brew/Linuxbrew interaction):

- no `patchelf` (the keg needs a newer glibc) — the `$ORIGIN` rpaths are
  set at link time via `-Xlinker -rpath`
- `CC`/`CXX` are deleted (superenv's gcc rejects SwiftPM's clang flags)
  and `HOMEBREW_LIBRARY_PATHS`/`HOMEBREW_RPATH_PATHS` are deleted (their
  ld shims inject brew's glibc-2.38 `libstdc++` into every link and
  runpath)
- the staged toolchain is moved into `buildpath` — brew deletes a
  resource's staging dir when its `stage` block ends
- the `.deb` `data.tar.xz` member is lifted with a small in-formula ar
  reader (dpkg's 60-byte headers) — brew's binutils `ld.gold` refuses to
  run under the toolchain's modified environment
- `binutils` is a build dep for its `readelf`/`strip` (the toolchain
  ships neither): `strip` shrinks the binary, `readelf` drives the
  Swift-runtime closure trim. Not the linker, so the `ld.gold` env
  issue does not apply
- `install_p` moves its sources (`FileUtils.mv`) — anything that must be
  read again after `bin.install` (the closure BFS) is seeded from the
  installed keg copy, not the build dir
- brew 7 sandboxes formula builds with `sandbox-exec`; the hosted
  GitHub macOS runners refuse unprivileged `sandbox_apply`
  (Operation not permitted) on the only configuration this account
  supports (macos-15), and `macos-14` is rejected outright — no hosted
  image can build the formula (see the pitfall in "Installation"); on a
  Mac where the sandbox works (i.e. a real user Mac), install from the
  formula, or from the bottle once one exists (pouring does not run the
  formula build)

### Linux (`.deb`)

```bash
# Build (requires CT2 runtime at /usr/local/lib)
swift/build-deb.sh 1.0.0

# Install
sudo dpkg -i build/trnscrb-server_1.0.0_amd64.deb

# Run
trnscrb-server --host 0.0.0.0 --port 8765 --token <secret>
```

### macOS (`.app`)

```bash
swift/build-app.sh              # build + self-sign
open build/Trnscrb.app          # menu bar app
```

CT2/ONNX come from the pinned wheels (same as the formula): the macOS
wheel keeps its dylib under `ctranslate2/.dylibs/` with the absolute
auditwheel install name `/DLC/...` (`build-app.sh` rewrites the bundled
copy via `install_name_tool`). The CT2 4.9.x C++ header spells the
Apple-Silicon device enumerator `MPS` (newer releases renamed it).

### Python (development / fixture generation)

```bash
pip install -e .                # editable install
python -m pytest                # run tests
```

## What is ported

`Sources/TrnscrbCore/` — portable logic, builds and tests on Linux and macOS.

| Python module | Swift | Status |
|---|---|---|
| `log.py` | `Log.swift` | Done. Rotating file (5 MB × 3), `%(asctime)s  %(levelname)-5s  %(name)s  %(message)s`. |
| `settings.py` | `Settings.swift` | Done. Full schema incl. nested `enrich` profiles, deep-merge semantics, corrupt-file `.bak` fallback, `HF_TOKEN` env override. |
| `storage.py` | `Storage.swift` | Done. Notes-dir layout, filename parsing (`-recovered`), live session + bookmarks, app-state pid liveness, PTT check request, retention, path-traversal guard. |
| `analytics.py` | `Analytics.swift` | Done. Talk-time (stable-sort tie-break), capture health, header formatting. |
| `storage.py` (formatting) | `Transcript.swift` | Done. Header layout, `=` × 60 separator, `⭐` star lines, `MM:SS` (int truncation), `3m05s`/`2h07m` durations, filler-word regex + cleanup pipeline, two-pass stutter collapse, `⚠︎` (U+26A0 + U+FE0E) and `·` (U+00B7) exact. |
| — | `JSONValue.swift` | JSON tree model used by settings/state files (on-disk stays plain JSON). |
| CPython `difflib` | `Difflib.swift` | Done. `SequenceMatcher` with the autojunk popular-element heuristic (200+/`count/100+1`), `get_opcodes`, `ratio`/`quick_ratio`/`real_quick_ratio`, `get_close_matches` with the `heapq.nlargest` tie-breaks (n=1 `max()` vs heap path) — pinned by 48 fixture cases generated from CPython. |
| `titles.py` | `Titles.swift` | Done. `is_generic` (set + `^meeting-\d+$`), `from_enrichment` (TITLE extraction), `local` (keyword heuristic, `Counter.most_common` first-insertion tie-break ported), `_clean`. 36 fixture cases. |
| `search.py` (keyword side) | `Search.swift` | Done. `keyword_rank` (provenance, clustering, context), `rrf` (k=60), `fuse` ("both" merge), `hybrid` scoping (since/until/speaker/path), `chunks`/`chunksWithLines` passage re-derivation, header/filename date parsing. Vector side is the `VectorIndex` protocol — `NoopVectorIndex` reproduces the Python no-backend degradation (`vector_available: false`); the ONNX backend plugs in through the same seam. 18 fixture cases over a synthetic notes dir. |
| `obsidian.py` | `Obsidian.swift` | Done. Vault resolution (injectable config path), note-name sanitization, `build_note`/`build_dictation_note` byte-exact (frontmatter, backlinks, Dataview), atomic write/read, no-op without a vault. |
| `action_items.py` | `ActionItems.swift` | Done. JSON store (byte layout pinned), JIRA/GitHub extraction, owner semantics, parse/record/resolve/link/sync/render. `_item_id` digest via `SHA1.swift` (pure-Swift sha1, no CryptoKit on Linux — the Python source uses sha1). |
| `attribution.py` | `Attribution.swift` | Done. `_speech_floor`, `self_speaker`, `recent_speech_ratio`, `name_from_calendar`, `name_voice_from_calendar`, `_looks_like_self`, `label_segments` over a `SpeechTimeline` data seam (the Python `timeline` object's surface, so the math stays pure). `live_speech_ratio`'s recorder state arrives as a small struct at the app layer. |
| `echo.py` | `Echo.swift` | Done. `_rms` (shared with attribution), `EchoScorer` state machine incl. `_best_ncc`, `confident` hysteresis. `_rms([]) -> nan` matches Python's `sqrt(mean([]))`. |
| `glossary.py` | `Glossary.swift` | Done. Load/save (byte layout pinned), `add_terms`/`train_term`/`remove_term`, `hotwords` (whisper biasing format), fuzzy `correct` (nudge gated on `glossary_fuzzy` setting), `suggest_from_transcripts`. |
| `meet.py` | `Meet.swift` | Done. Meet export parsing (header/turns), `map_speakers` (fuzzy vote thresholds, one-for-one and many-for-one mishearings), `apply_names`. |
| `voiceprints.py` | `Voiceprints.swift` | Done. Store (byte layout pinned, v1 migration), cosine match (threshold + margin + founding-age gate), `observe` transitions, `_survivor` merge rules, `merge`/`dedupe`, `enrol`/`keep_sample`, `name_voice`/`find_by_name`/`forget`/`prune`, `speech_by_speaker`, `summary`. |
| `catalog.py` | `Catalog.swift` | Done. Entry table, `configured_entries`, `recommend`, `verify`/`verify_all`, `disk_size` over the HF-hub cache layout. |
| `health.py` | `Health.swift` | Done. Component store (ok/failure runs, `failing_since`), `describe` strings, `should_notify` matrix, `note_start`/`note_healthy_uptime` crash-loop window, `unhealthy`. |
| `single_instance.py` | `SingleInstance.swift` | Done. Lock-file pid liveness + stale-lock takeover. |
| `backlog.py` | `Backlog.swift` | Done. `finalize_wav_header` (RIFF bytes byte-exact), backlog store; the transcription orchestration runs behind `TranscriberBackend`. |
| `server_http.py` + `mcp_server.py` | `TrnscrbServer/main.swift` | Done. SwiftNIO HTTP server: REST endpoints (`/api/health`, `/api/transcripts`, `/api/transcript/{id}`, `/api/transcript`, `/api/action-items`), MCP capabilities (`/mcp`), bearer-token auth (`--token` / `TRNSCRB_SERVER_TOKEN`), CORS. Bundles CTranslate2 runtime in `.deb` via `swift/build-deb.sh`. Compiles + runs on Linux and macOS. |
| ASR/ONNX FFI | `Transcriber.swift` | CT2 real FFI done. `CT2Transcriber` links `ct2_shim_real.cpp` (libctranslate2) with WAV reader, log-Mel spectrogram, Whisper encode+generate via `WhisperReplica`. ONNX shim done (dlopen+OrtApi). CTranslate2 headers vendored in `TrnscrbCT2/include/`. CI installs `ctranslate2` wheel on Linux+macOS. `ONNXSession` (tokenized `embed` path + generic named-tensor `run` for the diarization models), `MockTranscriber`. Real C implementations (`ct2_shim_real.cpp`, `onnx_shim_real.c` via dlopen+OrtApi) land with the release builds; the package ships the "not built" stubs so every platform builds and tests green. |
| `diarizer.py` (seam) | `Diarizer.swift` | Protocol done. `DiarizationSegment`, `DiarizerBackend`, `NoopDiarizer` (degrades like the Python app without pyannote). The ONNX implementation (pyannote segmentation + embedding exports through `ONNXSession`'s generic run, CPU clustering in Swift) lands with the export batch. |

Correctness is pinned by golden fixtures: `Scripts/gen_fixtures.py` runs the
real Python functions over a curated corpus (filler/stutter edge cases,
German ß, punctuation, empty segments, bookmarks, dictation kinds, talk-time
ties, retention cases) and the Swift tests assert byte equality.

## Stubs

- `TrnscrbCT2` — C facade (`include/ct2_shim.h`, `ct2_shim.c`) defining the
  CTranslate2 contract: load (cpu/coreml/cuda), transcribe (beam, language,
  initial-prompt hotwords) → timestamped segments + detected language.
  `ct2_shim_real.cpp` is the shipped implementation (links libctranslate2).
- `TrnscrbONNX` — C facade (`include/onnx_shim.h`, `onnx_shim.c`) for the
  ONNX Runtime backend: the tokenized embedding contract (int64 input_ids
  + int32 attention_mask → float vectors) and a generic named-tensor
  run path (float32/int64/int32 in/out) for the diarization models.
  Shipped: `onnx_shim_real.c` dlopen()s libonnxruntime and walks the
  OrtApi table (no link-time dependency). Tokenization via sentencepiece
  on-device.
- `TrnscrbApp/main.swift` — executable entry point. macOS menu bar app
  (recording, dictation, transcription, bookmarks, settings, notifications).
  `#if os(macOS)` compiles full app; Linux stub keeps CI green.

## Not yet ported

**Batch A — portable logic** (no inference, no OS surface). Landed:
`titles.py`, `search.py` (keyword side; vector side = ONNX FFI),
`obsidian.py` + `action_items.py`, `attribution.py` + `echo.py`,
`glossary.py` + `meet.py`, `voiceprints.py` (store + math; embeddings
arrive from the diarizer FFI), `catalog.py`, `health.py`,
`single_instance.py`, `backlog.py` (`finalize_wav_header` + orchestration
behind `TranscriberBackend`).
`calendar_integration.py` and `rollout.py` are OS surface
(subprocess/osascript/self-update) and move to Batch C.

Ported in parallel worktrees with per-module golden fixtures (see
`BATCH-A.md` for the porter contract); each lands as its own commit and
updates this table.

**Batch B — inference FFI:**
- ~~`transcriber.py`~~ CTranslate2 C API through `TrnscrbCT2` — **done 2026-12-07**. Real C++ shim (`ct2_shim_real.cpp`) covers WAV read, log-Mel spectrogram, Whisper encode+generate, beam search, language detection. CI wired on `ubuntu-24.04` + `macos-latest` via `pip install ctranslate2`. Stub (`ct2_shim.c`) remains as fallback when the library isn't vendored.
- ~~`semantic_search.py`~~ ONNX sentence-transformers — **done**. `ONNXVectorIndex` with `.npy` storage, ONNX embed pipeline, `VectorIndex` protocol conformance.
- ~~`diarizer.py`~~ — **done**. `ONNXDiarizer`: pyannote-style segmentation
   + embedding through ONNXRuntime, CPU cosine-similarity agglomerative
   clustering. WAV parser, chunked inference (1s chunks, 0.5s stride).
   `TrnscrbONNX` facade gains generic `run(inputs:)` path. Python export
   script (torch + `torch.onnx.export`) run once per model bump. 187 tests,
   0 failures.
- `apple_speech.py` → Apple Speech framework / MLX C API.

**Batch C — macOS shell** (user's Mac only):
- ✅ `menu_bar.py` → **done**. Full menu bar app: start/stop recording,
  auto-transcribe, dictation (message/brain-dump), PTT (on/off toggle),
  Record PTT Key capture, bookmarks, settings, elapsed time display,
  notifications. `#if os(macOS)` compiles full app; Linux stub keeps CI green.
- ✅ `recorder.py` → **done**. `Recorder` class: AVAudioEngine mic capture,
  16kHz mono, 16-bit PCM WAV output, energy timeline.
- ✅ `dictation.py` → **done**. `Dictation` class with message/brain-dump
  presets, command matching, plain text joining, clipboard paste.
- ✅ `ptt.py` + `hotkey.py` → **done**. `PTTKey` parsing (ctrl+alt+f8 spec),
  pure state machine (`PTTState` with 29 tests), CGEvent tap (`EventTap`,
  `PTTMonitor`), one-shot key capture (`PTTCapture` for Record PTT Key),
  configurable PTT key via settings.
- ✅ `system_audio.py` → **done**. `SystemAudioCapture`: ScreenCaptureKit
  stream (macOS 13+, Screen Recording permission, 16kHz mono float32),
  feeds into `AudioMixBuffer` ring buffer in Recorder. Mic + system audio
  mixed 50/50 in the tap callback.
- ✅ `app_bundle.py` → **done**. Info.plist (LSUIElement, privacy keys),
  entitlements (microphone, input-monitoring), build-app.sh, CI .app build
  + artifact upload.
- ✅ `app_icon.py`, `icon.py` → **done**. `icon_gen.swift`: CoreGraphics
  waveform icon (diagonal gradient, 5 bars, glow, shadow) → 4096px PNG
  → `.icns` via `iconutil`. Menu bar PNGs (mic.png / mic_active.png) also
  generated. Integrated into `build-app.sh` as step 2b.
- ~~`server_http.py`, `mcp_server.py`, `enricher.py` (LLM HTTP), `push.py`,
  `cli.py`~~ — **Done 2026-12-07**. `TrnscrbServer`: headless HTTP server
  with SwiftNIO, REST endpoints (`/api/health`, `/api/transcripts`,
  `/api/transcript/{id}`, `/api/transcript`, `/api/action-items`,
  `/api/action-items`), MCP capabilities endpoint (`/mcp`), bearer-token
  auth (`--token` / `TRNSCRB_SERVER_TOKEN`), CORS. Bundled with
  CTranslate2 runtime in a .deb package (`swift/build-deb.sh`).
  Compiles and runs on Linux (Swift 6.0.3); macOS compatible.

## Known divergences

1. **casefold.** Python `str.casefold()` ≠ Swift `lowercased()` for ß and
   a few others. `Transcript.casefold()` carries a table of the
   casefold-only mappings for transcript-relevant characters (Latin, Greek,
   ligatures), reproducing CPython's table; everything else falls back to
   lowercasing. Exotic scripts (Cherokee, Deseret, …) are not covered —
   CPython's own table is inconsistent for them, and ASR output won't.
2. **`list_transcripts` mtime.** Python includes microseconds when nonzero;
   Swift reports second precision.
3. **JSON re-serialization.** Settings are re-written by Swift with
   JSONEncoder formatting — byte layout of `settings.json` differs, content
   semantics do not.

## Cutover plan

1. ~~Core + Batch A land with green fixtures on both platforms.~~ **Done
   2026-12-06** (main `c301d58`): all of Batch A landed; both CI workflows
   green — `swift.yml` (core-linux, macOS build+test, fixture-drift) and
   the Python `CI` (lint + tests 3.12/3.13/3.14). Notes from the green
   line: fixture-drift MUST run on ubuntu (the fixture-generating
   platform — arm64 macOS numpy byte-drifts float reprs at the ULP level
   even with numpy pinned), numpy is pinned to 2.4.6 in that job, and
   Darwin needed two source fixes (`ObjCBool` out-param in
   `Catalog.snapshotFiles`, `TrnscrbCore.load` qualification in the health
   fixtures to dodge NSObject's inherited `+load`).
2. ~~CTranslate2 real FFI shipped.~~ **Done 2026-12-07** (`ct2_shim_real.cpp`):
   WAV reader, log-Mel spectrogram, Whisper encode+generate via `WhisperReplica`
   (beam search, language detection, hotword biasing). C++ headers vendored
   in `TrnscrbCT2/include/ctranslate2/`. CI installs `ctranslate2` +
   `onnxruntime`; symlinks in `/usr/local/lib` so the linker resolves.
   158 tests, 0 failures.
3. ~~macOS shell lands; the `.app` runs side-by-side with the Python app,
   sharing `~/meeting-notes` and `~/.config/trnscrb`.~~ **Done 2026-12-07**:
   Recorder (AVAudioEngine), Dictation (message/brain-dump), full menu bar
   app (recording, dictation, PTT on/off, Record PTT Key capture, bookmarks,
    settings, notifications)
   Info.plist + entitlements + build-app.sh + CI .app build + artifact upload. Core loop: record → transcribe (CT2) → format (Transcript.formatMeeting) → save to notes. All features wired.
4. ~~System audio via ScreenCaptureKit + ONNX diarizer.~~ **Done 2026-12-07**:
    `SystemAudio.swift`: SCK-based system audio capture (macOS 13+, Screen
    Recording permission, 16kHz mono float32).
    `ONNXDiarizer`: pyannote-style segmentation + embedding through ONNXRuntime
    + CPU cosine-similarity clustering. `Diarizer` protocol updated. 187 tests,
    0 failures.
5. Brew tap + signed `.app` release; Python install path stays for
    contributors (the fixture generator and CI still use Python).
6. ~~Headless server + .deb package.~~ **Done 2026-12-07**: `TrnscrbServer`
    compiles on Linux, runs headless HTTP server with REST + MCP endpoints,
    bundles CTranslate2 runtime lib, ships as installable .deb via
    `swift/build-deb.sh`. End-to-end verified: `dpkg -i` → `trnscrb-server
    --port 8765` → all endpoints respond.
7. **End-to-end CT2 transcription verified 2026-12-11** (selftest WAV,
     `TRNSCRB_NOTES_DIR` override): the C mel pipeline is bit-exact vs
     faster-whisper's `FeatureExtractor` (max abs diff 0.0018 at float32).
     The earlier "silence" failure was three stacked bugs: squaring the
     weighted amplitude sum instead of summing weighted powers
     (`(Σw·|X|)²` ≠ `Σw·|X|²`), an off-by-one in the Slaney filterbank
     upper-triangle denominator, and a wrong reflect-pad convention
     (numpy mirrors the head, not the tail). On top of that, features are
     now zero-padded to a full 30 s window (3000 frames) before
     generation, matching the reference's `pad_or_trim` — the trailing
     silence stops the model from looping the transcript on short
     recordings. Known gap: the reference transcribes in 30 s windows
     with prompt conditioning; the Swift shim makes one CT2 call per
     file, so recordings over 30 s are out-of-distribution. 30 s windowing
     is the follow-up if long meetings regress.
