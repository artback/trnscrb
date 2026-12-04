# Port status

Map of `trnscrb/*.py` (21k LOC) to the Swift port, what is done, what is
left, and how the cutover happens.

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

Correctness is pinned by golden fixtures: `Scripts/gen_fixtures.py` runs the
real Python functions over a curated corpus (filler/stutter edge cases,
German ß, punctuation, empty segments, bookmarks, dictation kinds, talk-time
ties, retention cases) and the Swift tests assert byte equality.

## Stubs

- `TrnscrbCT2` — C facade (`include/ct2_shim.h`, `ct2_shim.c`) defining the
  CTranslate2 contract. Compiles standalone; the real `libctranslate2` link
  lands with the transcriber batch.
- `TrnscrbApp/main.swift` — executable entry point. The macOS menu bar,
  PTT tap, AX paste, and ScreenCaptureKit work lands here, `#if os(macOS)`
  and compile-only on the user's Mac.

## Not yet ported

**Batch A — portable logic** (no inference, no OS surface):
`glossary.py`, `titles.py`, `meet.py`, `obsidian.py`, `action_items.py`,
`search.py`, `backlog.py`, `attribution.py`, `calendar_integration.py`,
`catalog.py`, `echo.py`, `health.py`, `rollout.py`, `single_instance.py`,
`voiceprints.py`.

**Batch B — inference FFI:**
- `transcriber.py` → CTranslate2 C API through `TrnscrbCT2` (same engine as
  faster-whisper; no Python needed).
- `semantic_search.py` → ONNX Runtime over the sentence-transformers ONNX
  export.
- `diarizer.py` — the hard Python lock. Options agreed upstream: 3D-Speaker
  C++ (quality tradeoff), ONNX export + onnxruntime, drop, or embedded
  CPython sidecar. Decision pending.
- `apple_speech.py` → Apple Speech framework / MLX C API.

**Batch C — macOS shell** (user's Mac only): `menu_bar.py`, `dictation.py`,
`ptt.py`, `hotkey.py`, `watcher.py`, `recorder.py`, `system_audio.py`,
`sck_helper.py`, `app_bundle.py`, `app_icon.py`, `icon.py`, `server_http.py`,
`mcp_server.py`, `enricher.py` (LLM HTTP), `push.py`, `cli.py`.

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

1. Core + Batch A land with green fixtures on both platforms.
2. FFI batch lands; transcriber parity is verified against the Python app on
   the same recordings (same model, same segments in, byte-identical
   transcripts out).
3. macOS shell lands; the `.app` runs side-by-side with the Python app,
   sharing `~/meeting-notes` and `~/.config/trnscrb`.
4. Brew tap + signed `.app` release; Python install path stays for
   contributors (the fixture generator and CI still use Python).