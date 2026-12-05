# Swift port — module porter brief

You are porting one or more Python modules from `trnscrb/*.py` into the Swift
package in `swift/`. The Swift package is a **byte-compatible port**: the
Swift app must produce the same transcript files, notes, search results, and
store files as the Python app, because the two run side by side sharing
`~/meeting-notes` and `~/.config/trnscrb` during the cutover.

Read this whole file before writing code.

## Toolchain

- Swift 6.0.3, Linux x86_64, at `~/swift/`. In every shell:
  `export PATH="$HOME/swift/usr/bin:$PATH"`
- System deps (libc6-dev, libncurses6, libxml2, libgcc-12-dev) are installed.
- Swift 5 language mode (Package.swift tools 5.10). **No `Regex` literals or
  the `Regex` API** — use `NSRegularExpression` (or `range(of:options:)` with
  `.regularExpression` where the pattern is a plain literal). Python `re`
  patterns must be re-verified: NSRegularExpression is POSIX-flavoured;
  character classes and `\b` behave the same for the ASCII/Unicode text we
  handle, but lookarounds/lookaheads and re-flags must be mapped deliberately.
- Linux `String.write(to:)` / `Data.write(to:)` need `atomically: true`
  where the core already uses it — check `Storage.swift` for the convention.

## Source of truth

CPython 3.11 behaviour. Every ported function must match it, byte-for-byte
for user-visible output (file contents, note text, rendered lists, JSON
store contents) and value-for-value for internal results (scores, ratios,
parsed structures). Where the Python code uses the stdlib (`re`, `json`,
`difflib`, `hashlib`, `datetime`, `pathlib`), the Swift equivalent must
reproduce its semantics:

- `difflib` → `TrnscrbCore.Difflib` (already ported and fixture-verified —
  `SequenceMatcher` with autojunk, `getOpcodes`, `ratio`/`quickRatio`/
  `realQuickRatio`, `getCloseMatches`, `closeMatches`, `nlargest`).
- `hashlib.md5/sha1/sha256` → **no stdlib equivalent on Linux** (CryptoKit
  is Apple-only). If the module needs a byte-exact digest, implement it in
  Swift (a compact pure-Swift implementation is acceptable; keep it
  private to your module file) and pin it with a fixture (known
  vector + at least one real input from your corpus).
- Python `Counter.most_common` ties break by **first insertion**; Python
  `sorted(..., reverse=True)` is **stable** (input order kept on ties);
  Python `max()` returns the **first** maximal element. Port these
  tie-breaks, they show up in fixtures.
- `datetime.now().astimezone()` is local time. Fixtures must be
  deterministic: wherever the Python module reads "now", the generator may
  monkeypatch the module's date helper (the generator is Python, so
  `module._today = lambda: ...` is fine) — never pin wall-clock values into
  fixtures.

## Core APIs already available (read the files for exact signatures)

- `Sources/TrnscrbCore/Settings.swift` — `Settings.load(fileURL:)`,
  `Settings.defaults`, `Settings.put`, `JSONValue.merge` (CPython
  `_deep_merge` semantics), `readHFToken`.
- `Sources/TrnscrbCore/Storage.swift` — `StoragePaths` (`.standard` and
  custom), notes-dir layout, `listTranscripts`, `transcriptPath`,
  `meetingFromFilename`, `sanitizeName`, live-session/app-state helpers,
  retention, path-traversal guard, `ISO8601LocalFormatter`.
- `Sources/TrnscrbCore/Transcript.swift` — `Transcript.casefold()`
  (CPython 3.11 casefold table — **do not** use `lowercased()` for
  case-insensitive logic), `mmss`, `cleanFillerWords`, `collapseRepeats`,
  `readableText`, `Transcript.format`, `Transcript.separator` (`=` × 60).
- `Sources/TrnscrbCore/Analytics.swift` — `talkTime`, `captureHealth`,
  `duration`, `formatTalkTime`, `formatCaptureHealth`.
- `Sources/TrnscrbCore/JSONValue.swift` — JSON tree + `merge`.
- `Sources/TrnscrbCore/Log.swift` — logger matching the Python log format.
- `Sources/TrnscrbCore/Difflib.swift` — see above.

**Do not edit core files or `Package.swift`** — other porters are working in
parallel worktrees on the same files. If you need a core API that is
missing, add a private helper in your own module file and list the gap in
your final report.

## Fixture contract (mandatory)

1. **Generator** — new standalone file `swift/Scripts/fixtures/gen_<name>_fixtures.py`
   (the `gen_` prefix keeps it from shadowing stdlib names; the script's own
   directory is `sys.path[0]`).
   - Python 3.11, stdlib + `trnscrb` only.
   - **Before** importing `trnscrb`: point `os.environ["HOME"]` at a fresh
     tempdir (modules read `~/.config/trnscrb` and `~/meeting-notes` at
     import time) and set `TRNSCRB_LOG_DIR` to a tempdir.
   - Run the real Python functions over a curated corpus (empty inputs,
     Unicode incl. `ß`/`é`, long text, ties, malformed input) and write
     `json.dumps(payload, ensure_ascii=False, indent=2) + "\n"` files to
     `swift/Tests/TrnscrbCoreTests/Fixtures/<module>_<name>.json`.
     `OUT = Path(__file__).resolve().parents[2] / "Tests" / "TrnscrbCoreTests" / "Fixtures"`
   - The corpus must be curated, not random-only: every edge branch the
     Python code has (if/else on empty, missing keys, fallbacks) needs at
     least one case.
   - Ruff rules (CI lints these): line length 100, double quotes,
     E/F/W/I selected, isort order. Ruff is not installed here — follow by
     hand.
2. **Tests** — new `swift/Tests/TrnscrbCoreTests/<Module>FixtureTests.swift`
   with its own `XCTestCase` class. Load fixtures exactly like
   `DifflibFixtureTests.swift` does (`Bundle.module.url(forResource:withExtension:"json",
   subdirectory: "Fixtures")`, `XCTSkip` when missing). New fixture files are
   picked up by SwiftPM automatically — no manifest changes.
3. **Run**: `python3 swift/Scripts/fixtures/gen_<name>_fixtures.py` then
   `swift test` (from `swift/`). Everything must pass — the pre-existing
   29 tests included.

## File set (commit only these, per module cluster)

- `swift/Sources/TrnscrbCore/<Module>.swift` (+ small private helpers, same
  file or `<Module>Support.swift` — keep it in your cluster's files)
- `swift/Tests/TrnscrbCoreTests/<Module>FixtureTests.swift`
- `swift/Scripts/fixtures/gen_<name>_fixtures.py`
- `swift/Tests/TrnscrbCoreTests/Fixtures/<module>_*.json`

Commit with a conventional-commit message (`feat(swift): port <module> — ...`).
**Never push.** Never edit files outside your file set (including
`gen_fixtures.py`, CI workflows, `PORT.md`, `README.md` — the coordinator
consolidates those after the merge).

## Definition of done

- `swift test` green in your worktree (29 pre-existing + your new tests).
- Fixtures regenerated and committed with the code.
- Final message: what was ported, fixture count, any known divergences
  (be precise and honest — a documented divergence beats a silent one),
  and any core-API gaps you hit.