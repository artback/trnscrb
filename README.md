# trnscrb

Local meeting transcription for macOS — a menu-bar app and a CLI, written in
Swift. Everything runs on-device: audio capture, Whisper transcription,
speaker diarisation, semantic search, and optional LLM enrichment through a
local or remote provider.

There is no Python dependency.

## Install

```sh
brew tap artback/trnscrb
brew install trnscrb
cp -R "$(brew --prefix)/opt/trnscrb/Trnscrb.app" /Applications/
open /Applications/Trnscrb.app      # or: trnscrb start
```

First launch asks for four permissions — grant them once:

| Permission | Needed for |
|---|---|
| Microphone | recording and dictation |
| Screen Recording | the other participants' audio |
| Input Monitoring | the push-to-talk key |
| Accessibility | typing dictation at the cursor |

## Use

```sh
trnscrb start                 # menu-bar app
trnscrb list                  # saved transcripts
trnscrb search "kubernetes"   # keyword search
trnscrb search -s "vault recovery"   # semantic search
trnscrb show <id>             # print one transcript
trnscrb transcribe file.wav   # transcribe an audio file
trnscrb dictation record      # record a note from the mic
trnscrb ptt check             # verify the push-to-talk combo
trnscrb models                # model catalog and recommendation
trnscrb voices                # learned speaker identities
trnscrb enrich <id>           # LLM summary + action items
trnscrb weekly / annual       # rollups over saved transcripts
trnscrb serve                 # HTTP server (sync between machines)
trnscrb server                # stdio MCP server
trnscrb help                  # everything else
```

Push-to-talk is configured with a combo and drives a dictation that pastes at
the cursor:

```sh
trnscrb config set dictation_ptt_key ctrl+shift+k
```

## Google Meet (browser)

Record the Meet call in a browser tab without joining it — nothing you do in
the browser is visible to other participants; Trnscrb captures your *system
audio* locally.

```sh
trnscrb browser install      # register the native host with every supported
                             # browser (Chrome, Edge, Brave, Opera, Firefox)
trnscrb browser test         # self-check the host speaks the frame protocol
trnscrb browser meet         # print the loopback Meet-control URL (Safari)
trnscrb browser uninstall    # remove the host registration
```

`browser install` writes one native-host manifest into each browser's own
`NativeMessagingHosts` dir and copies the extension to a stable location
(`~/.local/share/trnscrb/browser-extension`). The extension id is
**deterministic** — it is derived from the `key` pinned in
`browser/extension/manifest.json`, so the same id is registered everywhere
without pasting anything.

- **Chromium browsers** (Chrome, Edge, Brave, Opera): load unpacked from
  `chrome://extensions` / `edge://extensions` / `brave://extensions`
  (Developer mode → *Load unpacked* → pick the stable copy).
- **Firefox**: `about:debugging` → *This Firefox* → *Load Temporary Add-on…*
  → pick `browser/extension/manifest.json` (the add-on id is pinned in the
  manifest's `browser_specific_settings.gecko.id`; temporary add-ons do not
  survive a restart — for a permanent install, sign it or use a
  distribution build).
- **Safari** (and any browser without native messaging): open the loopback
  control page — `trnscrb browser meet` prints `http://127.0.0.1:8765/meet`.
  Start `trnscrb serve` first; the page starts/stops a recording over
  127.0.0.1 using the same token-auth the sync server already uses.

Open a Meet tab, click the Trnscrb toolbar icon to start/stop. Transcripts
land in the usual store tagged `Source: browser`. First run needs the Screen
Recording permission for the `trnscrb-browser-host` binary, not the app.

## Settings

```sh
trnscrb config list
trnscrb config set model_size small            # meetings
trnscrb config set dictation_model_size tiny   # dictation (interactive)
```

Semantic search needs the on-device embedding model, generated once:

```sh
python swift/Scripts/export_search_embed.py    # writes ~/.config/trnscrb/models/
```

## Repository layout

| Path | What |
|---|---|
| `swift/Sources/TrnscrbApp` | menu-bar app (HUD, PTT, recorder) |
| `swift/Sources/TrnscrbCli` | the `trnscrb` CLI and the stdio MCP server |
| `swift/Sources/TrnscrbServer` | HTTP server for `trnscrb serve` |
| `swift/Sources/TrnscrbDaemon` | Unix-socket daemon (GTK shell backend) |
| `swift/Sources/TrnscrbBrowserHost` | native-messaging host for Meet capture (Chrome/Edge/Brave/Opera/Firefox) |
| `browser/` | Meet extension + Chromium/Firefox host-manifest templates |
| `swift/Sources/TrnscrbCore` | transcription, search, enrichment, storage |
| `deploy/` | Dockerfile and Nomad job for the server |
| `docs/` | project page and the client/server spec |

## Development

```sh
cd swift
swift build -c release --product trnscrb
swift build -c release --product trnscrb-server
swift build -c release --product trnscrb-browser-host   # Meet host
zsh build-app.sh            # produces swift/build/Trnscrb.app
```

`build-app.sh` signs with a local `Trnscrb Local` identity when one exists
(`zsh swift/Scripts/make-signing-identity.sh` creates it), so macOS keeps the
app's privacy grants across rebuilds.

## License

MIT
