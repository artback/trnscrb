#!/usr/bin/env swift
/// trnscrb CLI — full Python CLI parity in Swift.
/// Replaces the Python `trnscrb` subcommands with Swift implementations.

#if os(macOS)
import AppKit
#endif
import Foundation
import TrnscrbCore
import TrnscrbCT2
import TrnscrbONNX
import TrnscrbObjC

let VERSION = "0.9.21"
let TrnscrbCliVersion = VERSION

// MARK: - Helpers

private func err(_ msg: String, exitCode: Int32 = 1) -> Never {
    FileHandle.standardError.write("error: \(msg)\n".data(using: .utf8) ?? Data())
    exit(exitCode)
}

private func printErr(_ msg: String) {
    FileHandle.standardError.write("\(msg)\n".data(using: .utf8) ?? Data())
}

private func humanSize(_ bytes: Int) -> String {
    if bytes < 1000 { return "\(bytes) B" }
    let units = ["KB", "MB", "GB", "TB"]
    var v = Double(bytes)
    for u in units {
        v /= 1000
        if v < 1000 || u == "TB" {
            return v < 10 ? String(format: "%.1f", v) + " " + u : "\(Int(v)) " + u
        }
    }
    return "\(bytes) B"
}

private func confirm(_ prompt: String) -> Bool {
    print(prompt, terminator: " ")
    if let input = readLine() {
        return input.lowercased().hasPrefix("y")
    }
    return false
}

private func which(_ name: String) -> Bool {
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/which")
    task.arguments = [name]
    let pipe = Pipe()
    task.standardOutput = pipe
    task.standardError = Pipe()
    do {
        try task.run()
        task.waitUntilExit()
        let output = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        return !output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    } catch { return false }
}

// MARK: - Routing

private let usage = """
Usage: trnscrb <command> [options]

Core:
  list                  List saved transcripts
  search <query>        Search transcripts (add -s for semantic)
  show <id>             Print a transcript to stdout
  transcribe <file>     Transcribe a WAV/MP3 audio file
  models                Model catalog: state and recommendation
  voices                Voice identity management
  retry                 Transcribe preserved recordings with no transcript

Capture:
  watch                 Headless auto-record watcher (mic activity)
  live                  Tail the live transcript of current recording
  mic-status            Check mic activity and detected meeting app

Enrichment:
  enrich <id>           Run LLM enrichment on a transcript
  weekly [--week W]     Generate weekly summary
  annual [--year Y]     Generate annual summary

System:
  install [--force]     Smart dependency checker / installer
  start                 Launch menu bar app
  status                Health and status overview
  icons                 Generate menu bar icons
  vault-sync [--all]    Sync transcripts to Obsidian vault
  import-meet <file>    Name speakers from Google Meet export
  warm-search           Warm the semantic search model
  sync                  Push transcripts to remote server
  remote <sub>          Remote server operations
  server                Start MCP server (OpenCode)
  serve                 Start network server
  spec                  UI spec: print, write, or parity-check the shell contract
  help                  Show this help
  --version             Show version
"""

func main() {
    // Line-buffer stdout even when piped: prompts ("Hold ⌃⇧K once now…")
    // must be visible while the command waits, not when it exits.
    setvbuf(stdout, nil, _IOLBF, 0)

    let args = Array(CommandLine.arguments.dropFirst())

    if args.isEmpty || args == ["help"] || args == ["--help"] || args == ["-h"] {
        print(usage)
        exit(0)
    }

    if args == ["--version"] {
        print("trnscrb \(VERSION)")
        exit(0)
    }

    let cmd = args[0]
    let rest = Array(args.dropFirst())

    switch cmd {
    case "list":           cmdList()
    case "search":         cmdSearch(rest)
    case "show":           cmdShow(rest)
    case "transcribe":     cmdTranscribe(rest)
    case "models":         cmdModels()
    case "voices":         cmdVoices(rest)
    case "retry":          cmdRetry()
    case "watch":          cmdWatch()
    case "live":           cmdLive()
    case "enrich":         cmdEnrich(rest)
    case "weekly":         cmdWeekly(rest)
    case "annual":         cmdAnnual(rest)
    case "icons":          cmdIcons()
    case "mic-status":     cmdMicStatus()
    case "status":         cmdStatus()
    case "install":        cmdInstall(rest)
    case "start":          cmdStart()
    case "vault-sync":     cmdVaultSync(rest)
    case "import-meet":    cmdImportMeet(rest)
    case "warm-search":    cmdWarmSearch()
    case "sync":           cmdSync(rest)
    case "remote":         cmdRemote(rest)
    case "server":         cmdServer()
    case "serve":          cmdServe(rest)
    case "doctor":         cmdDoctor()
    case "diarize":        cmdDiarize(rest)
    case "devices":        cmdDevices()
    case "dictation":      cmdDictation(rest)
    case "dictate":        cmdDictate(rest)
    case "config":         cmdConfig(rest)
    case "bookmark":       cmdBookmark(rest)
    case "tasks":          cmdTasks(rest)
    case "toggle":         cmdToggle()
    case "glossary":       cmdGlossary(rest)
    case "ptt":            cmdPtt(rest)
    case "spec":           cmdSpec(rest)
    case "browser":        cmdBrowser(rest)
    case "help":           print(usage)
    case "--version":      print("trnscrb \(VERSION)")
    default:
        err("Unknown command '\(cmd)'. Run 'trnscrb help' for usage.")
    }
}

// MARK: - list

private func cmdList() {
    let transcripts = Storage.listTranscripts()
    if transcripts.isEmpty {
        print("No transcripts found in ~/meeting-notes/")
        return
    }
    for t in transcripts {
        let sizeKb = Int(t.size) / 1024 > 0 ? "\(Int(t.size) / 1024) KB" : "<1 KB"
        print("  \(t.id)  (\(t.modified.prefix(16)))  \(sizeKb)")
    }
}

// MARK: - search

private func cmdSearch(_ args: [String]) {
    var semantic = false
    var contextLines = 1
    var query: String?

    var i = 0
    while i < args.count {
        switch args[i] {
        case "-s", "--semantic":
            semantic = true
        case "-n", "--context":
            i += 1
            if i < args.count, let n = Int(args[i]) { contextLines = n }
        case "--":
            i += 1
            // fall through
        default:
            if query == nil { query = args[i] }
        }
        i += 1
    }

    guard let query else { err("search <query>"); return }

    if semantic {
        semanticSearch(query: query)
    } else {
        keywordSearch(query: query, context: contextLines)
    }
}

private func keywordSearch(query: String, context: Int) {
    let transcripts = Storage.listTranscripts()
    let needle = Array(query.lowercased().utf8)
    var totalMatches = 0
    var fileCount = 0

    for t in transcripts {
        // Byte prefilter on the raw file: most transcripts mention nothing
        // like the query, and decoding + lowercasing them was the bulk of
        // the search cost.
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: t.path)),
              dataContainsCaseInsensitive(data, needle) else { continue }
        let text = String(decoding: data, as: UTF8.self)
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
        var hits: [Int] = []
        for (idx, line) in lines.enumerated()
            where utf8ContainsCaseInsensitive(line, needle) {
            hits.append(idx)
        }
        guard !hits.isEmpty else { continue }

        totalMatches += hits.count
        fileCount += 1
        print("\n\033[1;36m\(t.name)\033[0m")

        var shown = Set<Int>()
        for hit in hits {
            let start = max(0, hit - context)
            let end = min(lines.count, hit + context + 1)
            for lineIdx in start..<end {
                guard !shown.contains(lineIdx) else { continue }
                shown.insert(lineIdx)
                let line = lines[lineIdx]
                if lineIdx == hit {
                    let parts = line.components(separatedBy: query)
                    var highlighted = ""
                    for (j, part) in parts.enumerated() {
                        highlighted += part
                        if j < parts.count - 1 {
                            highlighted += "\033[1;33m\(query)\033[0m"
                        }
                    }
                    print("  \(String(format: "%4d", lineIdx + 1))  \(highlighted)")
                } else {
                    print("  \033[2m  \(String(format: "%4d", lineIdx + 1))  \(line)\033[0m")
                }
            }
        }
    }

    if totalMatches > 0 {
        print("\033[1m\n\(totalMatches) match(es) across \(fileCount) transcript(s).\033[0m")
    } else {
        print("No matches for '\(query)'.")
    }
}

private func semanticSearch(query: String) {
    let paths = StoragePaths.standard
    guard let index = ONNXVectorIndex(cacheDirURL: paths.configDir) else {
        print("Semantic search model not loaded. Run 'trnscrb warm-search' first.")
        return
    }

    let results = index.search(query: query, k: 8)
    if results.isEmpty {
        print("No relevant passages for '\(query)'.")
        return
    }

    for r in results {
        let loc = "\(r.transcriptId) @ \(r.timestamp)"
        print("\033[1;36m[\(String(format: "%.2f", r.score))]  \(loc)\033[0m")
        print("  \(r.text)")
    }
}

// MARK: - show

private func cmdShow(_ args: [String]) {
    guard let id = args.first else { err("show <transcript_id>"); return }
    guard let text = Storage.readTranscript(id) else { err("Transcript '\(id)' not found."); return }
    print(text)
}

// MARK: - transcribe

private func cmdTranscribe(_ args: [String]) {
    guard let audioFile = args.first else { err("transcribe <audio_file>"); return }
    let audioURL = URL(fileURLWithPath: audioFile)
    guard FileManager.default.fileExists(atPath: audioURL.path) else { err("File not found: \(audioFile)"); return }

    let meetingName: String
    if let idx = args.firstIndex(where: { $0 == "--name" }), idx + 1 < args.count {
        meetingName = args[idx + 1]
    } else {
        meetingName = audioURL.deletingPathExtension().lastPathComponent
    }

    var beam = 5
    if let idx = args.firstIndex(where: { $0 == "--beam" }), idx + 1 < args.count,
       let value = Int(args[idx + 1]) {
        beam = max(1, min(5, value))
    }

    print("Transcribing \(audioURL.lastPathComponent) …")

    do {
        let transcriber = CT2Transcriber()
        let size = Settings.get("model_size")?.string ?? "small"
        var dir = ModelBootstrap.resolveWhisperModelDir(size: size, StoragePaths.standard)
        if dir == nil {
            try dir = try? ModelBootstrap.downloadWhisperModel(size: size, StoragePaths.standard, token: Settings.readHFToken())
        }
        guard let dir else { err("Whisper model not found (size \(size))"); return }

        try transcriber.load(modelPath: dir.path, device: "cpu")

        let result = try transcriber.transcribe(
            wavPath: audioURL.path, sampleRate: 16000, beamSize: beam,
            language: nil, initialPrompt: nil)

        let glossary = glossaryLoad()
        let segments = result.segments.map { seg in
            TranscriptSegment(
                start: seg.start, end: seg.end, speaker: nil,
                text: glossary.isEmpty ? seg.text : glossaryCorrect(seg.text, entries: glossary))
        }

        let startedAt = Date()
        let text = Transcript.formatMeeting(
            segments: segments, startedAt: startedAt,
            meetingName: meetingName, bookmarks: [])

        let outPath = Storage.transcriptPath(
            meetingName: meetingName, startedAt: startedAt, paths: StoragePaths.standard)
        Storage.saveTranscript(outPath, text, paths: StoragePaths.standard)

        print("  ✓ \(segments.count) segments → \(outPath.lastPathComponent)")
    } catch {
        err("Transcription failed: \(error)")
    }
}

// MARK: - models

private func cmdModels() {
    let facts = machineFacts()
    let rec = recommend(facts: facts)
    let hw = facts.appleSilicon ? "Apple Silicon" : "Intel"

    print()
    print("  Model catalog — \(hw), \(Int(facts.ramGb)) GB RAM")
    print()

    for entry in CATALOG {
        let v = verify(entry)
        let onDisk = v.sizeBytes > 0 ? humanSize(v.sizeBytes) : "—"
        var status: String
        switch v.status {
        case "missing": status = "missing"
        case "ok": status = "verified"
        case "mismatch": status = "CHECKSUM MISMATCH"
        default: status = "downloaded"
        }
        let star = entry.id == rec.entryId ? "  ← recommended" : ""
        let sizeExtra = entry.modelSize != nil ? " (size \(entry.modelSize!))" : ""
        let approxSize = String(format: "%7.2f GB", entry.approxSizeGb)
        print("  \(entry.id)\(sizeExtra) \(entry.backend) \(approxSize) \(onDisk) [\(status)]\(star)")
    }

    print()
    print("  Recommended: \(rec.backend) — \(rec.model)")
    print("  \(rec.reason)")
    print()
}

// MARK: - voices

private func cmdVoices(_ args: [String]) {
    var nameArg: (String, String)? = nil
    var forgetId: String? = nil
    var verbose = false
    var playId: String? = nil
    var interactive = false
    var merge = false
    var prune = false
    var dryRun = false
    var similarity: Double? = nil

    var i = 0
    while i < args.count {
        switch args[i] {
        case "--name":
            i += 1
            if i + 1 < args.count { nameArg = (args[i], args[i + 1]); i += 1 }
        case "--forget":
            i += 1
            if i < args.count { forgetId = args[i] }
        case "--verbose": verbose = true
        case "--play":
            i += 1
            if i < args.count { playId = args[i] }
        case "--label": interactive = true
        case "--merge": merge = true
        case "--prune": prune = true
        case "--dry-run": dryRun = true
        case "--similarity":
            i += 1
            if i < args.count, let s = Double(args[i]) { similarity = s }
        default: break
        }
        i += 1
    }

    if prune {
        let before = Voiceprints.summary().count
        let gone = Voiceprints.prune(dryRun: dryRun)
        if gone.isEmpty {
            print("Nothing to prune — every unnamed voice recurred or is recent.")
            return
        }
        print("  " + gone.joined(separator: ", "))
        let verb = dryRun ? "would leave" : "left"
        print("\nPruning \(gone.count) \(verb) \(before - gone.count) of \(before) voices.")
        return
    }

    if merge {
        let before = Voiceprints.summary().count
        let bar = similarity ?? Voiceprints.duplicateSimilarity
        let merged = Voiceprints.mergeDuplicates(similarity: bar, dryRun: dryRun)
        if merged.isEmpty {
            print("No duplicates — every stored voice is clearly distinct.")
            return
        }
        for (kept, absorbed, score) in merged {
            print("  \(absorbed) → \(kept) (\(String(format: "%.3f", score)))")
        }
        let verb = dryRun ? "would leave" : "left"
        print("\n\(merged.count) merge(s) \(verb) \(before - merged.count) of \(before) voices.")
        return
    }

    if let pid = playId {
        let path = Voiceprints.samplePath(pid)
        if !FileManager.default.fileExists(atPath: path.path) {
            err("No saved clip for \(pid)")
            return
        }
        do {
            let task = Process()
            task.executableURL = URL(fileURLWithPath: "/usr/bin/afplay")
            task.arguments = [path.path]
            try task.run()
            task.waitUntilExit()
        } catch { printErr("Could not play: \(path)") }
        return
    }

    if interactive {
        labelVoicesInteractive()
        return
    }

    if let fid = forgetId {
        if Voiceprints.forget(fid) { print("Forgot \(fid).") }
        else { err("No voice stored as \(fid)"); return }
        return
    }

    if let (vid, name) = nameArg {
        if Voiceprints.nameVoice(vid, name) { print("\(vid) is now \(name).") }
        else { err("No voice stored as \(vid)"); return }
        return
    }

    let rows = Voiceprints.summary()
    if rows.isEmpty {
        print("No voices learned yet — identities accumulate as you record meetings.")
        return
    }

    print("\n  Voices learned across meetings\n")

    for row in rows {
        let id = row["id"] as? String ?? ""
        let name = (row["name"] as? String ?? "").isEmpty ? "unnamed" : (row["name"] as? String ?? "")
        let obs = row["observations"] as? Int ?? 0
        let speech = row["speech_secs"] as? Double ?? 0.0
        let dim = row["dimension"] as? Int ?? 0
        let meetings = row["meetings"] as? [String] ?? []
        let clip = row["clip"] as? Bool ?? false

        let clipStatus = clip ? "" : "  no clip"
        let idCol = id.padding(toLength: 10, withPad: " ", startingAt: 0)
        let nameCol = name.padding(toLength: 20, withPad: " ", startingAt: 0)
        let obsCol = String(repeating: " ", count: max(0, 3 - "\(obs)".count)) + "\(obs)"
        let mins = String(format: "%6.1f", speech / 60)
        print("  \(idCol) \(nameCol) \(obsCol) meeting(s)  \(mins) min  dim \(dim)\(clipStatus)")

        if verbose {
            let seenMeetings = Set(meetings)
            for m in seenMeetings { print("             ↳ \(m)") }
        }
    }
    print()
}

private func labelVoicesInteractive() {
    let rows = Voiceprints.summary()
    let unnamed = rows.filter {
        let name = $0["name"] as? String ?? ""
        let clip = $0["clip"] as? Bool ?? false
        return name.isEmpty && clip
    }

    if unnamed.isEmpty {
        print("Every voice with a clip already has a name.")
        return
    }

    print("\n  \(unnamed.count) voice(s) to identify. Enter to skip, 'r' to replay.\n")
    for row in unnamed {
        let id = row["id"] as? String ?? ""
        let meetings = (row["meetings"] as? [String] ?? []).first ?? "unknown"
        print("  \(id)  \(row["observations"] as? Int ?? 0) meeting(s), \(String(format: "%.1f", (row["speech_secs"] as? Double ?? 0) / 60)) min — \(meetings)")

        while true {
            let path = Voiceprints.samplePath(id)
            if FileManager.default.fileExists(atPath: path.path) {
                do {
                    let task = Process()
                    task.executableURL = URL(fileURLWithPath: "/usr/bin/afplay")
                    task.arguments = [path.path]
                    task.standardOutput = Pipe()
                    task.standardError = Pipe()
                    try task.run()
                    task.waitUntilExit()
                } catch {}
            }
            print("     who is this? (name, 'r' replay, empty skip): ", terminator: "")
            if let input = readLine() {
                if input.lowercased() == "r" { continue }
                let trimmed = input.trimmingCharacters(in: .whitespaces)
                if !trimmed.isEmpty {
                    Voiceprints.nameVoice(id, trimmed)
                    print("     ✓ named \(trimmed)")
                }
                break
            }
            break
        }
    }
}

// MARK: - retry

private func cmdRetry() {
    let pending = Storage.pendingAudio()
    if pending.isEmpty {
        print("Nothing pending — every preserved recording has a transcript.")
        return
    }

    print("\(pending.count) recording(s) waiting to be transcribed.\n")

    for audioFile in pending {
        print("Transcribing \(audioFile.lastPathComponent) …")
        do {
            let transcriber = CT2Transcriber()
            let size = Settings.get("model_size")?.string ?? "small"
            var dir = ModelBootstrap.resolveWhisperModelDir(size: size, StoragePaths.standard)
            if dir == nil {
                try dir = try? ModelBootstrap.downloadWhisperModel(
                    size: size, StoragePaths.standard, token: Settings.readHFToken())
            }
            guard let dir else { printErr("  ✗ Whisper model not found"); continue }

            try transcriber.load(modelPath: dir.path, device: "cpu")

            let result = try transcriber.transcribe(
                wavPath: audioFile.path, sampleRate: 16000, beamSize: 5,
                language: nil, initialPrompt: nil)

            let glossary = glossaryLoad()
            let segments = result.segments.map { seg in
                TranscriptSegment(
                    start: seg.start, end: seg.end, speaker: nil,
                    text: glossary.isEmpty ? seg.text : glossaryCorrect(seg.text, entries: glossary))
            }

            let (stem, startedAt) = Storage.meetingFromFilename(audioFile)
            let text = Transcript.formatMeeting(
                segments: segments, startedAt: startedAt, meetingName: stem, bookmarks: [])
            let outPath = Storage.transcriptPath(
                meetingName: stem, startedAt: startedAt, paths: StoragePaths.standard)
            Storage.saveTranscript(outPath, text, paths: StoragePaths.standard)

            print("  ✓ \(segments.count) segments → \(outPath.lastPathComponent)")
        } catch {
            print("  ✗ \(error)")
        }
    }
}

// MARK: - Signal handler state

private var _cliRunning: Bool = true
private func _sigintHandler(_ sig: Int32) {
    _cliRunning = false
}

private func setupSignalHandler() -> sig_t? {
    _cliRunning = true
    return signal(SIGINT, _sigintHandler)
}

private func restoreSignalHandler(_ old: sig_t?) {
    signal(SIGINT, old)
}

// MARK: - watch

private func cmdWatch() {
    print("Watching for mic activity (press Ctrl-C to stop).\n")

    let oldHandler = setupSignalHandler()
    let paths = StoragePaths.standard
    Storage.ensureNotesDir(paths)

    let transcriber = CT2Transcriber()
    let size = Settings.get("model_size")?.string ?? "small"
    var dir = ModelBootstrap.resolveWhisperModelDir(size: size, paths)
    if dir == nil {
        try? { dir = try ModelBootstrap.downloadWhisperModel(size: size, paths, token: Settings.readHFToken()) }()
    }
    guard let dir else { err("Whisper model not found"); return }

    do { try transcriber.load(modelPath: dir.path, device: "cpu") }
    catch { err("Model load failed: \(error)"); return }

    print("Transcription model loaded: \(dir.lastPathComponent)")

    var recorder: Recorder?
    var startedAt: Date?
    var meetingName = ""

    while _cliRunning {
        if Storage.getLiveSession(paths: paths) != nil {
            print("Already recording live session.")
            sleep(5)
            continue
        }

        if recorder == nil {
            do {
                let rec = Recorder()
                try rec.start()
                recorder = rec
                startedAt = Date()
                let ts = ISO8601LocalFormatter.string(from: Date())
                meetingName = "meeting-\(ts)"
                if let outPath = rec.outputPath {
                    Storage.setLiveSession(
                        path: outPath, meetingName: meetingName,
                        startedAt: startedAt, paths: paths)
                    print("  🔴 Recording: \(meetingName)")
                }
            } catch {
                print("Failed to start recording: \(error)")
                sleep(2)
            }
        }

        if let rec = recorder, let startTime = startedAt {
            let elapsed = Date().timeIntervalSince(startTime)
            let timeline = rec.energyTimeline
            let peak = timeline.map { Double($0.energy) }.max() ?? 0

            if !timeline.isEmpty && peak > 0.01 {
                sleep(3)
            } else if elapsed > 30 {
                if let wavPath = rec.stop() {
                    print("  u{23F9}  Recording ended — transcribing…")
                    transcribeAndSave(wavPath, meetingName: meetingName,
                                      startedAt: startTime, transcriber: transcriber, paths: paths)
                    recorder = nil
                    startedAt = nil
                    Storage.clearLiveSession(paths: paths)
                }
            }
        }
    }

    restoreSignalHandler(oldHandler)
    if let rec = recorder, let wav = rec.stop() {
        transcribeAndSave(wav, meetingName: meetingName,
                          startedAt: startedAt ?? Date(), transcriber: transcriber, paths: paths)
    }
}

private func transcribeAndSave(_ wavPath: URL, meetingName: String, startedAt: Date,
                               transcriber: CT2Transcriber, paths: StoragePaths) {
    do {
        let result = try transcriber.transcribe(
            wavPath: wavPath.path, sampleRate: 16000, beamSize: 5,
            language: nil, initialPrompt: nil)

        let glossary = glossaryLoad()
        let segments = result.segments.map { seg in
            TranscriptSegment(
                start: seg.start, end: seg.end, speaker: nil,
                text: glossary.isEmpty ? seg.text : glossaryCorrect(seg.text, entries: glossary))
        }

        let text = Transcript.formatMeeting(
            segments: segments, startedAt: startedAt, meetingName: meetingName, bookmarks: [])

        let outPath = Storage.transcriptPath(meetingName: meetingName, startedAt: startedAt, paths: paths)
        Storage.saveTranscript(outPath, text, paths: paths)

        try? FileManager.default.removeItem(at: wavPath)
        print("  \u{2713} Saved: \(outPath.lastPathComponent)")
    } catch {
        print("  \u{2717} Transcription failed: \(error)")
        print("  \u{26A0} Audio preserved for retry")
    }
}

// MARK: - live

private func cmdLive() {
    let paths = StoragePaths.standard
    print("Watching for live transcript in ~/meeting-notes/…")
    print("Press Ctrl-C to stop.\n")

    var lastContent = ""
    var lastFile: URL?
    var wasActive = false

    while true {
        if let session = Storage.getLiveSession(paths: paths) {
            let active = session
            if wasActive {
                print("\n\033[2mRecording ended.\033[0m")
                wasActive = false
                lastFile = nil
                lastContent = ""
            }
            wasActive = true

            do {
                let content = try String(contentsOf: active, encoding: .utf8)
                if active != lastFile {
                    lastFile = active
                    lastContent = ""
                    print("\n\033[1;36m── \(active.lastPathComponent) ──\033[0m")
                }
                if content != lastContent {
                    let newPart = String(content.suffix(content.count - lastContent.count))
                    if !newPart.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                        print(newPart, terminator: "")
                    }
                    lastContent = content
                }
            } catch {}
        } else {
            if wasActive {
                print("\n\033[2mRecording ended.\033[0m")
                wasActive = false
                lastFile = nil
                lastContent = ""
            }
            print("\033[2mNo active recording.\033[0m")
        }
        sleep(3)
    }
}

// MARK: - enrich

private func cmdEnrich(_ args: [String]) {
    guard let id = args.first else { err("enrich <transcript_id>"); return }
    guard let text = Storage.readTranscript(id) else { err("Transcript '\(id)' not found."); return }

    let config = Enricher.activeConfig()
    let modelName = config.model.isEmpty ? "<not selected>" : config.model
    print("Running enrichment with \(config.label) (\(modelName))…")

    let openItems = ActionItems.openItems(ActionItemsContext.standard(paths: .standard))
        .compactMap { $0["text"] }

    let ctx = ActionItemsContext.standard(paths: .standard)
    let snapshot = ActionItems.openItems(ctx)

    do {
        let result = try Enricher.enrichTranscript(text, openItems: openItems.isEmpty ? nil : openItems)
        let path = StoragePaths.standard.notesDir.appendingPathComponent("\(id).txt")
        let combined = result.enrichedTranscript + "\n\n"
            + String(repeating: "=", count: 60) + "\n\n" + result.enrichment
        Storage.saveTranscript(path, combined, paths: .standard)

        // The enrichment says which earlier items this meeting closed and
        // what it committed to — update the tracker from it.
        _ = ActionItems.recordMeeting(
            enrichment: result.enrichment, openSnapshot: snapshot,
            meetingId: id, meetingTitle: id, noteName: nil,
            when: ISO8601DateFormatter().string(from: Date()), ctx: ctx)

        print(result.enrichment)
        print("\nTranscript updated at \(path.path)")
    } catch {
        err("Enrichment failed: \(error)")
    }
}

// MARK: - weekly

private func cmdWeekly(_ args: [String]) {
    var week: String?
    var save = true

    var i = 0
    while i < args.count {
        switch args[i] {
        case "--week":
            i += 1
            if i < args.count { week = args[i] }
        case "--save": save = true
        case "--no-save": save = false
        default: break
        }
        i += 1
    }

    let today = Date()
    let calendar = Calendar.current

    let isoWeek: String
    let weekStart: String
    let weekEnd: String

    if let weekArg = week {
        let parts = weekArg.split(separator: "-W")
        if parts.count == 2, let year = Int(parts[0]), let weekNum = Int(parts[1]) {
            isoWeek = weekArg
            let monday = calendar.date(
                from: DateComponents(weekday: 2, weekOfYear: weekNum, yearForWeekOfYear: year))
                ?? today
            let friday = calendar.date(byAdding: .day, value: 4, to: monday) ?? monday
            weekStart = ISO8601LocalFormatter.string(from: monday)
            weekEnd = ISO8601LocalFormatter.string(from: friday)
        } else {
            err("Invalid week format: '\(weekArg)'. Use YYYY-WNN.")
            return
        }
    } else {
        let cw = calendar.component(.weekOfYear, from: today)
        let cy = calendar.component(.yearForWeekOfYear, from: today)
        isoWeek = "\(cy)-W\(String(format: "%02d", cw))"
        let daysSinceMonday = calendar.component(.weekday, from: today) - 2
        let monday = calendar.date(byAdding: .day, value: -daysSinceMonday - 7, to: today) ?? today
        let friday = calendar.date(byAdding: .day, value: 4, to: monday) ?? today
        weekStart = ISO8601LocalFormatter.string(from: monday)
        weekEnd = ISO8601LocalFormatter.string(from: friday)
    }

    print("Collecting transcripts for \(isoWeek) (\(weekStart) to \(weekEnd))…")

    let transcripts = Storage.listTranscripts()
    let datePattern = try! NSRegularExpression(pattern: "^\\d{4}-\\d{2}-\\d{2}", options: [])

    var matched: [(name: String, text: String)] = []
    for t in transcripts {
        guard let match = datePattern.firstMatch(
            in: t.id, options: [],
            range: NSRange(t.id.startIndex..<t.id.endIndex, in: t.id)
        ) else { continue }
        let fileDate = String(t.id[Range(match.range(at: 0), in: t.id)!])
        if fileDate >= weekStart, fileDate <= weekEnd {
            if let text = Storage.readTranscript(t.id),
               !text.trimmingCharacters(in: .whitespaces).isEmpty {
                matched.append((name: t.name, text: text))
            }
        }
    }

    if matched.isEmpty {
        print("No transcripts found for \(isoWeek).")
        return
    }

    print("Found \(matched.count) transcript(s).")
    let config = Enricher.activeConfig()
    print("Summarizing with \(config.label) (\(config.model.isEmpty ? "default" : config.model))…")

    do {
        let summary = try Enricher.weeklySummary(
            transcripts: matched, weekStart: weekStart, weekEnd: weekEnd)
        print()
        print(summary)
        if save {
            let savePath = StoragePaths.standard.notesDir
                .appendingPathComponent("weekly-\(isoWeek).txt")
            Storage.saveTranscript(savePath, summary, paths: .standard)
            print("\nSaved to \(savePath.path)")
        }
    } catch {
        err("Summary generation failed: \(error)")
    }
}

// MARK: - annual

private func cmdAnnual(_ args: [String]) {
    var year: String?
    var save = true

    var i = 0
    while i < args.count {
        switch args[i] {
        case "--year":
            i += 1
            if i < args.count { year = args[i] }
        case "--save": save = true
        case "--no-save": save = false
        default: break
        }
        i += 1
    }

    let targetYear = year ?? String(Calendar.current.component(.year, from: Date()))
    print("Collecting weekly summaries for \(targetYear)…")

    let notesDir = StoragePaths.standard.notesDir
    let weeklyPattern = try! NSRegularExpression(pattern: "^weekly-\\(targetYear)-W", options: [])

    guard let entries = try? FileManager.default.contentsOfDirectory(
        at: notesDir, includingPropertiesForKeys: nil) else { return }

    let files = entries.filter { $0.pathExtension == "txt" }
        .sorted { $0.lastPathComponent > $1.lastPathComponent }
        .filter {
            let str = $0.lastPathComponent
            let s = str.startIndex
            let e = str.endIndex
            return weeklyPattern.firstMatch(in: str, options: [], range: NSRange(s..<e, in: str)) != nil
        }

    if files.isEmpty {
        print("No weekly summaries found for \(targetYear). Run 'trnscrb weekly' first.")
        return
    }

    print("Found \(files.count) weekly summary(ies).")
    let config = Enricher.activeConfig()
    print("Compiling with \(config.label) (\(config.model.isEmpty ? "default" : config.model))…")

    var summaries: [(name: String, text: String)] = []
    for f in files {
        if let text = try? String(contentsOf: f, encoding: .utf8) {
            summaries.append((name: f.deletingPathExtension().lastPathComponent, text: text))
        }
    }

    do {
        let summary = try Enricher.annualSummary(summaries: summaries, year: targetYear)
        print()
        print(summary)
        if save {
            let savePath = StoragePaths.standard.notesDir
                .appendingPathComponent("annual-\(targetYear).txt")
            Storage.saveTranscript(savePath, summary, paths: .standard)
            print("\nSaved to \(savePath.path)")
        }
    } catch {
        err("Summary generation failed: \(error)")
    }
}

// MARK: - icons

private func cmdIcons() {
    #if !os(macOS)
    print("Menu bar icons are a macOS feature.")
    return
    #else
    let iconsDir = StoragePaths.standard.configDir.appendingPathComponent("icons")
    try? FileManager.default.createDirectory(at: iconsDir, withIntermediateDirectories: true)

    let symbols: [(name: String, color: NSColor)] = [
        ("mic", NSColor.systemGray),
        ("mic-fill", NSColor.systemRed),
    ]

    for (name, color) in symbols {
        let size: CGFloat = 22
        let path = iconsDir.appendingPathComponent("\(name).png")
        guard let rep = NSBitmapImageRep(
            bitmapDataPlanes: nil, pixelsWide: Int(size), pixelsHigh: Int(size),
            bitsPerSample: 8, samplesPerPixel: 4, hasAlpha: true,
            isPlanar: false, colorSpaceName: .calibratedRGB,
            bytesPerRow: 0, bitsPerPixel: 0) else { continue }

        NSGraphicsContext.current = NSGraphicsContext(bitmapImageRep: rep)
        color.drawSwatch(in: NSRect(x: 0, y: 0, width: size, height: size))

        if let data = rep.representation(using: .png, properties: [:]) {
            try? data.write(to: path)
        }
    }
    print("Icons generated in \(iconsDir.path)")
    #endif
}

// MARK: - mic-status

private enum MicState {
    case idle
    case inUse(app: String)
    case unavailable(String)
}

/// Resolve a command's path from PATH (nil when absent).
#if !os(macOS)
private func whichPath(_ name: String) -> String? {
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/which")
    task.arguments = [name]
    let pipe = Pipe()
    task.standardOutput = pipe
    task.standardError = Pipe()
    do {
        try task.run()
        task.waitUntilExit()
        let out = String(
            data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        let path = out.trimmingCharacters(in: .whitespacesAndNewlines)
        return path.isEmpty ? nil : path
    } catch { return nil }
}
#endif

/// Poll the platform audio stack for an active capture stream.
/// macOS: any process holding the Coremedia IOKit device.
/// Linux: PipeWire — open capture streams appear under Audio "Streams:"
/// in `wpctl status`, each with an active input link (`< Source ...`).
private func micActivity() -> MicState {
    #if os(macOS)
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/sbin/lsof")
    task.arguments = ["-c", "Coremedia", "-n", "+c", "0"]
    let pipe = Pipe()
    task.standardOutput = pipe
    task.standardError = Pipe()
    var active = false
    do {
        try task.run()
        task.waitUntilExit()
        let output = String(
            data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        active = !output.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    } catch { return .unavailable("lsof failed") }
    return active ? .inUse(app: "Coremedia") : .idle
    #else
    guard let wpctl = whichPath("wpctl") else {
        return .unavailable("wpctl not found (install the pipewire package)")
    }
    let task = Process()
    task.executableURL = URL(fileURLWithPath: wpctl)
    task.arguments = ["status"]
    let pipe = Pipe()
    task.standardOutput = pipe
    task.standardError = Pipe()
    do {
        try task.run()
    } catch { return .unavailable("wpctl failed to run") }
    task.waitUntilExit()
    let out = String(
        data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""

    var apps: [String] = []
    var current: String?
    var inAudio = false
    var inStreams = false

    for raw in out.split(separator: "\n", omittingEmptySubsequences: false) {
        let line = String(raw)
        let indent = line.prefix { $0 == " " }.count
        if indent == 0 {
            inAudio = line.hasPrefix("Audio")
            inStreams = false
            continue
        }
        guard inAudio else { continue }
        if line.contains("Streams:") { inStreams = true; continue }
        guard inStreams else { continue }
        let body = line.trimmingCharacters(in: .whitespaces)
        guard let dot = body.firstIndex(of: "."),
              body[body.startIndex..<dot].allSatisfy(\.isNumber)
        else { continue }
        let rest = body[body.index(after: dot)...].trimmingCharacters(in: .whitespaces)
        if indent < 10 {
            // Stream entry line, e.g. "109. pw-record"
            current = rest
        } else if rest.contains("<"), rest.contains("[active]"),
                  let app = current, !apps.contains(app) {
            // Active input link under the current stream
            apps.append(app)
        }
    }
    return apps.isEmpty ? .idle : .inUse(app: apps.joined(separator: ", "))
    #endif
}

private func cmdMicStatus() {
    func mark(for state: MicState) -> String {
        if case .inUse = state { return "🔴" }
        return "⚪"
    }

    switch micActivity() {
    case .unavailable(let why):
        print("\n  Microphone: detection unavailable — \(why)")
        return
    case .idle:
        print("\n  Microphone: ⚪ idle")
    case .inUse(let app):
        print("\n  Microphone: 🔴 IN USE")
        print("  Detected app: \(app)")
    }

    print("\n  Watcher thresholds: warmup=2s  grace=15s  min_save=30s")
    print("\n  Watching for 10 seconds (press Ctrl-C to stop early)…")

    let oldHandler = setupSignalHandler()

    for i in 1...10 {
        if !_cliRunning { break }
        Thread.sleep(forTimeInterval: 1.0)
        let state = micActivity()
        print("  \(String(format: "%2d", i))s  \(mark(for: state))")
    }
    print()
    restoreSignalHandler(oldHandler)
}

// MARK: - status

private func cmdStatus() {
    print("\nTrnscrb \(VERSION)")
    print(String(repeating: "=", count: 42))

    let lockFile = StoragePaths.standard.configDir.appendingPathComponent("single_instance.lock")
    let appRunning = FileManager.default.fileExists(atPath: lockFile.path)
    print("  App running: \(appRunning ? "✓" : "✗") \(appRunning ? "running" : "start with 'trnscrb start'")")

    if let info = Storage.getLiveSessionInfo() {
        if let pathStr = info["path"]?.string {
            let detail = URL(fileURLWithPath: pathStr).lastPathComponent
            if let started = info["started_at"]?.string,
               let startDate = ISO8601LocalFormatter.date(from: started) {
                let secs = Int(Date().timeIntervalSince(startDate))
                print("  Recording: ✓ \(detail) — \(secs / 60)m\(secs % 60)s")
            } else {
                print("  Recording: ✓ \(detail)")
            }
        } else {
            print("  Recording: ✓")
        }
    } else {
        print("  Recording: ✗  idle")
    }

    let autoRecord = Settings.get("auto_record")?.bool ?? false
    print("  Auto-transcribe: \(autoRecord ? "✓" : "✗")")

    let modelSize = Settings.get("model_size")?.string ?? "small"
    let modelDir = ModelBootstrap.resolveWhisperModelDir(size: modelSize, StoragePaths.standard)
    print("  Transcription model: \(modelDir != nil ? "✓ \(modelDir!.lastPathComponent)" : "✗ not found (\(modelSize))")")

    let facts = machineFacts()
    let rec = recommend(facts: facts)
    print("  Recommended: \(rec.backend) — \(rec.model)")

    print()
    print("  Config: \(StoragePaths.standard.configDir)")
    print("  Notes:  \(StoragePaths.standard.notesDir)")

    let transcripts = Storage.listTranscripts()
    print("  Transcripts: \(transcripts.count)")

    let pending = Storage.pendingAudio()
    if !pending.isEmpty { print("  Pending audio: \(pending.count)") }
    print()
}

// MARK: - install

private func cmdInstall(_ args: [String]) {
    var force = false
    for arg in args { if arg == "--force" { force = true } }

    print("\nTrnscrb Setup")
    print(String(repeating: "=", count: 42))

    let paths = StoragePaths.standard

    print("  Swift toolchain: \(which("swift") ? "✓" : "✗")")

    let ffmpegOk = which("ffmpeg")
    print("  ffmpeg: \(ffmpegOk ? "✓" : "✗") \(ffmpegOk ? "on PATH" : "brew install ffmpeg")")

    let size = Settings.get("model_size")?.string ?? "small"
    let modelDir = ModelBootstrap.resolveWhisperModelDir(size: size, paths)
    print("  Whisper '\(size)' model: \(modelDir != nil ? "✓" : "✗")")

    if modelDir == nil && !force {
        if confirm("Download model now? (~500 MB)") {
            do {
                let dir = try ModelBootstrap.downloadWhisperModel(
                    size: size, paths, token: Settings.readHFToken())
                print("  Model downloaded: \(dir.lastPathComponent)")
            } catch { print("  Download failed: \(error)") }
        }
    }

    Storage.ensureNotesDir(paths)
    print("\n  Transcripts saved to: \(paths.notesDir)")

    let pttKey = Settings.get("dictation_ptt_key")?.string ?? ""
    print("  PTT key: \(pttKey.isEmpty ? "✗ not set" : "✓ \(pttKey)")")

    if pttKey.isEmpty {
        print("\n  Push-to-talk: hold a key to dictate, release to paste.")
        print("  Default: ctrl+shift+k")
        if confirm("  Configure PTT key?") {
            print("  Key combo (e.g. ctrl+shift+k, empty to skip): ", terminator: "")
            if let key = readLine(), !key.trimmingCharacters(in: .whitespaces).isEmpty {
                Settings.put("dictation_ptt_key", .string(key))
                print("  PTT key set.")
            }
        }
    }

    if (Settings.get("auto_record")?.bool ?? false) == false {
        Settings.put("auto_record", .bool(true))
        print("  Auto-transcribe enabled.")
    }

    print("\n" + String(repeating: "=", count: 42))
    print("\033[32mSetup complete!\033[0m")
    print("\n  trnscrb start    launch menu bar app")
    print("  trnscrb watch    headless auto-record")
    print("  trnscrb list     list saved transcripts")
    print()
}

// MARK: - start


/// The pid of a live menu-bar instance, or nil.
///
/// `NSRunningApplication` and LaunchServices both miss the app when it was
/// launched from a different copy of the bundle (the keg vs /Applications),
/// so ask the process table — it is the only source that always agrees.
private func runningTrnscrbPid() -> Int32? {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/bin/ps")
    process.arguments = ["-axo", "pid=,command="]
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = FileHandle.nullDevice
    do { try process.run() } catch { return nil }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    guard let output = String(data: data, encoding: .utf8) else { return nil }
    for line in output.split(separator: "\n") {
        guard line.contains("Trnscrb.app/Contents/MacOS/Trnscrb"),
              !line.contains("grep") else { continue }
        let trimmed = line.trimmingCharacters(in: .whitespaces)
        if let first = trimmed.split(separator: " ").first, let pid = Int32(first) {
            return pid
        }
    }
    return nil
}


/// Re-sign `app` with the local identity when its signature is ad-hoc.
private func resignIfAdHoc(_ app: URL) {
    let home = NSHomeDirectory()
    let keychain = "\(home)/Library/Keychains/trnscrb-signing.keychain-db"
    let passFile = "\(home)/.config/trnscrb/signing-keychain-pass"
    let entitlements = "\(home)/Code/trnscrb/swift/entitlements.plist"
    guard FileManager.default.fileExists(atPath: keychain),
          FileManager.default.fileExists(atPath: passFile) else { return }

    func run(_ tool: String, _ args: [String]) -> (Int32, String) {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: tool)
        process.arguments = args
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        do { try process.run() } catch { return (-1, "") }
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        return (process.terminationStatus, String(data: data, encoding: .utf8) ?? "")
    }

    let (_, requirement) = run("/usr/bin/codesign", ["-d", "-r-", app.path])
    guard requirement.contains("cdhash") else { return }

    let (_, pass) = run("/bin/cat", [passFile])
    _ = run("/usr/bin/security",
            ["unlock-keychain", "-p", pass.trimmingCharacters(in: .newlines), keychain])
    var args = ["--force", "--keychain", keychain, "--sign", "Trnscrb Local"]
    if FileManager.default.fileExists(atPath: entitlements) {
        args.append(contentsOf: ["--entitlements", entitlements])
    }
    args.append(app.path)
    let (status, output) = run("/usr/bin/codesign", args)
    if status == 0 {
        print("  Re-signed \(app.lastPathComponent) with the local identity "
            + "(privacy grants keep working).")
    } else {
        print("  ⚠ Could not re-sign the app: \(output.prefix(120))")
    }
}

private func cmdStart() {
    // Homebrew keeps the app one level down (Cellar/trnscrb/<version>/) with
    // a stable `opt` link; the old code looked directly in Cellar/trnscrb/ and
    // never found it.
    var candidates: [URL] = []

    // /Applications first: that is where a user-installed copy lives, and
    // its privacy grants are the ones tied to a stable path.
    candidates.append(URL(fileURLWithPath: "/Applications/Trnscrb.app"))
    candidates.append(
        URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Applications/Trnscrb.app"))

    for opt in ["/opt/homebrew/opt/trnscrb", "/usr/local/opt/trnscrb"] {
        candidates.append(
            URL(fileURLWithPath: opt).appendingPathComponent("Trnscrb.app"))
    }

    for root in ["/opt/homebrew/Cellar/trnscrb", "/usr/local/Cellar/trnscrb"] {
        if let versions = try? FileManager.default.contentsOfDirectory(atPath: root) {
            for version in versions.sorted(by: >) where !version.hasPrefix(".") {
                candidates.append(
                    URL(fileURLWithPath: root)
                        .appendingPathComponent(version)
                        .appendingPathComponent("Trnscrb.app"))
            }
        }
    }

    // Dev checkout: `swift/build/Trnscrb.app` from build-app.sh.
    let cwd = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
    candidates.append(cwd.appendingPathComponent("swift/build/Trnscrb.app"))
    candidates.append(cwd.appendingPathComponent("build/Trnscrb.app"))

    let found = candidates.first {
        FileManager.default.fileExists(
            atPath: $0.appendingPathComponent("Contents/Info.plist").path)
    }
    guard let app = found else {
        err("Trnscrb.app not found. Install it with `brew install trnscrb`, "
            + "or build it with `swift/build-app.sh`.")
        return
    }

    // One instance only: launching a second copy (the keg bundle next to the
    // /Applications one) leaves two menu-bar icons fighting over the
    // microphone and the live session. Ask the window server rather than
    // app_state, which goes stale when an instance is killed.
    if let pid = runningTrnscrbPid() {
        print("Trnscrb is already running (pid \(pid)).")
        return
    }

    // Homebrew builds run sandboxed and fall back to an ad-hoc signature,
    // which makes macOS forget the app's privacy grants. Re-sign with the
    // local identity here so `trnscrb start` repairs that after an upgrade.
    resignIfAdHoc(app)

    let open = Process()
    open.executableURL = URL(fileURLWithPath: "/usr/bin/open")
    open.arguments = ["-g", app.path]
    do {
        try open.run()
        open.waitUntilExit()
    } catch {
        err("Could not launch \(app.path): \(error)")
        return
    }
    guard open.terminationStatus == 0 else {
        err("`open` refused \(app.path) (exit \(open.terminationStatus))")
        return
    }

    // The app publishes app_state.json on its PTT tick; wait for it so a
    // silent launch failure is reported instead of a false success.
    for _ in 0..<24 {
        if Storage.readAppState() != nil {
            print("Launched \(app.lastPathComponent) — menu bar icon should be running.")
            return
        }
        Thread.sleep(forTimeInterval: 0.25)
    }
    print("Launched \(app.path), but it has not reported in after 6s.")
    print("Check System Settings → Privacy for pending prompts, or `tail ~/Library/Logs/trnscrb.log`.")
}

// MARK: - vault-sync

private func cmdVaultSync(_ args: [String]) {
    var dryRun = false
    var includeAll = false

    for arg in args {
        switch arg {
        case "--dry-run": dryRun = true
        case "--all": includeAll = true
        default: break
        }
    }

    let vaultPath = Settings.get("obsidian_vault")?.string
    guard let vaultDirStr = vaultPath else {
        err("No Obsidian vault configured.")
        return
    }

    let vaultDir = URL(fileURLWithPath: vaultDirStr)
    let meetingsDir = vaultDir.appendingPathComponent("meetings")

    let transcripts = Storage.listTranscripts()
    if transcripts.isEmpty {
        print("No transcripts to mirror.")
        return
    }

    print("\n  Vault: \(vaultDir.path)\n")

    var written = 0
    var skipped = 0

    for t in transcripts {
        guard let text = Storage.readTranscript(t.id) else { continue }

        guard let header = parseTranscriptHeader(text) else { continue }
        let name = header["Meeting"] ?? t.id
        guard let dateStr = header["Date"] else { continue }

        let noteName = "\(name).md"
        let vaultPath = meetingsDir.appendingPathComponent(noteName)

        let exists = FileManager.default.fileExists(atPath: vaultPath.path)
        if !exists && !includeAll {
            skipped += 1
            continue
        }

        let icon = exists ? "\u{2713}" : "+"
        print("  \(icon)  \(noteName)")
        if !dryRun {
            writeVaultNote(meetingsDir, name: name, date: dateStr, text: text, noteName: noteName)
            written += 1
        }
    }

    let verb = dryRun ? "Would refresh" : "Refreshed"
    print("\n  \(verb) \(written) note(s).")
    if skipped > 0 {
        print("  \(skipped) transcript(s) have no note yet — add with --all.")
    }
    print()
}

private func parseTranscriptHeader(_ text: String) -> [String: String]? {
    let headerPattern = try! NSRegularExpression(
        pattern: "^(Meeting|Date|Duration):\\s*(.+)$", options: [.anchorsMatchLines])
    var result: [String: String] = [:]

    let lines = text.components(separatedBy: .newlines)
    for line in lines.prefix(10) {
        guard let match = headerPattern.firstMatch(
            in: line, options: [],
            range: NSRange(line.startIndex..<line.endIndex, in: line)
        ) else { continue }
        let key = String(line[Range(match.range(at: 1), in: line)!])
        let value = String(line[Range(match.range(at: 2), in: line)!]).trimmingCharacters(in: .whitespaces)
        result[key] = value
    }

    return result.isEmpty ? nil : result
}

private func writeVaultNote(_ dir: URL, name: String, date: String, text: String, noteName: String) {
    let content = "---\nmeeting: \(name)\ndate: \(date)\n---\n\n\(text)\n"
    try? content.write(to: dir.appendingPathComponent(noteName), atomically: true, encoding: .utf8)
}

// MARK: - import-meet

private func cmdImportMeet(_ args: [String]) {
    guard let meetFile = args.first else { err("import-meet <meet_file>"); return }
    let meetURL = URL(fileURLWithPath: meetFile)
    guard FileManager.default.fileExists(atPath: meetURL.path) else { err("File not found: \(meetFile)"); return }

    var transcriptId = ""
    var applyGlossary = false

    var i = 1
    while i < args.count {
        switch args[i] {
        case "--transcript":
            i += 1
            if i < args.count { transcriptId = args[i] }
        case "--apply-glossary": applyGlossary = true
        default: break
        }
        i += 1
    }

    let meetText = (try? String(contentsOf: meetURL, encoding: .utf8)) ?? ""
    let meetSpeakers = meetParseTranscript(meetText)

    if meetSpeakers.isEmpty { err("No speaker turns found in that file."); return }

    var matchingTranscript: URL?
    if !transcriptId.isEmpty {
        let transcripts = Storage.listTranscripts()
        for t in transcripts {
            if t.id.contains(transcriptId) {
                matchingTranscript = URL(fileURLWithPath: t.path)
                break
            }
        }
    } else {
        let transcripts = Storage.listTranscripts()
        let meetDate = meetURL.deletingPathExtension().lastPathComponent
        let datePrefix = meetDate.prefix(10)
        for t in transcripts {
            if t.id.hasPrefix(String(datePrefix)) {
                matchingTranscript = URL(fileURLWithPath: t.path)
                break
            }
        }
    }

    guard let targetPath = matchingTranscript else {
        err("Could not find matching local transcript."); return
    }

    guard let text = try? String(contentsOf: targetPath, encoding: .utf8) else {
        err("Could not read transcript: \(targetPath.lastPathComponent)"); return
    }

    let ourSpeakers = meetParseTranscript(text)
    let mapping = meetMapSpeakers(ours: ourSpeakers, theirs: meetSpeakers)

    if mapping.isEmpty {
        print("Matched \(targetPath.lastPathComponent), but no speaker could be identified confidently.")
        return
    }

    let newText = meetApplyNames(text, mapping)
    try? newText.write(to: targetPath, atomically: true, encoding: .utf8)

    print("\n  \(targetPath.lastPathComponent)\n")
    for (label, name) in mapping.sorted(by: { $0.key < $1.key }) {
        print("  \(label) → \(name)")
    }

    let suggestions = meetGlossaryCandidates(ours: ourSpeakers, theirs: meetSpeakers)
    if !suggestions.isEmpty {
        print("\n  Vocabulary Meet heard differently:")
        for (heard, actual) in suggestions.prefix(12) {
            print("    \(heard) → \(actual)")
        }
    }
    print()
}

// MARK: - warm-search

private func cmdWarmSearch() {
    print("Warming semantic search model…")
    let paths = StoragePaths.standard
    let index = ONNXVectorIndex(cacheDirURL: paths.configDir)
    // A missing encoder and an empty index are different problems: the
    // encoder needs setup, an empty index just needs building.
    guard let index, index.hasModel else {
        print("\033[33m  Semantic model not available; search falls back to keyword mode.\033[0m")
        if ONNXSession.lastError != nil {
            print("  ONNX Runtime: \(ONNXSession.lastError!)")
            print("  Install it with `brew install onnxruntime`.")
        } else {
            print("  Missing \(paths.configDir.path)/models/{search_embed.onnx,vocab.txt}.")
            print("  Generate both with: python swift/Scripts/export_search_embed.py")
        }
        return
    }

    print("\033[32m  Model loaded — search is fast now.\033[0m")
    let transcripts = Storage.listTranscripts()
    let files = transcripts.map { URL(fileURLWithPath: $0.path) }
    if !files.isEmpty {
        let count = index.buildIndex(transcriptFiles: files, notesDir: paths.notesDir, force: true)
        print("  Built index with \(count) transcript(s).")
    }
}

// MARK: - sync

private func cmdSync(_ args: [String]) {
    var statusOnly = false
    var allFiles = false
    for arg in args {
        if arg == "--status" { statusOnly = true }
        if arg == "--all" { allFiles = true }
    }

    guard Push.isConfigured() else {
        err("remote_url is not set — configure it with `trnscrb config set remote_url …`")
        return
    }

    if statusOnly {
        printRemoteStatus()
        return
    }

    if !allFiles {
        let pending = Push.pendingCount()
        if pending == 0 {
            print("Nothing pending — every local transcript has been pushed.")
            return
        }
    }

    let result = allFiles
        ? Push.syncAll(progress: { name, ok in
            print("  \(ok ? "✓" : "✗") \(name)\(ok ? "" : " (unreachable)")")
        })
        : Push.resync(progress: { name, ok in
            print("  \(ok ? "✓" : "✗") \(name)\(ok ? "" : " (unreachable)")")
        })
    print("\nPushed \(result.ok) transcript(s), \(result.failed) failed.")
}

private func printRemoteStatus() {
    guard Push.isConfigured() else {
        print("  ✗ Remote: not configured")
        print("    set `trnscrb config set remote_url …` and "
            + "`trnscrb config set remote_token …` (printed by `trnscrb serve`)")
        return
    }
    let url = Push.configuredURL() ?? ""
    let health = Push.status()
    let pending = Push.pendingCount()
    let last = Push.lastPush()

    if let health {
        let count = health["transcript_count"].map { "\($0)" } ?? "?"
        let version = health["version"].map { "\($0)" } ?? "?"
        print("  ✓ Remote: reachable  — \(count) transcript(s) on server (v\(version))")
    } else {
        print("  ✗ Remote: unreachable  (\(url))")
    }
    if pending > 0 {
        print("    \(pending) transcript(s) pending locally — pushed on next resync")
    } else {
        print("    nothing pending — every local transcript has been pushed")
    }
    if let last {
        print("    last push: \(last.name) at \(last.pushedAt)")
    }
}

// MARK: - remote

private func cmdRemote(_ args: [String]) {
    guard let subCmd = args.first else { err("remote <status|list|pull> <id>"); return }
    let rest = Array(args.dropFirst())

    switch subCmd {
    case "status":
        printRemoteStatus()
    case "list":
        var limit = 30
        if let idx = rest.firstIndex(of: "--limit"), idx + 1 < rest.count,
           let value = Int(rest[idx + 1]) { limit = value }
        listRemote(limit: limit)
    case "pull":
        pullRemote(rest)
    default:
        err("Unknown remote subcommand '\(subCmd)'")
    }
}

private func listRemote(limit: Int) {
    guard Push.isConfigured() else {
        err("remote_url is not set — see `trnscrb remote status`.")
        return
    }
    guard let entries = Push.remoteTranscripts() else {
        err("Remote at \(Push.configuredURL() ?? "") is unreachable (or rejected the token).")
        return
    }
    let localNames = Set(Storage.listTranscripts().map { $0.name })
    let sorted = entries.sorted {
        (($0["modified"] as? String) ?? "") > (($1["modified"] as? String) ?? "")
    }
    for entry in sorted.prefix(limit) {
        let name = entry["name"] as? String ?? ""
        let id = entry["id"] as? String ?? name
        let modified = String(((entry["modified"] as? String) ?? "").prefix(16))
        let mark = localNames.contains(name) ? "✓" : "−"
        print("  \(mark) \(id)  (\(modified))")
    }
    if sorted.count > limit {
        print("  … \(sorted.count - limit) more — use --limit \(sorted.count)")
    }
    print("\n\(sorted.count) transcript(s) on the remote server.")
}

private func pullRemote(_ args: [String]) {
    guard let id = args.first(where: { !$0.hasPrefix("-") }) else {
        err("remote pull <transcript_id>")
        return
    }
    let show = args.contains("--show")
    let force = args.contains("--force")

    guard Push.isConfigured() else {
        err("remote_url is not set — see `trnscrb remote status`.")
        return
    }
    guard let text = Push.fetchTranscript(id) else {
        err("Transcript '\(id)' not found on \(Push.configuredURL() ?? "") (or unreachable).")
        return
    }
    if show {
        print(text)
        return
    }

    var stem = id
    if stem.hasSuffix(".txt") { stem.removeLast(4) }
    let path = StoragePaths.standard.notesDir.appendingPathComponent("\(stem).txt")
    if FileManager.default.fileExists(atPath: path.path) {
        let existing = (try? String(contentsOf: path, encoding: .utf8)) ?? ""
        if existing != text && !force {
            err("\(path.lastPathComponent) already exists locally with different content — "
                + "use --force to overwrite it.")
            return
        }
    }
    Storage.ensureNotesDir()
    Storage.saveTranscript(path, text, paths: .standard)
    print("Saved: \(path.path)")
}

// MARK: - server / serve

private func cmdServer() {
    // OpenCode launches `trnscrb server` as a stdio MCP child.
    MCPServer.run()
}

private func cmdServe(_ args: [String]) {
    var host = "127.0.0.1"
    var port = 8765
    var token: String?

    var i = 0
    while i < args.count {
        switch args[i] {
        case "--host":
            i += 1
            if i < args.count { host = args[i] }
        case "--port":
            i += 1
            if i < args.count, let p = Int(args[i]) { port = p }
        case "--token":
            i += 1
            if i < args.count { token = args[i] }
        default: break
        }
        i += 1
    }

    let resolvedToken = token ?? Settings.get("server_token")?.string ?? ""
    if resolvedToken.isEmpty {
        let newToken = UUID().uuidString
        Settings.put("server_token", .string(newToken))
        print("Generated and saved a new token: \(newToken)")
    }

    guard let binary = findServerBinary() else {
        err("trnscrb-server not found. It ships next to the trnscrb binary; "
            + "build it with `swift build --product trnscrb-server`.")
        return
    }

    print("Starting server on \(host):\(port) …")
    if !resolvedToken.isEmpty {
        print("  token: \(resolvedToken)")
    }
    print("  Configure a client with:")
    print("    trnscrb config set remote_url http://\(host):\(port)")
    print("    trnscrb config set remote_token \(resolvedToken)")
    print("")

    // Replace this process so signals and exit codes belong to the server.
    var arguments = [binary.path, "--host", host, "--port", "\(port)"]
    if !resolvedToken.isEmpty { arguments.append(contentsOf: ["--token", resolvedToken]) }
    var argv = arguments.map { strdup($0) }
    argv.append(nil)
    execv(binary.path, &argv)
    err("Could not start \(binary.path): \(String(cString: strerror(errno)))")
}

/// The `trnscrb-server` binary: next to this executable, then on PATH.
private func findServerBinary() -> URL? {
    let fm = FileManager.default
    if let exe = Bundle.main.executableURL?.resolvingSymlinksInPath() {
        let sibling = exe.deletingLastPathComponent().appendingPathComponent("trnscrb-server")
        if fm.isExecutableFile(atPath: sibling.path) { return sibling }
    }
    for directory in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
        let candidate = "\(directory)/trnscrb-server"
        if fm.isExecutableFile(atPath: candidate) {
            return URL(fileURLWithPath: candidate)
        }
    }
    return nil
}

// MARK: - doctor

private func cmdDiarize(_ args: [String]) {
    guard let path = args.first else { err("diarize <audio_file>"); return }
    let url = URL(fileURLWithPath: path)
    guard FileManager.default.fileExists(atPath: url.path) else {
        err("File not found: \(path)"); return
    }
    let dir = ModelBootstrap.diarizationDir()
    guard ModelBootstrap.hasDiarizationModels(), let diarizer = ONNXDiarizer(modelDir: dir) as ONNXDiarizer?, diarizer.isAvailable else {
        err("Diarization model missing: \(dir.path)/segmentation.onnx")
        return
    }
    let started = Date()
    do {
        let turns = try diarizer.diarize(wavPath: url.path)
        let speakers = Set(turns.map { $0.speaker })
        print("  \(turns.count) turn(s), \(speakers.count) speaker(s) "
            + "in \(String(format: "%.1f", Date().timeIntervalSince(started)))s")
        for turn in turns.prefix(40) {
            print(String(format: "  %6.1f – %6.1f  speaker %d", turn.start, turn.end, turn.speaker + 1))
        }
    } catch {
        err("Diarization failed: \(error)")
    }
}

private func cmdDoctor() {
    print("\n  Diagnosing speaker labels\n")

    // HuggingFace token
    let token = Settings.readHFToken()
    print(token != nil ? "  HuggingFace token: found" : "  HuggingFace token: missing")
    if token == nil {
        print("    → https://hf.co/settings/tokens, then `huggingface-cli login`")
    }

    // Check models
    print("\n  Diagnosing model integrity\n")
    for entry in CATALOG {
        let v = verify(entry)
        let status = v.status
        let icon = status == "ok" ? "✓" : status == "missing" ? "✗" : "!"
        let size = v.sizeBytes > 0 ? humanSize(v.sizeBytes) : "—"
        print("  \(icon) \(entry.id) \(status) \(size)")
    }

    // Audio
    print("\n  Diagnosing system audio\n")
    let pid = getRunningAppPid()
    if let pid {
        print("  capture helper: running (PID \(pid))")
    } else {
        print("  capture helper: not running — run `trnscrb start` first")
    }
    print("\n  Doctor complete.\n")
}

private func getRunningAppPid() -> Int32? {
    // Use the app state file to find the running app PID
    let appState = Storage.readAppState()
    return appState?["pid"]?.number.flatMap { Int32($0) }
}

// MARK: - devices

private func cmdDevices() {
    let devices = AudioDevices.inputDevices()
    guard !devices.isEmpty else {
        print("No input devices found.")
        return
    }
    for device in devices {
        print("  [\(device.index)] \(device.name)  \(device.channels)ch")
    }
}

// MARK: - dictation

private func cmdDictation(_ args: [String]) {
    guard let subCmd = args.first else {
        err("dictation <record|start|stop|status|list|notes|draft|command>")
        return
    }
    switch subCmd {
    case "record":
        cmdDictationRecord(Array(args.dropFirst()))
    case "start":
        cmdDictationStart(Array(args.dropFirst()))
    case "stop":
        cmdDictationStop()
    case "status":
        cmdDictationStatus()
    case "list":
        cmdDictationList(Array(args.dropFirst()))
    case "notes":
        cmdDictationNotes(args.dropFirst())
    case "draft":
        cmdDictationDraft(Array(args.dropFirst()))
    case "command":
        cmdDictationCommand()
    default:
        err("dictation <record|start|stop|status|list|notes|draft|command>")
    }
}

/// `trnscrb dictate <preset>` — signal the running app, else record here.
private func cmdDictate(_ args: [String]) {
    var preset = "message"
    var noSave = false
    for arg in args {
        if arg == "--no-save" { noSave = true }
        else if arg == "message" || arg == "brain-dump" { preset = arg }
    }
    if let pid = getRunningAppPid() {
        Storage.writeDictationStartRequest(preset: preset, saveNote: !noSave)
        signalApp(pid: pid, name: "SIGUSR2")
        print("  🎙  \(preset == "message" ? "Message" : "Brain dump") dictation started via the menu-bar app.")
        return
    }
    // No app running: record in the foreground, same as `dictation record`.
    cmdDictationRecord([preset] + (noSave ? ["--no-save"] : []))
}

private func cmdDictationRecord(_ args: [String]) {
    var noSave = false
    var preset: DictationPreset = .brainDump
    for arg in args {
        if arg == "--no-save" { noSave = true }
        else if arg == "message" { preset = .message }
        else if arg == "brain-dump" { preset = .brainDump }
    }
    guard Storage.getLiveSession() == nil else {
        err("A meeting is recording right now — stop it first.")
        return
    }
    guard let transcriber = resolveTranscriber() else {
        err("Whisper model not found (size \(Settings.get("model_size")?.string ?? "small"))")
        return
    }

    print("  🎙  \(preset.label) — speak, then press Enter to finish (Ctrl+C cancels).")

    let recorder = Recorder()
    do { try recorder.start() } catch {
        err("Could not start recording: \(error)")
        return
    }
    let startedAt = Date()

    // Live preview: transcribe only the audio captured since the previous
    // pass, so each tick costs the same no matter how long the note runs.
    let stopPreview = NSLock()
    var previewDone = false
    let finished = DispatchSemaphore(value: 0)
    DispatchQueue.global(qos: .userInitiated).async {
        var offset = 0
        while true {
            stopPreview.lock()
            let done = previewDone
            stopPreview.unlock()
            if done { break }
            Thread.sleep(forTimeInterval: 3.0)
            stopPreview.lock()
            let stillDone = previewDone
            stopPreview.unlock()
            if stillDone { break }

            guard let snap = recorder.snapshotSince(sampleOffset: offset) else { continue }
            defer { try? FileManager.default.removeItem(at: snap.url) }
            guard snap.endSample - offset >= 8000 else { continue }  // need ≥0.5 s
            guard let result = try? transcriber.transcribe(
                wavPath: snap.url.path, sampleRate: 16000, beamSize: 1,
                language: nil, initialPrompt: nil) else { continue }
            offset = snap.endSample
            let plain = Dictation.plainText(segments: result.segments)
            if !plain.isEmpty {
                print("  · \(plain)")
            }
        }
        finished.signal()
    }

    let input = readLine()
    stopPreview.lock()
    previewDone = true
    stopPreview.unlock()
    _ = finished.wait(timeout: .now() + 20)

    guard let audioPath = recorder.stop() else {
        err("No audio captured.")
        return
    }
    guard input != nil else {
        try? FileManager.default.removeItem(at: audioPath)
        print("  ⏹  Recording stopped early.")
        return
    }

    print("  Transcribing…")
    let result = Dictation.finish(
        preset: preset, startedAt: startedAt, audioPath: audioPath,
        transcriber: transcriber, storage: .standard, saveNote: !noSave)
    printDictationResult(result)
}

private func printDictationResult(_ result: DictationResult) {
    let plain = result.plain
    if result.path == nil && plain.isEmpty {
        print("  Nothing was said.")
        return
    }
    if let path = result.path {
        let name = URL(fileURLWithPath: path).lastPathComponent
        print("  ✓ Saved → ~/meeting-notes/\(name)")
    } else {
        print("  ✓ No note saved (dictate-without-saving).")
    }
    if result.preset == DictationPreset.message.rawValue {
        if result.pasted {
            print("  ✎ \(result.pasteDetail) (verbatim).")
        } else if result.onClipboard {
            print("  📋 Copied to the clipboard (verbatim).")
        } else if result.path != nil {
            print("  ⚠  Clipboard copy failed — the text is in the saved note.")
        } else {
            print("  ⚠  Clipboard copy failed — no note was saved either.")
        }
    }
    if !plain.isEmpty {
        print("")
        print(plain)
    }
}

private func cmdDictationStart(_ args: [String]) {
    var noSave = false
    var preset = "message"
    for arg in args {
        if arg == "--no-save" { noSave = true }
        else if arg == "message" || arg == "brain-dump" { preset = arg }
    }
    guard let pid = getRunningAppPid() else {
        err("Trnscrb isn't running. Start it first.")
        return
    }
    Storage.writeDictationStartRequest(preset: preset, saveNote: !noSave)
    signalApp(pid: pid, name: "SIGUSR2")
    let label = preset == "brain-dump" ? "Brain dump" : "Message"
    print("  🎙  \(label) dictation started via the menu-bar app.")
}

private func cmdDictationStop() {
    guard let pid = getRunningAppPid() else {
        err("Trnscrb isn't running.")
        return
    }
    signalApp(pid: pid, name: "SIGUSR2")
    print("  Stopped dictation in the menu-bar app.")
}

private func cmdDictationStatus() {
    let appState = Storage.readAppState()
    let isRecording = appState?["is_recording"]?.bool ?? false
    if isRecording {
        print("Dictation: recording in background app")
    } else {
        print("Dictation: idle")
    }
}

private func cmdDictationList(_ args: [String]) {
    var meeting: String? = nil
    var i = 0
    while i < args.count {
        if args[i] == "--meeting", i + 1 < args.count {
            meeting = args[i + 1]
            i += 2
        } else {
            i += 1
        }
    }
    let transcripts = Storage.listTranscripts()
    let filtered = meeting == nil ? transcripts : transcripts.filter { $0.id.hasPrefix(meeting!) }
    if filtered.isEmpty {
        print("No dictation notes found.")
        return
    }
    for t in filtered {
        print("  \(t.id)")
    }
}

private func cmdDictationNotes(_ args: ArraySlice<String>) {
    guard let meetingName = args.first else { err("dictation notes <meeting_name>"); return }
    let slug = dictationSlug(meetingName)
    let dir = StoragePaths.standard.notesDir.appendingPathComponent(slug)
    guard FileManager.default.fileExists(atPath: dir.path) else {
        print("No dictation notes for ``\(meetingName)``.")
        return
    }
    let entries = (try? FileManager.default.contentsOfDirectory(
        at: dir, includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey])) ?? []
    let files = entries.filter { $0.pathExtension == "txt" }
        .sorted {
            let a = (try? $0.resourceValues(forKeys: [.contentModificationDateKey]))?
                .contentModificationDate ?? .distantPast
            let b = (try? $1.resourceValues(forKeys: [.contentModificationDateKey]))?
                .contentModificationDate ?? .distantPast
            return a > b
        }
    guard !files.isEmpty else {
        print("No dictation notes in ``\(slug)/``.")
        return
    }

    let formatter = DateFormatter()
    formatter.dateFormat = "yyyy-MM-dd HH:mm"
    formatter.locale = Locale(identifier: "en_US_POSIX")

    print("Dictation notes for ``\(meetingName)`` (\(files.count)):")
    for file in files {
        let values = try? file.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
        let size = values?.fileSize ?? 0
        let mtime = formatter.string(from: values?.contentModificationDate ?? Date())
        let stem = file.deletingPathExtension().lastPathComponent
            .padding(toLength: 30, withPad: " ", startingAt: 0)
        let sizeStr = String(repeating: " ", count: max(0, 6 - "\(size)".count)) + "\(size)"
        print("  \(stem) \(sizeStr) bytes  \(mtime)")
    }
    print()
}

private func cmdDictationDraft(_ args: [String]) {
    var draftAll = false
    var transcriptID: String?
    for arg in args {
        if arg == "--all" { draftAll = true }
        else if arg == "--single" { draftAll = false }
        else if !arg.hasPrefix("-") && transcriptID == nil { transcriptID = arg }
    }

    let notes = Storage.listTranscripts().filter {
        $0.id.hasPrefix("message-") || $0.id.hasPrefix("brain-dump")
    }

    if draftAll {
        guard !notes.isEmpty else {
            print("No dictation notes found.")
            return
        }
        let config = Enricher.activeConfig()
        print("Drafting \(notes.count) dictation note(s)…\n")
        for entry in notes {
            let notePath = URL(fileURLWithPath: entry.path)
            guard let noteText = try? String(contentsOf: notePath, encoding: .utf8) else {
                print("  ✗ \(notePath.lastPathComponent): unreadable")
                continue
            }
            let body = noteBody(noteText)
            guard !body.isEmpty else {
                print("  ⏭ \(notePath.lastPathComponent) (no spoken content)")
                continue
            }
            do {
                let draft = try Enricher.draftDictation(body)
                let draftPath = notePath.deletingPathExtension()
                    .appendingPathExtension("txt")
                let target = draftPath.deletingLastPathComponent()
                    .appendingPathComponent(draftPath.deletingPathExtension().lastPathComponent + "-draft.txt")
                try draft.write(to: target, atomically: true, encoding: .utf8)
                print("  ✓ \(notePath.lastPathComponent) → \(target.lastPathComponent) (\(config.label))")
            } catch {
                print("  ✗ \(notePath.lastPathComponent): \(error)")
            }
        }
        print()
        return
    }

    guard let id = transcriptID else {
        err("Provide a transcript id or use `--all`.")
        return
    }
    guard let path = resolveNote(id) else {
        err("No dictation note matching '\(id)' found.")
        return
    }
    guard let noteText = try? String(contentsOf: path, encoding: .utf8) else {
        err("Could not read \(path.lastPathComponent)")
        return
    }
    let body = noteBody(noteText)
    guard !body.isEmpty else {
        err("'\(path.lastPathComponent)' has no spoken content.")
        return
    }

    let config = Enricher.activeConfig()
    print("  Drafting with \(config.label) (\(config.model.isEmpty ? "<not selected>" : config.model))…")
    do {
        let draft = try Enricher.draftDictation(body)
        let target = path.deletingPathExtension()
        let draftPath = target.deletingLastPathComponent()
            .appendingPathComponent(target.lastPathComponent + "-draft.txt")
        try draft.write(to: draftPath, atomically: true, encoding: .utf8)
        print("")
        print(draft)
        print("\n  ✓ Draft saved → \(draftPath.lastPathComponent) (\(config.label))")
    } catch {
        err("Draft failed: \(error)")
    }
}

private func cmdDictationCommand() {
    guard let transcriber = resolveTranscriber() else {
        err("Whisper model not found.")
        return
    }

    print("Listening (press Enter when done)…")
    let recorder = Recorder()
    do { try recorder.start() } catch {
        err("Could not start recording: \(error)")
        return
    }
    _ = readLine()
    guard let audioPath = recorder.stop() else {
        err("No audio captured.")
        return
    }
    guard wavDuration(audioPath) >= 0.5 else {
        try? FileManager.default.removeItem(at: audioPath)
        err("No audio captured.")
        return
    }

    let result: ASRResult
    do {
        result = try transcriber.transcribe(
            wavPath: audioPath.path, sampleRate: 16000, beamSize: 5,
            language: nil, initialPrompt: nil)
    } catch {
        err("Transcription failed: \(error)")
        return
    }
    let raw = Transcript.cleanFillerWords(Dictation.plainText(segments: result.segments))
        .trimmingCharacters(in: .whitespacesAndNewlines)

    guard let match = Dictation.matchCommand(raw) else {
        print("No command matched: ``\(raw)``")
        return
    }
    print("  ✓ Matched: \(match.label)")

    switch match.command {
    case "stop_meeting", "start_meeting":
        if let pid = getRunningAppPid() {
            signalApp(pid: pid, name: "SIGUSR1")
            print("  Sent \(match.command == "stop_meeting" ? "stop" : "start") signal to menu-bar app.")
        } else {
            print("  No menu-bar app running.")
        }
    case "bookmark":
        if let offset = Storage.addBookmark() {
            print("  Bookmark at \(Int(offset))s.")
        } else {
            print("  No meeting recording to bookmark.")
        }
    case "stop_dictation":
        if let pid = getRunningAppPid() {
            signalApp(pid: pid, name: "SIGUSR1")
            print("  Stopped dictation (pid \(pid)).")
        } else {
            print("  No dictation running.")
        }
    case "start_message", "start_brain_dump":
        let preset = match.command == "start_message" ? "message" : "brain-dump"
        print("  Start it with `trnscrb dictation start \(preset)`.")
    default:
        print("  Nothing to do for '\(match.command)'.")
    }
}

private func signalApp(pid: Int32, name: String) {
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/kill")
    task.arguments = ["-\(name)", "\(pid)"]
    try? task.run()
    task.waitUntilExit()
}

private func dictationSlug(_ name: String) -> String {
    let cleaned = name.replacingOccurrences(
        of: "[^A-Za-z0-9_-]", with: "-", options: .regularExpression)
    return String(cleaned.prefix(50))
}

/// The spoken body of a saved dictation note (everything after the header).
private func noteBody(_ note: String) -> String {
    let marker = "\n" + String(repeating: "-", count: 60) + "\n"
    if let range = note.range(of: marker) {
        return String(note[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
    }
    // Fall back to everything after the blank line that ends the header.
    if let range = note.range(of: "\n\n") {
        return String(note[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
    }
    return note.trimmingCharacters(in: .whitespacesAndNewlines)
}

/// Resolve a dictation note id (full stem or a trailing fragment) to its file.
private func resolveNote(_ shortID: String) -> URL? {
    let target = shortID.trimmingCharacters(in: .whitespaces)
    guard !target.isEmpty else { return nil }
    let notes = Storage.listTranscripts().filter { $0.id.hasSuffix(target) }
    guard let newest = notes.max(by: { $0.modified < $1.modified }) else { return nil }
    return URL(fileURLWithPath: newest.path)
}

private func resolveTranscriber() -> CT2Transcriber? {
    let size = Settings.get("model_size")?.string ?? "small"
    var dir = ModelBootstrap.resolveWhisperModelDir(size: size, StoragePaths.standard)
    if dir == nil {
        dir = try? ModelBootstrap.downloadWhisperModel(
            size: size, StoragePaths.standard, token: Settings.readHFToken())
    }
    guard let dir else { return nil }
    let transcriber = CT2Transcriber()
    do { try transcriber.load(modelPath: dir.path, device: "cpu") } catch { return nil }
    return transcriber
}

/// Seconds of audio in a 16 kHz mono 16-bit WAV.
///
/// Whisper hallucinates text on a near-empty clip ("Thank you." is the usual
/// suspect), so the dictation paths refuse to transcribe a stub recording
/// instead of writing a made-up note.
private func wavDuration(_ url: URL) -> Double {
    guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
          let size = (attrs[.size] as? NSNumber)?.doubleValue, size > 44
    else { return 0 }
    let bytesPerSecond = 16000.0 * 2.0
    return (size - 44) / bytesPerSecond
}

// MARK: - config

private func cmdConfig(_ args: [String]) {
    guard let subCmd = args.first else {
        print("Usage: trnscrb config <list|get|set> [key] [value]")
        return
    }
    switch subCmd {
    case "list":
        cmdConfigList()
    case "get":
        guard let keyArg = args.dropFirst().first(where: { !$0.hasPrefix("-") }) else { err("config get <key>"); return }
        cmdConfigGet(keyArg)
    case "set":
        // args = ["set", "key", "value"], skip subcommand
        let afterSub = Array(args.dropFirst()) // ["key", "value"]
        guard let keyArg = afterSub.first(where: { !$0.hasPrefix("-") }) else { err("config set <key> <value>"); return }
        let keyIdxInAfter = afterSub.firstIndex(where: { !$0.hasPrefix("-") })!
        let valIdxInAfter = afterSub.index(after: keyIdxInAfter)
        let value = valIdxInAfter < afterSub.endIndex ? afterSub[valIdxInAfter] : ""
        cmdConfigSet(keyArg, value)
    default:
        err("config <list|get|set> [key] [value]")
    }
}

private func cmdConfigList() {
    let defaults: [(String, JSONValue)] = [
        ("model_size", .string("small")),
        ("dictation_model_size", .string("tiny")),
        ("dictation_engine", .string("auto")),
        ("live_typing", .bool(true)),
        ("cluster_voices", .bool(false)),
        ("user_name", .string("")),
        ("server_token", .string("")),
        ("dictation_ptt_key", .string("")),
        ("retention_days", .number(90)),
        ("hotwords", .string("")),
    ]
    let current = Settings.load()
    for (key, defaultVal) in defaults {
        let val = current[key] ?? defaultVal
        print("  \(key) = \(jsonEncode(val))")
    }
}

private func cmdConfigGet(_ key: String) {
    let val = Settings.get(key)
    if let val {
        print(jsonEncode(val))
    } else {
        print("(not set — uses default)")
    }
}

private func cmdConfigSet(_ key: String, _ value: String) {
    let coerced = coerceSetting(value, Settings.defaultFor(key))
    Settings.put(key, coerced)
    print("  \(key) = \(jsonEncode(coerced))")
}

private func jsonEncode(_ val: JSONValue) -> String {
    switch val {
    case .bool(let b): return b ? "true" : "false"
    case .number(let n): return n.truncatingRemainder(dividingBy: 1) == 0 ? String(Int(n)) : String(format: "%.1f", n)
    case .string(let s): return "\"\(s)\""
    default: return "\(val)"
    }
}

private func coerceSetting(_ value: String, _ defaultVal: JSONValue?) -> JSONValue {
    if case .bool? = defaultVal {
        let low = value.trimmingCharacters(in: .whitespaces).lowercased()
        if ["true", "1", "yes", "on"].contains(low) { return .bool(true) }
        if ["false", "0", "no", "off"].contains(low) { return .bool(false) }
        return .string(value)
    }
    if case .number? = defaultVal {
        if let i = Int(value) { return .number(Double(i)) }
        if let d = Double(value) { return .number(d) }
        return .string(value)
    }
    return .string(value)
}

// MARK: - bookmark

private func cmdBookmark(_ args: [String]) {
    let label = args.first ?? ""
    let offset = Storage.addBookmark(label: label)
    if let offset {
        let min = Int(offset) / 60
        let sec = Int(offset) % 60
        print("  ⭐ Bookmarked at \(String(format: "%02d:%02d", min, sec))" + (label.isEmpty ? "" : " — \(label)"))
    } else {
        err("Nothing is recording right now.")
    }
}

// MARK: - tasks

private func cmdTasks(_ args: [String]) {
    var showAll = false
    for arg in args { if arg == "--all" { showAll = true } }

    let ctx = ActionItemsContext.standard(paths: .standard)
    ActionItems.syncFromObsidian(ctx)
    let items = ActionItems.load(ctx)
    let filtered = showAll ? items : items.filter { $0.status == "open" }

    if filtered.isEmpty {
        print(showAll ? "No action items yet." : "No open action items.")
        return
    }

    for item in filtered {
        let box = item.status == "done" ? "[x]" : "[ ]"
        let refs = item.toDict()
        var refStr = ""
        if let j = refs["jira"], !j.isEmpty { refStr += " \(j)" }
        if let g = refs["github"], !g.isEmpty { refStr += " gh" }
        print("  \(box) \(item.text) (\(item.id))\(refStr)")
    }
}

// MARK: - toggle

private func cmdToggle() {
    let pid = getRunningAppPid()
    guard let pid else { err("Trnscrb isn't running. Start it first."); return }
    let task = Process()
    task.executableURL = URL(fileURLWithPath: "/usr/bin/kill")
    task.arguments = ["-SIGUSR1", "\(pid)"]
    do { try task.run() } catch { err("Could not signal the app: \(error)"); return }
    task.waitUntilExit()
    print("  Toggled recording (start/stop).")
}

// MARK: - glossary

private func cmdGlossary(_ args: [String]) {
    guard let subCmd = args.first else {
        print("Usage: trnscrb glossary <list|add|remove|train> [args]")
        return
    }
    switch subCmd {
    case "list":
        cmdGlossaryList()
    case "add":
        let rest = Array(args.dropFirst())
        cmdGlossaryAdd(rest)
    case "remove":
        // dropFirst: args still carries the subcommand itself.
        guard let term = args.dropFirst().first(where: { !$0.hasPrefix("-") }) else {
            err("glossary remove <term>"); return
        }
        cmdGlossaryRemove(term)
    case "train":
        guard let term = args.dropFirst().first(where: { !$0.hasPrefix("-") }) else {
            err("glossary train <term>"); return
        }
        cmdGlossaryTrain(term)
    default:
        err("glossary <list|add|remove|train>")
    }
}

private func cmdGlossaryList() {
    let entries = glossaryLoad()
    if entries.isEmpty {
        print("Glossary is empty. Add a term with `trnscrb glossary add <term>`.")
        return
    }
    for entry in entries {
        let term = entry["term"] as? String ?? ""
        let aliases = (entry["aliases"] as? [String] ?? []).joined(separator: ", ")
        if !aliases.isEmpty {
            print("\(term)  (aliases: \(aliases))")
        } else {
            print(term)
        }
    }
}

private func cmdGlossaryAdd(_ args: [String]) {
    var term: String? = nil
    var aliases: [String] = []
    var i = 0
    while i < args.count {
        if args[i] == "--alias" {
            i += 1
            if i < args.count { aliases.append(args[i]) }
        } else if term == nil {
            term = args[i]
        }
        i += 1
    }
    guard let t = term else { err("glossary add <term> [--alias alias...]"); return }
    let entries = glossaryAddTerms([["term": t, "aliases": aliases] as [String: Any]])
    print("Added '\(t)'. Glossary now has \(entries.count) term(s).")
}

private func cmdGlossaryRemove(_ term: String) {
    if glossaryRemoveTerm(term) {
        print("Removed '\(term)'.")
    } else {
        print("'\(term)' was not in the glossary.")
    }
}

private func cmdGlossaryTrain(_ term: String) {
    guard let transcriber = resolveTranscriber() else {
        err("Whisper model not found.")
        return
    }

    print("Say ``\(term)`` now (press Enter when done)…")
    let recorder = Recorder()
    do { try recorder.start() } catch {
        err("Could not start recording: \(error)")
        return
    }
    _ = readLine()
    guard let audioPath = recorder.stop() else {
        err("No audio captured.")
        return
    }
    guard wavDuration(audioPath) >= 0.5 else {
        try? FileManager.default.removeItem(at: audioPath)
        err("No audio captured.")
        return
    }

    let result: ASRResult
    do {
        result = try transcriber.transcribe(
            wavPath: audioPath.path, sampleRate: 16000, beamSize: 5,
            language: nil, initialPrompt: nil)
    } catch {
        err("Transcription failed: \(error)")
        return
    }

    let heard = Transcript.cleanFillerWords(Dictation.plainText(segments: result.segments))
        .trimmingCharacters(in: .whitespacesAndNewlines)
    guard !heard.isEmpty else {
        err("No speech detected.")
        return
    }

    let entries = glossaryAddTerms([["term": term, "aliases": [heard]] as [String: Any]])
    print("Trained '\(term)' ← ``\(heard)``. Glossary now has \(entries.count) term(s).")
}

// MARK: - ptt

private func cmdPtt(_ args: [String]) {
    guard let subCmd = args.first else {
        print("Usage: trnscrb ptt <check>")
        return
    }
    switch subCmd {
    case "check":
        cmdPttCheck()
    default:
        err("ptt <check>")
    }
}

private func cmdPttCheck() {
    let spec = (Settings.get("dictation_ptt_key")?.string ?? "")
        .trimmingCharacters(in: .whitespaces)
    guard !spec.isEmpty, let key = parsePTTKey(spec) else {
        print("PTT is off — set a combo first: `trnscrb config set dictation_ptt_key ctrl+shift+k`")
        exit(1)
    }

    guard Storage.readAppState() != nil else {
        print("The app is not running — start it first: `trnscrb start`")
        exit(1)
    }

    let display = displaySpec(keyCode: key.keyCode, flags: key.flags)
    let nonce = String(UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "").prefix(8))
    Storage.writePTTCheckRequest(nonce: nonce)

    print("Arming the self-test (the app picks it up within ~5s)…")
    func selftest() -> [String: JSONValue] {
        guard let state = Storage.readAppState(),
              let ptt = state["ptt"]?.object,
              let st = ptt["selftest"]?.object else { return [:] }
        return st
    }

    // The app's top-level `armed` also reflects the Input Monitoring grant;
    // the selftest's own flag only says a window was opened. Requiring both
    // keeps a missing grant from looking like "waiting for a keypress".
    func appArmed() -> Bool {
        Storage.readAppState()?["ptt"]?["armed"]?.bool == true
    }

    var st: [String: JSONValue] = [:]
    var armed = false
    let armDeadline = Date().addingTimeInterval(20)
    while Date() < armDeadline {
        st = selftest()
        if st["nonce"]?.string == nonce,
           (st["armed"]?.bool == true || st["result"]?.string != nil) {
            armed = st["armed"]?.bool == true && appArmed()
            break
        }
        Thread.sleep(forTimeInterval: 0.25)
    }
    guard armed else {
        let detail = st["detail"]?.string
            ?? "the app never armed the self-test — is `trnscrb status` healthy?"
        print("✗ TAP NOT ARMED — \(detail)")
        if st["listen_access"]?.bool == false || st["detail"]?.string?.contains("Input Monitoring") == true {
            print("")
            print("  Open: System Settings → Privacy & Security → Input Monitoring")
            print("  Then enable Trnscrb and re-run `trnscrb ptt check`.")
            print("  (`open \"x-apple.systempreferences:com.apple.preference.security?Privacy_ListenEvent\"`)")
        }
        exit(1)
    }

    print("Hold \(display) once now — release when done (15s window).")
    st = [:]
    let pressDeadline = Date().addingTimeInterval(20)
    while Date() < pressDeadline {
        st = selftest()
        if st["nonce"]?.string == nonce, st["result"]?.string != nil { break }
        Thread.sleep(forTimeInterval: 0.25)
    }
    guard st["nonce"]?.string == nonce, let result = st["result"]?.string else {
        print("✗ NO VERDICT — the app stopped publishing (restarted mid-check?); retry.")
        exit(1)
    }

    let verdict: (String, String)
    switch result {
    case "pass":
        verdict = ("PASS", "the combo fired — tap alive, \(display) seen, dictation would start.")
    case "modifiers_missing":
        verdict = ("FAIL", "the tap saw the key but the modifiers never completed \(display). "
            + "Hold the full combo as one press (modifiers first).")
    case "no_event":
        verdict = ("FAIL", "no key event reached the tap — check System Settings → Privacy "
            + "& Security → Input Monitoring (grant Trnscrb), then retry; "
            + "`trnscrb doctor` checks the grant.")
    default:
        verdict = ("?", st["detail"]?.string ?? "\(st)")
    }
    print("\(verdict.0 == "PASS" ? "✓" : "✗") \(verdict.0) — \(verdict.1)")
    exit(verdict.0 == "PASS" ? 0 : 1)
}

// MARK: - spec

/// The UI spec is the visual contract both shells render. `spec` is the
/// parity anchor: it prints the canonical JSON (what the shells read), can
/// refresh the on-disk copy, and can assert a committed file still matches
/// the in-code default so a shell cannot drift from the other.
private func cmdSpec(_ args: [String]) {
    var write = false
    var asDefault = false
    var checkPath: String?

    for arg in args {
        if arg == "--check" { continue } // its path is handled after the loop
        switch arg {
        case "--write":
            write = true
        case "--default":
            asDefault = true
        case let a where a.hasPrefix("--check="):
            checkPath = String(a.dropFirst("--check=".count))
        default:
            if checkPath == nil {
                checkPath = arg
            } else {
                err("Unknown spec option '\(arg)'. Usage: trnscrb spec [--write|--default|--check <file>]")
            }
        }
    }
    // `--check <file>`: the bare positional after the flag.
    if checkPath == nil, let idx = args.firstIndex(of: "--check"), idx + 1 < args.count {
        checkPath = args[idx + 1]
    }

    if let checkPath {
        let current: String
        do {
            current = try String(contentsOfFile: checkPath, encoding: .utf8)
        } catch {
            err("Cannot read \(checkPath): \(error.localizedDescription)")
        }
        // Compare semantically: decode the file and equate against the in-code
        // default, so key order and whitespace differences don't false-positive.
        guard let fileData = current.data(using: .utf8),
              let fileSpec = try? JSONDecoder().decode(UISpec.self, from: fileData) else {
            err("\(checkPath) is not a valid ui-spec.json")
        }
        if fileSpec == UISpec.default {
            print("ok: \(checkPath) matches the in-code UISpec.default")
            exit(0)
        } else {
            printErr("drift: \(checkPath) differs from the in-code UISpec.default")
            printErr("  regenerate with: trnscrb spec --write  (then re-run this check)")
            exit(1)
        }
    }

    if write {
        // Explicit regeneration: overwrite. (The daemon's writeIfMissing
        // keeps a user-customised spec in place.)
        let url = StoragePaths.standard.configDir.appendingPathComponent("ui-spec.json")
        try? FileManager.default.createDirectory(
            at: StoragePaths.standard.configDir, withIntermediateDirectories: true)
        do {
            try UISpec.default.json.write(to: url, atomically: true, encoding: .utf8)
            print("wrote \(url.path)")
        } catch {
            err("ui-spec write: \(error.localizedDescription)")
        }
        return
    }

    print(asDefault ? UISpec.default.json : UISpec.load().json)
}

// MARK: - browser

/// Meet-extension installer: registers the Trnscrb native host with every
/// supported browser (Chromium family + Firefox) and prints how to load the
/// unpacked extension. The extension itself (browser/extension) stays under
/// the user's control — we only write the native-host registration, the one
/// piece each browser must find on disk. Safari has no native messaging, so
/// it uses the loopback HTTP control page instead (`browser meet`).
private func cmdBrowser(_ args: [String]) {
    switch args.first ?? "help" {
    case "install": browserInstall()
    case "uninstall": browserUninstall()
    case "test": browserTest()
    case "meet": browserMeet()
    default:
        print("""
        browser <sub>            Meet extension + native host (Google Meet recording)
          install               Register the Trnscrb native host with all supported
                                browsers (Chrome, Edge, Brave, Opera, Firefox)
          meet                  Print the loopback Meet-control URL (Safari + fallback)
          test                  Self-check the host's frame protocol (no browser needed)
          uninstall             Remove the Trnscrb native host registration
        """)
    }
}

/// Every browser the Trnscrb Meet extension can control. All of these speak
/// the WebExtension `runtime.connectNative` protocol, so the *same* host
/// binary serves them all — the only difference is where each browser looks
/// for the host-manifest JSON and how the extension is identified:
///   Chromium browsers: manifest in the browser's own `NativeMessagingHosts`
///     dir; allowed by `allowed_origins` (the loaded extension's 32-char id).
///   Firefox: manifest in the shared Mozilla `NativeMessagingHosts` dir;
///     allowed by `allowed_extensions` (the add-on id from the manifest's
///     `browser_specific_settings.gecko.id`).
/// The manifest filename must be `<host name>.json` on every engine.
/// Safari has no native-messaging API at all — it uses the loopback HTTP
/// control page (see `trnscrb browser meet` / the server's `GET /meet`).
private struct BrowserTarget {
    let label: String
    let engine: Engine
    /// Home-relative path of this browser's native-host manifest dir.
    let hostDir: String
    enum Engine { case chromium, gecko }
    var hostDirURL: URL {
        URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(hostDir)
    }
    #if os(macOS)
    static let all: [BrowserTarget] = [
        BrowserTarget(label: "Chrome",  engine: .chromium, hostDir: "Library/Application Support/Google/Chrome/NativeMessagingHosts"),
        BrowserTarget(label: "Edge",    engine: .chromium, hostDir: "Library/Application Support/Microsoft Edge/NativeMessagingHosts"),
        BrowserTarget(label: "Brave",   engine: .chromium, hostDir: "Library/Application Support/BraveSoftware/Brave-Browser/NativeMessagingHosts"),
        BrowserTarget(label: "Opera",   engine: .chromium, hostDir: "Library/Application Support/Opera/NativeMessagingHosts"),
        BrowserTarget(label: "Firefox", engine: .gecko,    hostDir: "Library/Application Support/Mozilla/NativeMessagingHosts"),
    ]
    #else
    static let all: [BrowserTarget] = [
        BrowserTarget(label: "Chrome",   engine: .chromium, hostDir: ".config/google-chrome/NativeMessagingHosts"),
        BrowserTarget(label: "Chromium", engine: .chromium, hostDir: ".config/chromium/NativeMessagingHosts"),
        BrowserTarget(label: "Edge",     engine: .chromium, hostDir: ".config/microsoft-edge/NativeMessagingHosts"),
        BrowserTarget(label: "Brave",    engine: .chromium, hostDir: ".config/BraveSoftware/Brave-Browser/NativeMessagingHosts"),
        BrowserTarget(label: "Opera",    engine: .chromium, hostDir: ".config/opera/NativeMessagingHosts"),
        BrowserTarget(label: "Firefox",  engine: .gecko,    hostDir: ".mozilla/native-messaging-hosts"),
    ]
    #endif
}

private func resolveBrowserHostBinary() -> URL? {
    // Installed locations (packagers put the host next to the other binaries)
    // first, then this repo's dev build, then PATH.
    let candidates: [URL] = [
        URL(fileURLWithPath: "/usr/local/bin/trnscrb-browser-host"),
        URL(fileURLWithPath: "/opt/homebrew/bin/trnscrb-browser-host"),
        URL(fileURLWithPath: "\(NSHomeDirectory())/.local/bin/trnscrb-browser-host"),
        URL(fileURLWithPath: "swift/.build/release/trnscrb-browser-host"),
        URL(fileURLWithPath: "swift/.build/debug/trnscrb-browser-host"),
    ]
    for candidate in candidates where FileManager.default.isExecutableFile(atPath: candidate.path) {
        return candidate
    }
    if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
        for dir in pathEnv.split(separator: ":") {
            let candidate = URL(fileURLWithPath: String(dir))
                .appendingPathComponent("trnscrb-browser-host")
            if FileManager.default.isExecutableFile(atPath: candidate.path) {
                return candidate
            }
        }
    }
    return nil
}

/// The host-manifest.json template, found in this order:
///   1. next to a Homebrew-installed trnscrb  (<prefix>/share/trnscrb/)
///   2. in the dev checkout running the CLI    (./browser/host-manifest.json)
/// The native-host manifest *template* for an engine, found in this order:
///   1. next to a Homebrew-installed trnscrb  (<prefix>/share/trnscrb/)
///   2. in the dev checkout running the CLI    (./browser/host-manifest.json)
/// The Chromium and Gecko templates are the two files `browser/` ships;
/// they differ only in how they name the allowed extension (`allowed_origins`
/// vs `allowed_extensions`).
private func hostManifestTemplate(_ engine: BrowserTarget.Engine) -> URL? {
    let file: String
    switch engine {
    case .chromium: file = "host-manifest.json"
    case .gecko:    file = "host-manifest-gecko.json"
    }
    let execDir = URL(fileURLWithPath: CommandLine.arguments[0])
        .deletingLastPathComponent()
    let candidates = [
        // `trnscrb` (the CLI) and `trnscrb-browser-host` live in the same
        // bin/ dir for brew installs; the formula puts the templates in
        // share/trnscrb next to it.
        execDir.appendingPathComponent("../share/trnscrb/\(file)"),
        URL(fileURLWithPath: FileManager.default.currentDirectoryPath
            + "/browser/\(file)"),
    ]
    for candidate in candidates where FileManager.default.isReadableFile(atPath: candidate.path) {
        return candidate
    }
    return nil
}

/// The deterministic Chromium extension id, derived from the extension
/// manifest's `key` the same way Chrome does. Because the key is pinned in
/// the manifest, `trnscrb browser install` never has to ask for a pasted id
/// and registers the *same* id in every Chromium browser. Firefox identifies
/// the add-on by the explicit `browser_specific_settings.gecko.id` instead.
private func deterministicExtensionIDs() -> (chromium: String?, gecko: String?) {
    // The extension manifest lives next to the host-manifest templates.
    guard let templateDir = hostManifestTemplate(.chromium)?.deletingLastPathComponent()
        ?? hostManifestTemplate(.gecko)?.deletingLastPathComponent() else {
        return (nil, nil)
    }
    let manifestURL = templateDir.appendingPathComponent("extension/manifest.json")
    guard let data = try? Data(contentsOf: manifestURL),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    else { return (nil, nil) }
    // gecko id is explicit.
    var gecko: String? = nil
    if let bss = obj["browser_specific_settings"] as? [String: Any],
       let geckoObj = bss["gecko"] as? [String: Any],
       let id = geckoObj["id"] as? String {
        gecko = id
    }
    // chromium id = base36(int(sha1(pubkey_der)[0..<16], big)). The 16-byte
    // prefix is 128 bits, so this must not go through a 64-bit Int (it would
    // overflow/wrap and produce the wrong id). Use base36 over the big-endian
    // bytes directly.
    var chromium: String? = nil
    if let key = obj["key"] as? String,
       let der = Data(base64Encoded: key) {
        let digest = TrnscrbCore.SHA1.bytes(der)
        if digest.count >= 16 {
            let prefix = Array(digest[digest.startIndex..<(digest.startIndex + 16)])
            chromium = base36(prefix)
        }
    }
    return (chromium, gecko)
}

/// Big-endian byte array → base36 string (a, then b…z). Repeatedly divides by
/// 36 using byte-array long-division so it is correct for any width (the
/// Chromium id needs 128 bits, which does not fit a 64-bit Int).
private func base36(_ bytes: [UInt8]) -> String {
    let digits = Array("0123456789abcdefghijklmnopqrstuvwxyz")
    var value = bytes
    while value.count > 1, value.first == 0 { value.removeFirst() }
    if value.isEmpty || (value.count == 1 && value[0] == 0) { return "0" }
    var out: [Character] = []
    var n = value
    while n.count > 1 || n[n.count - 1] != 0 {
        var remainder: UInt32 = 0
        var quotient: [UInt8] = []
        for b in n {
            // running = (prev remainder << 8) | byte; max 35*256+255 < UInt32.max
            let running = (remainder << 8) | UInt32(b)
            quotient.append(UInt8(running / 36))
            remainder = running % 36
        }
        while quotient.count > 1, quotient.first == 0 { quotient.removeFirst() }
        out.append(digits[Int(remainder)])
        n = quotient
    }
    return String(out.reversed())
}

private func browserInstall() {
    guard let hostBinary = resolveBrowserHostBinary() else {
        err("""
        trnscrb-browser-host binary not found.
        Dev build:   cd swift && swift build -c release
                    (produces swift/.build/release/trnscrb-browser-host)
        """)
        return
    }
    let ids = deterministicExtensionIDs()
    guard let chromiumId = ids.chromium, !chromiumId.isEmpty else {
        err("""
        Could not derive the extension id from the manifest key.
        Re-run from the repo (browser/extension/manifest.json must be present).
        """)
        return
    }
    let geckoId = ids.gecko ?? "trnscrb-meeting@artback.org"

    // Give the unpacked extension a stable home: copying it out of
    // /opt/homebrew (which brew upgrades rewrite) keeps its loaded id — and
    // therefore the registered host — working across `brew upgrade`.
    let extensionDest = URL(fileURLWithPath: NSHomeDirectory())
        .appendingPathComponent(".local/share/trnscrb/browser-extension")
    if let template = hostManifestTemplate(.chromium) {
        // The extension folder sits next to host-manifest.json.
        let templateDir = template.deletingLastPathComponent()
        let extensionSource = templateDir.appendingPathComponent("extension")
        if FileManager.default.fileExists(atPath: extensionSource.path) {
            do {
                try FileManager.default.createDirectory(
                    at: extensionDest, withIntermediateDirectories: true)
                try FileManager.default
                    .copyItem(at: extensionSource, to: extensionDest)
                print("  ✓ extension copied to \(extensionDest.path)")
            } catch {
                print("  ⚠ could not copy the extension: \(error.localizedDescription)")
                print("    (load it from the folder it came from instead)")
            }
        }
    }

    // Write one host manifest into every browser's own NativeMessagingHosts
    // dir. The manifest filename must be the host's `name` (<name>.json).
    var installed: [String] = []
    for target in BrowserTarget.all {
        let manifestText: String
        if target.engine == .gecko {
            guard let template = hostManifestTemplate(.gecko),
                  var text = try? String(contentsOf: template, encoding: .utf8) else {
                print("  ⚠ \(target.label): host-manifest-gecko.json template not found, skipping")
                continue
            }
            text = text
                .replacingOccurrences(of: "TRNSCRB_HOST_PATH", with: hostBinary.path)
                .replacingOccurrences(of: "FIREFOX_EXTENSION_ID", with: geckoId)
            manifestText = text
        } else {
            guard let template = hostManifestTemplate(.chromium),
                  var text = try? String(contentsOf: template, encoding: .utf8) else {
                print("  ⚠ \(target.label): host-manifest.json template not found, skipping")
                continue
            }
            text = text
                .replacingOccurrences(of: "TRNSCRB_HOST_PATH", with: hostBinary.path)
                .replacingOccurrences(of: "CHROME_EXTENSION_ID", with: chromiumId)
            manifestText = text
        }
        let dir = target.hostDirURL
        do {
            try FileManager.default.createDirectory(
                at: dir, withIntermediateDirectories: true)
        } catch {
            print("  ⚠ \(target.label): could not create \(dir.path): \(error.localizedDescription), skipping")
            continue
        }
        let manifestURL = dir.appendingPathComponent("so.artback.trnscrb.meeting.json")
        do {
            try manifestText.write(to: manifestURL, atomically: true, encoding: .utf8)
            installed.append(target.label)
            print("  ✓ \(target.label) → \(manifestURL.path)")
        } catch {
            print("  ⚠ \(target.label): could not write \(manifestURL.path): \(error.localizedDescription)")
        }
    }

    if installed.isEmpty {
        err("No browser host manifests were written (no templates found?).")
    }

    print("""

    Native host registered for: \(installed.joined(separator: ", "))
      host binary: \(hostBinary.path)
      Chromium id: \(chromiumId)
      Firefox id:  \(geckoId)

    Load the extension in each browser you use (the id is deterministic —
    the same key in the manifest gives the same id everywhere):
      Chrome/Edge/Brave/Opera: <browser>://extensions → Developer mode →
        Load unpacked → pick \(extensionDest.path) (the stable copy made
        above, or the browser/extension folder of your checkout).
      Firefox: about:debugging → This Firefox → Load Temporary Add-on…
        → pick browser/extension/manifest.json (or the stable copy).

    To record: open a Google Meet tab, click the Trnscrb toolbar icon.
    First run needs macOS permission for the *host* binary:
      System Settings → Privacy & Security → Screen Recording
      (grant to trnscrb-browser-host). Without it the meeting records
      your mic only, not the other participants.

    Safari (no native messaging): use the loopback control page —
      trnscrb browser meet

    Self-check:  trnscrb browser test   (verifies the host speaks the
    native-messaging frame protocol)
    """)
}

/// The loopback Meet-control URL for browsers that can't speak native
/// messaging (chiefly Safari). The server's `GET /meet` page + meeting
/// control endpoints live on the same 127.0.0.1, token-auth'd HTTP server
/// as `trnscrb serve` (defaults 127.0.0.1:8765), so nothing new has to run.
private func browserMeet() {
    // `trnscrb serve` binds 127.0.0.1:8765 by default (it doesn't persist
    // host/port), and persists the auth token as `server_token`.
    let host = "127.0.0.1"
    let port = 8765
    let token = Settings.get("server_token")?.string ?? ""
    let url = "http://\(host):\(port)/meet"
    print("""
    Loopback Meet control (Safari + any browser):
      \(url)

    Start the server first (same one as `trnscrb serve`, on \(host):\(port)):
      trnscrb serve
    Then open the URL above in any browser (Safari included). No native
    messaging is involved — the page talks to the local Trnscrb server over
    127.0.0.1 and sends meeting start/stop commands.
    \(token.isEmpty ? "  (token not set yet — `trnscrb serve` generates one on first run)" : "  token: \(token)")
    """)
}

/// Self-check without Chrome: spawn the host and read its first frame.
/// The host emits `{"event":"connected"}` on startup and stays open until
/// stdin closes — so we verify the handshake (framing included), then close
/// the pipe and let it exit. Recording itself is not exercised (the real
/// path needs a live Meet tab + permissions).
private func browserTest() {
    guard let hostBinary = resolveBrowserHostBinary() else {
        err("trnscrb-browser-host not found (build it first: cd swift && swift build -c release).")
        return
    }
    print("spawning \(hostBinary.path) …")
    let process = Process()
    process.executableURL = hostBinary
    let stdinPipe = Pipe()
    let stdoutPipe = Pipe()
    process.standardInput = stdinPipe
    process.standardOutput = stdoutPipe
    process.standardError = FileHandle.standardError
    do {
        try process.run()
    } catch {
        err("could not spawn: \(error.localizedDescription)")
        return
    }

    // Read exactly one native-messaging frame: [4-byte LE length][payload].
    func readFrame() -> Data? {
        let handle = stdoutPipe.fileHandleForReading
        var lengthData = Data()
        while lengthData.count < 4 {
            let chunk = handle.availableData
            if chunk.isEmpty { return nil }
            lengthData.append(chunk)
        }
        let length = lengthData.withUnsafeBytes {
            Int(UInt32(littleEndian: $0.loadUnaligned(fromByteOffset: 0, as: UInt32.self)))
        }
        guard length > 0 else { return nil }
        var payload = Data()
        while payload.count < length {
            let chunk = handle.availableData
            if chunk.isEmpty { return nil }
            payload.append(chunk)
        }
        return payload
    }

    let deadline = Date().addingTimeInterval(10)
    var connected = false
    while Date() < deadline, !connected {
        if let frame = readFrame(),
           let obj = try? JSONSerialization.jsonObject(with: frame) as? [String: Any] {
            if obj["event"] as? String == "connected" {
                connected = true
                print("  ✓ host responded with {event: connected}")
            }
        }
        if !connected { usleep(10_000) }
    }

    // Close stdin so the host's read-loop exits (EOF) and it terminates.
    try? stdinPipe.fileHandleForWriting.close()
    if connected {
        process.waitUntilExit()
        print("  ✓ host exited cleanly after stdin close")
        print("\nhost OK. To use: `trnscrb browser install`, then load the")
        print("extension and click the toolbar icon on a Meet tab.")
    } else {
        err("no connected event within 10 s — host protocol check failed")
        process.terminate()
    }
}

private func browserUninstall() {
    // Remove the host manifest from every browser's dir (idempotent).
    for target in BrowserTarget.all {
        let manifestURL = target.hostDirURL
            .appendingPathComponent("so.artback.trnscrb.meeting.json")
        do {
            try FileManager.default.removeItem(at: manifestURL)
            print("Removed \(manifestURL.path)")
        } catch {
            print("No registration found for \(target.label) at \(manifestURL.path)")
        }
    }
    print("Unpack the extension again or delete it from <browser>://extensions / about:debugging.")
}

// MARK: - Entry point

main()