#if os(macOS)
import AppKit
import CoreGraphics
import EventKit
import Foundation
import UserNotifications
import TrnscrbCore
import TrnscrbCT2
import TrnscrbObjC

/// macOS menu bar app entry point.
///
/// States:
///   idle         — mic icon, Start enabled, Stop disabled
///   recording    — filled mic icon + elapsed title, Stop enabled
///   transcribing — waveform icon, all actions disabled
@main
struct TrnscrbMenuApp {
    static func main() {
        if CommandLine.arguments.contains("--selftest")
            || ProcessInfo.processInfo.environment["TRNSCRB_SELFTEST"] != nil {
            exit(Self.selftest())
        }
        installUncaughtExceptionHandler()
        let app = TrnscrbApplication()
        app.run()
    }

    /// An uncaught Objective-C exception must never silently suspend a
    /// thread — log it (name, reason, stack) and terminate so it shows up
    /// in the logs instead of vanishing into HIServices' exception
    /// machinery.
    private static func installUncaughtExceptionHandler() {
        NSSetUncaughtExceptionHandler { ex in
            let lines = [
                "UNCAUGHT OBJC EXCEPTION: \(ex.name)",
                "reason: \(ex.reason ?? "")",
            ] + ex.callStackSymbols
            let text = lines.joined(separator: "\n") + "\n"
            FileHandle.standardError.write(Data(text.utf8))
            let url = URL(fileURLWithPath: NSHomeDirectory())
                .appendingPathComponent("Library/Logs/trnscrb-uncaught.log")
            try? text.write(to: url, atomically: true, encoding: .utf8)
            exit(13)
        }
    }

    /// Synchronous diagnostics — the model bootstrap + warm-up + backlog
    /// path on the main thread, so an uncaught exception prints to the
    /// terminal instead of being swallowed by a background thread.
    /// Parity with the Python app's `trnscrb doctor` for the Swift build.
    private static func selftest() -> Int32 {
        var storage = StoragePaths.standard
        // Optional isolated test target: transcribe a scratch notes dir
        // without touching the real one. Config dir stays standard so the
        // model store still resolves (no download triggered).
        if let notesOverride = ProcessInfo.processInfo.environment["TRNSCRB_NOTES_DIR"] {
            storage = StoragePaths(
                notesDir: URL(fileURLWithPath: notesOverride),
                configDir: StoragePaths.standard.configDir
            )
        }
        let size = Settings.get("model_size")?.string ?? "small"
        var dir = ModelBootstrap.resolveWhisperModelDir(size: size, storage)
        if dir == nil {
            do {
                dir = try ModelBootstrap.downloadWhisperModel(
                    size: size, storage, token: Settings.readHFToken())
                print("downloaded whisper \(size)")
            } catch {
                print("whisper download failed: \(error)")
                return 2
            }
        }
        guard let dir else {
            print("whisper model not found (size \(size))")
            return 2
        }
        print("whisper model: \(dir.path)")

        let transcriber = CT2Transcriber()
        do {
            try transcriber.load(modelPath: dir.path, device: "cpu")
            print("ctranslate2 model loaded")
        } catch {
            print("ctranslate2 load failed: \(error)")
            return 3
        }

        if ModelBootstrap.hasDiarizationModels(storage) {
            let d = ONNXDiarizer(modelDir: ModelBootstrap.diarizationDir(storage))
            print("diarization: \(d.isAvailable ? "available" : "model present but failed to load")")
        } else {
            print("diarization: no ONNX models (run swift/Scripts/export_onnx_models.py)")
        }

        let cluster = Settings.get("cluster_voices")?.bool ?? false
        let written = processPending(backend: transcriber, clusterVoices: cluster, paths: storage)
        print("backlog: \(written.count) transcript(s) written")
        return 0
    }
}

// MARK: - Application delegate

final class TrnscrbApplication: NSObject, NSApplicationDelegate, @unchecked Sendable {
    // Core services
    private let logger = TrnscrbLog.shared
    private let storage = StoragePaths.standard
    private let transcriber = CT2Transcriber()
    private let dictationTranscriber = CT2Transcriber()
    private let diarizer: DiarizerBackend
    private let statusItem: NSStatusItem

    /// Serializes transcribe calls: the CT2 shim holds one global model
    /// handle, and a meeting stop must never transcribe under an active
    /// dictation (or vice versa) on two threads.
    private let transcribeLock = NSLock()

    // MARK: State

    private enum State { case idle, recording, transcribing }
    private var state: State = .idle

    /// Meeting recording.
    private var meetingRecorder: Recorder?
    private var meetingName = ""
    private var startedAt: Date?
    private var durationTimer: Timer?

    /// Dictation. Mutually exclusive with a meeting: the guards below refuse
    /// a second capture, mirroring the Python app's shared recorder field.
    private var dictationRecorder: Recorder?
    private var dictationMode: DictationPreset?
    private var dictationSaveNote = true
    private var dictationStartedAt: Date?
    private let dictationWatchdogStop = StopFlag()
    private let dictationHUD = DictationHUD()
    /// Streaming recogniser for dictation; nil when Speech is unavailable.
    private var liveSpeech: LiveSpeechRecognizer?
    /// What live typing has already put in the focused field, so the next
    /// hypothesis only types the difference.
    private var liveTyped = ""
    /// Clipboard contents to put back after a live dictation.
    private var clipboardBeforeDictation: String?
    private let liveTypeQueue = DispatchQueue(label: "trnscrb.live-type")
    private var signalSources: [DispatchSourceSignal] = []

    /// PTT (push-to-talk).
    private var pttMonitor: PTTMonitor?
    private var pttCapture: PTTCapture?
    private var pttUserDisabled = false
    private var pttTimer: Timer?
    private var pttNoPermissionNotified = false
    /// The combo the current monitor was armed with, so a setting change
    /// re-arms instead of silently keeping the old key.
    private var pttArmedSpec: String?
    /// Whether the tap was built while the Input Monitoring grant was present.
    private var pttArmedWithAccess = false
    /// PTT released before the recorder finished priming.
    private var pttStopPending = false
    /// A liveness probe was posted on the previous PTT tick; the verdict
    /// (did it land?) is due the next tick.
    private var pttProbeInFlight = false
    /// Press state carried across a stalled-tap rebuild, so the next
    /// release still stops the dictation.
    private var pttStallCarry: (holding: Bool, started: Bool)?
    /// Unix time of the last stalled-tap rebuild — a second rebuild for
    /// the same press is churn; the max-duration watchdog is the backstop.
    private var pttLastStallRebuild: TimeInterval = 0

    /// Auto-transcribe watcher (simplified MicWatcher).
    private enum WatcherMode { case off, primed, meeting }
    private var watcherMode: WatcherMode = .off
    private var autoRecord = false
    private var watcherTimer: Timer?
    private var watcherWarmingSince: Date?
    private var watcherLastSpeech: Date?
    private var watcherPrimedSince: Date?

    /// Set by the watcher's quiet-stop before it calls the meeting stop, so a
    /// short blip under the minimum length is discarded rather than
    /// transcribed into a fake meeting file.
    private var stopWasAutoQuiet = false

    // MARK: Menu items

    private var menu: NSMenu?
    private var startItem: NSMenuItem?
    private var stopItem: NSMenuItem?
    private var autoItem: NSMenuItem?
    private var summaryItem: NSMenuItem?
    private var integrateItem: NSMenuItem?
    private var bookmarkItem: NSMenuItem?
    private var dictAutostopItem: NSMenuItem?
    private var stopDictItem: NSMenuItem?
    private var pttItem: NSMenuItem?
    private var voicesItem: NSMenuItem?
    private var openLatestItem: NSMenuItem?
    private var healthItem: NSMenuItem?

    private var calendarCache: (title: String?, at: Date)?

    // MARK: Init

    override init() {
        self.diarizer = Self.makeDiarizer()
        self.statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        super.init()
        statusItem.button?.image = NSImage(systemSymbolName: "mic", accessibilityDescription: "Trnscrb")
    }

    func run() {
        let app = NSApplication.shared
        app.delegate = self
        createMenu()
        app.run()
    }

    // MARK: NSApplicationDelegate

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
        installSignalHandlers()
        // A tap object is created without the grant but never delivers an
        // event. Asking once registers the app in System Settings →
        // Input Monitoring so it can actually be enabled there.
        if !CGPreflightListenEventAccess() {
            _ = CGRequestListenEventAccess()
        }
        if !Paste.isTrusted() {
            _ = Paste.requestTrust()
        }
        if LiveSpeechRecognizer.authorizationStatus == .notDetermined {
            LiveSpeechRecognizer.requestAuthorization()
        }
        startup()
    }

    /// CLI control surface: `trnscrb toggle` (SIGUSR1) and
    /// `trnscrb dictate` / `dictation start|stop` (SIGUSR2). Without these
    /// the signals killed nothing but also did nothing — the commands
    /// silently had no effect.
    private func installSignalHandlers() {
        signal(SIGUSR1, SIG_IGN)
        signal(SIGUSR2, SIG_IGN)

        let toggle = DispatchSource.makeSignalSource(signal: SIGUSR1, queue: .main)
        toggle.setEventHandler { [weak self] in
            self?.toggleRecordingFromCLI()
        }
        toggle.resume()
        signalSources.append(toggle)

        let dictation = DispatchSource.makeSignalSource(signal: SIGUSR2, queue: .main)
        dictation.setEventHandler { [weak self] in
            self?.toggleDictationFromCLI()
        }
        dictation.resume()
        signalSources.append(dictation)
    }

    private func toggleRecordingFromCLI() {
        if state == .recording {
            stopRecording(nil)
        } else if dictationMode == nil {
            startRecording(nil)
        }
    }

    private func toggleDictationFromCLI() {
        if dictationMode != nil {
            stopDictation(nil)
            return
        }
        let request = Storage.takeDictationStartRequest()
        let preset = DictationPreset(rawValue: request?["preset"]?.string ?? "") ?? .message
        let saveNote = request?["save_note"]?.bool ?? true
        if !startDictation(preset: preset) {
            logger.warning("CLI dictation start refused (state=\(String(describing: state)))")
        } else if !saveNote {
            dictationSaveNote = false
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        shutdown()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        false
    }

    // MARK: Startup / shutdown

    private func startup() {
        logger.info("trnscrb (Swift) starting")

        recoverOrphanedRecordings()
        Storage.clearLiveSession(paths: storage)
        Storage.finalizeOrphanedLiveMarkers(paths: storage)
        Storage.ensureNotesDir(storage)
        Storage.applyRetention(storage)
        _ = noteStart(storage)

        // A recovered restart loop must stop being reported once the app has
        // been up long enough to be healthy.
        Timer.scheduledTimer(withTimeInterval: HEALTHY_UPTIME_SECS, repeats: false) { [weak self] _ in
            guard let self else { return }
            noteHealthyUptime(self.storage)
            clearStarts(self.storage)
            self.logger.info("Health: startup marked OK after \(Int(HEALTHY_UPTIME_SECS))s")
        }

        if Settings.get("auto_record")?.bool == true {
            autoRecord = true
            autoItem?.title = "Auto-transcribe: On ✓"
            startWatcher()
        }
        if Settings.get("auto_enrich")?.bool == true {
            summaryItem?.title = "Meeting summary: On ✓"
        }
        if Settings.get("auto_integrate")?.bool == true {
            integrateItem?.title = "Auto-integrate notes: On ✓"
        }
        if Settings.get("dictation_auto_stop")?.bool == false {
            dictAutostopItem?.title = "Auto-stop on silence: Off"
        }

        startPTTTimer()
        warmupModels()

        if Bundle.main.bundleIdentifier != nil {
            UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
        }
        updateState()
    }

    private func shutdown() {
        shutdownCalled = true
        watcherTimer?.invalidate()
        pttTimer?.invalidate()
        durationTimer?.invalidate()
        pttMonitor?.stop()
        pttMonitor = nil
        pttCapture?.stop()
        pttCapture = nil
        dictationWatchdogStop.set()

        // Never discard a live recording: preserve the audio so the next
        // startup's backlog pass can transcribe it.
        if state == .recording, let rec = meetingRecorder {
            if let wav = rec.stop() {
                let started = startedAt ?? Date()
                Storage.preserveAudio(wav, meetingName: meetingName, startedAt: started,
                                      reason: "App quit during recording", paths: storage)
            }
            Storage.clearLiveSession(paths: storage)
            logger.warning("Shutdown: preserved live recording")
        }
        if let rec = dictationRecorder {
            if let wav = rec.stop() {
                Storage.preserveAudio(wav, meetingName: "dictation",
                                      startedAt: dictationStartedAt ?? Date(),
                                      reason: "App quit during dictation", paths: storage)
            }
        }
    }

    /// Rescue recordings left behind by a crash, kill, or logout. Orphaned
    /// temp WAVs are repaired and moved into the notes folder rather than
    /// deleted — audio is the one thing that cannot be regenerated.
    private func recoverOrphanedRecordings() {
        let tmp = URL(fileURLWithPath: NSTemporaryDirectory())
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: tmp, includingPropertiesForKeys: [.contentModificationDateKey, .fileSizeKey]
        ) else { return }

        let now = Date()
        let minBytes = Int64(44 + 20 * 16_000 * 2)  // 20 s of 16-bit mono
        for f in entries where f.lastPathComponent.hasPrefix("trnscrb-") && f.pathExtension == "wav" {
            guard let mtime = (try? f.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
            else { continue }
            if now.timeIntervalSince(mtime) < 120 { continue }  // possibly still being written
            let size = (try? f.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
            if size < minBytes {
                try? FileManager.default.removeItem(at: f)
                continue
            }
            _ = try? finalizeWavHeader(f)
            let df = DateFormatter()
            df.dateFormat = "yyyy-MM-dd_HH-mm-ss"
            df.locale = Locale(identifier: "en_US_POSIX")
            df.timeZone = .current
            let dest = storage.notesDir.appendingPathComponent("\(df.string(from: mtime))_recovered-recording.wav")
            do {
                try FileManager.default.moveItem(at: f, to: dest)
                logger.warning("Recovered interrupted recording: \(dest.lastPathComponent) — transcribe with `trnscrb transcribe`")
            } catch {
                logger.error("Could not recover orphaned recording \(f.lastPathComponent): \(error)")
            }
        }
    }

    /// Warm the transcription model (background thread) so the cold load stays
    /// off the critical path, then retry any preserved audio left un-transcribed
    /// by an earlier run.
    private func warmupModels() {
        let thread = Thread { [weak self] in
            guard let self else { return }
            self.logger.debug("warmup: thread started")
            // ScreenCaptureKit (and friends) can throw Objective-C exceptions
            // that Swift cannot catch; on a non-main thread the system swallows
            // them silently and suspends the thread. Run the whole warm-up in
            // a real @try/@catch so a thrown exception lands in the log.
            // The catcher takes C function pointers (no captures), so `self` crosses
// the boundary as an opaque pointer; the enclosing thread closure keeps
// self alive for the whole synchronous call.
            let selfPtr = Unmanaged.passUnretained(self).toOpaque()
            let caught = trnscrb_catch_objc(
                { ctx in
                    let me = Unmanaged<TrnscrbApplication>.fromOpaque(ctx!).takeUnretainedValue()
                    me.runWarmup()
                },
                selfPtr,
                { ctx, name, reason in
                    let me = Unmanaged<TrnscrbApplication>.fromOpaque(ctx!).takeUnretainedValue()
                    let n = name.map { String(cString: $0) } ?? "nil"
                    let r = reason.map { String(cString: $0) } ?? "nil"
                    me.logger.error("UNCAUGHT OBJC EXCEPTION in warmup: \(n) — \(r)")
                    _ = recordFailure(
                        HEALTH_TRANSCRIPTION,
                        error: TranscriberError.unavailable(
                            "objc exception in warmup: \(n) \(r)"
                        ),
                        meeting: "startup",
                        me.storage
                    )
                },
                selfPtr
            )
            self.logger.debug("warmup: thread finished (caughtException=\(caught))")
        }
        thread.name = "trnscrb-warmup"
        thread.qualityOfService = .utility
        thread.start()
    }

    /// The warm-up work itself: resolve the model, load CT2, process backlog.
    private func runWarmup() {
            let size = Settings.get("model_size")?.string ?? "small"
            var dir = Self.whisperModelDir()
            self.logger.debug("warmup: model dir resolved: \(dir?.path ?? "nil")")
            if dir == nil {
                // Self-sufficient bootstrap: download the CT2 model from
                // Hugging Face when neither app has populated the store.
                self.logger.info("Whisper model not found — downloading \(size)")
                do {
                    dir = try ModelBootstrap.downloadWhisperModel(
                        size: size, self.storage, token: Settings.readHFToken()
                    )
                } catch {
                    self.logger.error("Whisper model download failed: \(error)")
                    _ = recordFailure(
                        HEALTH_TRANSCRIPTION,
                        error: TranscriberError.unavailable("whisper model download failed"),
                        meeting: "startup",
                        self.storage
                    )
                    return
                }
            }
            guard let dir else { return }
            do {
                self.logger.debug("warmup: loading CT2 model")
                try self.transcriber.load(modelPath: dir.path, device: "cpu")
                self.logger.debug("warmup: CT2 model loaded")
                self.logger.info("Transcription model loaded: \(dir.lastPathComponent)")
                // Preload the fast dictation model so the first note does not
                // pay for a load.
                if let fastDir = Self.dictationModelDir() {
                    try? self.dictationTranscriber.load(modelPath: fastDir.path, device: "cpu")
                    self.logger.info("Dictation model loaded: \(fastDir.lastPathComponent)")
                }
                _ = recordOk(HEALTH_TRANSCRIPTION, detail: dir.lastPathComponent,
                                meeting: "startup", self.storage)
                let cluster = Settings.get("cluster_voices")?.bool ?? false
                self.logger.debug("warmup: processing backlog")
                _ = processPending(
                    backend: self.transcriber,
                    clusterVoices: cluster,
                    paths: self.storage
                )
                self.logger.debug("warmup: backlog processed")
            } catch {
                self.logger.error("Model warm-up failed: \(error)")
                _ = recordFailure(HEALTH_TRANSCRIPTION, error: error,
                                     meeting: "startup", self.storage)
            }
    }

    /// Resolve the CT2 Whisper model dir: the Swift-owned download first, then
/// the shared HF hub cache (which the Python app may have populated).
private static func whisperModelDir(size: String? = nil) -> URL? {
        let chosen = size ?? Settings.get("model_size")?.string ?? "small"
        return ModelBootstrap.resolveWhisperModelDir(size: chosen, StoragePaths.standard)
    }

    /// The model used for dictation. Dictation is interactive — a sentence
    /// lands at the cursor — so it defaults to the smallest model, which
    /// decodes in well under a second; meetings keep `model_size`.
    private static func dictationModelDir() -> URL? {
        let size = Settings.get("dictation_model_size")?.string ?? "tiny"
        if size == (Settings.get("model_size")?.string ?? "small") { return nil }
        return whisperModelDir(size: size)
    }

    private static func makeDiarizer() -> DiarizerBackend {
        let dir = ModelBootstrap.diarizationDir()
        if ModelBootstrap.hasDiarizationModels() {
            return ONNXDiarizer(modelDir: dir)
        }
        return NoopDiarizer()
    }

    // MARK: Menu

    private func createMenu() {
        let menu = NSMenu()
        menu.autoenablesItems = false

        startItem = menu.addItem(withTitle: "Start Transcribing",
                                 action: #selector(startRecording(_:)), keyEquivalent: "")
        startItem?.target = self
        stopItem = menu.addItem(withTitle: "Stop Transcribing",
                                action: #selector(stopRecording(_:)), keyEquivalent: "")
        stopItem?.target = self
        menu.addItem(.separator())

        autoItem = menu.addItem(withTitle: "Auto-transcribe: Off",
                                action: #selector(toggleAutoRecord(_:)), keyEquivalent: "")
        autoItem?.target = self
        summaryItem = menu.addItem(withTitle: "Meeting summary: Off",
                                   action: #selector(toggleSummary(_:)), keyEquivalent: "")
        summaryItem?.target = self
        integrateItem = menu.addItem(withTitle: "Auto-integrate notes: Off",
                                     action: #selector(toggleIntegrate(_:)), keyEquivalent: "")
        integrateItem?.target = self

        bookmarkItem = menu.addItem(withTitle: "Bookmark This Moment",
                                    action: #selector(addBookmark(_:)), keyEquivalent: "")
        bookmarkItem?.target = self

        // Dictation submenu
        let dictMenu = NSMenu()
        dictMenu.autoenablesItems = false
        let dictMessage = dictMenu.addItem(withTitle: "Message to Clipboard",
                                           action: #selector(startDictationMessage(_:)), keyEquivalent: "")
        dictMessage.target = self
        let dictBrain = dictMenu.addItem(withTitle: "Brain Dump",
                                         action: #selector(startDictationBrain(_:)), keyEquivalent: "")
        dictBrain.target = self
        dictAutostopItem = dictMenu.addItem(withTitle: "Auto-stop on silence: On ✓",
                                            action: #selector(toggleDictAutostop(_:)), keyEquivalent: "")
        dictAutostopItem?.target = self
        dictMenu.addItem(.separator())
        stopDictItem = dictMenu.addItem(withTitle: "Stop Dictation",
                                        action: #selector(stopDictation(_:)), keyEquivalent: "")
        stopDictItem?.target = self
        dictMenu.addItem(.separator())
        pttItem = dictMenu.addItem(withTitle: "PTT: off",
                                   action: #selector(togglePTT(_:)), keyEquivalent: "")
        pttItem?.target = self
        let recordPTT = dictMenu.addItem(withTitle: "Record PTT Key…",
                                         action: #selector(recordPTTKey(_:)), keyEquivalent: "")
        recordPTT.target = self

        let dictationItem = NSMenuItem()
        dictationItem.submenu = dictMenu
        menu.addItem(dictationItem)

        voicesItem = menu.addItem(withTitle: "Label Voices…",
                                  action: #selector(labelVoices(_:)), keyEquivalent: "")
        voicesItem?.target = self
        openLatestItem = menu.addItem(withTitle: "Open Latest",
                                      action: #selector(openLatest(_:)), keyEquivalent: "")
        openLatestItem?.target = self
        healthItem = menu.addItem(withTitle: "Diagnostics…",
                                  action: #selector(showHealth(_:)), keyEquivalent: "")
        healthItem?.target = self

        // Settings submenu — enrichment is not ported to the Swift build yet,
        // so the items are visible (parity) but inert.
        let settingsMenu = NSMenu()
        settingsMenu.autoenablesItems = false
        for title in ["Provider", "Endpoint…", "API Key…", "Model"] {
            let item = settingsMenu.addItem(withTitle: title, action: nil, keyEquivalent: "")
            item.isEnabled = false
        }
        let settingsItem = NSMenuItem()
        settingsItem.submenu = settingsMenu
        settingsItem.title = "Settings"
        menu.addItem(settingsItem)

        menu.addItem(.separator())
        let openFolder = menu.addItem(withTitle: "Open Notes Folder",
                                      action: #selector(openFolder(_:)), keyEquivalent: "")
        openFolder.target = self
        menu.addItem(.separator())
        let quit = menu.addItem(withTitle: "Quit", action: #selector(quitApp(_:)), keyEquivalent: "")
        quit.target = self

        self.menu = menu
        statusItem.menu = menu
    }

    // MARK: Meeting recording

    @objc private func startRecording(_ sender: Any?) {
        guard state == .idle, dictationMode == nil, !primingRecorder else { return }
        // A primed watcher recorder would otherwise be orphaned (still
        // writing its temp WAV) the moment a new recorder takes over.
        if watcherMode == .primed { stopWatcher(discard: true) }
        primingRecorder = true
        // Recorder start blocks on SCK/TCC (seconds, or indefinitely on a
        // first-run mic prompt) — prime in the background, flip state on the
        // main thread when ready.
        let thread = Thread { [weak self] in
            guard let self else { return }
            do {
                let rec = Recorder()
                rec.startSystemAudio()
                try rec.start()
                DispatchQueue.main.async {
                    self.primingRecorder = false
                    guard !self.shutdownCalled else {
                        if let wav = rec.stop() {
                            try? FileManager.default.removeItem(at: wav)
                        }
                        return
                    }
                    // The startup watcher may have primed in the meantime —
                    // same orphan rule as the sync path.
                    if self.watcherMode == .primed { self.stopWatcher(discard: true) }
                    self.meetingRecorder = rec
                    let now = Date()
                    self.startedAt = now
                    self.meetingName = self.detectMeetingName(now: now)
                    Storage.setLiveSession(path: rec.outputPath!, meetingName: self.meetingName,
                                           startedAt: now, paths: self.storage)
                    self.state = .recording
                    self.updateState()
                    self.startDurationTimer()
                    self.logger.info("Recording started: \(self.meetingName)")
                    self.notify("Trnscrb", "Recording started", self.meetingName)
                }
            } catch {
                DispatchQueue.main.async {
                    self.primingRecorder = false
                    self.logger.error("Failed to start recording: \(error)")
                    self.notify("Trnscrb", "Recording failed", "\(error)")
                }
            }
        }
        thread.name = "trnscrb-prime-recording"
        thread.qualityOfService = .userInitiated
        thread.start()
    }

    @objc private func stopRecording(_ sender: Any?) {
        guard state == .recording, let rec = meetingRecorder else { return }
        meetingRecorder = nil
        let started = startedAt ?? Date()
        let name = meetingName

        // Read before clearing: clear_live_session drops the bookmarks too.
        let bookmarks = Self.readBookmarks(storage)
        Storage.clearLiveSession(paths: storage)

        state = .transcribing
        updateState()
        logger.info("Recording stopped: \(name)")

        let discard = stopWasAutoQuiet && Date().timeIntervalSince(started) < 30
        stopWasAutoQuiet = false

        let wasWatcher = (watcherMode == .meeting)
        if wasWatcher { watcherMode = .off }

        let thread = Thread { [weak self] in
            guard let self else { return }
            self.processMeeting(rec, startedAt: started, name: name,
                                bookmarks: bookmarks, discard: discard)
            DispatchQueue.main.async {
                self.state = .idle
                self.startedAt = nil
                self.updateState()
                if self.autoRecord { self.startWatcher() }
            }
        }
        thread.name = "trnscrb-transcribe"
        thread.qualityOfService = .utility
        thread.start()
    }

    /// Background transcription pipeline: transcribe → diarize → attribute →
    /// title → save. On failure the audio is preserved for retry (the
    /// transcript can be redone; the audio cannot be recreated).
    private func processMeeting(_ rec: Recorder, startedAt: Date, name: String,
                                bookmarks: [Bookmark], discard: Bool) {
        let wavPath = rec.stop()
        guard let wavPath else {
            logger.error("No audio captured")
            notify("Trnscrb", "Error", "No audio captured")
            return
        }

        if discard {
            try? FileManager.default.removeItem(at: wavPath)
            logger.info("Auto-quiet stop under 30s — discarded")
            return
        }

        // A recording that is essentially silent is a false start, not a
        // meeting: transcribing it only produces invented text.
        if AudioLevel.rms(wavPath) < 0.004 {
            try? FileManager.default.removeItem(at: wavPath)
            logger.info("Discarded near-silent recording (\(name))")
            return
        }

        var meetingName = name
        var segments: [TranscriptSegment] = []
        var diarizationFailed = false

        do {
            transcribeLock.lock()
            defer { transcribeLock.unlock() }
            guard ensureTranscriberLoaded() else {
                throw TranscriberError.unavailable("whisper model not found")
            }
            let result = try transcriber.transcribe(
                wavPath: wavPath.path,
                sampleRate: Int(recordingSampleRate),
                beamSize: 5,
                language: nil,
                initialPrompt: nil
            )
            let glossary = glossaryLoad(paths: storage)
            segments = result.segments.map { seg in
                TranscriptSegment(
                    start: seg.start, end: seg.end, speaker: nil,
                    text: glossary.isEmpty
                        ? seg.text
                        : glossaryCorrect(seg.text, entries: glossary, paths: storage))
            }
            _ = recordOk(HEALTH_TRANSCRIPTION, detail: "\(segments.count) segments",
                            meeting: meetingName, storage)

            // Diarization is best-effort: a transcript still saves, so the
            // failure gets written down and the audio is kept. An
            // unavailable diarizer (model not installed) is not a failure.
            if diarizer.isAvailable {
                if let diar = try? diarizer.diarize(wavPath: wavPath.path) {
                    applyDiarization(&segments, diar)
                    _ = recordOk(HEALTH_DIARIZATION,
                                    detail: "\(Set(diar.map { $0.speaker }).count) speaker(s)",
                                    meeting: meetingName, storage)
                } else {
                    _ = recordFailure(
                        HEALTH_DIARIZATION,
                        error: TranscriberError.unavailable("diarization failed"),
                        meeting: meetingName,
                        storage
                    )
                    diarizationFailed = true
                }
            }
        } catch {
            logger.error("Transcription failed for \(meetingName): \(error)")
            _ = recordFailure(HEALTH_TRANSCRIPTION, error: error,
                                 meeting: meetingName, storage)
            notify("Trnscrb", "Transcription failed", "\(error)")
            if let saved = Storage.preserveAudio(wavPath, meetingName: meetingName,
                                                 startedAt: startedAt,
                                                 reason: "Transcription failed", paths: storage) {
                notify("Trnscrb", "Audio kept for retry",
                       "Transcription failed — \(saved.lastPathComponent)")
            }
            return
        }

        // Attribute speakers from the energy timeline (mic = Me, system = Them).
        if !segments.isEmpty {
            var attributed = segments.map {
                AttributionSegment(start: $0.start, end: $0.end, speaker: $0.speaker, text: $0.text)
            }
            let timeline = rec.energyTimeline
            let timelineInfo = SpeechTimeline(
                offsets: timeline.map { Double($0.frame) * 1024 },
                micEnergy: timeline.map { Double($0.energy) },
                sysEnergy: []
            )
            attributed = labelSegments(segments: &attributed, timeline: timelineInfo)
            segments = attributed.map {
                TranscriptSegment(start: $0.start, end: $0.end, speaker: $0.speaker, text: $0.text)
            }
        }

        // Give generically-named meetings a content title.
        if Titles.isGeneric(name: meetingName) {
            if let title = Titles.local(segments: segments.map { MeetingSegment(text: $0.text) }) {
                meetingName = title
                logger.info("Derived meeting title: \(meetingName)")
            }
        }

        let text = Transcript.formatMeeting(
            segments: segments,
            startedAt: startedAt,
            meetingName: meetingName,
            bookmarks: bookmarks
        )
        let outPath = Storage.transcriptPath(meetingName: meetingName, startedAt: startedAt, paths: storage)
        Storage.saveTranscript(outPath, text, paths: storage)

        if diarizationFailed {
            // Speaker labels failed: never discard the meeting because a stage
            // failed — the transcript can be redone from the audio.
            Storage.preserveAudio(wavPath, meetingName: meetingName, startedAt: startedAt,
                                  reason: "Speaker labels failed", paths: storage)
        } else {
            try? FileManager.default.removeItem(at: wavPath)
        }

        logger.info("Transcription complete: \(meetingName) -> \(outPath.lastPathComponent)")
        notify("Trnscrb", "Saved: \(meetingName)", "~/meeting-notes/\(outPath.lastPathComponent)")
        integrateWithVault(meetingName: meetingName, startedAt: startedAt, text: text)

        // Auto-summary: the enrichment carries the action items, so the
        // tracker only learns about a meeting when this runs.
        if Settings.get("auto_enrich")?.bool == true {
            let transcriptText = text
            let title = meetingName
            let noteId = outPath.deletingPathExtension().lastPathComponent
            let ctx = ActionItemsContext.standard(paths: storage)
            let snapshot = ActionItems.openItems(ctx)
            let when = ISO8601DateFormatter().string(from: startedAt)
            Thread { [weak self] in
                guard let self else { return }
                do {
                    let result = try Enricher.enrichTranscript(
                        transcriptText, settings: Settings.load())
                    let combined = result.enrichedTranscript + "\n\n"
                        + String(repeating: "=", count: 60) + "\n\n" + result.enrichment
                    Storage.saveTranscript(outPath, combined, paths: self.storage)
                    self.integrateWithVault(
                        meetingName: title, startedAt: startedAt, text: combined)
                    _ = ActionItems.recordMeeting(
                        enrichment: result.enrichment, openSnapshot: snapshot,
                        meetingId: noteId, meetingTitle: title, noteName: nil,
                        when: when, ctx: ctx)
                    self.logger.info("Auto-enriched \(noteId)")
                    self.integrateWithVault(
                        meetingName: title, startedAt: startedAt, text: combined)
                    DispatchQueue.main.async {
                        self.notify("Trnscrb", "Summary ready: \(title)", "Action items updated")
                    }
                } catch {
                    self.logger.warning("Auto-enrich failed: \(error)")
                }
            }.start()
        }
    }

    /// Type only what changed since the last hypothesis.
    ///
    /// The recogniser revises words ("I scream" → "ice cream"), so a revision
    /// is applied by backspacing to the common prefix and retyping. A large
    /// rewrite means the hypothesis is still unstable — stop live typing and
    /// let the final pass paste once instead.
    private func typeDelta(to text: String) {
        let current = liveTyped
        guard text != current else { return }

        // Append-only: a hypothesis that revises earlier words is ignored
        // live and reconciled once on release. Pasting the delta is the only
        // delivery that lands in every app.
        guard text.hasPrefix(current) else { return }
        let addition = String(text.dropFirst(current.count))
        guard !addition.isEmpty else { return }
        if TextInjector.paste(addition) {
            liveTyped = text
        }
    }

    /// Mirror a finished note into the Obsidian vault when the user has
    /// switched auto-integrate on. Returns the note name written, if any.
    @discardableResult
    private func integrateWithVault(
        meetingName: String, startedAt: Date, text: String
    ) -> String? {
        guard Settings.get("auto_integrate")?.bool == true else { return nil }
        var ctx = ObsidianContext.standard
        ctx.glossaryTerms = glossaryTerms(paths: storage)
        let name = Obsidian.mirrorTranscript(
            meetingName: meetingName, startedAt: startedAt, text: text, ctx: ctx)
        if let name {
            logger.info("Integrated \(name) into the Obsidian vault")
        }
        return name
    }

    private func ensureTranscriberLoaded() -> Bool {
        if transcriber.isLoaded { return true }
        guard let dir = Self.whisperModelDir() else { return false }
        do {
            try transcriber.load(modelPath: dir.path, device: "cpu")
            return true
        } catch {
            logger.error("Model load failed: \(error)")
            return false
        }
    }

    private func applyDiarization(_ segments: inout [TranscriptSegment], _ diar: [DiarizationSegment]) {
        guard !diar.isEmpty else { return }
        for i in segments.indices {
            let mid = (segments[i].start + segments[i].end) / 2
            if let best = diar.first(where: { mid >= $0.start && mid < $0.end }) {
                segments[i].speaker = "Speaker \(best.speaker + 1)"
            }
        }
    }

    private static func readBookmarks(_ paths: StoragePaths) -> [Bookmark] {
        Storage.readBookmarks(paths: paths).compactMap { v in
            guard let o = v.object else { return nil }
            let at = o["at"]?.number ?? 0
            return Bookmark(at: at, label: o["label"]?.string ?? "")
        }
    }

    @objc private func addBookmark(_ sender: Any?) {
        guard state == .recording else {
            notify("Trnscrb", "Bookmark", "No recording in progress")
            return
        }
        let offset = startedAt.map { Date().timeIntervalSince($0) } ?? 0
        _ = Storage.addBookmark(label: "", paths: storage)
        logger.info("Bookmark added at \(Int(offset))s")
        notify("Trnscrb", "Bookmark", "Bookmark added to current recording")
    }

    @objc private func openLatest(_ sender: Any?) {
        let infos = Storage.listTranscripts(storage)
        guard let latest = infos.max(by: { $0.modified < $1.modified }) else {
            logger.info("No transcripts to open")
            return
        }
        NSWorkspace.shared.open(URL(fileURLWithPath: latest.path))
    }

    @objc private func openFolder(_ sender: Any?) {
        NSWorkspace.shared.open(storage.notesDir)
    }

    @objc private func quitApp(_ sender: Any?) {
        NSApplication.shared.terminate(nil)
    }

    // MARK: Meeting name detection

    /// Best-effort: identify which meeting app is active when recording
    /// starts — native session processes first, then the calendar, then the
    /// time-stamped fallback (parity with Python detect_meeting).
    private func detectMeetingName(now: Date) -> String {
        if let out = Self.psComm() {
            if out.contains("CptHost") { return "Zoom" }
            if out.contains("Tuple") { return "Tuple" }
        }
        if let title = calendarEventTitle() { return title }
        let f = DateFormatter()
        f.dateFormat = "HHmm"
        f.locale = Locale(identifier: "en_US_POSIX")
        return "meeting-" + f.string(from: now)
    }

    private static func psComm() -> String? {
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/bin/ps")
        task.arguments = ["-ax", "-o", "comm="]
        let pipe = Pipe()
        task.standardOutput = pipe
        task.standardError = Pipe()
        do {
            try task.run()
            task.waitUntilExit()
            return String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)
        } catch {
            return nil
        }
    }

    /// Calendar event title (now−5 min … now+30 min), cached for 60 s so a
    /// slow first-time permission prompt never blocks the menu.
    private func calendarEventTitle() -> String? {
        if let cached = calendarCache, Date().timeIntervalSince(cached.at) < 60 {
            return cached.title
        }
        let store = EKEventStore()
        guard EKEventStore.authorizationStatus(for: .event) == .fullAccess else {
            store.requestFullAccessToEvents { _, _ in }
            return nil
        }
        let now = Date()
        let predicate = store.predicateForEvents(
            withStart: now.addingTimeInterval(-300),
            end: now.addingTimeInterval(1800),
            calendars: nil
        )
        let events = store.events(matching: predicate).sorted { $0.startDate < $1.startDate }
        let title: String? = events
            .first(where: { $0.startDate <= now && $0.endDate >= now })?.title
            ?? events.first(where: { $0.startDate >= now })?.title
        calendarCache = (title, Date())
        return title
    }

    // MARK: Dictation

    @objc private func startDictationMessage(_ sender: Any?) {
        _ = startDictation(preset: .message)
    }

    @objc private func startDictationBrain(_ sender: Any?) {
        _ = startDictation(preset: .brainDump)
    }

    /// Start a dictation capture. False when a meeting or another dictation
    /// is already recording (mirrors the Python app's shared-recorder guard).
    @discardableResult
    private func startDictation(preset: DictationPreset, ptt: Bool = false) -> Bool {
        guard state == .idle, dictationMode == nil, !primingRecorder else { return false }
        if watcherMode == .primed { stopWatcher(discard: true) }
        primingRecorder = true
        // Feedback first: priming the audio engine takes a beat, and the
        // keystroke should feel answered immediately.
        dictationHUD.show()
        // Same background priming as meetings: recorder start blocks on
        // SCK/TCC and must not freeze the menu.
        let thread = Thread { [weak self] in
            guard let self else { return }
            do {
                let rec = Recorder()
                rec.startSystemAudio()
                try rec.start()
                DispatchQueue.main.async {
                    self.primingRecorder = false
                    guard !self.shutdownCalled else {
                        if let wav = rec.stop() {
                            try? FileManager.default.removeItem(at: wav)
                        }
                        return
                    }
                    self.dictationRecorder = rec
                    self.dictationMode = preset
                    self.dictationSaveNote = !ptt  // PTT dictation pastes, never saves a note
                    self.dictationStartedAt = Date()
                    self.dictationWatchdogStop.reset()
                    self.dictationHUD.show()

                    // Recognition runs while the mic is live, so the text is
                    // ready on release instead of after a 30 s-window decode.
                    let engine = Settings.get("dictation_engine")?.string ?? "auto"
                    if engine != "whisper",
                       LiveSpeechRecognizer.authorizationStatus == .authorized {
                        let speech = LiveSpeechRecognizer()
                        let vocabulary = glossaryTerms(paths: self.storage)
                        if speech.supportsOnDevice, speech.start(contextualStrings: vocabulary) {
                            self.liveSpeech = speech
                            rec.audioTap = { [weak speech] buffer in speech?.append(buffer) }
                            self.logger.info("Live speech recognition started")

                            // Type the words as they settle, so the sentence
                            // grows in the focused field while you talk.
                            let liveTyping = Settings.get("live_typing")?.bool ?? true
                            if liveTyping, preset == .message, Paste.isTrusted() {
                                self.liveTyped = ""
                                self.clipboardBeforeDictation = TextInjector.clipboardText()
                                speech.onUpdate = { [weak self] text in
                                    guard let self else { return }
                                    self.liveTypeQueue.async { self.typeDelta(to: text) }
                                }
                            }
                        }
                    }
                    self.startDictationWatchdog(ptt: ptt)
                    self.updateState()

                    // The key was released while we were priming.
                    if self.pttStopPending {
                        self.pttStopPending = false
                        self.stopDictation(nil)
                        return
                    }
                    self.logger.info("Dictation started: \(preset.label) (ptt=\(ptt))")
                    self.notify("Trnscrb", "Dictation — \(preset.label)",
                                ptt ? "Release the key to finish" : "Speak now — auto-stops on silence")
                }
            } catch {
                DispatchQueue.main.async {
                    self.primingRecorder = false
                    self.dictationHUD.hide()
                    self.logger.error("Failed to start dictation: \(error)")
                    self.notify(
                        "Trnscrb", "Microphone unavailable",
                        "Grant Microphone access in System Settings → Privacy & Security")
                    self.notify("Trnscrb", "Dictation failed", "\(error)")
                }
            }
        }
        thread.name = "trnscrb-prime-dictation"
        thread.qualityOfService = .userInitiated
        thread.start()
        return true
    }

    @objc private func stopDictation(_ sender: Any?) {
        guard let rec = dictationRecorder else { return }
        guard let path = rec.stop() else {
            dictationRecorder = nil
            dictationMode = nil
            dictationHUD.hide()
            updateState()
            return
        }
        let preset = dictationMode ?? .message
        let saveNote = dictationSaveNote
        let started = dictationStartedAt ?? Date()
        stopDictationSession()
        logger.info("Dictation stopped: \(preset.label)")
        finishDictation(preset: preset, startedAt: started, saveNote: saveNote, audioPath: path)
    }

    private func stopDictationSession() {
        dictationWatchdogStop.set()
        dictationHUD.hide()
        dictationRecorder = nil
        dictationMode = nil
        dictationStartedAt = nil
        updateState()
    }

    /// Background auto-stop: end the dictation when the speaker stops talking.
    /// A PTT session has no silence cutoff — the user ends it by releasing the
    /// key — so only the max-duration and stale-mic safety nets run.
    private func startDictationWatchdog(ptt: Bool) {
        guard dictationRecorder != nil else { return }
        let thread = Thread { [weak self] in
            guard let self else { return }
            let autoStop = Settings.get("dictation_auto_stop")?.bool ?? true
            let silenceSecs = ptt ? Double.greatestFiniteMagnitude
                : (Settings.get("dictation_auto_stop_silence_secs")?.number ?? 1.5)
            let minSecs = 3.0
            let maxSecs = 180.0
            let staleSecs = 5.0
            let interval = 0.5
            let start = Date()
            var silentSince: Date?
            var staleSince: Date?
            var lastBlockCount = 0

            while !self.dictationWatchdogStop.isSet {
                Thread.sleep(forTimeInterval: interval)
                guard let rec = self.dictationRecorder else { break }
                let timeline = rec.energyTimeline
                guard !timeline.isEmpty else { continue }

                // Mic stopped delivering audio (device swap, wedged driver).
                if timeline.count > lastBlockCount {
                    lastBlockCount = timeline.count
                    staleSince = nil
                } else if lastBlockCount > 0 {
                    staleSince = staleSince ?? Date()
                    if let s = staleSince, Date().timeIntervalSince(s) >= staleSecs {
                        self.logger.warning("Dictation auto-stopped: mic stopped delivering audio")
                        self.dictationWatchdogStop.set()
                        DispatchQueue.main.async { self.stopDictation(nil) }
                        return
                    }
                    continue
                }

                let elapsed = Date().timeIntervalSince(start)
                if elapsed >= maxSecs {
                    self.logger.info("Dictation auto-stopped after \(Int(elapsed))s (max duration)")
                    self.dictationWatchdogStop.set()
                    DispatchQueue.main.async { self.stopDictation(nil) }
                    return
                }
                guard autoStop, elapsed >= minSecs else { continue }

                // ~1 s of 1024-frame blocks at 16 kHz.
                let recent = Array(timeline.suffix(15)).map { Double($0.energy) }
                guard recent.count >= 8 else { continue }
                let recentMs = recent.reduce(0, +) / Double(recent.count)
                let peakMs = timeline.map { Double($0.energy) }.max() ?? 0
                let silent = recentMs < 2e-5 || (peakMs > 1e-4 && recentMs < 0.1 * peakMs)
                if silent {
                    silentSince = silentSince ?? Date()
                    if let s = silentSince, Date().timeIntervalSince(s) >= silenceSecs {
                        self.logger.info("Dictation auto-stopped after \(Int(Date().timeIntervalSince(s)))s of silence")
                        self.dictationWatchdogStop.set()
                        DispatchQueue.main.async { self.stopDictation(nil) }
                        return
                    }
                } else {
                    silentSince = nil
                }
            }
        }
        thread.name = "trnscrb-dictation-watchdog"
        thread.qualityOfService = .utility
        thread.start()
    }

    private func finishDictation(preset: DictationPreset, startedAt: Date, saveNote: Bool, audioPath: URL) {
        let thread = Thread { [weak self] in
            guard let self else { return }
            self.transcribeLock.lock()
            _ = self.ensureTranscriberLoaded()
            let live = self.liveSpeech?.finish()
            self.liveSpeech = nil
            // Reconcile with the final hypothesis: append what is missing, or
            // if it revised earlier words, undo the preview and paste once.
            if let live {
                self.liveTypeQueue.sync { self.typeDelta(to: live) }
                let typed = self.liveTyped
                if typed.isEmpty {
                    // Nothing landed during the press: deliver it now.
                    self.liveTypeQueue.sync { TextInjector.paste(live) }
                } else if live != typed {
                    self.liveTypeQueue.sync {
                        TextInjector.backspace(min(typed.count, 200))
                        TextInjector.paste(live)
                    }
                }
                self.liveTyped = ""
                if let clipboard = self.clipboardBeforeDictation {
                    let saved = clipboard
                    DispatchQueue.global().asyncAfter(deadline: .now() + 0.6) {
                        TextInjector.restoreClipboard(saved)
                    }
                    self.clipboardBeforeDictation = nil
                }
            }
            let backend: TranscriberBackend = self.dictationTranscriber.isLoaded
                ? self.dictationTranscriber : self.transcriber
            let result = Dictation.finish(
                preset: preset,
                startedAt: startedAt,
                audioPath: audioPath,
                transcriber: backend,
                storage: self.storage,
                saveNote: saveNote,
                recognisedText: live
            )
            self.transcribeLock.unlock()

            if !result.plain.isEmpty {
                self.logger.info("Dictation (\(preset.label)): \(result.plain.prefix(80))")

                // Dictation's whole point is the text landing at the cursor.
                // `Dictation.finish` only copies to the clipboard, so paste
                // here when the user asked for it (default on).
                var pasted = false
                var pasteNote = ""
                if preset == .message {
                    let wantPaste = (Settings.get("paste_on_dictation")?.bool ?? true)
                        && live == nil
                    if wantPaste {
                        if Paste.isTrusted() {
                            pasted = Paste.sendCommandV()
                            pasteNote = pasted ? " pasted" : " ⌘V failed"
                        } else {
                            pasteNote = " — grant Accessibility to paste"
                            self.logger.warning("Dictation paste needs Accessibility")
                        }
                    }
                }

                if preset == .message {
                    let preview = result.plain.prefix(100)
                    DispatchQueue.main.async {
                        self.notify("Trnscrb", "Dictation — Message",
                                    "\(preview)\(result.plain.count > 100 ? "…" : "")\(pasteNote)")
                    }
                } else {
                    let path = result.path ?? "saved"
                    DispatchQueue.main.async {
                        self.notify("Trnscrb", "Dictation — Brain dump", path)
                    }
                }
            } else {
                self.logger.error("Dictation produced no text (audio preserved for retry)")
            }
        }
        thread.name = "trnscrb-dictation"
        thread.qualityOfService = .userInitiated
        thread.start()
    }

    @objc private func toggleDictAutostop(_ sender: Any?) {
        let on = !(Settings.get("dictation_auto_stop")?.bool ?? true)
        Settings.put("dictation_auto_stop", .bool(on))
        dictAutostopItem?.title = on ? "Auto-stop on silence: On ✓" : "Auto-stop on silence: Off"
        logger.info("Dictation auto-stop: \(on ? "on" : "off")")
    }

    // MARK: PTT

    private func startPTTTimer() {
        pttTimer = Timer.scheduledTimer(withTimeInterval: 5, repeats: true) { [weak self] _ in
            self?.checkPTT()
        }
        checkPTT()
    }

    private func checkPTT() {
        reconcilePTT()
        pickUpPTTSelftest()
    }

    /// Consume a `trnscrb ptt check` request and publish the PTT state.
    private func pickUpPTTSelftest() {
        if let req = Storage.takePTTCheckRequest() {
            let nonce = req["nonce"]?.string ?? ""
            let monitor = pttMonitor
            // A tap object exists even without the grant but never delivers
            // an event, so treat a missing grant as "not armed" and say so.
            guard let monitor, monitor.active, monitor.disabledReason.isEmpty,
                  CGPreflightListenEventAccess() else {
                publishPTTState(selftest: [
                    "nonce": .string(nonce),
                    "armed": .bool(false),
                    "result": .string("tap_not_armed"),
                    "detail": .string(pttNotArmedReason()),
                    "t": .number(Date().timeIntervalSince1970),
                ])
                return
            }
            monitor.armSelftest(nonce: nonce)
            return
        }
        publishPTTState()
    }

    /// Why the tap cannot be armed right now — the CLI shows this verbatim,
    /// so it names the actual cause rather than always blaming the grant.
    private func pttNotArmedReason() -> String {
        if pttUserDisabled {
            return "PTT is switched off in the menu bar — turn it back on there"
        }
        let spec = Settings.get("dictation_ptt_key")?.string ?? ""
        if spec.isEmpty || parsePTTKey(spec) == nil {
            return "no PTT combo is set — `trnscrb config set dictation_ptt_key ctrl+shift+k`"
        }
        if !CGPreflightListenEventAccess() {
            return "Input Monitoring is not granted to Trnscrb — System Settings → "
                + "Privacy & Security → Input Monitoring, enable Trnscrb, then retry"
        }
        return "the event tap is not armed — grant Input Monitoring "
            + "(System Settings → Privacy & Security) and retry; "
            + "`trnscrb doctor` checks the grant"
    }

    /// Probe the armed tap's liveness while a PTT press is held.
    ///
    /// A held key emits autorepeat key-downs every half second, so more
    /// than 3 s of silence with `holding` latched is either key repeat
    /// being disabled (the tap is still alive — the probe confirms it) or
    /// the tap having been disabled by the system without the disable
    /// sentinel ever reaching us: the run loop was blocked at the moment
    /// of disabling, the sentinel was dropped, and the tap silently stops
    /// delivering — a lost key-up then leaves the dictation (and the HUD)
    /// stuck until the max-duration watchdog. A synthetic flagsChanged
    /// event is the liveness probe: a live tap sees it within
    /// milliseconds, a dead one never does.
    ///
    /// Returns true when a rebuild is needed — the monitor was stopped
    /// and ``pttMonitor`` cleared, the held press carried in
    /// ``pttStallCarry`` so the next release still stops the dictation.
    @discardableResult
    private func checkPTTTapLiveness(_ monitor: PTTMonitor) -> Bool {
        guard monitor.state.holding else {
            pttProbeInFlight = false
            return false
        }
        if pttProbeInFlight {
            pttProbeInFlight = false
            // The probe posted on the previous tick is due. A live tap
            // landed it within milliseconds (gap ≤ one tick); a dead tap
            // shows a full extra tick of silence.
            guard monitor.secondsSinceLastEvent > 7.5 else { return false }
            let now = Date().timeIntervalSince1970
            if pttLastStallRebuild > 0, now - pttLastStallRebuild < 30 {
                // Already rebuilt for this press — a second rebuild is
                // churn; the max-duration watchdog is the backstop.
                return false
            }
            pttLastStallRebuild = now
            logger.info("PTT tap is not delivering while a press is held — rebuilding")
            pttStallCarry = (monitor.state.holding, monitor.state.started)
            monitor.stop()
            pttMonitor = nil
            return true
        }
        if monitor.tapStalled {
            monitor.probe()
            pttProbeInFlight = true
        }
        return false
    }

    private func publishPTTState(selftest: [String: JSONValue]? = nil) {
        let monitor = pttMonitor
        // A tap can exist without ever delivering an event when the Input
        // Monitoring grant is missing, so the published state reports the
        // grant itself — otherwise `ptt check` reports a misleading
        // "no key event" instead of naming the real cause.
        let listenAccess = CGPreflightListenEventAccess()
        var ptt: [String: JSONValue] = [
            "armed": .bool(monitor?.active == true
                && (monitor?.disabledReason.isEmpty ?? false)
                && listenAccess),
            "listen_access": .bool(listenAccess),
            // Published so `trnscrb ptt check` can name the missing grant
            // instead of guessing at a dead tap.
            "accessibility": .bool(Paste.isTrusted()),
        ]
        if let last = monitor?.lastEvent {
            ptt["last_event"] = .object([
                "t": .number(last.t),
                "matched": .bool(last.matched),
            ])
        } else {
            ptt["last_event"] = .null
        }
        ptt["selftest"] = .object(selftest ?? monitor?.selftestInfo() ?? [:])

        let speech: String
        switch LiveSpeechRecognizer.authorizationStatus {
        case .authorized: speech = "authorized"
        case .denied: speech = "denied"
        case .restricted: speech = "restricted"
        default: speech = "not determined"
        }
        Storage.writeAppState(["ptt": .object(ptt), "speech_auth": .string(speech)])
    }

    /// (Re)arm the listen-only tap every 5 s so a changed setting — a
    /// freshly granted Input Monitoring grant, a system-disabled tap, or a
    /// new combo — applies without a restart (parity with Python _ptt_check).
    private func reconcilePTT() {
        if pttUserDisabled {
            pttMonitor?.stop()
            pttMonitor = nil
            pttArmedSpec = nil
            pttItem?.title = "PTT: off"
            return
        }

        guard let spec = Settings.get("dictation_ptt_key")?.string, !spec.isEmpty,
              let key = parsePTTKey(spec) else {
            // A combo that was switched off must stop listening, not keep
            // firing on the old key.
            pttMonitor?.stop()
            pttMonitor = nil
            pttArmedSpec = nil
            pttItem?.title = "PTT: no key set"
            return
        }

        if let monitor = pttMonitor {
            // A lost key-up leaves `holding` latched, which swallows the next
            // press as "second press of an open press". With no dictation
            // live the press state is stale by definition.
            if dictationMode == nil && monitor.state.holding {
                monitor.state.reset()
            }
            // A tap created without the Input Monitoring grant exists but
            // never delivers events. Once the user grants it, the tap has to
            // be rebuilt — otherwise PTT stays dead until the app restarts.
            let accessNow = CGPreflightListenEventAccess()
            if monitor.active, monitor.disabledReason.isEmpty, pttArmedSpec == spec,
               pttArmedWithAccess == accessNow,
               !checkPTTTapLiveness(monitor) {
                pttItem?.title = "PTT: on (\(key.display))"
                return
            }
            // A liveness failure (checkPTTTapLiveness == true) stops the
            // monitor and clears pttMonitor; the stop below is idempotent.
            if !monitor.disabledReason.isEmpty {
                logger.info("PTT tap was disabled by the system (\(monitor.disabledReason)) — re-arming")
            }
            monitor.stop()
            pttMonitor = nil
        }

        let monitor = PTTMonitor(key: key, onStart: { [weak self] in
            guard let self else { return false }
            return self.startDictation(preset: .message, ptt: true)
        }, onStop: { [weak self] in
            guard let self else { return }
            guard let rec = self.dictationRecorder else {
                // Released before the audio engine finished priming: stop as
                // soon as it is ready instead of recording until the watchdog.
                self.pttStopPending = true
                return
            }
            guard let path = rec.stop() else { return }
            let preset = self.dictationMode ?? .message
            let saveNote = self.dictationSaveNote
            let started = self.dictationStartedAt ?? Date()
            self.stopDictationSession()
            self.logger.info("PTT released — transcribing")
            self.finishDictation(preset: preset, startedAt: started, saveNote: saveNote, audioPath: path)
        }, onSelftest: { [weak self] in
            self?.publishPTTState()
        })
        if monitor.start() {
            pttMonitor = monitor
            pttArmedSpec = spec
            pttArmedWithAccess = CGPreflightListenEventAccess()
            pttNoPermissionNotified = false
            pttItem?.title = "PTT: on (\(key.display))"
            logger.info("PTT enabled: \(spec)")
            if let (holding, started) = pttStallCarry {
                // The press was held across a stalled-tap rebuild — carry
                // the state over so the next release stops the dictation.
                monitor.state.holding = holding
                monitor.state.started = started
                logger.info("PTT press state carried across rebuild")
            }
            pttStallCarry = nil
        } else {
            pttItem?.title = "PTT: no permission"
            if !pttNoPermissionNotified {
                pttNoPermissionNotified = true
                notify("Trnscrb", "PTT needs Input Monitoring",
                       "Grant access in System Settings → Privacy & Security → Input Monitoring")
            }
        }
    }

    @objc private func togglePTT(_ sender: Any?) {
        pttUserDisabled.toggle()
        if pttUserDisabled {
            pttMonitor?.stop()
            pttMonitor = nil
            pttItem?.title = "PTT: off"
            logger.info("PTT disabled")
        } else {
            checkPTT()
        }
    }

    @objc private func recordPTTKey(_ sender: Any?) {
        guard pttCapture == nil else { return }
        let capture = PTTCapture { [weak self] code, mods in
            guard let self else { return }
            self.pttCapture = nil
            let name = pttKeyName(code) ?? "keycode-\(code)"
            let spec = canonicalSpec(keyName: name, flags: mods & FLAG_PTT_MODS)
            Settings.put("dictation_ptt_key", .string(spec))
            self.logger.info("PTT key recorded: \(spec)")
            self.notify("Trnscrb", "PTT key recorded", spec)
            self.checkPTT()
        }
        pttCapture = capture
        if capture.start() {
            notify("Trnscrb", "Record PTT key", "Press a key combo now (e.g. ctrl+alt+f8)")
            logger.info("PTT key capture started")
        } else {
            pttCapture = nil
            logger.error("PTT key capture failed (missing Input Monitoring grant?)")
            notify("Trnscrb", "PTT capture failed",
                   "Grant Input Monitoring in System Settings → Privacy & Security")
        }
    }

    // MARK: Auto-transcribe watcher

    /// Simplified MicWatcher: a primed recorder listens at all times; sustained
    /// mic activity promotes it into a real meeting recording, and quiet
    /// (quiet_stop_minutes) auto-stops it. A deliberate meeting stop re-arms
    /// the primed recorder so auto-record keeps working.
    /// Priming (system audio + mic start) blocks on SCK/TCC for seconds, so it
    /// runs on a background thread; the state flip happens back on the main
    /// thread. `primingRecorder` blocks re-entrant starts while priming is in
    /// flight (main-thread-only access, like every other state property).
    private var primingRecorder = false
    private var shutdownCalled = false

    private func startWatcher() {
        guard watcherMode == .off, state == .idle, dictationMode == nil else { return }
        let thread = Thread { [weak self] in
            guard let self else { return }
            do {
                let rec = Recorder()
                rec.startSystemAudio()
                try rec.start()
                DispatchQueue.main.async {
                    // A meeting or dictation may have started while priming —
                    // discard the primed recorder rather than steal the
                    // session (recorder deinit does not stop the engine).
                    guard self.watcherMode == .off, self.state == .idle,
                          self.dictationMode == nil, !self.shutdownCalled else {
                        if let wav = rec.stop() {
                            try? FileManager.default.removeItem(at: wav)
                        }
                        return
                    }
                    self.meetingRecorder = rec
                    self.watcherMode = .primed
                    self.watcherWarmingSince = nil
                    self.watcherLastSpeech = nil
                    self.watcherPrimedSince = Date()
                    self.startWatcherTimer()
                    self.logger.info("Watcher primed (auto-transcribe on)")
                }
            } catch {
                DispatchQueue.main.async {
                    self.logger.error("Watcher failed to start: \(error)")
                }
            }
        }
        thread.name = "trnscrb-watcher"
        thread.qualityOfService = .utility
        thread.start()
    }

    private func stopWatcher(discard: Bool) {
        if watcherMode == .primed, let rec = meetingRecorder {
            if let wav = rec.stop(), discard {
                try? FileManager.default.removeItem(at: wav)
            }
            meetingRecorder = nil
        }
        watcherMode = .off
        watcherWarmingSince = nil
        watcherLastSpeech = nil
        watcherTimer?.invalidate()
        watcherTimer = nil
    }

    private func startWatcherTimer() {
        watcherTimer?.invalidate()
        watcherTimer = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            self?.watcherTick()
        }
    }

    private func watcherTick() {
        guard let rec = meetingRecorder else { return }

        if watcherMode == .meeting {
            // Quiet-stop: nobody speaking for quiet_stop_minutes ends the
            // meeting (parity with Python QUIET_STOP_SECS = 900).
            guard let last = watcherLastSpeech else { return }
            let quietSecs = (Settings.get("quiet_stop_minutes")?.number ?? 15.0) * 60
            if Date().timeIntervalSince(last) >= quietSecs {
                logger.info("Watcher: room quiet for \(Int(quietSecs))s — auto-stopping")
                stopWasAutoQuiet = true
                stopRecording(nil)
            }
            return
        }

        guard watcherMode == .primed else { return }

        // Re-prime after 10 quiet minutes so the temp WAV does not grow
        // unbounded while no meeting is happening.
        if let since = watcherPrimedSince, Date().timeIntervalSince(since) > 600 {
            stopWatcher(discard: true)
            startWatcher()
            return
        }

        let speech = Self.recentSpeechLevel(rec)
        if speech {
            watcherLastSpeech = Date()
            if watcherWarmingSince == nil {
                watcherWarmingSince = Date()
            } else if let warming = watcherWarmingSince, Date().timeIntervalSince(warming) >= 5 {
                promoteWatcher()
            }
        } else {
            watcherWarmingSince = nil
        }
    }

    private func promoteWatcher() {
        guard let rec = meetingRecorder, let warming = watcherWarmingSince else { return }
        let name = detectMeetingName(now: warming)
        meetingName = name
        startedAt = warming
        watcherLastSpeech = Date()
        watcherMode = .meeting
        Storage.setLiveSession(path: rec.outputPath!, meetingName: name,
                               startedAt: warming, paths: storage)
        state = .recording
        updateState()
        startDurationTimer()
        logger.info("Watcher: meeting detected — recording: \(name)")
        notify("Trnscrb", "Recording started", name)
    }

    /// True when the last second looks like speech, not room noise.
    ///
    /// A plain level threshold let fans, keyboards and street noise start a
    /// recording — that is where the junk `recovered-recording` files came
    /// from. Speech is louder *and* far more dynamic than a steady hum, so
    /// require both: mean energy above ~-34 dBFS and peaks well above it.
    private static func recentSpeechLevel(_ rec: Recorder) -> Bool {
        let timeline = Array(rec.energyTimeline.suffix(15))
        guard timeline.count >= 8 else { return false }
        let energies = timeline.map { Double($0.energy) }
        let mean = energies.reduce(0, +) / Double(energies.count)
        let peak = energies.max() ?? 0
        return mean > 4e-4 && peak > mean * 2.0
    }

    @objc private func toggleAutoRecord(_ sender: Any?) {
        autoRecord.toggle()
        Settings.put("auto_record", .bool(autoRecord))
        autoItem?.title = autoRecord ? "Auto-transcribe: On ✓" : "Auto-transcribe: Off"
        logger.info("Auto-transcribe: \(autoRecord ? "on" : "off")")
        if autoRecord {
            startWatcher()
        } else {
            stopWatcher(discard: true)
        }
    }

    @objc private func toggleSummary(_ sender: Any?) {
        let on = !(Settings.get("auto_enrich")?.bool ?? true)
        Settings.put("auto_enrich", .bool(on))
        summaryItem?.title = on ? "Meeting summary: On ✓" : "Meeting summary: Off"
        logger.info("Meeting summary: \(on ? "on" : "off") — enrichment not yet available in the Swift build")
    }

    @objc private func toggleIntegrate(_ sender: Any?) {
        let on = !(Settings.get("auto_integrate")?.bool ?? false)
        Settings.put("auto_integrate", .bool(on))
        integrateItem?.title = on ? "Auto-integrate notes: On ✓" : "Auto-integrate notes: Off"
        logger.info("Auto-integrate: \(on ? "on" : "off") — not yet available in the Swift build")
    }

    // MARK: Label voices

    @objc private func labelVoices(_ sender: Any?) {
        let rows = Voiceprints.summary()
        let alert = NSAlert()
        alert.messageText = "Label voices"
        if rows.isEmpty {
            alert.informativeText = "No voices learned yet. Record a few meetings (with voice learning on) and they will appear here."
        } else {
            alert.informativeText = rows.compactMap { r -> String? in
                guard let id = r["id"] as? String else { return nil }
                let name = (r["name"] as? String) ?? ""
                let secs = (r["speech_secs"] as? Double) ?? 0
                return "\(id): \(name.isEmpty ? "(unnamed)" : name) — \(Int(secs))s of speech"
            }.joined(separator: "\n")
            if let top = rows.max(by: { (($0["speech_secs"] as? Double) ?? 0) < (($1["speech_secs"] as? Double) ?? 0) }),
               let id = top["id"] as? String {
                alert.addButton(withTitle: "Make \(id) “Me”")
            }
        }
        alert.addButton(withTitle: "OK")
        let response = alert.runModal()
        if response == .alertFirstButtonReturn {
            if let top = rows.max(by: { (($0["speech_secs"] as? Double) ?? 0) < (($1["speech_secs"] as? Double) ?? 0) }),
               let id = top["id"] as? String {
                _ = Voiceprints.nameVoice(id, Voiceprints.selfName)
                notify("Trnscrb", "Voice labeled", "\(id) is now “Me”")
            }
        }
    }

    // MARK: Diagnostics

    @objc private func showHealth(_ sender: Any?) {
        let unhealthy = unhealthy(storage)
        var lines: [String]
        if unhealthy.isEmpty {
            lines = ["All components healthy."]
        } else {
            lines = unhealthy.map { describe($0.name, self.storage) }
        }
        lines.append(appleStatus())
        let alert = NSAlert()
        alert.messageText = "Diagnostics"
        alert.informativeText = lines.joined(separator: "\n")
        alert.addButton(withTitle: "OK")
        alert.runModal()
    }

    // MARK: UI state

    private func startDurationTimer() {
        durationTimer?.invalidate()
        durationTimer = Timer.scheduledTimer(withTimeInterval: 15, repeats: true) { [weak self] _ in
            guard let self, let startedAt, self.state == .recording else { return }
            let elapsed = Date().timeIntervalSince(startedAt)
            let timeStr = String(format: "%02d:%02d", Int(elapsed) / 60, Int(elapsed) % 60)
            self.statusItem.button?.title = " 🔴 \(timeStr)"
        }
    }

    private func updateState() {
        let dictating = dictationMode != nil

        switch state {
        case .idle:
            statusItem.button?.image = NSImage(systemSymbolName: "mic", accessibilityDescription: "Trnscrb")
            statusItem.button?.title = ""
            startItem?.isEnabled = !dictating
            stopItem?.isEnabled = false
            bookmarkItem?.isEnabled = false
        case .recording:
            statusItem.button?.image = NSImage(systemSymbolName: "mic.fill", accessibilityDescription: "Trnscrb")
            startItem?.isEnabled = false
            stopItem?.isEnabled = true
            bookmarkItem?.isEnabled = true
        case .transcribing:
            statusItem.button?.image = NSImage(systemSymbolName: "waveform", accessibilityDescription: "Trnscrb")
            statusItem.button?.title = ""
            durationTimer?.invalidate()
            durationTimer = nil
            startItem?.isEnabled = false
            stopItem?.isEnabled = false
            bookmarkItem?.isEnabled = false
        }
        stopDictItem?.isEnabled = dictating
        durationTimer?.invalidate()
        if state == .recording { startDurationTimer() }
    }

    // MARK: Notifications

    private func notify(_ title: String, _ subtitle: String, _ message: String) {
        logger.info("notify: \(subtitle) — \(message)")
        guard Bundle.main.bundleIdentifier != nil else { return }
        let content = UNMutableNotificationContent()
        content.title = title
        content.subtitle = subtitle
        content.body = message
        let request = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil)
        UNUserNotificationCenter.current().add(request) { _ in }
    }
}

/// Thread-safe set-once flag for the dictation watchdog.
private final class StopFlag: @unchecked Sendable {
    private let lock = NSLock()
    private var value = false

    func set() {
        lock.lock(); defer { lock.unlock() }
        value = true
    }
    func reset() {
        lock.lock(); defer { lock.unlock() }
        value = false
    }
    var isSet: Bool {
        lock.lock(); defer { lock.unlock() }
        return value
    }
}
#else
/// Linux stub — the app only runs on macOS, but this keeps the build working
/// for `swift build` / `swift test` on Linux CI.
import Foundation
import TrnscrbCore
import TrnscrbCT2

func runLinuxStub() -> Int32 {
    _ = trnscrb_ct2_last_error
    _ = TrnscrbLog.shared
    print("trnscrb (Swift) — the menu bar app only runs on macOS")
    print("Core library is available: TrnscrbCore")
    return 0
}

@main
struct TrnscrbApp {
    static func main() { exit(runLinuxStub()) }
}
#endif