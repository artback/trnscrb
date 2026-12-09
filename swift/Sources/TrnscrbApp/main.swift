#if os(macOS)
import Foundation
import AppKit
import TrnscrbCore

/// macOS menu bar app entry point.
///
/// States:
///   idle        — mic icon, Start enabled, Stop disabled
///   recording   — red icon, Start disabled, Stop enabled
///   transcribing— red icon, transcribing
@main
struct TrnscrbMenuApp {
    static func main() {
        let app = TrnscrbApplication()
        app.run()
    }
}

// MARK: - Application delegate

final class TrnscrbApplication: NSObject, NSApplicationDelegate, @unchecked Sendable {
    private let statusItem: NSStatusItem
    private var menu: NSMenu?
    private var recorder: Recorder?
    private let transcriber = CT2Transcriber()
    private let logger = TrnscrbLog.shared
    private let storage = StoragePaths.standard

    /// Recording states.
    private enum State {
        case idle, watching, recording, transcribing
    }
    private var state: State = .idle

    /// Start time for elapsed display.
    private var startedAt: Date?

    /// Elapsed time display timer.
    private var durationTimer: Timer?

    /// Background transcription thread.
    private var transcribeThread: Thread?

    /// Dictation state.
    private var dictationMode: DictationPreset?
    private var dictationStartedAt: Date?

    /// PTT (push-to-talk) monitor.
    private var pttMonitor: PTTMonitor?
    private var pttActive = false

    /// Auto-transcribe setting.
    private var autoRecord = false

    /// Menu item references.
    private var startItem: NSMenuItem?
    private var stopItem: NSMenuItem?
    private var autoItem: NSMenuItem?
    private var bookmarkItem: NSMenuItem?
    private var voicesItem: NSMenuItem?
    private var openLatestItem: NSMenuItem?
    private var quitItem: NSMenuItem?
    private var pttItem: NSMenuItem?

    override init() {
        self.statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        super.init()

        // Set up the status item button
        statusItem.button?.image = NSImage(systemSymbolName: "mic", accessibilityDescription: "Trnscrb")
        statusItem.button?.target = self
        statusItem.button?.action = #selector(toggleMenu(_:))
        statusItem.button?.sendAction(on: [.leftMouseDown, .rightMouseDown])
    }

    func run() {
        let nsApp = NSApplication.shared
        nsApp.delegate = self
        nsApp.activate(ignoringOtherApps: true)
        createMenu()
        nsApp.run()
    }

    // MARK: - NSApplicationDelegate

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.accessory)
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return false
    }

    // MARK: - Menu

    private func createMenu() {
        menu = NSMenu(title: "Trnscrb")
        menu?.autoenablesItems = false

        startItem = menu?.addItem(withTitle: "Start Transcribing", action: #selector(startRecording(_:)), keyEquivalent: "")
        stopItem = menu?.addItem(withTitle: "Stop Transcribing", action: #selector(stopRecording(_:)), keyEquivalent: "")
        menu?.addItem(NSMenuItem.separator())

        autoItem = menu?.addItem(withTitle: "Auto-transcribe: Off", action: #selector(toggleAutoRecord(_:)), keyEquivalent: "")
        autoItem?.target = self

        menu?.addItem(NSMenuItem.separator())

        // Dictation submenu
        let dictationMenu = NSMenu(title: "Dictation")

        let messageItem = dictationMenu.addItem(
            withTitle: "Message to Clipboard",
            action: #selector(startDictationMessage(_:)),
            keyEquivalent: ""
        )
        messageItem.target = self

        let brainDumpItem = dictationMenu.addItem(
            withTitle: "Brain Dump",
            action: #selector(startDictationBrain(_:)),
            keyEquivalent: ""
        )
        brainDumpItem.target = self

        let pttItem = dictationMenu.addItem(
            withTitle: "PTT: off",
            action: #selector(togglePTT(_:)),
            keyEquivalent: ""
        )
        pttItem.target = self
        self.pttItem = pttItem

        let recordPTTItem = dictationMenu.addItem(
            withTitle: "Record PTT Key…",
            action: #selector(recordPTTKey(_:)),
            keyEquivalent: ""
        )
        recordPTTItem.target = self

        let stopDictItem = dictationMenu.addItem(
            withTitle: "Stop Dictation",
            action: #selector(stopDictation(_:)),
            keyEquivalent: ""
        )
        stopDictItem.target = self

        menu?.addItem(withTitle: "Dictation", submenu: dictationMenu)
        menu?.addItem(NSMenuItem.separator())

        // Storage
        bookmarkItem = menu?.addItem(
            withTitle: "Bookmark This Moment",
            action: #selector(addBookmark(_:)),
            keyEquivalent: ""
        )
        bookmarkItem?.target = self

        voicesItem = menu?.addItem(
            withTitle: "Label Voices…",
            action: #selector(labelVoices(_:)),
            keyEquivalent: ""
        )
        voicesItem?.target = self

        openLatestItem = menu?.addItem(
            withTitle: "Open Latest",
            action: #selector(openLatest(_:)),
            keyEquivalent: ""
        )
        openLatestItem?.target = self

        menu?.addItem(NSMenuItem.separator())

        // Settings submenu
        let settingsMenu = NSMenu(title: "Settings")
        settingsMenu.addItem(withTitle: "Provider…", action: nil, keyEquivalent: "")
        settingsMenu.addItem(withTitle: "Endpoint…", action: #selector(editEndpoint(_:)), keyEquivalent: "")
        settingsMenu.addItem(withTitle: "API Key…", action: #selector(editApiKey(_:)), keyEquivalent: "")
        settingsMenu.addItem(withTitle: "Test Endpoint & Load Models", action: #selector(testEndpoint(_:)), keyEquivalent: "")
        menu?.addItem(withTitle: "Settings", submenu: settingsMenu)

        menu?.addItem(NSMenuItem.separator())
        menu?.addItem(withTitle: "Open Notes Folder", action: #selector(openFolder(_:)), keyEquivalent: "")
        menu?.addItem(NSMenuItem.separator())
        quitItem = menu?.addItem(withTitle: "Quit", action: #selector(quitApp(_:)), keyEquivalent: "")
        quitItem?.target = self

        statusItem.menu = menu

        updateState(.idle)
    }

    // MARK: - Recording

    @objc private func toggleMenu(_ sender: AnyObject?) {
        // Right-click to open menu
    }

    @objc private func startRecording(_ sender: AnyObject?) {
        guard state != .recording else { return }

        do {
            recorder = Recorder(tempDirectory: URL(fileURLWithPath: "/tmp"))
            try recorder?.start()
            state = .recording
            startedAt = Date()
            showDuration = true
            updateState(.recording)
            logger.info("trnscrb.app", "Recording started")
            startDurationTimer()
        } catch {
            logger.error("trnscrb.app", "Failed to start recording: \(error)")
        }
    }

    @objc private func stopRecording(_ sender: AnyObject?) {
        guard state == .recording, let path = recorder?.stop() else { return }

        state = .transcribing
        updateState(.transcribing)
        logger.info("trnscrb.app", "Recording stopped: \(path.lastPathComponent)")

        // Transcribe in background
        transcribeInThread(path: path, meetingName: "Meeting")
    }

    @objc private func toggleAutoRecord(_ sender: AnyObject?) {
        autoRecord.toggle()
        sender.title = autoRecord ? "Auto-transcribe: On ✓" : "Auto-transcribe: Off"
        logger.info("trnscrb.app", "Auto-transcribe: \(autoRecord ? "on" : "off")")
    }

    @objc private func addBookmark(_ sender: AnyObject?) {
        guard state == .recording else {
            logger.info("trnscrb.app", "No recording to bookmark")
            return
        }
        logger.info("trnscrb.app", "Bookmark added")
        _showNotification(title: "Trnscrb", subtitle: "Bookmark", message: "Bookmark added to current recording")
    }

    @objc private func openLatest(_ sender: AnyObject?) {
        let files = try? FileManager.default.contentsOfDirectory(
            at: storage.notesDir,
            includingPropertiesForKeys: [.contentModificationDateKey]
        )?.filter { $0.pathExtension == "txt" }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }

        if let latest = files?.first {
            NSWorkspace.shared.open(latest)
        } else {
            logger.info("trnscrb.app", "No transcripts to open")
        }
    }

    @objc private func openFolder(_ sender: AnyObject?) {
        NSWorkspace.shared.open(storage.notesDir)
    }

    @objc private func editEndpoint(_ sender: AnyObject?) {
        logger.info("trnscrb.app", "Edit endpoint (to be implemented)")
    }

    @objc private func editApiKey(_ sender: AnyObject?) {
        logger.info("trnscrb.app", "Edit API key (to be implemented)")
    }

    @objc private func testEndpoint(_ sender: AnyObject?) {
        logger.info("trnscrb.app", "Test endpoint (to be implemented)")
    }

    @objc private func labelVoices(_ sender: AnyObject?) {
        logger.info("trnscrb.app", "Label voices (to be implemented)")
    }

    @objc private func quitApp(_ sender: AnyObject?) {
        NSApplication.shared.terminate(nil)
    }

    // MARK: - Dictation

    @objc private func startDictationMessage(_ sender: AnyObject?) {
        guard dictationMode == nil else { return }
        do {
            recorder = Recorder(tempDirectory: URL(fileURLWithPath: "/tmp"))
            try recorder?.start()
            dictationMode = .message
            dictationStartedAt = Date()
            stopItem?.title = "Stop Dictation"
            _showNotification(title: "Trnscrb", subtitle: "Dictation — Message", message: "Speak into mic — press Stop Dictation to finish")
            logger.info("trnscrb.app", "Dictation started: message mode")
        } catch {
            logger.error("trnscrb.app", "Failed to start dictation: \(error)")
        }
    }

    @objc private func startDictationBrain(_ sender: AnyObject?) {
        guard dictationMode == nil else { return }
        do {
            recorder = Recorder(tempDirectory: URL(fileURLWithPath: "/tmp"))
            try recorder?.start()
            dictationMode = .brainDump
            dictationStartedAt = Date()
            stopItem?.title = "Stop Dictation"
            _showNotification(title: "Trnscrb", subtitle: "Dictation — Brain Dump", message: "Speak into mic — press Stop Dictation to finish")
            logger.info("trnscrb.app", "Dictation started: brain dump")
        } catch {
            logger.error("trnscrb.app", "Failed to start dictation: \(error)")
        }
    }

    @objc private func stopDictation(_ sender: AnyObject?) {
        guard let audioPath = recorder?.stop() else { return }
        logger.info("trnscrb.app", "Dictation stopped (manual)")

        // Transcribe in background
        if let preset = dictationMode {
            dictationInThread(preset: preset, startedAt: dictationStartedAt ?? Date(), audioPath: audioPath)
            dictationMode = nil
            dictationStartedAt = nil
            stopItem?.title = "Stop Transcribing"
        } else {
            logger.info("trnscrb.app", "No dictation mode active")
        }
    }

    @objc private func recordPTTKey(_ sender: AnyObject?) {
        let capture = PTTCapture { [weak self] code, mods in
            guard let self else { return }

            // Build the spec from captured values.
            let keyName = pttKeyName(code) ?? "keycode:\(code)"
            let spec = canonicalSpec(keyName: keyName, flags: mods)
            logger.info("trnscrb.app", "PTT key recorded: \(spec)")

            // Save to settings.
            Settings.put("dictation_ptt_key", .string(spec))

            DispatchQueue.main.async {
                self._showNotification(
                    title: "Trnscrb",
                    subtitle: "PTT key recorded",
                    message: "Save as: \(spec)"
                )
            }
        }

        if capture.start() {
            _showNotification(
                title: "Trnscrb",
                subtitle: "Record PTT Key",
                message: "Press any key combo now (e.g. ctrl+alt+f8)"
            )
            logger.info("trnscrb.app", "PTT key capture started")
        } else {
            logger.error("trnscrb.app", "PTT key capture failed (missing Input Monitoring grant?)")
            _showNotification(
                title: "Trnscrb",
                subtitle: "PTT capture failed",
                message: "Grant Input Monitoring in System Settings → Privacy"
            )
        }
    }

    @objc private func togglePTT(_ sender: AnyObject?) {
        if pttActive {
            pttMonitor?.stop()
            pttMonitor = nil
            pttActive = false
            pttItem?.title = "PTT: off"
            logger.info("trnscrb.app", "PTT disabled")
        } else {
            // Parse PTT key from settings.
            let pttSpec = Settings.get("dictation_ptt_key")?.string ?? "ctrl+alt+f8"
            guard let pttKey = parsePTTKey(pttSpec) else {
                logger.error("trnscrb.app", "Invalid PTT key spec: \(pttSpec)")
                return
            }

            let onStart: () -> Bool = { [weak self] in
                guard let self else { return false }
                // Start dictation recording (message mode)
                do {
                    self.recorder = Recorder(tempDirectory: URL(fileURLWithPath: "/tmp"))
                    try self.recorder?.start()
                    self.dictationMode = .message
                    self.dictationStartedAt = Date()
                    self.pttActive = true
                    self._showNotification(
                        title: "Trnscrb",
                        subtitle: "PTT active",
                        message: "Hold key to record, release to transcribe"
                    )
                    return true
                } catch {
                    self.logger.error("trnscrb.app", "PTT recording failed: \(error)")
                    return false
                }
            }

            let onStop: () -> Void = { [weak self] in
                guard let self, let audioPath = self.recorder?.stop() else { return }
                self.logger.info("trnscrb.app", "PTT stopped, transcribing")
                // Transcribe in background
                self.dictationInThread(preset: .message, startedAt: self.dictationStartedAt ?? Date(), audioPath: audioPath)
                self.dictationMode = nil
                self.dictationStartedAt = nil
                self.pttActive = false
            }

            let monitor = PTTMonitor(key: pttKey, onStart: onStart, onStop: onStop)
            if monitor.start() {
                self.pttMonitor = monitor
                self.pttActive = true
                pttItem?.title = "PTT: on (\(pttKey.display))"
                logger.info("trnscrb.app", "PTT enabled: \(pttSpec)")
            } else {
                logger.error("trnscrb.app", "PTT start failed (missing Input Monitoring grant?)")
                _showNotification(
                    title: "Trnscrb",
                    subtitle: "PTT failed",
                    message: "Grant Input Monitoring in System Settings → Privacy"
                )
            }
        }
    }

    // MARK: - Transcription thread (meetings)

    private func transcribeInThread(path: URL, meetingName: String) {
        let thread = Thread { [weak self] in
            guard let self else { return }

            do {
                // Load model if not already loaded
                let modelsDir = URL(fileURLWithPath: NSHomeDirectory())
                    .appendingPathComponent(".config/trnscrb/models")
                let whisperPath = modelsDir.appendingPathComponent("whisper")

                if !self.transcriber.isLoaded {
                    self.logger.info("trnscrb.app", "Loading transcription model...")
                    try self.transcriber.load(modelPath: whisperPath.path, device: "cpu")
                }

                // Transcribe
                let result = try self.transcriber.transcribe(
                    wavPath: path.path,
                    sampleRate: Int(recordingSampleRate),
                    beamSize: 5,
                    language: nil,
                    initialPrompt: nil
                )
                self.logger.info("trnscrb.app", "Transcribed \(result.segments.count) segments")

                // Convert ASR segments to TranscriptSegment for formatting
                let segments: [TranscriptSegment] = result.segments.map { asr in
                    TranscriptSegment(start: asr.start, end: asr.end, speaker: nil, text: asr.text)
                }

                // Format and save transcript
                let transcript = Transcript.formatMeeting(
                    segments: segments,
                    startedAt: self.startedAt ?? Date(),
                    meetingName: meetingName
                )
                let transcriptPath = self.storage.notesDir.appendingPathComponent("\(meetingName).txt")

                try transcript.write(to: transcriptPath, atomically: true, encoding: .utf8)
                self.logger.info("trnscrb.app", "Saved transcript to \(transcriptPath.lastPathComponent)")

                // Cleanup temp audio
                try? FileManager.default.removeItem(at: path)

                DispatchQueue.main.async {
                    self._showNotification(
                        title: "Trnscrb",
                        subtitle: "Transcript saved",
                        message: meetingName
                    )
                }

            } catch {
                self.logger.error("trnscrb.app", "Transcription failed: \(error)")
                DispatchQueue.main.async {
                    self._showNotification(
                        title: "Trnscrb",
                        subtitle: "Transcription failed",
                        message: "\(error)"
                    )
                }
            }

            // Reset to idle after transcription
            DispatchQueue.main.async { [weak self] in
                self?.state = .idle
                self?.startedAt = nil
                self?.showDuration = false
                self?.updateState(.idle)
            }
        }
        thread.name = "trnscrb-transcribe"
        thread.qualityOfService = .utility
        thread.start()
        transcribeThread = thread
    }

    // MARK: - Dictation thread

    private func dictationInThread(preset: DictationPreset, startedAt: Date, audioPath: URL) {
        let thread = Thread { [weak self] in
            guard let self else { return }

            let result = Dictation.finish(
                preset: preset,
                startedAt: startedAt,
                audioPath: audioPath,
                transcriber: self.transcriber,
                storage: self.storage,
                saveNote: preset == .brainDump
            )

            if !result.plain.isEmpty {
                if preset == .message {
                    self._showNotification(
                        title: "Trnscrb",
                        subtitle: "Dictation — Message",
                        message: result.plain.prefix(100) + (result.plain.count > 100 ? "…" : "")
                    )
                } else {
                    self._showNotification(
                        title: "Trnscrb",
                        subtitle: "Dictation — Brain Dump",
                        message: result.path ?? "Saved"
                    )
                }
                self.logger.info("trnscrb.app", "Dictation: \(result.plain.prefix(80))")
            } else {
                self.logger.error("trnscrb.app", "Dictation produced no text")
            }
        }
        thread.name = "trnscrb-dictation"
        thread.qualityOfService = .userInitiated
        thread.start()
    }

    // MARK: - Timer

    private func startDurationTimer() {
        durationTimer?.invalidate()
        durationTimer = Timer.scheduledTimer(withTimeInterval: 15, repeats: true) { [weak self] _ in
            guard let self, let startedAt, self.showDuration else { return }
            let elapsed = Date().timeIntervalSince(startedAt)
            let minutes = Int(elapsed) / 60
            let seconds = Int(elapsed) % 60
            let timeStr = String(format: "%02d:%02d", minutes, seconds)
            self.statusItem.button?.title = "🔴 \(timeStr)"
        }
    }

    // MARK: - UI state

    private func updateState(_ newState: State) {
        state = newState

        switch state {
        case .idle:
            statusItem.button?.image = NSImage(systemSymbolName: "mic", accessibilityDescription: "Trnscrb")
            startItem?.title = "Start Transcribing"
            startItem?.isEnabled = true
            stopItem?.title = "Stop Transcribing"
            stopItem?.isEnabled = false
            showDuration = false
            durationTimer?.invalidate()
        case .watching:
            statusItem.button?.image = NSImage(systemSymbolName: "mic.fill", accessibilityDescription: "Trnscrb")
            startItem?.isEnabled = false
            stopItem?.isEnabled = true
        case .recording:
            startItem?.isEnabled = false
            stopItem?.isEnabled = true
        case .transcribing:
            startItem?.isEnabled = false
            stopItem?.title = "Transcribing…"
            stopItem?.isEnabled = false
        }

        bookmarkItem?.isEnabled = state == .recording
    }

    // MARK: - Cleanup

    deinit {
        pttMonitor?.stop()
    }

    // MARK: - Notifications

    private func _showNotification(title: String, subtitle: String, message: String) {
        let notification = NSUserNotification()
        notification.title = title
        notification.subtitle = subtitle
        notification.informativeText = message
        NSUserNotificationCenter.default.deliver(notification)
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