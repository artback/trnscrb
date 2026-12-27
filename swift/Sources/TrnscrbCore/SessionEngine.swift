import Foundation

/// Recording / transcription state, shared by every shell.
///
/// The macOS app and the Linux GTK shell must not each own a copy of this
/// logic — they differ only in how they render it. Both drive this engine and
/// read the same `SessionState`.
public enum SessionState: String, Sendable {
    case idle
    case recording
    case dictating
    case transcribing
}

/// Where user-facing notifications go.
public protocol Notifier: Sendable {
    func notify(title: String, body: String)
}

/// Notification through the platform's own mechanism, no UI framework needed.
public struct ShellNotifier: Notifier {
    public init() {}

    public func notify(title: String, body: String) {
        #if os(macOS)
        let script = "display notification \"\(body.replacingOccurrences(of: "\"", with: "'"))\" "
            + "with title \"\(title.replacingOccurrences(of: "\"", with: "'"))\""
        run("/usr/bin/osascript", ["-e", script])
        #else
        run("/usr/bin/notify-send", ["-a", "trnscrb", title, body])
        #endif
    }

    private func run(_ tool: String, _ args: [String]) {
        guard FileManager.default.isExecutableFile(atPath: tool) else { return }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: tool)
        process.arguments = args
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try? process.run()
    }
}

/// The single implementation of "record, transcribe, save" used by the
/// macOS app, the Linux shell and the headless daemon.
public final class SessionEngine: @unchecked Sendable {
    public private(set) var state: SessionState = .idle
    public private(set) var meetingName: String?
    /// Where the current session was started from ("browser" for the Meet
    /// extension, nil for the menu bar / CLI / daemon shells).
    public private(set) var meetingSource: String?
    public private(set) var startedAt: Date?
    /// Called on a background queue whenever `state` changes.
    public var onStateChange: ((SessionState) -> Void)?
    /// Called on the engine queue when a meeting has been fully processed —
    /// after transcription has written the transcript (success) or the audio
    /// has been preserved (failure). Hosts that must stay alive until the
    /// work is done (the Chrome native-messaging host) hook here.
    public var onMeetingFinished: ((Bool, URL?, String?) -> Void)?
    /// Called on the engine queue with the final dictation text, after the
    /// note is saved. Shells that deliver dictation to the focused window
    /// (the macOS app's live typing, the daemon's Linux injection) hook here.
    public var onDictationResult: ((String) -> Void)?

    private let paths: StoragePaths
    private let notifier: Notifier
    private let recorder = Recorder()
    private let transcriber = CT2Transcriber()
    private let work = DispatchQueue(label: "trnscrb.engine")
    private let lock = NSLock()
    private var dictationPreset: DictationPreset = .message
    private var dictationSaveNote = true

    public init(paths: StoragePaths = .standard, notifier: Notifier = ShellNotifier()) {
        self.paths = paths
        self.notifier = notifier
    }

    // MARK: - Meeting

    @discardableResult
    public func startMeeting(name: String? = nil, source: String? = nil,
                             systemAudio: Bool = false) -> Bool {
        lock.lock()
        guard state == .idle else { lock.unlock(); return false }
        state = .recording
        meetingName = name ?? "meeting"
        meetingSource = source
        startedAt = Date()
        let started = startedAt!
        let label = meetingName!
        lock.unlock()

        do {
            // Browser-sourced (Meet) sessions record the other participants via
            // ScreenCaptureKit system audio. `startSystemAudio` must run before
            // `start` (it guards on `!_running`) and is a no-op off macOS.
            if systemAudio {
                recorder.startSystemAudio()
                if #available(macOS 13.0, *) {
                    if SystemAudioCapture.isSupported, !SystemAudioCapture.hasPermission {
                        notifier.notify(
                            title: "System audio off",
                            body: "Grant Screen Recording to Trnscrb, then restart the meeting — recording mic only for now.")
                    }
                }
            }
            try recorder.start()
        } catch {
            TrnscrbLog.shared.error("Recording failed: \(error)")
            recorder.stopSystemAudio()
            setState(.idle)
            notifier.notify(title: "Recording failed", body: "\(error)")
            return false
        }

        Storage.setLiveSession(
            path: recorder.outputPath ?? URL(fileURLWithPath: "/dev/null"),
            meetingName: label, startedAt: started, paths: paths)
        TrnscrbLog.shared.info("Engine: recording started (\(label))")
        publish(.recording)
        notifier.notify(title: "Recording started", body: label)
        return true
    }

    public func stopMeeting() {
        lock.lock()
        guard state == .recording, let started = startedAt, let name = meetingName else {
            lock.unlock(); return
        }
        // Capture the source under the lock, next to the name: it is cleared
        // by `.idle`, and transcription runs after the state has moved on.
        let source = meetingSource
        lock.unlock()

        guard let audio = recorder.stop() else {
            recorder.stopSystemAudio()
            setState(.idle)
            return
        }
        recorder.stopSystemAudio()
        Storage.clearLiveSession(paths: paths)
        setState(.transcribing)
        publish(.transcribing)

        work.async { [weak self] in
            guard let self else { return }
            defer { self.setState(.idle) }
            do {
                let (out, count) = try transcribeFile(
                    audioFile: audio,
                    meetingName: name,
                    source: source,
                    backend: self.backend(),
                    paths: self.paths)
                TrnscrbLog.shared.info("Engine: transcribed \(count) segments -> \(out.lastPathComponent)")
                self.notifier.notify(
                    title: "Saved: \(name)",
                    body: "~/meeting-notes/\(out.lastPathComponent)")
                _ = started
                self.onMeetingFinished?(true, out, nil)
            } catch {
                TrnscrbLog.shared.error("Engine: transcription failed: \(error)")
                let preserved = Storage.preserveAudio(
                    audio, meetingName: name, startedAt: started,
                    reason: "Transcription failed", paths: self.paths)
                self.notifier.notify(title: "Transcription failed", body: "\(error)")
                self.onMeetingFinished?(false, preserved, "\(error)")
            }
        }
    }

    // MARK: - Dictation

    @discardableResult
    public func startDictation(preset: DictationPreset = .message, saveNote: Bool = true) -> Bool {
        lock.lock()
        guard state == .idle else { lock.unlock(); return false }
        state = .dictating
        dictationPreset = preset
        dictationSaveNote = saveNote
        startedAt = Date()
        lock.unlock()

        do {
            try recorder.start()
        } catch {
            TrnscrbLog.shared.error("Dictation failed: \(error)")
            setState(.idle)
            notifier.notify(title: "Microphone unavailable", body: "\(error)")
            return false
        }
        publish(.dictating)
        return true
    }

    public func stopDictation() {
        lock.lock()
        guard state == .dictating, let started = startedAt else { lock.unlock(); return }
        let preset = dictationPreset
        let save = dictationSaveNote
        lock.unlock()

        guard let audio = recorder.stop() else {
            setState(.idle)
            return
        }
        setState(.transcribing)
        publish(.transcribing)

        work.async { [weak self] in
            guard let self else { return }
            defer { self.setState(.idle) }
            let result = Dictation.finish(
                preset: preset, startedAt: started, audioPath: audio,
                transcriber: self.backend(forDictation: true), storage: self.paths, saveNote: save)
            if result.plain.isEmpty {
                if self.transcriber.isLoaded {
                    TrnscrbLog.shared.info("Engine: dictation produced no text")
                } else {
                    TrnscrbLog.shared.error("Engine: dictation produced no text (no ASR model loaded)")
                }
            } else {
                self.notifier.notify(title: "Dictation", body: result.plain)
                self.onDictationResult?(result.plain)
            }
        }
    }

    // MARK: - Status

    /// Plain JSON-encodable status (not `JSONValue`, which `JSONSerialization`
    /// cannot encode).
    public func status() -> [String: Any] {
        lock.lock()
        let snapshot = state
        let name = meetingName
        let source = meetingSource
        let started = startedAt
        lock.unlock()

        var out: [String: Any] = ["state": snapshot.rawValue]
        if let name { out["meeting"] = name }
        if let source { out["source"] = source }
        if let started { out["started_at"] = started.timeIntervalSince1970 }
        return out
    }

    // MARK: - Internals

    private func backend(forDictation: Bool = false) -> TranscriberBackend {
        // Dictation prefers the dedicated `dictation_model_size` (macOS
        // preloads `tiny` for near-instant text); meetings keep
        // `model_size`. A missing dictation model is downloaded, then the
        // meeting model is the fallback; a meeting only falls back to
        // whatever is already loaded.
        let meeting = Settings.get("model_size")?.string ?? "small"
        let sizes: [String]
        if forDictation,
           let dictation = Settings.get("dictation_model_size")?.string,
           !dictation.isEmpty, dictation != meeting {
            sizes = [dictation, meeting]
        } else {
            sizes = [meeting]
        }
        for (i, size) in sizes.enumerated() {
            var dir = ModelBootstrap.resolveWhisperModelDir(size: size, paths)
            if dir == nil, forDictation, i == 0 {
                TrnscrbLog.shared.info("Engine: dictation model \(size) missing, downloading …")
                dir = try? ModelBootstrap.downloadWhisperModel(
                    size: size, paths, token: Settings.readHFToken())
            }
            guard let dir else { continue }
            guard transcriber.loadedModel != dir.path else { break }
            transcriber.unload()
            do {
                try transcriber.load(modelPath: dir.path, device: "cpu")
                break
            } catch {
                TrnscrbLog.shared.warning("Engine: could not load \(size): \(error)")
            }
        }
        return transcriber
    }

    private func setState(_ next: SessionState) {
        lock.lock()
        state = next
        if next == .idle {
            meetingName = nil
            meetingSource = nil
            startedAt = nil
        }
        lock.unlock()
        publish(next)
    }

    private func publish(_ state: SessionState) {
        onStateChange?(state)
    }
}
