import Foundation

#if os(macOS)
import AVFoundation
import Speech

/// Streaming, on-device speech recognition for dictation.
///
/// Whisper has to decode a padded 30 s window after you stop talking, which
/// puts a floor of a few hundred milliseconds on every note. Apple's
/// recogniser runs while the microphone is live, so the text is already there
/// when the key is released. Whisper stays as the fallback when the
/// recogniser is unavailable, unauthorised, or returns nothing.
public final class LiveSpeechRecognizer {
    private let recognizer: SFSpeechRecognizer?
    private var request: SFSpeechAudioBufferRecognitionRequest?
    private var task: SFSpeechRecognitionTask?
    private var latest = ""
    private var isFinalResult = false
    private let lock = NSLock()
    /// Called on every hypothesis (background queue) so the caller can type
    /// the words while the user is still talking.
    public var onUpdate: ((String) -> Void)?

    public static var authorizationStatus: SFSpeechRecognizerAuthorizationStatus {
        SFSpeechRecognizer.authorizationStatus()
    }

    /// Ask macOS for Speech Recognition access (once per app, at launch).
    public static func requestAuthorization() {
        SFSpeechRecognizer.requestAuthorization { _ in }
    }

    public init(locale: Locale = Locale(identifier: "en-US")) {
        self.recognizer = SFSpeechRecognizer(locale: locale)
    }

    public var supportsOnDevice: Bool {
        (recognizer?.supportsOnDeviceRecognition ?? false) && (recognizer?.isAvailable ?? false)
    }

    /// Begin a session. `contextualStrings` biases spelling toward the user's
    /// vocabulary (glossary terms and names).
    @discardableResult
    public func start(contextualStrings: [String] = []) -> Bool {
        guard let recognizer, recognizer.isAvailable else { return false }

        let request = SFSpeechAudioBufferRecognitionRequest()
        request.shouldReportPartialResults = true
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }
        if !contextualStrings.isEmpty {
            request.contextualStrings = contextualStrings
        }
        self.request = request

        lock.lock()
        latest = ""
        isFinalResult = false
        lock.unlock()

        task = recognizer.recognitionTask(with: request) { [weak self] result, _ in
            guard let self else { return }
            self.lock.lock()
            var snapshot: String?
            if let result {
                self.latest = result.bestTranscription.formattedString
                self.isFinalResult = result.isFinal
                snapshot = self.latest
            }
            self.lock.unlock()
            if let snapshot { self.onUpdate?(snapshot) }
        }
        return true
    }

    /// Feed one captured buffer (the recorder's native tap output).
    public func append(_ buffer: AVAudioPCMBuffer) {
        request?.append(buffer)
    }

    /// Close the session and return what was recognised.
    ///
    /// Waits for the final hypothesis, but never longer than `timeout`: the
    /// fallback path is always fast enough to be worth taking.
    public func finish(timeout: TimeInterval = 1.5) -> String? {
        request?.endAudio()
        let deadline = Date().addingTimeInterval(timeout)
        while Date() < deadline {
            lock.lock()
            let done = isFinalResult
            lock.unlock()
            if done { break }
            Thread.sleep(forTimeInterval: 0.03)
        }

        task?.cancel()
        task = nil
        request = nil

        lock.lock()
        let text = latest.trimmingCharacters(in: .whitespacesAndNewlines)
        latest = ""
        lock.unlock()
        return text.isEmpty ? nil : text
    }

    public func cancel() {
        task?.cancel()
        task = nil
        request = nil
    }
}
#endif
