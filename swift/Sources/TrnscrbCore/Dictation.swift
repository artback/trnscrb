import Foundation

/// Dictation presets: "message" (paste to clipboard) or "brain-dump" (save to notes).
public enum DictationPreset: String, Sendable {
    case message = "message"
    case brainDump = "brain-dump"

    public var label: String {
        switch self {
        case .message: "Message"
        case .brainDump: "Brain dump"
        }
    }

    public var filenamePrefix: String {
        switch self {
        case .message: "message"
        case .brainDump: "brain-dump"
        }
    }
}


/// Write a brain-dump note for text that arrived without timestamps
/// (streaming recognition), returning the file name.
private func saveNoteFile(
    _ preset: DictationPreset, _ startedAt: Date, _ plain: String,
    _ storage: StoragePaths
) -> String? {
    guard !plain.isEmpty else { return nil }
    let stamp = startedAt.formatted(date: .numeric, time: .standard)
        .replacingOccurrences(of: "[: ]", with: "-", options: .regularExpression)
        .prefix(12)
    let notePath = storage.notesDir
        .appendingPathComponent("\(preset.filenamePrefix)-\(stamp).txt")
    let segment = TranscriptSegment(start: 0, end: 0, speaker: nil, text: plain)
    let transcript = Transcript.formatMeeting(
        segments: [segment], startedAt: startedAt, meetingName: preset.label)
    try? transcript.write(to: notePath, atomically: true, encoding: .utf8)
    return notePath.lastPathComponent
}

/// Root-mean-square level of a 16-bit PCM WAV (0…1), or 0 when unreadable.
private func wavRMS(_ url: URL) -> Float {
    guard let data = try? Data(contentsOf: url), data.count > 44 else { return 0 }
    let samples = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> (sum: Double, count: Int) in
        let bytes = raw.dropFirst(44)
        let count = bytes.count / 2
        guard count > 0 else { return (0, 0) }
        var sum = 0.0
        var index = 0
        bytes.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
            let values = buf.bindMemory(to: Int16.self)
            while index < count {
                let sample = Double(values[index]) / 32768.0
                sum += sample * sample
                index += 1
            }
        }
        return (sum, count)
    }
    guard samples.count > 0 else { return 0 }
    return Float((samples.sum / Double(samples.count)).squareRoot())
}

/// Dictation result from ``finish``.
public struct DictationResult: Sendable {
    public var preset: String
    public var path: String?
    public var text: String
    public var plain: String
    public var onClipboard: Bool
    public var durationSecs: Double
    public var injected: Bool
    public var pasted: Bool
    public var pasteDetail: String

    public init(preset: String = "", path: String? = nil, text: String = "",
                plain: String = "", onClipboard: Bool = false,
                durationSecs: Double = 0.0, injected: Bool = false,
                pasted: Bool = false, pasteDetail: String = "") {
        self.preset = preset
        self.path = path
        self.text = text
        self.plain = plain
        self.onClipboard = onClipboard
        self.durationSecs = durationSecs
        self.injected = injected
        self.pasted = pasted
        self.pasteDetail = pasteDetail
    }
}

/// Dictation — mic-only capture for short voice notes.
///
/// Two presets:
///   message   — capture with the mic only, transcribe, copy to clipboard
///   brain-dump — capture with the mic only, transcribe, save to notes
///
/// Raw output is the point: no filler removal, no readability processing.
public final class Dictation: @unchecked Sendable {
    /// Known command phrases: "stop meeting" → stop recording, "bookmark" → add bookmark, etc.
    private static let commands: [Command] = [
        Command(name: "stop_meeting", label: "Stop meeting",
                phrases: ["stop meeting", "stop the meeting", "end meeting", "end the meeting"]),
        Command(name: "bookmark", label: "Bookmark",
                phrases: ["bookmark", "add bookmark"]),
        Command(name: "open_notes", label: "Open notes",
                phrases: ["open notes", "open my notes"]),
    ]

    /// Match a plain-text dictation against known commands.
    ///
    /// Returns ``CommandMatch`` when the text starts with a known command phrase
    /// and the remainder is either empty or a short hesitation (≤ 2 words).
    public static func matchCommand(_ plainText: String) -> CommandMatch? {
        guard !plainText.trimmingCharacters(in: .whitespaces).isEmpty else { return nil }

        let normalized = plainText.lowercased()
            .replacingOccurrences(of: #"[\p{P}\p{S}]"#, with: "", options: .regularExpression)
            .replacingOccurrences(of: " +", with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespaces)

        guard !normalized.isEmpty else { return nil }

        // Exact match.
        if let cmd = commands.first(where: { $0.phrases.contains(normalized) }) {
            return CommandMatch(command: cmd.name, matched: cmd.phrases.first!, label: cmd.label)
        }

        // Prefix match: the transcript starts with a command phrase.
        // Only match if the rest is short (a hesitation filler).
        for phrase in commands.flatMap(\.phrases) {
            if normalized.hasPrefix(phrase) {
                let remainder = String(normalized.dropFirst(phrase.count)).trimmingCharacters(in: .whitespaces)
                if remainder.isEmpty || remainder.split(separator: " ").count <= 2 {
                    let cmd = commands.first { $0.phrases.contains(phrase) }!
                    return CommandMatch(command: cmd.name, matched: phrase, label: cmd.label)
                }
            }
        }

        return nil
    }

    /// Convert ASR segments to a flowing plain-text dictation.
    ///
    /// Dictation is a single continuous utterance — joining with spaces keeps
    /// it reading as spoken instead of breaking mid-sentence.
    public static func plainText(segments: [ASRSegment]) -> String {
        let texts = segments
            .map { $0.text.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
        return texts.joined(separator: " ")
    }

    /// Finalize a dictation: transcribe, save note, copy to clipboard.
    ///
    /// The ``audioPath`` is cleaned up after successful transcription.
    /// When ``saveNote`` is false no note file is written — text only
    /// reaches the clipboard.
    ///
    /// For ``message`` preset the text is also copied to the clipboard.
    public static func finish(
        preset: DictationPreset,
        startedAt: Date,
        audioPath: URL,
        transcriber: TranscriberBackend,
        storage: StoragePaths,
        saveNote: Bool = true,
        recognisedText: String? = nil
    ) -> DictationResult {
        // Streaming recognition already produced the text: skip decoding.
        if let recognisedText, !recognisedText.isEmpty {
            let entries = glossaryLoad(paths: storage)
            let plain = entries.isEmpty
                ? recognisedText
                : glossaryCorrect(recognisedText, entries: entries, paths: storage)
            var result = DictationResult(
                preset: preset.rawValue, text: plain, plain: plain, durationSecs: 0)
            if saveNote { result.path = saveNoteFile(preset, startedAt, plain, storage) }
            #if os(macOS)
            if preset == .message { result.onClipboard = copyToClipboard(plain) }
            #endif
            try? FileManager.default.removeItem(at: audioPath)
            return result
        }

        // Refuse near-silence before the model sees it: Whisper invents
        // whole sentences ("Thank you.", "Quand il f appear gras") out of a
        // quiet room, and those land on the clipboard as if they were real.
        if wavRMS(audioPath) < 0.004 {
            try? FileManager.default.removeItem(at: audioPath)
            return DictationResult(
                preset: preset.rawValue,
                text: "",
                plain: "",
                onClipboard: false,
                durationSecs: 0,
                injected: false,
                pasted: false
            )
        }

        // Transcribe.
        let segments: [ASRSegment]
        do {
            let result = try transcriber.transcribe(
                wavPath: audioPath.path,
                sampleRate: Int(16000),
                // Beam 1 for dictation: the text lands at the cursor, so
                // ~2x faster decoding matters more than beam search's
                // marginal accuracy gain on a short, close-mic clip.
                beamSize: 1,
                language: nil,
                initialPrompt: nil
            )
            segments = result.segments
            // Clean up temp audio on success.
            try? FileManager.default.removeItem(at: audioPath)
        } catch {
            // Transcription failed — preserve the audio for retry.
            return DictationResult(
                preset: preset.rawValue,
                text: "",
                plain: "",
                onClipboard: false,
                durationSecs: 0,
                injected: false,
                pasted: false
            )
        }

        // Canonical spelling for the user's vocabulary before it is pasted.
        let entries = glossaryLoad(paths: storage)
        let plain = entries.isEmpty
            ? plainText(segments: segments)
            : glossaryCorrect(plainText(segments: segments), entries: entries, paths: storage)
        let duration = segments.last?.end ?? 0

        // Build result.
        var result = DictationResult(
            preset: preset.rawValue,
            text: segments.map(\.text).joined(separator: " "),
            plain: plain,
            durationSecs: duration
        )

        // Save note (brain-dump).
        if saveNote && !plain.isEmpty {
            let stem = "\(preset.filenamePrefix)-\(startedAt.formatted(date: .numeric, time: .standard).replacingOccurrences(of: "[: ]", with: "-", options: .regularExpression, range: nil).prefix(12))"
            let notePath = storage.notesDir.appendingPathComponent("\(stem).txt")

            let asrSegments = segments
            let tsSegments: [TranscriptSegment] = asrSegments.map {
                TranscriptSegment(start: $0.start, end: $0.end, speaker: nil, text: $0.text)
            }
            let transcript = Transcript.formatMeeting(
                segments: tsSegments,
                startedAt: startedAt,
                meetingName: preset.label
            )
            try? transcript.write(to: notePath, atomically: true, encoding: .utf8)
            result.path = notePath.lastPathComponent
        }

        // Copy to clipboard (message preset) — macOS only.
        #if os(macOS)
        if !plain.isEmpty && preset == .message {
            let copied = copyToClipboard(plain)
            result.onClipboard = copied
        }
        #endif

        return result
    }
}

/// Matched command result.
public struct CommandMatch: Sendable {
    public var command: String
    public var matched: String
    public var label: String
}

private struct Command: Sendable {
    var name: String
    var label: String
    var phrases: [String]
}

/// Copy text to the macOS pasteboard. macOS only.
#if os(macOS)
import AppKit

@available(macOS 10.10, *)
func copyToClipboard(_ text: String) -> Bool {
    let pb = NSPasteboard.general
    pb.declareTypes([.string], owner: nil)
    pb.setString(text, forType: .string)
    return true
}
#else
/// Linux stub — clipboard paste not available on Linux CI.
func copyToClipboard(_ text: String) -> Bool { false }
#endif