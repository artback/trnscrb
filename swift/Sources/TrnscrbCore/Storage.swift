import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// NSRegularExpression match helper: group(i) is the i-th capture group,
/// as a Swift substring, or nil when the group did not participate.
extension String {
    func regexMatch(_ pattern: String, options: NSRegularExpression.Options = []) -> NSTextCheckingResult? {
        guard let re = try? NSRegularExpression(pattern: pattern, options: options) else { return nil }
        return re.firstMatch(in: self, options: [], range: NSRange(startIndex..<endIndex, in: self))
    }
}

extension NSTextCheckingResult {
    func group(_ i: Int, in s: String) -> String {
        guard let r = Range(range(at: i), in: s) else { return "" }
        return String(s[r])
    }
}

/// Port of trnscrb/storage.py. Owns the notes folder layout and the
/// ~/.config/trnscrb state files. Paths are injectable so tests run in a
/// temp directory and the two apps (Python today, Swift next) share the
/// same on-disk format.

public struct StoragePaths: Sendable {
    public var notesDir: URL
    public var configDir: URL

    public init(notesDir: URL, configDir: URL) {
        self.notesDir = notesDir
        self.configDir = configDir
    }

    public static let standard = StoragePaths(
        notesDir: URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("meeting-notes"),
        configDir: URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".config/trnscrb")
    )
}

public enum Storage {
    static let audioStemPattern = "^(\\d{4}-\\d{2}-\\d{2})_(\\d{2}-\\d{2}(?:-\\d{2})?)_(.+?)(?:-recovered)?$"

    // MARK: - Paths

    @discardableResult
    public static func ensureNotesDir(_ paths: StoragePaths = .standard) -> URL {
        try? FileManager.default.createDirectory(
            at: paths.notesDir, withIntermediateDirectories: true)
        return paths.notesDir
    }

    /// storage.get_transcript_path: "<date>_<HH-MM-SS>_<safe-name>.txt"
    public static func transcriptPath(
        meetingName: String,
        startedAt: Date,
        paths: StoragePaths = .standard
    ) -> URL {
        ensureNotesDir(paths)
        let safe = sanitizeName(meetingName)
        return paths.notesDir
            .appendingPathComponent("\(Transcript.stampFull(startedAt))_\(safe).txt")
    }

    /// re.sub(r"[^A-Za-z0-9_-]", "-", name)[:50]
    public static func sanitizeName(_ name: String) -> String {
        String(Transcript.regexReplace("[^A-Za-z0-9_-]", name, with: "-").prefix(50))
    }

    /// storage.meeting_from_filename. Falls back to (stem, mtime) when the
    /// name does not follow the saved-audio convention.
    public static func meetingFromFilename(
        _ audioFile: URL,
        paths: StoragePaths = .standard
    ) -> (name: String, startedAt: Date) {
        let stem = audioFile.deletingPathExtension().lastPathComponent
        if let m = stem.regexMatch(audioStemPattern) {
            let datePart = m.group(1, in: stem)
            let timePart = m.group(2, in: stem)
            let namePart = m.group(3, in: stem)
            let fmt = timePart.filter { $0 == "-" }.count == 2
                ? "yyyy-MM-dd HH-mm-ss"
                : "yyyy-MM-dd HH-mm"
            let f = DateFormatter()
            f.dateFormat = fmt
            f.locale = Locale(identifier: "en_US_POSIX")
            f.timeZone = .current
            if let d = f.date(from: "\(datePart) \(timePart)") {
                return (namePart, d)
            }
        }
        let mtime = (try? audioFile.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate ?? .distantPast
        return (stem, mtime)
    }

    // MARK: - Transcript state

    /// storage._is_real_transcript
    public static func isRealTranscript(_ transcript: URL) -> Bool {
        guard let text = try? String(contentsOf: transcript, encoding: .utf8) else { return false }
        if text.contains(Transcript.interruptedNote) { return false }
        return !Transcript.liveMarkers.contains { text.contains($0) }
    }

    /// storage.has_transcript
    public static func hasTranscript(_ audioPath: URL, paths: StoragePaths = .standard) -> Bool {
        let sibling = audioPath.deletingPathExtension().appendingPathExtension("txt")
        if isRealTranscript(sibling) { return true }
        let (name, startedAt) = meetingFromFilename(audioPath, paths: paths)
        let derived = transcriptPath(meetingName: name, startedAt: startedAt, paths: paths)
            .lastPathComponent
        return isRealTranscript(audioPath.deletingLastPathComponent().appendingPathComponent(derived))
    }

    /// storage.pending_audio: preserved recordings still awaiting
    /// transcription, oldest first (filename-sorted, date-prefixed names).
    public static func pendingAudio(_ paths: StoragePaths = .standard) -> [URL] {
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: paths.notesDir, includingPropertiesForKeys: nil) else { return [] }
        return entries
            .filter { $0.pathExtension == "wav" }
            .filter { !hasTranscript($0, paths: paths) }
            .sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    /// storage.apply_retention. Audio with no transcript is never deleted.
    public static func applyRetention(
        _ paths: StoragePaths = .standard,
        settingsFile: URL? = nil
    ) {
        let now = Date().timeIntervalSince1970
        func purge(pattern: String, days: Double, keep: ((URL) -> Bool)? = nil) {
            guard days > 0 else { return }
            let cutoff = now - days * 86400
            guard let entries = try? FileManager.default.contentsOfDirectory(
                at: paths.notesDir, includingPropertiesForKeys: nil) else { return }
            for f in entries where f.pathExtension == pattern {
                var mtime = 0.0
                if let values = try? f.resourceValues(forKeys: [.contentModificationDateKey]),
                   let d = values.contentModificationDate {
                    mtime = d.timeIntervalSince1970
                }
                guard mtime < cutoff else { continue }
                if let keep, keep(f) {
                    TrnscrbLog.shared.info("Retention: keeping \(f.lastPathComponent) — no transcript yet")
                    continue
                }
                try? FileManager.default.removeItem(at: f)
                TrnscrbLog.shared.info("Retention: deleted \(f.lastPathComponent) (older than \(Int(days)) days)")
            }
        }
        let s = settingsFile.map { Settings.load(fileURL: $0) } ?? Settings.load()
        purge(pattern: "wav", days: s["retention_audio_days"]?.number ?? 0) { f in
            !hasTranscript(f, paths: paths)
        }
        purge(pattern: "txt", days: s["retention_transcript_days"]?.number ?? 0)
    }

    /// storage.finalize_orphaned_live_markers
    public static func finalizeOrphanedLiveMarkers(
        paths: StoragePaths = .standard,
        maxAgeSecs: Double = 24 * 3600
    ) {
        let now = Date().timeIntervalSince1970
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: paths.notesDir, includingPropertiesForKeys: nil) else { return }
        for f in entries where f.pathExtension == "txt" {
            var mtime = 0.0
            if let values = try? f.resourceValues(forKeys: [.contentModificationDateKey]),
               let d = values.contentModificationDate {
                mtime = d.timeIntervalSince1970
            }
            guard now - mtime >= maxAgeSecs else { continue }
            guard var text = try? String(contentsOf: f, encoding: .utf8) else { continue }
            guard Transcript.liveMarkers.contains(where: { text.contains($0) }) else { continue }
            let lines = text.split(separator: "\n", omittingEmptySubsequences: false).map { line in
                Transcript.liveMarkers.contains { line.contains($0) } ? Transcript.interruptedNote : String(line)
            }
            text = lines.joined(separator: "\n") + "\n"
            try? text.write(to: f, atomically: false, encoding: .utf8)
            TrnscrbLog.shared.info("Finalized orphaned live transcript: \(f.lastPathComponent)")
        }
    }

    // MARK: - Saving

    /// storage.preserve_audio
    @discardableResult
    public static func preserveAudio(
        _ audioPath: URL,
        meetingName: String,
        startedAt: Date,
        reason: String = "Transcription failed",
        paths: StoragePaths = .standard
    ) -> URL? {
        let dest = transcriptPath(meetingName: meetingName, startedAt: startedAt, paths: paths)
            .deletingPathExtension().appendingPathExtension("wav")
        do {
            // A preserved audio file can collide with an earlier one (same
            // meeting name and minute); replace it instead of failing.
            if FileManager.default.fileExists(atPath: dest.path) {
                try? FileManager.default.removeItem(at: dest)
            }
            try FileManager.default.moveItem(at: audioPath, to: dest)
            TrnscrbLog.shared.warning("\(reason) — audio preserved at \(dest.path)")
            return dest
        } catch {
            TrnscrbLog.shared.error("Could not preserve audio \(audioPath.path): \(error)")
            return nil
        }
    }

    /// storage.save_transcript. Atomic tmp+rename so a concurrent reader
    /// never sees a half-written file.
    public static func saveTranscript(_ path: URL, _ content: String, paths: StoragePaths = .standard) {
        let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            TrnscrbLog.shared.warning("Skipping save_transcript: empty content")
            return
        }
        TrnscrbLog.shared.info("Saving transcript to \(path.path)")
        var text = content
        if !text.hasSuffix("\n") { text += "\n" }
        try? FileManager.default.createDirectory(
            at: path.deletingLastPathComponent(), withIntermediateDirectories: true)
        let tmp = path.deletingLastPathComponent().appendingPathComponent(path.lastPathComponent + ".tmp")
        do {
            try text.write(to: tmp, atomically: false, encoding: .utf8)
            // moveItem refuses to overwrite; replaceItemAt keeps the swap
            // atomic, and rename handles the first write.
            if FileManager.default.fileExists(atPath: path.path) {
                _ = try FileManager.default.replaceItemAt(path, withItemAt: tmp)
            } else {
                try FileManager.default.moveItem(at: tmp, to: path)
            }
        } catch {
            try? FileManager.default.removeItem(at: tmp)
            TrnscrbLog.shared.error("Could not save transcript \(path.path): \(error)")
        }
    }

    // MARK: - Listing / reading

    public struct TranscriptInfo: Sendable {
        public var id: String
        public var path: String
        public var name: String
        public var size: Int64
        public var modified: String
    }

    /// storage.list_transcripts, newest first (reverse filename order).
    public static func listTranscripts(_ paths: StoragePaths = .standard) -> [TranscriptInfo] {
        ensureNotesDir(paths)
        guard let entries = try? FileManager.default.contentsOfDirectory(
            at: paths.notesDir, includingPropertiesForKeys: [.fileSizeKey, .contentModificationDateKey])
        else { return [] }
        return entries
            .filter { $0.pathExtension == "txt" }
            .sorted { $0.lastPathComponent > $1.lastPathComponent }
            .map { file in
                let values = try? file.resourceValues(forKeys: [.fileSizeKey, .contentModificationDateKey])
                let df = DateFormatter()
                df.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
                df.locale = Locale(identifier: "en_US_POSIX")
                df.timeZone = .current
                return TranscriptInfo(
                    id: file.deletingPathExtension().lastPathComponent,
                    path: file.path,
                    name: file.lastPathComponent,
                    size: Int64(values?.fileSize ?? 0),
                    modified: values.map { df.string(from: $0.contentModificationDate ?? .distantPast) } ?? ""
                )
            }
    }

    /// storage.read_transcript, with the path-traversal guard.
    public static func readTranscript(_ transcriptID: String, paths: StoragePaths = .standard) -> String? {
        let dir = paths.notesDir.standardizedFileURL
        let path = dir.appendingPathComponent("\(transcriptID).txt").standardizedFileURL
        guard path.path.hasPrefix(dir.path + "/") else {
            TrnscrbLog.shared.warning("Path traversal blocked for transcript_id=\(transcriptID)")
            return nil
        }
        guard FileManager.default.fileExists(atPath: path.path) else { return nil }
        return try? String(contentsOf: path, encoding: .utf8)
    }

    // MARK: - Live session / app state / PTT check request

    static func liveSessionFile(_ paths: StoragePaths) -> URL {
        paths.configDir.appendingPathComponent("live_session.json")
    }
    static func appStateFile(_ paths: StoragePaths) -> URL {
        paths.configDir.appendingPathComponent("app_state.json")
    }
    static func pttCheckRequestFile(_ paths: StoragePaths) -> URL {
        paths.configDir.appendingPathComponent("ptt_check_request.json")
    }
    static func bookmarksFile(_ paths: StoragePaths) -> URL {
        paths.configDir.appendingPathComponent("bookmarks.json")
    }

    static func pidAlive(_ pid: Int) -> Bool {
        kill(Int32(pid), 0) == 0
    }

    /// storage.set_live_session
    public static func setLiveSession(
        path: URL,
        meetingName: String = "",
        startedAt: Date? = nil,
        paths: StoragePaths = .standard
    ) {
        var payload: [String: JSONValue] = [
            "path": .string(path.path),
            "pid": .number(Double(ProcessInfo.processInfo.processIdentifier)),
            "meeting": .string(meetingName),
        ]
        if let startedAt {
            payload["started_at"] = .string(ISO8601LocalFormatter.string(from: startedAt))
        }
        writeJSON(.object(payload), to: liveSessionFile(paths))
    }

    /// storage.get_live_session_info — validated against the recorder still
    /// being alive, so a crashed session never looks live.
    public static func getLiveSessionInfo(paths: StoragePaths = .standard) -> [String: JSONValue]? {
        guard let data = readJSON(liveSessionFile(paths)) else { return nil }
        guard let pid = data["pid"]?.number, let pathStr = data["path"]?.string else { return nil }
        guard pidAlive(Int(pid)) else { return nil }
        let p = URL(fileURLWithPath: pathStr)
        guard FileManager.default.fileExists(atPath: p.path) else { return nil }
        return data.object
    }

    public static func getLiveSession(paths: StoragePaths = .standard) -> URL? {
        guard let info = getLiveSessionInfo(paths: paths), let s = info["path"]?.string else {
            return nil
        }
        return URL(fileURLWithPath: s)
    }

    /// storage.clear_live_session
    public static func clearLiveSession(paths: StoragePaths = .standard) {
        try? FileManager.default.removeItem(at: liveSessionFile(paths))
        try? FileManager.default.removeItem(at: bookmarksFile(paths))
    }

    /// storage.read_bookmarks
    public static func readBookmarks(paths: StoragePaths = .standard) -> [JSONValue] {
        guard let v = readJSON(bookmarksFile(paths))?.array else { return [] }
        return v
    }

    /// storage.add_bookmark — the current moment of the running recording.
    @discardableResult
    public static func addBookmark(label: String = "", paths: StoragePaths = .standard) -> Double? {
        guard let info = getLiveSessionInfo(paths: paths),
              let startedStr = info["started_at"]?.string
        else { return nil }
        guard let started = ISO8601LocalFormatter.date(from: startedStr) else { return nil }
        let offset = max(0.0, Date().timeIntervalSince(started))
        var marks = readBookmarks(paths: paths)
        marks.append(.object(["at": .number(offset), "label": .string(label.trimmingCharacters(in: .whitespaces))]))
        writeJSON(.array(marks), to: bookmarksFile(paths))
        TrnscrbLog.shared.info("Bookmark at \(Int(offset))s")
        return offset
    }

    /// storage.write_app_state
    public static func writeAppState(_ fields: [String: JSONValue], paths: StoragePaths = .standard) {
        var state = readJSON(appStateFile(paths))?.object ?? [String: JSONValue]()
        for (k, v) in fields { state[k] = v }
        state["pid"] = .number(Double(ProcessInfo.processInfo.processIdentifier))
        writeJSON(.object(state), to: appStateFile(paths))
    }

    /// storage.read_app_state — None when the publisher is gone.
    public static func readAppState(paths: StoragePaths = .standard) -> [String: JSONValue]? {
        guard let data = readJSON(appStateFile(paths)) else { return nil }
        guard let pid = data["pid"]?.number, pidAlive(Int(pid)) else { return nil }
        return data.object
    }

    /// storage.write_ptt_check_request
    public static func writePTTCheckRequest(nonce: String, paths: StoragePaths = .standard) {
        writeJSON(.object([
            "nonce": .string(nonce),
            "t": .number(Date().timeIntervalSince1970),
        ]), to: pttCheckRequestFile(paths))
    }

    /// storage.take_ptt_check_request — read and drop.
    public static func takePTTCheckRequest(paths: StoragePaths = .standard) -> [String: JSONValue]? {
        guard let data = readJSON(pttCheckRequestFile(paths)) else { return nil }
        try? FileManager.default.removeItem(at: pttCheckRequestFile(paths))
        return data.object
    }

    static func dictationStartRequestFile(_ paths: StoragePaths) -> URL {
        paths.configDir.appendingPathComponent("dictation_start.json")
    }

    /// Ask the running app to start a dictation with this preset.
    public static func writeDictationStartRequest(
        preset: String, saveNote: Bool, paths: StoragePaths = .standard
    ) {
        writeJSON(.object([
            "preset": .string(preset),
            "save_note": .bool(saveNote),
            "t": .number(Date().timeIntervalSince1970),
        ]), to: dictationStartRequestFile(paths))
    }

    /// storage.take_dictation_start_request — read and drop.
    public static func takeDictationStartRequest(
        paths: StoragePaths = .standard
    ) -> [String: JSONValue]? {
        guard let data = readJSON(dictationStartRequestFile(paths)) else { return nil }
        try? FileManager.default.removeItem(at: dictationStartRequestFile(paths))
        return data.object
    }

    // MARK: - JSON helpers

    static func writeJSON(_ value: JSONValue, to url: URL) {
        do {
            try FileManager.default.createDirectory(
                at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.sortedKeys]
            try encoder.encode(value).write(to: url)
        } catch {
            TrnscrbLog.shared.debug("Could not write \(url.lastPathComponent): \(error)")
        }
    }

    static func readJSON(_ url: URL) -> JSONValue? {
        guard let data = try? Data(contentsOf: url) else { return nil }
        return try? JSONDecoder().decode(JSONValue.self, from: data)
    }
}

/// Naive local ISO timestamp with second precision (matches the local
/// datetime.isoformat() values the Python side writes for started_at).
public enum ISO8601LocalFormatter {
    public static func string(from date: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .current
        return f.string(from: date)
    }

    public static func date(from iso: String) -> Date? {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .current
        return f.date(from: iso)
    }
}