import Foundation

/// Port of trnscrb/obsidian.py. All fs/config access is injected via
/// `ObsidianContext` so tests run against a temp directory.

// MARK: - Context

public struct ObsidianContext {
    public var obsidianConfigPath: String
    public var notesDir: URL
    public var configDir: URL
    public var glossaryTerms: [String]
    public init(obsidianConfigPath: String, notesDir: URL, configDir: URL, glossaryTerms: [String] = []) {
        self.obsidianConfigPath = obsidianConfigPath
        self.notesDir = notesDir
        self.configDir = configDir
        self.glossaryTerms = glossaryTerms
    }
    public static let standard = ObsidianContext(
        obsidianConfigPath: "\(NSHomeDirectory())/Library/Application Support/obsidian/obsidian.json",
        notesDir: URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("meeting-notes"),
        configDir: URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".config/trnscrb"))
}

// MARK: - Regexes (compiled once)

private let _UNSAFE_RE = try! NSRegularExpression(pattern: "[\\\\/:*?\"<>|#^\\[\\]]", options: [])
private let _NOT_A_PERSON = try! NSRegularExpression(
    pattern: "^(SPEAKER_\\d+|Them|Me|Unknown|Participant \\d+)$",
    options: [.anchorsMatchLines, .caseInsensitive])
private let _SERIES_NOISE = try! NSRegularExpression(
    pattern: "\\s*[-\\u2013\\u2014]?\\s*(\\d{4}-\\d{2}-\\d{2}|\\d{1,2}/\\d{1,2}(?:/\\d{2,4})?|week \\d+|#\\d+|\\(\\d+\\))\\s*$",
    options: [.anchorsMatchLines, .caseInsensitive])
private let _SPEAKER_LINE = try! NSRegularExpression(
    pattern: "^\\[([^\\]\\n]{1,60})\\]\\s*$", options: [.anchorsMatchLines])
private let _WS_COLLAPSE = try! NSRegularExpression(pattern: "\\s+", options: [])

private func _reReplace(_ re: NSRegularExpression, text: String, template: String) -> String {
    re.stringByReplacingMatches(in: text, options: [],
        range: NSRange(location: 0, length: (text as NSString).length),
        withTemplate: template)
}

// MARK: - Public API

public enum Obsidian {

    // ── vault resolution ──────────────────────────────────────────────

    /// Vault path from setting or auto-detect; nil when no vault available.
    public static func vaultPath(_ ctx: ObsidianContext) -> URL? {
        if let vaultStr = Settings.get("obsidian_vault",
            fileURL: ctx.configDir.appendingPathComponent("settings.json"))?.string,
           !vaultStr.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            let expanded = NSString(string: vaultStr).expandingTildeInPath
            let path = URL(fileURLWithPath: expanded)
            return FileManager.default.fileExists(atPath: path.path) ? path : nil
        }
        return _detectVault(ctx)
    }

    /// Sub-folder inside the vault (Meetings by default).
    public static func meetingsDir(_ ctx: ObsidianContext) -> URL? {
        guard let vault = vaultPath(ctx) else { return nil }
        let sub: String
        if let s = Settings.get("obsidian_subdir",
            fileURL: ctx.configDir.appendingPathComponent("settings.json"))?.string,
           !s.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            sub = s.trimmingCharacters(in: .whitespacesAndNewlines)
        } else { sub = "Meetings" }
        return vault.appendingPathComponent(sub)
    }

    // ── note name ──────────────────────────────────────────────────────

    /// Stable, link-safe note name: '<date> <title>'.
    public static func noteName(meetingName: String, startedAt: Date) -> String {
        let dateStr = _dateFmt().string(from: startedAt)
        var safe = _reReplace(_UNSAFE_RE, text: meetingName, template: "-")
            .trimmingCharacters(in: .whitespaces)
        safe = _reReplace(_WS_COLLAPSE, text: safe, template: " ")
        let final = safe.isEmpty ? "meeting" : safe
        return "\(dateStr) \(final)"
    }

    // ── speakers / topics ──────────────────────────────────────────────

    /// Real names appearing as speaker headings, in order of first appearance.
    public static func speakersIn(_ text: String) -> [String] {
        var found: [String] = []
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard let m = _SPEAKER_LINE.firstMatch(in: trimmed, options: [],
                range: NSRange(location: 0, length: trimmed.utf16.count)) else { continue }
            let range = Range(m.range(at: 1), in: trimmed)
            guard let range else { continue }
            let name = String(trimmed[range]).trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { continue }
            let r = _NOT_A_PERSON.firstMatch(in: name, options: [],
                range: NSRange(location: 0, length: name.utf16.count))
            if r?.range.lowerBound == 0, r?.range.upperBound == name.utf16.count { continue }
            if !found.contains(name) { found.append(name) }
        }
        return found
    }

    /// Glossary terms actually mentioned in the text.
    public static func topicsIn(_ text: String, glossaryTerms: [String]) -> [String] {
        let body = text.lowercased()
        var found: [String] = []
        for term in glossaryTerms {
            guard !term.isEmpty, term.count >= 3 else { continue }
            do {
                let pattern = "\\b\(NSRegularExpression.escapedPattern(for: term.lowercased()))\\b"
                let re = try NSRegularExpression(pattern: pattern, options: [])
                if re.firstMatch(in: body, options: [],
                    range: NSRange(location: 0, length: body.utf16.count)) != nil {
                    found.append(term)
                }
            } catch {
                if body.contains(term.lowercased()) { found.append(term) }
            }
        }
        return found
    }

    /// The recurring series a meeting belongs to, or its own name.
    public static func seriesName(_ meetingName: String) -> String {
        let result = _reReplace(_SERIES_NOISE, text: meetingName, template: "")
        let trimmed = result.trimmingCharacters(in: .whitespaces)
        return trimmed.isEmpty ? meetingName : trimmed
    }

    // ── build note ─────────────────────────────────────────────────────

    /// Transcript wrapped in frontmatter for Obsidian's graph.
    public static func buildNote(meetingName: String, startedAt: Date, text: String,
                                 duration: String = "", glossaryTerms: [String] = []) -> String {
        let people = speakersIn(text)
        let topics = topicsIn(text, glossaryTerms: glossaryTerms)
        let series = seriesName(meetingName)

        let dateStr = _dateFmt().string(from: startedAt)
        let timeStr = _timeFmt().string(from: startedAt)

        var lines: [String] = []
        lines.append("---")
        lines.append("date: \(dateStr)")
        lines.append("time: \(_quote(timeStr))")
        if !duration.isEmpty { lines.append("duration: \(_quote(duration))") }
        lines.append("tags:")
        lines.append("  - meeting")
        if !series.isEmpty && series != meetingName {
            let val = "[[\(_unsafe(series))]]"
            lines.append("series: " + _quote(val))
        }
        var peopleLines: [String] = []
        for p in people {
            let val = "[[\(_unsafe(p))]]"
            peopleLines.append("  - " + _quote(val))
        }
        if !peopleLines.isEmpty {
            lines.append("attendees:")
            lines.append(contentsOf: peopleLines)
        }
        var topicLines: [String] = []
        for t in topics {
            let val = "[[\(_unsafe(t))]]"
            topicLines.append("  - " + _quote(val))
        }
        if !topicLines.isEmpty {
            lines.append("topics:")
            lines.append(contentsOf: topicLines)
        }
        lines.append("---")
        lines.append("")
        return lines.joined(separator: "\n") + "\n" + text
    }

    // ── mirror ─────────────────────────────────────────────────────────

    /// Write the transcript as a vault note. Returns note name for backlinks.
    public static func mirrorTranscript(meetingName: String, startedAt: Date, text: String,
                                        duration: String = "", ctx: ObsidianContext) -> String? {
        let dir = meetingsDir(ctx)
        guard let d = dir else { return nil }
        do {
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            let name = noteName(meetingName: meetingName, startedAt: startedAt)
            let note = buildNote(meetingName: meetingName, startedAt: startedAt,
                                 text: text, duration: duration, glossaryTerms: ctx.glossaryTerms)
            try note.write(to: d.appendingPathComponent("\(name).md"), atomically: true, encoding: .utf8)
            return name
        } catch {
            TrnscrbLog.shared.warning("Could not mirror transcript: \(error)")
            return nil
        }
    }

    /// A dictation note with frontmatter.
    public static func buildDictationNote(preset: String, startedAt: Date, text: String) -> String {
        let dateStr = _dateFmt().string(from: startedAt)
        let timeStr = _timeFmt().string(from: startedAt)
        var lines: [String] = []
        lines.append("---")
        lines.append("date: \(dateStr)")
        lines.append("time: \(_quote(timeStr))")
        lines.append("preset: \(_quote(preset))")
        lines.append("tags:")
        lines.append("  - dictation")
        lines.append("---")
        lines.append("")
        return lines.joined(separator: "\n") + "\n" + text
    }

    /// Write a dictation note as a vault note. Returns note name for backlinks.
    public static func mirrorDictationNote(preset: String, startedAt: Date, text: String,
                                           ctx: ObsidianContext) -> String? {
        let dir = meetingsDir(ctx)
        guard let d = dir else { return nil }
        do {
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            let timeStr = _timeFmt().string(from: startedAt)
            let name = noteName(meetingName: "\(preset) \(timeStr)", startedAt: startedAt)
            let note = buildDictationNote(preset: preset, startedAt: startedAt, text: text)
            try note.write(to: d.appendingPathComponent("\(name).md"), atomically: true, encoding: .utf8)
            return name
        } catch {
            TrnscrbLog.shared.warning("Could not mirror dictation: \(error)")
            return nil
        }
    }

    // ── read / write arbitrary notes ───────────────────────────────────

    /// Write an arbitrary note into the vault.
    @discardableResult
    public static func writeNote(filename: String, text: String, ctx: ObsidianContext) -> URL? {
        let dir = meetingsDir(ctx)
        guard let d = dir else { return nil }
        do {
            try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
            let path = d.appendingPathComponent(filename)
            try text.write(to: path, atomically: true, encoding: .utf8)
            return path
        } catch {
            TrnscrbLog.shared.warning("Could not write \(filename) into vault: \(error)")
            return nil
        }
    }

    /// Read a note from the vault.
    public static func readNote(filename: String, ctx: ObsidianContext) -> String? {
        let dir = meetingsDir(ctx)
        guard let d = dir else { return nil }
        let path = d.appendingPathComponent(filename)
        do { return try String(contentsOf: path, encoding: .utf8) }
        catch { return nil }
    }
}

// MARK: - Private helpers

private func _detectVault(_ ctx: ObsidianContext) -> URL? {
    do {
        let raw = try String(contentsOf: URL(fileURLWithPath: ctx.obsidianConfigPath), encoding: .utf8)
        guard let json = try? JSONSerialization.jsonObject(with: raw.data(using: .utf8)!)
            as? [String: Any] else { return nil }
        guard let vaults = json["vaults"] as? [String: [String: Any]] else { return nil }
        var fallback: URL?
        for entry in vaults.values {
            guard let path = entry["path"] as? String, !path.isEmpty,
                  FileManager.default.fileExists(atPath: path) else { continue }
            if entry["open"] as? Bool == true { return URL(fileURLWithPath: path).standardizedFileURL }
            fallback = fallback ?? URL(fileURLWithPath: path)
        }
        return fallback
    } catch { return nil }
}

private func _unsafe(_ text: String) -> String {
    _reReplace(_UNSAFE_RE, text: text, template: "-")
}

private func _quote(_ value: String) -> String {
    "\"" + value.replacingOccurrences(of: "\"", with: "\\\"") + "\""
}

private func _dateFmt() -> DateFormatter {
    let f = DateFormatter()
    f.dateFormat = "yyyy-MM-dd"
    f.locale = Locale(identifier: "en_US_POSIX")
    return f
}

private func _timeFmt() -> DateFormatter {
    let f = DateFormatter()
    f.dateFormat = "HH:mm"
    f.locale = Locale(identifier: "en_US_POSIX")
    return f
}