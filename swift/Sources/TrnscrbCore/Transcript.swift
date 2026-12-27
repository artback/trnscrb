import Foundation

/// Port of the transcript rendering and text-cleanup code in
/// trnscrb/storage.py. Transcript files written here must be byte-identical
/// to what the Python app writes, so the two apps can share a notes folder.

public struct TranscriptSegment: Sendable, Hashable {
    public var start: Double
    public var end: Double
    public var speaker: String?
    public var text: String

    public init(start: Double, end: Double, speaker: String? = nil, text: String) {
        self.start = start
        self.end = end
        self.speaker = speaker
        self.text = text
    }
}

public struct Bookmark: Sendable, Hashable {
    public var at: Double
    public var label: String

    public init(at: Double, label: String = "") {
        self.at = at
        self.label = label
    }
}

public enum Transcript {
    /// trnscrb/storage.py _SEPARATOR
    public static let separator = String(repeating: "=", count: 60)
    public static let liveMarkers = ["[Recording in progress", "[Live — recording in progress"]
    public static let interruptedNote = "[Recording was interrupted]"

    // MARK: - Time formatting

    /// Python int() truncates toward zero; Swift Int() does the same.
    static func trunc(_ d: Double) -> Int { Int(d) }

    /// storage._fmt_time: "MM:SS", zero-padded, minutes may exceed 99.
    public static func mmss(_ seconds: Double) -> String {
        let t = trunc(seconds)
        return String(format: "%02d:%02d", t / 60, t % 60)
    }

    /// analytics._fmt_duration: "3m05s", "2h07m" past one hour.
    public static func duration(_ seconds: Double) -> String {
        let t = trunc(seconds)
        let m = t / 60, s = t % 60
        if m >= 60 {
            return "\(m / 60)h\(String(format: "%02d", m % 60))m"
        }
        return "\(m)m\(String(format: "%02d", s))s"
    }

    static func stamp(_ date: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd HH:mm"
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .current
        return f.string(from: date)
    }

    static func stampFull(_ date: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd_HH-mm-ss"
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .current
        return f.string(from: date)
    }

    /// Parse the naive local ISO timestamp the fixture generator emits
    /// (matches Python datetime.fromisoformat on local wall-clock values).
    public static func localDate(_ iso: String) -> Date {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .current
        return f.date(from: iso) ?? .distantPast
    }

    // MARK: - Text cleanup

    /// ICU/NSRegularExpression replacement, returning the input unchanged when
    /// the pattern itself is invalid (unreachable for the fixed patterns).
    static func regexReplace(_ pattern: String, _ text: String, with replacement: String,
                             options: NSRegularExpression.Options = []) -> String {
        guard let re = try? NSRegularExpression(pattern: pattern, options: options) else {
            return text
        }
        return re.stringByReplacingMatches(
            in: text, options: [], range: NSRange(text.startIndex..<text.endIndex, in: text),
            withTemplate: replacement
        )
    }

    /// storage.py _FILLER_WORDS — hesitation sounds only, deliberately no
    /// discourse markers. Longest-first, word-bounded, case-insensitive.
    static let fillerPattern = "\\b(?:uhm|umm|erm|hmm|mhm|euh|um|uh|ah|eh|hm|mm|öh|äh)\\b"

    /// storage.clean_filler_words
    public static func cleanFillerWords(_ text: String) -> String {
        var out = regexReplace(fillerPattern, text, with: "", options: [.caseInsensitive])
        out = regexReplace(",(?:\\s*,)+", out, with: ", ")
        out = regexReplace("[\\s,]+\\z", out, with: "")
        out = regexReplace("\\A[\\s,]+", out, with: "")
        out = regexReplace("\\s{2,}", out, with: " ")
        return out.trimmingCharacters(in: .whitespaces)
    }

    /// storage.py _STUTTER_WORDS
    static let stutterWords: Set<String> = [
        "i", "you", "it", "the", "a", "an", "to", "and", "that", "we", "they",
        "he", "she", "is", "was", "of", "in", "on", "so", "but", "or", "our",
        "my", "your", "this", "these", "there", "their", "be", "do", "did",
        "have", "has", "just", "like", "well", "it's", "i'm", "i've", "that's",
        "you're", "we're", "they're", "there's", "he's", "she's", "don't",
        "doesn't", "didn't",
    ]

    /// _norm_word: strip surrounding non-word chars, casefold for compare.
    static func normWord(_ token: String) -> String {
        casefold(regexReplace("\\A\\W+|\\W+\\z", token, with: ""))
    }

    /// Python str.casefold() — lowercased plus the casefold-only mappings for
    /// characters that show up in transcripts (Latin, Greek, ligatures).
    /// Entries reproduce this Python interpreter's casefold table; for every
    /// other character lowercasing already agrees with casefolding.
    static func casefold(_ s: String) -> String {
        var out = s
        let table: [(String, String)] = [
            ("\u{00B5}", "\u{03BC}"),
            ("\u{00DF}", "ss"),
            ("\u{0149}", "\u{01C9}n"),
            ("\u{017F}", "s"),
            ("\u{01F0}", "j\u{030C}"),
            ("\u{0345}", "\u{03B9}"),
            ("\u{0390}", "\u{03B9}\u{0308}\u{0301}"),
            ("\u{03B0}", "\u{03C2}\u{0308}\u{0301}"),
            ("\u{03C2}", "\u{03C3}"),
            ("\u{03D0}", "\u{03C2}"),
            ("\u{03D1}", "\u{03B8}"),
            ("\u{03D5}", "\u{03C6}"),
            ("\u{03D6}", "\u{03C0}"),
            ("\u{03F0}", "\u{03BA}"),
            ("\u{03F1}", "\u{03C1}"),
            ("\u{03F5}", "\u{03B5}"),
            ("\u{0587}", "\u{0565}\u{0582}"),
            ("\u{1E96}", "h\u{0331}"),
            ("\u{1E97}", "t\u{0308}"),
            ("\u{1E98}", "w\u{030A}"),
            ("\u{1E99}", "y\u{030A}"),
            ("\u{1E9A}", "a\u{02BE}"),
            ("\u{1E9B}", "\u{1E61}"),
            ("\u{1E9E}", "ss"),
            ("\u{2126}", "\u{03C9}"),
            ("\u{FB00}", "ff"),
            ("\u{FB01}", "fi"),
            ("\u{FB02}", "fl"),
            ("\u{FB03}", "ffi"),
            ("\u{FB04}", "ffl"),
            ("\u{FB05}", "st"),
            ("\u{FB06}", "st"),
        ]
        for (from, to) in table {
            out = out.replacingOccurrences(of: from, with: to)
        }
        return out.lowercased()
    }

    static func trailingPunct(_ s: String) -> String? {
        guard let m = s.regexMatch("[.,;:!?…]+\\z") else { return nil }
        let str = m.group(0, in: s)
        return str.isEmpty ? nil : str
    }

    /// storage.collapse_repeats
    public static func collapseRepeats(_ text: String) -> String {
        let tokens = text.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        if tokens.count < 2 { return text }

        var deduped: [String] = []
        var i = 0
        while i < tokens.count {
            let word = normWord(tokens[i])
            if word.isEmpty {
                deduped.append(tokens[i])
                i += 1
                continue
            }
            var j = i + 1
            while j < tokens.count && normWord(tokens[j]) == word { j += 1 }
            let run = Array(tokens[i..<j])
            if run.count == 1 {
                deduped.append(run[0])
            } else {
                let keep = (stutterWords.contains(word) || run.count >= 3) ? 1 : 2
                deduped.append(contentsOf: Array(run.prefix(keep)))
                var tail = ""
                for dropped in run.dropFirst(keep) {
                    if let p = trailingPunct(dropped) { tail = p }
                }
                if !tail.isEmpty,
                   let lastIdx = deduped.indices.last,
                   trailingPunct(deduped[lastIdx]) == nil {
                    deduped[lastIdx] += tail
                }
            }
            i = j
        }

        var k = 0
        while k + 3 < deduped.count {
            let a = normWord(deduped[k])
            let b = normWord(deduped[k + 1])
            let c = normWord(deduped[k + 2])
            let d = normWord(deduped[k + 3])
            if !a.isEmpty && !b.isEmpty && a == c && b == d {
                deduped.removeSubrange((k + 2)..<(k + 4))
            } else {
                k += 1
            }
        }

        return deduped.joined(separator: " ")
    }

    /// storage.readable_text: filler strip, then stutter collapse.
    public static func readableText(_ text: String) -> String {
        collapseRepeats(cleanFillerWords(text))
    }

    // MARK: - Transcript rendering

    /// storage.format_transcript (kind == "meeting").
    public static func formatMeeting(
        segments: [TranscriptSegment],
        startedAt: Date,
        meetingName: String,
        source: String? = nil,
        bookmarks: [Bookmark] = [],
        health: Analytics.CaptureHealth? = nil,
        aiSummary: String? = nil
    ) -> String {
        let duration = segments.isEmpty ? "00:00" : mmss(segments[segments.count - 1].end)
        var lines: [String] = [
            "Meeting: \(meetingName)",
            "Date:    \(stamp(startedAt))",
            "Duration: \(duration)",
        ]
        if let source, !source.isEmpty {
            lines.append("Source:  \(source)")
        }

        let block = (aiSummary ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        if !block.isEmpty {
            lines += ["", block]
        }
        if let health, let capture = Analytics.formatCaptureHealth(health) {
            lines += ["", capture]
        }
        let talk = Analytics.talkTime(segments)
        if let talk, let summary = Analytics.formatTalkTime(talk) {
            lines += ["", summary]
        }

        let marks = bookmarks.sorted { $0.at < $1.at }
        if !marks.isEmpty {
            lines += ["", "Bookmarks:"]
            for mark in marks {
                lines.append(starLine(mark))
            }
        }

        lines += ["", separator, ""]

        var pending = Array(marks)
        var currentSpeaker: String?
        for seg in segments {
            let start = seg.start
            while let first = pending.first, first.at <= start {
                pending.removeFirst()
                lines.append("")
                lines.append(starLine(first))
                lines.append("")
                currentSpeaker = nil
            }
            let speaker = (seg.speaker?.isEmpty == false) ? seg.speaker! : "Unknown"
            if speaker != currentSpeaker {
                if currentSpeaker != nil { lines.append("") }
                lines.append("[\(speaker)]")
                currentSpeaker = speaker
            }
            lines.append("  \(mmss(seg.start))  \(readableText(seg.text))")
        }
        for mark in pending {
            lines.append(starLine(mark))
        }

        return lines.joined(separator: "\n")
    }

    static func starLine(_ mark: Bookmark) -> String {
        let label = mark.label.trimmingCharacters(in: .whitespaces)
        let base = "  ⭐ \(mmss(mark.at))"
        return label.isEmpty ? base : base + "  \(label)"
    }

    static let dictationLabels = ["message": "Message", "brain-dump": "Brain dump"]

    /// storage._format_dictation
    public static func formatDictation(
        segments: [TranscriptSegment],
        startedAt: Date,
        kind: String
    ) -> String {
        let duration = segments.isEmpty ? "00:00" : mmss(segments[segments.count - 1].end)
        let label = dictationLabels[kind] ?? Self.titled(kind.replacingOccurrences(of: "-", with: " "))
        var lines = [
            label,
            "Date:    \(stamp(startedAt))",
            "Duration: \(duration)",
            "",
            separator,
            "",
        ]
        let body = segments
            .map { $0.text.trimmingCharacters(in: .whitespaces) }
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        if !body.isEmpty {
            lines.append(body)
        }
        return lines.joined(separator: "\n")
    }

    /// str.replace("-"," ").title() equivalent for slug-like kinds.
    static func titled(_ s: String) -> String {
        s.split(separator: " ").map { w in
            guard let first = w.first else { return "" }
            return first.uppercased() + w.dropFirst().lowercased()
        }.joined(separator: " ")
    }

    /// storage.format_transcript dispatch: dictation kinds render raw.
    public static func format(
        segments: [TranscriptSegment],
        startedAt: Date,
        meetingName: String,
        bookmarks: [Bookmark] = [],
        health: Analytics.CaptureHealth? = nil,
        aiSummary: String? = nil,
        kind: String = "meeting"
    ) -> String {
        kind == "meeting"
            ? formatMeeting(segments: segments, startedAt: startedAt, meetingName: meetingName,
                            bookmarks: bookmarks, health: health, aiSummary: aiSummary)
            : formatDictation(segments: segments, startedAt: startedAt, kind: kind)
    }
}