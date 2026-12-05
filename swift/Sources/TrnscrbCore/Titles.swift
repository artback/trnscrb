import Foundation

/// Port of trnscrb/titles.py — derive human-readable meeting titles.
/// Pure logic, no file I/O, no OS surface.

public enum Titles {

    // MARK: - Generic-name filter

    /// Names that carry no meeting-specific information — worth replacing
    /// with a content title. Matched case-insensitively.
    static let genericNames: Set<String> = [
        "",
        "meeting",
        "google meet",
        "zoom",
        "microsoft teams",
        "teams",
        "slack huddle",
        "webex",
        "around",
        "tuple",
        "loom",
        "facetime",
        "discord",
    ]

    /// Regex for `^meeting-\d+$` (case-insensitive).
    private static let meetingStampPattern = "^(?-i)meeting-[0-9]+$"

    /// True if the meeting name is a placeholder worth replacing with a title.
    public static func isGeneric(name: String?) -> Bool {
        let normalized = (name ?? "").trimmingCharacters(in: .whitespaces)
            .lowercased()
        return genericNames.contains(normalized) || isMeetingStamp(normalized)
    }

    private static func isMeetingStamp(_ s: String) -> Bool {
        guard let re = try? NSRegularExpression(pattern: meetingStampPattern) else {
            return false
        }
        let range = NSRange(s.startIndex..<s.endIndex, in: s)
        guard let match = re.firstMatch(in: s, range: range) else { return false }
        return match.range.lowerBound == 0 && match.range.upperBound == s.utf16.count
    }

    // MARK: - Stopwords

    private static let stopwords: Set<String> = [
        "the", "a", "an", "and", "or", "but", "so", "to", "of", "in",
        "on", "at", "for", "with", "is", "was", "are", "were", "be",
        "been", "it", "its", "this", "that", "these", "those", "i",
        "you", "we", "they", "he", "she", "me", "them", "us", "my",
        "your", "our", "their", "do", "did", "does", "have", "has",
        "had", "will", "would", "can", "could", "should", "just",
        "like", "yeah", "okay", "ok", "right", "know", "think",
        "going", "get", "got", "one", "really", "actually", "well",
        "there", "here", "what", "when", "where", "how", "why",
        "who", "not", "no", "yes", "about", "from", "then", "than",
        "some", "much", "more", "very", "good", "now",
    ]

    // MARK: - From enrichment

    /// Pull the TITLE the summary model emitted, if any.
    public static func fromEnrichment(enrichment: String?) -> String? {
        guard let enrichment, !enrichment.isEmpty else { return nil }
        let lines = enrichment.split(separator: "\n", omittingEmptySubsequences: false)
        for (i, line) in lines.enumerated() {
            let stripped = line.trimmingCharacters(in: .whitespaces)
            guard stripped.uppercased().hasPrefix("TITLE:") else { continue }
            let afterColon = stripped.split(separator: ":", maxSplits: 1, omittingEmptySubsequences: false)
            let inline = afterColon.count > 1
                ? String(afterColon[1]).trimmingCharacters(in: .whitespaces)
                : ""
            if !inline.isEmpty {
                return Titles.cleanTitle(inline)
            }
            // Value on the following line
            for nxt in lines[(i + 1)...] {
                if !nxt.trimmingCharacters(in: .whitespaces).isEmpty {
                    return cleanTitle(String(nxt))
                }
            }
            return nil
        }
        return nil
    }

    // MARK: - Local keyword fallback

    /// Keyword-based fallback title when no LLM summary is available.
    public static func local(segments: [MeetingSegment]) -> String? {
        var counts: [String: Int] = [:]
        var insertionOrder: [String] = []
        let pattern = "[A-Za-z][A-Za-z'-]{2,}"
        let re = try? NSRegularExpression(pattern: pattern)

        for seg in segments {
            let text = seg.text
            let range = NSRange(text.startIndex..<text.endIndex, in: text)
            let matches = re?.matches(in: text, range: range) ?? []
            for match in matches {
                let sw = match.range
                let start = text.utf16.index(text.utf16.startIndex, offsetBy: sw.lowerBound)
                let end = text.utf16.index(text.utf16.startIndex, offsetBy: sw.upperBound)
                let word = String(text[start..<end])
                let low = word.lowercased()
                if !stopwords.contains(low) {
                    if counts[low] == nil {
                        counts[low] = 1
                        insertionOrder.append(low)
                    } else {
                        counts[low]! += 1
                    }
                }
            }
        }

        // Sort by count descending; ties break by first-insertion order.
        let sorted = insertionOrder.sorted { a, b in
            (counts[a] ?? 0) > (counts[b] ?? 0)
        }

        // Top 4 with count >= 2
        var top: [String] = []
        for word in sorted {
            if top.count >= 4 { break }
            if counts[word]! >= 2 { top.append(word) }
        }

        if top.count < 2 { return nil }
        let joined = top.prefix(3).map { $0.capitalized }.joined(separator: " ")
        return cleanTitle(joined)
    }

    // MARK: - Clean

    /// Drop trailing period, truncate to 60 chars, trim whitespace and quotes.
    public static func cleanTitle(_ title: String) -> String {
        var t = title.trimmingCharacters(in: .whitespaces)
        t = t.trimmingCharacters(in: CharacterSet(charactersIn: "\"'"))
        t = t.trimmingCharacters(in: .whitespaces)
        // Collapse internal whitespace
        if let re = try? NSRegularExpression(pattern: "\\s+") {
            t = re.stringByReplacingMatches(
                in: t, range: NSRange(t.startIndex..<t.endIndex, in: t),
                withTemplate: " ")
        }
        // Drop trailing period(s); keep it short enough for a filename.
        while t.hasSuffix(".") {
            t = String(t.dropLast())
        }
        // Truncate to 60 chars
        if t.unicodeScalars.count > 60 {
            t = String(t.unicodeScalars.prefix(60))
        }
        t = t.trimmingCharacters(in: .whitespaces)
        return t
    }
}

// MARK: - Public segment type for local()

public struct MeetingSegment: Sendable, Hashable {
    public var text: String

    public init(text: String) {
        self.text = text
    }
}