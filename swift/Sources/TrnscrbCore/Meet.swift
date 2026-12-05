import Foundation

// MARK: - Regex patterns

private let turnRe = try! NSRegularExpression(
    pattern: "^\\s*([^:\\n]{1,60}?)\\s*:\\s*(\\S.*)$",
    options: []
)
private let timestampRe = try! NSRegularExpression(
    pattern: "^\\s*\\d{1,2}:\\d{2}(?:\\d{2})?\\s*$",
    options: []
)
private let timestampPrefixRe = try! NSRegularExpression(
    pattern: "^\\d{1,2}:\\d{2}(?:\\d{2})?\\s*",
    options: []
)
private let wordPatternRe = try! NSRegularExpression(
    pattern: "[\\w']+",
    options: []
)

// MARK: - Constants

private let _minVoteWords = 12
private let _minVoteShare = 0.6
private let _minSimilarity = 0.6

private let _headerKeys: Set<String> = [
    "attendees", "participants", "transcript", "date", "meeting",
    "notes", "summary", "duration", "organizer",
]

// MARK: - Internal type

struct SeenPair: Hashable {
    let heard: String
    let actual: String
}

// MARK: - Helpers

private func words(_ text: String) -> [String] {
    let lower = text.lowercased()
    let range = NSRange(lower.startIndex..<lower.endIndex, in: lower)
    let matches = wordPatternRe.matches(in: lower, options: [], range: range)
    return matches.map {
        String((lower as NSString).substring(with: $0.range))
    }
}

private func looksLikeName(_ candidate: String) -> Bool {
    guard candidate.rangeOfCharacter(from: CharacterSet.decimalDigits) == nil else { return false }
    let wc = candidate.split(separator: " ").count
    return wc >= 1 && wc <= 5
}

private func regexEscapeNS(_ s: String) -> String {
    var out = ""
    for c in s {
        if ".*+?^${}()[]|\\".contains(c) {
            out.append("\\")
        }
        out.append(c)
    }
    return out
}

// MARK: - Public API

/// Turns as `[{speaker, text}]` from an exported Meet transcript.
public func meetParse(_ path: URL) -> [[String: String]] {
    var raw: String
    do {
        raw = try String(contentsOf: path, encoding: .utf8)
    } catch {
        TrnscrbLog.shared.warning("Could not read Meet transcript \(path.lastPathComponent)")
        return []
    }

    var turns: [[String: String]] = []
    for line in raw.split(separator: "\n", omittingEmptySubsequences: false) {
        let lineStr = String(line)
        guard !lineStr.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else { continue }
        if timestampRe.firstMatch(in: lineStr, options: [],
                                  range: NSRange(lineStr.startIndex..<lineStr.endIndex, in: lineStr)) != nil {
            continue
        }
        if let match = turnRe.firstMatch(in: lineStr, options: [],
                                         range: NSRange(lineStr.startIndex..<lineStr.endIndex, in: lineStr)) {
            let speaker = (lineStr as NSString).substring(with: match.range(at: 1)).trimmingCharacters(in: .whitespaces)
            let text = (lineStr as NSString).substring(with: match.range(at: 2)).trimmingCharacters(in: .whitespaces)
            let speakerKey = speaker.lowercased().trimmingCharacters(in: .whitespacesAndNewlines)
                .trimmingCharacters(in: CharacterSet(charactersIn: ":"))
            guard !_headerKeys.contains(speakerKey) else { continue }
            let cleanedSpeaker = timestampPrefixRe.stringByReplacingMatches(
                in: speaker, options: [],
                range: NSRange(speaker.startIndex..<speaker.endIndex, in: speaker),
                withTemplate: ""
            ).trimmingCharacters(in: .whitespaces)
            guard !cleanedSpeaker.isEmpty, looksLikeName(cleanedSpeaker) else { continue }
            turns.append(["speaker": cleanedSpeaker, "text": text])
        } else if !turns.isEmpty,
                  lineStr.hasPrefix(" ") || lineStr.hasPrefix("\t") {
            turns[turns.count - 1]["text"] =
                (turns[turns.count - 1]["text"] ?? "") + " " + lineStr.trimmingCharacters(in: .whitespaces)
        }
    }
    TrnscrbLog.shared.info("Parsed \(turns.count) turn(s) from \(path.lastPathComponent)")
    return turns
}

/// Our own saved transcript, back into `[{speaker, text}]` blocks.
public func meetParseTranscript(_ text: String) -> [[String: String]] {
    let separator = Transcript.separator
    let parts = text.split(separator: separator, maxSplits: 1, omittingEmptySubsequences: false)
    guard parts.count >= 2 else { return [] }
    let body = String(parts[1])

    var blocks: [[String: String]] = []
    for line in body.split(separator: "\n", omittingEmptySubsequences: false) {
        let lineStr = String(line)
        let stripped = lineStr.trimmingCharacters(in: .whitespaces)
        guard !stripped.isEmpty else { continue }
        if stripped.hasPrefix("[") && stripped.hasSuffix("]") {
            let inner = String(stripped.dropFirst().dropLast())
            blocks.append(["speaker": inner, "text": ""])
            continue
        }
        guard !blocks.isEmpty else { continue }
        let spoken = timestampPrefixRe.stringByReplacingMatches(
            in: stripped, options: [],
            range: NSRange(stripped.startIndex..<stripped.endIndex, in: stripped),
            withTemplate: ""
        ).trimmingCharacters(in: .whitespaces)
        if blocks.last != nil {
            var updated = blocks[blocks.count - 1]
            updated["text"] = ((updated["text"] ?? "") + " " + spoken).trimmingCharacters(in: .whitespaces)
            blocks[blocks.count - 1] = updated
        }
    }
    return blocks
}

/// Which real name belongs to each of our diarized labels.
public func meetMapSpeakers(ours: [[String: String]], theirs: [[String: String]]) -> [String: String] {
    guard !ours.isEmpty, !theirs.isEmpty else { return [:] }

    var votes: [String: [String: Int]] = [:]
    for turn in theirs {
        let turnWords = words(turn["text"] ?? "")
        guard turnWords.count >= 3 else { continue }

        var bestIndex = -1
        var bestScore = 0.0
        for (index, block) in ours.enumerated() {
            let ourWords = words(block["text"] ?? "")
            guard !ourWords.isEmpty else { continue }
            let score = Difflib.SequenceMatcher(
                a: turnWords, b: ourWords, autojunk: true
            ).quickRatio()
            if score > bestScore {
                bestIndex = index
                bestScore = score
            }
        }
        guard bestIndex >= 0, bestScore >= _minSimilarity else { continue }

        let label = ours[bestIndex]["speaker"] ?? ""
        var tally = votes[label] ?? [:]
        let turnSpeaker = turn["speaker"] ?? ""
        tally[turnSpeaker] = (tally[turnSpeaker] ?? 0) + turnWords.count
        votes[label] = tally
    }

    var mapping: [String: String] = [:]
    for (label, tally) in votes {
        let total = tally.values.reduce(0, +)
        let bestResult = tally.max { lhs, rhs in lhs.value < rhs.value }
        guard let name = bestResult?.key, let count = bestResult?.value else { continue }
        guard count >= _minVoteWords, Double(count) / Double(total) >= _minVoteShare else {
            TrnscrbLog.shared.debug("Leaving \(label) unnamed: best \(name) has \(count)/\(total) words")
            continue
        }
        mapping[label] = name
    }
    return mapping
}

/// Rewrite our speaker headings with the real names.
public func meetApplyNames(_ text: String, _ mapping: [String: String]) -> String {
    guard !mapping.isEmpty else { return text }
    var result = text
    for (label, name) in mapping {
        result = result.replacingOccurrences(of: "[\(label)]", with: "[\(name)]")
        do {
            let escapedLabel = regexEscapeNS(label)
            let pattern = try NSRegularExpression(
                pattern: "^  \(escapedLabel)\\b",
                options: [.anchorsMatchLines])
            result = pattern.stringByReplacingMatches(
                in: result, options: [],
                range: NSRange(result.startIndex..<result.endIndex, in: result),
                withTemplate: "  \(name)"
            )
        } catch {
            TrnscrbLog.shared.debug("Invalid regex for apply_names: \(label)")
        }
    }
    return result
}

/// (heard, actual) pairs where our text and Meet's disagree on one word.
public func meetGlossaryCandidates(ours: [[String: String]],
                                   theirs: [[String: String]]) -> [(String, String)] {
    let oursText = ours.map { $0["text"] ?? "" }.joined(separator: " ")
    let theirsText = theirs.map { $0["text"] ?? "" }.joined(separator: " ")
    let a = words(oursText)
    let b = words(theirsText)
    guard !a.isEmpty, !b.isEmpty else { return [] }

    let matcher = Difflib.SequenceMatcher(a: a, b: b, autojunk: false)
    var seen: [SeenPair: Int] = [:]
    for opcode in matcher.getOpcodes() {
        guard opcode.tag == .replace, opcode.i2 <= a.count, opcode.j2 <= b.count else {
            continue
        }
        let oursRun = a[opcode.i1..<opcode.i2]
        let theirsRun = b[opcode.j1..<opcode.j2]

        let heard: String
        let actual: String

        if theirsRun.count == 1, oursRun.count >= 1, oursRun.count <= 3 {
            heard = oursRun.joined(separator: " ")
            actual = theirsRun.first ?? ""
        } else if oursRun.count == 1, theirsRun.count >= 2, theirsRun.count <= 3 {
            heard = oursRun.first ?? ""
            actual = theirsRun.joined(separator: " ")
        } else {
            continue
        }

        guard heard != actual,
              actual.replacingOccurrences(of: " ", with: "").count >= 4 else {
            continue
        }
        let pair = SeenPair(heard: heard, actual: actual)
        seen[pair, default: 0] += 1
    }

    var results: [(String, String)] = []
    let filteredItems = Array(seen.filter { $0.value >= 2 })
    let countedResults = _countedPairResults(from: filteredItems)
    let rankedResults = _rankResults(countedResults)
    for item in rankedResults {
        results.append((item.0, item.1))
    }
    return results
}

private func _countedPairResults(from filtered: [(SeenPair, Int)]) -> [(String, String, Int)] {
    var items: [(String, String, Int)] = []
    for (pair, cnt) in filtered {
        items.append((pair.heard, pair.actual, cnt))
    }
    return items
}

private func _rankResults(_ items: [(String, String, Int)]) -> [(String, String)] {
    let sorted = items.sorted { $0.2 != $1.2 ? $0.2 > $1.2 : $0.0 < $1.0 }
    var results: [(String, String)] = []
    for item in sorted {
        results.append((item.0, item.1))
    }
    return results
}