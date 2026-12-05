import Foundation

// MARK: - Constants

private let _fuzzyCutoff = 0.86
private let _fuzzyMinLen = 5

private let _commonWords: Set<String> = [
    "i", "the", "yeah", "okay", "so", "and", "but", "we", "they", "it", "im",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "me", "them", "meeting",
    "google", "meet", "zoom",
]

// MARK: - Public API

/// Return the glossary as a list of `{"term": ..., "aliases": [...]}` dicts.
public func glossaryLoad(paths: StoragePaths = .standard) -> [[String: Any]] {
    let file = paths.configDir.appendingPathComponent("glossary.json")
    guard file.isFileURL, FileManager.default.fileExists(atPath: file.path) else {
        return []
    }
    guard let data = try? Data(contentsOf: file) else {
        TrnscrbLog.shared.warning("Glossary file unreadable; treating as empty")
        return []
    }
    guard let json = try? JSONSerialization.jsonObject(with: data, options: []) as? [String: Any],
          let raw = json["terms"] as? [[String: Any]] else {
        return []
    }
    return raw.compactMap { entry -> [String: Any]? in
        guard let term = entry["term"] as? String else { return nil }
        let trimmed = term.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return nil }
        let aliasesRaw = entry["aliases"] as? [Any] ?? []
        let aliases = aliasesRaw.compactMap { $0 as? String }
            .compactMap { $0?.trimmingCharacters(in: .whitespaces) }
            .filter { let s = $0; return !s.isEmpty && Transcript.casefold(s) != Transcript.casefold(trimmed) }
        return ["term": trimmed, "aliases": aliases]
    }
}

/// Write the glossary to disk.
public func glossarySave(_ terms: [[String: Any]], paths: StoragePaths = .standard) {
    let file = paths.configDir.appendingPathComponent("glossary.json")
    try? FileManager.default.createDirectory(
        at: file.deletingLastPathComponent(), withIntermediateDirectories: true)
    let clean = terms.compactMap { entry -> [String: Any]? in
        guard let term = entry["term"] as? String else { return nil }
        let trimmed = term.trimmingCharacters(in: .whitespaces)
        guard !trimmed.isEmpty else { return nil }
        let aliasesRaw = entry["aliases"] as? [Any] ?? []
        let aliases = aliasesRaw.compactMap { $0 as? String }
            .compactMap { $0?.trimmingCharacters(in: .whitespaces) }
            .filter { let s = $0; return !s.isEmpty && Transcript.casefold(s) != Transcript.casefold(trimmed) }
        return ["term": trimmed, "aliases": aliases]
    }
    let payload: [String: Any] = ["terms": clean]
    if let data = try? JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted]) {
        try? data.write(to: file)
    }
}

/// Merge entries (plain strings or `{"term", "aliases"}`) into the glossary.
public func glossaryAddTerms(_ entries: [Any], paths: StoragePaths = .standard) -> [[String: Any]] {
    var current = glossaryLoad(paths: paths)
    var byKey: [String: Int] = [:]
    for (i, e) in current.enumerated() {
        if let t = e["term"] as? String {
            byKey[Transcript.casefold(t)] = i
        }
    }
    for entry in entries {
        let parsed: [String: Any]?
        if let s = entry as? String {
            let trimmed = s.trimmingCharacters(in: .whitespaces)
            parsed = trimmed.isEmpty ? nil : ["term": trimmed, "aliases": [] as [String]]
        } else if let d = entry as? [String: Any] {
            guard let term = d["term"] as? String else { continue }
            let trimmed = term.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty else { continue }
            let aliasesRaw = d["aliases"] as? [Any] ?? []
            let aliases = aliasesRaw.compactMap { $0 as? String }
                .compactMap { $0?.trimmingCharacters(in: .whitespaces) }
                .filter { let s = $0; return !s.isEmpty && Transcript.casefold(s) != Transcript.casefold(trimmed) }
            parsed = ["term": trimmed, "aliases": aliases]
        } else {
            parsed = nil
        }
        guard let p = parsed else { continue }
        let t = p["term"] as! String
        let key = Transcript.casefold(t)
        if let idx = byKey[key] {
            let existing = current[idx]
            let existingAliases = existing["aliases"] as? [String] ?? []
            let newAliases = p["aliases"] as? [String] ?? []
            let merged = mergeAliases(existingAliases, newAliases)
            current[idx] = ["term": t, "aliases": merged]
        } else {
            byKey[key] = current.count
            current.append(p)
        }
    }
    glossarySave(current, paths: paths)
    TrnscrbLog.shared.info("Glossary now has \(current.count) term(s)")
    return current
}

/// Learn a term from a spoken sample.
public func glossaryTrainTerm(term: String, heard: String? = nil, paths: StoragePaths = .standard) -> [[String: Any]] {
    let term = term.trimmingCharacters(in: .whitespaces)
    guard !term.isEmpty else {
        fatalError("empty term")
    }
    var aliases: [String] = []
    if let heard = heard {
        let h = heard.trimmingCharacters(in: .whitespaces)
        if !h.isEmpty, Transcript.casefold(h) != Transcript.casefold(term) {
            aliases.append(h)
        }
    }
    return glossaryAddTerms([["term": term, "aliases": aliases]], paths: paths)
}

/// Drop a term (case-insensitive). Returns true if something was removed.
public func glossaryRemoveTerm(_ term: String, paths: StoragePaths = .standard) -> Bool {
    let key = Transcript.casefold(term.trimmingCharacters(in: .whitespaces))
    let current = glossaryLoad(paths: paths)
    let kept = current.filter {
        if let t = $0["term"] as? String {
            return Transcript.casefold(t) != key
        }
        return false
    }
    guard kept.count < current.count else { return false }
    glossarySave(kept, paths: paths)
    return true
}

/// Canonical terms, for display or decode biasing.
public func glossaryTerms(paths: StoragePaths = .standard) -> [String] {
    glossaryLoad(paths: paths).compactMap { $0["term"] as? String }
}

/// Terms joined for faster-whisper's `hotwords` argument, or nil if empty.
public func whisperHotwords(paths: StoragePaths = .standard) -> String? {
    let names = glossaryTerms(paths: paths)
    return names.isEmpty ? nil : names.joined(separator: ", ")
}

/// Rewrite a transcript segment to use the glossary's terminology.
public func glossaryCorrect(_ text: String, entries: [[String: Any]]? = nil, paths: StoragePaths = .standard) -> String {
    guard !text.isEmpty else { return text }
    let actualEntries = entries ?? glossaryLoad(paths: paths)
    guard !actualEntries.isEmpty else { return text }

    var result = text

    // Step 1: Alias phrases -> canonical term. Longest aliases first.
    var aliasPairs: [(alias: String, canonical: String)] = []
    for entry in actualEntries {
        if let aliases = entry["aliases"] as? [String] {
            for alias in aliases {
                aliasPairs.append((alias, entry["term"] as! String))
            }
        }
    }
    aliasPairs.sort { a, b in
        if a.alias.count != b.alias.count { return a.alias.count > b.alias.count }
        return a.alias < b.alias
    }
    for (alias, canonical) in aliasPairs {
        do {
            let pattern = try NSRegularExpression(
                pattern: "\\b\(regexEscapeNS(alias))\\b",
                options: .caseInsensitive)
            result = pattern.stringByReplacingMatches(
                in: result, options: [],
                range: NSRange(result.startIndex..<result.endIndex, in: result),
                withTemplate: canonical)
        } catch {
            TrnscrbLog.shared.debug("Invalid regex for alias: \(alias)")
        }
    }

    // Step 2: Normalize casing of canonical terms.
    for entry in actualEntries {
        let canonical = entry["term"] as! String
        do {
            let pattern = try NSRegularExpression(
                pattern: "\\b\(regexEscapeNS(canonical))\\b",
                options: .caseInsensitive)
            result = pattern.stringByReplacingMatches(
                in: result, options: [],
                range: NSRange(result.startIndex..<result.endIndex, in: result),
                withTemplate: canonical)
        } catch {
            TrnscrbLog.shared.debug("Invalid regex for canonical: \(canonical)")
        }
    }

    // Step 3: Optional fuzzy nudge.
    if Settings.get("glossary_fuzzy")?.bool == true {
        result = _fuzzyCorrect(result, actualEntries)
    }

    return result
}

/// Propose candidate terms from recent transcripts for Claude to review.
public func glossarySuggestFromTranscripts(sample: Int = 20, limit: Int = 30, paths: StoragePaths = .standard) -> [[String: Any]] {
    let known = Set(glossaryTerms(paths: paths).map { Transcript.casefold($0) })
    var counts: [String: Int] = [:]
    var display: [String: String] = [:]

    let files = storageListTranscriptFiles(paths: paths)
    let sortedFiles = files.sorted { f1, f2 -> Bool in
        let d1 = (try? f1.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
        let d2 = (try? f2.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast
        return d1 > d2
    }

    for fileURL in sortedFiles.prefix(sample) {
        guard let body = try? String(contentsOf: fileURL, encoding: .utf8) else { continue }
        for token in candidateTokens(body) {
            let key = Transcript.casefold(token)
            guard !known.contains(key), !_commonWords.contains(key) else { continue }
            counts[key] = (counts[key] ?? 0) + 1
            if display[key] == nil { display[key] = token }
        }
    }

    let ranked = counts.sorted { a, b in
        if a.value != b.value { return a.value > b.value }
        return a.key < b.key
    }
    var results: [[String: Any]] = []
    for item in ranked where item.value >= 2 && results.count < limit {
        results.append(["candidate": display[item.key] ?? item.key, "count": item.value])
    }
    return results
}

// MARK: - Helpers

private func mergeAliases(_ existing: [String], _ new: [String]) -> [String] {
    let combined = existing + new
    var seen: Set<String> = []
    var result: [String] = []
    for item in combined {
        if !seen.contains(item) {
            seen.insert(item)
            result.append(item)
        }
    }
    return result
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

private func _fuzzyCorrect(_ text: String, _ entries: [[String: Any]]) -> String {
    let canon = entries
        .compactMap { $0["term"] as? String }
        .filter { !$0.contains(" ") && $0.count >= _fuzzyMinLen }
    guard !canon.isEmpty else { return text }

    let lowerToCanon: [String: String] = Dictionary(
        uniqueKeysWithValues: canon.map { (Transcript.casefold($0), $0) }
    )

    let pattern = try? NSRegularExpression(pattern: "\\b[\\w'-]+\\b", options: [])
    guard let regex = pattern else { return text }

    var result = text
    var matches: [(range: NSRange, replacement: String)] = []
    regex.enumerateMatches(in: result, options: [],
        range: NSRange(result.startIndex..<result.endIndex, in: result)) { match, _, _ in
            guard let match = match else { return }
            let token = (result as NSString).substring(with: match.range)
            let low = Transcript.casefold(token)
            guard !lowerToCanon.keys.contains(low), token.count >= _fuzzyMinLen else { return }
            if let hit = Difflib.closeMatches(token, Array(lowerToCanon.keys), n: 1, cutoff: _fuzzyCutoff).first {
                let replacement = lowerToCanon[hit] ?? token
                matches.append((match.range, replacement))
            }
    }

    for (range, replacement) in matches.reversed() {
        result = (result as NSString).replacingCharacters(in: range, with: replacement)
    }

    return result
}

private func candidateTokens(_ text: String) -> [String] {
    var tokens: [String] = []
    let lines = text.split(separator: "\n", omittingEmptySubsequences: false)
    for line in lines {
        let words = findWordTokens(String(line))
        for (i, word) in words.enumerated() {
            if word.count < 2 { continue }
            let isAllUpper = word.rangeOfCharacter(from: CharacterSet.lowercaseLetters) == nil
            if isAllUpper {
                tokens.append(word)
            } else if i > 0, let first = word.first, first.isUppercase {
                tokens.append(word)
            }
        }
    }
    return tokens
}

private func findWordTokens(_ line: String) -> [String] {
    let pattern = try? NSRegularExpression(
        pattern: "[A-Za-z][A-Za-z'\\u{2019}\\u{2013}]+",
        options: [])
    guard let regex = pattern else { return [] }
    let matches = regex.matches(
        in: line, options: [],
        range: NSRange(line.startIndex..<line.endIndex, in: line))
    return matches.map {
        String((line as NSString).substring(with: $0.range))
    }
}

private func storageListTranscriptFiles(paths: StoragePaths = .standard) -> [URL] {
    guard let entries = try? FileManager.default.contentsOfDirectory(
        at: paths.notesDir, includingPropertiesForKeys: [.contentModificationDateKey]) else {
        return []
    }
    return entries.filter { $0.pathExtension == "txt" }
}