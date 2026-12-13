import Foundation

/// Port of ``trnscrb/search.py`` — hybrid keyword + vector transcript search
/// with RRF fusion, citations, scoping chips, and ``_chunks_with_lines``
/// re-derivation from ``semantic_search``'s pure-text helpers.
///
/// The vector ranker is behind a ``VectorIndex`` protocol so a ``NoopVectorIndex``
/// makes ``hybrid`` degrade to keyword-only, matching the Python app's behaviour
/// when the embedding backend is missing.

// MARK: - Constants

/// Reciprocal rank fusion constant — same as FrigadeHQ/yogurt.
public let SearchRRFK = 60

/// Default fused result-set size.
public let SearchDefaultLimit = 25

/// Candidate vector passages pulled before scoping/trimming.
private let vectorCandidates = 25

/// Lines within this distance of each other form one result region.
private let clusterGap = 2

/// Words per passage for the chunker — must match ``semantic_search``'s constant.
private let wordsPerChunk = 80

// MARK: - Regex patterns (NSRegularExpression — POSIX-flavoured)

/// Transcript line: ``<MM:SS> <text>``.
private let linePattern = try! NSRegularExpression(
    pattern: "^\\s*(\\d{1,2}:\\d{2})\\s+(.*\\S)\\s*$", options: [])

/// Timestamp in any line: ``MM:SS``.
private let tsPattern = try! NSRegularExpression(
    pattern: "^\\s*(\\d{1,2}:\\d{2})\\b", options: [])

/// Speaker marker line: ``[Name]`` (1-60 non-bracket characters).
private let speakerPattern = try! NSRegularExpression(
    pattern: "^\\[([^\\[\\]\\n]{1,60})\\]\\s*$", options: [])

/// Header ``Date: YYYY-MM-DD``.
private let dateHeaderPattern = try! NSRegularExpression(
    pattern: "^Date:\\s*(\\d{4}-\\d{2}-\\d{2})", options: [.anchorsMatchLines])

/// Date stem in filename.
private let dateStemPattern = try! NSRegularExpression(
    pattern: "(\\d{4}-\\d{2}-\\d{2})", options: [])

private let summaryPrefixes = ["weekly-", "annual-"]
private let summarySuffixes = ["_weekly", "_annual"]

// MARK: - Data types (mirrors Python dataclass fields exactly)

/// One ranked result with stable provenance.
public struct Hit: Sendable, Hashable {
    public var name: String
    public var text: String
    public var lineStart: Int
    public var lineEnd: Int
    public var source: String      // "keyword" | "vector" | "both"
    public var score: Double
    public var when: String
    public var timestamp: String

    public init(name: String = "", text: String = "", lineStart: Int = 0,
                lineEnd: Int = 0, source: String = "keyword",
                score: Double = 0.0, when: String = "", timestamp: String = "") {
        self.name = name
        self.text = text
        self.lineStart = lineStart
        self.lineEnd = lineEnd
        self.source = source
        self.score = score
        self.when = when
        self.timestamp = timestamp
    }

    /// Stable anchor: ``name:142-148``, `` @ MM:SS`` when known.
    public var citation: String {
        var where_ = name
        if lineStart != 0 {
            let span = lineEnd == lineStart
                ? "\(lineStart)" : "\(lineStart)-\(lineEnd)"
            where_ = "\(where_):\(span)"
        }
        if !timestamp.isEmpty {
            where_ = "\(where_) @ \(timestamp)"
        }
        return where_
    }
}

/// Fused ranked results plus caller-side metadata.
public struct SearchResult: Sendable {
    public var query: String
    public var results: [Hit]
    public var vectorAvailable: Bool
    public var vectorUsed: Bool
    public var filesSearched: Int

    public init(query: String, results: [Hit], vectorAvailable: Bool,
                vectorUsed: Bool, filesSearched: Int) {
        self.query = query
        self.results = results
        self.vectorAvailable = vectorAvailable
        self.vectorUsed = vectorUsed
        self.filesSearched = filesSearched
    }
}

// MARK: - VectorIndex protocol (FFI boundary)

/// Protocol for the semantic embedding ranker.
/// The later ONNX backend plugs a real implementation in here.
public protocol VectorIndex: Sendable {
    /// Whether the backend is available.
    var isAvailable: Bool { get }

    /// Query the index for top-k passages.
    func search(query: String, k: Int) -> [VectorHit]

    /// Re-derive passages from raw transcript text to recover line ranges.
    func chunks(withLines body: String) -> [(timestamp: String, first: Int, last: Int, text: String)]
}

/// A passage returned by a vector index.
public struct VectorHit: Sendable {
    public var transcriptId: String
    public var timestamp: String
    public var text: String
    public var when: String
    public var score: Double
}

/// No-op implementation used when the embedding backend is absent.
public struct NoopVectorIndex: VectorIndex {
    public init() {}
    public var isAvailable: Bool { false }
    public func search(query: String, k: Int) -> [VectorHit] { [] }
    public func chunks(withLines body: String) -> [(timestamp: String, first: Int, last: Int, text: String)] { [] }
}

// MARK: - Search error type

public enum SearchError: Error, CustomStringConvertible {
    case invalidDate(String)
    public var description: String {
        switch self {
        case .invalidDate(let msg): return msg
        }
    }
}

// MARK: - Discovery

/// Every searchable transcript under ``notesDir``, walked recursively.
public func transcriptFiles(_ paths: StoragePaths = .standard, path: String = "") -> [URL] {
    let isDir = try? FileManager.default.attributesOfItem(
        atPath: paths.notesDir.path)[.type] as? FileAttributeType == .typeDirectory
    guard isDir == true else { return [] }
    let prefix = path.trimmingCharacters(in: .whitespaces)
        .trimmingCharacters(in: CharacterSet(charactersIn: "/"))
    var files: [URL] = []

    // Top-level *.txt files
    if let urls = try? FileManager.default.contentsOfDirectory(
        at: paths.notesDir, includingPropertiesForKeys: nil) {
        for f in urls.sorted(by: { $0.lastPathComponent < $1.lastPathComponent })
            where f.pathExtension == "txt" {
            if _isSummary(f) { continue }
            let rel = _relPath(f, from: paths.notesDir)
            if !prefix.isEmpty && !rel.hasPrefix(prefix + "/") && rel != prefix {
                continue
            }
            files.append(f)
        }
    }
    // Subdirectories (recursive)
    files.append(contentsOf: _findTxtRecursive(paths.notesDir, prefix: prefix))
    return files
}

private func _isSummary(_ url: URL) -> Bool {
    let name = url.lastPathComponent
    let stem = url.deletingPathExtension().lastPathComponent
    return summaryPrefixes.contains { name.hasPrefix($0) }
        || summarySuffixes.contains { stem.hasSuffix($0) }
}

private func _relPath(_ file: URL, from base: URL) -> String {
    let baseP = (base.path as NSString).appendingPathComponent("")
    let fileP = (file.path as NSString).appendingPathComponent("")
    if fileP.hasPrefix(baseP) {
        let r = String(fileP.dropFirst(baseP.count))
        return r.hasPrefix("/") ? String(r.dropFirst()) : r
    }
    return file.deletingPathExtension().lastPathComponent
}

private func _findTxtRecursive(_ dir: URL, prefix: String, depth: Int = 0) -> [URL] {
    guard depth < 10 else { return [] }
    var result: [URL] = []
    guard let entries = try? FileManager.default.contentsOfDirectory(
        at: dir, includingPropertiesForKeys: nil, options: [.skipsHiddenFiles])
    else { return [] }
    for entry in entries {
        var isDir: ObjCBool = false
        _ = FileManager.default.fileExists(atPath: entry.path, isDirectory: &isDir)
        if isDir.boolValue {
            result.append(contentsOf: _findTxtRecursive(entry, prefix: prefix, depth: depth + 1))
        } else if entry.pathExtension == "txt" && !_isSummary(entry) {
            let rel = entry.relativePath(from: dir)
            let match = prefix.isEmpty || rel == prefix || rel.hasPrefix(prefix + "/")
            if match { result.append(entry) }
        }
    }
    return result.sorted { $0.lastPathComponent < $1.lastPathComponent }
}

extension URL {
    /// Returns path relative to ``base`` using POSIX separators.
    func relativePath(from base: URL) -> String {
        let baseP = (base.path as NSString).appendingPathComponent("")
        let fileP = (self.path as NSString).appendingPathComponent("")
        if fileP.hasPrefix(baseP) {
            let r = String(fileP.dropFirst(baseP.count))
            return r.hasPrefix("/") ? String(r.dropFirst()) : r
        }
        // Representation mismatch (e.g. macOS path forms that don't share the
        // base string) — the bare filename keeps the extension, which callers
        // re-join against the notes dir.
        return self.lastPathComponent
    }
}

// MARK: - File I/O

private func relName(_ file: URL, notesDir: URL) -> String {
    let rel = file.relativePath(from: notesDir)
    return rel.isEmpty ? file.lastPathComponent : rel
}

/// Re-join a hit's recorded name against the notes dir. Falls back to the
/// ``.txt`` variant (names recorded before the extension fix) and, as a last
/// resort, to a top-level match by filename — covers platform path-form
/// differences (e.g. macOS URL/path representations) without changing the
/// fast path when the direct join already resolves.
private func resolveHitPath(_ name: String, notesDir: URL) -> URL {
    let fm = FileManager.default
    let direct = notesDir.appendingPathComponent(name)
    if fm.fileExists(atPath: direct.path) { return direct }
    let withExt = direct.appendingPathExtension("txt")
    if fm.fileExists(atPath: withExt.path) { return withExt }
    let last = (name as NSString).lastPathComponent
    if let match = (try? fm.contentsOfDirectory(at: notesDir, includingPropertiesForKeys: nil))?
        .first(where: { $0.lastPathComponent == last }) {
        return match
    }
    return direct
}

private func readLines(_ file: URL) -> [String]? {
    do {
        let text = try String(contentsOf: file, encoding: .utf8)
        return text.components(separatedBy: "\n")
    } catch {
        return nil
    }
}

// MARK: - Keyword ranker

/// ASCII-case-insensitive substring test over raw bytes.
///
/// A prefilter only: it can false-positive on multi-byte UTF-8 (a
/// continuation byte equal to an ASCII letter), which the caller's
/// line-level check then rejects. It never false-negatives, because every
/// ASCII letter is compared in both cases.
public func dataContainsCaseInsensitive(_ data: Data, _ needle: [UInt8]) -> Bool {
    guard !needle.isEmpty, data.count >= needle.count else { return false }
    return data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> Bool in
        guard let base = raw.baseAddress?.assumingMemoryBound(to: UInt8.self) else { return false }
        return scanCaseInsensitive(base, count: raw.count, needle)
    }
}

/// The same test for text, without materialising a String per line.
public func utf8ContainsCaseInsensitive<S: StringProtocol>(
    _ haystack: S, _ needle: [UInt8]
) -> Bool {
    guard !needle.isEmpty else { return true }
    if let hit = haystack.utf8.withContiguousStorageIfAvailable({ buffer in
        guard let base = buffer.baseAddress else { return false }
        return scanCaseInsensitive(base, count: buffer.count, needle)
    }) {
        return hit
    }
    let bytes = Array(haystack.utf8)
    return bytes.withUnsafeBufferPointer { buffer in
        guard let base = buffer.baseAddress else { return false }
        return scanCaseInsensitive(base, count: buffer.count, needle)
    }
}

/// Naive ASCII-case-insensitive scan; the needle must be pre-lowercased.
private func scanCaseInsensitive(
    _ base: UnsafePointer<UInt8>, count: Int, _ needle: [UInt8]
) -> Bool {
    guard count >= needle.count else { return false }
    let limit = count - needle.count
    let first = needle[0]
    let firstLower = (first >= 65 && first <= 90) ? first + 32 : first
    let firstUpper = (first >= 97 && first <= 122) ? first - 32 : first

    var i = 0
    while i <= limit {
        let byte = base[i]
        if byte == firstLower || byte == firstUpper {
            var j = 1
            while j < needle.count {
                let h = base[i + j]
                let n = needle[j]
                let nl = (n >= 65 && n <= 90) ? n + 32 : n
                let nu = (n >= 97 && n <= 122) ? n - 32 : n
                if h != nl && h != nu { break }
                j += 1
            }
            if j == needle.count { return true }
        }
        i += 1
    }
    return false
}

/// Literal case-insensitive phrase hits with line provenance, ranked.
public func keywordRank(query: String, files: [URL], notesDir: URL, context: Int = 1) -> [Hit] {
    let q = query.trimmingCharacters(in: .whitespaces)
    guard !q.isEmpty else { return [] }

    var byFile: [URL: [Hit]] = [:]
    let needleBytes = Array(q.lowercased().utf8)
    for file in files {
        // Byte-level prefilter on the raw file: most transcripts of a large
        // archive do not mention the query, and decoding + lowercasing them
        // was the dominant cost of a search.
        guard let data = try? Data(contentsOf: file) else { continue }
        guard dataContainsCaseInsensitive(data, needleBytes) else { continue }

        let text = String(decoding: data, as: UTF8.self)
        let lines = text.split(separator: "\n", omittingEmptySubsequences: false)

        var hits: [Int] = []
        for (i, line) in lines.enumerated()
            where line.range(of: q, options: [.caseInsensitive]) != nil {
            hits.append(i)
        }
        guard !hits.isEmpty else { continue }

        let clusters = _clusterLines(hits, gap: clusterGap)
        var regions: [Hit] = []
        for cluster in clusters {
            let start = max(0, cluster.first! - context)
            let end = min(lines.count, cluster.last! + context + 1)
            let contextLines = lines[start..<end].map(String.init)
            regions.append(
                Hit(name: relName(file, notesDir: notesDir),
                    text: contextLines.joined(separator: "\n"),
                    lineStart: start + 1, lineEnd: end,
                    when: _fileDateFrom(lines: contextLines, stem: file.deletingPathExtension().lastPathComponent),
                    timestamp: _firstTS(contextLines))
            )
        }
        if !regions.isEmpty { byFile[file] = regions }
    }

    let sortedFiles = byFile.sorted { (a, b) in
        if a.value.count != b.value.count { return a.value.count > b.value.count }
        return a.key.lastPathComponent < b.key.lastPathComponent
    }

    var ranked: [Hit] = []
    for (_, regions) in sortedFiles {
        let sortedRegions = regions.sorted { (a, b) in
            let spanA = a.lineStart - a.lineEnd
            let spanB = b.lineStart - b.lineEnd
            if spanA != spanB { return spanA < spanB }
            return a.lineStart < b.lineStart
        }
        ranked.append(contentsOf: sortedRegions)
    }
    return ranked
}

/// Group sorted hit line indices into runs no more than ``gap`` apart.
private func _clusterLines(_ indices: [Int], gap: Int) -> [[Int]] {
    var clusters: [[Int]] = []
    for i in indices {
        if let last = clusters.last, i - last.last! <= gap {
            clusters[clusters.count - 1].append(i)
        } else {
            clusters.append([i])
        }
    }
    return clusters
}

private func _tsOf(_ line: String) -> String {
    guard let m = tsPattern.firstMatch(in: line, options: [],
                                       range: NSRange(line.startIndex..<line.endIndex, in: line)) else {
        return ""
    }
    return m.group(1, in: line)
}

/// The earliest timestamp a region's lines carry.
private func _firstTS(_ lines: [String]) -> String {
    for line in lines {
        let ts = _tsOf(line)
        if !ts.isEmpty { return ts }
    }
    return ""
}

// MARK: - Vector ranker

/// Semantic ranker using the ``VectorIndex`` protocol.
public func vectorRank(query: String, files: [URL], index: VectorIndex,
                       notesDir: URL) -> (hits: [Hit], ok: Bool) {
    guard index.isAvailable else { return ([], false) }

    let records = index.search(query: query, k: vectorCandidates)

    // Build stem -> file map
    var stemMap: [String: URL] = [:]
    for f in files {
        let stem = f.deletingPathExtension().lastPathComponent
        if stemMap[stem] == nil { stemMap[stem] = f }
    }

    var hits: [Hit] = []
    for record in records {
        guard let file = stemMap[record.transcriptId] else { continue }
        let lines = readLines(file)
        guard let lines else { continue }

        var hit = Hit(name: relName(file, notesDir: notesDir),
                      text: record.text, source: "vector",
                      when: record.when, timestamp: record.timestamp)

        let chunks = index.chunks(withLines: lines.joined(separator: "\n"))
        for chunk in chunks {
            if chunk.text == hit.text {
                hit.lineStart = chunk.first
                hit.lineEnd = chunk.last
                break
            }
        }
        hits.append(hit)
    }
    return (hits, true)
}

// MARK: - Chunks with lines (mirrors semantic_search._chunks)

/// `(timestamp, first_line, last_line, passage)` per ~80-word passage.
public func chunksWithLines(_ body: String) -> [(timestamp: String, first: Int, last: Int, text: String)] {
    var words: [String] = []
    var startTS = ""
    var first = 0
    var last = 0
    var result: [(timestamp: String, first: Int, last: Int, text: String)] = []

    for (i, line) in body.components(separatedBy: "\n").enumerated() {
        guard let m = linePattern.firstMatch(in: line, options: [],
                                             range: NSRange(line.startIndex..<line.endIndex, in: line))
        else { continue }
        let ts = m.group(1, in: line)
        let text = m.group(2, in: line)
        if words.isEmpty { startTS = ts; first = i + 1 }
        words.append(contentsOf: text.split(separator: " ").map(String.init))
        last = i + 1
        if words.count >= wordsPerChunk {
            result.append((startTS, first, last, words.joined(separator: " ")))
            words = []
        }
    }
    if !words.isEmpty {
        result.append((startTS, first, last, words.joined(separator: " ")))
    }
    return result
}

/// Pure ``_chunks`` from semantic_search — yield ``(timestamp, passage)`` pairs.
public func chunks(_ body: String) -> [(timestamp: String, text: String)] {
    var words: [String] = []
    var startTS = ""
    var result: [(timestamp: String, text: String)] = []

    for line in body.components(separatedBy: "\n") {
        guard let m = linePattern.firstMatch(in: line, options: [],
                                             range: NSRange(line.startIndex..<line.endIndex, in: line))
        else { continue }
        let ts = m.group(1, in: line)
        let text = m.group(2, in: line)
        if words.isEmpty { startTS = ts }
        words.append(contentsOf: text.split(separator: " ").map(String.init))
        if words.count >= wordsPerChunk {
            result.append((startTS, words.joined(separator: " ")))
            words = []
        }
    }
    if !words.isEmpty {
        result.append((startTS, words.joined(separator: " ")))
    }
    return result
}

// MARK: - Fusion

/// Fuse ranked lists by reciprocal rank fusion (Cormack et al., k=60).
private func rrf(rankLists: [[String]], k: Int = SearchRRFK) ->
    [String: (score: Double, rankers: [Int])] {
    var fused: [String: (score: Double, rankers: [Int])] = [:]
    for (pos, ranked) in rankLists.enumerated() {
        for (rank, item) in ranked.enumerated() {
            let r = rank + 1
            let current = fused[item] ?? (0.0, [])
            let newScore = current.score + 1.0 / Double(k + r)
            fused[item] = (newScore, current.rankers + [pos])
        }
    }
    return fused
}

/// Fuse the two ranked hit lists into one RRF-ranked list.
public func fuse(keywordHits: [Hit], vectorHits: [Hit], k: Int = SearchRRFK) -> [Hit] {
    func key(_ hit: Hit) -> String {
        return "\(hit.name)|\(hit.lineStart)|\(hit.lineEnd)|\(hit.timestamp)"
    }

    var kwByKey: [String: Hit] = [:]
    var kwKeyList: [String] = []
    for h in keywordHits {
        let k = key(h)
        kwByKey[k] = h
        kwKeyList.append(k)
    }

    var absorbed: [(vector: Hit, keyword: Hit)] = []
    for v in vectorHits {
        guard v.lineStart != 0 else { continue }
        for h in kwByKey.values {
            if _overlap(h.lineStart, h.lineEnd, v.lineStart, v.lineEnd) {
                absorbed.append((v, h))
                break
            }
        }
    }

    var absorbedByKey: [String: Hit] = [:]
    for pair in absorbed {
        // Key by vector hit's line position (name+lines), not full key —
        // timestamp may differ between keyword and vector hits
        let lookupKey = "\(pair.vector.name)|\(pair.vector.lineStart)|\(pair.vector.lineEnd)"
        if absorbedByKey[lookupKey] == nil { absorbedByKey[lookupKey] = pair.keyword }
    }

    var vecKeyList: [String] = []
    for v in vectorHits {
        let lookupKey = "\(v.name)|\(v.lineStart)|\(v.lineEnd)"
        if let absorbedHit = absorbedByKey[lookupKey] {
            vecKeyList.append(key(absorbedHit))
        } else {
            vecKeyList.append(key(v))
        }
    }

    let fused = rrf(rankLists: [kwKeyList, vecKeyList], k: k)

    var out: [Hit] = []
    var byKey: [String: Hit] = [:]
    for h in keywordHits {
        let k = key(h)
        var hit = h
        if let (score, _) = fused[k] {
            hit.score = score
        }
        if let rankers = fused[k]?.rankers, rankers.count >= 2 {
            hit.source = "both"
        }
        byKey[k] = hit
        out.append(hit)
    }

    for (vecHit, kwHit) in absorbed {
        // The absorbed passage may carry a timestamp the keyword region lacks
        if let existing = byKey[key(kwHit)] {
            var hit = existing
            if hit.timestamp.isEmpty, !vecHit.timestamp.isEmpty {
                hit.timestamp = vecHit.timestamp
            }
            byKey[key(kwHit)] = hit
        }
    }

    for v in vectorHits {
        let k = key(v)
        let isAbsorbed = absorbed.contains { $0.vector == v }
        guard !isAbsorbed else { continue }
        var hit = v
        if let (score, _) = fused[k] { hit.score = score }
        out.append(hit)
    }

    out.sort { (a, b) in
        if a.score != b.score { return a.score > b.score }
        if a.name != b.name { return a.name < b.name }
        return (a.lineStart != 0 ? a.lineStart : 1) < (b.lineStart != 0 ? b.lineStart : 1)
    }
    return out
}

private func _overlap(_ s1: Int, _ e1: Int, _ s2: Int, _ e2: Int) -> Bool {
    s1 <= e2 && e1 >= s2
}

// MARK: - Filters (scoping chips)

public func _fileDateFrom(lines: [String], stem: String) -> String {
    let header = lines.prefix(40).joined(separator: "\n")
    if let m = dateHeaderPattern.firstMatch(in: header, options: [],
                                            range: NSRange(header.startIndex..<header.endIndex, in: header)) {
        return m.group(1, in: header)
    }
    if let m = dateStemPattern.firstMatch(in: stem, options: [],
                                          range: NSRange(stem.startIndex..<stem.endIndex, in: stem)) {
        return m.group(1, in: stem)
    }
    return ""
}

/// Parse an ISO date string (YYYY-MM-DD); ``nil`` when malformed.
public func parseDate(_ value: String) -> (year: Int, month: Int, day: Int)? {
    let trimmed = value.trimmingCharacters(in: .whitespaces)
    guard trimmed.count == 10 else { return nil }
    guard trimmed.range(of: #"^\d{4}-\d{2}-\d{2}$"#, options: .regularExpression) != nil else { return nil }
    let parts = trimmed.split(separator: "-")
    guard parts.count == 3 else { return nil }
    let year = Int(parts[0]) ?? 0
    let month = Int(parts[1]) ?? 0
    let day = Int(parts[2]) ?? 0
    guard month >= 1 && month <= 12, day >= 1 && day <= 31 else { return nil }
    return (year, month, day)
}

/// A since/until chip: YYYY-MM-DD, else throws ``SearchError``.
public func parseFilter(_ label: String, _ value: String) throws -> (year: Int, month: Int, day: Int) {
    let parsed = parseDate(value.trimmingCharacters(in: .whitespaces))
    guard let parsed else {
        throw SearchError.invalidDate("\(label) date '\(value)' — use YYYY-MM-DD")
    }
    return parsed
}

private func _fileDate(_ file: URL, notesDir: URL) -> (year: Int, month: Int, day: Int)? {
    guard let lines = readLines(file) else { return nil }
    let stem = file.deletingPathExtension().lastPathComponent
    let dateStr = _fileDateFrom(lines: lines, stem: stem)
    guard !dateStr.isEmpty else { return nil }
    return parseDate(dateStr)
}

/// Per line, the speaker declared by the nearest ``[Name]`` marker above it.
public func lineSpeakers(_ lines: [String]) -> [String?] {
    var out: [String?] = Array(repeating: nil, count: lines.count)
    var current: String? = nil
    for (i, line) in lines.enumerated() {
        if let m = speakerPattern.firstMatch(in: line, options: [],
                                             range: NSRange(line.startIndex..<line.endIndex, in: line)) {
            let name = m.group(1, in: line).trimmingCharacters(in: .whitespaces)
            current = name.isEmpty ? nil : name
        }
        out[i] = current
    }
    return out
}

/// True when ``want`` (a case-insensitive name substring) was spoken in
/// the hit's region.
public func speaks(_ hit: Hit, want: String, notesDir: URL) -> Bool {
    guard hit.lineStart != 0 else { return false }
    let fullPath = resolveHitPath(hit.name, notesDir: notesDir)
    guard let lines = readLines(fullPath) else { return false }

    let wantLower = Transcript.casefold(want)
    let speakers = lineSpeakers(lines)
    let start = hit.lineStart - 1
    let end = min(hit.lineEnd, lines.count)

    for i in start..<end {
        guard let speaker = speakers[i] else { continue }
        guard !speaker.isEmpty else { continue }
        guard linePattern.firstMatch(in: lines[i], options: [],
                                     range: NSRange(lines[i].startIndex..<lines[i].endIndex,
                                                    in: lines[i])) != nil else { continue }
        if wantLower.contains(Transcript.casefold(speaker)) { return true }
    }
    return false
}

/// Compare two (year, month, day) tuples.
private func dateCompare(_ a: (Int, Int, Int), _ b: (Int, Int, Int)) -> ComparisonResult {
    if a.0 != b.0 { return a.0 < b.0 ? .orderedAscending : .orderedDescending }
    if a.1 != b.1 { return a.1 < b.1 ? .orderedAscending : .orderedDescending }
    if a.2 != b.2 { return a.2 < b.2 ? .orderedAscending : .orderedDescending }
    return .orderedSame
}

// MARK: - Hybrid (main entry point)

public func hybrid(query: String,
                   paths: StoragePaths = .standard,
                   since: String = "",
                   until: String = "",
                   speaker: String = "",
                   path: String = "",
                   limit: Int = SearchDefaultLimit,
                   index: VectorIndex = NoopVectorIndex()) -> SearchResult {
    let q = query.trimmingCharacters(in: .whitespaces)

    var sinceD: (Int, Int, Int)? = nil
    var untilD: (Int, Int, Int)? = nil
    if !since.isEmpty { sinceD = try? parseFilter("since", since) }
    if !until.isEmpty { untilD = try? parseFilter("until", until) }

    var files = transcriptFiles(paths, path: path)

    if sinceD != nil || untilD != nil {
        var kept: [URL] = []
        for f in files {
            guard let d = _fileDate(f, notesDir: paths.notesDir) else {
                kept.append(f)  // undated: not provably out of range
                continue
            }
            let sinceOk = sinceD.map { dateCompare(d, $0) != .orderedAscending } ?? true
            let untilOk = untilD.map { dateCompare(d, $0) != .orderedDescending } ?? true
            if sinceOk && untilOk { kept.append(f) }
        }
        files = kept
    }

    let keywordHits = q.isEmpty ? [] : keywordRank(query: q, files: files, notesDir: paths.notesDir)
    let (vectorHits, vectorOk) = q.isEmpty
        ? ([Hit](), false)
        : vectorRank(query: q, files: files, index: index, notesDir: paths.notesDir)

    var fused = fuse(keywordHits: keywordHits, vectorHits: vectorHits)

    if !speaker.isEmpty {
        fused = fused.filter { speaks($0, want: speaker, notesDir: paths.notesDir) }
    }

    return SearchResult(
        query: q,
        results: Array(fused.prefix(limit)),
        vectorAvailable: vectorOk,
        vectorUsed: vectorOk,
        filesSearched: files.count
    )
}