import Foundation
import TrnscrbONNX

/// ONNX-backed VectorIndex using a sentence-transformers embedding model.
public final class ONNXVectorIndex: VectorIndex, @unchecked Sendable {
    public let isAvailable: Bool
    private let session: ONNXSession?
    private let embeddingDim: Int
    private let meta: [ONNXVectorIndex.SearchMetaRecord]
    private let vectors: [Float]
    private let cacheDir: URL

    public struct SearchMetaRecord: Codable, Sendable {
        public var transcriptId: String
        public var mtime: Double
        public var when: String
        public var timestamp: String
        public var text: String
    }

    // MARK: - Patterns (same as Search.swift)

    private static let linePattern = try! NSRegularExpression(
        pattern: "^\\s*(\\d{1,2}:\\d{2})\\s+(.*\\S)\\s*$", options: [])
    private static let dateHeaderPattern = try! NSRegularExpression(
        pattern: "^Date:\\s*(\\d{4}-\\d{2}-\\d{2})", options: [.anchorsMatchLines])
    private static let dateStemPattern = try! NSRegularExpression(
        pattern: "(\\d{4}-\\d{2}-\\d{2})", options: [])
    private static let shapePattern = try! NSRegularExpression(
        pattern: #"shape\s*\(\s*(\d+)\s*\)"#, options: [])
    private static let numPattern = try! NSRegularExpression(
        pattern: #"\d+"#, options: [])

    // MARK: - Initialization

    public init?(cacheDirURL: URL = URL(fileURLWithPath: "/.config/trnscrb")) {
        self.cacheDir = cacheDirURL
        var session: ONNXSession?

        let modelsDir = cacheDirURL.appendingPathComponent("models")
        let modelPath = modelsDir.appendingPathComponent("search_embed.onnx")

        do {
            session = try ONNXSession(modelPath: modelPath.path)
        } catch {
            session = nil
        }

        self.session = session
        self.embeddingDim = session?.outputDim ?? 384

        self.meta = Self._loadMeta(cacheDirURL)

        var loadedVectors: [Float] = []
        let vectorsFile = cacheDirURL.appendingPathComponent("search_vectors.npy")
        if let data = try? Data(contentsOf: vectorsFile) {
            loadedVectors = Self._loadNpyVectors(data, dim: self.embeddingDim) ?? []
        }
        self.vectors = loadedVectors

        self.isAvailable = session != nil && !vectors.isEmpty && !meta.isEmpty
    }

    // MARK: - VectorIndex protocol

    public func search(query: String, k: Int = 8) -> [VectorHit] {
        guard let session, !vectors.isEmpty, !meta.isEmpty, k > 0 else { return [] }

        let tokens = Self._tokenize(query)
        do {
            let embedding = try session.embed(inputIds: tokens.ids, attentionMask: tokens.mask)
            let scores = Self._dotProduct(vectors, embedding: embedding)

            let indexedScores = scores.enumerated().map { ($0.offset, $0.element) }
                .sorted { $0.1 > $1.1 }
                .prefix(k)
                .map { $0.0 }

            var hits: [VectorHit] = []
            for idx in indexedScores {
                guard idx >= 0, idx < meta.count else { continue }
                let record = meta[idx]
                hits.append(VectorHit(
                    transcriptId: record.transcriptId,
                    timestamp: record.timestamp,
                    text: record.text,
                    when: record.when,
                    score: Double(scores[idx])
                ))
            }
            return hits
        } catch {
            return []
        }
    }

    public func chunks(withLines body: String) -> [(timestamp: String, first: Int, last: Int, text: String)] {
        Self._chunksWithLines(body)
    }

    public func buildIndex(transcriptFiles: [URL], notesDir: URL, force: Bool = false) -> Int {
        guard let session else { return 0 }

        let currentFiles = transcriptFiles.filter {
            !$0.lastPathComponent.hasSuffix("_weekly.txt")
            && !$0.lastPathComponent.hasSuffix("_annual.txt")
        }
        var current: [String: Double] = [:]
        for f in currentFiles {
            let attrs = try? FileManager.default.attributesOfItem(atPath: f.path)
            let mtime = (attrs?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
            current[f.deletingPathExtension().lastPathComponent] = mtime
        }

        let existingMeta: [SearchMetaRecord] = Self._loadMeta(cacheDir)
        var existingIndexed: [String: Int] = [:]
        for (i, m) in existingMeta.enumerated() {
            existingIndexed[m.transcriptId] = i
        }

        var changedStems: Set<String> = []
        for (stem, mtime) in current {
            if let idx = existingIndexed[stem], existingMeta[idx].mtime != mtime {
                changedStems.insert(stem)
            }
        }

        let removedStems: Set<String> = Set(existingIndexed.keys).subtracting(current.keys)

        if !force && changedStems.isEmpty && removedStems.isEmpty {
            return existingMeta.count
        }

        let keepRows = existingMeta.enumerated()
            .filter { existingIndexed[$0.element.transcriptId] != nil
                      && !changedStems.contains($0.element.transcriptId)
                      && !removedStems.contains($0.element.transcriptId) }
            .map { $0.offset }

        let keptMeta = keepRows.map { existingMeta[$0] }
        let keptVecs = keepRows.enumerated()
            .map { vectors[$0.1] }

        var newMeta: [SearchMetaRecord] = []
        var newPassages: [String] = []
        let idByStem: [String: URL] = Dictionary(uniqueKeysWithValues: currentFiles.map {
            ($0.deletingPathExtension().lastPathComponent, $0)
        })

        for stem in changedStems.sorted() {
            guard let file = idByStem[stem] else { continue }
            let body: String
            do {
                body = try String(contentsOf: file, encoding: .utf8)
            } catch {
                continue
            }
            let when = Self._dateFrom(body: body, stem: stem)

            for (ts, text) in Self._chunks(body) {
                newMeta.append(SearchMetaRecord(
                    transcriptId: stem,
                    mtime: current[stem] ?? 0,
                    when: when,
                    timestamp: ts,
                    text: text
                ))
                newPassages.append(when.isEmpty ? text : "\(when) \(text)")
            }
        }

        var newVectors: [Float] = []
        if !newPassages.isEmpty {
            for passage in newPassages {
                let tokens = Self._tokenize(passage)
                do {
                    let embed = try session.embed(inputIds: tokens.ids, attentionMask: tokens.mask)
                    newVectors.append(contentsOf: embed)
                } catch {
                    // Skip failed embeddings
                }
            }
        }

        let allMeta = keptMeta + newMeta
        let allVecs = Self._stackVectors(keptVecs, newVectors, dim: embeddingDim)

        let metaFile = cacheDir.appendingPathComponent("search_meta.json")
        try? FileManager.default.createDirectory(at: cacheDir, withIntermediateDirectories: true)
        if allVecs != nil && !allMeta.isEmpty {
            let metaJSON = try? JSONSerialization.data(withJSONObject: allMeta.map {
                ["transcript_id": $0.transcriptId, "mtime": $0.mtime,
                 "when": $0.when, "timestamp": $0.timestamp, "text": $0.text]
            })
            try? metaJSON?.write(to: metaFile)
            let npyFile = cacheDir.appendingPathComponent("search_vectors.npy")
            try? Self._saveNpyVectors(allVecs!, npyFile)
            return allMeta.count
        } else {
            try? "[]".write(to: metaFile, atomically: true, encoding: .utf8)
            try? Data().write(to: cacheDir.appendingPathComponent("search_vectors.npy"))
            return 0
        }
    }

    // MARK: - Private helpers (matching Search.swift patterns)

    private static func _tokenize(_ text: String) -> (ids: [Int64], mask: [Int32]) {
        let words = text.split(separator: " ").map { String($0) }
        var tokens: [Int64] = [0]
        var mask: [Int32] = [1]
        for word in words {
            let tokenIds = Self._charToIds(word)
            tokens.append(contentsOf: tokenIds)
            mask.append(contentsOf: Array(repeating: 1, count: tokenIds.count))
        }
        let maxLen = 256
        while tokens.count < maxLen {
            tokens.append(0)
            mask.append(0)
        }
        return (Array(tokens.prefix(maxLen)), Array(mask.prefix(maxLen)))
    }

    private static func _charToIds(_ word: String) -> [Int64] {
        Array(word.utf8).map { Int64($0) }
    }

    private static func _dotProduct(_ vectors: [Float], embedding: [Float]) -> [Double] {
        guard !vectors.isEmpty, !embedding.isEmpty else { return [] }
        let dim = embedding.count
        let numVectors = vectors.count / dim
        var scores: [Double] = []
        for i in 0..<numVectors {
            var score: Double = 0
            for j in 0..<dim {
                let v = vectors[i * dim + j]
                let e = embedding[j]
                score += Double(v) * Double(e)
            }
            scores.append(score)
        }
        return scores
    }

    private static func _loadMeta(_ cacheDir: URL) -> [SearchMetaRecord] {
        let metaFile = cacheDir.appendingPathComponent("search_meta.json")
        guard let data = try? Data(contentsOf: metaFile),
              let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            return []
        }
        var records: [SearchMetaRecord] = []
        for obj in arr {
            records.append(SearchMetaRecord(
                transcriptId: obj["transcript_id"] as? String ?? "",
                mtime: obj["mtime"] as? Double ?? 0,
                when: obj["when"] as? String ?? "",
                timestamp: obj["timestamp"] as? String ?? "",
                text: obj["text"] as? String ?? ""
            ))
        }
        return records
    }

    private static func _loadNpyVectors(_ data: Data, dim: Int) -> [Float]? {
        guard data.count >= 12 else { return nil }
        let magic = data.subdata(in: 0..<6)
        let magicStr = String(bytes: magic, encoding: .ascii) ?? ""
        guard magicStr.hasSuffix("NUMPY") else { return nil }

        let version = data[6]
        let headerLen: Int
        if version == 1 {
            headerLen = Int(data[7])
        } else {
            headerLen = Int(data[8]) | (Int(data[9]) << 8)
        }

        let headerStr = String(bytes: data[10 ..< 10 + headerLen], encoding: .utf8) ?? ""
        // Use NSRegularExpression for shape parsing (supports groups)
        let hRange = NSRange(headerStr.startIndex..<headerStr.endIndex, in: headerStr)
        guard let shapeMatch = shapePattern.firstMatch(in: headerStr, options: [], range: hRange) else {
            return nil
        }
        // Try group 1 first (the capture group for the number), fall back to full match
        let numRange: NSRange
        if shapeMatch.numberOfRanges >= 2, shapeMatch.range(at: 1).location != NSNotFound {
            numRange = shapeMatch.range(at: 1)
        } else {
            numRange = shapeMatch.range
        }
        guard let numStr = NSString(string: headerStr).substring(with: numRange) as String?,
              let numVectors = Int(numStr) else {
            return nil
        }

        let dataStart = 10 + headerLen
        let numBytes = numVectors * dim * MemoryLayout<Float>.size
        guard dataStart + numBytes <= data.count else { return nil }

        var floats = [Float](repeating: 0, count: numBytes)
        floats.withUnsafeMutableBufferPointer { ptr in
            data.copyBytes(to: ptr, from: dataStart ..< dataStart + numBytes)
        }
        return floats
    }

    private static func _saveNpyVectors(_ vectors: [Float], _ url: URL) throws {
        let header = "{'descr': '<f4', 'fortran_order': False, 'shape': (\(vectors.count),)}\n"
        let headerBytes = header.utf8
        let version1 = [UInt8(0x93), UInt8(0x4e), UInt8(0x55), UInt8(0x4d), UInt8(0x50), UInt8(0x59), UInt8(1), UInt8(headerBytes.count)]

        var data = Data()
        data.append(contentsOf: version1)
        data.append(contentsOf: headerBytes)
        data.append(Data(bytes: vectors, count: vectors.count * MemoryLayout<Float>.size))
        try data.write(to: url)
    }

    private static func _stackVectors(_ a: [Float]?, _ b: [Float]?, dim: Int) -> [Float]? {
        let parts = [a, b].compactMap { $0 }
        guard !parts.isEmpty else { return nil }
        var result = [Float]()
        for arr in parts {
            result.append(contentsOf: arr)
        }
        return result
    }

    private static func _dateFrom(body: String, stem: String) -> String {
        // Use NSRegularExpression like Search.swift's _fileDateFrom
        let header = String(body.prefix(40))
        let nsRange = NSRange(header.startIndex..<header.endIndex, in: header)
        if let m = dateHeaderPattern.firstMatch(in: header, options: [], range: nsRange) {
            return m.group(1, in: header)
        }
        let stemNS = NSRange(stem.startIndex..<stem.endIndex, in: stem)
        if let m = dateStemPattern.firstMatch(in: stem, options: [], range: stemNS) {
            return m.group(1, in: stem)
        }
        return ""
    }

    private static func _chunksWithLines(_ body: String) -> [(timestamp: String, first: Int, last: Int, text: String)] {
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
            if words.count >= 80 {
                result.append((startTS, first, last, words.joined(separator: " ")))
                words = []
            }
        }
        if !words.isEmpty {
            result.append((startTS, first, last, words.joined(separator: " ")))
        }
        return result
    }

    private static func _chunks(_ body: String) -> [(timestamp: String, text: String)] {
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
            if words.count >= 80 {
                result.append((startTS, words.joined(separator: " ")))
                words = []
            }
        }
        if !words.isEmpty {
            result.append((startTS, words.joined(separator: " ")))
        }
        return result
    }
}