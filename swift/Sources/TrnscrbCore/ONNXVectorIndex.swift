import Foundation
import TrnscrbONNX

/// ONNX-backed VectorIndex using a sentence-transformers embedding model.
public final class ONNXVectorIndex: VectorIndex, @unchecked Sendable {
    /// Whether the encoder and tokenizer loaded (independent of index contents).
    public let hasModel: Bool
    public let isAvailable: Bool
    private let session: ONNXSession?
    private let tokenizer: BertWordPieceTokenizer?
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
        pattern: #"'shape'\s*:\s*\(([^)]*)\)"#, options: [])
    private static let numPattern = try! NSRegularExpression(
        pattern: #"\d+"#, options: [])

    // MARK: - Initialization

    public init?(cacheDirURL: URL = URL(fileURLWithPath: "/.config/trnscrb")) {
        self.cacheDir = cacheDirURL
        var session: ONNXSession?

        let modelsDir = cacheDirURL.appendingPathComponent("models")
        let modelPath = modelsDir.appendingPathComponent("search_embed.onnx")
        let vocabPath = modelsDir.appendingPathComponent("vocab.txt")

        do {
            // One intra-op thread made a full rebuild take ~9 minutes for
            // ~4.4k passages; the encoder parallelises well across cores.
            let threads = max(1, min(8, ProcessInfo.processInfo.activeProcessorCount))
            session = try ONNXSession(modelPath: modelPath.path, intraOpThreads: threads)
        } catch {
            session = nil
        }

        // The embedding space only matches the index when the query is
        // tokenized the same way the passages were; without a vocab there
        // is no correct tokenization, so degrade to keyword search rather
        // than feed the model nonsense.
        self.tokenizer = BertWordPieceTokenizer(vocabFileURL: vocabPath)
        self.session = session
        self.embeddingDim = session?.outputDim ?? 384

        self.meta = Self._loadMeta(cacheDirURL)

        var loadedVectors: [Float] = []
        let vectorsFile = cacheDirURL.appendingPathComponent("search_vectors.npy")
        if let data = try? Data(contentsOf: vectorsFile) {
            loadedVectors = Self._loadNpyVectors(data, dim: self.embeddingDim) ?? []
        }
        self.vectors = loadedVectors

        self.hasModel = session != nil && tokenizer != nil
        self.isAvailable = hasModel && !vectors.isEmpty && !meta.isEmpty
    }

    // MARK: - VectorIndex protocol

    public func search(query: String, k: Int = 8) -> [VectorHit] {
        guard let session, let tokenizer, !vectors.isEmpty, !meta.isEmpty, k > 0 else {
            return []
        }

        let tokens = tokenizer.encode(query)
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
        guard let session, let tokenizer else {
            return 0
        }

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
            // A missing stem is new — Python treats `indexed.get(stem)` as
            // None and therefore "changed".
            if let idx = existingIndexed[stem] {
                if existingMeta[idx].mtime != mtime { changedStems.insert(stem) }
            } else {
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

        // Copy whole rows, not single floats — `vectors` is a flat
        // row-major matrix of `embeddingDim`-wide rows.
        var keptVecs: [Float] = []
        let storedRows = embeddingDim > 0 ? vectors.count / embeddingDim : 0
        for row in keepRows where row < storedRows {
            let start = row * embeddingDim
            keptVecs.append(contentsOf: vectors[start..<(start + embeddingDim)])
        }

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

        // Embed in batches: the encoder runs a whole batch per graph call, so
        // this is the difference between one run and N runs over an archive.
        var newVectors: [Float] = []
        if !newPassages.isEmpty {
            let batchSize = max(
                1, Int(ProcessInfo.processInfo.environment["TRNSCRB_EMBED_BATCH"] ?? "") ?? 16)
            let seqLen = BertWordPieceTokenizer.maxLength
            var start = 0
            while start < newPassages.count {
                let end = min(start + batchSize, newPassages.count)
                var ids: [Int64] = []
                var mask: [Int32] = []
                ids.reserveCapacity((end - start) * seqLen)
                mask.reserveCapacity((end - start) * seqLen)
                for passage in newPassages[start..<end] {
                    let tokens = tokenizer.encode(passage)
                    ids.append(contentsOf: tokens.ids)
                    mask.append(contentsOf: tokens.mask)
                }
                do {
                    let embedded = try session.embedBatch(
                        inputIds: ids, attentionMask: mask,
                        batch: end - start, seqLen: seqLen)
                    newVectors.append(contentsOf: embedded)
                } catch {
                    // Skip a failed batch rather than losing the whole index.
                }
                start = end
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
            try? Self._saveNpyVectors(allVecs!, dim: embeddingDim, npyFile)
            return allMeta.count
        } else {
            try? "[]".write(to: metaFile, atomically: true, encoding: .utf8)
            try? Data().write(to: cacheDir.appendingPathComponent("search_vectors.npy"))
            return 0
        }
    }

    // MARK: - Private helpers (matching Search.swift patterns)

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
        guard data.count >= 10 else { return nil }
        let magic = String(bytes: data.subdata(in: 0..<6), encoding: .ascii) ?? ""
        guard magic.hasSuffix("NUMPY") else { return nil }

        // Major version at byte 6. v1 stores the header length as a uint16
        // at byte 8; v2/v3 widen it to uint32 there. (The minor version at
        // byte 7 is not part of the length.)
        let major = data[6]
        let headerLen: Int
        let dataStart: Int
        if major == 1 {
            headerLen = Int(data[8]) | (Int(data[9]) << 8)
            dataStart = 10
        } else {
            guard data.count >= 12 else { return nil }
            headerLen = Int(data[8]) | (Int(data[9]) << 8)
                | (Int(data[10]) << 16) | (Int(data[11]) << 24)
            dataStart = 12
        }
        guard headerLen > 0, dataStart + headerLen <= data.count else { return nil }

        let header = String(bytes: data[dataStart ..< dataStart + headerLen],
                            encoding: .utf8) ?? ""
        let hRange = NSRange(header.startIndex..<header.endIndex, in: header)
        guard let shapeMatch = shapePattern.firstMatch(in: header, options: [], range: hRange) else {
            return nil
        }
        let shapeStr = shapeMatch.group(1, in: header)
        let dims = shapeStr.split(separator: ",")
            .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
        guard let rows = dims.first, rows >= 0 else { return nil }
        let stride = dims.count > 1 ? dims[1] : 1
        // A 1-D file (empty index) has no data; a 2-D file must match the
        // model's output width or the dot product would read the wrong rows.
        if dims.count > 1 && stride != dim {
            return nil
        }

        let elementCount = rows * stride
        let byteCount = elementCount * MemoryLayout<Float>.size
        guard dataStart + headerLen + byteCount <= data.count else { return nil }
        if elementCount == 0 { return [] }

        var floats = [Float](repeating: 0, count: elementCount)
        floats.withUnsafeMutableBufferPointer { ptr in
            data.copyBytes(to: ptr, from: (dataStart + headerLen)..<(dataStart + headerLen + byteCount))
        }
        return floats
    }

    private static func _saveNpyVectors(_ vectors: [Float], dim: Int, _ url: URL) throws {
        guard dim > 0 else { throw CocoaError(.fileWriteInvalidFileName) }
        let rows = vectors.count / dim
        let shape = "(\(rows), \(dim))"
        var header = "{'descr': '<f4', 'fortran_order': False, 'shape': \(shape), }\n"

        // numpy pads the header so the data begins on a 64-byte boundary.
        let padding = 64 - ((10 + header.utf8.count) % 64)
        if padding < 64 {
            let body = header.dropLast()
            header = String(body) + String(repeating: " ", count: padding) + "\n"
        }

        let headerBytes = Array(header.utf8)
        var data = Data([0x93, 0x4e, 0x55, 0x4d, 0x50, 0x59, 1, 0])
        let len = UInt16(headerBytes.count)
        data.append(UInt8(len & 0xff))
        data.append(UInt8(len >> 8))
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