/// Speaker diarization via ONNX.
///
/// The Python app runs a pyannote pipeline (speaker-diarization-community-1
/// or speaker-diarization-3.1): a segmentation model + an embedding model +
/// CPU clustering on top. This port exports both models to ONNX (Python
/// dev-side, torch dependency), then runs segmentation and embedding through
/// ONNXRuntime and clusters in Swift.

import Foundation
import TrnscrbONNX

/// ONNX-backed diarization backend.
public final class ONNXDiarizer: DiarizerBackend, @unchecked Sendable {
    private var segmentation: ONNXSession?
    private var embedding: ONNXSession?
    private let modelDir: URL

    public var isAvailable: Bool { segmentation != nil }

    public static let minTurnDuration: Double = 0.9
    public static let maxSpeakers: Int = 8

    public init(modelDir: URL, hfToken: String? = nil) {
        self.modelDir = modelDir

        do {
            let segPath = modelDir.appendingPathComponent("segmentation.onnx")
            let embPath = modelDir.appendingPathComponent("embedding.onnx")

            if FileManager.default.fileExists(atPath: segPath.path) &&
               FileManager.default.fileExists(atPath: embPath.path) {
                self.segmentation = try ONNXSession(modelPath: segPath.path)
                self.embedding = try ONNXSession(modelPath: embPath.path)
            } else {
                self.segmentation = nil
                self.embedding = nil
            }
        } catch {
            TrnscrbLog.shared.warning("ONNXDiarizer init failed: \(error)")
            self.segmentation = nil
            self.embedding = nil
        }
    }

    // MARK: - Diarize

    public func diarize(wavPath: String) throws -> [DiarizationSegment] {
        guard let segmentation = segmentation else {
            throw TranscriberError.unavailable("Diarization model not available")
        }

        let samples = try readWav(wavPath)
        let segOutput = try runSegmentation(samples: samples, session: segmentation)
        let turns = extractTurns(segmentation: segOutput)
        let embeddings = try runEmbeddings(turns: turns, samples: samples)
        let labeledTurns = assignLabels(turns: turns, embeddings: embeddings)

        return labeledTurns.map {
            DiarizationSegment(speaker: $0.speaker, start: $0.start, end: $0.end)
        }
    }

    // MARK: - WAV reading

    private func readWav(_ path: String) throws -> [Float] {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else {
            throw DiarizerError.waveFileNotFound(path)
        }
        guard data.count >= 44 else {
            throw DiarizerError.invalidWav("File too small")
        }

        guard String(bytes: data[0..<4], encoding: .ascii) == "RIFF" else {
            throw DiarizerError.invalidWav("Not a WAV file")
        }
        guard String(bytes: data[8..<12], encoding: .ascii) == "WAVE" else {
            throw DiarizerError.invalidWav("Not a WAVE file")
        }
        guard String(bytes: data[12..<16], encoding: .ascii) == "fmt " else {
            throw DiarizerError.invalidWav("Missing fmt chunk")
        }

        let _ = Int(data[16]) | (Int(data[17]) << 8)
        let channels = Int(data[18]) | (Int(data[19]) << 8)
        let _ = Int(data[20]) | (Int(data[21]) << 8) | (Int(data[22]) << 16) | (Int(data[23]) << 24)
        let bitsPerSample = Int(data[24]) | (Int(data[25]) << 8)

        // Find data chunk
        var _dataOffset = 0
        var _dataLength = 0
        var pos = 20
        while pos < data.count - 8 {
            let chunkId = String(bytes: data[pos..<pos + 4], encoding: .ascii) ?? ""
            if chunkId == "data" {
                _dataOffset = pos + 8
                _dataLength = Int(data[pos + 4]) | (Int(data[pos + 5]) << 8) | (Int(data[pos + 6]) << 16) | (Int(data[pos + 7]) << 24)
                break
            }
            let chunkSize = Int(data[pos + 4]) | (Int(data[pos + 5]) << 8) | (Int(data[pos + 6]) << 16) | (Int(data[pos + 7]) << 24)
            pos += 8 + chunkSize
            if chunkSize % 2 != 0 { pos += 1 }
        }

        guard _dataLength > 0 else {
            throw DiarizerError.invalidWav("No data chunk found")
        }

        let bytesPerSample = bitsPerSample / 8
        let totalSamples = _dataLength / (bytesPerSample * max(channels, 1))
        var samples: [Float] = []
        samples.reserveCapacity(totalSamples)
        let sampleData = data.subdata(in: _dataOffset..<_dataOffset + _dataLength)

        for i in 0..<totalSamples {
            let idx = i * bytesPerSample
            if bitsPerSample == 16 {
                let lo = UInt16(sampleData[idx])
                let hi = UInt16(sampleData[idx + 1]) << 8
                let val = Int16(bitPattern: lo | hi)
                samples.append(Float(val) / 32768.0)
            } else if bitsPerSample == 32 {
                let floatVal = sampleData[idx..<idx + 4].withUnsafeBytes { ptr in
                    ptr.loadUnaligned(as: Float32.self)
                }
                samples.append(floatVal)
            }
        }

        if channels > 1 && samples.count % channels == 0 {
            var mono: [Float] = []
            mono.reserveCapacity(samples.count / channels)
            for i in 0..<samples.count / channels {
                var sum: Float = 0
                for c in 0..<channels { sum += samples[i * channels + c] }
                mono.append(sum / Float(channels))
            }
            samples = mono
        }

        return samples
    }

    // MARK: - Segmentation

    private func runSegmentation(samples: [Float], session: ONNXSession) throws -> [Float] {
        let normalized = normalize(samples)
        let chunkSize = 16_000
        let stride = 8_000

        var allOutputs: [Float] = []
        var startIdx = 0

        while startIdx + chunkSize <= normalized.count {
            let chunk = Array(normalized[startIdx..<startIdx + chunkSize])
            let padded = padIfNeeded(chunk, to: chunkSize)
            let tensor = OnnxTensor(name: "", data: .float32(padded), shape: [1, padded.count])
            let results = try session.run(inputs: [tensor])
            if let output = results.first, let floats = output.data.asFloat32() {
                allOutputs.append(contentsOf: floats)
            }
            startIdx += stride
        }

        return allOutputs
    }

    // MARK: - Embeddings

    private func runEmbeddings(turns: [(start: Double, end: Double)], samples: [Float]) throws -> [(turnIdx: Int, vec: [Float])] {
        guard let embedding = embedding else { return [] }

        var result: [(turnIdx: Int, vec: [Float])] = []

        for (turnIdx, turn) in turns.enumerated() {
            let startSample = Int(turn.start * 16_000)
            let endSample = Int(turn.end * 16_000)

            guard startSample < samples.count, startSample < endSample else { continue }
            let excerpt = Array(samples[startSample..<min(endSample, samples.count)])
            let normalized = normalize(excerpt)

            let modelDuration = 16_000
            let padded = padIfNeeded(normalized, to: modelDuration)

            do {
                let tensor = OnnxTensor(name: "", data: .float32(padded), shape: [1, padded.count])
                let results = try embedding.run(inputs: [tensor])
                if let output = results.first, let vec = output.data.asFloat32(), !vec.isEmpty {
                    result.append((turnIdx: turnIdx, vec: vec))
                }
            } catch {
                TrnscrbLog.shared.debug("Embedding failed for turn \(turnIdx): \(error)")
            }
        }

        return result
    }

    // MARK: - Turn extraction

    private func extractTurns(segmentation: [Float]) -> [(start: Double, end: Double)] {
        let frameDuration = 0.5
        let maxSpk = ONNXDiarizer.maxSpeakers
        let framePerSpeaker = max(segmentation.count / maxSpk, 1)

        var turns: [(start: Double, end: Double)] = []

        for spkIdx in 0..<maxSpk {
            let frameStart = spkIdx * framePerSpeaker
            let frameEnd = frameStart + framePerSpeaker
            guard frameStart < segmentation.count else { break }

            var activeStart: Int? = nil
            for fIdx in frameStart..<min(frameEnd, segmentation.count) {
                let val = segmentation[fIdx]
                if val > 0.5 {
                    if activeStart == nil { activeStart = fIdx }
                } else if activeStart != nil {
                    let dur = Double(fIdx - activeStart!) * frameDuration
                    guard dur >= ONNXDiarizer.minTurnDuration else { continue }
                    turns.append((Double(activeStart!) * frameDuration, Double(fIdx) * frameDuration))
                    activeStart = nil
                }
            }
            if let start = activeStart, start < segmentation.count {
                let dur = Double(segmentation.count - start) * frameDuration
                guard dur >= ONNXDiarizer.minTurnDuration else { continue }
                turns.append((Double(start) * frameDuration, Double(segmentation.count) * frameDuration))
            }
        }

        return turns
    }

    // MARK: - Speaker labeling

    private func assignLabels(
        turns: [(start: Double, end: Double)],
        embeddings: [(turnIdx: Int, vec: [Float])]
    ) -> [(start: Double, end: Double, speaker: Int)] {
        guard !embeddings.isEmpty else {
            return turns.enumerated().map { (offset, turn) -> (start: Double, end: Double, speaker: Int) in
                (start: turn.start, end: turn.end, speaker: offset)
            }
        }

        var labels: [Int: Int] = [:]
        var speakerCounter = 0

        for emb in embeddings {
            if let similarIdx = findSimilar(embedding: emb.vec, embeddings: embeddings, labels: labels) {
                labels[emb.turnIdx] = labels[similarIdx]!
            } else {
                labels[emb.turnIdx] = speakerCounter
                speakerCounter += 1
            }
        }

        return turns.enumerated().map { (offset, turn) -> (start: Double, end: Double, speaker: Int) in
            let spk = labels[offset] ?? -1
            return (start: turn.start, end: turn.end, speaker: spk)
        }
    }

    private func findSimilar(embedding: [Float], embeddings: [(turnIdx: Int, vec: [Float])], labels: [Int: Int]) -> Int? {
        var bestIdx: Int?
        var bestSim: Float = -1.0

        for emb in embeddings {
            guard let existingLabel = labels[emb.turnIdx], existingLabel >= 0 else { continue }
            let sim = cosineSimilarity(embedding: embedding, other: emb.vec)
            if sim > bestSim {
                bestSim = sim
                bestIdx = emb.turnIdx
            }
        }

        return bestIdx
    }

    // MARK: - Helpers

    private func normalize(_ samples: [Float]) -> [Float] {
        var maxVal: Float = 0
        for s in samples {
            let a = abs(s)
            if a > maxVal { maxVal = a }
        }
        guard maxVal > 0 else { return samples }
        return samples.map { $0 / maxVal }
    }

    private func padIfNeeded(_ samples: [Float], to target: Int) -> [Float] {
        guard samples.count < target else { return Array(samples.prefix(target)) }
        var padded = samples
        padded += Array(repeating: 0, count: target - samples.count)
        return padded
    }

    private func cosineSimilarity(embedding: [Float], other: [Float]) -> Float {
        guard embedding.count == other.count, !embedding.isEmpty else { return 0 }
        var dot: Float = 0
        var normA: Float = 0
        var normB: Float = 0
        for i in 0..<embedding.count {
            dot += embedding[i] * other[i]
            normA += embedding[i] * embedding[i]
            normB += other[i] * other[i]
        }
        let denom = sqrt(normA) * sqrt(normB)
        return denom > 0 ? dot / denom : 0
    }
}

// MARK: - Error

public enum DiarizerError: Error, CustomStringConvertible {
    case waveFileNotFound(String)
    case invalidWav(String)
    case segmentationFailed(String)
    case embeddingFailed(String)

    public var description: String {
        switch self {
        case .waveFileNotFound(let path): "WAV file not found: \(path)"
        case .invalidWav(let msg): "Invalid WAV: \(msg)"
        case .segmentationFailed(let msg): "Segmentation failed: \(msg)"
        case .embeddingFailed(let msg): "Embedding failed: \(msg)"
        }
    }
}