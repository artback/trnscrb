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
            if FileManager.default.fileExists(atPath: segPath.path) {
                self.segmentation = try ONNXSession(modelPath: segPath.path)
                if FileManager.default.fileExists(atPath: embPath.path) {
                    self.embedding = try ONNXSession(modelPath: embPath.path)
                }
            } else {
                self.segmentation = nil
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
        guard samples.count > 16_000 else { return [] }

        let windows = try segmentWindows(samples: samples, session: segmentation)
        let local = windows.flatMap { $0 }
        let turns = (embedding != nil && local.count > 1)
            ? cluster(local, samples: samples)
            : stitch(windows: windows)
        return turns.map {
            DiarizationSegment(speaker: $0.speaker, start: $0.start, end: $0.end)
        }
    }

    private struct LocalTurn {
        var speaker: Int
        var start: Double
        var end: Double
    }

    /// One 10 s window of pyannote segmentation, slid across the recording.
    ///
    /// The model outputs 589 frames × 7 powerset classes per window; the class
    /// is the *set* of up-to-two speakers active in that frame, not a single
    /// id. Windows are batched because a 1-hour meeting is hundreds of them.
    private func segmentWindows(samples: [Float], session: ONNXSession) throws -> [[LocalTurn]] {
        let window = 160_000          // 10 s at 16 kHz — the model's fixed input
        let hop = 32_000              // 2 s: 8 s of overlap between windows
        let frames = 589
        let frameDuration = 10.0 / Double(frames)

        var starts: [Int] = []
        var offset = 0
        while offset + window <= samples.count {
            starts.append(offset)
            offset += hop
        }
        if starts.isEmpty {
            starts = [max(0, samples.count - window)]
        }

        var windows: [[LocalTurn]] = []
        let batchSize = 8
        var index = 0
        while index < starts.count {
            let batch = Array(starts[index..<min(index + batchSize, starts.count)])
            var input = [Float](repeating: 0, count: batch.count * window)
            for (b, start) in batch.enumerated() {
                let available = min(window, samples.count - start)
                input.replaceSubrange(
                    (b * window)..<(b * window + available),
                    with: samples[start..<(start + available)])
            }

            let tensor = OnnxTensor(
                name: "", data: .float32(input), shape: [batch.count, 1, window])
            let outputs = try session.run(inputs: [tensor])
            guard let scores = outputs.first?.data.asFloat32(),
                  scores.count >= batch.count * frames * 7 else {
                throw TranscriberError.transcribeFailed("diarization: unexpected output shape")
            }

            for b in 0..<batch.count {
                let base = b * frames * 7
                windows.append(localTurns(
                    scores: Array(scores[base..<(base + frames * 7)]),
                    frames: frames,
                    frameDuration: frameDuration,
                    windowStart: Double(batch[b]) / 16_000.0))
            }
            index += batch.count
        }
        return windows
    }

    /// Collapse one window's per-frame powerset into speaker intervals.
    ///
    /// Powerset classes: 0 {}, 1 {0}, 2 {1}, 3 {2}, 4 {0,1}, 5 {0,2}, 6 {1,2}.
    private func localTurns(
        scores: [Float], frames: Int, frameDuration: Double, windowStart: Double
    ) -> [LocalTurn] {
        let sets: [Set<Int>] = [[], [0], [1], [2], [0, 1], [0, 2], [1, 2]]

        var active = Set<Int>()
        var runStart = [Int: Int]()
        var turns: [LocalTurn] = []

        func close(_ speaker: Int, at frame: Int) {
            guard let start = runStart[speaker] else { return }
            runStart[speaker] = nil
            let startTime = windowStart + Double(start) * frameDuration
            let endTime = windowStart + Double(frame) * frameDuration
            if endTime - startTime >= 0.25 {
                turns.append(LocalTurn(speaker: speaker, start: startTime, end: endTime))
            }
        }

        for frame in 0..<frames {
            let base = frame * 7
            var best = 0
            var bestScore = scores[base]
            for c in 1..<7 where scores[base + c] > bestScore {
                best = c
                bestScore = scores[base + c]
            }
            let speakers = sets[best]

            for speaker in active.subtracting(speakers) {
                close(speaker, at: frame)
            }
            for speaker in speakers.subtracting(active) {
                runStart[speaker] = frame
            }
            active = speakers
        }
        for speaker in active {
            close(speaker, at: frames)
        }
        return turns
    }

    /// Group turns by voice.
    ///
    /// The segmentation model names speakers only *within* a window, so the
    /// same person returns as a new local id whenever the conversation comes
    /// back to them. Speaker embeddings + agglomerative clustering fix that.
    private func cluster(
        _ turns: [LocalTurn], samples: [Float]
    ) -> [(speaker: Int, start: Double, end: Double)] {
        guard let embedding else { return [] }
        let window = 48_000   // 3 s — the exported graph's fixed input

        // One embedding per turn, batched.
        var vectors: [[Float]] = []
        let batchSize = 8
        var index = 0
        while index < turns.count {
            let batch = Array(turns[index..<min(index + batchSize, turns.count)])
            var input = [Float](repeating: 0, count: batch.count * window)
            for (b, turn) in batch.enumerated() {
                let start = max(0, Int(turn.start * 16_000))
                let end = min(samples.count, Int(turn.end * 16_000))
                guard start < end else { continue }
                let take = min(window, end - start)
                input.replaceSubrange(
                    (b * window)..<(b * window + take),
                    with: samples[start..<(start + take)])
            }
            let tensor = OnnxTensor(
                name: "", data: .float32(input), shape: [batch.count, 1, window])
            guard let out = try? embedding.run(inputs: [tensor]).first?.data.asFloat32(),
                  out.count >= batch.count * 256 else {
                index += batch.count
                continue
            }
            for b in 0..<batch.count {
                let slice = Array(out[(b * 256)..<((b + 1) * 256)])
                let norm = (slice.reduce(Float(0)) { $0 + $1 * $1 }).squareRoot()
                vectors.append(norm > 0 ? slice.map { $0 / norm } : slice)
            }
            index += batch.count
        }
        guard vectors.count == turns.count else { return stitch(windows: [turns]) }

        // Agglomerative average-link clustering on cosine similarity.
        var clusters: [[Int]] = (0..<turns.count).map { [$0] }
        let threshold: Float = 0.5
        while clusters.count > 1 {
            var bestPair: (Int, Int)?
            var bestScore: Float = threshold
            for i in 0..<clusters.count {
                for j in (i + 1)..<clusters.count {
                    var sum: Float = 0
                    for a in clusters[i] {
                        for b in clusters[j] {
                            sum += zip(vectors[a], vectors[b]).reduce(0) { $0 + $1.0 * $1.1 }
                        }
                    }
                    let score = sum / Float(clusters[i].count * clusters[j].count)
                    if score > bestScore {
                        bestScore = score
                        bestPair = (i, j)
                    }
                }
            }
            guard let (i, j) = bestPair else { break }
            clusters[i].append(contentsOf: clusters[j])
            clusters.remove(at: j)
        }

        var speakerOf = [Int: Int]()
        for (speaker, members) in clusters.enumerated() {
            for member in members { speakerOf[member] = speaker }
        }

        // Merge each speaker's turns, dropping slivers.
        var bySpeaker: [Int: [(Double, Double)]] = [:]
        for (i, turn) in turns.enumerated() {
            bySpeaker[speakerOf[i] ?? 0, default: []].append((turn.start, turn.end))
        }
        var merged: [(speaker: Int, start: Double, end: Double)] = []
        for (speaker, spans) in bySpeaker {
            var sorted = spans.sorted { $0.0 < $1.0 }
            guard var current = sorted.first else { continue }
            sorted.removeFirst()
            for span in sorted {
                if span.0 - current.1 <= 0.6 {
                    current.1 = max(current.1, span.1)
                } else {
                    merged.append((speaker, current.0, current.1))
                    current = span
                }
            }
            merged.append((speaker, current.0, current.1))
        }

        merged = merged.filter { $0.end - $0.start >= Self.minTurnDuration }
        var order: [Int: Int] = [:]
        var next = 0
        for turn in merged.sorted(by: { $0.start < $1.start }) where order[turn.speaker] == nil {
            order[turn.speaker] = next
            next += 1
        }
        return merged.sorted { $0.start < $1.start }
            .map { (order[$0.speaker] ?? 0, $0.start, $0.end) }
    }

    /// Follow each window-local speaker into a global track.
    ///
    /// Local ids are meaningless across windows, so a turn joins the track
    /// whose activity ended most recently (within a couple of seconds) and is
    /// not already claimed by a concurrent speaker in this window.
    private func stitch(windows: [[LocalTurn]]) -> [(speaker: Int, start: Double, end: Double)] {
        struct Track {
            var speaker: Int
            var lastEnd: Double
            var turns: [(Double, Double)]
        }

        var tracks: [Track] = []
        for window in windows {
            var claimed = Set<Int>()
            for turn in window.sorted(by: { $0.start < $1.start }) {
                let candidate = tracks.indices
                    .filter { !claimed.contains($0) && tracks[$0].lastEnd <= turn.start + 8.0 }
                    .max { tracks[$0].lastEnd < tracks[$1].lastEnd }

                if let idx = candidate {
                    tracks[idx].turns.append((turn.start, turn.end))
                    tracks[idx].lastEnd = max(tracks[idx].lastEnd, turn.end)
                    claimed.insert(idx)
                } else {
                    tracks.append(Track(
                        speaker: tracks.count, lastEnd: turn.end,
                        turns: [(turn.start, turn.end)]))
                    claimed.insert(tracks.count - 1)
                }
            }
        }

        var merged: [(speaker: Int, start: Double, end: Double)] = []
        for track in tracks {
            var sorted = track.turns.sorted { $0.0 < $1.0 }
            guard !sorted.isEmpty else { continue }
            var current = sorted.removeFirst()
            for turn in sorted {
                if turn.0 - current.1 <= 0.6 {
                    current.1 = max(current.1, turn.1)
                } else {
                    merged.append((track.speaker, current.0, current.1))
                    current = turn
                }
            }
            merged.append((track.speaker, current.0, current.1))
        }

        merged = merged.filter { $0.end - $0.start >= Self.minTurnDuration }

        // Renumber speakers by first appearance so labels read naturally.
        var order: [Int: Int] = [:]
        var next = 0
        for turn in merged.sorted(by: { $0.start < $1.start }) where order[turn.speaker] == nil {
            order[turn.speaker] = next
            next += 1
        }
        return merged
            .sorted { $0.start < $1.start }
            .map { (order[$0.speaker] ?? 0, $0.start, $0.end) }
            .prefix(Self.maxSpeakers * 64)
            .map { $0 }
    }

    // MARK: - WAV reading

    private func readWav(_ path: String) throws -> [Float] {
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: path)) else {
            throw DiarizerError.waveFileNotFound(path)
        }
        guard data.count >= 44,
              String(bytes: data[0..<4], encoding: .ascii) == "RIFF",
              String(bytes: data[8..<12], encoding: .ascii) == "WAVE" else {
            throw DiarizerError.invalidWav("Not a WAV file")
        }

        // Walk the chunk list: "fmt " carries the format, "data" the samples.
        // They are not at fixed offsets (LIST/FLLR chunks are common, and the
        // fmt payload starts after its own 8-byte header, not at 16).
        var channels = 0
        var sampleRate = 0
        var bitsPerSample = 0
        var dataOffset = 0
        var dataLength = 0

        var pos = 12
        while pos + 8 <= data.count {
            let id = String(bytes: data[pos..<pos + 4], encoding: .ascii) ?? ""
            let size = Int(data[pos + 4]) | (Int(data[pos + 5]) << 8)
                | (Int(data[pos + 6]) << 16) | (Int(data[pos + 7]) << 24)
            let payload = pos + 8

            if id == "fmt ", payload + 16 <= data.count {
                channels = Int(data[payload + 2]) | (Int(data[payload + 3]) << 8)
                sampleRate = Int(data[payload + 4]) | (Int(data[payload + 5]) << 8)
                    | (Int(data[payload + 6]) << 16) | (Int(data[payload + 7]) << 24)
                bitsPerSample = Int(data[payload + 14]) | (Int(data[payload + 15]) << 8)
            } else if id == "data" {
                dataOffset = payload
                dataLength = min(size, max(0, data.count - payload))
                break
            }

            pos = payload + size + (size % 2)
        }

        guard dataLength > 0, channels > 0, bitsPerSample > 0 else {
            throw DiarizerError.invalidWav("No data chunk found")
        }

        let bytesPerSample = bitsPerSample / 8
        let totalSamples = dataLength / (bytesPerSample * channels)
        var samples: [Float] = []
        samples.reserveCapacity(totalSamples)

        if bitsPerSample == 16 {
            for i in 0..<totalSamples {
                let idx = dataOffset + i * 2 * channels
                guard idx + 1 < data.count else { break }
                let value = Int16(bitPattern: UInt16(data[idx]) | (UInt16(data[idx + 1]) << 8))
                samples.append(Float(value) / 32768.0)
            }
        } else if bitsPerSample == 32 {
            for i in 0..<totalSamples {
                let idx = dataOffset + i * 4 * channels
                guard idx + 3 < data.count else { break }
                let value = data[idx..<idx + 4].withUnsafeBytes {
                    $0.loadUnaligned(as: Float32.self)
                }
                samples.append(value)
            }
        } else {
            throw DiarizerError.invalidWav("Unsupported bit depth \(bitsPerSample)")
        }

        if channels > 1 {
            var mono: [Float] = []
            mono.reserveCapacity(samples.count / channels)
            var i = 0
            while i + channels <= samples.count {
                var sum: Float = 0
                for c in 0..<channels { sum += samples[i + c] }
                mono.append(sum / Float(channels))
                i += channels
            }
            samples = mono
        }

        if sampleRate != 16_000 && sampleRate > 0 {
            throw DiarizerError.invalidWav("Expected 16 kHz, got \(sampleRate) Hz")
        }
        return samples
    }

    private func normalize(_ samples: [Float]) -> [Float] {
        let peak = samples.reduce(Float(0)) { max($0, abs($1)) }
        guard peak > 0 else { return samples }
        return samples.map { $0 / peak }
    }

    private func padIfNeeded(_ samples: [Float], to target: Int) -> [Float] {
        if samples.count >= target { return Array(samples.prefix(target)) }
        return samples + [Float](repeating: 0, count: target - samples.count)
    }
}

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