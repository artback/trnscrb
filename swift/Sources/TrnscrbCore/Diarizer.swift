import Foundation

/// One speaker's diarization segment — the unit voiceprints, attribution,
/// and speaker-scoped search consume. Speaker ids are the clustering's
/// ordinal (0-based), not names.
public struct DiarizationSegment: Equatable, Sendable, Hashable {
    public let speaker: Int
    public let start: Double
    public let end: Double

    public init(speaker: Int, start: Double, end: Double) {
        self.speaker = speaker
        self.start = start
        self.end = end
    }
}

/// One speaker-diarization backend. The release build provides the ONNX
/// implementation (pyannote segmentation + embedding exports through
/// `ONNXSession`, CPU clustering in Swift — see PORT.md for the decision);
/// tests inject a mock.
public protocol DiarizerBackend: Sendable {
    /// False when the backend cannot run (no model, backend not built).
    /// Consumers degrade to no speaker labels, exactly like the Python app
    /// degrades without pyannote.
    var isAvailable: Bool { get }

    func diarize(wavPath: String) throws -> [DiarizationSegment]
}

/// Reports unavailable; `diarize` throws. The default until the ONNX
/// diarizer lands.
public struct NoopDiarizer: DiarizerBackend {
    public init() {}

    public var isAvailable: Bool { false }

    public func diarize(wavPath: String) throws -> [DiarizationSegment] {
        _ = wavPath
        throw TranscriberError.unavailable("diarization backend not built in this configuration")
    }
}