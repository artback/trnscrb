import Foundation
import TrnscrbCT2
import TrnscrbONNX

// MARK: - ASR

/// One Whisper/Parakeet segment with model timestamps — the faster-whisper
/// segment shape the transcript formatter expects.
public struct ASRSegment: Equatable, Sendable {
    public let start: Double
    public let end: Double
    public let text: String
    public init(start: Double, end: Double, text: String) {
        self.start = start
        self.end = end
        self.text = text
    }
}

public struct ASRResult: Equatable, Sendable {
    public let segments: [ASRSegment]
    public let language: String?
    public init(segments: [ASRSegment], language: String?) {
        self.segments = segments
        self.language = language
    }
}

public enum TranscriberError: Error, Equatable {
    case unavailable(String)
    case transcribeFailed(String)
    case alreadyLoaded
}

/// One ASR backend. The release build ships `CT2Transcriber` (CTranslate2,
/// the engine under faster-whisper); tests and the dev loop inject
/// `MockTranscriber`.
public protocol TranscriberBackend {
    func load(modelPath: String, device: String) throws
    func transcribe(
        wavPath: String,
        sampleRate: Int,
        beamSize: Int,
        language: String?,
        initialPrompt: String?
    ) throws -> ASRResult
    func unload()
}

/// CTranslate2-backed transcriber through the C facade (`TrnscrbCT2`).
/// Synchronous, single-threaded use.
public final class CT2Transcriber: TranscriberBackend, @unchecked Sendable {
    private var handle: OpaquePointer?
    private var loadedPath: String?

    public init() {}

    public func load(modelPath: String, device: String) throws {
        if handle != nil {
            throw TranscriberError.alreadyLoaded
        }
        let h: OpaquePointer? = modelPath.withCString { path in
            device.withCString { dev in
                trnscrb_ct2_load(path, dev)
            }
        }
        guard let h else {
            throw TranscriberError.unavailable(Self.lastError ?? "ctranslate2 load failed")
        }
        handle = h
        loadedPath = modelPath
    }

    public func transcribe(
        wavPath: String,
        sampleRate: Int,
        beamSize: Int,
        language: String?,
        initialPrompt: String?
    ) throws -> ASRResult {
        guard let handle else {
            throw TranscriberError.unavailable("model not loaded")
        }
        var out = trnscrb_ct2_result(segments: nil, num_segments: 0, language: nil)
        let sr = Int32(sampleRate)
        let beam = Int32(beamSize)
        let rc: Int32 = wavPath.withCString { wav in
            language.map { $0.withCString { l in trnscrb_ct2_transcribe(
                handle, wav, sr, beam, l, initialPrompt, &out) } }
                ?? initialPrompt.map { p in trnscrb_ct2_transcribe(
                    handle, wav, sr, beam, nil, p.withCString { $0 }, &out) }
                ?? trnscrb_ct2_transcribe(
                    handle, wav, sr, beam, nil, nil, &out)
        }
        defer { trnscrb_ct2_result_free(&out) }
        guard rc == 0 else {
            throw TranscriberError.transcribeFailed(Self.lastError ?? "ctranslate2 transcribe failed")
        }
        var segments: [ASRSegment] = []
        let count = Int(out.num_segments)
        segments.reserveCapacity(count)
        for i in 0..<count {
            let seg = out.segments![i]
            segments.append(ASRSegment(
                start: Double(seg.start), end: Double(seg.end),
                text: seg.text.map { String(cString: $0) } ?? ""
            ))
        }
        let lang = out.language.map { String(cString: $0) }
        return ASRResult(segments: segments, language: lang)
    }

    public func unload() {
        if let handle {
            trnscrb_ct2_unload(handle)
        }
        handle = nil
        loadedPath = nil
    }

    deinit {
        unload()
    }

    var loadedModel: String? { loadedPath }

    static var lastError: String? {
        guard let msg = trnscrb_ct2_last_error() else { return nil }
        return String(cString: msg)
    }
}

/// Deterministic backend for pipeline tests and the dev loop.
public final class MockTranscriber: TranscriberBackend, @unchecked Sendable {
    public var loadedModel: String?
    public var device: String?
    public var segments: [ASRSegment]
    public var language: String?
    public var transcribeError: TranscriberError?

    public init(
        segments: [ASRSegment] = [],
        language: String? = nil,
        transcribeError: TranscriberError? = nil
    ) {
        self.segments = segments
        self.language = language
        self.transcribeError = transcribeError
    }

    public func load(modelPath: String, device: String) throws {
        loadedModel = modelPath
        self.device = device
    }

    public func transcribe(
        wavPath: String,
        sampleRate: Int,
        beamSize: Int,
        language: String?,
        initialPrompt: String?
    ) throws -> ASRResult {
        if let error = transcribeError {
            throw error
        }
        return ASRResult(segments: segments, language: self.language)
    }

    public func unload() {
        loadedModel = nil
    }
}

// MARK: - ONNX embeddings

/// ONNX Runtime embedding session through the C facade (`TrnscrbONNX`).
/// The package build ships the "not built" stub; the release build dlopen()s
/// libonnxruntime. Single-threaded use.
public final class ONNXEmbedder: @unchecked Sendable {
    public let outputDim: Int
    private let handle: OpaquePointer

    public init(
        modelPath: String,
        inputName: String? = nil,
        outputName: String? = nil,
        intraOpThreads: Int = 1
    ) throws {
        let threads = Int32(intraOpThreads)
        var h: OpaquePointer?
        modelPath.withCString { path in
            if let inputName {
                inputName.withCString { inName in
                    if let outputName {
                        outputName.withCString { outName in
                            h = trnscrb_orx_load(path, inName, outName, threads)
                        }
                    } else {
                        h = trnscrb_orx_load(path, inName, nil, threads)
                    }
                }
            } else if let outputName {
                outputName.withCString { outName in
                    h = trnscrb_orx_load(path, nil, outName, threads)
                }
            } else {
                h = trnscrb_orx_load(path, nil, nil, threads)
            }
        }
        guard let h else {
            throw TranscriberError.unavailable(Self.lastError ?? "onnxruntime load failed")
        }
        handle = h
        outputDim = Int(trnscrb_orx_output_dim(h))
    }

    /// Embed one token sequence. `seqLen` is the (padded) length of both
    /// arrays; `out` is `outputDim` floats.
    @discardableResult
    public func embed(inputIds: [Int64], attentionMask: [Int32]) throws -> [Float] {
        let seqLen = inputIds.count
        var out = [Float](repeating: 0, count: outputDim)
        let rc: Int32 = inputIds.withUnsafeBufferPointer { ids in
            attentionMask.withUnsafeBufferPointer { mask in
                out.withUnsafeMutableBufferPointer { o in
                    trnscrb_orx_embed(
                        handle, ids.baseAddress, mask.baseAddress, 1, Int32(seqLen), o.baseAddress)
                }
            }
        }
        guard rc == 0 else {
            throw TranscriberError.transcribeFailed(Self.lastError ?? "onnxruntime embed failed")
        }
        return out
    }

    deinit {
        trnscrb_orx_unload(handle)
    }

    static var lastError: String? {
        guard let msg = trnscrb_orx_last_error() else { return nil }
        return String(cString: msg)
    }
}