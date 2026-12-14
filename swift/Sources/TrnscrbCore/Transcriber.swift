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
    /// Whether the model is currently loaded.
    var isLoaded: Bool { get }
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

    /// Whether the CT2 model is currently loaded.
    public var isLoaded: Bool { handle != nil }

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
    public var isLoaded: Bool { loadedModel.map { !$0.isEmpty } ?? false }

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

// MARK: - ONNX

/// Element data of one ONNX tensor, row-major.
public enum OnnxTensorData: Sendable {
    case float32([Float])
    case int64([Int64])
    case int32([Int32])

    var count: Int {
        switch self {
        case .float32(let v): return v.count
        case .int64(let v): return v.count
        case .int32(let v): return v.count
        }
    }

    /// Return the float32 array if this tensor holds float data.
    func asFloat32() -> [Float]? {
        if case .float32(let v) = self { return v }
        return nil
    }
}

/// One named ONNX tensor. `shape` empty = rank-1 of `data.count`.
public struct OnnxTensor: Sendable {
    public let name: String
    public let data: OnnxTensorData
    public var shape: [Int]

    public init(name: String, data: OnnxTensorData, shape: [Int] = []) {
        self.name = name
        self.data = data
        self.shape = shape
    }
}

/// ONNX Runtime session through the C facade (`TrnscrbONNX`). Hosts any model
/// the app exports to ONNX — the sentence-transformers embedding (tokenized
/// `embed` path) and the diarization segmentation/embedding models (generic
/// `run` path). The C facade dlopen()s libonnxruntime at load time (set
/// TRNSCRB_ONNXRUNTIME_LIB when it is not on the default search path); when
/// the runtime is missing, init throws `.unavailable` and the caller
/// degrades. Single-threaded use.
public final class ONNXSession: @unchecked Sendable {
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

    /// Embed `batch` token sequences in one graph run.
    ///
    /// Indexing used to call `embed` per passage; the encoder handles a batch
    /// natively, so one run covers 16 passages instead of 16 runs.
    @discardableResult
    public func embedBatch(
        inputIds: [Int64], attentionMask: [Int32], batch: Int, seqLen: Int
    ) throws -> [Float] {
        guard batch > 0, seqLen > 0, inputIds.count == batch * seqLen,
              attentionMask.count == batch * seqLen else {
            throw TranscriberError.transcribeFailed("onnxruntime embed: bad batch shape")
        }
        var out = [Float](repeating: 0, count: batch * outputDim)
        let rc: Int32 = inputIds.withUnsafeBufferPointer { ids in
            attentionMask.withUnsafeBufferPointer { mask in
                out.withUnsafeMutableBufferPointer { o in
                    trnscrb_orx_embed(
                        handle, ids.baseAddress, mask.baseAddress,
                        Int32(batch), Int32(seqLen), o.baseAddress)
                }
            }
        }
        guard rc == 0 else {
            throw TranscriberError.transcribeFailed(Self.lastError ?? "onnxruntime embed failed")
        }
        return out
    }

    /// Run the graph with named inputs (the diarization path: waveform in,
    /// segmentation/embedding out). Empty `name` = the model's single input.
    public func run(inputs: [OnnxTensor]) throws -> [OnnxTensor] {
        let nOut = max(Int(trnscrb_orx_num_outputs(handle)), 1)
        var outputs = [trnscrb_orx_output](
            repeating: trnscrb_orx_output(
                name: nil, type: 0, shape: nil, num_dims: 0, data: nil, num_elems: 0),
            count: nOut)
        var nOutputs: Int32 = 0
        let rc: Int32 = Self.withCInputs(inputs) { cInputs in
            outputs.withUnsafeMutableBufferPointer { outBuf in
                trnscrb_orx_run(
                    handle, cInputs.baseAddress, Int32(inputs.count),
                    outBuf.baseAddress, &nOutputs)
            }
        }
        defer {
            outputs.withUnsafeMutableBufferPointer { buf in
                trnscrb_orx_outputs_free(buf.baseAddress, nOutputs)
            }
        }
        guard rc == 0 else {
            throw TranscriberError.transcribeFailed(Self.lastError ?? "onnxruntime run failed")
        }
        var results: [OnnxTensor] = []
        let n = Int(nOutputs)
        for i in 0..<min(n, outputs.count) {
            let o = outputs[i]
            let name = o.name.map { String(cString: $0) } ?? ""
            let dims = Int(o.num_dims)
            var shape = [Int](repeating: 0, count: dims)
            if let shapePtr = o.shape, dims > 0 {
                for d in 0..<dims {
                    shape[d] = Int(shapePtr[d])
                }
            }
            let elems = Int(o.num_elems)
            let data: OnnxTensorData
            switch Int(o.type) {
            case TRNSCRB_ORX_INT64:
                data = .int64(Self.copyElements(o.data, count: elems, to: Int64.self))
            case TRNSCRB_ORX_INT32:
                data = .int32(Self.copyElements(o.data, count: elems, to: Int32.self))
            default:
                data = .float32(Self.copyElements(o.data, count: elems, to: Float.self))
            }
            results.append(OnnxTensor(name: name, data: data, shape: shape))
        }
        return results
    }

    /// Copy `count` elements of `T` out of a C-owned buffer.
    private static func copyElements<T: ExpressibleByIntegerLiteral>(
        _ raw: UnsafeMutableRawPointer?, count: Int, to: T.Type
    ) -> [T] {
        var values = [T](repeating: 0, count: count)
        guard let raw, count > 0 else {
            return values
        }
        raw.withMemoryRebound(to: T.self, capacity: count) { p in
            for i in 0..<count {
                values[i] = p[i]
            }
        }
        return values
    }

    /// Build the C input array with owned storage for name/shape/data and
    /// call `body` with it; the storage lives for the whole call.
    private static func withCInputs<T>(
        _ inputs: [OnnxTensor],
        body: (UnsafeMutableBufferPointer<trnscrb_orx_tensor>) -> T
    ) -> T {
        var nameStorage: [[CChar]] = []
        var shapeStorage: [[Int64]] = []
        var dataStorage: [UnsafeMutableRawPointer?] = []
        for t in inputs {
            nameStorage.append(Array(t.name.utf8CString))
            var shape = t.shape
            if shape.isEmpty {
                shape = [t.data.count]
            }
            shapeStorage.append(shape.map { Int64($0) })
            let elems = t.data.count
            let byteSize: Int
            switch t.data {
            case .float32: byteSize = 4
            case .int64: byteSize = 8
            case .int32: byteSize = 4
            }
            let ptr: UnsafeMutableRawPointer? =
                elems > 0 ?
                    UnsafeMutableRawPointer.allocate(
                        byteCount: elems * byteSize, alignment: 8)
                    : nil
            switch t.data {
            case .float32(let f):
                if let ptr {
                    f.withUnsafeBytes { src in
                        ptr.copyMemory(from: src.baseAddress!, byteCount: src.count)
                    }
                }
            case .int64(let i):
                if let ptr {
                    i.withUnsafeBytes { src in
                        ptr.copyMemory(from: src.baseAddress!, byteCount: src.count)
                    }
                }
            case .int32(let i):
                if let ptr {
                    i.withUnsafeBytes { src in
                        ptr.copyMemory(from: src.baseAddress!, byteCount: src.count)
                    }
                }
            }
            dataStorage.append(ptr)
        }
        var c = [trnscrb_orx_tensor](
            repeating: trnscrb_orx_tensor(
                name: nil, type: 0, shape: nil, num_dims: 0, data: nil, num_elems: 0),
            count: inputs.count)
        for (i, t) in inputs.enumerated() {
            let type: Int32
            switch t.data {
            case .float32: type = Int32(TRNSCRB_ORX_FLOAT32)
            case .int64: type = Int32(TRNSCRB_ORX_INT64)
            case .int32: type = Int32(TRNSCRB_ORX_INT32)
            }
            let dataPtr = dataStorage[i].map { UnsafeRawPointer($0) }
            // The pointers below must outlive the C call `body` makes: they
            // point into the name/shape storages that live until after it.
            nameStorage[i].withUnsafeBufferPointer { namePtr in
                shapeStorage[i].withUnsafeBufferPointer { shapePtr in
                    c[i] = trnscrb_orx_tensor(
                        name: namePtr.baseAddress,
                        type: type,
                        shape: shapePtr.baseAddress,
                        num_dims: Int64(shapePtr.count),
                        data: dataPtr,
                        num_elems: Int64(t.data.count))
                }
            }
        }
        let result = c.withUnsafeMutableBufferPointer { cBuf in body(cBuf) }
        dataStorage.forEach { $0?.deallocate() }
        return result
    }

    deinit {
        trnscrb_orx_unload(handle)
    }

    public static var lastError: String? {
        guard let msg = trnscrb_orx_last_error() else { return nil }
        return String(cString: msg)
    }
}