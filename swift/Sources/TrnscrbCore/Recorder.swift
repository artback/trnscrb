#if os(macOS)
import Foundation
import AVFAudio

/// Audio sample rate for transcription — matches the CT2 backend.
public let recordingSampleRate: Double = 16_000

/// Fixed number of channels — mono for local ASR.
public let recordingChannels: UInt32 = 1

/// Bits per sample for WAV output.
public let recordingBitsPerSample: UInt32 = 16

/// Trailing silence appended to every recording (seconds).
/// Helps streaming ASR endpointers finalize the last words.
public let recordingTrailSilence: Double = 0.6

/// Lock-free ring buffer for mixing system audio into mic capture.
///
/// System audio arrives on the ScreenCaptureKit dispatch queue; the mic tap
/// fires on its own queue. The mixer holds a fixed-size ring so the tap
/// callback never blocks or allocates.
private final class AudioMixBuffer {
    private let ring: UnsafeMutableBufferPointer<Float32>
    private let capacity: Int
    private var head = 0  // write position
    private var tail = 0  // read position
    private var count = 0

    /// Create a buffer that holds up to `capacity` samples.
    init(capacity: Int) {
        self.capacity = capacity
        self.ring = UnsafeMutableBufferPointer<Float32>.allocate(capacity: capacity)
    }

    deinit { ring.deallocate() }

    /// Push samples onto the ring. Drops excess samples if full.
    func push(_ samples: UnsafeBufferPointer<Float32>) {
        guard let base = ring.baseAddress, let src = samples.baseAddress else { return }
        let want = min(samples.count, capacity - count)
        guard want > 0 else { return }

        // Write from the head position; split at the wrap point.
        let untilWrap = min(want, capacity - head)
        memcpy(base + head, src, untilWrap * MemoryLayout<Float32>.stride)
        head = (head + untilWrap) % capacity
        if untilWrap < want {
            let rest = want - untilWrap
            memcpy(base + head, src + untilWrap, rest * MemoryLayout<Float32>.stride)
            head = (head + rest) % capacity
        }
        count += want
    }

    /// Drain up to `frameCount` samples into `dst`.
    /// Returns how many samples were actually read.
    @discardableResult
    func drain(into dst: UnsafeMutableBufferPointer<Float32>, frameCount: Int) -> Int {
        let want = min(frameCount, count)
        guard want > 0 else { return 0 }
        var srcPos = tail
        var dstPos = 0
        for _ in 0..<want {
            dst[dstPos] = ring[srcPos]
            srcPos = (srcPos + 1) % capacity
            dstPos += 1
        }
        tail = srcPos
        count -= want
        return want
    }

    /// Available samples to drain.
    var available: Int { count }

    /// Discard any pending samples (e.g. on stop).
    func reset() {
        head = 0
        tail = 0
        count = 0
    }
}

/// Records microphone audio at 16 kHz mono, optionally mixes in system
/// audio from ScreenCaptureKit, writes 16-bit PCM WAV.
public final class Recorder: @unchecked Sendable {
    // MARK: - State

    /// Whether audio is currently being captured.
    public var isRecording: Bool { _running }

    /// Path to the temporary WAV file (valid while recording or after stop).
    public var outputPath: URL? { _tmpFile }

    /// Attribution timeline: (frame_offset, mic_energy) pairs.
    public var energyTimeline: [(frame: Int, energy: Float)] {
        _energyLock.lock()
        defer { _energyLock.unlock() }
        return _energyTimeline
    }

    // MARK: - Audio engine

    private let engine = AVAudioEngine()
    private let inputNode: AVAudioInputNode
    private let _tmpFile: URL
    private let fileHandle: FileHandle
    private var _running = false
    private var _frameCount: Int = 0
    private var _writingHeader: Bool = true
    private let _energyLock = NSLock()
    private var _energyTimeline: [(frame: Int, energy: Float)] = []
    private let _lock = NSLock()

    /// System audio mix buffer (1 s of samples ≈ 16 k).
    private let _mixBuffer = AudioMixBuffer(capacity: 32_000)
    private var _systemAudioCapture: SystemAudioCapture?

    /// Create a recorder targeting a temporary file in the given directory.
    ///
    /// On ``stop``, the temp file is finalized with a correct WAV header.
    /// Callers can later transcribe it with ``CT2Transcriber``.
    public init(tempDirectory: URL = URL(fileURLWithPath: "/tmp")) {
        let name = "trnscrb-\(UUID().uuidString).wav"
        self._tmpFile = tempDirectory.appendingPathComponent(name)
        // Create the file with a 44-byte placeholder header so the handle
        // can be opened for writing; the real header is written in ``stop``.
        FileManager.default.createFile(
            atPath: _tmpFile.path,
            contents: Data(repeating: 0, count: 44)
        )
        self.fileHandle = try! FileHandle(forWritingTo: _tmpFile)
        try! fileHandle.seek(toFileOffset: 44)
        self.inputNode = engine.inputNode
    }

    // MARK: - System audio

    /// Start system-audio capture and feed it into the recording stream.
    ///
    /// System audio is mixed in-sample with the mic capture. The
    /// ScreenCaptureKit capture requires the "Screen Recording" permission.
    /// On Linux this is a no-op.
    public func startSystemAudio() {
        #if os(macOS)
        guard !_running else { return }
        guard SystemAudioCapture.isSupported else { return }

        let capture = SystemAudioCapture(onChunk: { [weak self] samples in
            guard let self else { return }
            samples.withUnsafeBufferPointer { buf in
                self._mixBuffer.push(buf)
            }
        })
        do {
            try capture.start()
            _systemAudioCapture = capture
        } catch {
            TrnscrbLog.shared.warning("System audio capture failed: \(error)")
        }
        #else
        // Linux stub — no system audio capture.
        #endif
    }

    /// Stop system-audio capture.
    public func stopSystemAudio() {
        _systemAudioCapture?.stop()
        _systemAudioCapture = nil
    }

    // MARK: - Public API

    /// Start recording. Returns immediately; audio flows to the temp file.
    /// Throws when the input device is unavailable.
    public func start() throws {
        _lock.lock()
        defer { _lock.unlock() }
        guard !_running else { return }

        // Reset state
        _frameCount = 0
        _writingHeader = true
        _energyTimeline = []

        // Configure engine — 16 kHz mono float32.
        let format = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: Double(recordingSampleRate),
            channels: recordingChannels,
            interleaved: true
        )!

        // Install tap — called on a background thread.
        inputNode.installTap(onBus: 0, bufferSize: 1024, format: format) { [weak self] buffer, time in
            self?.onAudio(buffer: buffer)
        }

        // Prepare and start the engine.
        engine.prepare()
        try engine.start()
        _running = true
    }

    /// Stop recording and finalize the WAV file. Returns the path.
    ///
    /// The placeholder header is replaced with a correct one, and a tail of
    /// silence (``recordingTrailSilence``) is appended so streaming ASR
    /// finalizers don't cut mid-utterance.
    public func stop() -> URL? {
        // Stop the capture first (outside the lock) so the tap callback
        // can't fire on the file handle while we finalize below.
        inputNode.removeTap(onBus: 0)
        engine.stop()

        _lock.lock()
        defer { _lock.unlock() }
        guard _running else { return nil }

        // Stop system audio capture, then discard any pending samples so
        // they don't bleed into the next recording.
        stopSystemAudio()
        _mixBuffer.reset()

        // Graceful drain: keep recording briefly after stop so the last
        // words aren't cut off. The CT2 transcriber's endpointer handles
        // trailing silence naturally, so a small tail (0.5 s) is enough.
        let trailFrames = Int(recordingTrailSilence * Double(recordingSampleRate))
        let silenceBytes = trailFrames * Int(recordingChannels) * Int(recordingBitsPerSample / 8)
        let silence = Data(repeating: 0, count: silenceBytes)
        try? fileHandle.write(contentsOf: silence)
        _frameCount += trailFrames

        // Finalize header.
        _writingHeader = false
        let dataBytes = _frameCount * Int(recordingChannels) * Int(recordingBitsPerSample / 8)
        let header = wavHeader(sampleRate: Int(recordingSampleRate),
                               channels: Int(recordingChannels),
                               dataBytes: dataBytes)
        try? fileHandle.seek(toFileOffset: 0)
        try? fileHandle.write(contentsOf: header)
        try? fileHandle.close()

        _running = false
        return _tmpFile
    }

    /// Create a valid WAV copy of audio captured so far.
    public func snapshot() -> URL? {
        _lock.lock()
        defer { _lock.unlock() }
        guard !_writingHeader, _frameCount > 0 else { return nil }

        let snap = _tmpFile.deletingPathExtension()
            .appendingPathExtension("snap.wav")
        let dataBytes = _frameCount * Int(recordingChannels) * Int(recordingBitsPerSample / 8)
        let header = wavHeader(sampleRate: Int(recordingSampleRate),
                               channels: Int(recordingChannels),
                               dataBytes: dataBytes)

        // Read the data portion and prepend a correct header.
        let tmpData = try? Data(contentsOf: _tmpFile)
        if let data = tmpData, data.count >= 44 {
            let audioData = data.subdata(in: 44..<data.count)
            let final = header + audioData
            try? final.write(to: snap)
            return snap
        }
        return nil
    }

    // MARK: - Audio callback

    private func onAudio(buffer: AVAudioPCMBuffer) {
        guard _running else { return }

        let floatChannelData = buffer.floatChannelData!
        let channelData = floatChannelData[0]
        let frameCount = Int(buffer.frameLength)

        // Compute energy (mean-square) for attribution.
        var energy: Float = 0
        for i in 0..<frameCount {
            let sample = abs(channelData[i])
            energy += sample * sample
        }
        energy /= Float(frameCount)

        // Track energy timeline (every block).
        _energyLock.lock()
        _energyTimeline.append((frame: _frameCount, energy: energy))
        _energyLock.unlock()

        // Drain any pending system audio samples.
        let mixFrameCount = min(frameCount, _mixBuffer.available)
        var mixSamples: [Float32] = []
        if mixFrameCount > 0 {
            mixSamples = [Float32](repeating: 0, count: mixFrameCount)
            mixSamples.withUnsafeMutableBufferPointer { buf in
                _mixBuffer.drain(into: buf, frameCount: mixFrameCount)
            }
        }

        // Mix system audio with mic, convert to int16, write.
        let int16Buffer = UnsafeMutableBufferPointer<Int16>.allocate(capacity: frameCount)
        for i in 0..<frameCount {
            let micSample = channelData[i]
            let sysSample = mixFrameCount > 0 ? mixSamples[i] : 0
            // Mix: average the two sources (0.5 each to prevent clipping).
            let mixed = (micSample + sysSample) * 0.5
            let clamped = max(-1.0, min(1.0, mixed))
            int16Buffer[i] = Int16(clamped * 32767)
        }

        _lock.lock()
        defer { _lock.unlock() }
        try? fileHandle.write(contentsOf: Data(bytes: int16Buffer.baseAddress!, count: int16Buffer.count * 2))
        _frameCount += frameCount
        int16Buffer.deallocate()
    }

    // MARK: - WAV header

    /// Build a 44-byte PCM WAV header.
    private func wavHeader(sampleRate: Int, channels: Int, dataBytes: Int) -> Data {
        let byteRate = sampleRate * channels * Int(recordingBitsPerSample / 8)
        let blockAlign = channels * Int(recordingBitsPerSample / 8)
        var data = Data(capacity: 44)

        func appendU32(_ value: Int32) {
            var v = value
            data.append(Data(bytes: &v, count: 4))
        }
        func appendU16(_ value: Int16) {
            var v = value
            data.append(Data(bytes: &v, count: 2))
        }

        // RIFF header
        data.append(contentsOf: "RIFF".utf8)
        appendU32(Int32(dataBytes + 36))
        data.append(contentsOf: "WAVE".utf8)

        // fmt chunk
        data.append(contentsOf: "fmt ".utf8)
        appendU32(16)                          // chunk size
        appendU16(1)                          // PCM format
        appendU16(Int16(channels))
        appendU32(Int32(sampleRate))
        appendU32(Int32(byteRate))
        appendU16(Int16(blockAlign))
        appendU16(Int16(recordingBitsPerSample))

        // data chunk
        data.append(contentsOf: "data".utf8)
        appendU32(Int32(dataBytes))

        return data
    }
}

/// Error type for recorder operations.
public enum RecorderError: Error, CustomStringConvertible {
    case noInputDevice
    case audioEngineFailure(String)
    case fileWriteError(String)

    public var description: String {
        switch self {
        case .noInputDevice: "No audio input device available"
        case .audioEngineFailure(let msg): "Audio engine failure: \(msg)"
        case .fileWriteError(let msg): "File write error: \(msg)"
        }
    }
}
#else
/// Linux stub — audio capture is macOS-only.
import Foundation
public final class Recorder: @unchecked Sendable {
    public var isRecording: Bool { false }
    public var outputPath: URL? { nil }
    public var energyTimeline: [(frame: Int, energy: Float)] { [] }

    public init(tempDirectory: URL = URL(fileURLWithPath: "/tmp")) {}
    public func start() throws { throw RecorderError.audioEngineFailure("Recorder not available on Linux") }
    public func stop() -> URL? { nil }
    public func snapshot() -> URL? { nil }
    public func startSystemAudio() {}
    public func stopSystemAudio() {}
}

public enum RecorderError: Error, CustomStringConvertible {
    case audioEngineFailure(String)
    public var description: String { "Audio recording not available" }
}
#endif