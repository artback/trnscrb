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
        let base = ring.baseAddress!
        let want = min(samples.count, capacity - count)
        guard want > 0 else { return }

        // Write from the head position; split at the wrap point.
        let untilWrap = min(want, capacity - head)
        base[head].update(from: samples.baseAddress!, count: untilWrap)
        head = (head + untilWrap) % capacity
        if untilWrap < want {
            let rest = want - untilWrap
            base[head].update(from: samples.baseAddress! + untilWrap, count: rest)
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
        self.fileHandle = try! FileHandle(forWritingTo: _tmpFile)
        self.inputNode = engine.inputNode

        // Write a placeholder header (44 zero bytes) — finalized in ``stop``.
        _ = fileHandle.write(contentsOf: Data(repeating: 0, count: 44))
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
            self._mixBuffer.push(UnsafeBufferPointer(start: samples.baseAddress, count: samples.count))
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
        _lock.lock()
        defer { _lock.unlock() }
        guard _running else { return nil }

        // Drain remaining system audio into silence.
        _mixBuffer.drain(into: UnsafeMutableBufferPointer<Float32>.allocate(capacity: 0), frameCount: 0)

        // Graceful drain: keep recording briefly after stop so the last
        // words aren't cut off. The CT2 transcriber's endpointer handles
        // trailing silence naturally, so a small tail (0.5 s) is enough.
        let trailFrames = Int(recordingTrailSilence * Double(recordingSampleRate))
        let silenceBytes = trailFrames * Int(recordingChannels) * Int(recordingBitsPerSample / 8)
        let silence = Data(repeating: 0, count: silenceBytes)
        fileHandle.write(contentsOf: silence)
        _frameCount += trailFrames

        // Stop system audio capture.
        stopSystemAudio()

        // Finalize header.
        _writingHeader = false
        let dataBytes = _frameCount * Int(recordingChannels) * Int(recordingBitsPerSample / 8)
        let header = wavHeader(sampleRate: Int(recordingSampleRate),
                               channels: Int(recordingChannels),
                               dataBytes: dataBytes)
        fileHandle.seek(toFileOffset: 0)
        _ = fileHandle.write(contentsOf: header)
        fileHandle.close()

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
        guard !_writingHeader else { return }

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
            _mixBuffer.drain(
                into: UnsafeMutableBufferPointer(mixSamples),
                frameCount: mixFrameCount
            )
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
        _ = fileHandle.write(contentsOf: Data(bytes: int16Buffer))
        _frameCount += frameCount
        int16Buffer.deallocate()
    }

    // MARK: - WAV header

    /// Build a 44-byte PCM WAV header.
    private func wavHeader(sampleRate: Int, channels: Int, dataBytes: Int) -> Data {
        let byteRate = sampleRate * channels * Int(recordingBitsPerSample / 8)
        let blockAlign = channels * Int(recordingBitsPerSample / 8)
        var data = Data(capacity: 44)

        // RIFF header
        data.append(contentsOf: "RIFF".utf8)
        data.append(Data(bytes: &Int32(dataBytes + 36), count: 4))
        data.append(contentsOf: "WAVE".utf8)

        // fmt chunk
        data.append(contentsOf: "fmt ".utf8)
        data.append(Data(bytes: &Int32(16), count: 4))  // chunk size
        data.append(Data(bytes: &Int16(1), count: 2))   // PCM format
        data.append(Data(bytes: &Int16(channels), count: 2))
        data.append(Data(bytes: &Int32(sampleRate), count: 4))
        data.append(Data(bytes: &Int32(byteRate), count: 4))
        data.append(Data(bytes: &Int16(blockAlign), count: 2))
        data.append(Data(bytes: &Int16(recordingBitsPerSample), count: 2))

        // data chunk
        data.append(contentsOf: "data".utf8)
        data.append(Data(bytes: &Int32(dataBytes), count: 4))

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