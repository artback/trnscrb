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
    private let _tmpFile: URL
    private let fileHandle: FileHandle
    private var _running = false
    private var _frameCount: Int = 0
    private var _writingHeader: Bool = false
    private let _energyLock = NSLock()
    private var _energyTimeline: [(frame: Int, energy: Float)] = []
    private let _lock = NSLock()

    /// System audio mix buffer (1 s of samples ≈ 16 k).
    private let _mixBuffer = AudioMixBuffer(capacity: 32_000)
    private var _systemAudioCapture: SystemAudioCapture?

    /// Native-hardware-format → recording-format resampler. AVAudioEngine
    /// does no input resampling: a fixed-rate tap throws an uncatchable
    /// ObjC exception ("Failed to create tap due to format mismatch") when
    /// the hardware IO rate differs from 16 kHz, so the tap installs in
    /// the native format and this filter resamples + downmixes in the
    /// IO-thread callback. Only touched from that one thread.
    private var resampler: AudioResampler?

    /// Create a recorder targeting a temporary file in the given directory.
    ///
    /// On ``stop``, the temp file is finalized with a correct WAV header.
    /// Callers can later transcribe it with ``CT2Transcriber``.
    ///
    /// The default directory is ``NSTemporaryDirectory`` — the same place
    /// ``TrnscrbApp`` scans for orphaned recordings on startup, and the
    /// Swift equivalent of Python's ``tempfile.gettempdir()``.
    public init(tempDirectory: URL = URL(fileURLWithPath: NSTemporaryDirectory())) {
        let name = "trnscrb-\(UUID().uuidString).wav"
        self._tmpFile = tempDirectory.appendingPathComponent(name)

        // Create the file with a 44-byte placeholder header; audio is
        // appended after it and the header is finalized in ``stop``.
        // (FileHandle(forWritingTo:) needs the file to exist first.)
        try! Data(repeating: 0, count: 44).write(to: _tmpFile)
        self.fileHandle = try! FileHandle(forWritingTo: _tmpFile)
        try! fileHandle.seek(toFileOffset: 44)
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
            samples.withUnsafeBufferPointer { ptr in
                self._mixBuffer.push(ptr)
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
        _energyTimeline = []
        resampler = nil

        // Configure engine — record 16 kHz mono float32.
        // Install the tap in the input's native format (nil): a fixed-rate
        // tap throws an uncatchable ObjC exception when the hardware IO
        // rate differs from the requested rate, so the tap takes the
        // native format and onAudio resamples to the recording format.
        engine.inputNode.installTap(onBus: 0, bufferSize: 1024, format: nil) { [weak self] buffer, time in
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
        engine.inputNode.removeTap(onBus: 0)
        try? engine.stop()
        stopSystemAudio()

        _lock.lock()
        defer { _lock.unlock() }
        guard _running else { return nil }

        // Discard any pending system audio so it doesn't bleed into the
        // next recording.
        _mixBuffer.reset()

        // Graceful drain: append a silence tail so the last words aren't
        // cut off. The CT2 transcriber's endpointer handles trailing
        // silence naturally, so a short tail is enough.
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
        snapshotSince(sampleOffset: 0)?.url
    }

    /// WAV copy of the audio captured after `sampleOffset` frames.
    ///
    /// The live-dictation preview re-transcribes only the new tail each
    /// tick, so the per-tick work stays constant instead of growing with
    /// the recording. Returns the snapshot path and the frame count it
    /// reaches, to pass back as the next offset.
    public func snapshotSince(sampleOffset: Int) -> (url: URL, endSample: Int)? {
        _lock.lock()
        defer { _lock.unlock() }
        guard !_writingHeader, _frameCount > sampleOffset else { return nil }

        let bytesPerFrame = Int(recordingChannels) * Int(recordingBitsPerSample / 8)
        let startByte = 44 + sampleOffset * bytesPerFrame
        let tmpData = try? Data(contentsOf: _tmpFile)
        guard let data = tmpData, data.count > startByte else { return nil }

        let audioData = data.subdata(in: startByte..<data.count)
        let header = wavHeader(sampleRate: Int(recordingSampleRate),
                               channels: Int(recordingChannels),
                               dataBytes: audioData.count)
        let snap = _tmpFile.deletingPathExtension()
            .appendingPathExtension("snap-\(UUID().uuidString.prefix(8)).wav")
        try? (header + audioData).write(to: snap)
        return (snap, _frameCount)
    }

    // MARK: - Audio callback

    /// Pulls mono float32 samples (native input rate) out of a tap buffer:
/// float32/int16/int32 taps, multi-channel averaged.
    private func nativeMonoSamples(_ buffer: AVAudioPCMBuffer) -> [Float32]? {
        let frames = Int(buffer.frameLength)
        guard frames > 0 else { return nil }
        let channels = Int(buffer.format.channelCount)
        guard channels > 0 else { return nil }

        var out = [Float32](repeating: 0, count: frames)
        switch buffer.format.commonFormat {
        case .pcmFormatFloat32:
            guard let ch = buffer.floatChannelData else { return nil }
            for c in 0..<channels {
                let d = ch[c]
                for i in 0..<frames { out[i] += d[i] }
            }
        case .pcmFormatInt16:
            guard let ch = buffer.int16ChannelData else { return nil }
            for c in 0..<channels {
                let d = ch[c]
                for i in 0..<frames { out[i] += Float(d[i]) / 32768.0 }
            }
        case .pcmFormatInt32:
            guard let ch = buffer.int32ChannelData else { return nil }
            for c in 0..<channels {
                let d = ch[c]
                for i in 0..<frames { out[i] += Float(d[i]) / 2147483648.0 }
            }
        default:
            TrnscrbLog.shared.warning("Unsupported mic tap format \(buffer.format) — dropping audio")
            return nil
        }
        if channels > 1 {
            let norm = 1.0 / Float(channels)
            for i in 0..<frames { out[i] *= norm }
        }
        return out
    }

    /// Every captured buffer, native format — the streaming speech
    /// recogniser consumes it in parallel with the recording.
    public var audioTap: ((AVAudioPCMBuffer) -> Void)?

    private func onAudio(buffer: AVAudioPCMBuffer) {
        guard !_writingHeader else { return }
        audioTap?(buffer)

        guard let native = nativeMonoSamples(buffer) else { return }
        if resampler == nil {
            guard buffer.format.sampleRate > 0 else { return }
            resampler = AudioResampler(srcRate: buffer.format.sampleRate, dstRate: recordingSampleRate)
        }
        guard let channelData = resampler?.process(native), !channelData.isEmpty else { return }
        let frameCount = channelData.count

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
                _ = _mixBuffer.drain(into: buf, frameCount: mixFrameCount)
            }
        }

        // Mix system audio with mic, convert to int16, write.
        let int16Buffer = UnsafeMutableBufferPointer<Int16>.allocate(capacity: frameCount)
        for i in 0..<frameCount {
            let micSample = channelData[i]
            let sysSample = i < mixFrameCount ? mixSamples[i] : 0
            // Mix: average the two sources (0.5 each to prevent clipping).
            let mixed = (micSample + sysSample) * 0.5
            let clamped = max(-1.0, min(1.0, mixed))
            int16Buffer[i] = Int16(clamped * 32767)
        }

        _lock.lock()
        defer { _lock.unlock() }
        _ = try? fileHandle.write(contentsOf: Data(buffer: int16Buffer))
        _frameCount += frameCount
        int16Buffer.deallocate()
    }

    // MARK: - WAV header

    /// Build a 44-byte PCM WAV header.
    private func wavHeader(sampleRate: Int, channels: Int, dataBytes: Int) -> Data {
        let byteRate = sampleRate * channels * Int(recordingBitsPerSample / 8)
        let blockAlign = channels * Int(recordingBitsPerSample / 8)
        var riffSize = Int32(dataBytes + 36)
        var fmtSize = Int32(16)
        var pcmFormat = Int16(1)
        var ch = Int16(channels)
        var rate = Int32(sampleRate)
        var byteRateV = Int32(byteRate)
        var blockAlignV = Int16(blockAlign)
        var bits = Int16(recordingBitsPerSample)
        var dataSize = Int32(dataBytes)

        var data = Data(capacity: 44)
        data.append(contentsOf: "RIFF".utf8)
        data.append(Data(bytes: &riffSize, count: 4))
        data.append(contentsOf: "WAVE".utf8)
        data.append(contentsOf: "fmt ".utf8)
        data.append(Data(bytes: &fmtSize, count: 4))
        data.append(Data(bytes: &pcmFormat, count: 2))
        data.append(Data(bytes: &ch, count: 2))
        data.append(Data(bytes: &rate, count: 4))
        data.append(Data(bytes: &byteRateV, count: 4))
        data.append(Data(bytes: &blockAlignV, count: 2))
        data.append(Data(bytes: &bits, count: 2))
        data.append(contentsOf: "data".utf8)
        data.append(Data(bytes: &dataSize, count: 4))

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
/// Linux capture: `parec` (PipeWire) with `arecord` (ALSA) as a fallback.
///
/// The macOS recorder taps AVAudioEngine; Linux has no equivalent in
/// Foundation, so the same contract is met by piping raw 16 kHz mono PCM from
/// the system recorder into a WAV file while the reader thread tracks energy
/// for the watcher and attribution.
import Foundation

public final class Recorder: @unchecked Sendable {
    public private(set) var isRecording = false
    public var outputPath: URL? { _tmpFile }
    public var energyTimeline: [(frame: Int, energy: Float)] {
        _lock.lock(); defer { _lock.unlock() }
        return _timeline
    }

    /// Raw buffers, for callers that want them (no AVFoundation type here).
    public var audioTap: ((Data) -> Void)?

    private let _tmpFile: URL
    private var _handle: FileHandle?
    private var _process: Process?
    private var _reader: Thread?
    private var _frameCount = 0
    private var _timeline: [(frame: Int, energy: Float)] = []
    private var _bytesWritten = 0
    private let _lock = NSLock()

    public init(tempDirectory: URL = URL(fileURLWithPath: NSTemporaryDirectory())) {
        _tmpFile = tempDirectory
            .appendingPathComponent("trnscrb-\(UUID().uuidString).wav")
    }

    public func start() throws {
        guard !isRecording else { return }

        // Placeholder header; rewritten with real sizes on stop.
        let header = wavHeader(sampleRate: 16_000, channels: 1, data_size: 0)
        FileManager.default.createFile(atPath: _tmpFile.path, contents: header)
        guard let handle = FileHandle(forWritingAtPath: _tmpFile.path) else {
            throw RecorderError.audioEngineFailure("cannot open \(_tmpFile.path)")
        }
        handle.seekToEndOfFile()
        _handle = handle

        guard let (process, pipe) = Self.launchCapture() else {
            throw RecorderError.audioEngineFailure(
                "no capture backend: install pipewire (parec) or alsa-utils (arecord)")
        }
        _process = process
        isRecording = true

        let reader = Thread { [weak self] in
            guard let self else { return }
            let input = pipe.fileHandleForReading
            while true {
                let chunk = input.availableData
                if chunk.isEmpty { break }
                self.consume(chunk)
            }
        }
        reader.name = "trnscrb-capture"
        reader.start()
        _reader = reader
    }

    private func consume(_ chunk: Data) {
        guard !chunk.isEmpty else { return }
        _lock.lock()
        _handle?.write(chunk)
        _bytesWritten += chunk.count
        let frames = chunk.count / 2
        var sum = 0.0
        chunk.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            let values = raw.bindMemory(to: Int16.self)
            for i in 0..<frames {
                let sample = Double(values[i]) / 32768.0
                sum += sample * sample
            }
        }
        let energy = Float(frames > 0 ? sum / Double(frames) : 0)
        _timeline.append((frame: _frameCount, energy: energy))
        _frameCount += frames
        _lock.unlock()
        audioTap?(chunk)
    }

    public func stop() -> URL? {
        guard isRecording else { return nil }
        isRecording = false
        _process?.terminate()
        _process?.waitUntilExit()
        _process = nil
        _reader = nil

        _lock.lock()
        _handle?.closeFile()
        _handle = nil
        let bytes = _bytesWritten
        _lock.unlock()

        // Rewrite the header with the true payload size.
        let header = wavHeader(sampleRate: 16_000, channels: 1, data_size: bytes)
        if let handle = FileHandle(forUpdatingAtPath: _tmpFile.path) {
            handle.seek(toFileOffset: 0)
            handle.write(header)
            handle.closeFile()
        }
        return _tmpFile
    }

    public func snapshot() -> URL? { snapshotSince(sampleOffset: 0)?.url }

    public func snapshotSince(sampleOffset: Int) -> (url: URL, endSample: Int)? {
        _lock.lock()
        let frames = _frameCount
        _lock.unlock()
        guard frames > sampleOffset else { return nil }

        guard let data = try? Data(contentsOf: _tmpFile) else { return nil }
        let startByte = 44 + sampleOffset * 2
        guard data.count > startByte else { return nil }
        let payload = data.subdata(in: startByte..<data.count)
        let header = wavHeader(sampleRate: 16_000, channels: 1, data_size: payload.count)
        let snap = _tmpFile.deletingPathExtension()
            .appendingPathExtension("snap-\(UUID().uuidString.prefix(8)).wav")
        try? (header + payload).write(to: snap)
        return (snap, frames)
    }

    public func startSystemAudio() {}
    public func stopSystemAudio() {}

    /// PipeWire first (per-application audio, monitor sources), ALSA second.
    private static func launchCapture() -> (Process, Pipe)? {
        let attempts: [(String, [String])] = [
            ("/usr/bin/parec", ["--format=s16le", "--rate=16000", "--channels=1",
                                "--latency-msec=100"]),
            ("/usr/bin/pw-record", ["--format=s16", "--rate=16000", "--channels=1",
                                    "--raw"]),
            ("/usr/bin/arecord", ["-q", "-f", "S16_LE", "-r", "16000", "-c", "1",
                                  "-t", "raw"]),
        ]
        for (path, args) in attempts {
            guard FileManager.default.isExecutableFile(atPath: path) else { continue }
            let process = Process()
            process.executableURL = URL(fileURLWithPath: path)
            process.arguments = args
            let pipe = Pipe()
            process.standardOutput = pipe
            process.standardError = FileHandle.nullDevice
            do {
                try process.run()
                return (process, pipe)
            } catch {
                continue
            }
        }
        return nil
    }
}

public enum RecorderError: Error, CustomStringConvertible {
    case audioEngineFailure(String)
    public var description: String {
        switch self {
        case .audioEngineFailure(let message): return message
        }
    }
}
#endif