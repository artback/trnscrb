#if os(macOS)
import Foundation
import AVFAudio
import CoreFoundation

/// Native system-audio capture via ScreenCaptureKit (macOS 13+).
///
/// Captures everything the Mac plays (the other meeting participants)
/// directly through ScreenCaptureKit — no virtual audio driver needed.
/// Requires the Screen Recording permission (macOS 15+ surfaces it as
/// "System Audio Recording Only").
///
/// Chunks are delivered as 16 kHz mono float32 via ``onChunk``, matching
/// the Recorder's capture format.

import ScreenCaptureKit

/// Chunk callback — called on the SCK dispatch queue.
public typealias SystemAudioChunk = ([Float]) -> Void

/// Streams macOS system audio as 16 kHz mono float32 chunks.
public final class SystemAudioCapture: @unchecked Sendable {
    private let _onChunk: SystemAudioChunk
    private var _stream: SCStream?
    private var _output: SCKAudioOutput?
    private var _delegate: SCKStreamDelegate?
    private var _queue: DispatchQueue?
    private var _started = false

    public init(onChunk: @escaping SystemAudioChunk) {
        self._onChunk = onChunk
    }

    // MARK: - Availability

    /// True on macOS 13+ with ScreenCaptureKit importable.
    public static var isSupported: Bool {
        ProcessInfo.processInfo.isOperatingSystemAtLeast(.init(majorVersion: 13, minorVersion: 0, patchVersion: 0))
    }

    /// True if the Screen Recording permission is already granted.
    public static var hasPermission: Bool {
        CGPreflightScreenCaptureAccess()
    }

    /// Prompt for Screen Recording permission; True if granted.
    public static func requestPermission() -> Bool {
        CGRequestScreenCaptureAccess()
    }

    // MARK: - Lifecycle

    /// Begin capture. Throws if unsupported, unauthorized, or SCK errors.
    public func start() throws {
        guard SystemAudioCapture.isSupported else {
            throw SystemAudioError.unsupported("ScreenCaptureKit requires macOS 13+")
        }

        guard SystemAudioCapture.hasPermission else {
            // macOS may show a prompt on first request.
            _ = SystemAudioCapture.requestPermission()
            throw SystemAudioError.noPermission(
                "Screen Recording permission required — grant in System Settings → Privacy & Security"
            )
        }

        // Get primary display.
        let display = try fetchPrimaryDisplay()
        let contentFilter = SCContentFilter(display: display, excludingWindows: [])

        // Configure stream.
        let cfg = SCStreamConfiguration()
        cfg.capturesAudio = true
        cfg.excludesCurrentProcessAudio = true
        cfg.sampleRate = 16_000
        cfg.channelCount = 1
        // SCK streams always include video; keep it cheap.
        cfg.width = 2
        cfg.height = 2
        cfg.minimumFrameInterval = CMTimeMake(value: 1, timescale: 1)
        cfg.showsCursor = false

        _delegate = SCKStreamDelegate(handler: _onStreamStopped)
        _stream = SCStream(filter: contentFilter, configuration: cfg, delegate: _delegate!)

        let audioOutput = SCKAudioOutput(handler: _handleSampleBuffer)
        _output = audioOutput

        let dispatchQueue = DispatchQueue(label: "trnscrb.system-audio")
        _queue = dispatchQueue

        guard let stream = _stream else {
            throw SystemAudioError.captureFailure("Could not create stream")
        }
        // addStreamOutput is async on the modern SCK API; start() is
        // synchronous, so bridge with a semaphore like fetchPrimaryDisplay.
        let attachSema = DispatchSemaphore(value: 0)
        var attachResult: Result<Void, Error>!
        Task {
            do {
                try await stream.addStreamOutput(
                    audioOutput,
                    type: .audio,
                    sampleHandlerQueue: dispatchQueue
                )
                attachResult = .success(())
            } catch {
                attachResult = .failure(error)
            }
            attachSema.signal()
        }
        guard attachSema.wait(timeout: .now() + 10) == .success else {
            discardStreamState()
            throw SystemAudioError.captureFailure("Attaching audio output timed out")
        }
        do {
            try attachResult.get()
        } catch {
            discardStreamState()
            throw SystemAudioError.captureFailure("Could not attach audio output: \(error)")
        }

        // Start capture.
        let sema = DispatchSemaphore(value: 0)
        var captureError: Error?
        stream.startCapture { error in
            captureError = error
            sema.signal()
        }

        let timeout = sema.wait(timeout: .now() + 10)
        if timeout == .success {
            if let error = captureError {
                discardStreamState()
                throw SystemAudioError.captureFailure("Capture failed: \(error)")
            }
            _started = true
        } else {
            discardStreamState()
            throw SystemAudioError.captureFailure("ScreenCaptureKit capture start timed out")
        }
    }

    /// Drop SCK references after a failed start. A half-configured stream
    /// left alive keeps SCK's internal machinery running, and its teardown
    /// can throw ObjC exceptions on SCK-owned threads.
    private func discardStreamState() {
        _output = nil
        _delegate = nil
        _queue = nil
        _stream = nil
    }

    /// Stop capture.
    public func stop() {
        guard _started, let stream = _stream else { return }

        _started = false
        let sema = DispatchSemaphore(value: 0)
        stream.stopCapture { _ in sema.signal() }
        _ = sema.wait(timeout: .now() + 5)
        _output = nil
        _delegate = nil
        _queue = nil
    }

    /// Whether capture is active.
    public var isRunning: Bool { _started }

    // MARK: - SCK handlers

    private func _onStreamStopped(error: Error?) {
        guard _started else { return }
        if let error {
            TrnscrbLog.shared.warning("System audio stream stopped unexpectedly: \(error)")
        }
        _started = false
    }

    private func _handleSampleBuffer(sampleBuffer: CMSampleBuffer) {
        guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { return }

        let length = CMBlockBufferGetDataLength(blockBuffer)
        guard length >= 4 else { return }

        // SCK delivers 32-bit float. Copy out of the block buffer into a
        // local float array (CMBlockBufferCopyDataBytes needs a destination
        // the caller owns; there is no zero-copy access API).
        let sampleCount = Int(length) / MemoryLayout<Float32>.stride
        var audioData = [Float32](repeating: 0, count: sampleCount)
        let status = audioData.withUnsafeMutableBufferPointer { buf in
            CMBlockBufferCopyDataBytes(blockBuffer, atOffset: 0, dataLength: Int(length), destination: buf.baseAddress!)
        }
        guard status == 0 else { return }

        // Read format and mix channels.
        do {
            let (rate, channels, _) = try bufferFormat(sampleBuffer)
            if channels > 1 && audioData.count % channels == 0 {
                audioData = mixChannels(audioData, channelCount: channels)
            }
            // Resample if needed.
            if rate != 16_000, rate > 0 {
                audioData = resample(input: audioData, from: rate, to: 16_000)
            }
        } catch {
            TrnscrbLog.shared.debug("Could not read sample buffer format: \(error)")
        }

        _onChunk(audioData)
    }

    private func bufferFormat(_ sampleBuffer: CMSampleBuffer) throws -> (sampleRate: Int, channels: Int, interleaved: Bool) {
        guard let desc = CMSampleBufferGetFormatDescription(sampleBuffer) else {
            return (16_000, 1, true)
        }
        guard let asbd = CMAudioFormatDescriptionGetStreamBasicDescription(desc) else {
            return (16_000, 1, true)
        }
        let rate = Int(asbd.pointee.mSampleRate)
        let channels = Int(asbd.pointee.mChannelsPerFrame)
        let nonInterleaved = (asbd.pointee.mFormatFlags & kAudioFormatFlagIsNonInterleaved) != 0
        let interleaved = !nonInterleaved
        guard rate > 0 && channels > 0 else {
            return (16_000, 1, true)
        }
        return (rate, channels, interleaved)
    }

    private func mixChannels(_ samples: [Float], channelCount: Int) -> [Float] {
        let frames = samples.count / channelCount
        var mixed: [Float] = []
        mixed.reserveCapacity(frames)
        for i in 0..<frames {
            var sum: Float = 0
            for c in 0..<channelCount {
                sum += samples[i * channelCount + c]
            }
            mixed.append(sum / Float(channelCount))
        }
        return mixed
    }

    private func resample(input: [Float], from sourceRate: Int, to targetRate: Int) -> [Float] {
        // Simple linear interpolation resampling.
        guard sourceRate != targetRate && sourceRate > 0 else { return input }
        let ratio = Double(targetRate) / Double(sourceRate)
        let outputLength = Int(Double(input.count) * ratio)
        guard outputLength > 0 else { return input }

        var output: [Float] = []
        output.reserveCapacity(outputLength)

        for i in 0..<outputLength {
            let srcPos = Double(i) / ratio
            let idx = Int(srcPos)
            let frac = srcPos - Double(idx)

            if idx + 1 < input.count {
                let v0 = input[idx]
                let v1 = input[idx + 1]
                output.append(v0 + (v1 - v0) * Float(frac))
            } else if idx < input.count {
                output.append(input[idx])
            }
        }

        return output
    }

    private func fetchPrimaryDisplay() throws -> SCDisplay {
        // SCShareableContent.current is the (only) modern API on the macOS
        // 27 SDK; the completion-handler variants were removed there. It is
        // async, so bridge it with a semaphore — the capture start already
        // blocks the caller.
        let sema = DispatchSemaphore(value: 0)
        var result: Result<SCDisplay, Error>!

        Task {
            do {
                let content = try await SCShareableContent.current
                guard let primary = content.displays.first else {
                    throw SystemAudioError.captureFailure(
                        "No display available for system audio capture"
                    )
                }
                result = .success(primary)
            } catch {
                result = .failure(error)
            }
            sema.signal()
        }

        let timeout = sema.wait(timeout: .now() + 10)
        guard timeout == .success else {
            throw SystemAudioError.captureFailure("Querying shareable content timed out")
        }
        return try result.get()
    }
}

// MARK: - SCK protocol conformances

/// SCStreamOutput conformer that forwards audio sample buffers.
private final class SCKAudioOutput: NSObject, SCStreamOutput {
    private let handler: (CMSampleBuffer) -> Void

    init(handler: @escaping (CMSampleBuffer) -> Void) {
        self.handler = handler
        super.init()
    }

    func stream(_ stream: SCStream, didOutputSampleBuffer sampleBuffer: CMSampleBuffer, of type: SCStreamOutputType) {
        guard type == .audio else { return }
        handler(sampleBuffer)
    }
}

/// SCStreamDelegate conformer that reports unexpected stream stops.
private final class SCKStreamDelegate: NSObject, SCStreamDelegate {
    private let handler: (Error?) -> Void

    init(handler: @escaping (Error?) -> Void) {
        self.handler = handler
        super.init()
    }

    func stream(_ stream: SCStream, didStopWithError error: Error) {
        handler(error)
    }
}

// MARK: - Error

public enum SystemAudioError: Error, CustomStringConvertible {
    case unsupported(String)
    case noPermission(String)
    case captureFailure(String)

    public var description: String {
        switch self {
        case .unsupported(let msg): msg
        case .noPermission(let msg): msg
        case .captureFailure(let msg): msg
        }
    }
}
#else
/// Linux stub — ScreenCaptureKit is macOS-only.
public final class SystemAudioCapture: @unchecked Sendable {
    public static var isSupported: Bool { false }
    public static var hasPermission: Bool { false }
    public static func requestPermission() -> Bool { false }

    public init(onChunk: @escaping ([Float]) -> Void) {}
    public func start() throws { throw SystemAudioError.unsupported("ScreenCaptureKit requires macOS 13+") }
    public func stop() {}
    public var isRunning: Bool { false }
}

public enum SystemAudioError: Error, CustomStringConvertible {
    case unsupported(String)
    case captureFailure(String)
    public var description: String {
        switch self {
        case .unsupported(let msg): msg
        case .captureFailure(let msg): msg
        }
    }
}
#endif