import Foundation

/// Port of trnscrb/backlog.py — retry transcription for preserved audio.
///
/// When transcription fails the WAV is kept instead of discarded, and an
/// interrupted session leaves its audio behind too. This module finds
/// preserved audio with no transcript and transcribes it.

// MARK: - WAV header constants

/// Fixed capture rate for local transcription backends.
public let SAMPLE_RATE = 16_000
/// Audio format: PCM (16-bit).
public let BITS_PER_SAMPLE = 16
/// Bytes per sample per channel: 16 bits = 2 bytes.
private let BYTES_PER_SAMPLE = BITS_PER_SAMPLE / 8

/// Build a 44-byte PCM WAV header.
/// Mirrors Python's recorder._wav_header:
///   struct.pack("<4sI4s4sIHHIIHH4sI", ...)
public func wavHeader(sampleRate: Int, channels: Int, data_size: Int) -> Data {
    let byteRate = sampleRate * channels * BITS_PER_SAMPLE / 8
    let blockAlign = channels * BITS_PER_SAMPLE / 8
    let riffSize = 36 + data_size

    // Build the header using Data (little-endian)
    var header = Data()

    // "RIFF" (4 bytes)
    header.append(contentsOf: Data([0x52, 0x49, 0x46, 0x46]))  // "RIFF"

    // RIFF size (4 bytes, little-endian)
    header.append(contentsOf: riffSize.toLittleEndianBytes(4))

    // "WAVE" (4 bytes)
    header.append(contentsOf: Data([0x57, 0x41, 0x56, 0x45]))  // "WAVE"

    // "fmt " chunk (4 bytes)
    header.append(contentsOf: Data([0x66, 0x6d, 0x74, 0x20]))  // "fmt "

    // fmt chunk size: 16 (4 bytes)
    header.append(contentsOf: Data(16.toLittleEndianBytes(4)))

    // Audio format: PCM = 1 (2 bytes)
    header.append(contentsOf: Data(1.toLittleEndianBytes(2)))

    // Channels (2 bytes)
    header.append(contentsOf: Data(channels.toLittleEndianBytes(2)))

    // Sample rate (4 bytes)
    header.append(contentsOf: Data(sampleRate.toLittleEndianBytes(4)))

    // Byte rate (4 bytes)
    header.append(contentsOf: Data(byteRate.toLittleEndianBytes(4)))

    // Block align (2 bytes)
    header.append(contentsOf: Data(blockAlign.toLittleEndianBytes(2)))

    // Bits per sample (2 bytes)
    header.append(contentsOf: Data(BITS_PER_SAMPLE.toLittleEndianBytes(2)))

    // "data" chunk (4 bytes)
    header.append(contentsOf: Data([0x64, 0x61, 0x74, 0x61]))  // "data"

    // Data size (4 bytes)
    header.append(contentsOf: Data(data_size.toLittleEndianBytes(4)))

    return header
}

private extension Int {
    /// Convert self to a Data of the given byte count in little-endian.
    func toLittleEndianBytes(_ count: Int) -> [UInt8] {
        var value = UInt32(self)
        switch count {
        case 2:
            return [UInt8(value & 0xFF), UInt8((value >> 8) & 0xFF)]
        case 4:
            return [
                UInt8(value & 0xFF),
                UInt8((value >> 8) & 0xFF),
                UInt8((value >> 16) & 0xFF),
                UInt8((value >> 24) & 0xFF),
            ]
        default:
            var bytes = [UInt8](repeating: 0, count: count)
            for i in 0..<count {
                bytes[i] = UInt8(value & 0xFF)
                value >>= 8
            }
            return bytes
        }
    }
}

// MARK: - Finalize WAV header

/// Repair the placeholder header a killed recorder leaves behind.
///
/// No-op on a WAV that was closed properly, so this is safe to call on any
/// file before reading it. Returns the number of audio frames recovered.
///
/// Port of Python finalize_wav_header:
///   - if first 4 bytes are "RIFF", it's already valid → no-op
///   - otherwise, rewrite the 44-byte header with correct file size
public func finalizeWavHeader(_ path: URL) throws -> Int {
    // Check if the file starts with "RIFF"
    let attr = try FileManager.default.attributesOfItem(atPath: path.path)
    let fileSize = (attr[.size] as? Int64) ?? 0

    guard let handle = try? FileHandle(forReadingFrom: path) else {
        throw BacklogError.cannotRead(path.lastPathComponent)
    }

    let magic = handle.readData(ofLength: 4)
    handle.seek(toFileOffset: 0)

    // Already valid WAV?
    if magic.count >= 4 && magic[0...3] == Data([0x52, 0x49, 0x46, 0x46]) {
        return 0
    }

    // Rewrite the header
    let data_size = max(0, Int(fileSize) - 44)
    let header = wavHeader(sampleRate: SAMPLE_RATE, channels: 1, data_size: data_size)

    guard let writeHandle = try? FileHandle(forWritingTo: path) else {
        throw BacklogError.cannotWrite(path.lastPathComponent)
    }
    writeHandle.seek(toFileOffset: 0)
    writeHandle.write(header)
    try writeHandle.close()

    TrnscrbLog.shared.info("Finalized interrupted WAV header: \(path.lastPathComponent)")
    return data_size / BYTES_PER_SAMPLE
}

// MARK: - Backlog error

public enum BacklogError: Error {
    case cannotRead(String)
    case cannotWrite(String)
    case transcriptionFailed(String)
    case audioNotFound(URL)
}

// MARK: - Voice enrollment seam

/// Voiceprint observer callback — called with voice turns and embeddings
/// from backlog transcription. Implemented by the voiceprints module
/// (planned for a later batch; tests inject a no-op).
public var voiceEnrollObserver: (([String: Any], [[Double]], String, URL) -> Void)? = nil

/// _learn_voices: cluster this recording's speakers into persistent identities.
///
/// Only the clustering half of what the live path does. Gated on
/// `cluster_voices` setting and available embeddings. Never fails the
/// transcription.
public func learnVoices(
    embeddings: [String: Any],
    turns: [[String: Any]],
    meeting: String,
    audioFile: URL,
    clusterVoices: Bool,
    paths: StoragePaths = .standard
) {
    guard !embeddings.isEmpty, clusterVoices else { return }

    // Delegate to the voiceprints observer (installed by the app layer).
    voiceEnrollObserver?(embeddings, [], meeting, audioFile)
}

// MARK: - Transcribe file

/// Transcribe one WAV and save the transcript.
/// Returns (path, segment count).
///
/// Port of Python transcribe_file: orchestrates finalize_wav_header,
/// transcription (via TranscriberBackend), optional diarization, and
/// transcript writing.
public func transcribeFile(
    audioFile: URL,
    meetingName: String = "",
    source: String? = nil,
    backend: TranscriberBackend,
    clusterVoices: Bool = false,
    settings: [String: Any] = [:],
    paths: StoragePaths = .standard
) throws -> (path: URL, segmentCount: Int) {
    // Finalize the WAV header if needed.
    _ = try? finalizeWavHeader(audioFile)

    // Parse the meeting name and start time from the filename.
    let (parsedName, startedAt) = Storage.meetingFromFilename(audioFile, paths: paths)
    let actualName = meetingName.isEmpty ? parsedName : meetingName

    // Transcribe the audio.
    let segments: [TranscriptSegment]
    do {
        let result = try backend.transcribe(
            wavPath: audioFile.path,
            sampleRate: SAMPLE_RATE,
            beamSize: 1,
            language: nil,
            initialPrompt: nil
        )
        let glossary = glossaryLoad(paths: paths)
        segments = result.segments.map { seg in
            TranscriptSegment(
                start: seg.start, end: seg.end, speaker: nil,
                text: glossary.isEmpty
                    ? seg.text
                    : glossaryCorrect(seg.text, entries: glossary, paths: paths))
        }
    } catch {
        throw BacklogError.transcriptionFailed("\(error)")
    }

    // Format and save the transcript.
    let text = Transcript.formatMeeting(
        segments: segments,
        startedAt: startedAt,
        meetingName: actualName,
        source: source
    )
    let outPath = Storage.transcriptPath(meetingName: actualName, startedAt: startedAt, paths: paths)
    Storage.saveTranscript(outPath, text, paths: paths)

    TrnscrbLog.shared.info(
        "Backlog transcribed \(audioFile.lastPathComponent) -> \(outPath.lastPathComponent) (\(segments.count) segments)"
    )

    return (outPath, segments.count)
}

// MARK: - Process pending

/// Transcribe every preserved recording that still has no transcript.
///
/// Stops early if a live session starts, so a live meeting is never left
/// waiting behind hours of catch-up work. Returns the transcripts written.
///
/// Port of Python process_pending.
public func processPending(
    backend: TranscriberBackend,
    notesDir: URL? = nil,
    clusterVoices: Bool = false,
    settings: [String: Any] = [:],
    paths: StoragePaths = .standard
) -> [URL] {
    let notes = notesDir ?? paths.notesDir
    let notePaths = StoragePaths(notesDir: notes, configDir: paths.configDir)
    let pending = Storage.pendingAudio(notePaths)

    guard !pending.isEmpty else { return [] }

    TrnscrbLog.shared.info("Retrying \(pending.count) preserved recording(s) with no transcript")

    var written: [URL] = []
    for audioFile in pending {
        // Stop if a live session has started.
        if Storage.getLiveSession(paths: notePaths) != nil {
            TrnscrbLog.shared.info(
                "Recording started — deferring \(pending.count - written.count) remaining file(s)"
            )
            break
        }

        do {
            let (out, count) = try transcribeFile(
                audioFile: audioFile,
                backend: backend,
                clusterVoices: clusterVoices,
                settings: settings,
                paths: notePaths
            )
            written.append(out)
            TrnscrbLog.shared.info(
                "Backlog transcribed \(audioFile.lastPathComponent) -> \(out.lastPathComponent) (\(count) segments)"
            )
        } catch {
            // Leave the audio in place; the next run tries again.
            TrnscrbLog.shared.error("Backlog transcription failed for \(audioFile.lastPathComponent): \(error)")
        }
    }

    return written
}