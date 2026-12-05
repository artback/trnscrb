import Foundation
import TrnscrbCore
import XCTest

/// Tests for the Swift Backlog port of trnscrb/backlog.py.
/// Mix of fixture-verified (finalize_wav_header bytes) and runtime
/// behavior (process_pending with MockTranscriber).
final class BacklogFixtureTests: XCTestCase {
    static func testPaths() -> StoragePaths {
        let tmp = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("trnscrb_backlog_test_\(Int(Date().timeIntervalSince1970))")
        try? FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        let notesDir = tmp.appendingPathComponent("meeting-notes")
        try? FileManager.default.createDirectory(at: notesDir, withIntermediateDirectories: true)
        return StoragePaths(notesDir: notesDir, configDir: tmp)
    }

    // ------------------------------------------------------- finalize_wav_header

    func testFinalizeWavHeader() throws {
        // zero audio
        let tmpDir = Self.testPaths().notesDir
        let tmpFile = tmpDir.appendingPathComponent("zero.wav")
        let zeroHdr = Data(repeating: 0, count: 44)
        try zeroHdr.write(to: tmpFile)
        let frames0 = try finalizeWavHeader(tmpFile)
        XCTAssertEqual(frames0, 0, "zero audio: 0 frames")

        let data0 = try Data(contentsOf: tmpFile)
        XCTAssertEqual(data0[0...3], Data([0x52, 0x49, 0x46, 0x46]), "zero: RIFF magic")

        // small audio
        let tmpFile1 = tmpDir.appendingPathComponent("small.wav")
        let smallAudio = Data(repeating: 0, count: 1044)  // 44 header + 1000 data
        try smallAudio.write(to: tmpFile1)
        let frames1 = try finalizeWavHeader(tmpFile1)
        XCTAssertEqual(frames1, 500, "small: 500 frames")

        let data1 = try Data(contentsOf: tmpFile1)
        XCTAssertEqual(data1[0...3], Data([0x52, 0x49, 0x46, 0x46]), "small: RIFF magic")

        // already valid WAV: no-op
        let tmpFile2 = tmpDir.appendingPathComponent("valid.wav")
        let validHdr = wavHeader(sampleRate: SAMPLE_RATE, channels: 1, data_size: 500)
        let validAudio = Data(repeating: 0, count: 500)
        try (validHdr + validAudio).write(to: tmpFile2)
        let beforeData = try Data(contentsOf: tmpFile2)
        let frames2 = try finalizeWavHeader(tmpFile2)
        let afterData = try Data(contentsOf: tmpFile2)
        XCTAssertEqual(frames2, 0, "valid: no-op")
        XCTAssertEqual(beforeData, afterData, "valid: data unchanged")

        // idempotent finalize
        let tmpFile3 = tmpDir.appendingPathComponent("idempotent.wav")
        let idemAudio = Data(repeating: 0, count: 1044)  // 44 + 1000
        try idemAudio.write(to: tmpFile3)
        _ = try finalizeWavHeader(tmpFile3)
        let firstData = try Data(contentsOf: tmpFile3)
        _ = try finalizeWavHeader(tmpFile3)
        let secondData = try Data(contentsOf: tmpFile3)
        XCTAssertEqual(firstData, secondData, "idempotent finalize")
    }

    // ------------------------------------------------------- WAV header bytes

    func testWavHeaderBytes() throws {
        for dataSz in [0, 44, 100, 16000, 160000] {
            let header = wavHeader(sampleRate: SAMPLE_RATE, channels: 1, data_size: dataSz)
            XCTAssertEqual(header.count, 44, "header is 44 bytes")
            XCTAssertEqual(header[0...3], Data([0x52, 0x49, 0x46, 0x46]), "RIFF magic")
            XCTAssertEqual(header[8...11], Data([0x57, 0x41, 0x56, 0x45]), "WAVE magic")
            XCTAssertEqual(header[12...15], Data([0x66, 0x6d, 0x74, 0x20]), "fmt magic")
            XCTAssertEqual(header[36...39], Data([0x64, 0x61, 0x74, 0x61]), "data magic")

            let riffSize = UInt32(littleEndian: header[4..<8].withUnsafeBytes { $0.load(as: UInt32.self) })
            XCTAssertEqual(riffSize, UInt32(36 + dataSz), "RIFF size")

            let audioFmt = UInt16(littleEndian: header[20..<22].withUnsafeBytes { $0.load(as: UInt16.self) })
            XCTAssertEqual(audioFmt, 1, "PCM")

            let ch = UInt16(littleEndian: header[22..<24].withUnsafeBytes { $0.load(as: UInt16.self) })
            XCTAssertEqual(ch, 1, "1 channel")

            let sr = UInt32(littleEndian: header[24..<28].withUnsafeBytes { $0.load(as: UInt32.self) })
            XCTAssertEqual(sr, UInt32(SAMPLE_RATE), "sample rate")

            let dSize = UInt32(littleEndian: header[40..<44].withUnsafeBytes { $0.load(as: UInt32.self) })
            XCTAssertEqual(dSize, UInt32(dataSz), "data size")
        }
    }

    // ------------------------------------------------------- process_pending

    func testProcessPendingWithMock() throws {
        // Use a fully isolated directory so no stale WAV files leak from other tests
        let cfgDir = URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
            "trnscrb_pending_mock_\(UUID().uuidString)"
        )
        try FileManager.default.createDirectory(at: cfgDir, withIntermediateDirectories: true)
        let notesDir = cfgDir.appendingPathComponent("meeting-notes")
        try FileManager.default.createDirectory(at: notesDir, withIntermediateDirectories: true)
        let paths = StoragePaths(notesDir: notesDir, configDir: cfgDir)

        // Write a placeholder WAV file (no RIFF magic, 44 zero bytes + 16000 audio)
        let tmpFile = notesDir.appendingPathComponent("2025-06-15_14-30-00_test_meeting.wav")
        try (Data(repeating: 0, count: 16044)).write(to: tmpFile)

        let mock = MockTranscriber(
            segments: [
                ASRSegment(start: 0.0, end: 1.5, text: "Hello there"),
                ASRSegment(start: 1.5, end: 3.0, text: "How are you?"),
            ],
            language: "en"
        )

        let written = TrnscrbCore.processPending(backend: mock, paths: paths)
        XCTAssertEqual(written.count, 1, "one transcript written")

        let transcript = written[0]
        XCTAssertTrue(FileManager.default.fileExists(atPath: transcript.path))
        let text = try String(contentsOf: transcript, encoding: .utf8)
        XCTAssertTrue(text.contains("Hello there"))
        XCTAssertTrue(text.contains("How are you?"))
    }

    func testProcessPendingEmpty() {
        let paths = StoragePaths(
            notesDir: URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
                "trnscrb_backlog_empty_\(UUID().uuidString)"
            ),
            configDir: URL(fileURLWithPath: NSTemporaryDirectory()).appendingPathComponent(
                "trnscrb_backlog_empty_cfg_\(UUID().uuidString)"
            )
        )
        let mock = MockTranscriber()
        let written = TrnscrbCore.processPending(backend: mock, paths: paths)
        XCTAssertEqual(written.count, 0, "no pending audio")
    }
}