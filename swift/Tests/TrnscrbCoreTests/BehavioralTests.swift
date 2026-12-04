import Foundation
import TrnscrbCore
import XCTest
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Behavioral (non-golden) tests: file round trips, guards, and the
/// Python-compatible state files in a temp directory.
final class StorageBehavioralTests: XCTestCase {
    func testSaveTranscriptRoundTrip() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        let dest = paths.notesDir.appendingPathComponent("2026-01-01_10-00-00_test.txt")
        Storage.saveTranscript(dest, "no trailing newline", paths: paths)

        let text = try String(contentsOf: dest, encoding: .utf8)
        XCTAssertEqual(text, "no trailing newline\n")
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: paths.notesDir.appendingPathComponent("2026-01-01_10-00-00_test.txt.tmp").path))

        Storage.saveTranscript(dest, "   \n  ", paths: paths)
        XCTAssertEqual(try String(contentsOf: dest, encoding: .utf8), "no trailing newline\n")
    }

    func testHasTranscriptIgnoresLiveMarkers() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        let wav = paths.notesDir.appendingPathComponent("2026-01-01_10-00-00_standup.wav")
        try Data().write(to: wav)
        let txt = paths.notesDir.appendingPathComponent("2026-01-01_10-00-00_standup.txt")

        XCTAssertFalse(Storage.hasTranscript(wav, paths: paths))
        try "[Live — recording in progress]\n\n==\n"
            .write(to: txt, atomically: false, encoding: .utf8)
        XCTAssertFalse(Storage.hasTranscript(wav, paths: paths), "live marker is not a transcript")
        try "Meeting: standup\n==\n"
            .write(to: txt, atomically: false, encoding: .utf8)
        XCTAssertTrue(Storage.hasTranscript(wav, paths: paths))
    }

    func testPendingAudioOnlyListsUntranscribed() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        for name in ["2026-01-01_10-00-00_a", "2026-01-02_10-00-00_b", "2026-01-03_10-00-00_c"] {
            try Data().write(to: paths.notesDir.appendingPathComponent("\(name).wav"))
        }
        try "done\n".write(to: paths.notesDir.appendingPathComponent("2026-01-01_10-00-00_a.txt"), atomically: false, encoding: .utf8)

        let pending = Storage.pendingAudio(paths)
        XCTAssertEqual(pending.map { $0.lastPathComponent }, [
            "2026-01-02_10-00-00_b.wav",
            "2026-01-03_10-00-00_c.wav",
        ])
    }

    func testListTranscriptsNewestFirst() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        for name in ["2026-01-01_10-00-00_old", "2026-01-03_10-00-00_new"] {
            try "x\n".write(to: paths.notesDir.appendingPathComponent("\(name).txt"), atomically: false, encoding: .utf8)
        }
        let list = Storage.listTranscripts(paths)
        XCTAssertEqual(list.map { $0.name }, [
            "2026-01-03_10-00-00_new.txt",
            "2026-01-01_10-00-00_old.txt",
        ])
        XCTAssertEqual(list.first?.id, "2026-01-03_10-00-00_new")
    }

    func testReadTranscriptBlocksTraversal() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        let legit = paths.notesDir.appendingPathComponent("2026-01-01_10-00-00_ok.txt")
        try "hello\n".write(to: legit, atomically: false, encoding: .utf8)

        XCTAssertEqual(Storage.readTranscript("2026-01-01_10-00-00_ok", paths: paths), "hello\n")
        XCTAssertNil(Storage.readTranscript("2026-01-01_10-00-00_missing", paths: paths))
        XCTAssertNil(Storage.readTranscript("../.ssh/id_rsa", paths: paths))
        XCTAssertNil(Storage.readTranscript("a/../../etc/passwd", paths: paths))
    }

    func testLiveSessionAndBookmarks() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        let transcript = paths.notesDir.appendingPathComponent("2026-01-01_10-00-00_live.txt")
        try "live\n".write(to: transcript, atomically: false, encoding: .utf8)

        XCTAssertNil(Storage.getLiveSession(paths: paths))
        let started = Date().addingTimeInterval(-42)
        Storage.setLiveSession(path: transcript, meetingName: "Standup", startedAt: started, paths: paths)

        guard let info = Storage.getLiveSessionInfo(paths: paths) else {
            return XCTFail("live session not found")
        }
        XCTAssertEqual(info["meeting"]?.string, "Standup")
        XCTAssertEqual(Storage.getLiveSession(paths: paths), transcript)

        let offset = Storage.addBookmark(label: "the point", paths: paths)
        XCTAssertNotNil(offset)
        let marks = Storage.readBookmarks(paths: paths)
        XCTAssertEqual(marks.count, 1)
        XCTAssertEqual(marks[0]["label"]?.string, "the point")

        Storage.clearLiveSession(paths: paths)
        XCTAssertNil(Storage.getLiveSession(paths: paths))
        XCTAssertTrue(Storage.readBookmarks(paths: paths).isEmpty)
    }

    func testAppStateDiesWithProcess() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        Storage.writeAppState(["status": .string("running")], paths: paths)
        XCTAssertEqual(Storage.readAppState(paths: paths)?["status"]?.string, "running")

        // A dead pid must read as "not running". write_app_state always
        // overwrites the pid with the writer's own, so write the file
        // directly with an impossible pid.
        let file = paths.configDir.appendingPathComponent("app_state.json")
        try JSONValue.object([
            "status": .string("running"),
            "pid": .number(2147483647),
        ]).prettyJSON.write(to: file, atomically: false, encoding: .utf8)
        XCTAssertNil(Storage.readAppState(paths: paths))
    }

    func testPTTCheckRequestRoundTrip() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        XCTAssertNil(Storage.takePTTCheckRequest(paths: paths))
        Storage.writePTTCheckRequest(nonce: "n-1", paths: paths)
        XCTAssertEqual(Storage.takePTTCheckRequest(paths: paths)?["nonce"]?.string, "n-1")
        XCTAssertNil(Storage.takePTTCheckRequest(paths: paths))
    }

    func testPreserveAudioMovesFile() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        let tmpWav = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("rec-\(UUID().uuidString).wav")
        try Data("RIFF".utf8).write(to: tmpWav)

        let started = Transcript.localDate("2026-01-01T10:00:00")
        guard let dest = Storage.preserveAudio(
            tmpWav, meetingName: "Saved call", startedAt: started, reason: "test", paths: paths)
        else {
            return XCTFail("preserve failed")
        }
        XCTAssertEqual(dest.lastPathComponent, "2026-01-01_10-00-00_Saved-call.wav")
        XCTAssertTrue(FileManager.default.fileExists(atPath: dest.path))
        XCTAssertFalse(FileManager.default.fileExists(atPath: tmpWav.path))
    }

    func testRetentionDeletesOldTranscriptsOnly() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        // Transcribed pair, backdated: both get purged.
        let old = paths.notesDir.appendingPathComponent("2020-01-01_10-00-00_purged.txt")
        try "old\n".write(to: old, atomically: false, encoding: .utf8)
        let oldWav = paths.notesDir.appendingPathComponent("2020-01-01_10-00-00_purged.wav")
        try Data().write(to: oldWav)
        // Audio with no transcript: never deleted, whatever its age.
        let kept = paths.notesDir.appendingPathComponent("2020-01-01_11-00-00_kept.wav")
        try Data().write(to: kept)

        // Backdate everything past the retention cutoff.
        let past = Date().addingTimeInterval(-60 * 86400)
        for f in [old, oldWav, kept] {
            try FileManager.default.setAttributes([.modificationDate: past], ofItemAtPath: f.path)
        }

        // Point the retention settings at temp paths via a temp settings file.
        let settingsFile = paths.configDir.appendingPathComponent("settings.json")
        try JSONEncoder().encode(JSONValue.object([
            "retention_audio_days": .number(30),
            "retention_transcript_days": .number(30),
        ])).write(to: settingsFile)

        Storage.applyRetention(paths, settingsFile: settingsFile)

        XCTAssertFalse(FileManager.default.fileExists(atPath: oldWav.path), "transcribed audio is purged")
        XCTAssertFalse(FileManager.default.fileExists(atPath: old.path), "old transcript should be deleted")
        XCTAssertTrue(FileManager.default.fileExists(atPath: kept.path), "audio without transcript must be kept")
    }
}

final class SettingsBehavioralTests: XCTestCase {
    func testLoadDefaultsWhenNoFile() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        let file = paths.configDir.appendingPathComponent("settings.json")
        let s = Settings.load(fileURL: file)
        XCTAssertEqual(s["auto_record"]?.bool, true)
        XCTAssertEqual(s["retention_audio_days"]?.number, 30)
        XCTAssertEqual(s["enrich"]?["provider"]?.string, "llama_cpp")
    }

    func testPutGetRoundTrip() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        let file = paths.configDir.appendingPathComponent("settings.json")
        _ = Settings.put("auto_record", .bool(false), fileURL: file)
        _ = Settings.put("enrich", .object([
            "provider": .string("anthropic"),
        ]), fileURL: file)

        let s = Settings.load(fileURL: file)
        XCTAssertEqual(s["auto_record"]?.bool, false)
        // Deep merge: untouched nested defaults survive a partial override.
        XCTAssertEqual(s["enrich"]?["provider"]?.string, "anthropic")
        XCTAssertEqual(s["enrich"]?["profiles"]?["openai"]?["endpoint"]?.string, "https://api.openai.com/v1")
    }

    func testCorruptedFileBackedUp() throws {
        let paths = try GoldenFixtureTests.tempPaths()
        let file = paths.configDir.appendingPathComponent("settings.json")
        try Data("{ not json".utf8).write(to: file)

        let s = Settings.load(fileURL: file)
        XCTAssertEqual(s["auto_record"]?.bool, true, "corrupt file must fall back to defaults")
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: paths.configDir.appendingPathComponent("settings.json.bak").path))
    }

    func testReadHFTokenFromEnv() {
        // The environment variable wins over the file.
        setenv("HF_TOKEN", "hf-env-token", 1)
        defer { unsetenv("HF_TOKEN") }
        XCTAssertEqual(Settings.readHFToken(), "hf-env-token")
    }
}