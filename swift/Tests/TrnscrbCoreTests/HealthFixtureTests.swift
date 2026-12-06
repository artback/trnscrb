import Foundation
import TrnscrbCore
import XCTest

/// Tests for the Swift Health port of trnscrb/health.py.
/// Mix of fixture-verified behavior (describe, should_notify) and
/// runtime behavior (store round-trip, note_start).
final class HealthFixtureTests: XCTestCase {
    private func freshPaths() -> StoragePaths {
        let tmp = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("trnscrb_health_test_\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        let notesDir = tmp.appendingPathComponent("meeting-notes")
        try? FileManager.default.createDirectory(at: notesDir, withIntermediateDirectories: true)
        return StoragePaths(notesDir: notesDir, configDir: tmp)
    }

    // --------------------------------------------------------- empty store

    func testEmptyStore() {
        let paths = freshPaths()
        let storePath = healthStorePath(paths)
        XCTAssertTrue(!FileManager.default.fileExists(atPath: storePath.path))
        let data = TrnscrbCore.load(paths)
        XCTAssertEqual(data["version"] as? Int, VERSION)
        XCTAssertTrue((data["components"] as? [String: Any])?.isEmpty ?? true)
    }

    // ------------------------------------------------------- record_ok

    func testRecordOk() {
        let paths = freshPaths()
        let entry = TrnscrbCore.recordOk(HEALTH_DIARIZATION, detail: "ok", meeting: "meeting_1", paths)
        XCTAssertEqual(entry["ok"] as? Bool, true)
        XCTAssertEqual(entry["detail"] as? String, "ok")
        XCTAssertEqual(entry["meeting"] as? String, "meeting_1")
        XCTAssertEqual(entry["runs"] as? Int, 1)
        XCTAssertEqual(entry["failures"] as? Int, 0)
    }

    // ------------------------------------------------------- record_failure

    func testRecordFailure() {
        let paths = freshPaths()
        let entry = TrnscrbCore.recordFailure(HEALTH_DIARIZATION, error: NSError(domain: "test", code: 1, userInfo: nil),
                                              meeting: "meeting_1", paths)
        XCTAssertEqual(entry["ok"] as? Bool, false)
        XCTAssertNotNil(entry["detail"] as? String)
        XCTAssertEqual(entry["runs"] as? Int, 1)
        XCTAssertEqual(entry["failures"] as? Int, 1)
        XCTAssertNotNil(entry["failing_since"] as? String)
    }

    // ------------------------------------------------------- describe strings

    func testDescribe() {
        let paths = freshPaths()
        XCTAssertEqual(describe(HEALTH_DIARIZATION, paths), "never run")

        _ = TrnscrbCore.recordOk(HEALTH_DIARIZATION, detail: "5 speakers", meeting: "meeting_1", paths)
        let okDesc = describe(HEALTH_DIARIZATION, paths)
        XCTAssertTrue(okDesc.contains("5 speakers"))

        _ = TrnscrbCore.recordFailure(HEALTH_DIARIZATION, error: NSError(domain: "test", code: 1, userInfo: nil),
                                      meeting: "meeting_2", paths)
        let failDesc = describe(HEALTH_DIARIZATION, paths)
        XCTAssertTrue(failDesc.contains("failing since"))
        XCTAssertTrue(failDesc.contains("1 meeting"))

        _ = TrnscrbCore.recordFailure(HEALTH_TRANSCRIPTION, error: NSError(domain: "test", code: 2, userInfo: nil),
                                      meeting: "meeting_3", paths)
        _ = TrnscrbCore.recordFailure(HEALTH_TRANSCRIPTION, error: NSError(domain: "test", code: 3, userInfo: nil),
                                      meeting: "meeting_4", paths)
        let multiDesc = describe(HEALTH_TRANSCRIPTION, paths)
        XCTAssertTrue(multiDesc.contains("failing since"))
        XCTAssertTrue(multiDesc.contains("2 meetings"))
    }

    // ------------------------------------------------------- should_notify from fixture

    func testShouldNotify() throws {
        guard let url = Bundle.module.url(
            forResource: "health_should_notify", withExtension: "json", subdirectory: "Fixtures"),
              let data = try? Data(contentsOf: url),
              let arr = try? JSONSerialization.jsonObject(with: data) as? [[String: Any]] else {
            throw XCTSkip("should_notify fixture missing")
        }
        for c in arr {
            let input = c["input"] as? [String: Any] ?? [:]
            let failures = input["failures"] as? Int ?? 0
            let entry: [String: Any] = ["failures": failures]
            let got = shouldNotify(entry)
            let expected = c["should_notify"] as? Bool ?? false
            XCTAssertEqual(got, expected, "should_notify failures=\(failures)")
        }
    }

    // ------------------------------------------------------- note_start

    func testNoteStart() {
        let paths = freshPaths()
        let count1 = noteStart(paths)
        XCTAssertEqual(count1, 1)
        let store1 = TrnscrbCore.load(paths)
        let starts = (store1["starts"] as? [Any])?.count ?? 0
        XCTAssertEqual(starts, 1)
        noteHealthyUptime(paths)
        let store2 = TrnscrbCore.load(paths)
        let startsAfter = (store2["starts"] as? [Any])?.count ?? 0
        XCTAssertEqual(startsAfter, 0, "starts cleared")
    }

    // ------------------------------------------------------- unhealthy

    func testUnhealthy() {
        let paths = freshPaths()
        _ = TrnscrbCore.recordOk(HEALTH_DIARIZATION, detail: "ok", meeting: "m1", paths)
        _ = TrnscrbCore.recordFailure(HEALTH_VOICE_ENROLMENT, error: NSError(domain: "test", code: 1, userInfo: nil),
                                      meeting: "m2", paths)
        _ = TrnscrbCore.recordFailure(HEALTH_DIARIZATION, error: NSError(domain: "test", code: 2, userInfo: nil),
                                      meeting: "m3", paths)
        let un = unhealthy(paths)
        XCTAssertEqual(un.count, 2)
        XCTAssertEqual(un[0].name, HEALTH_DIARIZATION)
        XCTAssertEqual(un[1].name, HEALTH_VOICE_ENROLMENT)
    }

    // ------------------------------------------------------- clear

    func testClear() {
        let paths = freshPaths()
        _ = TrnscrbCore.recordOk(HEALTH_DIARIZATION, detail: "ok", meeting: "m1", paths)
        _ = TrnscrbCore.recordOk(HEALTH_TRANSCRIPTION, detail: "ok", meeting: "m2", paths)
        clearHealth(HEALTH_DIARIZATION, paths)
        let store = TrnscrbCore.load(paths)
        let comps = store["components"] as? [String: Any] ?? [:]
        XCTAssertFalse(comps.keys.contains(HEALTH_DIARIZATION), "diarization cleared")
        XCTAssertTrue(comps.keys.contains(HEALTH_TRANSCRIPTION), "transcription still present")
    }

    func testClearAll() {
        let paths = freshPaths()
        _ = TrnscrbCore.recordOk(HEALTH_DIARIZATION, detail: "ok", meeting: "m1", paths)
        clearHealth("", paths)
        let store = TrnscrbCore.load(paths)
        XCTAssertEqual(store["version"] as? Int, VERSION)
        let comps = store["components"] as? [String: Any] ?? [:]
        XCTAssertTrue(comps.isEmpty)
    }

    // ------------------------------------------------------- JSON store format

    func testJsonStoreFormat() throws {
        let paths = freshPaths()
        let storePath = healthStorePath(paths)
        
        let result = TrnscrbCore.recordOk(HEALTH_DIARIZATION, detail: "test detail", meeting: "m1", paths)
        XCTAssertTrue(result["ok"] as? Bool == true, "recordOk returned ok=true")
        
        let fileExists = FileManager.default.fileExists(atPath: storePath.path)
        XCTAssertTrue(fileExists, "store exists at \(storePath.path)")
        
        guard let text = try? String(contentsOf: storePath, encoding: .utf8) else {
            XCTFail("store should exist")
            return
        }
        guard let json = try? JSONSerialization.jsonObject(with: text.data(using: .utf8) ?? Data())
            as? [String: Any] else {
            XCTFail("store should be valid JSON")
            return
        }
        XCTAssertEqual(json["version"] as? Int, VERSION)
        let comps = json["components"] as? [String: Any] ?? [:]
        let diar = comps[HEALTH_DIARIZATION] as? [String: Any] ?? [:]
        XCTAssertEqual(diar["detail"] as? String, "test detail")
    }
}