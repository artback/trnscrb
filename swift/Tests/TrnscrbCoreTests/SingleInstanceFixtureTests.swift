import Foundation
import TrnscrbCore
import XCTest

/// Tests for the SingleInstance inter-process lock port of
/// trnscrb/single_instance.py. Runtime tests — flock behavior can't be
/// captured as static golden files.
final class SingleInstanceFixtureTests: XCTestCase {
    private func freshPaths() -> StoragePaths {
        let tmp = URL(fileURLWithPath: NSTemporaryDirectory())
            .appendingPathComponent("trnscrb_si_test_\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)
        let notesDir = tmp.appendingPathComponent("meeting-notes")
        try? FileManager.default.createDirectory(at: notesDir, withIntermediateDirectories: true)
        return StoragePaths(notesDir: notesDir, configDir: tmp)
    }

    func testFirstInstanceAcquiresLock() {
        let paths = freshPaths()
        var inst = SingleInstance(name: "test_acquire", paths)
        XCTAssertTrue(inst.acquire())
        XCTAssertTrue(inst.acquire(), "re-acquire on same instance")
        inst.release()
    }

    func testSecondInstanceFails() {
        let paths = freshPaths()
        var inst1 = SingleInstance(name: "test_conflict", paths)
        XCTAssertTrue(inst1.acquire())
        let inst2 = SingleInstance(name: "test_conflict", paths)
        var inst2Copy = inst2
        XCTAssertFalse(inst2Copy.acquire())
        inst1.release()
    }

    func testBothLocksOnSamePath() {
        let paths = freshPaths()
        var inst1 = SingleInstance(name: "test_both", paths)
        var inst2 = SingleInstance(name: "test_both", paths)
        XCTAssertTrue(inst1.acquire())
        XCTAssertFalse(inst2.acquire())
        let pid = inst1.holderPid()
        XCTAssertNotNil(pid)
        inst1.release()
        XCTAssertTrue(inst2.acquire(), "second acquires after first releases")
        inst2.release()
    }

    func testLockPath() {
        let paths = freshPaths()
        let inst = SingleInstance(name: "myapp", paths)
        XCTAssertTrue(inst.lockPath.path.hasSuffix("myapp.lock"))
    }

    func testHolderPidOnEmptyFile() {
        let paths = freshPaths()
        let inst = SingleInstance(name: "test_empty_pid", paths)
        XCTAssertNil(inst.holderPid())
    }

    func testMultipleLockNames() {
        let paths = freshPaths()
        var inst1 = SingleInstance(name: "lock_a", paths)
        var inst2 = SingleInstance(name: "lock_b", paths)
        XCTAssertTrue(inst1.acquire())
        XCTAssertTrue(inst2.acquire())
        inst1.release()
        inst2.release()
    }
}