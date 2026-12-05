import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Port of trnscrb/single_instance.py — exclusive inter-process lock.
///
/// Uses advisory flock on a lock file. The kernel drops the lock the moment
/// the holding process exits — including crashes and SIGKILL — so there is
/// no stale-lockfile state to clean up. The holder's PID is written into the
/// file purely for diagnostics.

/// Lock state wrapper (class) to manage the file descriptor for SingleInstance.
private final class LockState: @unchecked Sendable {
    let fd: Int32
    init(fd: Int32) { self.fd = fd }
    deinit {
        flock(fd, LOCK_UN)
        close(fd)
    }
}

/// Single-instance guard for recording daemons.
///
/// A value type wrapping a class reference. The inner class handles
/// deinit-based fd cleanup so the struct can be Copyable in Swift 6.
public struct SingleInstance: Sendable {
    private let path: URL
    private var state: LockState?

    /// Create a new lock guard with the given name.
    /// - Parameter name: identifier for the lock file (default: "instance").
    public init(name: String = "instance", _ paths: StoragePaths = .standard) {
        self.path = paths.configDir.appendingPathComponent("\(name).lock")
    }

    /// The lock file path.
    public var lockPath: URL { path }

    /// Try to take the lock. Returns false if another instance holds it.
    @discardableResult
    public mutating func acquire() -> Bool {
        guard state == nil else { return true }

        // Ensure the parent directory exists.
        try? FileManager.default.createDirectory(
            at: path.deletingLastPathComponent(),
            withIntermediateDirectories: true)

        // Open the file for reading and writing.
        let fd = open(path.path, O_CREAT | O_RDWR, 0o644)
        guard fd >= 0 else { return false }

        // Try to acquire an exclusive, non-blocking lock.
        let rc = flock(fd, LOCK_EX | LOCK_NB)
        if rc != 0 {
            close(fd)
            return false
        }

        // Write our PID to the file.
        let pid = String(ProcessInfo.processInfo.processIdentifier)
        lseek(fd, 0, SEEK_SET)
        _ = pid.withCString { cstr in
            write(fd, cstr, pid.utf8.count)
        }

        state = LockState(fd: fd)
        return true
    }

    /// Explicit release; also happens automatically on deinit.
    public mutating func release() {
        state = nil
    }

    /// PID of the current lock holder, best-effort (diagnostics only).
    public func holderPid() -> Int? {
        do {
            let text = try String(contentsOf: path, encoding: .utf8).trimmingCharacters(
                in: .whitespacesAndNewlines
            )
            if text.isEmpty { return nil }
            if let pid = Int(text), pid > 0 { return pid }
            return nil
        } catch {
            return nil
        }
    }
}