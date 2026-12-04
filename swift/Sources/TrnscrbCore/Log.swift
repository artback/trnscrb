import Foundation

/// Mirrors trnscrb/log.py: rotating file at TRNSCRB_LOG_DIR or
/// ~/Library/Logs/trnscrb.log (5 MB x 3), stderr copy at WARNING and above.
///
/// Line format matches the Python app byte for byte:
/// `2026-12-04 10:02:56  INFO   trnscrb.storage  message`
public enum LogLevel: Int, Comparable, Sendable {
    case debug = 10
    case info = 20
    case warning = 30
    case error = 40

    public static func < (lhs: LogLevel, rhs: LogLevel) -> Bool { lhs.rawValue < rhs.rawValue }

    var name: String {
        switch self {
        case .debug: "DEBUG"
        case .info: "INFO"
        case .warning: "WARNING"
        case .error: "ERROR"
        }
    }
}

public final class TrnscrbLog: @unchecked Sendable {
    public static let shared = TrnscrbLog()

    private let fileURL: URL
    private let maxBytes = 5 * 1024 * 1024
    private let backupCount = 3
    private let formatter = DateFormatter()
    private let fileLock = NSLock()

    private init() {
        let dir = ProcessInfo.processInfo.environment["TRNSCRB_LOG_DIR"]
            ?? (NSHomeDirectory() as NSString).appendingPathComponent("Library/Logs")
        try? FileManager.default.createDirectory(atPath: dir, withIntermediateDirectories: true)
        fileURL = URL(fileURLWithPath: dir).appendingPathComponent("trnscrb.log")
        formatter.dateFormat = "yyyy-MM-dd HH:mm:ss"
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = .current
    }

    public func log(_ level: LogLevel, category: String, _ message: @autoclosure () -> String) {
        let line = "\(formatter.string(from: Date()))  \(Self.padRight(level.name, to: 5))  \(category)  \(message())"
        if level >= .warning {
            FileHandle.standardError.write(Data((line + "\n").utf8))
        }
        fileLock.lock()
        defer { fileLock.unlock() }
        append(line)
    }

    public func debug(_ message: @autoclosure () -> String) { log(.debug, category: "trnscrb", message()) }
    public func info(_ message: @autoclosure () -> String) { log(.info, category: "trnscrb", message()) }
    public func warning(_ message: @autoclosure () -> String) { log(.warning, category: "trnscrb", message()) }
    public func error(_ message: @autoclosure () -> String) { log(.error, category: "trnscrb", message()) }

    private func append(_ line: String) {
        guard let data = (line + "\n").data(using: .utf8) else { return }
        let size = (try? fileURL.resourceValues(forKeys: [.fileSizeKey]))?.fileSize ?? 0
        if size + data.count > maxBytes {
            for i in stride(from: backupCount - 1, through: 0, by: -1) {
                let src = URL(fileURLWithPath: fileURL.path + ".\(i)")
                let dst = URL(fileURLWithPath: fileURL.path + ".\(i + 1)")
                try? FileManager.default.removeItem(at: dst)
                try? FileManager.default.moveItem(at: src, to: dst)
            }
            try? FileManager.default.moveItem(at: fileURL, to: URL(fileURLWithPath: fileURL.path + ".1"))
        }
        do {
            if FileManager.default.fileExists(atPath: fileURL.path) {
                let handle = try FileHandle(forWritingTo: fileURL)
                defer { try? handle.close() }
                try handle.seekToEnd()
                try handle.write(contentsOf: data)
            } else {
                try data.write(to: fileURL)
            }
        } catch {
            // Can't write the log file — degrade silently, like the Python side.
        }
    }

    static func padRight(_ s: String, to width: Int) -> String {
        s.count >= width ? s : s + String(repeating: " ", count: width - s.count)
    }
}

public func logLine(_ level: LogLevel, category: String, _ message: String) {
    TrnscrbLog.shared.log(level, category: category, message)
}