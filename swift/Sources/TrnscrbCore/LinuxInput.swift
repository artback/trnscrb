import Foundation

#if os(Linux)
import Glibc

/// `struct input_event` from <linux/input.h> (x86_64 layout): two 64-bit
/// timeval fields, then type/code/value. Declared here because the Swift
/// Glibc module does not expose linux/input.h.
private struct InputEvent {
    var seconds: Int
    var microseconds: Int
    var type: UInt16
    var code: UInt16
    var value: Int32
}

private let EV_KEY: UInt16 = 0x01

/// Push-to-talk on Linux via evdev, and text delivery via ydotool/wtype.
///
/// There is no CGEvent equivalent: global key capture is `evdev` on
/// `/dev/input/event*` (needs the `input` group), and injection goes through
/// `ydotool` (uinput, works on X11 and wlroots Wayland) or `wtype` (Wayland).
public final class LinuxPTTMonitor: @unchecked Sendable {
    public let devicePath: String
    private let keyCode: UInt32
    private let onStart: () -> Bool
    private let onStop: () -> Void
    private var thread: Thread?
    private var running = false
    private var fd: Int32 = -1

    /// Linux key codes are evdev codes (KEY_A = 30), not macOS virtual keys.
    public init(devicePath: String, keyCode: UInt32,
                onStart: @escaping () -> Bool, onStop: @escaping () -> Void) {
        self.devicePath = devicePath
        self.keyCode = keyCode
        self.onStart = onStart
        self.onStop = onStop
    }

    public var isRunning: Bool { running }

    @discardableResult
    public func start() -> Bool {
        guard !running else { return true }
        fd = open(devicePath, O_RDONLY | O_NONBLOCK)
        guard fd >= 0 else {
            TrnscrbLog.shared.warning(
                "PTT: cannot open \(devicePath) — add the user to the 'input' group")
            return false
        }
        running = true
        let thread = Thread { [weak self] in
            guard let self else { return }
            var event = InputEvent(seconds: 0, microseconds: 0, type: 0, code: 0, value: 0)
            let size = MemoryLayout<InputEvent>.size
            while self.running {
                let n = read(self.fd, &event, size)
                if n != size { usleep(5_000); continue }
                guard event.type == EV_KEY,
                      UInt32(event.code) == self.keyCode else { continue }
                if event.value == 1 {
                    _ = self.onStart()
                } else if event.value == 0 {
                    self.onStop()
                }
            }
        }
        thread.name = "trnscrb-ptt-linux"
        thread.start()
        self.thread = thread
        return true
    }

    public func stop() {
        running = false
        if fd >= 0 { close(fd); fd = -1 }
        thread = nil
    }

    /// First device that advertises keyboard keys — usually the built-in one.
    public static func defaultDevice() -> String? {
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: "/dev/input")
        else { return nil }
        for name in entries.sorted() where name.hasPrefix("event") {
            let path = "/dev/input/\(name)"
            if FileManager.default.isReadableFile(atPath: path) { return path }
        }
        return nil
    }
}

/// Clipboard paste / typing into the focused window on Linux.
public enum LinuxInjector {
    @discardableResult
    public static func paste(_ text: String) -> Bool {
        guard !text.isEmpty else { return false }
        let clipboard = setClipboard(text)
        let pasted = shell("ydotool", ["key", "29:1", "47:1", "47:0", "29:0"])
            || shell("wtype", ["-M", "ctrl", "-k", "v", "-m", "ctrl"])
        return clipboard && pasted
    }

    @discardableResult
    public static func setClipboard(_ text: String) -> Bool {
        guard let data = text.data(using: .utf8) else { return false }
        if shell("/bin/sh", ["-c", "command -v wl-copy >/dev/null && wl-copy"], stdin: data) {
            return true
        }
        return shell("/bin/sh", ["-c", "command -v xclip >/dev/null && xclip -selection clipboard"],
                     stdin: data)
    }

    private static func shell(_ tool: String, _ args: [String], stdin: Data? = nil) -> Bool {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: tool)
        process.arguments = args
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        if let stdin {
            let pipe = Pipe()
            process.standardInput = pipe
            do { try process.run() } catch { return false }
            pipe.fileHandleForWriting.write(stdin)
            try? pipe.fileHandleForWriting.close()
        } else {
            do { try process.run() } catch { return false }
        }
        process.waitUntilExit()
        return process.terminationStatus == 0
    }
}
#endif
