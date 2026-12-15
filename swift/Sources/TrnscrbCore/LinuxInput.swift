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
    /// Modifier bits a trigger may require on top of its key.
    public static let MOD_CTRL: UInt32  = 1 << 0
    public static let MOD_SHIFT: UInt32 = 1 << 1
    public static let MOD_ALT: UInt32   = 1 << 2
    public static let MOD_SUPER: UInt32 = 1 << 3

    // evdev modifier codes, left and right variants (KEY_LEFTCTRL, ...).
    private static let modCodes: [(code: UInt16, bit: UInt32)] = [
        (29, MOD_CTRL), (97, MOD_CTRL),
        (42, MOD_SHIFT), (54, MOD_SHIFT),
        (56, MOD_ALT), (108, MOD_ALT),
        (133, MOD_SUPER), (134, MOD_SUPER),
    ]

    /// Codes grouped per modifier bit — a required modifier is satisfied
    /// when any of its left/right variants is down.
    private static let modBitGroups: [(bit: UInt32, codes: [UInt16])] = [
        (MOD_CTRL, [29, 97]),
        (MOD_SHIFT, [42, 54]),
        (MOD_ALT, [56, 108]),
        (MOD_SUPER, [133, 134]),
    ]

    public let devicePath: String
    private let keyCode: UInt32
    private let mods: UInt32
    private let onStart: () -> Bool
    private let onStop: () -> Void
    private var thread: Thread?
    private var scanThread: Thread?
    private var running = false
    private var fd: Int32 = -1
    /// The event file descriptor being read (may change after scan).
    private var readFd: Int32 = -1

    /// Linux key codes are evdev codes (KEY_A = 30), not macOS virtual keys.
    public init(devicePath: String, keyCode: UInt32, modifiers: UInt32 = 0,
                onStart: @escaping () -> Bool, onStop: @escaping () -> Void) {
        self.devicePath = devicePath
        self.keyCode = keyCode
        self.mods = modifiers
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
        readFd = fd
        running = true

        // Launch the background reader thread immediately so the daemon
        // isn't blocked by the device scan.
        let thread = Thread { [weak self] in
            guard let self else { return }
            var event = InputEvent(seconds: 0, microseconds: 0, type: 0, code: 0, value: 0)
            let size = MemoryLayout<InputEvent>.size
            var pressed: [UInt16: Bool] = [:]
            var triggerHeld = false
            let mods = self.mods

            func modsSatisfied() -> Bool {
                guard mods != 0 else { return true }
                for group in LinuxPTTMonitor.modBitGroups where (mods & group.bit) != 0 {
                    if !group.codes.contains(where: { pressed[$0, default: false] }) {
                        return false
                    }
                }
                return true
            }

            while self.running {
                let f = self.readFd
                if f < 0 { usleep(50_000); continue }
                let n = read(f, &event, size)
                if n != size { usleep(5_000); continue }
                guard event.type == EV_KEY else { continue }
                let code = UInt16(event.code)
                if let entry = LinuxPTTMonitor.modCodes.first(where: { $0.code == code }),
                   (mods & entry.bit) != 0 {
                    let down = event.value != 0
                    pressed[code] = down
                    // A required modifier dropped while the trigger is held:
                    // the combo is no longer down.
                    if !down, triggerHeld {
                        triggerHeld = false
                        self.onStop()
                    }
                    continue
                }
                guard UInt32(code) == self.keyCode else { continue }
                if event.value == 1 {
                    if modsSatisfied() {
                        triggerHeld = true
                        _ = self.onStart()
                    }
                } else if event.value == 0, triggerHeld {
                    triggerHeld = false
                    self.onStop()
                }
                // value == 2: autorepeat — ignore.
            }
        }
        thread.name = "trnscrb-ptt-linux"
        thread.start()
        self.thread = thread

        // Scan for a better event device in the background.  If the
        // configured device already has EV_KEY activity we keep it.
        // Otherwise we switch to whichever event node is actually
        // receiving key events.
        let scanThread = Thread { [weak self] in
            guard let self else { return }
            // Quick pre-flight on the configured device (1 s budget).
            var event = InputEvent(seconds: 0, microseconds: 0, type: 0, code: 0, value: 0)
            let size = MemoryLayout<InputEvent>.size
            let start = Date().timeIntervalSince1970
            while Date().timeIntervalSince1970 - start < 1.0 {
                let n = read(self.fd, &event, size)
                if n == size, event.type == EV_KEY {
                    TrnscrbLog.shared.info(
                        "PTT: configured device \(self.devicePath) has EV_KEY activity")
                    return
                }
                usleep(50_000)
            }
            // No activity on configured device — scan all event nodes.
            let key = self.keyCode
            let modSet: Set<UInt16> = {
                var s: Set<UInt16> = []
                for entry in LinuxPTTMonitor.modBitGroups where (self.mods & entry.bit) != 0 {
                    for c in entry.codes { s.insert(UInt16(c)) }
                }
                return s
            }()
            let candidates: Set<UInt16> = modSet.union(
                key < 256 ? [UInt16(key)] : [])
            guard let entries = try? FileManager.default
                .contentsOfDirectory(atPath: "/dev/input") else { return }

            for name in entries.sorted() where name.hasPrefix("event") {
                let path = "/dev/input/\(name)"
                guard FileManager.default.isReadableFile(atPath: path) else { continue }
                let devFd = open(path, O_RDONLY | O_NONBLOCK)
                guard devFd >= 0 else { continue }

                var scanEvent = InputEvent(
                    seconds: 0, microseconds: 0, type: 0, code: 0, value: 0)
                let scanStart = Date().timeIntervalSince1970
                var found = false
                while Date().timeIntervalSince1970 - scanStart < 0.5 {
                    let n = read(devFd, &scanEvent, size)
                    if n != size { usleep(5_000); continue }
                    if scanEvent.type == EV_KEY,
                       candidates.contains(UInt16(scanEvent.code)) {
                        found = true
                        break
                    }
                }
                close(devFd)
                if found {
                    let oldFd = self.readFd
                    TrnscrbLog.shared.info(
                        "PTT: switching from fd \(oldFd) to fd \(devFd) (\(path))")
                    self.readFd = devFd
                    if oldFd >= 0, oldFd != devFd { close(oldFd) }
                    return
                }
            }
            TrnscrbLog.shared.info(
                "PTT: scan complete, no better device (reading from fd \(self.readFd))")
        }
        scanThread.name = "trnscrb-ptt-scan"
        scanThread.start()
        self.scanThread = scanThread
        return true
    }

    public func stop() {
        running = false
        if readFd >= 0 { close(readFd); readFd = -1 }
        if fd >= 0 { close(fd); fd = -1 }
        thread = nil
        scanThread = nil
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

    /// Parse a "ctrl+shift+k" style combo into (evdev key code, modifier
    /// bits). Plain "k" is a bare single-key PTT (legacy behaviour).
    public static func parseCombo(_ combo: String) -> (key: UInt32, mods: UInt32)? {
        var mods: UInt32 = 0
        var key = ""
        for part in combo.lowercased().split(separator: "+") {
            switch part.trimmingCharacters(in: .whitespaces) {
            case "ctrl":            mods |= MOD_CTRL
            case "shift":           mods |= MOD_SHIFT
            case "alt", "option":   mods |= MOD_ALT
            case "super", "meta", "cmd", "win": mods |= MOD_SUPER
            default: key = part.trimmingCharacters(in: .whitespaces)
            }
        }
        guard !key.isEmpty, let code = evdevKeyCode(name: key) else { return nil }
        return (UInt32(code), mods)
    }

    /// evdev key code for a key name: letters, digits, f-keys, common symbols.
    public static func evdevKeyCode(name: String) -> UInt16? {
        if name.count == 1, let c = name.first, c.isLetter {
            return UInt16(29 + c.asciiValue! - 96) // KEY_A = 30
        }
        if name.count == 1, let c = name.first, c.isNumber, c != "0" {
            return UInt16(1 + c.wholeNumberValue!) // KEY_1 = 2
        }
        switch name {
        case "0":                return 11
        case "f1":  return 1;   case "f2":  return 2;   case "f3":  return 3
        case "f4":  return 4;   case "f5":  return 5;   case "f6":  return 6
        case "f7":  return 7;   case "f8":  return 8;   case "f9":  return 9
        case "f10": return 10
        case "f11": return 87;  case "f12": return 88
        case "f13": return 100; case "f14": return 101; case "f15": return 102
        case "space":             return 57
        case "enter", "return":   return 28
        case "tab":               return 15
        case "escape", "esc":     return 1
        case "backspace":         return 14
        case "insert":            return 115
        case "up":    return 103;  case "down":  return 116
        case "left":  return 105;  case "right": return 106
        case "comma", ",":        return 51
        case "period", ".":       return 52
        case "semicolon", ";":    return 46
        case "quote", "'":        return 47
        case "slash", "/":        return 53
        case "backslash", "\\":   return 73
        case "bracketleft", "[":  return 26
        case "bracketright", "]": return 27
        case "minus", "-":        return 20
        case "equal", "=":        return 21
        case "grave", "`":        return 41
        default:                  return nil
        }
    }

    /// Return the name of an evdev key code (e.g. KEY_K for 40).
    public static func evdevKeyName(_ code: UInt32) -> String {
        switch code {
        case 1: return "esc"; case 2: return "1"; case 3: return "2"; case 4: return "3"
        case 5: return "4"; case 6: return "5"; case 7: return "6"; case 8: return "7"
        case 9: return "8"; case 10: return "9"; case 11: return "0"; case 12: return "minus"
        case 13: return "equal"; case 14: return "backspace"; case 15: return "tab"
        case 16: return "q"; case 17: return "w"; case 18: return "e"; case 19: return "r"
        case 20: return "t"; case 21: return "y"; case 22: return "u"; case 23: return "i"
        case 24: return "o"; case 25: return "p"; case 26: return "bracketleft"
        case 27: return "bracketright"; case 28: return "return"; case 29: return "ctrl"
        case 30: return "a"; case 31: return "s"; case 32: return "d"; case 33: return "f"
        case 34: return "g"; case 35: return "h"; case 36: return "j"; case 37: return "k"
        case 38: return "l"; case 39: return "semicolon"; case 40: return "quote"
        case 41: return "grave"; case 42: return "shift"; case 43: return "backslash"
        case 44: return "z"; case 45: return "x"; case 46: return "c"; case 47: return "v"
        case 48: return "b"; case 49: return "n"; case 50: return "m"; case 51: return "comma"
        case 52: return "period"; case 53: return "slash"; case 54: return "shift";
        case 55: return "KP"; case 56: return "alt"; case 57: return "space";
        case 96: return "capslock"; case 100: return "f13"; case 101: return "f14"
        case 102: return "f15"; case 103: return "up"; case 105: return "leftalt"
        case 106: return "right"; case 108: return "rightalt"; case 115: return "insert"
        case 116: return "down"; case 133: return "super"; case 134: return "super"
        case 165: return "rctrl"; case 176: return "kp_equal"; case 217: return "rctrl"
        default: return "key\(code)"
        }
    }

    // MARK: - Device scanning

    /// Open a device, read briefly, return true if any EV_KEY events seen.
    private func scanForKeyEvents(timeoutMs: Int) throws -> Bool {
        var event = InputEvent(seconds: 0, microseconds: 0, type: 0, code: 0, value: 0)
        let size = MemoryLayout<InputEvent>.size
        var haveKeys = false
        let start = Date().timeIntervalSince1970
        let timeout = TimeInterval(timeoutMs) / 1000.0

        while Date().timeIntervalSince1970 - start < timeout {
            let n = read(fd, &event, size)
            if n != size { usleep(5000); continue }
            if event.type == EV_KEY { haveKeys = true; break }
        }
        return haveKeys
    }

    /// Scan all event nodes for EV_KEY events and return the first fd that has
    /// activity. Skips the already-open device fd and returns nil if none found.
    private static func scanAllDevicesForKeys(_ keyCode: UInt32,
                                               mods: UInt32,
                                               keyName: String) -> Int32? {
        guard let entries = try? FileManager.default.contentsOfDirectory(atPath: "/dev/input")
        else { return nil }

        let modSet: Set<UInt16> = {
            var s: Set<UInt16> = []
            for entry in modCodes { s.insert(entry.code) }
            return s
        }()

        let candidates: Set<UInt16> = modSet.union(
            keyCode < 256 ? [UInt16(keyCode)] : [])

        for name in entries.sorted() where name.hasPrefix("event") {
            let path = "/dev/input/\(name)"
            guard FileManager.default.isReadableFile(atPath: path) else { continue }
            let devFd = open(path, O_RDONLY | O_NONBLOCK)
            guard devFd >= 0 else { continue }

            var event = InputEvent(seconds: 0, microseconds: 0, type: 0, code: 0, value: 0)
            let size = MemoryLayout<InputEvent>.size
            let start = Date().timeIntervalSince1970
            let timeout = 0.5
            var haveKeys = false

            while Date().timeIntervalSince1970 - start < timeout {
                let n = read(devFd, &event, size)
                if n != size { usleep(5000); continue }
                if event.type == EV_KEY, candidates.contains(UInt16(event.code)) {
                    haveKeys = true
                    break
                }
            }
            close(devFd)
            if haveKeys { return devFd }
        }
        return nil
    }
}

/// Clipboard paste / typing into the focused window on Linux.
///
/// Runs on a background queue through `system(3)`, not `Process`:
/// `Process.waitUntilExit` deadlocks on this target (observed under a
/// systemd user service — the child exits, sits unreaped as a zombie, and
/// the waiter parks in a futex forever), and a wedge there blocks the
/// engine's state machine. `system` reaps at the C level and the whole
/// thing is fire-and-forget, so a stuck compositor can never hold
/// dictation hostage. Each tool is wrapped in `timeout` for good measure.
public enum LinuxInjector {
    @discardableResult
    public static func paste(_ text: String) -> Bool {
        guard !text.isEmpty else { return false }
        DispatchQueue.global(qos: .userInitiated).async {
            let tmp = URL(fileURLWithPath: pasteTempPath())
            do {
                try text.data(using: .utf8)!.write(to: tmp, options: .atomic)
            } catch {
                TrnscrbLog.shared.error("Injector: cannot stage text: \(error)")
                return
            }
            defer { try? FileManager.default.removeItem(at: tmp) }

            let clip = shell(
                "if command -v wl-copy >/dev/null 2>&1; then timeout 5 wl-copy < \(q(tmp.path)) 2>/dev/null; "
                + "elif command -v xclip >/dev/null 2>&1; then timeout 5 xclip -selection clipboard < \(q(tmp.path)) 2>/dev/null; "
                + "else exit 1; fi")
            if clip {
                TrnscrbLog.shared.info("Injector: clipboard set")
            } else {
                TrnscrbLog.shared.warning("Injector: clipboard failed (no wl-copy/xclip, or timed out)")
            }
            let keys = shell(
                "if command -v ydotool >/dev/null 2>&1; then timeout 5 ydotool key 29:1 47:1 47:0 29:0; "
                + "elif command -v wtype >/dev/null 2>&1; then timeout 5 wtype -M ctrl -k v -m ctrl; "
                + "else exit 1; fi")
            if keys {
                TrnscrbLog.shared.info("Injector: paste keystroke sent")
            } else {
                TrnscrbLog.shared.warning("Injector: keystroke failed (no ydotool/wtype, or timed out)")
            }
        }
        return true
    }

    /// Clipboard-only variant (shells that deliver text themselves).
    @discardableResult
    public static func setClipboard(_ text: String) -> Bool {
        guard !text.isEmpty else { return false }
        let tmp = URL(fileURLWithPath: pasteTempPath())
        do {
            try text.data(using: .utf8)!.write(to: tmp, options: .atomic)
        } catch {
            return false
        }
        defer { try? FileManager.default.removeItem(at: tmp) }
        return shell(
            "if command -v wl-copy >/dev/null 2>&1; then timeout 5 wl-copy < \(q(tmp.path)) 2>/dev/null; "
            + "elif command -v xclip >/dev/null 2>&1; then timeout 5 xclip -selection clipboard < \(q(tmp.path)) 2>/dev/null; "
            + "else exit 1; fi")
    }

    /// `system(3)` fork+exec+wait: reaps at the C level, so no zombies and
    /// no Swift semaphore to lose. Blocks the calling thread only.
    private static func shell(_ script: String) -> Bool {
        script.withCString { c in system(c) == 0 }
    }

    private static func pasteTempPath() -> String {
        let dir = ProcessInfo.processInfo.environment["XDG_RUNTIME_DIR"]
            ?? NSTemporaryDirectory()
        return "\(dir)/trnscrb-paste-\(getpid()).txt"
    }

    private static func q(_ s: String) -> String {
        "'" + s.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }
}
#endif
