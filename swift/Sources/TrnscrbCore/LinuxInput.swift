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
    private var running = false
    private var fd: Int32 = -1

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
        running = true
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
                let n = read(self.fd, &event, size)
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

    private static let letterKeyCodes: [Character: UInt16] = [
        "q": 16, "w": 17, "e": 18, "r": 19, "t": 20, "y": 21, "u": 22,
        "i": 23, "o": 24, "p": 25,
        "a": 30, "s": 31, "d": 32, "f": 33, "g": 34, "h": 35, "j": 36,
        "k": 37, "l": 38,
        "z": 44, "x": 45, "c": 46, "v": 47, "b": 48, "n": 49, "m": 50,
    ]

    /// evdev key code for a key name: letters, digits, f-keys, common symbols.
    public static func evdevKeyCode(name: String) -> UInt16? {
        if name.count == 1, let c = name.first {
            if let code = letterKeyCodes[c] { return code }
            if let n = c.wholeNumberValue, n != 0 { return UInt16(1 + n) }
        }
        switch name {
        case "0":                return 11
        case "f1":  return 1;   case "f2":  return 2;   case "f3":  return 3
        case "f4":  return 4;   case "f5":  return 5;   case "f6":  return 6
        case "f7":  return 7;   case "f8":  return 8;   case "f9":  return 9
        case "f10": return 10
        case "f11": return 87;  case "f12": return 88
        case "f13": return 104; case "f14": return 105; case "f15": return 106
        case "space":             return 57
        case "enter", "return":   return 28
        case "tab":               return 15
        case "escape", "esc":     return 1
        case "backspace":         return 14
        case "insert":            return 110
        case "delete", "del":     return 111
        case "up":    return 103;  case "down":  return 108
        case "left":  return 105;  case "right": return 106
        case "comma", ",":        return 51
        case "period", ".":       return 52
        case "semicolon", ";":    return 39
        case "quote", "apostrophe", "'": return 40
        case "slash", "/":        return 53
        case "backslash", "\\":   return 43
        case "bracketleft", "[":  return 26
        case "bracketright", "]": return 27
        case "minus", "-":        return 12
        case "equal", "=":        return 13
        case "grave", "`":        return 41
        default:                  return nil
        }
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
                "if command -v wl-copy >/dev/null 2>&1; then timeout 5 wl-copy --paste-once < \(q(tmp.path)) 2>/dev/null; "
                + "elif command -v xclip >/dev/null 2>&1; then timeout 5 xclip -selection clipboard -loops 1 < \(q(tmp.path)) 2>/dev/null; "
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
