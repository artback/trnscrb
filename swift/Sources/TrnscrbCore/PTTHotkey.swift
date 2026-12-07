/// Push-to-talk hotkey: key specs, virtual key codes, and display.
///
/// The ``dictation_ptt_key`` setting holds a spec such as ``"ctrl+alt+f8"`` or
/// ``"f8"``. The push-to-talk monitor matches live key events against the
/// parsed (key code, modifier mask) pair. This module is pure — no AppKit,
/// no macOS-specific APIs — so it stays importable on headless CI.
///
/// Key codes are Apple virtual key codes (`kVK_*`), a stable ABI since the
/// early Mac OS X. The table deliberately lists only keys whose codes are
/// trusted; the menu bar's "Record PTT key…" captures whatever the user
/// actually presses, so a spec naming an unsupported key is rejected rather
/// than guessed at.
///
/// Caps lock is a modifier, not a key (`"caps+f8"` is a valid spec; the bare
/// caps-lock key is not). It is the only "modifier" that is really a toggle
/// key: it emits a genuine key-down/key-up pair (`keyCode` = `CAPS_LOCK_CODE`),
/// and the alpha-shift flag bit it leaves in key-event flags *latches* — it
/// reflects "caps lock is on", not "the finger is on caps lock". Matching
/// therefore tracks the physical down/up pair, never the flag bit.

import Foundation

// MARK: - Modifier flags

/// CGEventFlags modifier masks, as exposed by CoreGraphics.
public let FLAG_SHIFT: UInt32 = 1 << 17      // kCGEventFlagMaskShift
public let FLAG_CONTROL: UInt32 = 1 << 18    // kCGEventFlagMaskControl
public let FLAG_OPTION: UInt32 = 1 << 19     // kCGEventFlagMaskAlternate
public let FLAG_COMMAND: UInt32 = 1 << 20    // kCGEventFlagMaskCommand
public let FLAG_CAPS_LOCK: UInt32 = 1 << 16  // kCGEventFlagMaskAlphaShift

/// Modifiers that count as "held" when recording a PTT combo. Shift is
/// deliberately excluded: it is noise in a push-to-talk combo.
public let FLAG_PTT_MODS: UInt32 = FLAG_CONTROL | FLAG_OPTION | FLAG_COMMAND | FLAG_CAPS_LOCK

/// Apple virtual keycode for caps lock (kVK_CapsLock).
public let CAPS_LOCK_CODE: UInt32 = 57

// MARK: - Key code table

/// Apple virtual key codes for the keys a PTT spec may name.
///
/// The letter/digit codes below were verified against the OS's own compiled
/// layout (UCKeyTranslate on com.apple.keylayout.ABC). They deliberately
/// do NOT match the kVK_ANSI_* table circulating in old headers.
public let KEY_CODES: [String: UInt32] = [
    // Function keys
    "f1": 96, "f2": 97, "f3": 98, "f4": 100, "f5": 103,
    "f6": 105, "f7": 106, "f8": 99, "f9": 111, "f10": 109,
    "f11": 108, "f12": 107, "f13": 104, "f14": 115, "f15": 114,
    // ASDF row
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5,
    "z": 6, "x": 7, "c": 8, "v": 9, "b": 11, "l": 37,
    "j": 38, "k": 40,
    // QWERTY row
    "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17,
    "u": 32, "i": 34, "o": 31, "p": 35,
    // Number row
    "1": 18, "2": 19, "3": 20, "4": 21, "5": 23, "6": 22,
    "7": 26, "8": 28, "9": 25, "0": 29,
    // Special keys
    "space": 49, "tab": 48, "return": 36, "enter": 36,
    "escape": 53, "delete": 51,
    "left": 123, "right": 124, "down": 125, "up": 126,
]

// Reverse lookup (first name wins).
private let _CODE_TO_KEY: [UInt32: String] = {
    var map: [UInt32: String] = [:]
    for (name, code) in KEY_CODES {
        if map[code] == nil {
            map[code] = name
        }
    }
    return map
}()

// Modifier name → flag mapping.
private let _MODIFIER_NAMES: [String: UInt32] = [
    "shift": FLAG_SHIFT, "shft": FLAG_SHIFT, "\u{21E7}": FLAG_SHIFT,
    "ctrl": FLAG_CONTROL, "control": FLAG_CONTROL, "\u{2303}": FLAG_CONTROL,
    "alt": FLAG_OPTION, "option": FLAG_OPTION, "opt": FLAG_OPTION,
    "\u{2325}": FLAG_OPTION,
    "cmd": FLAG_COMMAND, "command": FLAG_COMMAND, "meta": FLAG_COMMAND,
    "\u{2318}": FLAG_COMMAND,
    "caps": FLAG_CAPS_LOCK, "capslock": FLAG_CAPS_LOCK,
    "caps lock": FLAG_CAPS_LOCK, "\u{21EA}": FLAG_CAPS_LOCK,
]

// Canonical modifier order for display: ⇪⌃⌥⇧⌘.
private let _CANONICAL_MODS: [(UInt32, String, String)] = [
    (FLAG_CAPS_LOCK, "caps", "\u{21EA}"),
    (FLAG_CONTROL, "ctrl", "\u{2303}"),
    (FLAG_OPTION, "alt", "\u{2325}"),
    (FLAG_SHIFT, "shift", "\u{21E7}"),
    (FLAG_COMMAND, "cmd", "\u{2318}"),
]

// MARK: - PTTKey

/// A parsed push-to-talk combo: a key plus the modifiers it requires.
public struct PTTKey: Sendable, Equatable {
    /// Apple virtual key code for the main key.
    public let keyCode: UInt32
    /// Required modifier mask (CGEventFlags bits); 0 = bare key.
    public let flags: UInt32
    /// Canonical spec, e.g. "ctrl+alt+f8".
    public let spec: String

    /// Display string for menu bar, e.g. "⌃⌥F8".
    public var display: String {
        displaySpec(keyCode: keyCode, flags: flags)
    }
}

// MARK: - Parsing

/// Parse a PTT spec like ``"ctrl+alt+f8"`` into a ``PTTKey``.
///
/// Grammar: zero or more modifier names, then exactly one key name, joined
/// by ``+`` (case-insensitive, spaces ignored). A bare key name ("f8") is
/// a valid spec; a bare modifier is not. The key may also be ``keycode:N``
/// for a raw Apple virtual key code — the record mode stores combos this
/// way when the pressed key is not in the named table. Returns nil for
/// anything else, including an empty spec (the "off" setting).
///
/// ``caps`` is accepted as a modifier ("caps+f8") but never as the key.
public func parsePTTKey(_ spec: String) -> PTTKey? {
    let tokens = spec.split(separator: "+")
        .map { $0.trimmingCharacters(in: .whitespaces).lowercased() }
        .filter { !$0.isEmpty }
    guard !tokens.isEmpty, tokens.count <= 5 else { return nil }

    let keyToken = tokens.last!
    var keyCode: UInt32?
    var keyName: String?

    if let code = KEY_CODES[keyToken] {
        keyCode = code
        keyName = keyToken
    } else if keyToken.hasPrefix("keycode:") {
        let raw = keyToken.split(separator: ":", maxSplits: 1).dropFirst().first
        if let raw, let code = UInt32(raw) {
            if code == CAPS_LOCK_CODE { return nil }
            keyCode = code
            keyName = keyToken
        }
    }
    guard let keyCode, let keyName else { return nil }

    var flags: UInt32 = 0
    for token in tokens.dropLast() {
        guard let flag = _MODIFIER_NAMES[token] else { return nil }
        flags |= flag
    }

    return PTTKey(
        keyCode: keyCode,
        flags: flags,
        spec: canonicalSpec(keyName: keyName, flags: flags)
    )
}

/// Canonical spec string for a key name and modifier mask ("ctrl+alt+f8").
public func canonicalSpec(keyName: String, flags: UInt32) -> String {
    var parts: [String] = []
    for (bit, name, _) in _CANONICAL_MODS where flags & bit != 0 {
        _ = bit
        parts.append(name)
    }
    parts.append(keyName.lowercased())
    return parts.joined(separator: "+")
}

/// The table name for a virtual key code, or nil when unknown.
public func pttKeyName(_ keyCode: UInt32) -> String? {
    _CODE_TO_KEY[keyCode]
}

/// Menu-bar display for a combo: ``⌃⌥F8``; ``key 45`` when the key is
/// not in the table.
public func displaySpec(keyCode: UInt32, flags: UInt32) -> String {
    var symbols = ""
    for (bit, _, sym) in _CANONICAL_MODS where flags & bit != 0 {
        symbols += sym
    }
    let name = _CODE_TO_KEY[keyCode]
    if let name {
        var label = name.titlecased()
        if name.starts(with: "f") && name.dropFirst().allSatisfy(\.isNumber) {
            label = "F" + name.dropFirst()
        }
        if name == "space" {
            label = "Space"
        }
        return symbols + label
    }
    return symbols + "key \(keyCode)"
}

/// Only the modifiers that count toward a PTT combo (shift is noise).
public func pttMods(flags: UInt32) -> UInt32 {
    flags & FLAG_PTT_MODS
}

// MARK: - Helpers

private extension String {
    func titlecased() -> String {
        guard let first = self.first else { return self }
        return String(first).uppercased() + self.dropFirst()
    }
}