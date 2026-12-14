import Foundation

#if os(macOS)
import AppKit
import ApplicationServices
import CoreGraphics

/// Type text at the cursor without touching the clipboard.
///
/// Live dictation needs to insert words while the recogniser revises them,
/// which clipboard-paste cannot do (it would clobber what the user copied).
/// These are synthetic Unicode key events, so they need the Accessibility
/// grant — callers must check `Paste.isTrusted()`.
public enum TextInjector {
    /// Insert `text` at the insertion point.
    @discardableResult
    public static func type(_ text: String) -> Bool {
        guard !text.isEmpty, Paste.isTrusted() else { return false }
        // A single event carries at most 20 UTF-16 units reliably.
        for chunk in stride(from: 0, to: text.utf16.count, by: 20) {
            let start = text.utf16.index(text.utf16.startIndex, offsetBy: chunk)
            let end = text.utf16.index(
                start, offsetBy: min(20, text.utf16.count - chunk))
            let piece = String(text[start..<end])
            guard post(piece) else { return false }
        }
        return true
    }

    /// Paste `text` via the clipboard and ⌘V.
    ///
    /// Synthetic Unicode typing is silently ignored by some apps (Electron and
    /// terminal-backed inputs among them), while a real paste always lands.
    @discardableResult
    public static func paste(_ text: String) -> Bool {
        guard !text.isEmpty, Paste.isTrusted() else { return false }
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(text, forType: .string)
        return Paste.sendCommandV()
    }

    /// The current clipboard string, for restoring after a dictation.
    public static func clipboardText() -> String? {
        NSPasteboard.general.string(forType: .string)
    }

    /// Put `text` back on the clipboard (nil clears it).
    public static func restoreClipboard(_ text: String?) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        if let text { pasteboard.setString(text, forType: .string) }
    }

    /// Send ⌫ `count` times — used to undo the revision of a partial result.
    @discardableResult
    public static func backspace(_ count: Int) -> Bool {
        guard count > 0, Paste.isTrusted() else { return false }
        guard let source = CGEventSource(stateID: .combinedSessionState) else { return false }
        for _ in 0..<count {
            guard let down = CGEvent(keyboardEventSource: source, virtualKey: 51, keyDown: true),
                  let up = CGEvent(keyboardEventSource: source, virtualKey: 51, keyDown: false)
            else { return false }
            down.post(tap: .cgAnnotatedSessionEventTap)
            up.post(tap: .cgAnnotatedSessionEventTap)
        }
        return true
    }

    private static func post(_ text: String) -> Bool {
        guard let source = CGEventSource(stateID: .combinedSessionState),
              let down = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: 0, keyDown: false)
        else { return false }
        var units = Array(text.utf16)
        down.keyboardSetUnicodeString(stringLength: units.count, unicodeString: &units)
        up.keyboardSetUnicodeString(stringLength: units.count, unicodeString: &units)
        down.post(tap: .cgAnnotatedSessionEventTap)
        up.post(tap: .cgAnnotatedSessionEventTap)
        return true
    }
}
#else
public enum TextInjector {
    @discardableResult public static func type(_ text: String) -> Bool { false }
    @discardableResult public static func backspace(_ count: Int) -> Bool { false }
}
#endif
