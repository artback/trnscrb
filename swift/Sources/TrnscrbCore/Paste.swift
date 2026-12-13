import Foundation

#if os(macOS)
import ApplicationServices
import CoreGraphics

/// Posting a keystroke into whatever app has focus.
///
/// Dictation is only useful if the words land where the cursor is — copying
/// to the clipboard is the fallback, not the feature. This needs the
/// Accessibility grant; without it `CGEvent.post` succeeds but nothing
/// reaches the target app, so callers must check `isTrusted()`.
public enum Paste {
    /// Whether this process may post synthetic keystrokes.
    public static func isTrusted() -> Bool {
        AXIsProcessTrusted()
    }

    /// Ask macOS to show the Accessibility prompt (once per app launch).
    @discardableResult
    public static func requestTrust() -> Bool {
        let key = kAXTrustedCheckOptionPrompt.takeUnretainedValue() as String
        let options = [key: true] as CFDictionary
        return AXIsProcessTrustedWithOptions(options)
    }

    /// Send ⌘V to the focused app. Returns false when it cannot be posted.
    @discardableResult
    public static func sendCommandV() -> Bool {
        guard isTrusted() else { return false }
        guard let source = CGEventSource(stateID: .combinedSessionState),
              let down = CGEvent(keyboardEventSource: source, virtualKey: 9, keyDown: true),
              let up = CGEvent(keyboardEventSource: source, virtualKey: 9, keyDown: false)
        else { return false }

        down.flags = .maskCommand
        up.flags = .maskCommand
        down.post(tap: .cgAnnotatedSessionEventTap)
        usleep(30_000)
        up.post(tap: .cgAnnotatedSessionEventTap)
        return true
    }
}
#else
public enum Paste {
    public static func isTrusted() -> Bool { false }
    @discardableResult public static func requestTrust() -> Bool { false }
    @discardableResult public static func sendCommandV() -> Bool { false }
}
#endif
