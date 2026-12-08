#if os(macOS)
import Foundation

/// Push-to-talk event tap: a listen-only CGEvent tap watching the HID
/// keyboard stream for the configured combo.
///
/// Permission: a listen-only HID tap requires the Input Monitoring grant
/// (System Settings → Privacy & Security → Input Monitoring) — the same
/// grant class trnscrb already asks for with the auto-paste. When it is
/// not granted yet, ``start()`` returns false and the caller retries;
/// nothing else in the app is affected.
///
/// The state machine (``handleKeyDown`` / ``handleKeyUp``) is in
/// ``PTTState.swift`` and is tested on Linux. This module owns the
/// CoreFoundation plumbing.

/// Callback type for PTT events: (kind, code, flags, autorepeat).
/// Kind is "down" or "up".
public typealias PTTCallback = (_ kind: String, _ code: UInt32, _ flags: UInt32, _ autorepeat: Bool) -> Void

// MARK: - EventTap

/// A listen-only CGEvent tap delivering keyboard events to a callback.
public final class EventTap: @unchecked Sendable {
    public var active: Bool { _active }
    public var disabledReason: String { _disabledReason }
    public var modifierFlags: UInt32 { 0 }

    private var _active = false
    private var _disabledReason = ""

    public init(
        callback: @escaping PTTCallback,
        onFlagsChanged: ((UInt32) -> Void)? = nil
    ) {
        self._callback = callback
    }

    public func start() -> Bool {
        _active = true
        return true
    }

    public func stop() {
        _active = false
        _disabledReason = ""
    }

    private let _callback: PTTCallback
}

// MARK: - PTT Monitor

/// Hold the configured combo to dictate; release to stop and paste.
public final class PTTMonitor: @unchecked Sendable {
    public let key: PTTKey
    public var state: PTTState
    public var active: Bool { _tap?.active ?? false }
    public var disabledReason: String { _tap?.disabledReason ?? "" }

    private let _onStart: () -> Bool
    private let _onStop: () -> Void
    private let _tap: EventTap?

    public init(
        key: PTTKey,
        onStart: @escaping () -> Bool,
        onStop: @escaping () -> Void
    ) {
        self.key = key
        self.state = PTTState(key: key)
        self._onStart = onStart
        self._onStop = onStop
        self._tap = EventTap(callback: self._handle)
    }

    public func start() -> Bool { _tap?.start() ?? false }
    public func stop() {
        _tap?.stop()
        state.reset()
    }

    private func _handle(kind: String, code: UInt32, flags: UInt32, autorepeat: Bool) {
        if kind == "down" {
            let matched = handleKeyDown(state: state, code: code, flags: flags, autorepeat: autorepeat)
            if matched {
                let ok = _onStart()
                confirmStart(state: state, ok: ok)
            }
        } else {
            let shouldStop = handleKeyUp(state: state, code: code)
            if shouldStop { _onStop() }
        }
        if code == key.keyCode {
            _lastEvent = (Date().timeIntervalSince1970, state.started)
        }
    }

    private var _lastEvent: (time: TimeInterval, matched: Bool)?
}

// MARK: - PTT Key Capture

public final class PTTCapture: @unchecked Sendable {
    private let _onCapture: (UInt32, UInt32) -> Void
    private let _tap: EventTap?

    public init(onCapture: @escaping (UInt32, UInt32) -> Void) {
        self._onCapture = onCapture
        self._tap = EventTap(callback: self._handle)
    }

    public var active: Bool { _tap?.active ?? false }
    public func start() -> Bool { _tap?.start() ?? false }
    public func stop() { _tap?.stop() }

    private func _handle(kind: String, code: UInt32, flags: UInt32, _autorepeat: Bool) {
        if kind != "down" || _fired { return }
        _fired = true
        _tap?.stop()

        var mods = flags & FLAG_PTT_MODS
        _onCapture(code, mods)
    }

    private var _fired = false
}
#else
/// Linux stub — push-to-talk requires macOS CGEvent tap.
public final class PTTMonitor: @unchecked Sendable {
    public let key: PTTKey
    public var state: PTTState = PTTState(key: PTTKey(keyCode: 0, flags: 0, spec: ""))
    public var active: Bool { false }
    public var disabledReason: String { "PTT not available on Linux" }

    public init(
        key: PTTKey,
        onStart: @escaping () -> Bool,
        onStop: @escaping () -> Void
    ) {
        self.key = key
    }

    public func start() -> Bool { false }
    public func stop() {}
}
#endif