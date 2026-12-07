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

import CoreGraphics

/// Callback type for PTT events: (kind, code, flags, autorepeat).
/// Kind is "down" or "up".
public typealias PTTCallback = (_ kind: String, _ code: UInt32, _ flags: UInt32, _ autorepeat: Bool) -> Void

/// A listen-only CGEvent tap delivering keyboard events to a callback.
///
/// Also tracks the live modifier state from `kCGEventFlagsChanged`
/// (stored in ``modifierFlags``): a key-down's own flag snapshot can be
/// stale — a fast modifier-then-key press can land before the window
/// server merges the held modifiers into the event. Key downs are
/// delivered to the callback with the tracked state ORed in.
public final class EventTap: @unchecked Sendable {
    /// Callback invoked on the main run loop for each relevant event.
    private let callback: PTTCallback

    /// Called on the main run loop when modifier flags change.
    public let onFlagsChanged: ((UInt32) -> Void)?

    /// Whether the tap is currently armed and delivering events.
    public var active: Bool { _active }

    /// Why the system disabled the tap (``""`` while it is enabled).
    public var disabledReason: String { _disabledReason }

    /// Live modifier state tracked from flagsChanged events.
    public var modifierFlags: UInt32 {
        get { _flagsLock.lock(); defer { _flagsLock.unlock() }; return _modifierFlags }
    }

    private var _tap: CGEventTap?
    private var _runLoopSource: CFRunLoopSource?
    private var _active = false
    private var _disabledReason = ""
    private var _modifierFlags: UInt32 = 0
    private let _flagsLock = NSLock()

    private let _callbackLock = NSLock()
    private var _callback: PTTCallback?

    public init(callback: @escaping PTTCallback, onFlagsChanged: ((UInt32) -> Void)? = nil) {
        self.callback = callback
        self.onFlagsChanged = onFlagsChanged
        self._callback = callback
    }

    /// Create and arm the tap. False when it cannot be created
    /// (Input Monitoring grant not yet given).
    public func start() -> Bool {
        _callbackLock.lock()
        guard let cb = _callback else {
            _callbackLock.unlock()
            return false
        }
        _callbackLock.unlock()

        guard _active else { return true }

        // Key event masks for keyboard events + flagsChanged.
        let keyMask: CGEventMask = (1 << CGEventType.keyDown.rawValue)
            | (1 << CGEventType.keyUp.rawValue)
            | (1 << CGEventType.flagsChanged.rawValue)

        // Create the event tap (listen-only, session-wide).
        let tap = CGEvent.tapCreate(
            tap: .session,
            at: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: keyMask,
            callback: { _, _, event, _ in
                self._handleEvent(event)
            },
            userInfo: nil
        )

        guard let tap else {
            // Grant missing (macOS asks on first tap).
            return false
        }

        self._tap = tap

        // Create run loop source.
        let source = CFMachPortCreateRunLoopSource(nil, tap, 0)
        guard let source else {
            return false
        }

        self._runLoopSource = source

        // Add to main run loop.
        CFRunLoopAddSource(
            CFRunLoopGetMain(),
            source,
            .commonModes
        )

        // Enable the tap.
        CGEvent.tapEnable(tap: tap, enable: true)

        _active = true
        _disabledReason = ""

        return true
    }

    private func _handleEvent(_ event: CGEvent) -> CGEventTapCallout? {
        guard let type = event.type else { return nil }

        switch type {
        case .flagsChanged:
            // Live modifier state — the authoritative state.
            guard let flags = event.getIntegerValueField(.keyboardEventFlags) else { return nil }
            _flagsLock.lock()
            _modifierFlags = flags
            _flagsLock.unlock()
            onFlagsChanged?(flags)
            return nil

        case .keyDown:
            guard let code = event.getIntegerValueField(.keyboardEventKeyCode) else { return nil }
            guard let flags = event.getIntegerValueField(.keyboardEventFlags) else { return nil }
            guard let autorepeat = event.getIntegerValueField(.keyboardEventAutorepeat) else { return nil }

            let effective = effectiveFlags(eventFlags: flags, trackedFlags: _modifierFlags)

            _callbackLock.lock()
            let cb = _callback
            _callbackLock.unlock()
            cb?("down", code, effective, autorepeat != 0)
            return nil

        case .keyUp:
            guard let code = event.getIntegerValueField(.keyboardEventKeyCode) else { return nil }
            guard let flags = event.getIntegerValueField(.keyboardEventFlags) else { return nil }
            _callbackLock.lock()
            let cb = _callback
            _callbackLock.unlock()
            cb?("up", code, flags, false)
            return nil

        default:
            return nil
        }
    }

    /// Tear the tap down. Idempotent.
    public func stop() {
        _callbackLock.lock()
        _callback = nil
        _callbackLock.unlock()

        guard _active else { return }

        if let tap = _tap {
            CGEvent.tapEnable(tap: tap, enable: false)
        }

        if let source = _runLoopSource {
            CFRunLoopRemoveSource(
                CFRunLoopGetMain(),
                source,
                .commonModes
            )
        }

        _tap = nil
        _runLoopSource = nil
        _active = false
        _disabledReason = ""
        _flagsLock.lock()
        _modifierFlags = 0
        _flagsLock.unlock()
    }
}

// MARK: - PTT Monitor

/// Hold the configured combo to dictate; release to stop and paste.
///
/// ``onStart`` must return true when the dictation actually began (the
/// release then stops it) and false when it was refused (dictation or a
/// meeting already running), in which case the release stops nothing.
public final class PTTMonitor: @unchecked Sendable {
    /// The PTT key combo this monitor is tracking.
    public let key: PTTKey
    /// The current PTT state.
    public var state: PTTState
    /// Whether the tap is armed and delivering events.
    public var active: Bool { _tap?.active ?? false }
    /// Why the system disabled the tap.
    public var disabledReason: String { _tap?.disabledReason ?? "" }

    private let _onStart: () -> Bool
    private let _onStop: () -> Void
    private let _tap: EventTap
    private var _lastEvent: (time: TimeInterval, matched: Bool)?

    public init(
        key: PTTKey,
        onStart: @escaping () -> Bool,
        onStop: @escaping () -> Void
    ) {
        self.key = key
        self.state = PTTState(key: key)
        self._onStart = onStart
        self._onStop = onStop
        self._tap = EventTap(
            callback: self._handle,
            onFlagsChanged: self._onFlagsChanged
        )
    }

    /// Start the event tap. False when the Input Monitoring grant is missing.
    public func start() -> Bool {
        _tap.start()
    }

    /// Stop the event tap.
    public func stop() {
        _tap.stop()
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
            // "up"
            let shouldStop = handleKeyUp(state: state, code: code)
            if shouldStop {
                _onStop()
            }
        }

        if code == key.keyCode {
            _lastEvent = (Date().timeIntervalSince1970, state.started)
        }
    }

    /// Called when modifier flags change (e.g. the user held a modifier
    /// after pressing the PTT key, or vice versa). Re-match the pending
    /// press with the live modifier state.
    private func _onFlagsChanged(flags: UInt32) {
        guard state.pending && !state.holding else { return }

        let matched = handleKeyDown(
            state: state,
            code: key.keyCode,
            flags: flags
        )

        if matched {
            let ok = _onStart()
            confirmStart(state: state, ok: ok)
        }
    }
}

// MARK: - PTT Key Capture

/// One-shot capture of the next key press (the menu bar's "Record PTT Key…" mode).
///
/// Any non-modifier key with optional modifiers counts — modifier-only
/// presses are ignored (the flagsChanged events used to track the live
/// modifier state never fire a capture). ``onCapture`` receives
/// (keyCode, pttMods) on the main run loop and is fired exactly once.
/// The tracked modifier state also repairs a stale key-down snapshot, so a
/// recorded combo keeps the modifiers that were physically held.
///
/// Caps lock is the one "modifier" that does emit a key press (it is a
/// toggle key), so the caps key-down itself never fires the capture — it
/// only opens the window during which a captured combo carries
/// ``FLAG_CAPS_LOCK``.
public final class PTTCapture: @unchecked Sendable {
    private let _onCapture: (UInt32, UInt32) -> Void
    private let _tap: EventTap
    private var _fired = false
    private var _capsHeld = false

    public init(onCapture: @escaping (UInt32, UInt32) -> Void) {
        self._onCapture = onCapture
        self._tap = EventTap(self._handle)
    }

    public var active: Bool { _tap.active }

    /// Start capturing. False when Input Monitoring grant is missing.
    public func start() -> Bool { _tap.start() }

    /// Stop capturing.
    public func stop() { _tap.stop() }

    private func _handle(kind: String, code: UInt32, flags: UInt32, _autorepeat: Bool) {
        if code == CAPS_LOCK_CODE {
            _capsHeld = kind == "down"
            return
        }
        if kind != "down" || _fired { return }
        _fired = true
        _tap.stop()

        var mods = flags & FLAG_PTT_MODS
        if _capsHeld {
            mods |= FLAG_CAPS_LOCK
        }
        _onCapture(code, mods)
    }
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