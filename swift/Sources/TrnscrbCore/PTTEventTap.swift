#if os(macOS)
import Foundation
import CoreGraphics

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

// MARK: - EventTap (legacy SDK API)

#if compiler(<5.10)
/// A listen-only CGEvent tap delivering keyboard events to a callback.
public final class EventTap: @unchecked Sendable {
    private let callback: PTTCallback
    public let onFlagsChanged: ((UInt32) -> Void)?
    public var active: Bool { _active }
    public var disabledReason: String { _disabledReason }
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

    public func start() -> Bool {
        _callbackLock.lock()
        guard let cb = _callback else {
            _callbackLock.unlock()
            return false
        }
        _callbackLock.unlock()
        guard _active else { return true }

        let keyMask: CGEventMask = (1 << CGEventType.keyDown.rawValue)
            | (1 << CGEventType.keyUp.rawValue)
            | (1 << CGEventType.flagsChanged.rawValue)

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

        guard let tap else { return false }
        self._tap = tap

        let source = CFMachPortCreateRunLoopSource(nil, tap, 0)
        guard let source else { return false }
        self._runLoopSource = source

        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)

        _active = true
        _disabledReason = ""
        return true
    }

    private func _handleEvent(_ event: CGEvent) -> CGEventTapCallout? {
        guard let type = event.type else { return nil }
        switch type {
        case .flagsChanged:
            guard let flags = event.getIntegerValueField(.keyboardEventFlags) else { return nil }
            _flagsLock.lock(); _modifierFlags = flags; _flagsLock.unlock()
            onFlagsChanged?(flags)
            return nil
        case .keyDown:
            guard let code = event.getIntegerValueField(.keyboardEventKeyCode) else { return nil }
            guard let flags = event.getIntegerValueField(.keyboardEventFlags) else { return nil }
            guard let autorepeat = event.getIntegerValueField(.keyboardEventAutorepeat) else { return nil }
            let effective = effectiveFlags(eventFlags: flags, trackedFlags: _modifierFlags)
            _callbackLock.lock(); let cb = _callback; _callbackLock.unlock()
            cb?("down", code, effective, autorepeat != 0)
            return nil
        case .keyUp:
            guard let code = event.getIntegerValueField(.keyboardEventKeyCode) else { return nil }
            guard let flags = event.getIntegerValueField(.keyboardEventFlags) else { return nil }
            _callbackLock.lock(); let cb = _callback; _callbackLock.unlock()
            cb?("up", code, flags, false)
            return nil
        default:
            return nil
        }
    }

    public func stop() {
        _callbackLock.lock(); _callback = nil; _callbackLock.unlock()
        guard _active else { return }
        if let tap = _tap { CGEvent.tapEnable(tap: tap, enable: false) }
        if let source = _runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
        }
        _tap = nil; _runLoopSource = nil
        _active = false; _disabledReason = ""
        _flagsLock.lock(); _modifierFlags = 0; _flagsLock.unlock()
    }
}
#endif

// MARK: - EventTap (SDK 27.0+ / Swift 5.10+ API)

#if compiler(>=5.10)
/// A listen-only CGEvent tap delivering keyboard events to a callback.
public final class EventTap: @unchecked Sendable {
    private let callback: PTTCallback
    public let onFlagsChanged: ((UInt32) -> Void)?
    public var active: Bool { _active }
    public var disabledReason: String { _disabledReason }
    public var modifierFlags: UInt32 {
        get { _flagsLock.lock(); defer { _flagsLock.unlock() }; return _modifierFlags }
    }

    private var _tap: CGEventTapProxy?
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

    public func start() -> Bool {
        _callbackLock.lock()
        guard let cb = _callback else {
            _callbackLock.unlock()
            return false
        }
        _callbackLock.unlock()
        guard _active else { return true }

        let keyMask: CGEventMask = (1 << CGEventType.keyDown.rawValue)
            | (1 << CGEventType.keyUp.rawValue)
            | (1 << CGEventType.flagsChanged.rawValue)

        let tap = CGEvent.tapCreate(
            tap: .session,
            at: .headInsertEventTap,
            options: .listenOnly,
            eventsOfInterest: keyMask,
            callback: { _, _, proxy, event in
                self._handleEvent(proxy, event)
            },
            userInfo: nil
        )

        guard let tap else { return false }
        self._tap = tap

        let source = CFMachPortCreateRunLoopSource(nil, tap, 0)
        guard let source else { return false }
        self._runLoopSource = source

        CFRunLoopAddSource(CFRunLoopGetMain(), source, .commonModes)
        CGEvent.tapEnable(tap: tap, enable: true)

        _active = true
        _disabledReason = ""
        return true
    }

    private func _handleEvent(_ proxy: CGEventTapProxy, _ event: CGEvent) -> CGEvent? {
        guard let type = event.type else { return event }
        switch type {
        case .flagsChanged:
            guard let flags = event.getIntegerValueField(.keyboardEventFlags) else { return event }
            _flagsLock.lock(); _modifierFlags = flags; _flagsLock.unlock()
            onFlagsChanged?(flags)
            return event
        case .keyDown:
            guard let code = event.getIntegerValueField(.keyboardEventKeyCode) else { return event }
            guard let flags = event.getIntegerValueField(.keyboardEventFlags) else { return event }
            guard let autorepeat = event.getIntegerValueField(.keyboardEventAutorepeat) else { return event }
            let effective = effectiveFlags(eventFlags: flags, trackedFlags: _modifierFlags)
            _callbackLock.lock(); let cb = _callback; _callbackLock.unlock()
            cb?("down", code, effective, autorepeat != 0)
            return event
        case .keyUp:
            guard let code = event.getIntegerValueField(.keyboardEventKeyCode) else { return event }
            guard let flags = event.getIntegerValueField(.keyboardEventFlags) else { return event }
            _callbackLock.lock(); let cb = _callback; _callbackLock.unlock()
            cb?("up", code, flags, false)
            return event
        default:
            return event
        }
    }

    public func stop() {
        _callbackLock.lock(); _callback = nil; _callbackLock.unlock()
        guard _active else { return }
        if let tap = _tap { CGEvent.tapEnable(tap: tap, enable: false) }
        if let source = _runLoopSource {
            CFRunLoopRemoveSource(CFRunLoopGetMain(), source, .commonModes)
        }
        _tap = nil; _runLoopSource = nil
        _active = false; _disabledReason = ""
        _flagsLock.lock(); _modifierFlags = 0; _flagsLock.unlock()
    }
}
#endif

// MARK: - PTT Monitor

/// Hold the configured combo to dictate; release to stop and paste.
public final class PTTMonitor: @unchecked Sendable {
    public let key: PTTKey
    public var state: PTTState
    public var active: Bool { _tap?.active ?? false }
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

    public func start() -> Bool { _tap.start() }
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
            let shouldStop = handleKeyUp(state: state, code: code)
            if shouldStop { _onStop() }
        }
        if code == key.keyCode {
            _lastEvent = (Date().timeIntervalSince1970, state.started)
        }
    }

    private func _onFlagsChanged(flags: UInt32) {
        guard state.pending && !state.holding else { return }
        let matched = handleKeyDown(state: state, code: key.keyCode, flags: flags)
        if matched {
            let ok = _onStart()
            confirmStart(state: state, ok: ok)
        }
    }
}

// MARK: - PTT Key Capture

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
    public func start() -> Bool { _tap.start() }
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
        if _capsHeld { mods |= FLAG_CAPS_LOCK }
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