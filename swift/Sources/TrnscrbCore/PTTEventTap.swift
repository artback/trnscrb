import Foundation

/// One-shot verification that the tap and the combo actually fire.
///
/// Armed by the menu bar when the CLI asks (`trnscrb ptt check`); the next
/// press of the PTT key is verified, never dictated.
public struct PTTSelfTest: Sendable {
    /// Whether the test is still waiting for a press.
    public var armed = false
    /// Unix time after which a press no longer counts.
    public var deadline: TimeInterval = 0
    /// Ties the verdict to the request that armed it.
    public var nonce = ""
    /// `pass`, `modifiers_missing`, `no_event`, or nil while in flight.
    public var result: String?
    public var detail = ""
    public var t: TimeInterval = 0

    public init() {}
    init(armed: Bool, deadline: TimeInterval, nonce: String) {
        self.armed = armed
        self.deadline = deadline
        self.nonce = nonce
    }
}



#if os(macOS)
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

/// Sentinel event types the tap delivers instead of a keyboard event when
/// the system disables it (callback stall, or the user revoked the grant).
private let kTapDisabledByTimeout: UInt64 = 4294967294
private let kTapDisabledByUserInput: UInt64 = 4294967295

// MARK: - EventTap

/// A listen-only CGEvent tap delivering keyboard events to a callback.
///
/// The callback runs on the main run loop (the tap source is installed on
/// it), so callers may touch UI state directly. It must not block: heavy
/// work belongs in a worker thread.
///
/// Also tracks the live modifier state from `kCGEventFlagsChanged`
/// (stored in ``modifierFlags``): a key-down's own flag snapshot can be
/// stale — a fast modifier-then-key press can land before the window
/// server merges the held modifiers into the event. Key downs are
/// delivered to the callback with the tracked state ORed in.
public final class EventTap: @unchecked Sendable {
    /// Called on the main run loop when modifier flags change.
    public let onFlagsChanged: ((UInt32) -> Void)?

    /// Whether the tap is currently armed and delivering events.
    public var active: Bool { _active }

    /// Why the system disabled the tap (``""`` while it is enabled).
    public var disabledReason: String { _disabledReason }

    /// Live modifier state tracked from flagsChanged events.
    public var modifierFlags: UInt32 {
        _flagsLock.lock(); defer { _flagsLock.unlock() }
        return _modifierFlags
    }

    // C truth (CGEvent.h, SDK 27.0): CGEventTapCreate returns
    // CFMachPortRef — the tap IS its mach port. tapEnable and the
    // run-loop source take it directly.
    private var _tap: CFMachPort?
    private var _runLoopSource: CFRunLoopSource?
    private var _active = false
    private var _disabledReason = ""
    private var _modifierFlags: UInt32 = 0
    private let _flagsLock = NSLock()
    /// Unix time of the last event the tap delivered (any type, sentinels
    /// included — a delivered sentinel proves the tap is alive). Main-run-
    /// loop access only, like the callback itself.
    private var _lastEventTime: TimeInterval = 0

    /// Seconds since the tap last delivered an event. 0 while no event
    /// has arrived since arming.
    public var secondsSinceLastEvent: TimeInterval {
        _lastEventTime == 0 ? 0 : Date().timeIntervalSince1970 - _lastEventTime
    }

    private let _callbackLock = NSLock()
    private var _callback: PTTCallback?

    /// C callback trampoline (main run loop).
    ///
    /// The tap callback must be a C function pointer — no captured
    /// context — so the owning EventTap travels via the tap's userInfo
    /// (refcon) and is unwrapped here.
    private static let cCallback: CGEventTapCallBack = { _, type, event, refcon in
        guard let refcon else { return nil }
        let tap = Unmanaged<EventTap>.fromOpaque(refcon).takeUnretainedValue()

        // Decide before handling: a key-up clears `holding`, and the
        // decision to swallow the release depends on the press having
        // matched.
        var swallow = false
        if type == .keyDown || type == .keyUp {
            let code = UInt32(truncatingIfNeeded: event.getIntegerValueField(.keyboardEventKeycode))
            let flags = UInt32(truncatingIfNeeded: event.flags.rawValue)
            swallow = tap.shouldSwallow?(type, code, flags) ?? false
        }

        tap._handleEvent(type, event)

        // A listen-only tap ignores the return value; an intercepting one
        // drops the event when nil is returned.
        return tap.intercepting && swallow ? nil : Unmanaged.passUnretained(event)
    }

    /// When true the tap can modify events (needs the same grant).
    private let intercepting: Bool
    /// Return true to swallow this event before it reaches the app.
    var shouldSwallow: ((CGEventType, UInt32, UInt32) -> Bool)?

    public init(
        callback: @escaping PTTCallback,
        onFlagsChanged: ((UInt32) -> Void)? = nil,
        intercepting: Bool = false
    ) {
        self._callback = callback
        self.onFlagsChanged = onFlagsChanged
        self.intercepting = intercepting
    }

    /// Create and arm the tap. False when it cannot be created
    /// (Input Monitoring grant not yet given).
    public func start() -> Bool {
        guard !_active else { return true }

        _callbackLock.lock()
        let cb = _callback
        _callbackLock.unlock()
        guard cb != nil else { return false }

        // Key event masks for keyboard events + flagsChanged.
        let keyMask: CGEventMask = (1 << CGEventType.keyDown.rawValue)
            | (1 << CGEventType.keyUp.rawValue)
            | (1 << CGEventType.flagsChanged.rawValue)

        // SDK 27.0: location cases strip only the leading k and lowercase the
        // first letter: kCGSessionEventTap -> cgSessionEventTap. C truth
        // (CGEvent.h): CGEventTapCreate returns CFMachPortRef — the tap
        // is the port (discriminator-confirmed: the Swift result type is
        // CFMachPort, so tapEnable and the run-loop source take it
        // directly).
        let refcon = Unmanaged.passUnretained(self).toOpaque()
        let tap = CGEvent.tapCreate(
            tap: .cgSessionEventTap,
            place: .headInsertEventTap,
            options: intercepting ? .defaultTap : .listenOnly,
            eventsOfInterest: keyMask,
            callback: EventTap.cCallback,
            userInfo: refcon
        )
        guard let tap else {
            // Grant missing (macOS asks on first tap).
            return false
        }

        let source = CFMachPortCreateRunLoopSource(nil, tap, 0)
        guard let source else {
            CGEvent.tapEnable(tap: tap, enable: false)
            return false
        }

        self._tap = tap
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

    /// Post a synthetic key-up for virtual key 0 into the session. A live
    /// tap delivers it (the callback fires, updating the last-event time);
    /// a system-disabled one never does. This is the liveness probe for
    /// the dead-tap case the disable sentinel never covers: the tap was
    /// disabled while the run loop was blocked, the sentinel was dropped,
    /// and the tap silently stops delivering.
    ///
    /// The probe is inert to the system and to the focused app — a key-up
    /// for virtual key 0 has no key to release — and it cannot stop a PTT
    /// press, which stops only on the PTT key's own key-up. Delivery is
    /// asynchronous on the main run loop; check ``secondsSinceLastEvent``
    /// after a beat.
    @discardableResult
    public func probe() -> Bool {
        guard _active, _tap != nil else { return false }
        let event = CGEvent(keyboardEventSource: nil, virtualKey: 0, keyDown: false)
        guard let event else { return false }
        event.post(tap: .cghidEventTap)
        return true
    }

    /// One tap event (main run loop). Never blocks: the dictation must
    /// survive any monitor hiccup.
    private func _handleEvent(_ type: CGEventType, _ event: CGEvent) {
        _lastEventTime = Date().timeIntervalSince1970
        // The system disabled the tap (stall or revoked grant): record why
        // and re-enable best-effort. The owner's re-arm loop notices via
        // `disabledReason`; a failed re-arm surfaces as start() == false.
        if type.rawValue == kTapDisabledByTimeout {
            _disabledReason = "timeout"
        } else if type.rawValue == kTapDisabledByUserInput {
            _disabledReason = "user-input"
        }
        if !_disabledReason.isEmpty {
            if let tap = _tap { CGEvent.tapEnable(tap: tap, enable: true) }
            return
        }

        switch type {
        case .flagsChanged:
            // Live modifier state — the authoritative state.
            // C truth (ptt.py reference): modifier flags come from
            // CGEventGetFlags, not from a CGEventField — the field enum
            // never had a flags member.
            let live = UInt32(truncatingIfNeeded: event.flags.rawValue)
            _flagsLock.lock()
            _modifierFlags = live
            _flagsLock.unlock()
            onFlagsChanged?(live)

        case .keyDown:
            let code = event.getIntegerValueField(.keyboardEventKeycode)
            let flags = event.flags
            let autorepeat = event.getIntegerValueField(.keyboardEventAutorepeat)

            let effective = effectiveFlags(
                eventFlags: UInt32(truncatingIfNeeded: flags.rawValue),
                trackedFlags: modifierFlags
            )

            _callbackLock.lock()
            let cb = _callback
            _callbackLock.unlock()
            cb?("down", UInt32(bitPattern: Int32(truncatingIfNeeded: code)), effective, autorepeat != 0)

        case .keyUp:
            let code = event.getIntegerValueField(.keyboardEventKeycode)
            let flags = event.flags
            _callbackLock.lock()
            let cb = _callback
            _callbackLock.unlock()
            cb?("up", UInt32(bitPattern: Int32(truncatingIfNeeded: code)), UInt32(truncatingIfNeeded: flags.rawValue), false)

        default:
            break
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
        _lastEventTime = 0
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
    public var active: Bool { _tap.active }
    /// Why the system disabled the tap.
    public var disabledReason: String { _tap.disabledReason }
    /// The last PTT key press the tap saw.
    public var lastEvent: (t: TimeInterval, matched: Bool)? {
        _lastEvent.map { (t: $0.time, matched: $0.matched) }
    }
    /// True while a PTT press is held but the tap has delivered nothing
    /// for over 3 seconds. A physically held key emits autorepeat key-downs
    /// roughly every half second (unless the user disabled key repeat), so
    /// that much silence with `holding` latched means the tap stopped
    /// delivering: the system disabled it (callback stall or a blocked
    /// run loop) and the disable sentinel never reached us. The owner
    /// must rebuild the tap — a quiet dead tap is unrecoverable in place.
    public var tapStalled: Bool {
        state.holding
            && _tap.secondsSinceLastEvent > 3
    }
    /// Seconds since the tap last delivered any event (0 = none yet).
    public var secondsSinceLastEvent: TimeInterval {
        _tap.secondsSinceLastEvent
    }
    /// Liveness probe — see ``EventTap/probe()``.
    @discardableResult
    public func probe() -> Bool { _tap.probe() }
    /// One-shot verification state published for `trnscrb ptt check`.
    public private(set) var selftest = PTTSelfTest()

    private let _onStart: () -> Bool
    private let _onStop: () -> Void
    private let _onSelftest: (() -> Void)?
    /// Tap created lazily so closures capture `self` only after init
    /// completes (Swift's init checker blocks closure capture in init).
    private lazy var _tap: EventTap = {
        let tap = EventTap(
            callback: self._handle,
            onFlagsChanged: self._onFlagsChanged,
            intercepting: true
        )
        // Hold-to-talk must not type its own combo into the focused app:
        // ⌃⇧K otherwise lands in the terminal as ^[[107;6u on every press.
        tap.shouldSwallow = { [weak self] type, code, flags in
            guard let self, code == self.key.keyCode else { return false }
            if type == .keyUp { return self.state.holding || self.state.pending }
            let regular = self.key.flags & ~FLAG_CAPS_LOCK
            return (flags & regular) == regular
        }
        return tap
    }()
    private var _lastEvent: (time: TimeInterval, matched: Bool)?

    public init(
        key: PTTKey,
        onStart: @escaping () -> Bool,
        onStop: @escaping () -> Void,
        onSelftest: (() -> Void)? = nil
    ) {
        self.key = key
        self.state = PTTState(key: key)
        self._onStart = onStart
        self._onStop = onStop
        self._onSelftest = onSelftest
    }

    // MARK: Self-test

    /// Arm the one-shot check. The next press is verified, not dictated.
    public func armSelftest(nonce: String, timeout: TimeInterval = 15) {
        selftest = PTTSelfTest(
            armed: true,
            deadline: Date().timeIntervalSince1970 + timeout,
            nonce: nonce
        )
        let armed = selftest
        DispatchQueue.main.asyncAfter(deadline: .now() + timeout + 0.5) { [weak self] in
            self?._expireSelftest(armed)
        }
        _notifySelftest()
    }

    /// The current self-test, shaped for `app_state.json`.
    public func selftestInfo() -> [String: JSONValue] {
        [
            "nonce": .string(selftest.nonce),
            "armed": .bool(selftest.armed && selftest.result == nil),
            "result": selftest.result.map { .string($0) } ?? .null,
            "detail": .string(selftest.detail),
            "t": .number(selftest.t),
        ]
    }

    private func _expireSelftest(_ armed: PTTSelfTest) {
        guard selftest.nonce == armed.nonce, selftest.armed, selftest.result == nil else {
            return
        }
        selftest.result = "no_event"
        selftest.detail = "no key event reached the tap before the deadline"
        selftest.t = Date().timeIntervalSince1970
        selftest.armed = false
        _notifySelftest()
    }

    /// Record a verdict once per armed test. Returns true when it landed.
    @discardableResult
    private func _finishSelftest(_ result: String, _ detail: String) -> Bool {
        guard selftest.armed, selftest.result == nil else { return false }
        selftest.result = result
        selftest.detail = detail
        selftest.t = Date().timeIntervalSince1970
        selftest.armed = false
        _notifySelftest()
        return true
    }

    private func _notifySelftest() {
        _onSelftest?()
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
                // A self-test press is verified and closed without dictating;
                // the key-up clears the press state.
                if _finishSelftest("pass", "combo matched — tap alive, modifiers seen") {
                    state.started = false
                    if code == key.keyCode {
                        _lastEvent = (Date().timeIntervalSince1970, true)
                    }
                    return
                }
                let ok = _onStart()
                confirmStart(state: state, ok: ok)
            }
        } else {
            // "up"
            let wasPending = state.pending
            let shouldStop = handleKeyUp(state: state, code: code)
            if shouldStop {
                _onStop()
            }
            if code == key.keyCode, wasPending,
               selftest.armed, selftest.result == nil {
                _finishSelftest(
                    "modifiers_missing",
                    "the tap saw the key but the modifiers never completed the combo "
                        + "— hold the full combo as one press"
                )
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
            if _finishSelftest("pass", "combo completed late — modifiers arrived after the key") {
                state.started = false
                return
            }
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
    /// Tap created lazily (same init-checker fix as PTTMonitor).
    private lazy var _tap: EventTap = EventTap(callback: self._handle)
    private var _fired = false
    private var _capsHeld = false

    public init(onCapture: @escaping (UInt32, UInt32) -> Void) {
        self._onCapture = onCapture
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
    public var lastEvent: (t: TimeInterval, matched: Bool)? { nil }
    public private(set) var selftest = PTTSelfTest()

    public init(
        key: PTTKey,
        onStart: @escaping () -> Bool,
        onStop: @escaping () -> Void,
        onSelftest: (() -> Void)? = nil
    ) {
        self.key = key
    }

    public func armSelftest(nonce: String, timeout: TimeInterval = 15) {}
    public func selftestInfo() -> [String: JSONValue] { [:] }

    public func start() -> Bool { false }
    public func stop() {}

    public var tapStalled: Bool { false }
    public var secondsSinceLastEvent: TimeInterval { 0 }
    public func probe() -> Bool { false }
}
#endif