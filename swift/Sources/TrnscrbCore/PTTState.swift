/// Push-to-talk state machine.
///
/// Pure logic, no OS dependencies — testable on Linux. The state machine
/// tracks a single push-to-talk press: key-down opens it, key-up closes it.
/// ``holding`` is set on the matching key-down; ``started`` is set only
/// after the caller confirms the dictation actually began. A release
/// therefore never stops a dictation it did not start.
///
/// ``capsHeld`` is true while the finger is physically on caps lock
/// (keyCode ``CAPS_LOCK_CODE``). Caps lock is a toggle key — the only
/// "modifier" that is really a toggle key: it emits a genuine key-down/key-up
/// pair (`keyCode` = `CAPS_LOCK_CODE`), and its alpha-shift flag bit latches
/// rather than following the finger, so a combo that requires caps lock
/// matches this flag, never the event bit.
///
/// ``pending`` is true while the PTT key is down but a required modifier
/// has not arrived yet: the physical order can put the key down before
/// its modifiers (a fast press, or a stale event flag snapshot), so the
/// press is remembered and re-matched as the modifier state changes.

import Foundation

/// One push-to-talk press state.
///
/// All access is on the main run loop (event tap callback runs there),
/// so no locking is needed.
public final class PTTState: @unchecked Sendable {
    /// The PTT key combo this state is tracking.
    public let key: PTTKey

    /// Physical key is down.
    public var holding: Bool {
        get { _holding }
        set { _holding = newValue }
    }

    /// Dictation has started (after the caller confirmed).
    public var started: Bool {
        get { _started }
        set { _started = newValue }
    }

    /// Finger is physically on caps lock (key down, not yet released).
    public var capsHeld: Bool {
        get { _capsHeld }
        set { _capsHeld = newValue }
    }

    /// Key is down, waiting for required modifiers to arrive.
    public var pending: Bool {
        get { _pending }
        set { _pending = newValue }
    }

    private var _holding = false
    private var _started = false
    private var _capsHeld = false
    private var _pending = false

    public init(key: PTTKey) {
        self.key = key
    }

    /// Reset all state flags.
    public func reset() {
        _holding = false
        _started = false
        _capsHeld = false
        _pending = false
    }
}

/// Effective modifier flags for matching.
///
/// A key-down's own flag snapshot can be stale: a fast modifier-then-key
/// press (or a coalesced session event) can arrive before the window
/// server merges the held modifiers into the event, arriving with no
/// modifier bits at all while the modifiers are physically held. The tap's
/// flagsChanged tracking is the live state; OR the two so the match sees
/// the modifiers. A genuinely bare press stays bare: no flagsChanged,
/// nothing to OR in.
public func effectiveFlags(eventFlags: UInt32, trackedFlags: UInt32) -> UInt32 {
    eventFlags | trackedFlags
}

/// A key-down arrived. Returns true when the caller should start a dictation.
///
/// False for: other keys, a second press of an open press, and a press
/// missing any required modifier (extra modifiers are ignored — a stray
/// shift must not defeat the combo). Auto-repeat events are accepted for
/// the initial trigger (the user may already be holding the key when the
/// tap catches up); ``holding`` prevents re-triggering.
///
/// A key-down of the caps-lock key never starts anything: it only opens the
/// ``capsHeld`` window during which a combo requiring ``FLAG_CAPS_LOCK``
/// will match.
public func handleKeyDown(
    state: PTTState,
    code: UInt32,
    flags: UInt32,
    autorepeat: Bool = false
) -> Bool {
    guard code != CAPS_LOCK_CODE else {
        state.capsHeld = true
        return false
    }

    guard !state.holding else { return false }
    guard code == state.key.keyCode else {
        state.pending = false
        return false
    }

    let regular = state.key.flags & ~FLAG_CAPS_LOCK
    let hasModifiers = (flags & regular) == regular
    let hasCaps = (state.key.flags & FLAG_CAPS_LOCK) == 0 || state.capsHeld

    if !hasModifiers || !hasCaps {
        // Key is down, a required modifier is not (yet): the physical order
        // can put the key first, or the event's flag snapshot can lag the
        // held modifiers. Remember the press; the live modifier state
        // (flagsChanged) completes it.
        state.pending = true
        return false
    }

    state.holding = true
    state.pending = false
    return true
}

/// Confirm that the start attempt finished.
public func confirmStart(state: PTTState, ok: Bool) {
    state.started = ok
}

/// A key-up arrived. Returns true when the caller should stop the dictation.
///
/// Only releases of the PTT key that actually started a dictation stop
/// anything; the release of an ignored or refused press is a no-op.
///
/// A key-up of the caps-lock key only closes the ``capsHeld`` window —
/// it never stops a dictation (caps lock is rejected as a main key by
/// ``parsePTTKey``), so releasing caps early while the PTT key is still
/// held behaves like releasing shift early: the dictation runs on until
/// the PTT key goes up.
public func handleKeyUp(state: PTTState, code: UInt32) -> Bool {
    if code == CAPS_LOCK_CODE {
        state.capsHeld = false
        return false
    }

    guard code == state.key.keyCode else { return false }

    let wasStarted = state.started
    state.holding = false
    state.started = false
    state.pending = false
    return wasStarted
}