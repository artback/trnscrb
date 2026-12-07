import XCTest
@testable import TrnscrbCore

final class PTTHotkeyTests: XCTestCase {
    func testParseBareKey() {
        let key = parsePTTKey("f8")
        XCTAssertEqual(key?.keyCode, 99)
        XCTAssertEqual(key?.flags, 0)
        XCTAssertEqual(key?.spec, "f8")
    }

    func testParseModKeyCombo() {
        let key = parsePTTKey("ctrl+alt+f8")
        XCTAssertEqual(key?.keyCode, 99)
        XCTAssertEqual(key?.flags, FLAG_CONTROL | FLAG_OPTION)
        XCTAssertEqual(key?.spec, "ctrl+alt+f8")
    }

    func testParseCmdKeyCombo() {
        let key = parsePTTKey("cmd+f8")
        XCTAssertEqual(key?.keyCode, 99)
        XCTAssertEqual(key?.flags, FLAG_COMMAND)
        XCTAssertEqual(key?.spec, "cmd+f8")
    }

    func testParseCapsPlusKey() {
        let key = parsePTTKey("caps+f8")
        XCTAssertEqual(key?.keyCode, 99)
        XCTAssertEqual(key?.flags, FLAG_CAPS_LOCK)
        XCTAssertEqual(key?.spec, "caps+f8")
    }

    func testParseRawKeycode() {
        let key = parsePTTKey("keycode:45")
        XCTAssertEqual(key?.keyCode, 45)
        XCTAssertEqual(key?.flags, 0)
        XCTAssertEqual(key?.spec, "keycode:45")
    }

    func testParseCapsAsKeyRejected() {
        // Caps lock is a modifier, not a main key.
        XCTAssertNil(parsePTTKey("caps"))
        XCTAssertNil(parsePTTKey("keycode:57")) // CAPS_LOCK_CODE = 57
    }

    func testParseEmptySpecRejected() {
        XCTAssertNil(parsePTTKey(""))
        XCTAssertNil(parsePTTKey("  "))
    }

    func testParseCaseInsensitive() {
        let key1 = parsePTTKey("CTRL+ALT+F8")
        let key2 = parsePTTKey("ctrl+alt+f8")
        XCTAssertEqual(key1?.keyCode, key2?.keyCode)
        XCTAssertEqual(key1?.flags, key2?.flags)
    }

    func testParseSpacesIgnored() {
        let key = parsePTTKey("  ctrl  +  alt  +  f8  ")
        XCTAssertEqual(key?.keyCode, 99)
        XCTAssertEqual(key?.flags, FLAG_CONTROL | FLAG_OPTION)
    }

    func testParseInvalidModifierRejected() {
        XCTAssertNil(parsePTTKey("greek+f8"))
    }

    func testDisplaySpec() {
        // ctrl+alt+f8
        let spec = displaySpec(keyCode: 99, flags: FLAG_CONTROL | FLAG_OPTION)
        XCTAssertEqual(spec, "⌃⌥F8")

        // cmd alone
        let spec2 = displaySpec(keyCode: 99, flags: FLAG_COMMAND)
        XCTAssertEqual(spec2, "⌘F8")

        // Unknown key
        let spec3 = displaySpec(keyCode: 45, flags: 0)
        XCTAssertEqual(spec3, "key 45")
    }

    func testPttModsStripsShift() {
        let full = FLAG_SHIFT | FLAG_CONTROL | FLAG_OPTION | FLAG_COMMAND
        let mods = pttMods(flags: full)
        XCTAssertEqual(mods, FLAG_CONTROL | FLAG_OPTION | FLAG_COMMAND)
    }

    func testPttModsKeepsCaps() {
        let withCaps = FLAG_CAPS_LOCK | FLAG_CONTROL
        let mods = pttMods(flags: withCaps)
        XCTAssertEqual(mods, FLAG_CAPS_LOCK | FLAG_CONTROL)
    }

    func testKeyNames() {
        XCTAssertEqual(pttKeyName(0), "a")
        XCTAssertEqual(pttKeyName(99), "f8")
        XCTAssertEqual(pttKeyName(49), "space")
        XCTAssertNil(pttKeyName(999))
    }
}

final class PTTStateTests: XCTestCase {
    func testKeyDownTriggersStart() {
        let key = parsePTTKey("ctrl+alt+f8")!
        let state = PTTState(key: key)
        XCTAssertTrue(handleKeyDown(state: state, code: 99, flags: FLAG_CONTROL | FLAG_OPTION))
        XCTAssertTrue(state.holding)
        XCTAssertFalse(state.started)
    }

    func testKeyDownNoMatchingKey() {
        let key = parsePTTKey("ctrl+alt+f8")!
        let state = PTTState(key: key)
        // Different key code
        XCTAssertFalse(handleKeyDown(state: state, code: 100, flags: 0))
        XCTAssertFalse(state.holding)
    }

    func testKeyDownMissingModifier() {
        let key = parsePTTKey("ctrl+alt+f8")!
        let state = PTTState(key: key)
        // Only ctrl, missing alt
        XCTAssertFalse(handleKeyDown(state: state, code: 99, flags: FLAG_CONTROL))
        XCTAssertTrue(state.pending)
    }

    func testLateModifierCompletion() {
        let key = parsePTTKey("ctrl+alt+f8")!
        let state = PTTState(key: key)

        // Key down first, modifiers not yet tracked
        XCTAssertFalse(handleKeyDown(state: state, code: 99, flags: 0))
        XCTAssertTrue(state.pending)

        // Now track the modifiers (flagsChanged event)
        let effective = effectiveFlags(eventFlags: 0, trackedFlags: FLAG_CONTROL | FLAG_OPTION)
        XCTAssertTrue(handleKeyDown(state: state, code: 99, flags: effective))
        XCTAssertTrue(state.holding)
        XCTAssertFalse(state.pending)
    }

    func testKeyDownCapsLockSetsCapsHeld() {
        let key = parsePTTKey("caps+f8")!
        let state = PTTState(key: key)

        // Caps lock key down does NOT start dictation but sets capsHeld
        XCTAssertFalse(handleKeyDown(state: state, code: CAPS_LOCK_CODE, flags: 0))
        XCTAssertTrue(state.capsHeld)

        // Now the f8 key with empty flags matches because capsHeld is true
        XCTAssertTrue(handleKeyDown(state: state, code: 99, flags: 0))
        XCTAssertTrue(state.holding)
    }

    func testKeyUpStopsHolding() {
        let key = parsePTTKey("f8")!
        let state = PTTState(key: key)
        XCTAssertTrue(handleKeyDown(state: state, code: 99, flags: 0))
        XCTAssertTrue(state.holding)
        // Key up clears holding and returns false (wasStarted=false since no confirmStart)
        handleKeyUp(state: state, code: 99)
        XCTAssertFalse(state.holding)
    }

    func testKeyUpOtherKeyNoEffect() {
        let key = parsePTTKey("f8")!
        let state = PTTState(key: key)
        XCTAssertTrue(handleKeyDown(state: state, code: 99, flags: 0))
        // Wrong key code
        XCTAssertFalse(handleKeyUp(state: state, code: 100))
        XCTAssertTrue(state.holding)
    }

    func testStartConfirmation() {
        let key = parsePTTKey("f8")!
        let state = PTTState(key: key)
        XCTAssertTrue(handleKeyDown(state: state, code: 99, flags: 0))
        confirmStart(state: state, ok: true)
        XCTAssertTrue(state.started)
    }

    func testResetClearsAllFlags() {
        let key = parsePTTKey("f8")!
        let state = PTTState(key: key)
        XCTAssertTrue(handleKeyDown(state: state, code: 99, flags: 0))
        confirmStart(state: state, ok: true)
        state.reset()
        XCTAssertFalse(state.holding)
        XCTAssertFalse(state.started)
        XCTAssertFalse(state.capsHeld)
        XCTAssertFalse(state.pending)
    }

    func testSecondKeyDownIgnored() {
        let key = parsePTTKey("f8")!
        let state = PTTState(key: key)
        // First down
        XCTAssertTrue(handleKeyDown(state: state, code: 99, flags: 0))
        // Second down while holding — ignored
        XCTAssertFalse(handleKeyDown(state: state, code: 99, flags: 0))
    }

    func testDifferentKeyClearsPending() {
        let key = parsePTTKey("ctrl+f8")!
        let state = PTTState(key: key)
        // f8 down without ctrl — pending
        XCTAssertFalse(handleKeyDown(state: state, code: 99, flags: 0))
        XCTAssertTrue(state.pending)
        // Different key clears pending
        handleKeyDown(state: state, code: 100, flags: 0)
        XCTAssertFalse(state.pending)
    }

    func testCapsKeyUpResetsCapsHeld() {
        let key = parsePTTKey("f8")!
        let state = PTTState(key: key)
        // Caps lock key down sets capsHeld
        XCTAssertFalse(handleKeyDown(state: state, code: CAPS_LOCK_CODE, flags: 0))
        XCTAssertTrue(state.capsHeld)
        // Caps lock key up clears capsHeld; no dictation stop (caps is never the main key)
        XCTAssertFalse(handleKeyUp(state: state, code: CAPS_LOCK_CODE))
        XCTAssertFalse(state.capsHeld)
    }

    func testEffectiveFlagsOrsTrackedState() {
        let eventFlags: UInt32 = FLAG_CONTROL
        let trackedFlags: UInt32 = FLAG_OPTION
        let result = effectiveFlags(eventFlags: eventFlags, trackedFlags: trackedFlags)
        XCTAssertEqual(result, FLAG_CONTROL | FLAG_OPTION)
    }

    func testEffectiveFlagsNoTracked() {
        let result = effectiveFlags(eventFlags: FLAG_CONTROL, trackedFlags: 0)
        XCTAssertEqual(result, FLAG_CONTROL)
    }

    func testCanonicalSpec() {
        let spec = canonicalSpec(keyName: "f8", flags: FLAG_CONTROL | FLAG_OPTION)
        XCTAssertEqual(spec, "ctrl+alt+f8")
    }
}