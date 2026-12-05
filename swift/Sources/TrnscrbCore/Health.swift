import Foundation

/// Port of trnscrb/health.py — health store for pipeline components.
///
/// Records what happened the last time each component actually ran, so
/// status, doctor and menu bar can answer "is this working?" from evidence.
/// Nothing here may raise: a component reporting its own health must never
/// be the thing that breaks the meeting.

// MARK: - Component identifiers

public let HEALTH_DIARIZATION = "diarization"
public let HEALTH_VOICE_ENROLMENT = "voice_enrolment"
public let HEALTH_TRANSCRIPTION = "transcription"
public let HEALTH_APP_START = "app_start"

/// Apple SpeechAnalyzer live partials — reported in diagnostics, not as a
/// persisted health component (it does not "fail" the meeting pipeline).
public let APPLE_LIVE = "apple_live"

/// Component labels, matching Python's LABELS dict.
public let LABELS: [String: String] = [
    HEALTH_DIARIZATION: "Speaker labels",
    HEALTH_VOICE_ENROLMENT: "Voice identities",
    HEALTH_TRANSCRIPTION: "Transcription",
    HEALTH_APP_START: "App startup",
]

/// What one run of each component is, for counting failures in a status line.
public let RUN_NOUNS: [String: String] = [
    HEALTH_DIARIZATION: "meeting",
    HEALTH_VOICE_ENROLMENT: "meeting",
    HEALTH_TRANSCRIPTION: "meeting",
    HEALTH_APP_START: "start",
]

// MARK: - Configuration constants

/// Five starts inside two minutes is not a user restarting the app.
public let CRASH_LOOP_STARTS = 5
public let CRASH_LOOP_WINDOW_SECS: Double = 120

/// Uptime that counts as "this launch worked" (5 minutes).
public let HEALTHY_UPTIME_SECS: Double = 300

/// Failure text is for a human reading a status line, not a stack trace.
private let MAX_DETAIL = 300

/// Store version — increments on format changes.
public let VERSION = 1

// MARK: - Store path

/// Health store path — parameterized via StoragePaths.
public func healthStorePath(_ paths: StoragePaths = .standard) -> URL {
    paths.configDir.appendingPathComponent("health.json")
}

// MARK: - Internal helpers

private func empty() -> [String: Any] {
    ["version": VERSION, "components": [:]]
}

/// load: the store, or an empty one when absent, unreadable, or wrong version.
public func load(_ paths: StoragePaths = .standard) -> [String: Any] {
    let store = healthStorePath(paths)
    do {
        let data = try String(contentsOf: store, encoding: .utf8)
        guard let json = try? JSONSerialization.jsonObject(with: data.data(using: .utf8) ?? Data())
            as? [String: Any] else { return empty() }
        guard json["version"] as? Int == VERSION,
              let comps = json["components"] as? [String: Any] else { return empty() }
        return json
    } catch {
        return empty()
    }
}

/// save: write the store atomically (tmp + rename), matching Python's write_text.
public func saveStore(_ data: [String: Any], _ paths: StoragePaths = .standard) {
    let store = healthStorePath(paths)
    do {
        try FileManager.default.createDirectory(
            at: store.deletingLastPathComponent(), withIntermediateDirectories: true)
        let jsonData = try JSONSerialization.data(withJSONObject: data, options: [.sortedKeys])
        let text = String(data: jsonData, encoding: .utf8) ?? "{}"
        let tmp = store.appendingPathExtension("tmp")
        try text.write(to: tmp, atomically: false, encoding: .utf8)
        // remove existing; idempotent when absent
        try? FileManager.default.removeItem(at: store)
        try FileManager.default.moveItem(at: tmp, to: store)
    } catch {
        TrnscrbLog.shared.debug("Could not write the health store: \(error)")
    }
}

/// _record: core health recording logic, mirroring Python's _record.
private func record(
    component: String,
    ok: Bool,
    detail: String,
    meeting: String,
    _ paths: StoragePaths = .standard
) -> [String: Any] {
    let now = ISO8601LocalFormatter.string(from: Date())
    var data = load(paths)
    var entry = (data["components"] as? [String: Any])?[component] as? [String: Any] ?? [:]

    entry["ok"] = ok
    entry["detail"] = String(detail.prefix(MAX_DETAIL))
    entry["at"] = now
    entry["meeting"] = meeting
    entry["runs"] = (entry["runs"] as? Int ?? 0) + 1

    if ok {
        entry["failures"] = 0
        entry["failing_since"] = ""
        entry["last_ok_at"] = now
    } else {
        entry["failures"] = (entry["failures"] as? Int ?? 0) + 1
        if entry["last_ok_at"] as? String ?? "" == "" {
            entry["last_ok_at"] = ""
        }
        if entry["failing_since"] as? String ?? "" == "" {
            entry["failing_since"] = now
        }
    }

    var comps = (data["components"] as? [String: Any]) ?? [:]
    comps[component] = entry
    data["components"] = comps
    saveStore(data, paths)

    // Log warning for failures, matching Python's format.
    if !ok {
        let label = LABELS[component] ?? component
        let failures = entry["failures"] as? Int ?? 1
        let failingSince = entry["failing_since"] as? String ?? "?"
        let entryDetail = entry["detail"] as? String ?? ""
        TrnscrbLog.shared.warning(
            "\(label) failed (\(failures) in a row since \(failingSince)): \(entryDetail)"
        )
    }

    return entry
}

// MARK: - Public API

/// record_ok: note that a component ran and worked.
public func recordOk(
    _ component: String,
    detail: String = "",
    meeting: String = "",
    _ paths: StoragePaths = .standard
) -> [String: Any] {
    return record(component: component, ok: true, detail: detail, meeting: meeting, paths)
}

/// record_failure: note that a component ran and failed.
public func recordFailure(
    _ component: String,
    error: Error,
    meeting: String = "",
    _ paths: StoragePaths = .standard
) -> [String: Any] {
    return record(component: component, ok: false, detail: String(describing: error),
                  meeting: meeting, paths)
}

/// get: what happened the last time this component ran, or nil if it never has.
public func getHealth(_ component: String, _ paths: StoragePaths = .standard) -> [String: Any]? {
    let data = load(paths)
    guard let components = data["components"] as? [String: Any] else { return nil }
    return components[component] as? [String: Any]
}

/// unhealthy: (component, entry) for everything whose last run failed, sorted.
public func unhealthy(_ paths: StoragePaths = .standard) -> [(name: String, entry: [String: Any])] {
    let comps = (load(paths)["components"] as? [String: Any]) ?? [:]
    return comps.filter { $0.value is [String: Any] }
        .filter { let e = $0.value as? [String: Any]; return !(e?["ok"] as? Bool ?? true) }
        .sorted { $0.key < $1.key }
        .map { ($0.key, $0.value as! [String: Any]) }
}

/// describe: one line about this component's last run, for a status row.
///
/// Port of Python describe(): says how long a failure has been going on
/// rather than just that it happened.
public func describe(_ component: String, _ paths: StoragePaths = .standard) -> String {
    guard let entry = getHealth(component, paths) else { return "never run" }

    let at = (entry["at"] as? String ?? "")
    let when = String(at.prefix(16)).replacingOccurrences(of: "T", with: " ")

    if entry["ok"] as? Bool == true {
        let detail = entry["detail"] as? String ?? "ok"
        return "\(detail) (last ran \(when))"
    }

    let failures = entry["failures"] as? Int ?? 1
    let since = (entry["failing_since"] as? String ?? "").prefix(10)
    let noun = RUN_NOUNS[component] ?? "meeting"
    let runWord = noun.count == 1 || failures == 1 ? noun : noun + "s"
    return "failing since \(since) (\(failures) \(runWord)): \(entry["detail"] as? String ?? "")"
}

/// Apple SpeechAnalyzer status — inject the status string via closure.
///
/// The macOS app provides the actual SpeechAnalyzer status. Tests inject
/// a closure returning a known string.
public var appleStatusProvider: () -> String = { "Apple live: unavailable (no provider)" }

/// apple_status: one-line Apple SpeechAnalyzer status for the diagnostics menu.
public func appleStatus() -> String {
    appleStatusProvider()
}

/// should_notify: whether this failure is worth interrupting the user.
///
/// The first one, then every fifth. Mirrors Python exactly.
public func shouldNotify(_ entry: [String: Any]) -> Bool {
    let failures = entry["failures"] as? Int ?? 0
    return failures == 1 || (failures > 0 && failures % 5 == 0)
}

/// note_start: record that the app started; return how many starts fall in the window.
public func noteStart(_ paths: StoragePaths = .standard) -> Int {
    let now = ISO8601LocalFormatter.string(from: Date())
    var data = load(paths)
    var starts: [String] = []
    if let rawStarts = data["starts"] as? [Any] {
        for stamp in rawStarts {
            let s = String(describing: stamp)
            // Check if within window
            if let date = ISO8601LocalFormatter.date(from: s),
               let nowDate = ISO8601LocalFormatter.date(from: now),
               (nowDate.timeIntervalSince1970 - date.timeIntervalSince1970) <= CRASH_LOOP_WINDOW_SECS {
                starts.append(s)
            }
        }
    }
    starts.append(now)
    data["starts"] = Array(starts.suffix(CRASH_LOOP_STARTS))
    saveStore(data, paths)
    return starts.count
}

/// note_healthy_uptime: record that this launch has been up long enough.
public func noteHealthyUptime(_ paths: StoragePaths = .standard) {
    recordOk(HEALTH_APP_START,
             detail: "up \(Int(HEALTHY_UPTIME_SECS / 60)) minutes without incident",
             meeting: "", paths)
    clearStarts(paths)
}

/// clear_starts: forget the start history.
public func clearStarts(_ paths: StoragePaths = .standard) {
    var data = load(paths)
    data["starts"] = [String]()
    saveStore(data, paths)
}

/// clear: forget one component's history, or all of it.
public func clearHealth(_ component: String = "", _ paths: StoragePaths = .standard) {
    var data = load(paths)
    if !component.isEmpty {
        if var comps = data["components"] as? [String: Any] {
            comps.removeValue(forKey: component)
            data["components"] = comps
        }
    } else {
        data = empty()
    }
    saveStore(data, paths)
}