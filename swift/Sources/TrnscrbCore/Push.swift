import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Client-side push to a remote transcript server, mirroring `trnscrb/push.py`.
///
/// A ledger (`push_state.json`) remembers which files made it and at what
/// size/mtime, so `sync` only resends what is new or has changed since.
public enum Push {
    // MARK: Configuration

    public static func configuredURL(paths: StoragePaths = .standard) -> String? {
        let raw = (Settings.get("remote_url", fileURL: settingsURL(paths))?.string ?? "")
            .trimmingCharacters(in: .whitespaces)
        if raw.isEmpty { return nil }
        var url = raw
        while url.hasSuffix("/") { url.removeLast() }
        return url
    }

    public static func configuredToken(paths: StoragePaths = .standard) -> String? {
        let token = Settings.get("remote_token", fileURL: settingsURL(paths))?.string ?? ""
        return token.isEmpty ? nil : token
    }

    public static func isConfigured(paths: StoragePaths = .standard) -> Bool {
        configuredURL(paths: paths) != nil
    }

    private static func settingsURL(_ paths: StoragePaths) -> URL {
        paths.configDir.appendingPathComponent("settings.json")
    }

    // MARK: Ledger

    static func stateFile(_ paths: StoragePaths) -> URL {
        paths.configDir.appendingPathComponent("push_state.json")
    }

    public static func loadState(paths: StoragePaths = .standard) -> [String: [String: Any]] {
        guard let data = try? Data(contentsOf: stateFile(paths)),
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else { return [:] }
        var out: [String: [String: Any]] = [:]
        for (key, value) in json {
            if let record = value as? [String: Any] { out[key] = record }
        }
        return out
    }

    static func saveState(_ state: [String: [String: Any]], paths: StoragePaths) {
        try? FileManager.default.createDirectory(
            at: paths.configDir, withIntermediateDirectories: true)
        guard let data = try? JSONSerialization.data(
            withJSONObject: state, options: [.prettyPrinted]) else { return }
        let target = stateFile(paths)
        let tmp = target.appendingPathExtension("tmp")
        try? data.write(to: tmp)
        if FileManager.default.fileExists(atPath: target.path) {
            _ = try? FileManager.default.replaceItemAt(target, withItemAt: tmp)
        } else {
            try? FileManager.default.moveItem(at: tmp, to: target)
        }
    }

    static func recordPushed(_ path: URL, paths: StoragePaths = .standard) {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path.path) else {
            return
        }
        let size = (attrs[.size] as? NSNumber)?.doubleValue ?? 0
        let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let formatter = ISO8601DateFormatter()
        var state = loadState(paths: paths)
        state[path.lastPathComponent] = [
            "size": size,
            "mtime": mtime,
            "pushed_at": formatter.string(from: Date()),
        ]
        saveState(state, paths: paths)
    }

    static func stateMatches(_ path: URL, _ record: [String: Any]) -> Bool {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path.path) else {
            return false
        }
        let size = (attrs[.size] as? NSNumber)?.doubleValue ?? 0
        let mtime = (attrs[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let recordedSize = (record["size"] as? NSNumber)?.doubleValue ?? -1
        let recordedMtime = (record["mtime"] as? NSNumber)?.doubleValue ?? -1
        return abs(size - recordedSize) < 0.5 && abs(mtime - recordedMtime) < 0.5
    }

    // MARK: Pending

    public static func pendingFiles(paths: StoragePaths = .standard) -> [URL] {
        guard isConfigured(paths: paths) else { return [] }
        let state = loadState(paths: paths)
        var pending: [URL] = []
        for entry in Storage.listTranscripts(paths) {
            let path = URL(fileURLWithPath: entry.path)
            if let record = state[entry.name], stateMatches(path, record) { continue }
            pending.append(path)
        }
        return pending
    }

    public static func pendingCount(paths: StoragePaths = .standard) -> Int {
        pendingFiles(paths: paths).count
    }

    public static func lastPush(paths: StoragePaths = .standard) -> (name: String, pushedAt: String)? {
        var best: (String, String)?
        for (name, record) in loadState(paths: paths) {
            let pushed = record["pushed_at"] as? String ?? ""
            guard !pushed.isEmpty else { continue }
            if best == nil || pushed > best!.1 { best = (name, pushed) }
        }
        return best.map { (name: $0.0, pushedAt: $0.1) }
    }

    // MARK: Push

    /// POST one transcript. Returns true on HTTP 200; never throws.
    @discardableResult
    public static func pushFile(
        _ path: URL,
        paths: StoragePaths = .standard,
        retries: Int = 3,
        backoff: [TimeInterval] = [1, 3, 9],
        timeout: TimeInterval = 30
    ) -> Bool {
        guard let base = configuredURL(paths: paths),
              let token = configuredToken(paths: paths) else { return false }
        guard let text = try? String(contentsOf: path, encoding: .utf8) else { return false }

        let body: [String: Any] = ["filename": path.lastPathComponent, "text": text]
        for attempt in 0..<max(1, retries) {
            if let status = postJSON(
                url: base + "/api/transcript", payload: body,
                token: token, timeout: timeout) {
                if status == 200 {
                    recordPushed(path, paths: paths)
                    return true
                }
                if (400..<500).contains(status) { return false }
            }
            if attempt < retries - 1 {
                Thread.sleep(forTimeInterval: backoff[min(attempt, backoff.count - 1)])
            }
        }
        return false
    }

    /// Push every transcript. Returns (sent, failed).
    public static func syncAll(
        paths: StoragePaths = .standard,
        progress: ((String, Bool) -> Void)? = nil
    ) -> (ok: Int, failed: Int) {
        var ok = 0
        var failed = 0
        for entry in Storage.listTranscripts(paths) {
            let path = URL(fileURLWithPath: entry.path)
            let done = pushFile(path, paths: paths)
            if done { ok += 1 } else { failed += 1 }
            progress?(entry.name, done)
        }
        return (ok, failed)
    }

    /// Push only what is new or changed. Returns (sent, failed).
    public static func resync(
        paths: StoragePaths = .standard,
        progress: ((String, Bool) -> Void)? = nil
    ) -> (ok: Int, failed: Int) {
        var ok = 0
        var failed = 0
        for path in pendingFiles(paths: paths) {
            let done = pushFile(path, paths: paths)
            if done { ok += 1 } else { failed += 1 }
            progress?(path.lastPathComponent, done)
        }
        return (ok, failed)
    }

    // MARK: Remote reads

    public static func remoteTranscripts(paths: StoragePaths = .standard) -> [[String: Any]]? {
        guard let base = configuredURL(paths: paths),
              let token = configuredToken(paths: paths) else { return nil }
        guard let json = getJSON(url: base + "/api/transcripts", token: token, timeout: 10)
        else { return nil }
        return json["transcripts"] as? [[String: Any]] ?? []
    }

    public static func fetchTranscript(
        _ id: String, paths: StoragePaths = .standard
    ) -> String? {
        guard let base = configuredURL(paths: paths),
              let token = configuredToken(paths: paths) else { return nil }
        var stem = id
        if stem.hasSuffix(".txt") { stem.removeLast(4) }
        let encoded = stem.addingPercentEncoding(withAllowedCharacters: .urlPathAllowed) ?? stem
        return getText(url: base + "/api/transcript/" + encoded, token: token, timeout: 30)
    }

    public static func status(paths: StoragePaths = .standard) -> [String: Any]? {
        guard let base = configuredURL(paths: paths),
              let token = configuredToken(paths: paths) else { return nil }
        return getJSON(url: base + "/api/health", token: token, timeout: 10)
    }

    // MARK: HTTP

    private static func getJSON(url: String, token: String, timeout: TimeInterval) -> [String: Any]? {
        guard let data = request(url: url, method: "GET", body: nil,
                                 token: token, timeout: timeout) else { return nil }
        return try? JSONSerialization.jsonObject(with: data) as? [String: Any]
    }

    private static func getText(url: String, token: String, timeout: TimeInterval) -> String? {
        guard let data = request(url: url, method: "GET", body: nil,
                                 token: token, timeout: timeout) else { return nil }
        return String(data: data, encoding: .utf8)
    }

    /// POST JSON; returns the HTTP status or nil on transport failure.
    private static func postJSON(
        url: String, payload: [String: Any], token: String, timeout: TimeInterval
    ) -> Int? {
        guard let body = try? JSONSerialization.data(withJSONObject: payload) else { return nil }
        guard let target = URL(string: url) else { return nil }

        var request = URLRequest(url: target)
        request.httpMethod = "POST"
        request.timeoutInterval = timeout
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        request.httpBody = body

        let semaphore = DispatchSemaphore(value: 0)
        var status = 0
        var failed = false
        URLSession.shared.dataTask(with: request) { _, response, error in
            if error != nil { failed = true }
            status = (response as? HTTPURLResponse)?.statusCode ?? 0
            semaphore.signal()
        }.resume()
        _ = semaphore.wait(timeout: .now() + timeout + 5)
        return failed ? nil : status
    }

    private static func request(
        url: String, method: String, body: Data?, token: String, timeout: TimeInterval
    ) -> Data? {
        guard let target = URL(string: url) else { return nil }
        var request = URLRequest(url: target)
        request.httpMethod = method
        request.timeoutInterval = timeout
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        request.httpBody = body

        let semaphore = DispatchSemaphore(value: 0)
        var data: Data?
        var status = 0
        URLSession.shared.dataTask(with: request) { payload, response, _ in
            data = payload
            status = (response as? HTTPURLResponse)?.statusCode ?? 0
            semaphore.signal()
        }.resume()
        _ = semaphore.wait(timeout: .now() + timeout + 5)
        guard status == 200 else { return nil }
        return data
    }
}
