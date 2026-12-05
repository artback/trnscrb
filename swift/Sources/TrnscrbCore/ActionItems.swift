import Foundation

/// Port of trnscrb/action_items.py — cross-meeting action-item tracking.
///
/// Only the user's own commitments are tracked. Items are extracted from each
/// meeting's enrichment output, de-duplicated across meetings, and rendered
/// as an Obsidian note with Tasks checkboxes and Dataview fields.
///
/// All access to settings, vault, and JSON store is injected through
/// `ActionItemsContext` so tests run against temp directories.

// MARK: - Store item model (matches Python dict layout exactly)

public struct ActionItem: Codable, Equatable, Sendable {
    public var id: String
    public var text: String
    public var owner: String
    public var status: String
    public var created: String
    public var last_seen: String
    public var meeting_id: String
    public var meeting_title: String
    public var note: String
    public var jira: [String]        // Python: list, not comma-string
    public var github: [String]
    public var done_date: String
    public var done_reason: String

    static public func == (lhs: ActionItem, rhs: ActionItem) -> Bool {
        lhs.id == rhs.id && lhs.text == rhs.text && lhs.status == rhs.status
    }
}

extension ActionItem {
    /// Convert to [String: String] for legacy API compatibility.
    public func toDict() -> [String: String] {
        [
            "id": id, "text": text, "owner": owner, "status": status,
            "created": created, "last_seen": last_seen, "meeting_id": meeting_id,
            "meeting_title": meeting_title, "note": note,
            "jira": jira.joined(separator: ", "),
            "github": github.joined(separator: ", "),
            "done_date": done_date, "done_reason": done_reason,
        ]
    }
}

// MARK: - Context

public struct ActionItemsContext {
    public var storePath: URL
    public var obsidianNoteName: String
    public var obsidianCtx: ObsidianContext
    public var userName: String?
    public init(storePath: URL, obsidianNoteName: String = "Action Items.md",
                obsidianCtx: ObsidianContext, userName: String? = nil) {
        self.storePath = storePath
        self.obsidianNoteName = obsidianNoteName
        self.obsidianCtx = obsidianCtx
        self.userName = userName
    }
    public static func standard(paths: StoragePaths) -> ActionItemsContext {
        let obsCtx = ObsidianContext.standard
        var obsCtx2 = obsCtx
        obsCtx2.configDir = paths.configDir
        return ActionItemsContext(
            storePath: paths.configDir.appendingPathComponent("action_items.json"),
            obsidianCtx: obsCtx2,
            userName: Settings.get("user_name", fileURL: paths.configDir.appendingPathComponent("settings.json"))?.string)
    }
}

// MARK: - Regexes

private let _JIRA_RE = try! NSRegularExpression(pattern: "\\b[A-Z][A-Z0-9]+-\\d+\\b", options: [])
private let _GITHUB_RE = try! NSRegularExpression(
    pattern: "https://github\\.com/[\\w.-]+/[\\w.-]+/(?:issues|pull)/\\d+", options: [])
private let _TASK_LINE = try! NSRegularExpression(
    pattern: "^- \\[([ xX])\\]\\s+.*\\s\\^([0-9a-f]{6,})\\s*$", options: [])
private let _SECTION_HDR = try! NSRegularExpression(
    pattern: "^[A-Z][A-Z ]+:$", options: [.anchorsMatchLines])

// MARK: - Public API

public enum ActionItems {

    // ── store ──────────────────────────────────────────────────────────

    /// Load items from the JSON store.
    public static func load(_ ctx: ActionItemsContext) -> [ActionItem] {
        do {
            let raw = try String(contentsOf: ctx.storePath, encoding: .utf8)
            let json = try JSONSerialization.jsonObject(with: raw.data(using: .utf8)!, options: [])
                as? [String: Any]
            if let arr = json?["items"] as? [[String: Any]] {
                return arr.compactMap { dict -> ActionItem? in
                    guard let id = dict["id"] as? String,
                          let text = dict["text"] as? String,
                          let owner = dict["owner"] as? String,
                          let status = dict["status"] as? String,
                          let created = dict["created"] as? String,
                          let last_seen = dict["last_seen"] as? String,
                          let meeting_id = dict["meeting_id"] as? String,
                          let meeting_title = dict["meeting_title"] as? String,
                          let note = dict["note"] as? String,
                          let jira = dict["jira"] as? [String],
                          let github = dict["github"] as? [String],
                          let done_date = dict["done_date"] as? String,
                          let done_reason = dict["done_reason"] as? String
                    else { return nil }
                    return ActionItem(
                        id: id, text: text, owner: owner, status: status,
                        created: created, last_seen: last_seen, meeting_id: meeting_id,
                        meeting_title: meeting_title, note: note,
                        jira: jira, github: github, done_date: done_date, done_reason: done_reason)
                }
            }
        } catch {
            TrnscrbLog.shared.debug("Could not load action items store: \(error)")
        }
        return []
    }

    /// Save items to the JSON store (indent=2, sorted keys, matching Python).
    public static func save(_ items: [ActionItem], _ ctx: ActionItemsContext) {
        do {
            let dir = ctx.storePath.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            // Python: json.dumps({"items": items}, indent=2)
            // Build the dict manually with explicit types
            let itemsDict: [[String: Any]] = items.map { item -> [String: Any] in
                return [
                    "id": item.id, "text": item.text, "owner": item.owner,
                    "status": item.status, "created": item.created, "last_seen": item.last_seen,
                    "meeting_id": item.meeting_id, "meeting_title": item.meeting_title,
                    "note": item.note, "done_date": item.done_date, "done_reason": item.done_reason,
                    "jira": item.jira as AnyObject, "github": item.github as AnyObject,
                ]
            }
            let payload: [String: Any] = ["items": itemsDict]
            let data = try JSONSerialization.data(withJSONObject: payload, options: [.sortedKeys, .prettyPrinted])
            try data.write(to: ctx.storePath, options: [.atomic])
        } catch {
            TrnscrbLog.shared.error("Could not save action items: \(error)")
        }
    }

    /// Open (non-done) items as dicts.
    public static func openItems(_ ctx: ActionItemsContext) -> [[String: String]] {
        load(ctx).filter { $0.status == "open" }.map { $0.toDict() }
    }

    // ── ownership ──────────────────────────────────────────────────────

    /// Classify owner as "self", "unknown", or "other".
    public static func ownerKind(_ owner: String, userName: String?) -> String {
        let name = owner.trimmingCharacters(in: .whitespaces).lowercased()
        if name == "" || name == "unknown" || name == "n/a" || name == "tbd" || name == "none" {
            return "unknown"
        }
        if name == "me" || name == "i" || name == "myself" || name == "self" {
            return "self"
        }
        if let configured = userName,
           !configured.trimmingCharacters(in: .whitespaces).isEmpty {
            let configuredLower = configured.trimmingCharacters(in: .whitespaces).lowercased()
            if configuredLower == name || configuredLower.split(separator: " ").contains(where: { $0 == name }) {
                return "self"
            }
        }
        if looksLikeSelf(owner) { return "self" }
        return "other"
    }

    /// Check if an owner name matches the current user.
    static func looksLikeSelf(_ owner: String) -> Bool {
        let name = owner.lowercased()
        let candidates: [String] = [
            ProcessInfo.processInfo.environment["USER"] ?? "",
            UserDefaults.standard.string(forKey: "TRNSCRB_USER_NAME") ?? "",
        ]
        let stripped = candidates.map { $0.trimmingCharacters(in: .whitespaces).lowercased() }
            .filter { !$0.isEmpty }
        for candidate in stripped {
            if candidate == name || candidate.split(separator: " ").contains(where: { $0 == name }) {
                return true
            }
        }
        return false
    }

    /// Whether an item should be tracked (self-assigned or unassigned).
    static func isMine(_ owner: String?, userName: String?) -> Bool {
        let kind = ownerKind(owner ?? "", userName: userName)
        return kind == "self" || kind == "unknown"
    }

    // ── parsing enrichment ─────────────────────────────────────────────

    /// Extract action items from LLM enrichment text.
    public static func parseActionItems(_ enrichment: String, userName: String?) -> [[String: String]] {
        var items: [[String: String]] = []
        for line in section(enrichment, "ACTION ITEMS:") {
            let stripped = line.trimmingCharacters(in: .whitespaces)
            guard stripped.hasPrefix("-") || stripped.hasPrefix("*") else { continue }
            var body = String(stripped.dropFirst()).trimmingCharacters(in: .whitespaces)
            guard !body.isEmpty else { continue }

            var owner: String = ""
            let ownerRe = try! NSRegularExpression(
                pattern: "\\(owner:\\s*([^)]+)\\)\\s*$", options: [.caseInsensitive])
            if let m = ownerRe.firstMatch(in: body, options: [],
                range: NSRange(location: 0, length: body.utf16.count)) {
                let nsBody = body as NSString
                owner = nsBody.substring(with: m.range(at: 1))
                    .trimmingCharacters(in: .whitespaces)
                body = nsBody.substring(
                    with: NSRange(location: 0, length: m.range.location)).trimmingCharacters(in: .whitespaces)
            }
            guard !body.isEmpty else { continue }
            guard isMine(owner, userName: userName) else { continue }

            items.append([
                "text": body,
                "owner": owner,
                "jira": extractJIRA(body).joined(separator: ", "),
                "github": extractGitHub(body).joined(separator: ", "),
            ])
        }
        return items
    }

    /// Extract 1-based resolved indices from the RESOLVED section.
    public static func parseResolvedIndices(_ enrichment: String) -> [Int] {
        var nums: [Int] = []
        for line in section(enrichment, "RESOLVED:") {
            let ns = line as NSString
            var idx = 0
            while idx < ns.length {
                let range = ns.rangeOfCharacter(from: CharacterSet.decimalDigits,
                                                options: [], range: NSRange(location: idx, length: ns.length - idx))
                guard range.location != NSNotFound else { break }
                let digitStart = range.location
                let digitEnd = ns.rangeOfCharacter(from: CharacterSet.decimalDigits.inverted,
                                                   options: [], range: NSRange(location: digitStart, length: ns.length - digitStart))
                let end = digitEnd.location == NSNotFound ? ns.length : digitEnd.location
                let numStr = (ns as NSString).substring(with: NSRange(location: digitStart, length: end - digitStart))
                if let n = Int(numStr) { nums.append(n) }
                idx = end
            }
        }
        return nums
    }

    // ── recording a meeting ────────────────────────────────────────────

    /// Fold a meeting's action items into the store and refresh the note.
    public static func recordMeeting(
        enrichment: String, openSnapshot: [[String: String]], meetingId: String,
        meetingTitle: String, noteName: String?, when: String, ctx: ActionItemsContext
    ) -> [String: Int] {
        _ = syncFromObsidian(ctx)
        var items = load(ctx)
        var byId: [String: Int] = [:]
        for (i, item) in items.enumerated() {
            byId[item.id] = i
        }

        // 1. Close resolved items
        var resolved = 0
        for idx in parseResolvedIndices(enrichment) {
            guard idx >= 1, idx <= openSnapshot.count else { continue }
            let targetId = openSnapshot[idx - 1]["id"] ?? ""
            guard let targetIdx = byId[targetId] else { continue }
            guard items[targetIdx].status == "open" else { continue }
            items[targetIdx].status = "done"
            items[targetIdx].done_date = when
            items[targetIdx].done_reason = "resolved in \(meetingTitle)"
            resolved += 1
        }

        // 2. Add/refresh action items
        var added = 0
        let parsed = parseActionItems(enrichment, userName: ctx.userName)
        for parsedItem in parsed {
            let itemId = ActionItems.itemId(parsedItem["text"] ?? "")
            if let existingIdx = byId[itemId] {
                items[existingIdx].last_seen = when
                items[existingIdx].jira = joinArrays(items[existingIdx].jira, parsedItem["jira"] ?? "")
                items[existingIdx].github = joinArrays(items[existingIdx].github, parsedItem["github"] ?? "")
            } else {
                let record = ActionItem(
                    id: itemId,
                    text: parsedItem["text"] ?? "",
                    owner: parsedItem["owner"].map { $0.isEmpty ? "Me" : $0 } ?? "Me",
                    status: "open",
                    created: when, last_seen: when,
                    meeting_id: meetingId, meeting_title: meetingTitle,
                    note: noteName ?? "",
                    jira: extractJIRA(parsedItem["text"] ?? ""),
                    github: extractGitHub(parsedItem["text"] ?? ""),
                    done_date: "", done_reason: "")
                items.append(record)
                byId[itemId] = items.count - 1
                added += 1
            }
        }

        save(items, ctx)
        render(ctx)
        TrnscrbLog.shared.info(String(format: "Action items: +%d new, %d resolved (%s)", added, resolved, meetingTitle))
        return ["added": added, "resolved": resolved]
    }

    // ── manual operations ──────────────────────────────────────────────

    /// Mark an item as done.
    public static func resolve(itemId: String, reason: String = "", ctx: ActionItemsContext) -> Bool {
        var items = load(ctx)
        for i in 0..<items.count {
            if items[i].id == itemId && items[i].status == "open" {
                items[i].status = "done"
                items[i].done_date = today()
                items[i].done_reason = reason.isEmpty ? "closed manually" : reason
                save(items, ctx)
                render(ctx)
                return true
            }
        }
        return false
    }

    /// Add a new item manually.
    public static func add(text: String, owner: String = "Me", ctx: ActionItemsContext) -> [String: String]? {
        let text = text.trimmingCharacters(in: .whitespaces)
        guard !text.isEmpty else { return nil }
        var items = load(ctx)
        let itemId = itemId(text)
        guard !items.contains(where: { $0.id == itemId }) else { return nil }
        let record = ActionItem(
            id: itemId, text: text,
            owner: owner.isEmpty ? "Me" : owner, status: "open",
            created: today(), last_seen: today(),
            meeting_id: "", meeting_title: "manual", note: "",
            jira: extractJIRA(text), github: extractGitHub(text),
            done_date: "", done_reason: "")
        items.append(record)
        save(items, ctx)
        render(ctx)
        return record.toDict()
    }

    /// Link JIRA/GitHub references to an item.
    public static func link(itemId: String, jira: String = "", github: String = "", ctx: ActionItemsContext) -> Bool {
        var items = load(ctx)
        for i in 0..<items.count {
            if items[i].id == itemId {
                if !jira.isEmpty {
                    items[i].jira = joinArrays(items[i].jira, jira)
                }
                if !github.isEmpty {
                    items[i].github = joinArrays(items[i].github, github)
                }
                save(items, ctx)
                render(ctx)
                return true
            }
        }
        return false
    }

    // ── Obsidian round-trip ────────────────────────────────────────────

    /// Mark items done whose checkbox was ticked in the Obsidian note.
    public static func syncFromObsidian(_ ctx: ActionItemsContext) -> Int {
        let text = Obsidian.readNote(filename: ctx.obsidianNoteName, ctx: ctx.obsidianCtx)
        guard let text else { return 0 }
        var checked: Set<String> = []
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard let m = _TASK_LINE.firstMatch(in: trimmed, options: [],
                range: NSRange(location: 0, length: trimmed.utf16.count)) else { continue }
            let group1 = (trimmed as NSString).substring(with: m.range(at: 1)).lowercased()
            if group1 == "x" {
                checked.insert((trimmed as NSString).substring(with: m.range(at: 2)))
            }
        }
        var items = load(ctx)
        var changed = 0
        for i in 0..<items.count {
            if checked.contains(items[i].id) && items[i].status == "open" {
                items[i].status = "done"
                items[i].done_date = today()
                items[i].done_reason = "checked in Obsidian"
                changed += 1
            }
        }
        if changed > 0 { save(items, ctx) }
        return changed
    }

    /// Write the Obsidian action-items note from the store.
    public static func render(_ ctx: ActionItemsContext) {
        guard Obsidian.meetingsDir(ctx.obsidianCtx) != nil else { return }
        let items = load(ctx)
        let openItems = items.filter { $0.status == "open" }
        let doneItems = items.filter { $0.status == "done" }
        var lines: [String] = [
            "# Action Items", "",
            "*Maintained by trnscrb — tick a box to close an item. " +
            "Ask Claude to sync these with Jira/GitHub.*", "",
            "## Open (\(openItems.count))", "",
        ]
        if openItems.isEmpty {
            lines.append("*Nothing open.*")
        } else {
            lines += openItems.map { _renderItem($0, done: false) }
        }
        lines += ["", "## Done (\(doneItems.count))", ""]
        let last50 = doneItems.count > 50 ? Array(doneItems.suffix(50)) : doneItems
        if last50.isEmpty {
            lines.append("*Nothing done yet.*")
        } else {
            lines += last50.map { _renderItem($0, done: true) }
        }
        let noteText = lines.joined(separator: "\n") + "\n"
        Obsidian.writeNote(filename: ctx.obsidianNoteName, text: noteText, ctx: ctx.obsidianCtx)
    }

    // ── internal helpers ───────────────────────────────────────────────

    /// ID for an action item text — SHA1 hash, first 10 hex chars.
    public static func itemId(_ text: String) -> String {
        let normalizedText = String(text.lowercased())
        let swiftNormalized = String(try! NSRegularExpression(
            pattern: "[^a-z0-9]+", options: [])
            .stringByReplacingMatches(in: normalizedText, options: [],
                range: NSRange(location: 0, length: normalizedText.utf16.count),
                withTemplate: " ").trimmingCharacters(in: .whitespaces))
        return SHA1.shortHex(swiftNormalized.data(using: .utf8) ?? Data())
    }

    /// Current date string (injectable for tests).
    public static var _today: () -> String = {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd"
        f.locale = Locale(identifier: "en_US_POSIX")
        return f.string(from: Date())
    }

    /// Override for tests: set a fixed date.
    public static func setToday(_ fn: @escaping () -> String) { _today = fn }
}

// MARK: - Private helpers

private func today() -> String { ActionItems._today() }

private func section(_ text: String, _ header: String) -> [String] {
    var lines: [String] = []
    var inside = false
    for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
        let stripped = line.trimmingCharacters(in: .whitespaces)
        if !inside {
            if stripped.uppercased().hasPrefix(header.uppercased()) { inside = true }
            continue
        }
        if _SECTION_HDR.firstMatch(in: stripped, options: [],
                                   range: NSRange(location: 0, length: stripped.utf16.count)) != nil {
            break
        }
        lines.append(String(line))
    }
    return lines
}

private func extractJIRA(_ text: String) -> [String] {
    var result: [String] = []
    let ns = text as NSString
    _JIRA_RE.enumerateMatches(in: text, options: [],
        range: NSRange(location: 0, length: ns.length)) { match, _, _ in
            guard let match else { return }
            result.append(ns.substring(with: match.range))
        }
    return Array(Set(result)).sorted()
}

private func extractGitHub(_ text: String) -> [String] {
    var result: [String] = []
    let ns = text as NSString
    _GITHUB_RE.enumerateMatches(in: text, options: [],
        range: NSRange(location: 0, length: ns.length)) { match, _, _ in
            guard let match else { return }
            result.append(ns.substring(with: match.range))
        }
    return Array(Set(result)).sorted()
}

/// Merge two arrays of strings, deduplicate, sort — matching Python sorted(set(a + b)).
private func joinArrays(_ existing: [String], _ newStr: String) -> [String] {
    let existingArr: [String] = existing
    let new = newStr.split(separator: ",").map { String($0).trimmingCharacters(in: .whitespaces) }
        .filter { !$0.isEmpty }
    let merged = Array(Set(existingArr + new)).sorted()
    return merged
}

private func _renderItem(_ item: ActionItem, done: Bool) -> String {
    let box = done ? "[x]" : "[ ]"
    var fields: [String] = ["[owner:: \(item.owner)]"]
    if !item.note.isEmpty {
        fields.append("[meeting:: [[\(item.note)]]]")
    }
    if done && !item.done_date.isEmpty {
        fields.append("[done:: \(item.done_date)]")
    } else if !item.created.isEmpty {
        fields.append("[created:: \(item.created)]")
    }
    if !item.jira.isEmpty {
        fields.append("[jira:: \(item.jira.joined(separator: ", "))]")
    }
    if !item.github.isEmpty {
        fields.append("[github:: \(item.github.joined(separator: ", "))]")
    }
    return "- \(box) \(item.text)  " + fields.joined() + " ^\(item.id)"
}