import Foundation
import TrnscrbCore

/// MCP (Model Context Protocol) stdio server for the `trnscrb` integration.
///
/// OpenCode launches `trnscrb server` as a child process and speaks
/// newline-delimited JSON-RPC over stdin/stdout. This replaces the Python
/// `trnscrb/mcp_server.py`, exposing the same read/write tools on top of
/// `TrnscrbCore`.
enum MCPServer {
    static let protocolVersion = "2024-11-05"

    static func run() -> Never {
        while let line = readLine() {
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !trimmed.isEmpty,
                  let data = trimmed.data(using: .utf8),
                  let message = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
            else { continue }
            handle(message)
        }
        exit(0)
    }

    private static func handle(_ message: [String: Any]) {
        let id = message["id"]
        guard let method = message["method"] as? String else { return }

        switch method {
        case "initialize":
            reply(id, [
                "protocolVersion": protocolVersion,
                "capabilities": ["tools": [:] as [String: Any]],
                "serverInfo": ["name": "trnscrb", "version": TrnscrbCliVersion],
            ])
        case "notifications/initialized", "notifications/cancelled":
            break  // notifications take no response
        case "ping":
            reply(id, [:])
        case "tools/list":
            reply(id, ["tools": toolDefinitions])
        case "tools/call":
            let params = message["params"] as? [String: Any] ?? [:]
            let name = params["name"] as? String ?? ""
            let args = params["arguments"] as? [String: Any] ?? [:]
            do {
                let text = try call(name, args)
                reply(id, ["content": [["type": "text", "text": text]]])
            } catch {
                reply(id, [
                    "content": [["type": "text", "text": "error: \(error)"]],
                    "isError": true,
                ])
            }
        default:
            if id != nil {
                errorReply(id, code: -32601, message: "method not found: \(method)")
            }
        }
    }

    // MARK: - Transport

    private static func reply(_ id: Any?, _ result: [String: Any]) {
        guard let id else { return }
        write(["jsonrpc": "2.0", "id": id, "result": result])
    }

    private static func errorReply(_ id: Any?, code: Int, message: String) {
        guard let id else { return }
        write(["jsonrpc": "2.0", "id": id, "error": ["code": code, "message": message]])
    }

    private static func write(_ object: [String: Any]) {
        guard let data = try? JSONSerialization.data(withJSONObject: object),
              let text = String(data: data, encoding: .utf8) else { return }
        print(text)
        fflush(stdout)
    }

    // MARK: - Tools

    private static func obj(_ properties: [String: Any], required: [String] = []) -> [String: Any] {
        ["type": "object", "properties": properties, "required": required]
    }

    private static let str: [String: Any] = ["type": "string"]
    private static let integer: [String: Any] = ["type": "integer"]

    private static var toolDefinitions: [[String: Any]] {
        func tool(_ name: String, _ description: String, _ schema: [String: Any]) -> [String: Any] {
            ["name": name, "description": description, "inputSchema": schema]
        }
        return [
            tool("list_transcripts", "List all saved meeting transcripts (most recent first).",
                 obj([:])),
            tool("get_transcript", "Return the full text of a saved transcript.",
                 obj(["transcript_id": str], required: ["transcript_id"])),
            tool("search_transcripts", "Search transcripts by keyword and meaning, fused.",
                 obj(["query": str, "since": str, "until": str, "speaker": str], required: ["query"])),
            tool("semantic_search", "Search transcripts by meaning only.",
                 obj(["query": str, "limit": integer], required: ["query"])),
            tool("get_last_transcript", "The most recently completed transcript.", obj([:])),
            tool("get_current_transcript", "Transcript text captured so far in the live recording.", obj([:])),
            tool("recording_status", "Whether a meeting recording is active.", obj([:])),
            tool("start_recording", "Start recording a meeting.", obj([:])),
            tool("stop_recording", "Stop the meeting recording.", obj(["meeting_name": str])),
            tool("start_dictation", "Start a mic-only dictation.",
                 obj(["preset": str, "save_note": ["type": "boolean"]])),
            tool("stop_dictation", "Stop the dictation and transcribe it.", obj([:])),
            tool("enrich_transcript", "LLM summary + action items for a transcript.",
                 obj(["transcript_id": str], required: ["transcript_id"])),
            tool("get_weekly_transcripts", "Transcripts for an ISO week, concatenated.",
                 obj(["week": str])),
            tool("get_weekly_summaries", "Saved weekly summaries for a year.",
                 obj(["year": str])),
            tool("list_glossary", "Show the custom vocabulary.", obj([:])),
            tool("add_glossary_terms", "Add canonical terms to the glossary.",
                 obj(["terms": ["type": "array", "items": str]], required: ["terms"])),
            tool("add_glossary_correction", "Teach a misheard phrase → term.",
                 obj(["misheard": str, "correct": str], required: ["misheard", "correct"])),
            tool("remove_glossary_term", "Remove a glossary term.",
                 obj(["term": str], required: ["term"])),
            tool("suggest_glossary_terms", "Propose glossary terms from recent transcripts.", obj([:])),
            tool("list_action_items", "Tracked action items.",
                 obj(["status": str])),
            tool("add_action_item", "Add a tracked action item.",
                 obj(["text": str, "owner": str], required: ["text"])),
            tool("resolve_action_item", "Mark an action item done.",
                 obj(["item_id": str, "reason": str], required: ["item_id"])),
            tool("link_action_item", "Attach a Jira key or GitHub URL to an item.",
                 obj(["item_id": str, "jira": str, "github": str], required: ["item_id"])),
            tool("dictation_list", "List saved dictation notes.",
                 obj(["meeting": str])),
            tool("dictation_draft", "LLM draft pass over one dictation note.",
                 obj(["transcript_id": str], required: ["transcript_id"])),
            tool("dictation_draft_all", "LLM draft pass over every dictation note.", obj([:])),
        ]
    }

    // MARK: - Dispatch

    private static func call(_ name: String, _ args: [String: Any]) throws -> String {
        let paths = StoragePaths.standard
        switch name {
        case "list_transcripts":
            let rows = Storage.listTranscripts(paths).map { entry -> String in
                "\(entry.id)  (\(entry.modified.prefix(16)))  \(entry.size) bytes"
            }
            return rows.isEmpty ? "No transcripts found." : rows.joined(separator: "\n")

        case "get_transcript":
            let id = args["transcript_id"] as? String ?? ""
            return Storage.readTranscript(id, paths: paths) ?? "Transcript '\(id)' not found."

        case "search_transcripts":
            let query = args["query"] as? String ?? ""
            let result = hybrid(
                query: query,
                paths: paths,
                since: args["since"] as? String ?? "",
                until: args["until"] as? String ?? "",
                speaker: args["speaker"] as? String ?? "",
                limit: 20)
            if result.results.isEmpty { return "No matches for '\(query)'." }
            return result.results.map { "\($0.citation)\n\($0.text)" }.joined(separator: "\n\n")

        case "semantic_search":
            let query = args["query"] as? String ?? ""
            let limit = args["limit"] as? Int ?? 8
            guard let index = ONNXVectorIndex(cacheDirURL: paths.configDir),
                  index.isAvailable else {
                return "Semantic search is unavailable (run `trnscrb warm-search`)."
            }
            let hits = index.search(query: query, k: limit)
            if hits.isEmpty { return "No relevant passages for '\(query)'." }
            return hits.map {
                "[\(String(format: "%.2f", $0.score))] \($0.transcriptId) @ \($0.timestamp)\n\($0.text)"
            }.joined(separator: "\n\n")

        case "get_last_transcript":
            guard let newest = Storage.listTranscripts(paths).first,
                  let text = Storage.readTranscript(newest.id, paths: paths) else {
                return "No transcripts yet."
            }
            return text

        case "get_current_transcript":
            guard let live = Storage.getLiveSession(paths: paths),
                  let text = try? String(contentsOf: live, encoding: .utf8) else {
                return "No recording in progress."
            }
            return text

        case "recording_status":
            if let live = Storage.getLiveSession(paths: paths) {
                return "Recording: \(live.lastPathComponent)"
            }
            return "Idle."

        case "start_recording":
            try signalApp("SIGUSR1")
            return "Start signal sent to the menu-bar app."

        case "stop_recording":
            try signalApp("SIGUSR1")
            return "Stop signal sent to the menu-bar app."

        case "start_dictation":
            let preset = args["preset"] as? String ?? "message"
            let saveNote = args["save_note"] as? Bool ?? true
            Storage.writeDictationStartRequest(preset: preset, saveNote: saveNote, paths: paths)
            try signalApp("SIGUSR2")
            return "Dictation started (\(preset))."

        case "stop_dictation":
            try signalApp("SIGUSR2")
            return "Dictation stop signal sent."

        case "enrich_transcript":
            let id = args["transcript_id"] as? String ?? ""
            guard let text = Storage.readTranscript(id, paths: paths) else {
                return "Transcript '\(id)' not found."
            }
            let ctx = ActionItemsContext.standard(paths: paths)
            let snapshot = ActionItems.openItems(ctx)
            let result = try Enricher.enrichTranscript(text, settings: Settings.load())
            let target = paths.notesDir.appendingPathComponent("\(id).txt")
            let combined = result.enrichedTranscript + "\n\n"
                + String(repeating: "=", count: 60) + "\n\n" + result.enrichment
            Storage.saveTranscript(target, combined, paths: paths)
            _ = ActionItems.recordMeeting(
                enrichment: result.enrichment, openSnapshot: snapshot,
                meetingId: id, meetingTitle: id, noteName: nil,
                when: ISO8601DateFormatter().string(from: Date()), ctx: ctx)
            return result.enrichment

        case "get_weekly_transcripts":
            return weeklyTranscripts(args["week"] as? String ?? "", paths: paths)

        case "get_weekly_summaries":
            let year = args["year"] as? String ?? String(Calendar.current.component(.year, from: Date()))
            let entries = (try? FileManager.default.contentsOfDirectory(
                at: paths.notesDir, includingPropertiesForKeys: nil)) ?? []
            let files = entries.filter {
                $0.lastPathComponent.hasPrefix("weekly-\(year)-W")
            }.sorted { $0.lastPathComponent < $1.lastPathComponent }
            guard !files.isEmpty else { return "No weekly summaries for \(year)." }
            return files.compactMap { try? String(contentsOf: $0, encoding: .utf8) }
                .joined(separator: "\n\n")

        case "list_glossary":
            let entries = glossaryLoad(paths: paths)
            guard !entries.isEmpty else { return "Glossary is empty." }
            return entries.map { entry -> String in
                let term = entry["term"] as? String ?? ""
                let aliases = (entry["aliases"] as? [String] ?? []).joined(separator: ", ")
                return aliases.isEmpty ? term : "\(term)  (aliases: \(aliases))"
            }.joined(separator: "\n")

        case "add_glossary_terms":
            let terms = args["terms"] as? [String] ?? []
            let entries = glossaryAddTerms(terms.map { ["term": $0, "aliases": [String]()] }, paths: paths)
            return "Glossary now has \(entries.count) term(s)."

        case "add_glossary_correction":
            let heard = args["misheard"] as? String ?? ""
            let correct = args["correct"] as? String ?? ""
            let entries = glossaryAddTerms([["term": correct, "aliases": [heard]]], paths: paths)
            return "Taught '\(heard)' → '\(correct)'. Glossary now has \(entries.count) term(s)."

        case "remove_glossary_term":
            let term = args["term"] as? String ?? ""
            return glossaryRemoveTerm(term, paths: paths)
                ? "Removed '\(term)'." : "'\(term)' was not in the glossary."

        case "suggest_glossary_terms":
            let suggestions = glossarySuggestFromTranscripts(paths: paths)
            guard !suggestions.isEmpty else { return "No suggestions." }
            return suggestions.map { entry -> String in
                let term = entry["term"] as? String ?? ""
                let count = entry["count"].map { "\($0)" } ?? "?"
                return "\(term)  (\(count)×)"
            }.joined(separator: "\n")

        case "list_action_items":
            let ctx = ActionItemsContext.standard(paths: paths)
            let wanted = args["status"] as? String ?? "open"
            let items = ActionItems.load(ctx).filter { wanted == "all" || $0.status == wanted }
            guard !items.isEmpty else { return "No action items." }
            return items.map { "\($0.status == "done" ? "[x]" : "[ ]") \($0.text)  (\($0.id))" }
                .joined(separator: "\n")

        case "add_action_item":
            let ctx = ActionItemsContext.standard(paths: paths)
            let text = args["text"] as? String ?? ""
            let owner = args["owner"] as? String ?? "Me"
            guard let item = ActionItems.add(text: text, owner: owner, ctx: ctx) else {
                return "Could not add the action item."
            }
            return "Added \(item["id"] ?? ""): \(text)"

        case "resolve_action_item":
            let ctx = ActionItemsContext.standard(paths: paths)
            let id = args["item_id"] as? String ?? ""
            let reason = args["reason"] as? String ?? ""
            return ActionItems.resolve(itemId: id, reason: reason, ctx: ctx)
                ? "Resolved \(id)." : "No open item \(id)."

        case "link_action_item":
            let ctx = ActionItemsContext.standard(paths: paths)
            let id = args["item_id"] as? String ?? ""
            let jira = args["jira"] as? String ?? ""
            let github = args["github"] as? String ?? ""
            return ActionItems.link(itemId: id, jira: jira, github: github, ctx: ctx)
                ? "Linked \(id)." : "No item \(id)."

        case "dictation_list":
            let filter = (args["meeting"] as? String ?? "").lowercased()
            let notes = Storage.listTranscripts(paths).filter {
                $0.id.hasPrefix("message-") || $0.id.hasPrefix("brain-dump")
            }.filter { filter.isEmpty || $0.id.lowercased().contains(filter) }
            guard !notes.isEmpty else { return "No dictation notes." }
            return notes.map { "\($0.id)  (\($0.modified.prefix(16)))" }.joined(separator: "\n")

        case "dictation_draft":
            let id = args["transcript_id"] as? String ?? ""
            guard let text = Storage.readTranscript(id, paths: paths) else {
                return "No dictation note '\(id)'."
            }
            return try Enricher.draftDictation(noteBody(text), settings: Settings.load())

        case "dictation_draft_all":
            let notes = Storage.listTranscripts(paths).filter {
                $0.id.hasPrefix("message-") || $0.id.hasPrefix("brain-dump")
            }
            guard !notes.isEmpty else { return "No dictation notes." }
            var done = 0
            for entry in notes {
                guard let text = Storage.readTranscript(entry.id, paths: paths) else { continue }
                let body = noteBody(text)
                guard !body.isEmpty else { continue }
                if let draft = try? Enricher.draftDictation(body, settings: Settings.load()) {
                    let path = paths.notesDir.appendingPathComponent("\(entry.id)-draft.txt")
                    Storage.saveTranscript(path, draft, paths: paths)
                    done += 1
                }
            }
            return "Drafted \(done) note(s)."

        default:
            throw EnricherError.failed("unknown tool '\(name)'")
        }
    }

    // MARK: - Helpers

    private static func signalApp(_ name: String) throws {
        guard let state = Storage.readAppState(),
              let pid = state["pid"]?.number else {
            throw EnricherError.failed("Trnscrb isn't running — start it with `trnscrb start`.")
        }
        let task = Process()
        task.executableURL = URL(fileURLWithPath: "/usr/bin/kill")
        task.arguments = ["-\(name)", "\(Int32(pid))"]
        try task.run()
        task.waitUntilExit()
        guard task.terminationStatus == 0 else {
            throw EnricherError.failed("Could not signal the app (kill exit \(task.terminationStatus)).")
        }
    }

    private static func noteBody(_ note: String) -> String {
        if let range = note.range(of: "\n\n") {
            return String(note[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return note.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func weeklyTranscripts(_ week: String, paths: StoragePaths) -> String {
        let calendar = Calendar.current
        var monday = Date()
        if !week.isEmpty, let year = Int(week.split(separator: "-W").first ?? ""),
           let weekNumber = Int(week.split(separator: "-W").last ?? "") {
            monday = calendar.date(
                from: DateComponents(weekday: 2, weekOfYear: weekNumber, yearForWeekOfYear: year))
                ?? Date()
        } else {
            let today = Date()
            monday = calendar.date(byAdding: .day, value: -7, to: today) ?? today
        }
        let friday = calendar.date(byAdding: .day, value: 4, to: monday) ?? monday
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyy-MM-dd"

        var out: [String] = []
        for entry in Storage.listTranscripts(paths) {
            let day = String(entry.id.prefix(10))
            guard let date = formatter.date(from: day),
                  date >= calendar.startOfDay(for: monday),
                  date <= calendar.startOfDay(for: friday) else { continue }
            if let text = Storage.readTranscript(entry.id, paths: paths) {
                out.append("--- \(entry.name) ---\n\(text)")
            }
        }
        return out.isEmpty ? "No transcripts for that week." : out.joined(separator: "\n\n")
    }
}
