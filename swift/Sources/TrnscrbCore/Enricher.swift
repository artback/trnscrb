import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// LLM enrichment: summaries, action items, speaker names, drafts, and the
/// weekly/annual rollups. Mirrors `trnscrb/enricher.py`.
///
/// Seven providers are supported. Two drive a locally installed CLI
/// (`claude`, `opencode`); the rest speak HTTP (Ollama, and the
/// OpenAI-compatible trio llama.cpp / LM Studio / OpenAI), plus Anthropic.
/// The provider comes from `settings.json` → `enrich.provider`.
public struct EnrichProviderConfig: Sendable {
    public var provider: String
    public var endpoint: String
    public var apiKey: String
    public var model: String

    public var label: String {
        switch provider {
        case "claude_code": return "Claude Code"
        case "opencode": return "OpenCode"
        case "ollama": return "Ollama API"
        case "llama_cpp": return "llama.cpp"
        case "lmstudio": return "LM Studio"
        case "anthropic": return "Anthropic"
        case "openai": return "OpenAI"
        default: return provider
        }
    }
}

public struct EnrichResult: Sendable {
    public var enrichment: String
    public var speakerMap: [String: String]
    public var enrichedTranscript: String
    public var provider: String
    public var model: String
}

public enum EnricherError: Error, CustomStringConvertible {
    case unavailable(String)
    case failed(String)

    public var description: String {
        switch self {
        case .unavailable(let m): return m
        case .failed(let m): return m
        }
    }
}

public enum Enricher {
    // MARK: Provider resolution

    static let providerOrder = [
        "claude_code", "opencode", "ollama", "llama_cpp", "lmstudio", "anthropic", "openai",
    ]
    static let openAICompatible: Set<String> = ["llama_cpp", "lmstudio", "openai"]

    static let defaultEndpoints: [String: String] = [
        "claude_code": "",
        "opencode": "",
        "ollama": "http://127.0.0.1:11434",
        "llama_cpp": "http://127.0.0.1:8080",
        "lmstudio": "http://127.0.0.1:1234",
        "anthropic": "https://api.anthropic.com",
        "openai": "https://api.openai.com/v1",
    ]

    public static func normalizeProvider(_ raw: String?) -> String {
        let normalized = (raw ?? "").trimmingCharacters(in: .whitespaces)
            .lowercased().replacingOccurrences(of: ".", with: "_")
        return providerOrder.contains(normalized) ? normalized : "llama_cpp"
    }

    public static func normalizeEndpoint(_ provider: String, _ endpoint: String?) -> String {
        let name = normalizeProvider(provider)
        if name == "claude_code" || name == "opencode" { return "" }
        var value = (endpoint ?? "").trimmingCharacters(in: .whitespaces)
        if value.isEmpty { value = defaultEndpoints[name] ?? "" }
        while value.hasSuffix("/") { value.removeLast() }
        if openAICompatible.contains(name) && !value.hasSuffix("/v1") {
            value += "/v1"
        }
        return value
    }

    /// The provider configured in settings, with its profile merged in.
    public static func activeConfig(
        provider override: String? = nil,
        model modelOverride: String? = nil,
        settings: JSONValue = Settings.load()
    ) -> EnrichProviderConfig {
        let enrich = settings["enrich"]?.object ?? [:]
        let provider = normalizeProvider(override ?? enrich["provider"]?.string)
        let profiles = enrich["profiles"]?.object ?? [:]
        let profile = profiles[provider]?.object ?? [:]

        let endpoint = normalizeEndpoint(provider, profile["endpoint"]?.string)
        let apiKey = profile["api_key"]?.string ?? ""
        let configuredModel = (profile["model"]?.string ?? "")
            .trimmingCharacters(in: .whitespaces)
        let model = (modelOverride ?? "").isEmpty ? configuredModel : modelOverride!

        return EnrichProviderConfig(
            provider: provider, endpoint: endpoint, apiKey: apiKey, model: model)
    }

    // MARK: Completion

    /// Send one prompt to the configured provider and return its text.
    public static func complete(_ prompt: String, config: EnrichProviderConfig) throws -> String {
        switch config.provider {
        case "claude_code":
            return try runClaudeCode(prompt, config)
        case "opencode":
            return try runOpenCode(prompt, config)
        case "ollama":
            return try runOllama(prompt, config)
        case "anthropic":
            return try runAnthropic(prompt, config)
        default:
            return try runOpenAICompatible(prompt, config)
        }
    }

    private static func runClaudeCode(_ prompt: String, _ config: EnrichProviderConfig) throws -> String {
        guard let cli = which("claude") else {
            throw EnricherError.unavailable(
                "`claude` CLI not found on PATH. Install it from https://claude.ai/code")
        }
        let model = config.model.isEmpty ? "sonnet" : config.model
        let result = try run(
            cli, ["-p", prompt, "--model", model, "--output-format", "text"],
            timeout: 120)
        let content = result.stdout.trimmingCharacters(in: .whitespacesAndNewlines)
        if result.status != 0 {
            let err = result.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            throw EnricherError.failed("Claude Code CLI failed: \(err.isEmpty ? "unknown error" : err)")
        }
        guard !content.isEmpty else {
            throw EnricherError.failed("Claude Code CLI returned an empty response.")
        }
        return content
    }

    private static func runOpenCode(_ prompt: String, _ config: EnrichProviderConfig) throws -> String {
        guard let cli = which("opencode") else {
            throw EnricherError.unavailable(
                "`opencode` CLI not found on PATH. Install it from https://opencode.ai")
        }
        var args = ["run", "--format", "json", "--log-level", "none", prompt]
        if !config.model.isEmpty {
            args.append(contentsOf: ["--model", config.model])
        }
        let result = try run(cli, args, timeout: 120)

        // JSON Lines: keep the text parts, in order.
        var parts: [String] = []
        for line in result.stdout.split(separator: "\n") {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            guard !trimmed.isEmpty,
                  let data = trimmed.data(using: .utf8),
                  let entry = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                  entry["type"] as? String == "text",
                  let part = entry["part"] as? [String: Any],
                  let text = (part["text"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines),
                  !text.isEmpty
            else { continue }
            parts.append(text)
        }
        let content = parts.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
        if result.status != 0 && content.isEmpty {
            let err = result.stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            throw EnricherError.failed("OpenCode CLI failed: \(err.isEmpty ? "unknown error" : err)")
        }
        guard !content.isEmpty else {
            throw EnricherError.failed("OpenCode CLI returned an empty response.")
        }
        return content
    }

    private static func runOllama(_ prompt: String, _ config: EnrichProviderConfig) throws -> String {
        let payload: [String: Any] = [
            "model": config.model,
            "stream": false,
            "messages": [["role": "user", "content": prompt]],
        ]
        let json = try postJSON(
            url: config.endpoint + "/api/chat", payload: payload,
            headers: ["Content-Type": "application/json"], timeout: 120)
        let message = json["message"] as? [String: Any] ?? [:]
        let content = (message["content"] as? String ?? "")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !content.isEmpty else {
            throw EnricherError.failed("Ollama returned an empty response.")
        }
        return content
    }

    private static func runAnthropic(_ prompt: String, _ config: EnrichProviderConfig) throws -> String {
        guard !config.apiKey.isEmpty else {
            throw EnricherError.failed("Anthropic API key is required.")
        }
        let payload: [String: Any] = [
            "model": config.model,
            "max_tokens": 1024,
            "messages": [["role": "user", "content": prompt]],
        ]
        let json = try postJSON(
            url: config.endpoint + "/v1/messages", payload: payload,
            headers: [
                "Content-Type": "application/json",
                "x-api-key": config.apiKey,
                "anthropic-version": "2023-06-01",
            ],
            timeout: 120)
        let blocks = json["content"] as? [[String: Any]] ?? []
        let text = blocks.compactMap { $0["text"] as? String }
            .joined(separator: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else {
            throw EnricherError.failed("Anthropic returned an empty response.")
        }
        return text
    }

    private static func runOpenAICompatible(
        _ prompt: String, _ config: EnrichProviderConfig
    ) throws -> String {
        let payload: [String: Any] = [
            "model": config.model,
            "max_tokens": 1024,
            "messages": [["role": "user", "content": prompt]],
        ]
        var headers = ["Content-Type": "application/json"]
        let key = config.apiKey.isEmpty ? "local" : config.apiKey
        headers["Authorization"] = "Bearer \(key)"

        let json = try postJSON(
            url: config.endpoint + "/chat/completions", payload: payload,
            headers: headers, timeout: 120)
        let choices = json["choices"] as? [[String: Any]] ?? []
        guard let first = choices.first else {
            throw EnricherError.failed("Provider returned no choices.")
        }
        let message = first["message"] as? [String: Any] ?? [:]
        var content: String
        if let text = message["content"] as? String {
            content = text
        } else if let blocks = message["content"] as? [[String: Any]] {
            content = blocks.compactMap { $0["text"] as? String }.joined(separator: "\n")
        } else {
            content = ""
        }
        content = content.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !content.isEmpty else {
            throw EnricherError.failed("Provider returned an empty response.")
        }
        return content
    }

    // MARK: Prompts

    static let enrichPrompt = """
    You are analyzing a meeting transcript.{context}

    Transcript:
    {transcript}
    {reconcile}
    Provide:
    1. A short title (3-6 words, no quotes) naming what the meeting was about
    2. A brief summary (2-3 sentences)
    3. Action items that the user — the speaker labelled "Me" — personally committed \
    to. Do NOT include tasks owned by other participants.
    4. Inferred speaker names — if speakers appear as SPEAKER_00, SPEAKER_01 etc., \
    infer their names or roles from the conversation

    Respond in exactly this format:

    TITLE:
    <3-6 word title>

    SUMMARY:
    <summary here>

    ACTION ITEMS:
    - <item> (Owner: Me)

    SPEAKER MAPPING:
    - SPEAKER_00 → <inferred name or "Participant 1">
    - SPEAKER_01 → <inferred name or "Participant 2">
    {resolved_format}
    """

    static let draftPrompt = """
    You are turning a raw dictation into a clear draft the user can paste.

    The dictation below is the user's unedited speech — their phrasing, fillers,
    and asides included. Rewrite it into a clean, well-structured draft.

    Rules:
    - Keep the user's voice, intent, and every substantive point.
    - Fix only what an editor would: drop hesitation fillers, tighten repeats and
      run-ons, group related points, add light structure where it helps.
    - Do not invent facts, change the meaning, or add content the dictation does
      not imply.

    DICTATION:
    {dictation}

    DRAFT:
    """

    static let weeklyPrompt = """
    You are summarizing a software engineer's week based on their meeting transcripts.

    The transcripts below are from meetings that took place during the week of {week_start} to {week_end}.
    Focus ONLY on work-related content. Skip personal conversations, small talk, and non-work topics.

    Transcripts:
    {transcripts}

    Produce a weekly summary suitable for inclusion in an annual performance review. Structure it as:

    WEEKLY SUMMARY ({week_start} — {week_end}):

    KEY ACCOMPLISHMENTS:
    - Concrete things completed, shipped, or decided this week

    ONGOING WORK:
    - Projects or tasks in progress, with current status

    COLLABORATION:
    - Who you worked with and on what (team members, stakeholders)

    DECISIONS MADE:
    - Important technical or product decisions from meetings

    ACTION ITEMS CARRIED FORWARD:
    - Open items that need follow-up next week

    Keep it factual and concise. Use bullet points. Attribute work to specific people where possible.
    """

    static let annualPrompt = """
    You are compiling a software engineer's annual summary from their weekly summaries.

    Weekly summaries:
    {summaries}

    Produce a comprehensive annual review summary structured as:

    ANNUAL SUMMARY ({year}):

    IMPACT & KEY ACCOMPLISHMENTS:
    - Major projects shipped or milestones reached
    - Group related accomplishments into themes

    TECHNICAL CONTRIBUTIONS:
    - Architecture decisions, infrastructure improvements, tooling

    COLLABORATION & LEADERSHIP:
    - Cross-team work, mentoring, knowledge sharing

    GROWTH AREAS:
    - Skills developed, new technologies adopted

    THEMES:
    - Recurring focus areas throughout the year

    Be specific and quantitative where possible. This should read like a self-review document.
    """

    /// `~/.config/trnscrb/prompts/<name>.md` when present, else the built-in.
    static func loadPrompt(_ name: String, _ fallback: String,
                           paths: StoragePaths = .standard) -> String {
        let url = paths.configDir
            .appendingPathComponent("prompts")
            .appendingPathComponent("\(name).md")
        guard let text = try? String(contentsOf: url, encoding: .utf8),
              !text.isEmpty else { return fallback }
        return text
    }

    // MARK: Enrichment

    public static func enrichTranscript(
        _ text: String,
        calendarEvent: (title: String, attendees: [String])? = nil,
        openItems: [String]? = nil,
        provider: String? = nil,
        settings: JSONValue = Settings.load()
    ) throws -> EnrichResult {
        let config = activeConfig(provider: provider, settings: settings)

        var context = ""
        if let event = calendarEvent {
            context = "\nMeeting: \(event.title)"
            if !event.attendees.isEmpty {
                context += "\nKnown attendees: \(event.attendees.joined(separator: ", "))"
            }
        }

        var reconcile = ""
        var resolvedFormat = ""
        if let items = openItems, !items.isEmpty {
            let listing = items.enumerated()
                .map { "\($0.offset + 1). \($0.element)" }
                .joined(separator: "\n")
            reconcile = "\nYour open action items from earlier meetings:\n\(listing)\n"
            resolvedFormat = "\n\nRESOLVED:\n<comma-separated numbers of the open items above "
                + "that THIS meeting completed, or \"none\">"
        }

        let prompt = enrichPrompt
            .replacingOccurrences(of: "{context}", with: context)
            .replacingOccurrences(of: "{transcript}", with: text)
            .replacingOccurrences(of: "{reconcile}", with: reconcile)
            .replacingOccurrences(of: "{resolved_format}", with: resolvedFormat)

        let enrichment = try complete(prompt, config: config)
        let speakerMap = parseSpeakerMap(enrichment)
        return EnrichResult(
            enrichment: enrichment,
            speakerMap: speakerMap,
            enrichedTranscript: applySpeakerMap(text, speakerMap),
            provider: config.provider,
            model: config.model)
    }

    public static func draftDictation(
        _ text: String,
        provider: String? = nil,
        settings: JSONValue = Settings.load()
    ) throws -> String {
        let config = activeConfig(provider: provider, settings: settings)
        let template = loadPrompt("draft", draftPrompt)
        let prompt = template.replacingOccurrences(of: "{dictation}", with: text)
        return try complete(prompt, config: config)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    public static func weeklySummary(
        transcripts: [(name: String, text: String)],
        weekStart: String,
        weekEnd: String,
        promptOverride: String? = nil,
        provider: String? = nil,
        settings: JSONValue = Settings.load()
    ) throws -> String {
        let config = activeConfig(provider: provider, settings: settings)
        let combined = transcripts
            .map { "\n--- \($0.name) ---\n\($0.text)\n" }
            .joined()
        let template = promptOverride ?? loadPrompt("weekly", weeklyPrompt)
        let prompt = template
            .replacingOccurrences(of: "{week_start}", with: weekStart)
            .replacingOccurrences(of: "{week_end}", with: weekEnd)
            .replacingOccurrences(of: "{transcripts}", with: combined)
        return try complete(prompt, config: config)
    }

    public static func annualSummary(
        summaries: [(name: String, text: String)],
        year: String,
        promptOverride: String? = nil,
        provider: String? = nil,
        settings: JSONValue = Settings.load()
    ) throws -> String {
        let config = activeConfig(provider: provider, settings: settings)
        let combined = summaries
            .map { "\n--- \($0.name) ---\n\($0.text)\n" }
            .joined()
        let template = promptOverride ?? loadPrompt("annual", annualPrompt)
        let prompt = template
            .replacingOccurrences(of: "{summaries}", with: combined)
            .replacingOccurrences(of: "{year}", with: year)
        return try complete(prompt, config: config)
    }

    // MARK: Enrichment parsing

    public static func parseSpeakerMap(_ enrichment: String) -> [String: String] {
        var map: [String: String] = [:]
        var inSection = false
        for line in enrichment.split(separator: "\n", omittingEmptySubsequences: false) {
            let text = String(line)
            if text.trimmingCharacters(in: .whitespaces).hasPrefix("SPEAKER MAPPING:") {
                inSection = true
                continue
            }
            guard inSection else { continue }

            var separator: String?
            for candidate in ["→", "->", ":"] where text.contains(candidate) {
                separator = candidate
                break
            }
            if let separator {
                let parts = text.components(separatedBy: separator)
                guard parts.count >= 2 else { continue }
                let raw = parts[0]
                    .trimmingCharacters(in: .whitespaces)
                    .trimmingCharacters(in: CharacterSet(charactersIn: "- "))
                    .trimmingCharacters(in: .whitespaces)
                var name = parts.dropFirst().joined(separator: separator)
                    .trimmingCharacters(in: .whitespaces)
                    .trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                // The colon separator can appear inside a name; keep it whole.
                if separator != ":" {
                    name = parts[1].trimmingCharacters(in: .whitespaces)
                        .trimmingCharacters(in: CharacterSet(charactersIn: "\""))
                }
                if !raw.isEmpty { map[raw] = name }
            } else if !text.trimmingCharacters(in: .whitespaces).isEmpty,
                      !text.trimmingCharacters(in: .whitespaces).hasPrefix("-") {
                break
            }
        }
        return map
    }

    public static func applySpeakerMap(_ text: String, _ map: [String: String]) -> String {
        var out = text
        for (raw, name) in map {
            out = out.replacingOccurrences(of: "[\(raw)]", with: "[\(name)]")
        }
        return out
    }

    /// SUMMARY + ACTION ITEMS, without the TITLE line or SPEAKER MAPPING section.
    public static func summaryBlock(_ enrichment: String) -> String {
        let lines = enrichment.split(separator: "\n", omittingEmptySubsequences: false)
            .map(String.init)
        var started = false
        var out: [String] = []
        for line in lines {
            let stripped = line.trimmingCharacters(in: .whitespaces)
            if !started {
                if stripped.hasPrefix("SUMMARY:") { started = true } else { continue }
            }
            if stripped.hasPrefix("SPEAKER MAPPING:") { break }
            out.append(line)
        }
        var result = out.joined(separator: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        if result.isEmpty {
            var cut: [String] = []
            for line in lines {
                if line.trimmingCharacters(in: .whitespaces).hasPrefix("SPEAKER MAPPING:") { break }
                cut.append(line)
            }
            result = cut.joined(separator: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return result
    }

    // MARK: Process / HTTP helpers

    struct ProcessResult {
        var status: Int32
        var stdout: String
        var stderr: String
    }

    static func which(_ name: String) -> String? {
        let envPath = ProcessInfo.processInfo.environment["PATH"] ?? ""
        for dir in envPath.split(separator: ":") {
            let candidate = "\(dir)/\(name)"
            if FileManager.default.isExecutableFile(atPath: candidate) { return candidate }
        }
        for dir in ["/opt/homebrew/bin", "/usr/local/bin", "/usr/bin"] {
            let candidate = "\(dir)/\(name)"
            if FileManager.default.isExecutableFile(atPath: candidate) { return candidate }
        }
        return nil
    }

    static func run(_ executable: String, _ args: [String],
                    timeout: TimeInterval) throws -> ProcessResult {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: executable)
        process.arguments = args
        let outPipe = Pipe()
        let errPipe = Pipe()
        process.standardOutput = outPipe
        process.standardError = errPipe
        process.standardInput = FileHandle.nullDevice

        do { try process.run() } catch {
            throw EnricherError.failed("Could not run \(executable): \(error)")
        }

        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning && Date() < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if process.isRunning {
            process.terminate()
            throw EnricherError.failed("\(executable) timed out after \(Int(timeout))s")
        }

        let out = String(data: outPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        let err = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
        return ProcessResult(status: process.terminationStatus, stdout: out, stderr: err)
    }

    static func postJSON(
        url: String, payload: [String: Any], headers: [String: String], timeout: TimeInterval
    ) throws -> [String: Any] {
        guard let url = URL(string: url) else {
            throw EnricherError.failed("Invalid endpoint URL")
        }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = timeout
        for (key, value) in headers {
            request.setValue(value, forHTTPHeaderField: key)
        }
        request.httpBody = try JSONSerialization.data(withJSONObject: payload)

        let semaphore = DispatchSemaphore(value: 0)
        var resultData: Data?
        var resultError: Error?
        var statusCode = 0

        URLSession.shared.dataTask(with: request) { data, response, error in
            resultData = data
            resultError = error
            statusCode = (response as? HTTPURLResponse)?.statusCode ?? 0
            semaphore.signal()
        }.resume()

        if semaphore.wait(timeout: .now() + timeout + 5) == .timedOut {
            throw EnricherError.failed("Request timed out after \(Int(timeout))s")
        }
        if let error = resultError {
            throw EnricherError.failed("Request failed: \(error.localizedDescription)")
        }
        guard (200..<300).contains(statusCode) else {
            let body = resultData.flatMap { String(data: $0, encoding: .utf8) } ?? ""
            throw EnricherError.failed("HTTP \(statusCode): \(body.prefix(200))")
        }
        guard let data = resultData,
              let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        else {
            throw EnricherError.failed("Response was not a JSON object")
        }
        return json
    }
}
