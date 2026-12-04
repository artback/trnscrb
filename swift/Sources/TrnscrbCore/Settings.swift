import Foundation

/// Port of trnscrb/settings.py. The schema is the single source of truth for
/// what the app knows how to configure; a settings.json written by the Python
/// app must load identically here and vice versa.
public enum Settings {
    public static let fileURL = URL(fileURLWithPath: NSHomeDirectory())
        .appendingPathComponent(".config/trnscrb/settings.json")

    static let defaultIntegratePrompt =
        "Read the meeting transcript at {transcript_path} and integrate the key "
        + "decisions and action items into the notes in {notes_dir}. "
        + "Work only inside {notes_dir}; do not read or search anywhere else."

    public static let defaults: JSONValue = .object([
        "auto_record": .bool(true),
        "auto_enrich": .bool(true),
        "auto_enrich_dictation": .bool(false),
        "paste_on_dictation": .bool(true),
        "voice_symbols": .bool(true),
        "voice_symbol_map": .object([:]),
        "dictation_auto_stop": .bool(true),
        "dictation_auto_stop_silence_secs": .number(1.5),
        "dictation_ptt_key": .string("ctrl+alt+f8"),
        "auto_integrate": .bool(false),
        "integrate_prompt": .string(defaultIntegratePrompt),
        "integrate_allowed_tools": .string("Read,Write,Edit"),
        "live_on_battery": .bool(false),
        "live_backend": .string("auto"),
        "quiet_stop_minutes": .number(15),
        "learn_my_voice": .bool(true),
        "cluster_voices": .bool(false),
        "call_names_enabled": .bool(true),
        "voice_match_threshold": .number(0.75),
        "voice_match_margin": .number(0.10),
        "mlx_cache_limit_mb": .number(512),
        "retention_audio_days": .number(30),
        "retention_transcript_days": .number(0),
        "transcription_backend": .string("auto"),
        "dictation_backend": .string("auto"),
        "meeting_backend": .string("auto"),
        "stop_grace_ms": .number(300),
        "denoise": .bool(false),
        "echo_detect": .bool(true),
        "echo_threshold": .number(0.5),
        "echo_window": .number(10),
        "parakeet_model_id": .string("mlx-community/parakeet-tdt-0.6b-v3"),
        "qwen3_model_id": .string("Qwen/Qwen3-ASR-0.6B"),
        "nemotron_model_id": .string("dboris/nemotron-asr-mlx"),
        "nemotron_beam_size": .number(1),
        "nemotron_ilm_scale": .number(0.0),
        "model_size": .string("small"),
        "glossary_fuzzy": .bool(true),
        "diarization_pipeline": .string("pyannote/speaker-diarization-community-1"),
        "track_action_items": .bool(true),
        "obsidian_vault": .string(""),
        "obsidian_subdir": .string("Meetings"),
        "remote_url": .string(""),
        "remote_token": .string(""),
        "server_token": .string(""),
        "remote_resync_interval_minutes": .number(5),
        "user_name": .string(""),
        "enrich": .object([
            "provider": .string("llama_cpp"),
            "profiles": .object([
                "claude_code": .object([
                    "endpoint": .string(""),
                    "api_key": .string(""),
                    "model": .string("sonnet"),
                    "models": .array([.string("sonnet"), .string("opus"), .string("haiku")]),
                ]),
                "ollama": .object([
                    "endpoint": .string("http://127.0.0.1:11434"),
                    "api_key": .string(""),
                    "model": .string(""),
                    "models": .array([]),
                ]),
                "llama_cpp": .object([
                    "endpoint": .string("http://127.0.0.1:8080"),
                    "api_key": .string(""),
                    "model": .string(""),
                    "models": .array([]),
                ]),
                "lmstudio": .object([
                    "endpoint": .string("http://127.0.0.1:1234"),
                    "api_key": .string(""),
                    "model": .string(""),
                    "models": .array([]),
                ]),
                "anthropic": .object([
                    "endpoint": .string("https://api.anthropic.com"),
                    "api_key": .string(""),
                    "model": .string(""),
                    "models": .array([]),
                ]),
                "openai": .object([
                    "endpoint": .string("https://api.openai.com/v1"),
                    "api_key": .string(""),
                    "model": .string(""),
                    "models": .array([]),
                ]),
            ]),
            "last_test_status": .object([:]),
        ]),
    ])

    /// trnscrb/settings.py load(): read the file, back up on corruption,
    /// deep-merge over the defaults.
    public static func load(fileURL: URL = Settings.fileURL) -> JSONValue {
        var loaded: JSONValue = .object([:])
        if FileManager.default.fileExists(atPath: fileURL.path) {
            if let raw = try? Data(contentsOf: fileURL) {
                if let parsed = try? JSONDecoder().decode(JSONValue.self, from: raw) {
                    loaded = parsed
                } else {
                    let bakURL = fileURL.appendingPathExtension("bak")
                    try? FileManager.default.copyItem(at: fileURL, to: bakURL)
                    TrnscrbLog.shared.warning("Corrupted settings backed up to \(bakURL.path)")
                }
            }
        }
        return .merge(defaults, loaded)
    }

    @discardableResult
    public static func save(_ settings: JSONValue, fileURL: URL = Settings.fileURL) -> Bool {
        do {
            try FileManager.default.createDirectory(
                at: fileURL.deletingLastPathComponent(), withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .withoutEscapingSlashes]
            let data = try encoder.encode(settings)
            try data.write(to: fileURL)
            return true
        } catch {
            TrnscrbLog.shared.error("Could not write settings: \(error)")
            return false
        }
    }

    public static func get(_ key: String, fileURL: URL = Settings.fileURL) -> JSONValue? {
        load(fileURL: fileURL).object?[key]
    }

    @discardableResult
    public static func put(_ key: String, _ value: JSONValue, fileURL: URL = Settings.fileURL) -> Bool {
        guard case .object(var o) = load(fileURL: fileURL) else { return false }
        o[key] = value
        return save(.object(o), fileURL: fileURL)
    }

    public static func scalarKeys() -> [String] {
        guard case .object(let o) = defaults else { return [] }
        return o.filter { if case .object = $0.value { false } else { true } }
            .map { $0.key }
            .sorted()
    }

    public static func defaultFor(_ key: String) -> JSONValue? {
        defaults.object?[key]
    }

    /// trnscrb/settings.py read_hf_token(): HF_TOKEN env, then
    /// ~/.cache/huggingface/token.
    public static func readHFToken() -> String? {
        if let t = ProcessInfo.processInfo.environment["HF_TOKEN"], !t.isEmpty { return t }
        let f = URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".cache/huggingface/token")
        if let t = try? String(contentsOf: f, encoding: .utf8), !t.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
            return t.trimmingCharacters(in: .whitespacesAndNewlines)
        }
        return nil
    }
}