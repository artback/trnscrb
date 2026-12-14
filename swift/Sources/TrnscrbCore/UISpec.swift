import Foundation

/// The visual contract both shells render.
///
/// macOS draws with AppKit and Linux with GTK, so the only way to keep them
/// looking the same is to take the values out of the code: colours, geometry
/// and strings come from here, and a parity test checks both shells honour
/// them. The GTK shell reads the same JSON file.
public struct UISpec: Codable, Sendable {
    public struct HUD: Codable, Sendable {
        public var width: Double
        public var height: Double
        public var cornerRadius: Double
        public var background: String
        public var borderColor: String
        public var borderWidth: Double
        public var labelColor: String
        public var dotColor: String
        public var fontSize: Double
        public var bottomInset: Double
    }

    public struct Strings: Codable, Sendable {
        public var listening: String
        public var idle: String
        public var recording: String
        public var transcribing: String
        public var startRecording: String
        public var stopRecording: String
        public var dictation: String
    }

    public var hud: HUD
    public var strings: Strings
    public var trayIcon: String

    public static let `default` = UISpec(
        hud: HUD(
            width: 156, height: 40, cornerRadius: 20,
            background: "#17171C", borderColor: "#FFFFFF17", borderWidth: 1,
            labelColor: "#EBEBEB", dotColor: "#FF3B30", fontSize: 12,
            bottomInset: 120),
        strings: Strings(
            listening: "Listening", idle: "Idle", recording: "Recording",
            transcribing: "Transcribing",
            startRecording: "Start recording", stopRecording: "Stop recording",
            dictation: "Dictation"),
        trayIcon: "trnscrb.png")

    /// `~/.config/trnscrb/ui-spec.json` when present, else the defaults.
    public static func load(paths: StoragePaths = .standard) -> UISpec {
        let url = paths.configDir.appendingPathComponent("ui-spec.json")
        guard let data = try? Data(contentsOf: url),
              let spec = try? JSONDecoder().decode(UISpec.self, from: data) else {
            return .default
        }
        return spec
    }

    /// Serialised form, written next to the config for the GTK shell to read.
    public var json: String {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(self),
              let text = String(data: data, encoding: .utf8) else { return "{}" }
        return text
    }

    public func writeIfMissing(paths: StoragePaths = .standard) {
        let url = paths.configDir.appendingPathComponent("ui-spec.json")
        guard !FileManager.default.fileExists(atPath: url.path) else { return }
        try? FileManager.default.createDirectory(
            at: paths.configDir, withIntermediateDirectories: true)
        try? json.write(to: url, atomically: true, encoding: .utf8)
    }
}
