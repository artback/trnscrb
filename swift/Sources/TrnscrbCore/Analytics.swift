import Foundation

/// Port of trnscrb/analytics.py. The rendered blocks are embedded verbatim in
/// the transcript header, so output must match the Python app's bytes.

public enum Analytics {
    public static let me = "Me"
    static let monologueGapSecs = 2.0
    public static let lowSpeechRatio = 0.15

    public struct TalkTime: Sendable {
        public var totals: [String: Double]
        public var total: Double
        public var turns: Int
        public var longestMonologue: Double
        public var longestMonologueSpeaker: String?

        public init(
            totals: [String: Double], total: Double, turns: Int,
            longestMonologue: Double, longestMonologueSpeaker: String?
        ) {
            self.totals = totals
            self.total = total
            self.turns = turns
            self.longestMonologue = longestMonologue
            self.longestMonologueSpeaker = longestMonologueSpeaker
        }
    }

    /// analytics.talk_time — nil when no segment carries usable timing.
    public static func talkTime(_ segments: [TranscriptSegment]) -> TalkTime? {
        var totals: [String: Double] = [:]
        var turns = 0
        var longest = 0.0
        var longestSpeaker: String?

        var previousSpeaker: String?
        var runStart: Double?
        var runEnd: Double?

        func closeRun() {
            guard let rs = runStart, let re = runEnd else { return }
            let length = re - rs
            if length > longest {
                longest = length
                longestSpeaker = previousSpeaker
            }
        }

        for seg in segments {
            if seg.end <= seg.start { continue }
            let speaker = seg.speaker?.isEmpty == false ? seg.speaker! : "Unknown"
            totals[speaker, default: 0] += seg.end - seg.start

            if speaker != previousSpeaker {
                closeRun()
                turns += 1
                previousSpeaker = speaker
                runStart = seg.start
                runEnd = seg.end
            } else if let re = runEnd, seg.start - re > monologueGapSecs {
                closeRun()
                runStart = seg.start
                runEnd = seg.end
            } else {
                runEnd = seg.end
            }
        }
        closeRun()

        let total = totals.values.reduce(0, +)
        guard total > 0 else { return nil }
        return TalkTime(
            totals: totals,
            total: total,
            turns: turns,
            longestMonologue: longest,
            longestMonologueSpeaker: longestSpeaker
        )
    }

    /// analytics.format_talk_time — nil where Python returns "".
    public static func formatTalkTime(_ stats: TalkTime?) -> String? {
        guard let stats else { return nil }
        let totals = stats.totals
        if totals.keys.allSatisfy({ $0 == "Unknown" || $0.isEmpty }) { return nil }

        // Python sorts by -value with a stable sort (first-appearance order on
        // ties); match that with an offset tie-break.
        let ordered = totals.enumerated().sorted { a, b in
            a.element.value == b.element.value ? a.offset < b.offset : a.element.value > b.element.value
        }

        var lines = ["Talk time:"]
        for item in ordered {
            let share = 100 * item.element.value / stats.total
            lines.append(
                "  \(left12(item.element.key)) \(right8(Transcript.duration(item.element.value)))  "
                + String(format: "%4.0f", share) + "%"
            )
        }
        lines.append("  \(left12("turns")) \(right8(String(stats.turns)))")
        if stats.longestMonologue >= 30 {
            let who = stats.longestMonologueSpeaker ?? "?"
            lines.append(
                "  \(left12("longest")) \(right8(Transcript.duration(stats.longestMonologue)))  (\(who))"
            )
        }
        return lines.joined(separator: "\n")
    }

    public struct CaptureHealth: Sendable {
        public var recorded: Double
        public var speech: Double
        public var speechRatio: Double
        public var systemAudio: Bool
        public var echo: Bool
        public var mostlySilent: Bool

        public init(
            recorded: Double, speech: Double, speechRatio: Double,
            systemAudio: Bool, echo: Bool, mostlySilent: Bool
        ) {
            self.recorded = recorded
            self.speech = speech
            self.speechRatio = speechRatio
            self.systemAudio = systemAudio
            self.echo = echo
            self.mostlySilent = mostlySilent
        }
    }

    /// analytics._fmt_duration — same layout as Transcript.duration.
    public static func duration(_ seconds: Double) -> String {
        Transcript.duration(seconds)
    }

    /// analytics.capture_health
    public static func captureHealth(
        _ segments: [TranscriptSegment],
        recordedSecs: Double,
        systemAudio: Bool,
        echo: Bool = false
    ) -> CaptureHealth {
        var speech = 0.0
        for seg in segments {
            speech += max(0.0, seg.end - seg.start)
        }
        let ratio = recordedSecs > 0 ? speech / recordedSecs : 0.0
        return CaptureHealth(
            recorded: recordedSecs,
            speech: speech,
            speechRatio: ratio,
            systemAudio: systemAudio,
            echo: echo,
            mostlySilent: recordedSecs > 300 && ratio < lowSpeechRatio
        )
    }

    /// analytics.format_capture_health — nil where Python returns "".
    /// Note: "⚠︎" is U+26A0 plus the U+FE0E text-variation selector, and "·"
    /// is U+00B7 — both must match the Python output byte for byte.
    public static func formatCaptureHealth(_ health: CaptureHealth?) -> String? {
        guard let health, health.recorded != 0 else { return nil }
        let source = health.systemAudio ? "mic + system audio" : "microphone only"
        var line = "Captured: \(source) · \(Transcript.duration(health.recorded)) recorded · "
            + "\(Transcript.duration(health.speech)) speech (\(String(format: "%.0f", health.speechRatio * 100))%)"
        if !health.systemAudio {
            line += "\n  ⚠︎ Other participants were not captured — check Screen Recording permission."
        }
        if health.echo {
            line += "\n  ⚠︎ Mic picked up the call audio — the other side's words may be doubled "
                + "(headphones avoid this)."
        }
        if health.mostlySilent {
            line += "\n  ⚠︎ Mostly silence — the meeting may have ended while a tab stayed open."
        }
        return line
    }

    static func left12(_ s: String) -> String {
        s.count >= 12 ? s : s + String(repeating: " ", count: 12 - s.count)
    }

    static func right8(_ s: String) -> String {
        s.count >= 8 ? s : String(repeating: " ", count: 8 - s.count) + s
    }
}