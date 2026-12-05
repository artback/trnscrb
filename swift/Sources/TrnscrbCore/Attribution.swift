import Foundation

// MARK: - Data types

/// A frame-level energy timeline used by attribution and echo modules.
///
/// The Python code passes a 3-tuple `(offsets, mic_energy, sys_energy)` where
/// `offsets` are frame indices in samples (at the capture sample rate of
/// 16 kHz). In Swift we use a struct so the math is fully testable without
/// the `Recorder` object.
public struct SpeechTimeline {
    /// Frame offsets in samples (at 16 kHz capture rate).
    public let offsets: [Double]
    /// Per-frame energy of the microphone stream.
    public let micEnergy: [Double]
    /// Per-frame energy of the system-audio stream.
    public let sysEnergy: [Double]

    public init(offsets: [Double], micEnergy: [Double], sysEnergy: [Double]) {
        self.offsets = offsets
        self.micEnergy = micEnergy
        self.sysEnergy = sysEnergy
    }
}

/// A transcript segment used by attribution.
public struct AttributionSegment: Codable, Equatable {
    public var start: Double
    public var end: Double
    public var speaker: String?
    public var text: String

    public init(start: Double, end: Double, speaker: String?, text: String) {
        self.start = start
        self.end = end
        self.speaker = speaker
        self.text = text
    }
}

/// A diarizer turn used by ``selfSpeaker``.
public struct AttributionTurn: Codable, Equatable {
    public let speaker: String?
    public let start: Double
    public let end: Double

    public init(speaker: String?, start: Double, end: Double) {
        self.speaker = speaker
        self.start = start
        self.end = end
    }
}

/// A calendar event used by ``nameFromCalendar``.
public struct CalendarEvent: Codable, Equatable {
    public let attendees: [String]?
}

// MARK: - Constants (source of truth from trnscrb/attribution.py)

/// A block above this mean-square may carry speech.
private let present: Double = 3e-5

/// A block counts as its stream speaking at this fraction of its own
/// typical loud level.
private let activeFraction: Double = 0.15

/// Percentile of above-silence blocks taken as "loud" reference.
private let activePct: Double = 85.0

/// Minimum active blocks for a stream to be considered.
private let minActiveBlocks = 3

/// Diarizer placeholders meaning "unlabelled".
private let diarizerPlaceholders: [String?] = [nil, "", "Unknown"]

/// A speaker must be this dominantly mic-only before we call them the user.
private let selfPurity: Double = 0.8

/// Runner-up margin: must be ≤ winner * this fraction.
private let selfMargin: Double = 0.5

/// The system stream can't contain the user's own voice → speech there is
/// "Them" even when the mic is just as hot from speaker bleed.
private let themLabel = "Them"

/// The generic label for non-user speakers (exposed for tests).
public let THEM = "Them"

// MARK: - _speech_floor

/// Mean-square threshold above which this stream counts as actively speaking.
///
/// Derived from the stream's own loud level (a high percentile of its
/// above-silence blocks), so a quietly-captured stream is measured against
/// itself, not against the other, louder stream. Returns `+infinity` when the
/// stream never rises above the silence gate, so nothing in it is treated
/// as speech.
public func _speechFloor(_ energy: [Double]) -> Double {
    let active = energy.filter { $0 > present }
    guard active.count >= minActiveBlocks else { return Double.infinity }
    let sorted = active.sorted()
    let n = Double(sorted.count)
    // numpy percentile with method='linear':
    let index = activePct / 100.0 * (n - 1.0)
    let lo = Int(index)
    let hi = min(lo + 1, sorted.count - 1)
    let frac = index - Double(lo)
    let value = sorted[lo] + frac * (sorted[hi] - sorted[lo])
    return value * activeFraction
}

// MARK: - self_speaker

/// Which diarized speaker is the user, and how much they spoke.
///
/// The system stream cannot contain the user's own voice, so a speaker whose
/// turns are consistently mic-only is the user — the same signal
/// `labelSegments` uses, aggregated per diarized speaker instead of per
/// transcript segment.
///
/// Returns `(label, micOnlySecs)`, or `(nil, 0.0)` when no speaker is clearly
/// and unambiguously the user.
public func selfSpeaker(
    turns: [AttributionTurn],
    timeline: SpeechTimeline
) -> (label: String?, secs: Double) {
    guard !timeline.offsets.isEmpty, !turns.isEmpty else { return (nil, 0.0) }

    let micFloor = _speechFloor(timeline.micEnergy)
    let sysFloor = _speechFloor(timeline.sysEnergy)
    guard micFloor.isFinite else { return (nil, 0.0) }

    let sampleRate = 16_000.0
    let times = timeline.offsets.map { $0 / sampleRate }
    var micOnly: [String: Double] = [:]
    var total: [String: Double] = [:]

    for turn in turns {
        guard let speaker = turn.speaker, !speaker.isEmpty else { continue }
        let start = turn.start
        let end = turn.end
        let effEnd = max(end, start + 0.1)

        var count = 0
        var micSum = 0.0
        var sysSum = 0.0

        for (i, t) in times.enumerated() {
            guard i < timeline.micEnergy.count,
                  i < timeline.sysEnergy.count else { break }
            if t >= start && t < effEnd {
                count += 1
                micSum += timeline.micEnergy[i]
                sysSum += timeline.sysEnergy[i]
            }
        }
        guard count > 0 else { continue }

        let duration = max(end - start, 0.0)
        total[speaker] = (total[speaker] ?? 0.0) + duration

        // Mic-only: system below floor AND mic at or above floor.
        if sysSum / Double(count) < sysFloor
            && micSum / Double(count) >= micFloor {
            micOnly[speaker] = (micOnly[speaker] ?? 0.0) + duration
        }
    }

    guard !micOnly.isEmpty else { return (nil, 0.0) }

    // Stable sort: highest mic-only first, ties preserve insertion order.
    let ranked = micOnly
        .enumerated()
        .sorted { a, b in
            if a.element.value != b.element.value {
                return a.element.value > b.element.value
            }
            return a.offset < b.offset
        }
        .map { $0.element }

    let best = ranked[0]
    let bestTotal = total[best.key] ?? 0.0
    guard bestTotal > 0, best.value / bestTotal >= selfPurity else {
        return (nil, 0.0)
    }

    if ranked.count > 1 && ranked[1].value > best.value * selfMargin {
        return (nil, 0.0)
    }

    return (best.key, best.value)
}

// MARK: - recent_speech_ratio

/// How much of the last ``windowSecs`` carried speech, or `nil` when
/// there is no evidence (recording younger than window, or neither stream
/// ever reached speech level).
public func recentSpeechRatio(
    timeline: SpeechTimeline,
    windowSecs: Double
) -> Double? {
    let offsets = timeline.offsets
    guard !offsets.isEmpty else { return nil }

    let windowFrames = windowSecs * 16_000.0
    guard offsets.last! - offsets.first! >= windowFrames else { return nil }

    let micFloor = _speechFloor(timeline.micEnergy)
    let sysFloor = _speechFloor(timeline.sysEnergy)
    // Return None when BOTH streams never reached speech level.
    guard micFloor.isFinite || sysFloor.isFinite else { return nil }

    let cutoff = offsets.last! - windowFrames
    var inWindow = 0
    var speaking = 0

    for i in offsets.indices {
        guard offsets[i] >= cutoff else { continue }
        inWindow += 1
        let mic = timeline.micEnergy[i]
        let sys = timeline.sysEnergy[i]
        let isSpeech = (micFloor.isFinite && mic >= micFloor)
            || (sysFloor.isFinite && sys >= sysFloor)
        if isSpeech { speaking += 1 }
    }

    guard inWindow > 0 else { return nil }
    return Double(speaking) / Double(inWindow)
}

// MARK: - _looks_like_self

/// Whether this attendee is probably the user running trnscrb.
public func _looksLikeSelf(attendee: String, userName: String) -> Bool {
    let name = Transcript.casefold(attendee)
    let candidate = Transcript.casefold(
        userName.trimmingCharacters(in: .whitespaces))
    if candidate.isEmpty { return false }
    if candidate == name { return true }
    // candidate in name.split()
    let words = name
        .split(whereSeparator: \.isWhitespace)
        .map(String.init)
    return words.contains(candidate)
}

// MARK: - name_from_calendar

/// Rename "Them" to the other attendee when the meeting has exactly one.
///
/// A 1:1 is the common case and the calendar already tells us who it is, so
/// the transcript can say "Anna" instead of "Them" without any diarization
/// model. With more attendees we cannot tell voices apart, so the generic
/// label stays — a plausible-looking wrong name is worse than "Them".
public func nameFromCalendar(
    segments: inout [AttributionSegment],
    event: CalendarEvent?,
    userName: String
) -> String? {
    guard let event = event, let attendees = event.attendees else { return nil }

    let others = attendees
        .map { $0.trimmingCharacters(in: .whitespaces) }
        .filter { !$0.isEmpty }
        .filter { !_looksLikeSelf(attendee: $0, userName: userName) }

    guard others.count == 1 else { return nil }

    let name = others[0]
    var renamed = 0
    for i in segments.indices where segments[i].speaker == themLabel {
        segments[i].speaker = name
        renamed += 1
    }

    return renamed > 0 ? name : nil
}

// MARK: - name_voice_from_calendar

/// Name the one enrolled voice the calendar leaves unaccounted for.
///
/// ``nameFromCalendar`` labels a 1:1's transcript; this carries the same
/// name onto the voice, so the person is recognised next time even without
/// the calendar.
///
/// - Parameters:
///   - learnedIds: learned voice IDs (preserving first-occurrence order).
///   - event: calendar event (may be `nil`).
///   - totalSpeakers: total number of speakers the diarizer heard.
///   - voiceNames: mapping from voice_id to name (nil = not yet named).
///   - userName: the user's own name.
/// - Returns: `(voiceId, name)` pair when the calendar uniquely identifies
///   one unnamed voice and one unmatched attendee.
public func nameVoiceFromCalendar(
    learnedIds: [String],
    event: CalendarEvent?,
    totalSpeakers: Int,
    voiceNames: [String: String?],
    userName: String
) -> (voiceId: String, name: String)? {
    guard let event = event, !learnedIds.isEmpty else { return nil }

    let attendees = event.attendees?
        .map { $0.trimmingCharacters(in: .whitespaces) }
        .filter { !$0.isEmpty } ?? []

    let others = attendees.filter {
        !_looksLikeSelf(attendee: $0, userName: userName)
    }

    guard !others.isEmpty,
          others.count + 1 == totalSpeakers,
          Set(learnedIds).count == totalSpeakers else { return nil }

    // All learned IDs must be in the voice dict.
    guard !learnedIds.contains(where: { !voiceNames.keys.contains($0) }) else {
        return nil
    }

    // Find unnamed learned IDs (first occurrence only, preserving order).
    var seen = Set<String>()
    var unnamed: [String] = []
    for id in learnedIds {
        if !seen.insert(id).inserted { continue }
        if let name: String? = voiceNames[id] {
            if let name = name, !name.isEmpty { continue }  // has a name
        }
        unnamed.append(id)
    }

    // Known names from the voice dict (non-None, non-empty only).
    let knownNames: Set<String> = learnedIds.reduce(into: Set<String>()) { set, id in
        if let name: String? = voiceNames[id], let name = name, !name.isEmpty {
            set.insert(name)
        }
    }

    // Unmatched attendees.
    let unmatched = others.filter { !knownNames.contains($0) }

    guard unnamed.count == 1, unmatched.count == 1 else { return nil }

    return (unnamed[0], unmatched[0])
}

// MARK: - label_segments

/// Assign "Me"/"Them" speaker labels in place from the energy timeline.
///
/// Segments outside the timeline or with both streams silent are left
/// untouched.
public func labelSegments(
    segments: inout [AttributionSegment],
    timeline: SpeechTimeline
) -> [AttributionSegment] {
    guard !timeline.offsets.isEmpty else { return segments }

    let micFloor = _speechFloor(timeline.micEnergy)
    let sysFloor = _speechFloor(timeline.sysEnergy)
    let sampleRate = 16_000.0
    let times = timeline.offsets.map { $0 / sampleRate }

    for i in segments.indices {
        let seg = segments[i]
        let start = seg.start
        let end = seg.end
        let effEnd = max(end, start + 0.1)

        var count = 0
        var micSum = 0.0
        var sysSum = 0.0

        for (j, t) in times.enumerated() {
            guard j < timeline.micEnergy.count,
                  j < timeline.sysEnergy.count else { break }
            if t >= start && t < effEnd {
                count += 1
                micSum += timeline.micEnergy[j]
                sysSum += timeline.sysEnergy[j]
            }
        }
        guard count > 0 else { continue }

        let mic = micSum / Double(count)
        let system = sysSum / Double(count)

        if sysFloor.isFinite && system >= sysFloor {
            // Someone else transmitting. Keep diarizer sublabel if present,
            // else the generic "Them".
            if diarizerPlaceholders.contains(segments[i].speaker) {
                segments[i].speaker = themLabel
            }
        } else if micFloor.isFinite && mic >= micFloor {
            // Only the mic is active → the user. Override any diarizer label.
            segments[i].speaker = "Me"
        }
        // Both streams silent — leave the segment untouched.
    }

    return segments
}