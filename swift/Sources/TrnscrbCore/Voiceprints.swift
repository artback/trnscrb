import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Port of trnscrb/voiceprints.py — persistent voice identities learned from
/// meetings. Fingerprints are local to the pipeline; they are inspectable and
/// mergeable so the Swift app produces identical stores and output files.

public enum Voiceprints {

    // MARK: - Constants

    public static let selfName = "Me"
    public static let minEnrollSecs: Double = 60.0
    public static let minNewVoiceSecs: Double = 180.0
    public static let pruneAfterDays: Int = 30
    public static let maxObservations: Int = 100
    public static let duplicateSimilarity: Double = 0.90

    private static let version = 2

    // MARK: - Paths (parameterised for testing)

    public static var paths: StoragePaths = .standard

    private static var storePath: URL {
        paths.configDir.appendingPathComponent("voiceprints.json")
    }

    private static var samplesPath: URL {
        paths.configDir.appendingPathComponent("voice-samples")
    }

    private static let sampleSecs: Double = 6.0
    private static let sampleLeadIn: Double = 0.5

    // MARK: - Date override (for deterministic fixture generation)

    /// Override for `now` — set to a fixed Date to make `observe`/`prune`
    /// produce deterministic timestamps in fixtures.
    public static var nowOverride: Date?

    // MARK: - Internal store (mutable dict)

    /// A mutable representation of the voiceprint store.
    public struct Store {
        var version: Int
        var model: String
        var space: String
        var voices: [String: VoiceEntry]
        var nextId: Int

        init(version: Int = Voiceprints.version, model: String = "", space: String = "",
             voices: [String: VoiceEntry] = [:], nextId: Int = 1) {
            self.version = version
            self.model = model
            self.space = space
            self.voices = voices
            self.nextId = nextId
        }

        static func empty(model: String = "", space: String = "") -> Store {
            Store(model: model, space: space)
        }

        /// Convert from JSONValue loaded from disk.
        static func fromJSON(_ json: JSONValue) -> Store {
            var model = ""
            var space = ""
            var voices: [String: VoiceEntry] = [:]
            var nextId = 1

            if case .object(let o) = json {
                model = o["model"]?.string ?? ""
                space = o["space"]?.string ?? ""
                if case .number(let v) = o["version"] { nextId = Int(v) + 1 }
                if case .number(let n) = o["next_id"] { nextId = Int(n) }
                if case .object(let v) = o["voices"] {
                    for (id, val) in v {
                        voices[id] = VoiceEntry.fromJSON(val)
                    }
                }
            }
            return Store(model: model, space: space, voices: voices, nextId: nextId)
        }

        /// Convert to JSONValue for saving.
        func toJSON() -> JSONValue {
            let o: [String: JSONValue] = [
                "version": .number(Double(version)),
                "model": .string(model),
                "space": .string(space),
                "voices": .object(voices.mapValues { $0.toJSON() }),
                "next_id": .number(Double(nextId)),
            ]
            return .object(o)
        }
    }

    public struct VoiceEntry {
        var vector: [Double]
        var name: String
        var observations: Int
        var speechSecs: Double
        var seen: [ObsEntry]
        var updatedAt: String

        init(vector: [Double] = [], name: String = "", observations: Int = 0,
             speechSecs: Double = 0.0, seen: [ObsEntry] = [], updatedAt: String = "") {
            self.vector = vector
            self.name = name
            self.observations = observations
            self.speechSecs = speechSecs
            self.seen = seen
            self.updatedAt = updatedAt
        }

        static func fromJSON(_ val: JSONValue) -> VoiceEntry {
            guard case .object(let o) = val else { return VoiceEntry() }
            let vec = o["vector"]?.array?.compactMap { $0.number } ?? []
            let obsArr = o["seen"]?.array ?? []
            let seen = obsArr.compactMap { v -> ObsEntry? in
                guard case .object(let s) = v else { return nil }
                return ObsEntry(
                    meeting: s["meeting"]?.string ?? "",
                    label: s["label"]?.string ?? "",
                    secs: s["secs"]?.number ?? 0.0,
                    at: s["at"]?.string ?? "")
            }
            return VoiceEntry(
                vector: vec,
                name: o["name"]?.string ?? "",
                observations: Int(o["observations"]?.number ?? 0.0),
                speechSecs: o["speech_secs"]?.number ?? 0.0,
                seen: seen,
                updatedAt: o["updated_at"]?.string ?? "")
        }

        func toJSON() -> JSONValue {
            .object([
                "vector": .array(vector.map { .number($0) }),
                "name": .string(name),
                "observations": .number(Double(observations)),
                "speech_secs": .number(speechSecs),
                "seen": .array(seen.map { $0.toJSON() }),
                "updated_at": .string(updatedAt),
            ])
        }
    }

    public struct ObsEntry {
        var meeting: String
        var label: String
        var secs: Double
        var at: String

        init(meeting: String = "", label: String = "", secs: Double = 0.0, at: String = "") {
            self.meeting = meeting
            self.label = label
            self.secs = secs
            self.at = at
        }

        func toJSON() -> JSONValue {
            .object([
                "meeting": .string(meeting),
                "label": .string(label),
                "secs": .number(secs),
                "at": .string(at),
            ])
        }
    }

    // MARK: - Helper: _unit (L2 normalise)

    private static func _unit(_ vector: [Double]) -> [Double] {
        let norm = sqrt(vector.reduce(0.0) { $0 + $1 * $1 })
        guard norm != 0.0 else { return vector }
        return vector.map { $0 / norm }
    }

    // MARK: - Helper: _cosine

    private static func _cosine(_ a: [Double], _ b: [Double]) -> Double {
        let au = _unit(a)
        let bu = _unit(b)
        if au.count != bu.count { return -1.0 }
        return zip(au, bu).reduce(0.0) { $0 + $1.0 * $1.1 }
    }

    // MARK: - Thresholds

    private static func foundingSecs() -> Double {
        max(minEnrollSecs, minNewVoiceSecs)
    }

    private static func thresholds() -> (Double, Double) {
        let threshold = Settings.get("voice_match_threshold")?.number ?? 0.75
        let margin = Settings.get("voice_match_margin")?.number ?? 0.10
        return (threshold, margin)
    }

    // MARK: - Migration (v1 → v2)

    /// Public helper that converts a raw JSONValue into a migrated v2 store and
/// returns it as JSONValue — used by fixture tests to verify migration.
    public static func _migrate(_ data: JSONValue) -> JSONValue {
        let store = Voiceprints.migrate(.empty(), fromJSON: data)
        return store.toJSON()
    }

    internal static func migrate(_ store: Store, fromJSON data: JSONValue) -> Store {
        var m = Store.empty(model: data["model"]?.string ?? "", space: "embedding")
        if case .object(let prints) = data["prints"] {
            for (name, entry) in prints {
                let vec = entry["vector"]?.array?.compactMap { $0.number } ?? []
                guard !vec.isEmpty else { continue }
                let id = "voice-\(m.nextId)"
                m.nextId += 1
                m.voices[id] = VoiceEntry(
                    vector: vec,
                    name: name,
                    observations: intVal(entry["enrollments"]?.number),
                    speechSecs: floatVal(entry["speech_secs"]?.number),
                    updatedAt: entry["updated_at"]?.string ?? "")
            }
        }
        if !m.voices.isEmpty {
            TrnscrbLog.shared.info("Migrated \(m.voices.count) voiceprint(s) to the clustered store")
        }
        return m
    }

    private static func floatVal(_ v: Double?) -> Double { v ?? 0.0 }
    private static func intVal(_ v: Double?) -> Int { Int(v ?? 0.0) }

    // MARK: - load / save

    /// Load the store, or an empty one when absent, unreadable, or from the
    /// future.  `at` lets tests point at a temporary store.
    public static func load(at url: URL? = nil) -> Store {
        let store = url ?? storePath
        do {
            let text = try String(contentsOf: store, encoding: .utf8)
            guard let json = try? JSONDecoder().decode(JSONValue.self,
                                                       from: text.data(using: .utf8) ?? Data()) else {
                return .empty()
            }
            if case .number(let v) = json["version"], v == 1.0 {
                return migrate(.empty(), fromJSON: json)
            }
            if case .number(let v) = json["version"], v != Double(Voiceprints.version) {
                TrnscrbLog.shared.info("Ignoring voiceprint store from an unknown version (\(Int(v)))")
                return .empty()
            }
            return .fromJSON(json)
        } catch {
            return .empty()
        }
    }

    internal static func save(_ store: Store, at url: URL? = nil) {
        let path = url ?? storePath
        do {
            let dir = path.deletingLastPathComponent()
            try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .withoutEscapingSlashes]
            let json = store.toJSON()
            let data = try encoder.encode(json)
            try data.write(to: path)
        } catch {
            TrnscrbLog.shared.warning("Could not write voiceprint store: \(error)")
        }
    }

    // MARK: - match

    /// The known voice this embedding belongs to, and its similarity.
    public static func match(_ vector: [Double], store: Store? = nil) -> (id: String?, score: Double) {
        let s = store ?? load()
        let voices = s.voices
        guard !voices.isEmpty else { return (nil, 0.0) }
        let (threshold, margin) = thresholds()

        var scored: [(String, Double)] = []
        for (vid, entry) in voices {
            scored.append((vid, _cosine(entry.vector, vector)))
        }
        scored.sort { $0.1 > $1.1 }

        guard let best = scored.first else { return (nil, 0.0) }
        let bestScore = best.1

        if bestScore < threshold {
            return (nil, bestScore)
        }

        for (otherId, otherScore) in scored.dropFirst() {
            if otherScore <= bestScore - margin { break }
            guard let bestEntry = voices[best.0], let otherEntry = voices[otherId] else { continue }
            if _cosine(bestEntry.vector, otherEntry.vector) >= duplicateSimilarity {
                continue
            }
            TrnscrbLog.shared.debug(
                "Ambiguous voice match: \(best.0) (\(String(format: "%.3f", bestScore))) vs \(otherId) (\(String(format: "%.3f", otherScore)))")
            return (nil, bestScore)
        }

        return (best.0, bestScore)
    }

    // MARK: - observe

    public static func observe(
        _ vector: [Double],
        model: String,
        speechSecs: Double,
        meeting: String = "",
        label: String = "",
        space: String = "",
        at url: URL? = nil,
        foundingSecsParam: Double? = nil
    ) -> String? {
        guard speechSecs >= minEnrollSecs else {
            TrnscrbLog.shared.debug("Ignoring voice observation: only \(Int(speechSecs))s of speech")
            return nil
        }

        let unitVec = _unit(vector)
        guard !unitVec.isEmpty, unitVec.allSatisfy({ $0.isFinite }) else {
            TrnscrbLog.shared.debug("Ignoring voice observation: unusable embedding")
            return nil
        }

        var store = load(at: url)

        // Model / space compatibility
        if !store.voices.isEmpty,
           ((store.model != "" && store.model != model) ||
            (store.space != "" && store.space != space)) {
            TrnscrbLog.shared.warning(
                "Voice representation changed (\(store.model)/\(store.space == "" ? "unknown" : store.space) -> \(model)/\(space == "" ? "unknown" : space); discarding \(store.voices.count) stored voice(s)")
            store = .empty(model: model, space: space)
        }
        store.model = model
        store.space = space

        let (voiceName, score) = match(vector, store: store)

        if voiceName == nil {
            let bar = foundingSecsParam ?? foundingSecs()
            if speechSecs < bar {
                TrnscrbLog.shared.debug(
                    "Not founding a voice on \(Int(speechSecs))s of speech (best existing match \(String(format: "%.3f", score)))")
                return nil
            }
            let id = "voice-\(store.nextId)"
            store.nextId += 1
            store.voices[id] = VoiceEntry(
                vector: vector,
                name: "",
                observations: 0,
                speechSecs: 0.0)
            TrnscrbLog.shared.info("New voice \(id) (best existing match \(String(format: "%.3f", score)))")

            // Update the just-created entry (this is the matched-or-created entry)
            guard var entry = store.voices[id] else { return nil }
            entry.observations = 1
            entry.speechSecs = round(speechSecs * 10) / 10

            let now = nowOverride ?? Date()
            let ts = isoFrom(now)
            entry.updatedAt = ts
            entry.seen.append(ObsEntry(meeting: meeting, label: label, secs: round(speechSecs * 10) / 10, at: ts))
            if entry.seen.count > maxObservations {
                entry.seen = Array(entry.seen.suffix(maxObservations))
            }
            store.voices[id] = entry
        } else {
            let id = voiceName!
            guard var entry = store.voices[id] else { return id }
            let n = entry.observations
            let oldVec = entry.vector
            let merged: [Double] = zip(oldVec, vector).map { (o, v) in
                (o * Double(n) + v) / Double(n + 1)
            }
            entry.vector = _unit(merged)
            entry.observations += 1
            entry.speechSecs = round((entry.speechSecs + speechSecs) * 10) / 10
            TrnscrbLog.shared.info("Voice \(id) matched (\(String(format: "%.3f", score)))")

            let now = nowOverride ?? Date()
            let ts = isoFrom(now)
            entry.updatedAt = ts
            entry.seen.append(ObsEntry(meeting: meeting, label: label, secs: round(speechSecs * 10) / 10, at: ts))
            if entry.seen.count > maxObservations {
                entry.seen = Array(entry.seen.suffix(maxObservations))
            }
            store.voices[id] = entry
        }

        // Dedupe
        var vid = voiceName ?? "voice-\(store.nextId - 1)"
        for (kept, absorbed, _) in dedupe(&store, similarity: duplicateSimilarity, only: vid, moveSamples: true) {
            TrnscrbLog.shared.info("Merged duplicate voice \(absorbed) into \(kept) (\(String(format: "%.3f", 0.0)))")
            if kept != vid { vid = kept }
        }

        save(store, at: url)
        return vid
    }

    // MARK: - _survivor

    internal static func survivor(_ a: VoiceEntry, _ b: VoiceEntry, idA: String, idB: String) -> String {
        let aHasName = !a.name.isEmpty
        let bHasName = !b.name.isEmpty
        if aHasName != bHasName { return aHasName ? idA : idB }
        if a.observations != b.observations { return a.observations > b.observations ? idA : idB }
        // Tie-break: shortest id first, then lexicographic
        return (idA.count, idA) < (idB.count, idB) ? idA : idB
    }

    /// Public wrapper for fixture tests.
    public static func _survivor(_ a: VoiceEntry, _ b: VoiceEntry, idA: String, idB: String) -> String {
        survivor(a, b, idA: idA, idB: idB)
    }

    // MARK: - merge

    public static func merge(_ store: inout Store, keep: String, absorb: String, moveSamples: Bool = true) -> Bool {
        guard store.voices[keep] != nil, store.voices[absorb] != nil, keep != absorb else { return false }

        var kept = store.voices[keep]!
        let gone = store.voices[absorb]!

        // Refuse when both have different names
        if !kept.name.isEmpty, !gone.name.isEmpty, kept.name != gone.name {
            return false
        }

        let nKept = max(kept.observations, 1)
        let nGone = max(gone.observations, 1)

        let merged: [Double] = zip(kept.vector, gone.vector).map { (k, g) in
            k * Double(nKept) + g * Double(nGone)
        }
        kept.vector = _unit(merged)
        if kept.name.isEmpty { kept.name = gone.name }
        kept.observations = nKept + nGone
        kept.speechSecs = round((kept.speechSecs + gone.speechSecs) * 10) / 10

        var allSeen = kept.seen + gone.seen
        allSeen.sort { $0.at < $1.at }
        if allSeen.count > maxObservations {
            allSeen = Array(allSeen.suffix(maxObservations))
        }
        kept.seen = allSeen
        kept.updatedAt = max(kept.updatedAt, gone.updatedAt)

        store.voices[keep] = kept
        store.voices.removeValue(forKey: absorb)

        if !moveSamples { return true }
        let absPath = samplesPath.appendingPathComponent("\(absorb).wav")
        let keepPath = samplesPath.appendingPathComponent("\(keep).wav")
        do {
            if absPath.fileExists, !keepPath.fileExists {
                try absPath.move(to: keepPath)
            } else if absPath.fileExists {
                try absPath.removeItem()
            }
        } catch {
            TrnscrbLog.shared.debug("Could not move sample of \(absorb) to \(keep)")
        }
        return true
    }

    // MARK: - dedupe

    public static func dedupe(
        _ store: inout Store,
        similarity: Double = duplicateSimilarity,
        only: String? = nil,
        moveSamples: Bool = true
    ) -> [(String, String, Double)] {
        var result: [(String, String, Double)] = []
        var refused: Set<Set<String>> = []

        while true {
            let voices = store.voices
            guard !voices.isEmpty else { break }

            let ids = voices.keys.sorted { a, b in (a.count, a) < (b.count, b) }
            var best: (Double, String, String)? = nil

            for i in 0..<ids.count {
                for j in (i + 1)..<ids.count {
                    let a = ids[i], b = ids[j]
                    if only != nil, only != a, only != b { continue }
                    let pair: Set<String> = [a, b]
                    if refused.contains(pair) { continue }
                    let score = _cosine(voices[a]!.vector, voices[b]!.vector)
                    if score >= similarity, best == nil || score > best!.0 {
                        best = (score, a, b)
                    }
                }
            }

            guard let (score, a, b) = best else { break }
            let keep = survivor(store.voices[a]!, store.voices[b]!, idA: a, idB: b)
            let absorb = keep == a ? b : a

            if !merge(&store, keep: keep, absorb: absorb, moveSamples: moveSamples) {
                refused.insert([a, b])
                continue
            }
            result.append((keep, absorb, score))
            if only == absorb { /* only gets absorbed, won't be checked again */ }
        }
        return result
    }

    // MARK: - merge_duplicates

    public static func mergeDuplicates(similarity: Double = duplicateSimilarity, dryRun: Bool = false) -> [(String, String, Double)] {
        var store = load()
        let merged = dedupe(&store, similarity: similarity, moveSamples: !dryRun)
        if !merged.isEmpty && !dryRun {
            save(store)
            TrnscrbLog.shared.info("Merged \(merged.count) duplicate voice(s)")
        }
        return merged
    }

    // MARK: - sample_path / save_sample

    public static func samplePath(_ voiceId: String) -> URL {
        samplesPath.appendingPathComponent("\(voiceId).wav")
    }

    public static func saveSample(_ voiceId: String, audioPath: URL, turns: [[String: Any]]) -> URL? {
        let dest = samplePath(voiceId)
        guard !dest.fileExists else { return dest }

        // Find longest turn
        var longestStart: Double = -1, longestEnd: Double = -1
        for t in turns {
            guard let start = t["start"] as? Double, let end = t["end"] as? Double else { continue }
            let dur = end - start
            if dur > longestEnd - longestStart {
                longestStart = start
                longestEnd = end
            }
        }
        guard longestEnd > longestStart else { return nil }

        let begin = longestStart + sampleLeadIn
        let span = min(sampleSecs, longestEnd - begin)
        guard span > 0.5 else { return nil }

        do {
            let header = WAVHeader.read(from: audioPath)
            guard let h = header else { return nil }

            let beginFrame = min(Int(begin * Double(h.sampleRate)), max(h.numFrames - 1, 0))
            let numFrames = max(1, Int(span * Double(h.sampleRate)))
            let bytesPerFrame = h.channels * h.bitsPerSample / 8
            guard beginFrame + numFrames <= h.numFrames else { return nil }

            let totalBytes = numFrames * bytesPerFrame
            let offset = beginFrame * bytesPerFrame
            let fileData = try Data(contentsOf: audioPath)
            guard fileData.count >= offset + totalBytes else { return nil }

            let audioData = fileData.subdata(in: offset..<offset + totalBytes)

            try FileManager.default.createDirectory(
                at: samplesPath, withIntermediateDirectories: true)
            try WAVHeader.write(audioData, to: dest, sampleRate: h.sampleRate,
                                channels: h.channels, bitsPerSample: h.bitsPerSample)
            TrnscrbLog.shared.info("Saved a \(Int(span))s sample for \(voiceId)")
            return dest
        } catch {
            TrnscrbLog.shared.debug("Could not save voice sample for \(voiceId)")
            return nil
        }
    }

    // MARK: - speech_by_speaker

    public static func speechBySpeaker(_ turns: [[String: Any]]) -> [String: Double] {
        var totals: [String: Double] = [:]
        for turn in turns {
            guard let speaker = turn["speaker"] as? String else { continue }
            let start = turn["start"] as? Double ?? 0
            let end = turn["end"] as? Double ?? 0
            let dur = end - start
            guard dur > 0 else { continue }
            totals[speaker] = (totals[speaker] ?? 0) + dur
        }
        return totals
    }

    // MARK: - enrol

    public static func enrol(
        embeddings: [String: [Double]],
        turns: [[String: Any]],
        model: String,
        space: String,
        meeting: String = "",
        selfLabel: String? = nil,
        clusterOthers: Bool = false,
        audioPath: URL? = nil
    ) -> [String] {
        var learned: [String] = []
        let speech = speechBySpeaker(turns)

        if let sl = selfLabel, let vec = embeddings[sl] {
            let voiceId = observe(
                vec, model: model, speechSecs: speech[sl] ?? 0.0,
                meeting: meeting, label: sl, space: space,
                foundingSecsParam: minEnrollSecs)
            if let vid = voiceId {
                let _ = nameVoice(vid, selfName)
                learned.append(vid)
                keepSample(vid, audioPath: audioPath, turns: turns, label: sl)
            }
        }

        if clusterOthers {
            for (label, vec) in embeddings {
                guard label != selfLabel else { continue }
                let otherId = observe(
                    vec, model: model,
                    speechSecs: speech[label] ?? 0.0,
                    meeting: meeting, label: label, space: space)
                if let oid = otherId {
                    learned.append(oid)
                    keepSample(oid, audioPath: audioPath, turns: turns, label: label)
                }
            }
        }
        return learned
    }

    private static func keepSample(
        _ voiceId: String,
        audioPath: URL?,
        turns: [[String: Any]],
        label: String
    ) {
        guard let ap = audioPath else { return }
        let filtered = turns.filter { ($0["speaker"] as? String) == label }
        _ = saveSample(voiceId, audioPath: ap, turns: filtered)
    }

    // MARK: - enrolment_health

    public static func enrolmentHealth(learned: [String], turns: [[String: Any]]) -> (Bool, String) {
        if !learned.isEmpty {
            return (true, "\(learned.count) voice(s)")
        }
        let speech = speechBySpeaker(turns)
        let bar = foundingSecs()
        let enrollable = speech.filter { $0.value >= bar }
        if enrollable.isEmpty {
            return (true, "nobody spoke the \(Int(bar))s needed to enrol")
        }
        return (false, "\(enrollable.count) speaker(s) spoke long enough but none was enrolled")
    }

    // MARK: - name_voice / find_by_name / forget

    public static func nameVoice(_ voiceId: String, _ name: String) -> Bool {
        var store = load()
        guard var entry = store.voices[voiceId] else { return false }
        entry.name = name
        store.voices[voiceId] = entry
        save(store)
        TrnscrbLog.shared.info(
            "Voice \(voiceId) named \(name) (\(entry.seen.count) past meeting(s))")
        return true
    }

    public static func findByName(_ name: String) -> String? {
        let store = load()
        for (vid, entry) in store.voices {
            if entry.name == name { return vid }
        }
        return nil
    }

    public static func forget(_ voiceId: String) -> Bool {
        var store = load()
        guard store.voices[voiceId] != nil else { return false }
        store.voices.removeValue(forKey: voiceId)
        save(store)
        let sp = samplePath(voiceId)
        try? sp.removeItem()
        TrnscrbLog.shared.info("Forgot voice \(voiceId)")
        return true
    }

    // MARK: - prune

    public static func prune(maxAgeDays: Int = Voiceprints.pruneAfterDays, dryRun: Bool = false) -> [String] {
        let now = nowOverride ?? Date()
        let cutoff = isoFrom(now - TimeInterval(maxAgeDays) * 86400)

        let store = load()
        let stale = store.voices.keys.sorted().filter { vid in
            guard let entry = store.voices[vid] else { return false }
            return entry.name.isEmpty && entry.observations <= 1 && entry.updatedAt < cutoff
        }

        if dryRun || stale.isEmpty { return stale }

        var s = store
        for vid in stale { s.voices.removeValue(forKey: vid) }
        save(s)
        for vid in stale {
            try? samplePath(vid).removeItem()
        }
        TrnscrbLog.shared.info("Pruned \(stale.count) voice(s) heard once, over \(maxAgeDays) days ago")
        return stale
    }

    // MARK: - summary

    public static func summary() -> [[String: Any]] {
        let store = load()
        let ids = store.voices.keys.sorted()
        return ids.map { vid in
            guard let entry = store.voices[vid] else { return [:] }
            let meetingList = entry.seen.map { $0.meeting }.filter { !$0.isEmpty }
            return [
                "id": vid,
                "name": entry.name,
                "observations": entry.observations,
                "speech_secs": entry.speechSecs,
                "updated_at": entry.updatedAt,
                "dimension": entry.vector.count,
                "clip": samplePath(vid).fileExists,
                "meetings": meetingList,
            ]
        }
    }

    // MARK: - Date helpers

    /// Format a Date as YYYY-MM-DDTHH:MM:SS (matches Python's
    /// `datetime.now().isoformat(timespec="seconds")`).
    private static func isoFrom(_ date: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "yyyy-MM-dd'T'HH:mm:ss"
        f.locale = Locale(identifier: "en_US_POSIX")
        f.timeZone = .current
        return f.string(from: date)
    }
}

// MARK: - File helpers

private extension URL {
    var fileExists: Bool {
        FileManager.default.fileExists(atPath: path)
    }
    func removeItem() throws {
        try FileManager.default.removeItem(at: self)
    }
    func move(to dest: URL) throws {
        try FileManager.default.moveItem(at: self, to: dest)
    }
}

// MARK: - Minimal WAV reader/writer (supports PCM only)

private struct WAVHeader {
    var sampleRate: Int
    var channels: Int
    var bitsPerSample: Int
    var numFrames: Int
}

private extension WAVHeader {
    static func read(from url: URL) -> WAVHeader? {
        do {
            let data = try Data(contentsOf: url)
            guard data.count > 44 else { return nil }

            // RIFF header
            let riff = data.subdata(in: 0..<4)
            guard riff == Data([0x52, 0x49, 0x46, 0x46]) else { return nil } // "RIFF"
            guard data.subdata(in: 8..<12) == Data([0x57, 0x41, 0x56, 0x45]) else { return nil } // "WAVE"

            // Find fmt chunk
            var offset = 12
            while offset < data.count - 8 {
                let chunkId = data.subdata(in: offset..<offset + 4)
                let chunkSize = leUInt32(data, offset: offset + 4)
                offset += 8
                guard chunkSize > 0 && offset + Int(chunkSize) <= data.count else { return nil }

                if chunkId == Data([0x66, 0x6d, 0x74, 0x20]) { // "fmt "
                    guard chunkSize >= 16 else { return nil }
                    let audioFormat = leUInt16(data, offset: offset)
                    guard audioFormat == 1 else { return nil } // PCM only
                    let channels = leUInt16(data, offset: offset + 2)
                    let sampleRate = leUInt32(data, offset: offset + 4)
                    let bitsPerSample = leUInt16(data, offset: offset + 14)
                    offset += Int(chunkSize)

                    // Find data chunk
                    while offset < data.count - 8 {
                        let dataChunkId = data.subdata(in: offset..<offset + 4)
                        let dataSize = leUInt32(data, offset: offset + 4)
                        offset += 8
                        if dataChunkId == Data([0x64, 0x61, 0x74, 0x61]) { // "data"
                            let bytesPerFrame = Int(channels) * Int(bitsPerSample) / 8
                            let numFrames = bytesPerFrame > 0 ? Int(dataSize) / bytesPerFrame : 0
                            return WAVHeader(
                                sampleRate: Int(sampleRate),
                                channels: Int(channels),
                                bitsPerSample: Int(bitsPerSample),
                                numFrames: numFrames)
                        }
                        offset += Int(dataSize)
                    }
                    return nil
                }
                offset += Int(chunkSize)
            }
            return nil
        } catch {
            return nil
        }
    }

    static func write(
        _ audioData: Data,
        to url: URL,
        sampleRate: Int,
        channels: Int,
        bitsPerSample: Int
    ) throws {
        let bytesPerFrame = channels * bitsPerSample / 8
        let dataSize = audioData.count
        let fileSize = 36 + dataSize
        var data = Data()

        // RIFF header
        data.append(Data([0x52, 0x49, 0x46, 0x46])) // "RIFF"
        data.append(leUInt32(UInt32(fileSize)))
        data.append(Data([0x57, 0x41, 0x56, 0x45])) // "WAVE"

        // fmt chunk
        data.append(Data([0x66, 0x6d, 0x74, 0x20])) // "fmt "
        data.append(leUInt32(16))  // chunk size
        data.append(leUInt16(1))   // PCM
        data.append(leUInt16(UInt16(channels)))
        data.append(leUInt32(UInt32(sampleRate)))
        data.append(leUInt32(UInt32(sampleRate * bytesPerFrame)))
        data.append(leUInt16(UInt16(bytesPerFrame)))
        data.append(leUInt16(UInt16(bitsPerSample)))

        // data chunk
        data.append(Data([0x64, 0x61, 0x74, 0x61])) // "data"
        data.append(leUInt32(UInt32(dataSize)))
        data.append(audioData)

        try data.write(to: url)
    }
}

private func leUInt16(_ data: Data, offset: Int) -> UInt16 {
    guard offset + 1 < data.count else { return 0 }
    return UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
}

private func leUInt32(_ data: Data, offset: Int) -> UInt32 {
    guard offset + 3 < data.count else { return 0 }
    return UInt32(data[offset])
        | (UInt32(data[offset + 1]) << 8)
        | (UInt32(data[offset + 2]) << 16)
        | (UInt32(data[offset + 3]) << 24)
}

private func leUInt32(_ v: UInt32) -> Data {
    Data([UInt8(v & 0xFF),
          UInt8((v >> 8) & 0xFF),
          UInt8((v >> 16) & 0xFF),
          UInt8((v >> 24) & 0xFF)])
}

private func leUInt16(_ v: UInt16) -> Data {
    Data([UInt8(v & 0xFF),
          UInt8((v >> 8) & 0xFF)])
}