import Foundation
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// Port of trnscrb/catalog.py — the model catalog: every model trnscrb
/// downloads, where it comes from, and how it fares on the machine.
///
/// Pure module: no macOS-only imports, so the headless server and the test
/// suite import it on any platform.

// MARK: - Verify constants

/// Per-entry download states, returned by verify().
public enum VerifyStatus: String, @unchecked Sendable {
    case missing = "missing"
    case ok = "ok"
    case mismatch = "mismatch"
    case notVerifiable = "not-verifiable"
}

public let VERIFY_MISSING = "missing"
public let VERIFY_OK = "ok"
public let VERIFY_MISMATCH = "mismatch"
public let VERIFY_NOT_VERIFIABLE = "not-verifiable"

// MARK: - Catalog entries

/// The backends that recommend() scores. Diarization and search models are
/// hardware-independent and always run (when dependencies are installed),
/// so they are catalogued but not scored.
private let TRANSCRIPTION_BACKENDS = ["parakeet", "qwen3", "whisper", "voxtral"]

/// A model catalog entry. Fields mirror the Python dicts exactly.
public struct CatalogEntry: @unchecked Sendable {
    public let id: String
    public let backend: String
    public let source: String
    public let approxSizeGb: Double
    public let sha256: String?
    public let file: String?
    public let requirements: [String: Any]
    public let quality: Int
    public let modelSize: String?
    public let notes: String
}

/// The model catalog — declarative list of models. Byte-exact copy of the
/// Python CATALOG list.
public let CATALOG: [CatalogEntry] = [
    CatalogEntry(
        id: "parakeet-tdt-0.6b-v3",
        backend: "parakeet",
        source: "mlx-community/parakeet-tdt-0.6b-v3",
        approxSizeGb: 2.5,
        sha256: nil,
        file: nil,
        requirements: ["apple_silicon": true, "min_ram_gb": 8],
        quality: 10,
        modelSize: nil,
        notes: "best for English meetings; word timings feed the speaker labelling"
    ),
    CatalogEntry(
        id: "qwen3-asr-0.6b",
        backend: "qwen3",
        source: "Qwen/Qwen3-ASR-0.6B",
        approxSizeGb: 1.9,
        sha256: nil,
        file: nil,
        requirements: ["apple_silicon": true, "min_ram_gb": 8],
        quality: 9,
        modelSize: nil,
        notes: "multilingual; the auto backend routes non-English meetings here"
    ),
    CatalogEntry(
        id: "qwen3-asr-1.7b",
        backend: "qwen3",
        source: "Qwen/Qwen3-ASR-1.7B",
        approxSizeGb: 4.7,
        sha256: nil,
        file: nil,
        requirements: ["apple_silicon": true, "min_ram_gb": 16],
        quality: 10,
        modelSize: nil,
        notes: "more accurate qwen3 variant for bigger machines (opt in via qwen3_model_id)"
    ),
    CatalogEntry(
        id: "whisper-tiny",
        backend: "whisper",
        source: "Systran/faster-whisper-tiny",
        approxSizeGb: 0.08,
        sha256: nil,
        file: nil,
        requirements: ["min_ram_gb": 4],
        quality: 4,
        modelSize: "tiny",
        notes: "smallest Whisper; last resort on constrained machines"
    ),
    CatalogEntry(
        id: "whisper-base",
        backend: "whisper",
        source: "Systran/faster-whisper-base",
        approxSizeGb: 0.15,
        sha256: nil,
        file: nil,
        requirements: ["min_ram_gb": 4],
        quality: 5,
        modelSize: "base",
        notes: "light Whisper for constrained machines"
    ),
    CatalogEntry(
        id: "whisper-small",
        backend: "whisper",
        source: "Systran/faster-whisper-small",
        approxSizeGb: 0.49,
        sha256: nil,
        file: nil,
        requirements: ["min_ram_gb": 4],
        quality: 6,
        modelSize: "small",
        notes: "the default Whisper size and the fallback every backend falls back to"
    ),
    CatalogEntry(
        id: "whisper-medium",
        backend: "whisper",
        source: "Systran/faster-whisper-medium",
        approxSizeGb: 1.53,
        sha256: nil,
        file: nil,
        requirements: ["min_ram_gb": 8],
        quality: 7,
        modelSize: "medium",
        notes: "more accurate Whisper for machines with room"
    ),
    CatalogEntry(
        id: "whisper-turbo",
        backend: "whisper",
        source: "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        approxSizeGb: 1.62,
        sha256: nil,
        file: nil,
        requirements: ["min_ram_gb": 8],
        quality: 8,
        modelSize: "turbo",
        notes: "large-v3-turbo: near large-v3 accuracy at half the decode cost"
    ),
    CatalogEntry(
        id: "whisper-large-v3",
        backend: "whisper",
        source: "Systran/faster-whisper-large-v3",
        approxSizeGb: 3.09,
        sha256: nil,
        file: nil,
        requirements: ["min_ram_gb": 16],
        quality: 8,
        modelSize: "large-v3",
        notes: "most accurate standard Whisper"
    ),
    CatalogEntry(
        id: "voxtral-mini-3b",
        backend: "voxtral",
        source: "mistralai/Voxtral-Mini-3B-2507",
        approxSizeGb: 9.4,
        sha256: nil,
        file: nil,
        requirements: ["min_ram_gb": 16],
        quality: 8,
        modelSize: nil,
        notes: "Mistral's multilingual ASR (opt in via transcription_backend=voxtral; slow on CPU)"
    ),
    CatalogEntry(
        id: "pyannote-community-1",
        backend: "diarization",
        source: "pyannote/speaker-diarization-community-1",
        approxSizeGb: 1.0,
        sha256: nil,
        file: nil,
        requirements: ["min_ram_gb": 8],
        quality: 0,
        modelSize: nil,
        notes: "preferred speaker-diarization pipeline; gated — accept the terms at hf.co first"
    ),
    CatalogEntry(
        id: "pyannote-3.1",
        backend: "diarization",
        source: "pyannote/speaker-diarization-3.1",
        approxSizeGb: 0.7,
        sha256: nil,
        file: nil,
        requirements: ["min_ram_gb": 8],
        quality: 0,
        modelSize: nil,
        notes: "legacy pipeline, fallback when community-1 cannot load; also gated on hf.co"
    ),
    CatalogEntry(
        id: "all-minilm-l6-v2",
        backend: "semantic_search",
        source: "sentence-transformers/all-MiniLM-L6-v2",
        approxSizeGb: 0.1,
        sha256: nil,
        file: nil,
        requirements: ["min_ram_gb": 4],
        quality: 0,
        modelSize: nil,
        notes: "embeds transcript passages for semantic search; ~90 MB after download"
    ),
]

// MARK: - Lookup

/// _entry_by_id: find a catalog entry by its id.
public func entryById(_ modelId: String) -> CatalogEntry? {
    CATALOG.first { $0.id == modelId }
}

// MARK: - Machine facts (parameterized seam)

/// Machine facts for recommend(): {"apple_silicon": bool, "ram_gb": float}.
///
/// In the macOS app this reads live platform info. Tests inject a dict.
public struct MachineFacts {
    public var appleSilicon: Bool
    public var ramGb: Double

    public init(appleSilicon: Bool = false, ramGb: Double = 16.0) {
        self.appleSilicon = appleSilicon
        self.ramGb = ramGb
    }
}

/// Read the machine's real facts (platform-based, same logic as Python).
///
/// On Darwin: checks platform.processor() for ARM. On Linux/other:
/// apple_silicon stays false (the same as Python's platform.system() != "Darwin").
public func machineFacts() -> MachineFacts {
    var facts = MachineFacts(appleSilicon: false, ramGb: 16.0)
    if isDarwinPlatform() {
        facts.appleSilicon = isAppleSiliconProcessor()
    }
    let ram = totalRamGb()
    if let ram { facts.ramGb = ram }
    return facts
}

/// Check if running on Darwin (macOS).
private func isDarwinPlatform() -> Bool {
    #if os(macOS)
        return true
    #elseif os(Linux)
        // On Linux, try uname; sysname starts with "Darwin" for Darwin kernels.
        // Most Linux builds just return false here.
        return false
    #else
        return false
    #endif
}

private var _totalRamCached: Double?
private func totalRamGb() -> Double? {
    if let cached = _totalRamCached { return cached }
    // macOS: sysctl hw.memsize
    if isDarwinPlatform() {
        let out = shellOut(["sysctl", "-n", "hw.memsize"])
        if let trimmed = out?.trimmingCharacters(in: .whitespacesAndNewlines),
           let bytes = Double(trimmed) {
            let gb = bytes / 1e9
            _totalRamCached = gb
            return gb
        }
    }
    // Linux /proc/meminfo fallback (kB → GB)
    do {
        let text = try String(contentsOf: URL(fileURLWithPath: "/proc/meminfo"), encoding: .utf8)
        for line in text.split(separator: "\n", omittingEmptySubsequences: false) {
            let trimmed = line.trimmingCharacters(in: .whitespaces)
            if trimmed.hasPrefix("MemTotal:") {
                let parts = trimmed.split(separator: " ")
                if parts.count >= 2, let kb = Double(parts[1]) {
                    let gb = kb / (1024.0 * 1024.0)
                    _totalRamCached = gb
                    return gb
                }
            }
        }
    } catch {}
    _totalRamCached = nil
    return nil
}

/// Check if the processor string indicates ARM/Apple Silicon.
private func isAppleSiliconProcessor() -> Bool {
    // Check sysctl hw.optional.arm64 (the most reliable indicator)
    let out = shellOut(["sysctl", "-n", "hw.optional.arm64"])
    return out?.trimmingCharacters(in: .whitespaces) == "1"
}

/// Run a small command and return stdout (or nil on failure).
private func shellOut(_ args: [String]) -> String? {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = args
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = Pipe()
    do {
        try process.run()
        process.waitUntilExit()
        let data = try pipe.fileHandleForReading.readToEnd() ?? Data()
        return String(data: data, encoding: .utf8)
    } catch {
        return nil
    }
}

// MARK: - Recommend

/// The transcription backend + model this machine should run.
///
/// Mirrors the Python recommend(): gate the catalog on what the hardware
/// can run, rank by quality, break ties toward smaller download.
public struct RecommendResult: @unchecked Sendable {
    public var entryId: String
    public var backend: String
    public var model: String
    public var modelSize: String?
    public var reason: String
}

/// recommend(facts:) — pick the best model given machine facts.
/// Pass nil to use the machine's real facts.
public func recommend(facts: MachineFacts? = nil) -> RecommendResult {
    let facts = facts ?? machineFacts()
    let apple = facts.appleSilicon
    let ram = facts.ramGb

    var best: (rank: (Int, Double), entry: CatalogEntry)? = nil

    for entry in CATALOG {
        // Skip non-transcription backends
        guard TRANSCRIPTION_BACKENDS.contains(entry.backend) else { continue }

        // Check hardware requirements
        if let req = entry.requirements["apple_silicon"] as? Bool, req && !apple {
            continue
        }
        if let minRam = entry.requirements["min_ram_gb"] as? Double, ram < minRam {
            continue
        }
        if let minRam = entry.requirements["min_ram_gb"] as? Int, Double(ram) < Double(minRam) {
            continue
        }

        let quality = entry.quality
        let size = entry.approxSizeGb
        let rank = (quality, -size)

        if best == nil || rank > best!.rank {
            best = (rank, entry)
        }
    }

    guard let bestEntry = best?.entry else {
        // Nothing fits — offer whisper-tiny as the smallest model.
        guard let tiny = entryById("whisper-tiny") else {
            return RecommendResult(entryId: "", backend: "", model: "", modelSize: nil, reason: "no catalog entries")
        }
        return RecommendResult(
            entryId: tiny.id,
            backend: tiny.backend,
            model: tiny.source,
            modelSize: tiny.modelSize,
            reason: "nothing else fits this machine; whisper tiny is the smallest that runs"
        )
    }

    let hw = apple ? "Apple Silicon" : "Intel"
    let reason = "best quality that fits this machine (\(hw), \(Int(ram)) GB RAM)"

    return RecommendResult(
        entryId: bestEntry.id,
        backend: bestEntry.backend,
        model: bestEntry.source,
        modelSize: bestEntry.modelSize,
        reason: reason
    )
}

// MARK: - Configured entries

/// The transcription entries the configured backend actually loads.
///
/// Port of configured_entries(settings:) — mirrors the Python fallback chain.
public func configuredEntries(_ settings: [String: Any]) -> [CatalogEntry] {
    let backend = (settings["transcription_backend"] as? String ?? "auto").lowercased().trimmingCharacters(in: .whitespaces)
    var picks: [String] = []

    if backend == "auto" || backend == "parakeet" {
        picks.append("parakeet-tdt-0.6b-v3")
    }
    if backend == "auto" || backend == "qwen3" {
        picks.append("qwen3-asr-0.6b")
    }
    if backend == "voxtral" {
        picks.append("voxtral-mini-3b")
    }
    let modelSize = (settings["model_size"] as? String ?? "small").lowercased().trimmingCharacters(in: .whitespaces)
    picks.append("whisper-\(modelSize)")

    var out: [CatalogEntry] = []
    for pid in picks {
        guard var entry = entryById(pid) else { continue }

        if pid == "parakeet-tdt-0.6b-v3" {
            let custom = (settings["parakeet_model_id"] as? String ?? "").lowercased()
                .trimmingCharacters(in: .whitespaces)
            if !custom.isEmpty {
                entry = CatalogEntry(
                    id: entry.id,
                    backend: entry.backend,
                    source: custom,
                    approxSizeGb: entry.approxSizeGb,
                    sha256: entry.sha256,
                    file: entry.file,
                    requirements: entry.requirements,
                    quality: entry.quality,
                    modelSize: entry.modelSize,
                    notes: entry.notes
                )
            }
        }
        out.append(entry)
    }
    return out
}

// MARK: - Verification helpers

/// Path helpers for HuggingFace cache. Parameterized via cacheRoot.
public func hfHubRoot(cacheRoot: String? = nil) -> URL {
    let cache = ProcessInfo.processInfo.environment["HF_HUB_CACHE"]
        ?? ProcessInfo.processInfo.environment["HF_HOME"]
    let root: URL
    if let cache, let url = URL(string: cache), url.isFileURL {
        root = url
    } else {
        root = URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent(".cache/huggingface")
    }
    if root.lastPathComponent != "hub" {
        return root.appendingPathComponent("hub")
    }
    return root
}

/// _repo_dir — the HF cache directory for a model entry.
public func repoDir(_ entry: CatalogEntry, cacheRoot: URL? = nil) -> URL {
    let root = cacheRoot ?? hfHubRoot()
    let source = entry.source.isEmpty ? entry.id : entry.source
    let repoId = source.replacingOccurrences(of: "/", with: "--")
    return root.appendingPathComponent("models--\(repoId)")
}

/// _snapshot_files — every file under the repo's snapshots/ directory.
public func snapshotFiles(_ repoDir: URL) -> [URL] {
    let snapshots = repoDir.appendingPathComponent("snapshots")
    guard let enumerator = FileManager.default.enumerator(
        at: snapshots, includingPropertiesForKeys: [], options: [.skipsHiddenFiles])
    else { return [] }
    var files: [URL] = []
    for case let url as URL in enumerator {
#if canImport(Darwin)
        // Darwin's Foundation spells the out-param ObjCBool; corelibs uses Bool.
        var isDirectory = ObjCBool(false)
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
              isDirectory.boolValue else { continue }
#else
        var isDirectory = false
        guard FileManager.default.fileExists(atPath: url.path, isDirectory: &isDirectory),
              isDirectory else { continue }
#endif
        files.append(url)
    }
    return files
}

/// disk_size — total bytes this entry occupies in the model cache.
public func diskSize(_ entry: CatalogEntry, cacheRoot: URL? = nil) -> Int {
    let repo = repoDir(entry, cacheRoot: cacheRoot)
    let files = snapshotFiles(repo)
    return files.map { sizeOf($0) }.reduce(0, +)
}

private func sizeOf(_ url: URL) -> Int {
    guard let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
          let size = attrs[.size] as? Int else { return 0 }
    return size
}

// MARK: - SHA-256

/// Pure Swift SHA-256 implementation matching Python's hashlib.sha256.
/// Compact implementation following NIST FIPS 180-4.
public enum SHA256Helpers {
    // SHA-256 constants (first 32 bits of the fractional parts of the square roots of the first 64 primes)
    private static let K: [UInt32] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5,
        0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
        0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3,
        0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5,
        0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ]

    private static let ROUND = 64

    /// Compute SHA-256 hex digest of data.
    public static func digest(_ data: Data) -> String {
        let msg = [UInt8](data)
        let msgLen = msg.count * 8  // bits

        // Pre-processing
        var tmp = msg
        tmp.append(0x80)
        while (tmp.count % 64) != 56 {
            tmp.append(0)
        }
        // Append original length as 64-bit big-endian
        var lenBuf = Data()
        var bigEndianLen = UInt64(msgLen).bigEndian
        lenBuf.append(contentsOf: Data(bytes: &bigEndianLen, count: 8))
        tmp.append(contentsOf: lenBuf)

        // Initialize hash values
        var h0: UInt32 = 0x6a09e667
        var h1: UInt32 = 0xbb67ae85
        var h2: UInt32 = 0x3c6ef372
        var h3: UInt32 = 0xa54ff53a
        var h4: UInt32 = 0x510e527f
        var h5: UInt32 = 0x9b05688c
        var h6: UInt32 = 0x1f83d9ab
        var h7: UInt32 = 0x5be0cd19

        // Process each 512-bit chunk
        for chunkStart in stride(from: 0, to: tmp.count, by: 64) {
            var w: [UInt32] = Array(repeating: 0, count: 64)
            for i in 0..<16 {
                let offset = chunkStart + i * 4
                w[i] = UInt32(tmp[offset]) << 24
                    | UInt32(tmp[offset + 1]) << 16
                    | UInt32(tmp[offset + 2]) << 8
                    | UInt32(tmp[offset + 3])
            }
            for i in 16..<ROUND {
                let s0 = ror(w[i-15], 7) ^ ror(w[i-15], 18) ^ (w[i-15] >> 3)
                let s1 = ror(w[i-2], 17) ^ ror(w[i-2], 19) ^ (w[i-2] >> 10)
                w[i] = w[i-16] &+ s0 &+ w[i-7] &+ s1
            }

            var a = h0, b = h1, c = h2, d = h3
            var e = h4, f = h5, g = h6, h = h7

            for i in 0..<ROUND {
                let s1 = ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)
                let ch = (e & f) ^ (~e & g)
                let temp1 = h &+ s1 &+ ch &+ K[i] &+ w[i]
                let s0 = ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)
                let maj = (a & b) ^ (a & c) ^ (b & c)
                let temp2 = s0 &+ maj

                h = g
                g = f
                f = e
                e = d &+ temp1
                d = c
                c = b
                b = a
                a = temp1 &+ temp2
            }

            h0 = h0 &+ a
            h1 = h1 &+ b
            h2 = h2 &+ c
            h3 = h3 &+ d
            h4 = h4 &+ e
            h5 = h5 &+ f
            h6 = h6 &+ g
            h7 = h7 &+ h
        }

        // Produce the final hash value (big-endian)
        var output = [UInt8](repeating: 0, count: 32)
        let values: [UInt32] = [h0, h1, h2, h3, h4, h5, h6, h7]
        for i in 0..<8 {
            output[i*4]   = UInt8((values[i] >> 24) & 0xFF)
            output[i*4+1] = UInt8((values[i] >> 16) & 0xFF)
            output[i*4+2] = UInt8((values[i] >>  8) & 0xFF)
            output[i*4+3] = UInt8((values[i])        & 0xFF)
        }
        return output.map { String(format: "%02x", $0) }.joined()
    }

    private static func ror(_ v: UInt32, _ n: UInt32) -> UInt32 {
        (v >> n) | (v << (32 - n))
    }
}

/// _hash_file — compute sha256 hex digest of a file, reading 1 MB chunks.
/// Matches Python: hashlib.sha256(chunk) for each 1MB chunk.
public func hashFile(_ path: URL) -> String {
    guard let fileHandle = try? FileHandle(forReadingFrom: path) else { return "" }
    defer { try? fileHandle.close() }
    var data = Data()
    // We accumulate and hash at the end — equivalent to the Python stream update
    while true {
        let chunk = fileHandle.readData(ofLength: 1024 * 1024)
        data.append(chunk)
        if chunk.count == 0 { break }
    }
    return SHA256Helpers.digest(data)
}

// MARK: - Verify

/// The download state of one entry: missing / ok / mismatch / not-verifiable.
public struct VerifyResult: @unchecked Sendable {
    public var id: String
    public var status: String
    public var sizeBytes: Int
    public var detail: String
}

/// verify(entry:) — check one entry against expected files + checksum.
public func verify(_ entry: CatalogEntry, cacheRoot: URL? = nil) -> VerifyResult {
    var result = VerifyResult(
        id: entry.id,
        status: VERIFY_MISSING,
        sizeBytes: 0,
        detail: ""
    )

    let repo = repoDir(entry, cacheRoot: cacheRoot)
    let files = snapshotFiles(repo)
    result.sizeBytes = files.map { sizeOf($0) }.reduce(0, +)

    guard !files.isEmpty else {
        // faster-whisper can also keep its ct2 cache outside the hub
        if entry.backend == "whisper",
           let size = entry.modelSize,
           let cacheDir = try? FileManager.default.url(
               for: .cachesDirectory, in: .userDomainMask, appropriateFor: nil, create: false) {
            let ct2 = cacheDir.appendingPathComponent("faster_whisper")
            if FileManager.default.fileExists(atPath: ct2.path) {
                do {
                    let entries = try FileManager.default.contentsOfDirectory(
                        at: ct2, includingPropertiesForKeys: [])
                    if entries.contains(where: { $0.lastPathComponent.contains(size) }) {
                        result.status = VERIFY_NOT_VERIFIABLE
                        result.detail = "downloaded to the ct2 local cache (no pinned checksum)"
                        return result
                    }
                } catch {}
            }
        }
        result.detail = "not downloaded (expected \(entry.source.isEmpty ? entry.id : entry.source))"
        return result
    }

    // Check if a sha256 is pinned
    guard let expectedHash = entry.sha256, !expectedHash.isEmpty else {
        result.status = VERIFY_NOT_VERIFIABLE
        result.detail = "downloaded; no pinned checksum to verify against"
        return result
    }

    // Find the target file
    let targetFile = entry.file
    let matches = files.filter { targetFile == nil || $0.lastPathComponent == targetFile }
    guard !matches.isEmpty else {
        result.detail = "downloaded but the pinned file is absent (partial download?)"
        return result
    }

    let digest = hashFile(matches[0])
    if digest == expectedHash.lowercased() {
        result.status = VERIFY_OK
        result.detail = "checksum verified"
    } else {
        result.status = VERIFY_MISMATCH
        result.detail = "sha256 \(digest) != pinned \(expectedHash.lowercased())"
        TrnscrbLog.shared.warning(
            "Model \(entry.id) failed checksum verification: \(result.detail)"
        )
    }
    return result
}

/// verify_all — verify every entry in the catalog (or a given subset).
public func verifyAll(_ entries: [CatalogEntry]? = nil, cacheRoot: URL? = nil) -> [VerifyResult] {
    let targets = entries ?? CATALOG
    return targets.map { verify($0, cacheRoot: cacheRoot) }
}