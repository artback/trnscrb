import Foundation
#if canImport(FoundationNetworking)
import FoundationNetworking
#endif

/// Model bootstrap: the Swift app is self-sufficient — it obtains the
/// model artifacts it needs without the Python app being installed.
///
/// Artifacts live under the shared config dir (~/.config/trnscrb/models)
/// so both apps share one on-disk store:
///
///   models/whisper-<size>/   CT2 Whisper (model.bin, config.json, vocabulary.txt)
///   models/diarization/      ONNX diarization (segmentation.onnx, embedding.onnx)
///
/// The CT2 Whisper model downloads from Hugging Face on demand. The
/// diarization ONNX pair is generated once by the dev-time export script
/// (swift/Scripts/export_onnx_models.py); when it is missing the diarizer
/// degrades to a no-op exactly like the Python app without pyannote.
public enum ModelBootstrap {
    /// Files a CT2 Whisper model directory must contain.
    public static let whisperFiles = ["model.bin", "config.json", "vocabulary.txt"]

    // MARK: - Directories

    /// ~/.config/trnscrb/models (created on demand).
    public static func modelsDir(_ paths: StoragePaths = .standard) -> URL {
        let dir = paths.configDir.appendingPathComponent("models")
        try? FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        return dir
    }

    public static func whisperDir(_ size: String, _ paths: StoragePaths = .standard) -> URL {
        modelsDir(paths).appendingPathComponent("whisper-\(size)")
    }

    /// Where the diarization ONNX pair lives (written by the export script).
    public static func diarizationDir(_ paths: StoragePaths = .standard) -> URL {
        modelsDir(paths).appendingPathComponent("diarization")
    }

    // MARK: - Resolution

    /// Hugging Face repo for a Whisper model size (from the catalog).
    public static func whisperSource(size: String) -> String {
        CATALOG.first { $0.backend == "whisper" && $0.modelSize == size }?.source
            ?? "Systran/faster-whisper-\(size)"
    }

    /// The dir holding a loadable CT2 Whisper model: the Swift-owned
    /// download first, then the shared HF hub cache (the Python app may
    /// have populated it). Nil when neither has the model.
    public static func resolveWhisperModelDir(
        size: String,
        _ paths: StoragePaths = .standard
    ) -> URL? {
        let owned = whisperDir(size, paths)
        if FileManager.default.fileExists(atPath: owned.appendingPathComponent("model.bin").path) {
            return owned
        }

        let hub = hfHubDir()
        let repoDir = hub.appendingPathComponent(
            "models--" + whisperSource(size: size).replacingOccurrences(of: "/", with: "--")
        )
        guard FileManager.default.fileExists(atPath: repoDir.path),
              let snapshots = try? FileManager.default.contentsOfDirectory(
                  at: repoDir.appendingPathComponent("snapshots"),
                  includingPropertiesForKeys: nil
              )
        else { return nil }
        for snap in snapshots where FileManager.default.fileExists(
            atPath: snap.appendingPathComponent("model.bin").path
        ) {
            return snap
        }
        return nil
    }

    /// True when the diarization ONNX pair is present and loadable.
    public static func hasDiarizationModels(_ paths: StoragePaths = .standard) -> Bool {
        let dir = diarizationDir(paths)
        // Only segmentation is required: the Swift diarizer stitches
        // window-local speakers instead of embedding and clustering them.
        return FileManager.default.fileExists(
            atPath: dir.appendingPathComponent("segmentation.onnx").path)
    }

    /// The shared HF hub cache root (honours HF_HUB_CACHE / HF_HOME).
    private static func hfHubDir() -> URL {
        let env = ProcessInfo.processInfo.environment
        if let cache = env["HF_HUB_CACHE"], !cache.isEmpty {
            return URL(fileURLWithPath: cache)
        }
        if let home = env["HF_HOME"], !home.isEmpty {
            return URL(fileURLWithPath: home).appendingPathComponent("hub")
        }
        return URL(fileURLWithPath: NSHomeDirectory())
            .appendingPathComponent(".cache/huggingface/hub")
    }

    // MARK: - Download

    /// Download the CT2 Whisper model from Hugging Face into the Swift-owned
    /// dir. Atomic per file (download to a temp name, then move) so an
    /// interrupted download never leaves a truncated model.bin.
    @discardableResult
    public static func downloadWhisperModel(
        size: String,
        _ paths: StoragePaths = .standard,
        token: String? = nil
    ) throws -> URL {
        let dir = whisperDir(size, paths)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)

        let source = whisperSource(size: size)
        for file in whisperFiles {
            let dest = dir.appendingPathComponent(file)
            guard !FileManager.default.fileExists(atPath: dest.path) else { continue }

            var url = URL(string: "https://huggingface.co/\(source)/resolve/main/\(file)")!
            var request = URLRequest(url: url)
            if let token, !token.isEmpty {
                request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
            }
            request.timeoutInterval = 600

            TrnscrbLog.shared.info("Downloading \(source)/\(file) …")
            let semaphore = DispatchSemaphore(value: 0)
            var resultData: Data?
            var resultResponse: URLResponse?
            var resultError: Error?
            let task = URLSession.shared.dataTask(with: request) { data, response, error in
                resultData = data
                resultResponse = response
                resultError = error
                semaphore.signal()
            }
            task.resume()
            semaphore.wait()
            if let resultError { throw resultError }
            let data = resultData ?? Data()
            let response = resultResponse
            guard let http = response as? HTTPURLResponse else {
                throw BootstrapError.badResponse
            }
            guard (200..<300).contains(http.statusCode) else {
                throw BootstrapError.httpStatus(http.statusCode)
            }

            let tmp = dir.appendingPathComponent(".\(file).part")
            try data.write(to: tmp)
            // A re-download can leave a previous file in place; overwrite it.
            if FileManager.default.fileExists(atPath: dest.path) {
                try? FileManager.default.removeItem(at: dest)
            }
            try FileManager.default.moveItem(at: tmp, to: dest)
            TrnscrbLog.shared.info("Downloaded \(file) (\(data.count / (1024 * 1024)) MB)")
        }
        return dir
    }

    public enum BootstrapError: LocalizedError {
        case badResponse
        case httpStatus(Int)

        public var errorDescription: String? {
            switch self {
            case .badResponse: return "model download: bad HTTP response"
            case .httpStatus(let code): return "model download failed (HTTP \(code))"
            }
        }
    }
}