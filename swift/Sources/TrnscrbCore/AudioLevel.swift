import Foundation

/// Loudness of a 16-bit PCM WAV, used to reject silence.
///
/// Whisper invents whole sentences from a quiet room, so anything that is
/// about to be transcribed checks this first.
public enum AudioLevel {
    /// Root-mean-square level (0…1), or 0 when the file is unreadable.
    public static func rms(_ url: URL) -> Float {
        guard let data = try? Data(contentsOf: url), data.count > 44 else { return 0 }
        let samples = data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) -> (sum: Double, count: Int) in
            let bytes = raw.dropFirst(44)
            let count = bytes.count / 2
            guard count > 0 else { return (0, 0) }
            var sum = 0.0
            bytes.withUnsafeBytes { (buf: UnsafeRawBufferPointer) in
                let values = buf.bindMemory(to: Int16.self)
                for i in 0..<count {
                    let sample = Double(values[i]) / 32768.0
                    sum += sample * sample
                }
            }
            return (sum, count)
        }
        guard samples.count > 0 else { return 0 }
        return Float((samples.sum / Double(samples.count)).squareRoot())
    }
}
