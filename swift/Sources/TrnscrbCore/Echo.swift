import Foundation

// MARK: - Constants (source of truth from trnscrb/echo.py)

/// Target rate for decimation (both streams decimated to this).
private let targetRate: Double = 8_000

/// Max lag at target rate (500 ms).
private let maxLag = 4_000

/// Lag step (12.5 ms at target rate).
private let lagStep = 100

/// How much recent audio each stream keeps (1 s at target rate).
private let window = 8_000

/// System audio floor (~-48 dBFS).
private let sysFloor = 0.004

/// Mic floor (~-60 dBFS).
private let micFloor = 0.001

/// Small epsilon for numerical stability in NCC denominator.
private let eps = 1e-10

// MARK: - _rms

/// Root-mean-square of a 1-D energy array.
/// Byte-equal to Python's ``np.sqrt(np.mean(np.square(x)))`` — same
/// accumulation order, same intermediate precision.
public func _rms(_ x: [Double]) -> Double {
    guard !x.isEmpty else { return Double.nan }
    var sum: Double = 0.0
    for v in x { sum += v * v }
    return sqrt(sum / Double(x.count))
}

// MARK: - confident

/// Whether the recent scores say the echo is real, with hysteresis.
///
/// ``history`` is the running scores, oldest first. A score at or above
/// ``threshold`` arms the gate; it only disarms at or below
/// ``threshold - hysteresis``, so a dip back toward — but not through —
/// the threshold keeps a real echo armed.
public func confident(_ history: [Double], threshold: Double, hysteresis: Double = 0.10) -> Bool {
    var armed = false
    let floor = threshold - hysteresis
    for s in history {
        armed = armed || s >= threshold
        if s <= floor {
            armed = false
        }
    }
    return armed
}

// MARK: - EchoScorer

/// Running echo score between a mic stream and a system-audio stream.
///
/// Feed it paired blocks from the same moment — the recorder's callback
/// pairs them, the mic already delayed to meet system audio — and it
/// returns a smoothed 0..1 score: how strongly the mic's recent window
/// follows the system track at a small lag. The score is 0 until both
/// streams have a full window of history (warmup), and it decays toward 0
/// while either stream is silent.
///
/// - Parameters:
///   - sampleRate: capture sample rate (default 16 kHz).
///   - alpha: EMA smoothing factor (default 0.35).
public class EchoScorer {
    private let factor: Int
    private let cap: Int
    private var mic: [Double]
    private var sys: [Double]
    private let alpha: Double
    private var _score: Double
    private let lags: [Double]

    /// The current running score (0..1); 0 during warmup.
    public var score: Double { _score }

    public init(sampleRate: Int = 16_000, alpha: Double = 0.35) {
        self.factor = max(1, Int(round(Double(sampleRate) / targetRate)))
        self.cap = window + maxLag
        self.mic = []
        self.sys = []
        self.alpha = alpha
        self._score = 0.0
        self.lags = stride(from: 0.0, through: Double(maxLag), by: Double(lagStep))
            .map { Double($0) }
    }

    /// Drop the buffers and the running score (a new recording).
    public func reset() {
        self.mic = []
        self.sys = []
        self._score = 0.0
    }

    /// Score one pair of new blocks; return the running score (0..1).
    ///
    /// ``mic`` and ``system`` are mono arrays from the same moment. Returns 0
    /// until both streams hold a full window of history.
    public func update(mic: [Double], system: [Double]) -> Double {
        let micDec = decimate(mic, factor)
        let sysDec = decimate(system, factor)
        guard !micDec.isEmpty, !sysDec.isEmpty else { return _score }

        self.mic = appendTrim(self.mic, micDec, cap)
        self.sys = appendTrim(self.sys, sysDec, cap)

        guard self.mic.count >= cap, self.sys.count >= cap else {
            return 0.0  // still warming up
        }

        // a = last `window` samples from mic buffer (starting at maxLag).
        let aStart = self.mic.count - window
        let a = Array(self.mic[aStart...])

        let aRms = _rms(a)
        let sysRms = _rms(Array(self.sys[(self.sys.count - window)...]))

        var raw: Double
        if aRms < micFloor || sysRms < sysFloor {
            raw = 0.0  // no evidence on one side; let the score decay
        } else {
            raw = max(0.0, bestNCC(a, self.sys))
        }

        _score = min(1.0, (1.0 - alpha) * _score + alpha * raw)
        return _score
    }

    // MARK: - private helpers

    private func decimate(_ x: [Double], _ factor: Int) -> [Double] {
        stride(from: 0, to: x.count, by: factor).map { x[$0] }
    }

    private func appendTrim(
        _ buf: [Double], _ new: [Double], _ cap: Int
    ) -> [Double] {
        let combined = buf + new
        return combined.count <= cap ? combined
            : Array(combined.suffix(cap))
    }

    /// Peak normalized cross-correlation of ``a`` against the system buffer
    /// at every candidate lag (0 = no correlation, 1 = a copy).
    private func bestNCC(_ a: [Double], _ sysBuf: [Double]) -> Double {
        let winLen = a.count
        guard winLen > 0 else { return 0.0 }

        let aMean = a.reduce(0.0, +) / Double(winLen)
        let an = a.map { $0 - aMean }

        let normA = sqrt(an.reduce(0.0, { $0 + $1 * $1 }))
        guard normA > eps else { return 0.0 }

        var maxCorr = -1e30

        for lagIdx in lags.indices {
            let lag = lags[lagIdx]
            let base = Double(maxLag) - lag

            // Extract b[j] = sysBuf[Int(base) + j] for j in 0..winLen-1.
            // All indices are valid because sysBuf has >= cap = window + maxLag
            // entries, and base ranges from 0..maxLag.
            let bCount = min(winLen, sysBuf.count - Int(base))
            if bCount < winLen { continue }  // shouldn't happen with correct buffer size

            // Compute mean and normalize.
            var bSum = 0.0
            for j in 0..<winLen {
                bSum += sysBuf[Int(base) + j]
            }
            let bMean = bSum / Double(winLen)

            // Compute dot product and norms in one pass.
            var dot = 0.0
            var normB2 = 0.0
            for j in 0..<winLen {
                let aVal = an[j]
                let bVal = sysBuf[Int(base) + j] - bMean
                dot += aVal * bVal
                normB2 += bVal * bVal
            }

            let normB = sqrt(normB2)
            if normB < eps { continue }

            let corr = dot / (normB * normA + eps)
            if corr > maxCorr { maxCorr = corr }
        }

        return maxCorr
    }
}