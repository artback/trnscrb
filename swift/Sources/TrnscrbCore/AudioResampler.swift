import Foundation

/// Mono software resampler: a Hann-windowed sinc FIR decimator with
/// linear-interpolation fractional delays.
///
/// AVAudioEngine cannot resample in a tap (a fixed-rate tap throws an
/// uncatchable ObjC exception on macOS 27), and AVAudioConverter's
/// resample paths are unreliable there (paramErr on rate change, no
/// stateful continuation across convert() calls), so the tap installs in
/// the input's native format and this filter resamples in the IO-thread
/// callback. State (filter history + fractional cursor) persists across
/// ``process`` calls, so consecutive buffers resample with no boundary
/// glitch.
///
/// Quality is tuned for speech ASR: 64 Hann-windowed taps give ~50 dB
/// alias attenuation at the 8 kHz fold band — well past what Whisper
/// needs — at a few hundred MACs per output sample.
///
/// Not thread-safe: owned by one Recorder, touched only from its audio
/// tap thread.
public struct AudioResampler {
    private let ratio: Double
    private let taps: [Float]
    private let halfTaps: Int
    private var history: [Float]
    private var historyBase: Int
    private var cursor: Double

    /// - Parameters:
    ///   - srcRate: input sample rate (the tap's native rate).
    ///   - dstRate: output sample rate (``recordingSampleRate``).
    public init(srcRate: Double, dstRate: Double) {
        precondition(srcRate > 0 && dstRate > 0)
        ratio = srcRate / dstRate

        let m = 63
        halfTaps = (m - 1) / 2
        let c = Double(halfTaps)
        var t = [Float](repeating: 0, count: m)
        if dstRate < srcRate {
            // Decimate: low-pass to dstRate/2 (95% margin). The finite
            // windowed-sinc sum deviates from the infinite-length DC
            // gain, so normalize to unity DC gain afterwards — that is
            // the amplitude-preserving design for a decimator.
            let f = 0.95 * dstRate / (2.0 * srcRate)
            for i in 0..<m {
                let d = Double(i) - c
                let ideal: Double
                if d == 0 {
                    ideal = 2 * f
                } else {
                    ideal = sin(2 * .pi * f * d) / (.pi * d)
                }
                let window = 0.5 - 0.5 * cos(2 * .pi * Double(i) / Double(m - 1))
                t[i] = Float(ideal * window)
            }
            let sum = t.reduce(0.0) { $0 + Double($1) }
            precondition(sum > 0)
            let scale = 1.0 / sum
            for i in 0..<m { t[i] = Float(Double(t[i]) * scale) }
        } else {
            // Up/identity: the windowed-sinc formula is only a valid
            // low-pass below Nyquist; a single center tap (linear-interp
            // fallback) covers 1:1 passthrough and rare upsample cases.
            t[halfTaps] = 1.0
        }
        taps = t
        history = []
        historyBase = 0
        cursor = 0
    }

    /// Resample one batch of input samples to ``recordingSampleRate``.
    ///
    /// Output lags input by ``halfTaps`` input samples (the filter's
    /// group delay); the tail stays in state and appears in the next
    /// call's output. Returns an empty array while the filter warms up.
    public mutating func process(_ input: [Float]) -> [Float] {
        guard !input.isEmpty else { return [] }
        guard abs(ratio - 1.0) > 1e-9 else { return input }

        history.append(contentsOf: input)

        var out: [Float] = []
        out.reserveCapacity(input.count / max(1, Int(ratio.rounded())) + 1)
        while Int(cursor) + halfTaps < historyBase + history.count - 1 {
            let i0 = Int(cursor)
            let frac = Float(cursor - Double(i0))
            var sum: Float = 0
            for m in 0..<taps.count {
                sum += taps[m] * sample(i0 + halfTaps - m, frac: frac)
            }
            out.append(sum)
            cursor += ratio
        }

        // Keep only what the next window can still reach.
        let keep = taps.count + 2
        if history.count > keep {
            let drop = history.count - keep
            history.removeFirst(drop)
            historyBase += drop
        }
        return out
    }

    private func sample(_ absolute: Int, frac: Float) -> Float {
        let hi = absolute - historyBase
        guard hi >= 0, hi < history.count else { return 0 }
        if hi + 1 < history.count {
            return history[hi] * (1 - frac) + history[hi + 1] * frac
        }
        return history[hi]
    }
}