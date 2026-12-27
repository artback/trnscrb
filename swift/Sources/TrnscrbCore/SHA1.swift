import Foundation

/// Compact pure-Swift SHA1 (RFC 2104).
///
/// Matches CPython `hashlib.sha1` byte-for-byte. Used by ActionItems for
/// `_item_id` (first 10 hex chars of SHA1 digest), and by the CLI to derive
/// the deterministic Chromium extension id from the pinned manifest key.

public enum SHA1 {
    /// SHA1 hex digest of `data`.
    public static func digest(_ data: Data) -> String {
        var h0: UInt32 = 0x67452301, h1: UInt32 = 0xEFCDAB89, h2: UInt32 = 0x98BADCFE
        var h3: UInt32 = 0x10325476, h4: UInt32 = 0xC3D2E1F0

        let msgLen = data.count
        var padded = [UInt8](data)
        padded.append(0x80)
        while (padded.count % 64) != 56 { padded.append(0x00) }
        // Append length in bits as 64-bit big-endian
        let bitLen = UInt64(msgLen) * 8
        let bytes: [UInt8] = [
            UInt8(bitLen >> 56 & 0xFF), UInt8(bitLen >> 48 & 0xFF),
            UInt8(bitLen >> 40 & 0xFF), UInt8(bitLen >> 32 & 0xFF),
            UInt8(bitLen >> 24 & 0xFF), UInt8(bitLen >> 16 & 0xFF),
            UInt8(bitLen >> 8  & 0xFF), UInt8(bitLen       & 0xFF)]
        padded.append(contentsOf: bytes)

        for i in stride(from: 0, to: padded.count, by: 64) {
            guard i + 64 <= padded.count else { break }
            var w = [UInt32](repeating: 0, count: 80)
            for j in 0..<16 {
                let b = i + j * 4
                w[j] = (UInt32(padded[b]) << 24) | (UInt32(padded[b+1]) << 16) |
                        (UInt32(padded[b+2]) << 8) | UInt32(padded[b+3])
            }
            for j in 16..<80 {
                w[j] = w[j-3] ^ w[j-8] ^ w[j-14] ^ w[j-16]
                w[j] = (w[j] << 1) | (w[j] >> 31)
            }

            var a = h0, b = h1, c = h2, d = h3, e = h4
            for j in 0..<80 {
                var f: UInt32 = 0
                var k: UInt32 = 0
                switch j {
                case 0..<20:  f = (b & c) | ((~b) & d);  k = 0x5A827999
                case 20..<40: f = b ^ c ^ d;               k = 0x6ED9EBA1
                case 40..<60: f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDC
                default:      f = b ^ c ^ d;               k = 0xCA62C1D6
                }
                let temp = ((a << 5) | (a >> 27)) &+ f &+ e &+ k &+ w[j]
                e = d; d = c; c = (b << 30) | (b >> 2); b = a; a = temp
            }
            h0 = (h0 &+ a) & 0xFFFFFFFF
            h1 = (h1 &+ b) & 0xFFFFFFFF
            h2 = (h2 &+ c) & 0xFFFFFFFF
            h3 = (h3 &+ d) & 0xFFFFFFFF
            h4 = (h4 &+ e) & 0xFFFFFFFF
        }

        return String(format: "%08x%08x%08x%08x%08x", h0, h1, h2, h3, h4)
    }

    /// Raw 20-byte SHA1 digest of `data` (unhexed).
    public static func bytes(_ data: Data) -> Data {
        let hex = digest(data)
        var out = Data()
        var idx = hex.startIndex
        while idx < hex.endIndex {
            let next = hex.index(idx, offsetBy: 2)
            if let b = UInt8(hex[idx..<next], radix: 16) { out.append(b) }
            idx = next
        }
        return out
    }

    /// First 10 hex chars of SHA1 digest.
    public static func shortHex(_ data: Data) -> String {
        String(digest(data).prefix(10))
    }
}