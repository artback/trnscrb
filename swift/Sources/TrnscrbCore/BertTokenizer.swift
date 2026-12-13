import Foundation

/// BERT WordPiece tokenizer, matching HuggingFace ``BertTokenizer`` for the
/// uncased model family (all-MiniLM-L6-v2 and friends).
///
/// The semantic-search index compares query embeddings against passage
/// embeddings produced by the same sentence-transformer, so the token IDs
/// have to match what that model was trained on exactly. A byte-level or
/// whitespace-only approximation silently produces meaningless vectors.
///
/// The pipeline mirrors HF's ``BasicTokenizer`` + ``WordpieceTokenizer``:
/// clean control characters, lowercase, strip accents, split CJK, split on
/// punctuation, then greedy longest-match against ``vocab.txt`` with a
/// ``##`` continuation prefix.
public struct BertWordPieceTokenizer: Sendable {
    public static let padId: Int64 = 0
    public static let unkId: Int64 = 100
    public static let clsId: Int64 = 101
    public static let sepId: Int64 = 102

    /// Longest sequence the encoder accepts (MiniLM's ``max_seq_length``).
    public static let maxLength = 256

    /// HF's ``max_input_chars_per_word``; longer runs collapse to ``[UNK]``.
    private static let maxCharsPerWord = 100

    private let vocab: [String: Int64]

    public init?(vocabFileURL: URL) {
        guard let text = try? String(contentsOf: vocabFileURL, encoding: .utf8) else {
            return nil
        }
        self.init(vocabTokens: text.split(separator: "\n", omittingEmptySubsequences: false)
            .map { $0.hasSuffix("\r") ? String($0.dropLast()) : String($0) })
    }

    public init(vocabTokens: [String]) {
        var map = [String: Int64]()
        map.reserveCapacity(vocabTokens.count)
        for (i, token) in vocabTokens.enumerated() {
            map[token] = Int64(i)
        }
        self.vocab = map
    }

    /// Tokenize `text` into a fixed-length padded id/mask pair.
    public func encode(_ text: String) -> (ids: [Int64], mask: [Int32]) {
        var pieces: [Int64] = [Self.clsId]
        for word in Self.basicTokenize(text) {
            pieces.append(contentsOf: wordPiece(word))
        }
        pieces.append(Self.sepId)

        let real = min(pieces.count, Self.maxLength)
        var ids = [Int64](repeating: Self.padId, count: Self.maxLength)
        var mask = [Int32](repeating: 0, count: Self.maxLength)
        for i in 0..<real {
            ids[i] = pieces[i]
            mask[i] = 1
        }
        return (ids, mask)
    }

    // MARK: - WordPiece

    private func wordPiece(_ word: String) -> [Int64] {
        let scalars = Array(word.unicodeScalars)
        if scalars.count > Self.maxCharsPerWord {
            return [Self.unkId]
        }
        var ids: [Int64] = []
        var start = 0
        while start < scalars.count {
            var end = scalars.count
            var found: Int64? = nil
            while start < end {
                var piece = String(String.UnicodeScalarView(scalars[start..<end]))
                if start > 0 { piece = "##" + piece }
                if let id = vocab[piece] {
                    found = id
                    break
                }
                end -= 1
            }
            guard let id = found else { return [Self.unkId] }
            ids.append(id)
            start = end
        }
        return ids
    }

    // MARK: - BasicTokenizer

    static func basicTokenize(_ text: String) -> [String] {
        var cleaned = String.UnicodeScalarView()
        cleaned.reserveCapacity(text.unicodeScalars.count)
        for scalar in text.unicodeScalars {
            let v = scalar.value
            let isControl = (v < 0x20 && v != 0x09 && v != 0x0A && v != 0x0D)
                || (v >= 0x7F && v <= 0x9F)
            if v == 0 || v == 0xFFFD || isControl {
                cleaned.append(" ")
            } else {
                cleaned.append(scalar)
            }
        }

        let lowered = stripAccents(String(cleaned).lowercased())
        let spaced = splitOnChineseChars(lowered)

        var output: [String] = []
        for token in spaced.split(whereSeparator: { $0.isWhitespace }) {
            // Punctuation splits a token into several; separators drop out.
            var current = String.UnicodeScalarView()
            for scalar in token.unicodeScalars {
                if isPunctuation(scalar) || isChinese(scalar) {
                    if !current.isEmpty {
                        output.append(String(current))
                        current = String.UnicodeScalarView()
                    }
                    output.append(String(scalar))
                } else {
                    current.append(scalar)
                }
            }
            if !current.isEmpty {
                output.append(String(current))
            }
        }
        return output
    }

    /// NFD-decompose and drop combining marks (HF ``_run_strip_accents``).
    private static func stripAccents(_ text: String) -> String {
        let decomposed = text.decomposedStringWithCanonicalMapping
        var out = String.UnicodeScalarView()
        for scalar in decomposed.unicodeScalars
        where scalar.properties.generalCategory != .nonspacingMark {
            out.append(scalar)
        }
        return String(out)
    }

    private static func splitOnChineseChars(_ text: String) -> String {
        var out = String.UnicodeScalarView()
        for scalar in text.unicodeScalars {
            if isChinese(scalar) {
                out.append(" ")
                out.append(scalar)
                out.append(" ")
            } else {
                out.append(scalar)
            }
        }
        return String(out)
    }

    private static func isChinese(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        return (v >= 0x4E00 && v <= 0x9FFF)
            || (v >= 0x3400 && v <= 0x4DBF)
            || (v >= 0x20000 && v <= 0x2A6DF)
            || (v >= 0x2A700 && v <= 0x2B73F)
            || (v >= 0x2B740 && v <= 0x2B81F)
            || (v >= 0x2B820 && v <= 0x2CEAF)
            || (v >= 0xF900 && v <= 0xFAFF)
            || (v >= 0x2F800 && v <= 0x2FA1F)
    }

    private static func isPunctuation(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        if (v >= 0x21 && v <= 0x2F)
            || (v >= 0x3A && v <= 0x40)
            || (v >= 0x5B && v <= 0x60)
            || (v >= 0x7B && v <= 0x7E) {
            return true
        }
        switch scalar.properties.generalCategory {
        case .connectorPunctuation, .dashPunctuation, .openPunctuation,
             .closePunctuation, .initialPunctuation, .finalPunctuation,
             .otherPunctuation:
            return true
        default:
            return false
        }
    }
}
