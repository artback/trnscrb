import Foundation

/// Faithful port of the CPython 3.11 `difflib` surface that trnscrb uses:
/// `SequenceMatcher` (with the autojunk "popular element" heuristic),
/// `get_opcodes`, `ratio` / `quick_ratio` / `real_quick_ratio`, and
/// `get_close_matches` (including `heapq.nlargest` tie-break semantics).
///
/// Deliberate scope: `isjunk` is always `None` (every call site in trnscrb
/// passes `None`), so the junk-element extension loops of
/// `find_longest_match` are omitted as dead code. Popular-element pruning
/// (autojunk) is fully implemented because it changes results, not just speed.
///
/// Element equality: Python compares elements by code point; Swift `String`
/// compares by Unicode canonical equivalence. Identical for NFC text, which
/// is what ASR output is. Pinned by the difflib fixtures.
public enum Difflib {
    /// `(i, j, k)` such that `a[i:i+k] == b[j:j+k]`.
    public struct Match: Equatable, Sendable {
        public let a: Int
        public let b: Int
        public let size: Int
        public init(a: Int, b: Int, size: Int) {
            self.a = a
            self.b = b
            self.size = size
        }
    }

    /// `(tag, i1, i2, j1, j2)` — one opcode of the edit script a → b.
    public struct Opcode: Equatable, Sendable {
        public enum Tag: String, Equatable, Sendable {
            case equal
            case replace
            case delete
            case insert
        }
        public let tag: Tag
        public let i1: Int
        public let i2: Int
        public let j1: Int
        public let j2: Int
        public init(tag: Tag, i1: Int, i2: Int, j1: Int, j2: Int) {
            self.tag = tag
            self.i1 = i1
            self.i2 = i2
            self.j1 = j1
            self.j2 = j2
        }
    }

    /// `SequenceMatcher` — mirrors `difflib.SequenceMatcher(isjunk=None, autojunk:)`.
    ///
    /// Cache behaviour matches CPython: `setSeq1` invalidates the matching
    /// blocks and opcodes; `setSeq2` additionally rebuilds `b2j` and clears
    /// the `quickRatio` element-count cache.
    public final class SequenceMatcher<Element: Hashable> {
        private var a: [Element]
        private var b: [Element]
        private let autojunk: Bool
        private var b2j: [Element: [Int]] = [:]
        private var matchingBlocks: [Match]?
        private var opcodes: [Opcode]?
        private var fullbcount: [Element: Int]?

        public init(a: [Element], b: [Element], autojunk: Bool = true) {
            self.a = a
            self.b = b
            self.autojunk = autojunk
            self.chainB()
        }

        public func setSeq1(_ seq: [Element]) {
            a = seq
            matchingBlocks = nil
            opcodes = nil
        }

        public func setSeq2(_ seq: [Element]) {
            b = seq
            matchingBlocks = nil
            opcodes = nil
            fullbcount = nil
            chainB()
        }

        /// `b2j[elt]` = indices of `elt` in `b`, in order. With autojunk and
        /// `count(b) >= 200`, elements occurring more than `count(b) / 100 + 1`
        /// times are "popular" and excluded — the same threshold as CPython.
        private func chainB() {
            var m: [Element: [Int]] = [:]
            for (i, elt) in b.enumerated() {
                m[elt, default: []].append(i)
            }
            if autojunk, b.count >= 200 {
                let ntest = b.count / 100 + 1
                for (elt, idxs) in m where idxs.count > ntest {
                    m[elt] = nil
                }
            }
            b2j = m
        }

        /// Longest matching block in `a[alo..<ahi]` and `b[blo..<bhi]`.
        /// Returns `(alo, blo, 0)` when nothing matches — CPython semantics.
        public func findLongestMatch(alo: Int, ahi: Int, blo: Int, bhi: Int) -> Match {
            var besti = alo
            var bestj = blo
            var bestsize = 0
            var j2len: [Int: Int] = [:]
            for i in alo..<ahi {
                var newj2len: [Int: Int] = [:]
                if let js = b2j[a[i]] {
                    for j in js {
                        if j < blo { continue }
                        if j >= bhi { break }
                        let k = (j2len[j - 1] ?? 0) + 1
                        newj2len[j] = k
                        if k > bestsize {
                            besti = i - k + 1
                            bestj = j - k + 1
                            bestsize = k
                        }
                    }
                }
                j2len = newj2len
            }
            // Extend the best block by equal elements on each end. This
            // deliberately reaches across popular elements (they are absent
            // from b2j, so the DP above could not start or grow a block with
            // them, but identical popular runs adjacent to a real match are
            // absorbed — exactly as in CPython).
            while besti > alo && bestj > blo && a[besti - 1] == b[bestj - 1] {
                besti -= 1
                bestj -= 1
                bestsize += 1
            }
            while besti + bestsize < ahi && bestj + bestsize < bhi && a[besti + bestsize] == b[bestj + bestsize] {
                bestsize += 1
            }
            return Match(a: besti, b: bestj, size: bestsize)
        }

        /// Ascending, non-overlapping matching blocks; adjacent equal blocks
        /// are merged, and the list always ends with the sentinel
        /// `(len(a), len(b), 0)` — the only zero-size block.
        public func getMatchingBlocks() -> [Match] {
            if let cached = matchingBlocks {
                return cached
            }
            let la = a.count
            let lb = b.count
            var queue: [(Int, Int, Int, Int)] = [(0, la, 0, lb)]
            var found: [Match] = []
            while !queue.isEmpty {
                let (alo, ahi, blo, bhi) = queue.removeLast()
                let m = findLongestMatch(alo: alo, ahi: ahi, blo: blo, bhi: bhi)
                if m.size > 0 {
                    found.append(m)
                    if alo < m.a && blo < m.b {
                        queue.append((alo, m.a, blo, m.b))
                    }
                    if m.a + m.size < ahi && m.b + m.size < bhi {
                        queue.append((m.a + m.size, ahi, m.b + m.size, bhi))
                    }
                }
            }
            found.sort {
                if $0.a != $1.a { return $0.a < $1.a }
                if $0.b != $1.b { return $0.b < $1.b }
                return $0.size < $1.size
            }
            var merged: [Match] = []
            var i1 = 0
            var j1 = 0
            var k1 = 0
            for m in found {
                if i1 + k1 == m.a && j1 + k1 == m.b {
                    k1 += m.size
                } else {
                    if k1 > 0 {
                        merged.append(Match(a: i1, b: j1, size: k1))
                    }
                    i1 = m.a
                    j1 = m.b
                    k1 = m.size
                }
            }
            if k1 > 0 {
                merged.append(Match(a: i1, b: j1, size: k1))
            }
            merged.append(Match(a: la, b: lb, size: 0))
            matchingBlocks = merged
            return merged
        }

        /// The edit script: a contiguous run of `(tag, i1, i2, j1, j2)`
        /// covering all of `a` and `b`. `replace` when both sides advance,
        /// `delete` when only `a` does, `insert` when only `b` does.
        public func getOpcodes() -> [Opcode] {
            if let cached = opcodes {
                return cached
            }
            var i = 0
            var j = 0
            var answer: [Opcode] = []
            for m in getMatchingBlocks() {
                let ai = m.a
                let bj = m.b
                let size = m.size
                var tag: Opcode.Tag?
                if i < ai && j < bj {
                    tag = .replace
                } else if i < ai {
                    tag = .delete
                } else if j < bj {
                    tag = .insert
                }
                if let tag {
                    answer.append(Opcode(tag: tag, i1: i, i2: ai, j1: j, j2: bj))
                }
                i = ai + size
                j = bj + size
                if size > 0 {
                    answer.append(Opcode(tag: .equal, i1: ai, i2: i, j1: bj, j2: j))
                }
            }
            opcodes = answer
            return answer
        }

        /// `2 * M / (len(a) + len(b))`, where `M` is the total matched size;
        /// `1.0` when both sequences are empty.
        public func ratio() -> Double {
            let matches = getMatchingBlocks().reduce(0.0) { $0 + Double($1.size) }
            return Self.calculateRatio(matches: matches, length: Double(a.count + b.count))
        }

        /// Upper bound on `ratio()`: each element of `a` consumes at most one
        /// occurrence of the same element in `b` (multiset overlap), the same
        /// "available count" walk as CPython's `quick_ratio`.
        public func quickRatio() -> Double {
            if fullbcount == nil {
                var counts: [Element: Int] = [:]
                for elt in b {
                    counts[elt, default: 0] += 1
                }
                fullbcount = counts
            }
            let full = fullbcount!
            var avail: [Element: Int] = [:]
            var matches = 0
            for elt in a {
                let numb: Int
                if let v = avail[elt] {
                    numb = v
                } else {
                    numb = full[elt] ?? 0
                }
                avail[elt] = numb - 1
                if numb > 0 {
                    matches += 1
                }
            }
            return Self.calculateRatio(matches: Double(matches), length: Double(a.count + b.count))
        }

        /// Cheapest upper bound: `2 * min(len(a), len(b)) / (len(a) + len(b))`.
        public func realQuickRatio() -> Double {
            let la = a.count
            let lb = b.count
            return Self.calculateRatio(matches: Double(min(la, lb)), length: Double(la + lb))
        }

        static func calculateRatio(matches: Double, length: Double) -> Double {
            length > 0 ? 2.0 * matches / length : 1.0
        }
    }

    /// Mirror of `heapq.nlargest(n, elements)` with no key:
    /// - `n <= 0` → `[]`
    /// - `n == 1` → the single maximum (Python `max`: the first maximal
    ///   element in iteration order)
    /// - `n >= count` → all elements, descending, input order on ties
    ///   (Python `sorted(..., reverse=True)` is stable)
    /// - otherwise the CPython min-heap walk: the first `n` elements seed a
    ///   min-heap keyed by `(element, order)`; a later element replaces the
    ///   heap minimum only when strictly greater by element; the result is
    ///   sorted descending with input order breaking element ties.
    public static func nlargest<Element: Comparable>(_ n: Int, _ elements: [Element]) -> [Element] {
        nlargest(n, elements, lessThan: { l, r in l < r })
    }

    private static func nlargest<Element>(
        _ n: Int,
        _ elements: [Element],
        lessThan: (Element, Element) -> Bool
    ) -> [Element] {
        func isGreater(_ a: Element, _ b: Element) -> Bool { lessThan(b, a) }
        if n <= 0 {
            return []
        }
        if n == 1 {
            var best: Element?
            for e in elements where best == nil || isGreater(e, best!) {
                best = e
            }
            return best.map { [$0] } ?? []
        }
        if n >= elements.count {
            return elements
                .enumerated()
                .sorted { a, b in
                    if !lessThan(a.element, b.element) && !lessThan(b.element, a.element) {
                        return a.offset < b.offset
                    }
                    return isGreater(a.element, b.element)
                }
                .map(\.element)
        }
        var heap: [(element: Element, order: Int)] = []
        var order = 0
        for (idx, e) in elements.enumerated() {
            if idx == n { break }
            heap.append((e, order))
            order -= 1
        }
        heapifyMin(&heap, lessThan)
        for e in elements.dropFirst(n) {
            if lessThan(heap[0].element, e) {
                heapreplaceMin(&heap, (e, order), lessThan)
                order -= 1
            }
        }
        return heap
            .sorted { a, b in
                if !lessThan(a.element, b.element) && !lessThan(b.element, a.element) {
                    return a.order > b.order
                }
                return isGreater(a.element, b.element)
            }
            .map(\.element)
    }

    /// A candidate kept by `getCloseMatches`, ranked as Python ranks
/// `(ratio, possibility)` tuples.
    struct RankedCandidate<Item: Sendable>: Sendable {
        let index: Int
        let score: Double
        let seq: [Item]
        init(index: Int, score: Double, seq: [Item]) {
            self.index = index
            self.score = score
            self.seq = seq
        }
    }

    /// Python list/string comparison: element-wise, shorter sequence first
    /// when one is a prefix of the other.
    static func sequenceLess<Item: Comparable & Sendable>(_ a: [Item], _ b: [Item]) -> Bool {
        let limit = min(a.count, b.count)
        for i in 0..<limit {
            if a[i] != b[i] {
                return a[i] < b[i]
            }
        }
        return a.count < b.count
    }

    private static func lessMin<Element>(
        _ x: (element: Element, order: Int),
        _ y: (element: Element, order: Int),
        _ lessThan: (Element, Element) -> Bool
    ) -> Bool {
        if lessThan(x.element, y.element) {
            return true
        }
        if !lessThan(y.element, x.element) {
            return x.order < y.order
        }
        return false
    }

    private static func siftDownMin<Element>(
        _ heap: inout [(element: Element, order: Int)],
        root: Int,
        _ lessThan: (Element, Element) -> Bool
    ) {
        var i = root
        let n = heap.count
        while true {
            let l = 2 * i + 1
            let r = 2 * i + 2
            var smallest = i
            if l < n && lessMin(heap[l], heap[smallest], lessThan) {
                smallest = l
            }
            if r < n && lessMin(heap[r], heap[smallest], lessThan) {
                smallest = r
            }
            if smallest == i {
                return
            }
            heap.swapAt(i, smallest)
            i = smallest
        }
    }

    private static func heapifyMin<Element>(
        _ heap: inout [(element: Element, order: Int)],
        _ lessThan: (Element, Element) -> Bool
    ) {
        guard heap.count > 1 else { return }
        for i in stride(from: heap.count / 2 - 1, through: 0, by: -1) {
            siftDownMin(&heap, root: i, lessThan)
        }
    }

    private static func heapreplaceMin<Element>(
        _ heap: inout [(element: Element, order: Int)],
        _ item: (element: Element, order: Int),
        _ lessThan: (Element, Element) -> Bool
    ) {
        heap[0] = item
        siftDownMin(&heap, root: 0, lessThan)
    }

    /// Mirror of `difflib.get_close_matches(word, possibilities, n, cutoff)`:
    /// the best (no more than `n`) candidates by `ratio()`, kept only when
    /// `ratio() >= cutoff`, using the CPython early-out cascade
    /// (`realQuickRatio` → `quickRatio` → `ratio`) and `nlargest` ordering.
    /// Elements must be comparable so `Scored` can break ties the way Python
    /// tuple comparison does.
    /// Returns the matched possibilities themselves (Python returns the
    /// kept items, not their scores).
    public static func getCloseMatches<Item: Hashable & Comparable & Sendable>(
        _ word: [Item],
        _ possibilities: [[Item]],
        n: Int = 3,
        cutoff: Double = 0.6
    ) -> [[Item]] {
        precondition(n > 0, "n must be > 0")
        precondition((0.0...1).contains(cutoff), "cutoff must be in [0.0, 1.0]")
        let matcher = SequenceMatcher(a: [], b: word, autojunk: true)
        var scored: [RankedCandidate<Item>] = []
        for (idx, candidate) in possibilities.enumerated() {
            matcher.setSeq1(candidate)
            if matcher.realQuickRatio() >= cutoff
                && matcher.quickRatio() >= cutoff
                && matcher.ratio() >= cutoff {
                scored.append(RankedCandidate(index: idx, score: matcher.ratio(), seq: candidate))
            }
        }
        // Python orders the kept candidates as `(ratio, possibility)`
        // tuples: score first, the possibility sequence itself as the
        // tie-breaker (element-wise, like list comparison).
        let less: (RankedCandidate<Item>, RankedCandidate<Item>) -> Bool = { a, b in
            if a.score != b.score {
                return a.score < b.score
            }
            return self.sequenceLess(a.seq, b.seq)
        }
        return nlargest(n, scored, lessThan: less).map { possibilities[$0.index] }
    }

    /// Character-level `get_close_matches` for `String` input — elements are
    /// Unicode scalars, exactly the code points Python iterates over.
    public static func closeMatches(
        _ word: String,
        _ possibilities: [String],
        n: Int = 3,
        cutoff: Double = 0.6
    ) -> [String] {
        let w = Array(word.unicodeScalars)
        let p = possibilities.map { Array($0.unicodeScalars) }
        return getCloseMatches(w, p, n: n, cutoff: cutoff)
            .map { String($0.map { Character($0) }) }
    }
}