import Foundation

/// Drafts copied from the sequence
/// itself: where its last tokens occurred before, what came after them then.
/// Right when a model repeats what it was given (editing code, quoting,
/// JSON), seldom in prose; how long the match is tells which.
struct CopiedDrafts {
    /// Matches are looked for among this many earlier places, the latest
    /// first, and measured up to this length (longer once one goes on).
    static let places = 32, longest = 64
    /// Beside a head's drafts only matches this long count: where shorter
    /// ones are right the head mostly is too (Qwen4, M5 Max: counting all
    /// cost 3 to 7% on chat, new code and JSON).
    static let leastBesideHead = 9

    private(set) var tokens: [Int] = []
    /// The place after the last occurrence of each pair of tokens, and by
    /// place the one before it (0: none).
    private var last: [SIMD2<Int>: Int] = [:]
    private var before: [Int] = [0]
    /// Where the copy goes on, and how many tokens before it match the last ones.
    private(set) var source: Int? = nil
    private(set) var length = 0

    init(_ tokens: [Int] = []) {
        self.tokens.reserveCapacity(tokens.count)
        for t in tokens { add(t) }
    }

    /// The token copied next.
    var next: Int? { source.map { tokens[$0] } }

    mutating func add(_ t: Int) {
        let goesOn = next == t
        tokens.append(t)
        let n = tokens.count
        before.append(0)
        guard n >= 2 else { return }
        let pair = SIMD2(tokens[n - 2], t)
        var c = last.updateValue(n, forKey: pair) ?? 0
        before[n] = c
        // A match this long is kept while it goes on.
        if goesOn && length >= 8 {
            source! += 1
            length += 1
            return
        }
        source = nil
        length = 0
        var looked = 0
        while c > 0 && looked < Self.places {
            var l = 2
            while l < Self.longest, c > l, tokens[c - l - 1] == tokens[n - l - 1] { l += 1 }
            if l > length { (source, length) = (c, l) }
            c = before[c]
            looked += 1
        }
    }

    /// Up to `most` tokens to come.
    func drafts(_ most: Int) -> [Int] {
        guard let source, most > 0 else { return [] }
        return Array(tokens[source..<min(source + most, tokens.count)])
    }
}

/// The chance that a copied draft is right, by the length of the match, from
/// how recent ones did over all requests, checked or not. The next draft
/// after a right one has a match one longer.
struct CopyConfidence {
    static let edges = [3, 4, 6, 9, 13, 20, 40]
    /// Replayed answers of five models (2026-12-29, 13,900 tokens with a match).
    private static let first = [0.40, 0.58, 0.61, 0.72, 0.82, 0.87, 0.94, 0.99]
    // Two declarations: in one, the compiler (Swift 6.4.4) gives the second
    // property the first one's closure.
    private var right = first.map { 4 * $0 }
    private var seen = [Double](repeating: 4, count: first.count)

    private static func bin(_ length: Int) -> Int { edges.firstIndex { length < $0 } ?? edges.count }

    func chance(_ length: Int) -> Double {
        let b = Self.bin(length)
        return min(0.99, max(0.01, right[b] / seen[b]))
    }

    mutating func add(_ length: Int, right ok: Bool) {
        let b = Self.bin(length)
        right[b] += ok ? 1 : 0
        seen[b] += 1
        if seen[b] >= 200 { right[b] /= 2; seen[b] /= 2 }     // recent ones count more
    }
}
