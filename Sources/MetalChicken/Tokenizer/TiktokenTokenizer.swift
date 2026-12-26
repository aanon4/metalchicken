import Foundation

/// tiktoken-style byte-level BPE: a rank file (`base64(bytes) rank` per line)
/// where a token's ID is its rank, merged greedily by lowest rank of the
/// concatenated bytes. Used by Kimi K2.x and Moonlight (`tiktoken.model`).
public final class TiktokenTokenizer: Tokenizer, @unchecked Sendable {
    public let bosTokenID: Int?
    public let eosTokenID: Int?
    /// Special token text -> ID (named and reserved).
    public let specialTokens: [String: Int]
    public let numBaseTokens: Int

    private let ranks: [[UInt8]: Int]
    private let tokenBytes: [[UInt8]]
    private let specialByID: [Int: String]
    private let splitter: SpecialTokenSplitter
    private let pattern: NSRegularExpression
    /// Moonshot's encode splits long (non)whitespace runs before encoding;
    /// plain tiktoken (e.g. Qwen) does not.
    private let splitLongRuns: Bool
    private let cache = EncodeCache()

    /// Pre-tokenizer pattern from Moonshot's tokenization_kimi.py /
    /// tokenization_moonshot.py (identical in both).
    public static let kimiPattern = [
        #"[\p{Han}]+"#,
        #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#,
        #"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+[\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"#,
        #"\p{N}{1,3}"#,
        #" ?[^\s\p{L}\p{N}]+[\r\n]*"#,
        #"\s*[\r\n]+"#,
        #"\s+(?!\S)"#,
        #"\s+"#,
    ].joined(separator: "|")

    /// Kimi/Moonshot reserve 256 IDs after the base vocabulary for special tokens.
    public static let kimiReservedSpecialTokens = 256

    /// Loads a tiktoken tokenizer directory: `tiktoken.model` plus
    /// `tokenizer_config.json` (special token names and bos/eos).
    /// - Kimi/Moonshot (`tokenizer_class` TikTokenTokenizer): their pattern,
    ///   256 reserved IDs, long runs split as their encode does.
    /// - Others must give the pattern as `pretokenize_regex` (Qwen4); the IDs
    ///   from the base vocabulary up to `vocab_size` in config.json (or its
    ///   `text_config`) are special, and encoding is plain tiktoken.
    public convenience init(directory: URL) throws {
        let cfgURL = directory.appendingPathComponent("tokenizer_config.json")
        guard let cfg = try JSONObject.parseDictionaries(Data(contentsOf: cfgURL)) as? [String: Any] else {
            throw TokenizerError.badFormat("tokenizer_config.json is not an object")
        }
        let pattern: String, reserved: ReservedRange, splitLongRuns: Bool
        if (cfg["tokenizer_class"] as? String) == "TikTokenTokenizer" {
            (pattern, reserved, splitLongRuns) = (Self.kimiPattern, .count(Self.kimiReservedSpecialTokens), true)
        } else if let p = cfg["pretokenize_regex"] as? String {
            let modelURL = directory.appendingPathComponent("config.json")
            guard let model = try? JSONObject.parseDictionaries(Data(contentsOf: modelURL)) as? [String: Any],
                  let vocab = (model["vocab_size"] ?? (model["text_config"] as? [String: Any])?["vocab_size"]) as? Int
            else { throw TokenizerError.badFormat("tiktoken tokenizer needs vocab_size from config.json") }
            (pattern, reserved, splitLongRuns) = (p, .upTo(vocab), false)
        } else {
            throw TokenizerError.unsupported("tiktoken tokenizer_class \(cfg["tokenizer_class"] ?? "nil") without pretokenize_regex")
        }
        var names: [Int: String] = [:]
        for (k, v) in (cfg["added_tokens_decoder"] as? [String: Any]) ?? [:] {
            guard let id = Int(k), let content = (v as? [String: Any])?["content"] as? String else {
                throw TokenizerError.badFormat("added_tokens_decoder entry \(k)")
            }
            names[id] = content
        }
        func tok(_ v: Any?) -> String? { (v as? String) ?? ((v as? [String: Any])?["content"] as? String) }
        try self.init(modelFile: directory.appendingPathComponent("tiktoken.model"),
                      pattern: pattern, reserved: reserved, specialNames: names,
                      bosToken: tok(cfg["bos_token"]), eosToken: tok(cfg["eos_token"]),
                      splitLongRuns: splitLongRuns)
    }

    /// The special IDs after the base vocabulary: a count, or up to a vocab size.
    public enum ReservedRange: Sendable { case count(Int), upTo(Int) }

    public convenience init(modelFile: URL, pattern: String, reservedSpecialTokens: Int,
                            specialNames: [Int: String], bosToken: String?, eosToken: String?) throws {
        try self.init(modelFile: modelFile, pattern: pattern, reserved: .count(reservedSpecialTokens),
                      specialNames: specialNames, bosToken: bosToken, eosToken: eosToken, splitLongRuns: true)
    }

    /// - Parameters:
    ///   - specialNames: names for IDs in the reserved range; others are
    ///     called `<|reserved_token_N|>`, as in the reference implementation.
    public init(modelFile: URL, pattern: String, reserved: ReservedRange,
                specialNames: [Int: String], bosToken: String?, eosToken: String?, splitLongRuns: Bool) throws {
        let text = try String(contentsOf: modelFile, encoding: .utf8)
        var ranks: [[UInt8]: Int] = [:]
        ranks.reserveCapacity(200_000)
        var maxRank = -1
        for (lineNo, line) in text.split(whereSeparator: \.isNewline).enumerated() {
            let parts = line.split(separator: " ")
            guard parts.count == 2, let bytes = Data(base64Encoded: String(parts[0])),
                  let rank = Int(parts[1])
            else { throw TokenizerError.badFormat("tiktoken.model line \(lineNo + 1)") }
            ranks[Array(bytes)] = rank
            maxRank = max(maxRank, rank)
        }
        // Ranks must be exactly 0..<n so they double as token IDs.
        guard maxRank + 1 == ranks.count else {
            throw TokenizerError.badFormat("tiktoken.model ranks are not dense 0..<\(ranks.count)")
        }
        for b in 0...255 where ranks[[UInt8(b)]] == nil {
            throw TokenizerError.badFormat("tiktoken.model lacks single byte \(b)")
        }
        var tokenBytes = [[UInt8]](repeating: [], count: ranks.count)
        for (bytes, rank) in ranks { tokenBytes[rank] = bytes }

        let base = ranks.count
        let reservedSpecialTokens: Int
        switch reserved {
        case .count(let n): reservedSpecialTokens = n
        case .upTo(let v): reservedSpecialTokens = v - base
        }
        guard reservedSpecialTokens >= 0 else {
            throw TokenizerError.badFormat("vocab size below the \(base) base tokens")
        }
        var special: [String: Int] = [:]
        for id in base..<(base + reservedSpecialTokens) {
            special[specialNames[id] ?? "<|reserved_token_\(id)|>"] = id
        }
        self.ranks = ranks
        self.tokenBytes = tokenBytes
        self.numBaseTokens = base
        self.specialTokens = special
        self.specialByID = Dictionary(special.map { ($1, $0) }, uniquingKeysWith: { a, _ in a })
        self.splitter = try SpecialTokenSplitter(Dictionary(special.map { (ExactString($0), $1) }, uniquingKeysWith: { a, _ in a }))
        self.pattern = try NSRegularExpression(pattern: pattern)
        self.splitLongRuns = splitLongRuns
        self.bosTokenID = bosToken.flatMap { special[$0] }
        self.eosTokenID = eosToken.flatMap { special[$0] }
    }

    public var vocabSize: Int { numBaseTokens + specialTokens.count }

    public func isSpecial(_ id: Int) -> Bool { specialByID[id] != nil }

    public func tokenBytes(_ id: Int) -> [UInt8] {
        if id >= 0, id < tokenBytes.count { return tokenBytes[id] }
        return specialByID[id].map { Array($0.utf8) } ?? []
    }

    public func encode(_ text: String, addBOS: Bool = false, allowSpecial: Bool = true) throws -> [Int] {
        var out: [Int] = []
        if addBOS, let bos = bosTokenID { out.append(bos) }
        // As in Moonshot's encode: chunk at 400k code points, then split runs
        // of more than 25k consecutive whitespace / non-whitespace characters.
        // Each chunk is encoded independently (special tokens included unless
        // allowSpecial is false: then their text is ordinary).
        for chunk in splitLongRuns ? Self.chunks(text, maxChars: 400_000, maxRun: 25_000) : [text] {
            let ordinary = { (part: String) in regexPieces(self.pattern, part) { self.encodePiece($0, into: &out) } }
            if allowSpecial {
                splitter.split(chunk, ordinary: ordinary, special: { out.append($0) })
            } else {
                ordinary(chunk)
            }
        }
        return out
    }

    /// Python `str.isspace` for one code point.
    static func isPythonSpace(_ s: Unicode.Scalar) -> Bool {
        s.properties.isWhitespace || (0x1C...0x1F).contains(s.value)
    }

    static func chunks(_ text: String, maxChars: Int, maxRun: Int) -> [String] {
        let scalars = Array(text.unicodeScalars)
        if scalars.count <= maxRun { return [text] }
        func str(_ r: Range<Int>) -> String {
            var u = String.UnicodeScalarView(); u.append(contentsOf: scalars[r]); return String(u)
        }
        var result: [String] = []
        var chunkStart = 0
        repeat {
            let chunkEnd = min(chunkStart + maxChars, scalars.count)
            var runLen = 0
            var runIsSpace = chunkStart < chunkEnd ? isPythonSpace(scalars[chunkStart]) : false
            var sliceStart = chunkStart
            for i in chunkStart..<chunkEnd {
                let space = isPythonSpace(scalars[i])
                if space != runIsSpace {
                    runLen = 1; runIsSpace = space
                } else {
                    runLen += 1
                    if runLen > maxRun {
                        result.append(str(sliceStart..<i))
                        sliceStart = i; runLen = 1
                    }
                }
            }
            result.append(str(sliceStart..<chunkEnd))
            chunkStart = chunkEnd
        } while chunkStart < scalars.count
        return result
    }

    private func encodePiece(_ piece: String, into out: inout [Int]) {
        if let hit = cache.get(piece) { out.append(contentsOf: hit); return }
        let bytes = Array(piece.utf8)
        let ids: [Int]
        if let whole = ranks[bytes] {
            ids = [whole]
        } else {
            ids = bytePairMerge(bytes).map { ranks[Array(bytes[$0])]! }
        }
        cache.put(piece, ids)
        out.append(contentsOf: ids)
    }

    /// tiktoken's merge rule: repeatedly join the adjacent pair whose
    /// concatenation has the lowest rank, leftmost on ties. Implemented with a
    /// min-heap of (rank, start) and lazy invalidation, so long pieces are
    /// O(n log n) instead of tiktoken's O(n^2) scan; the merge order is the same.
    func bytePairMerge(_ bytes: [UInt8]) -> [Range<Int>] {
        let n = bytes.count
        if n <= 1 { return n == 0 ? [] : [0..<1] }
        // Parts form a linked list keyed by start offset; next[b] is the end of
        // the part starting at b.
        var next = Array(1...n)
        var prev = Array(-1..<(n - 1))
        var alive = [Bool](repeating: true, count: n)
        var heap = MergeHeap()

        func pushPair(_ b: Int) {
            let m = next[b]
            guard m < n else { return }
            let end = next[m]
            if let r = ranks[Array(bytes[b..<end])] { heap.push(.init(rank: r, start: b, end: end)) }
        }
        for b in 0..<(n - 1) { pushPair(b) }

        while let e = heap.pop() {
            let b = e.start
            // Stale if the left part was merged away or either part changed.
            guard alive[b], next[b] < n, next[next[b]] == e.end else { continue }
            let m = next[b]
            alive[m] = false
            next[b] = next[m]
            if next[b] < n { prev[next[b]] = b }
            pushPair(b)
            if prev[b] >= 0 { pushPair(prev[b]) }
        }
        var out: [Range<Int>] = []
        var b = 0
        while b < n { out.append(b..<next[b]); b = next[b] }
        return out
    }

    public func decode(_ ids: [Int], skipSpecialTokens: Bool = false) -> String {
        var bytes: [UInt8] = []
        for id in ids {
            if id >= 0, id < tokenBytes.count {
                bytes += tokenBytes[id]
            } else if let s = specialByID[id], !skipSpecialTokens {
                bytes += Array(s.utf8)
            }
        }
        return String(decoding: bytes, as: UTF8.self)
    }
}

/// Binary min-heap ordered by (rank, start).
struct MergeHeap {
    struct Entry { let rank: Int; let start: Int; let end: Int }
    private var items: [Entry] = []

    private static func less(_ a: Entry, _ b: Entry) -> Bool {
        a.rank != b.rank ? a.rank < b.rank : a.start < b.start
    }

    mutating func push(_ e: Entry) {
        items.append(e)
        var i = items.count - 1
        while i > 0 {
            let p = (i - 1) / 2
            guard Self.less(items[i], items[p]) else { break }
            items.swapAt(i, p); i = p
        }
    }

    mutating func pop() -> Entry? {
        guard let top = items.first else { return nil }
        let last = items.removeLast()
        if !items.isEmpty {
            items[0] = last
            var i = 0
            while true {
                let l = 2 * i + 1, r = l + 1
                var m = i
                if l < items.count, Self.less(items[l], items[m]) { m = l }
                if r < items.count, Self.less(items[r], items[m]) { m = r }
                if m == i { break }
                items.swapAt(i, m); i = m
            }
        }
        return top
    }
}
