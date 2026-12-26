import Foundation

public enum TokenizerError: Error, CustomStringConvertible, Equatable {
    case badFormat(String)
    case unsupported(String)
    case unknownSymbol(String)

    public var description: String {
        switch self {
        case .badFormat(let m): "tokenizer.json: \(m)"
        case .unsupported(let m): "tokenizer.json: unsupported \(m)"
        case .unknownSymbol(let s): "tokenizer: no vocab entry for symbol '\(s)'"
        }
    }
}

/// Byte-level BPE tokenizer (GPT-2 family), loaded from a Hugging Face
/// `tokenizer.json`. Encoding: split out added/special tokens, pre-tokenize
/// with a regex, map bytes to the byte-level alphabet, then apply merges by rank.
public final class BPETokenizer: Tokenizer, @unchecked Sendable {
    public struct AddedToken: Sendable, Equatable {
        public let id: Int
        public let content: String
        public let special: Bool
    }

    public let vocab: [String: Int]
    public let idToToken: [Int: String]
    public let addedTokens: [AddedToken]
    public let bosTokenID: Int?
    public let eosTokenID: Int?

    /// (left id << 32 | right id) -> merge rank and the merged token's id.
    private let merges: [Int: (rank: Int, id: Int)]
    /// Vocab id of each single byte-level symbol, nil if absent.
    private let byteIDs: [Int?]
    private let preTokenizer: NSRegularExpression
    private let ignoreMerges: Bool
    /// The NFC normalizer (Qwen2 / Qwen3): applied to text outside added tokens.
    private let nfc: Bool
    private let addedSplitter: SpecialTokenSplitter
    private let addedIDs: [Int: AddedToken]
    private let cache = EncodeCache()


    /// GPT-2 pre-tokenizer pattern (used by ByteLevel with use_regex = true).
    public static let gpt2Pattern =
        #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#

    public convenience init(contentsOf url: URL, bosToken: String? = nil, eosToken: String? = nil) throws {
        var bos = bosToken, eos = eosToken
        // Pick up bos/eos from a sibling tokenizer_config.json when not given.
        let cfgURL = url.deletingLastPathComponent().appendingPathComponent("tokenizer_config.json")
        if (bos == nil || eos == nil),
           let data = try? Data(contentsOf: cfgURL),
           let cfg = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            func tok(_ v: Any?) -> String? { (v as? String) ?? ((v as? [String: Any])?["content"] as? String) }
            bos = bos ?? tok(cfg["bos_token"])
            eos = eos ?? tok(cfg["eos_token"])
        }
        try self.init(json: Data(contentsOf: url), bosToken: bos, eosToken: eos)
    }

    public init(json data: Data, bosToken: String? = nil, eosToken: String? = nil) throws {
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any]
        else { throw TokenizerError.badFormat("no model section") }
        guard (model["type"] as? String) == "BPE" else {
            throw TokenizerError.unsupported("model type \(model["type"] ?? "nil")")
        }
        if let norm = root["normalizer"], !(norm is NSNull) {
            guard let n = norm as? [String: Any], (n["type"] as? String) == "NFC" else {
                throw TokenizerError.unsupported("normalizer")
            }
            nfc = true
        } else {
            nfc = false
        }
        if (model["byte_fallback"] as? Bool) == true {
            throw TokenizerError.unsupported("byte_fallback")
        }
        guard let vocabAny = model["vocab"] as? [String: Any] else {
            throw TokenizerError.badFormat("model.vocab missing")
        }
        var vocab: [String: Int] = [:]
        for (k, v) in vocabAny {
            guard let id = (v as? NSNumber)?.intValue else { throw TokenizerError.badFormat("vocab id for \(k)") }
            vocab[k] = id
        }

        // Merges come as [["a","b"], ...] (new format) or ["a b", ...] (old).
        // Like the reference, every merge's parts and result must be in vocab.
        var merges: [Int: (rank: Int, id: Int)] = [:]
        for (i, m) in ((model["merges"] as? [Any]) ?? []).enumerated() {
            let a: String, b: String
            if let arr = m as? [String], arr.count == 2 {
                (a, b) = (arr[0], arr[1])
            } else if let s = m as? String, let sp = s.firstIndex(of: " ") {
                (a, b) = (String(s[..<sp]), String(s[s.index(after: sp)...]))
            } else {
                throw TokenizerError.badFormat("merge #\(i)")
            }
            guard let ia = vocab[a], let ib = vocab[b], let merged = vocab[a + b] else {
                throw TokenizerError.badFormat("merge #\(i) (\(a) \(b)) refers to a token not in vocab")
            }
            let key = Self.pairKey(ia, ib)
            if merges[key] == nil { merges[key] = (i, merged) }
        }

        self.preTokenizer = try Self.preTokenizerRegex(root["pre_tokenizer"])

        var added: [AddedToken] = []
        for a in (root["added_tokens"] as? [[String: Any]]) ?? [] {
            guard let id = (a["id"] as? NSNumber)?.intValue, let content = a["content"] as? String else {
                throw TokenizerError.badFormat("added_tokens entry")
            }
            added.append(AddedToken(id: id, content: content, special: (a["special"] as? Bool) ?? false))
        }
        var idToToken: [Int: String] = [:]
        for (k, v) in vocab { idToToken[v] = k }
        for a in added { idToToken[a.id] = a.content }

        self.vocab = vocab
        self.idToToken = idToToken
        self.merges = merges
        self.byteIDs = ByteLevel.byteToChar.map { vocab[String($0)] }
        self.ignoreMerges = (model["ignore_merges"] as? Bool) ?? false
        self.addedTokens = added
        let byContent = Dictionary(added.map { ($0.content, $0) }, uniquingKeysWith: { a, _ in a })
        self.addedIDs = Dictionary(added.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        self.addedSplitter = try SpecialTokenSplitter(byContent.mapValues(\.id))
        self.bosTokenID = bosToken.flatMap { byContent[$0]?.id ?? vocab[$0] }
        self.eosTokenID = eosToken.flatMap { byContent[$0]?.id ?? vocab[$0] }
    }

    /// Builds the pre-tokenizer regex for the supported shapes:
    /// ByteLevel(use_regex: true), or Sequence[Split(Regex, Isolated), ByteLevel(use_regex: false)].
    static func preTokenizerRegex(_ any: Any?) throws -> NSRegularExpression {
        guard let pt = any as? [String: Any], let type = pt["type"] as? String else {
            throw TokenizerError.unsupported("missing pre_tokenizer")
        }
        func checkByteLevel(_ d: [String: Any]) throws {
            if (d["add_prefix_space"] as? Bool) == true {
                throw TokenizerError.unsupported("ByteLevel add_prefix_space = true")
            }
        }
        switch type {
        case "ByteLevel":
            try checkByteLevel(pt)
            guard (pt["use_regex"] as? Bool) ?? true else {
                throw TokenizerError.unsupported("ByteLevel without regex and without Split")
            }
            return try NSRegularExpression(pattern: gpt2Pattern)
        case "Sequence":
            let steps = (pt["pretokenizers"] as? [[String: Any]]) ?? []
            var pattern: String? = nil
            for step in steps {
                switch step["type"] as? String {
                case "Split":
                    guard pattern == nil,
                          let p = (step["pattern"] as? [String: Any])?["Regex"] as? String,
                          (step["behavior"] as? String) == "Isolated",
                          (step["invert"] as? Bool) != true
                    else { throw TokenizerError.unsupported("Split pre-tokenizer variant") }
                    pattern = p
                case "ByteLevel":
                    try checkByteLevel(step)
                    if (step["use_regex"] as? Bool) == true {
                        throw TokenizerError.unsupported("Split followed by regex ByteLevel")
                    }
                default:
                    throw TokenizerError.unsupported("pre-tokenizer step \(step["type"] ?? "nil")")
                }
            }
            guard let pattern else { throw TokenizerError.unsupported("Sequence without Split") }
            return try NSRegularExpression(pattern: pattern)
        default:
            throw TokenizerError.unsupported("pre_tokenizer \(type)")
        }
    }

    public var vocabSize: Int { (idToToken.keys.max() ?? -1) + 1 }

    // MARK: Encoding

    public func isSpecial(_ id: Int) -> Bool { addedIDs[id]?.special ?? false }

    public func tokenBytes(_ id: Int) -> [UInt8] {
        if let a = addedIDs[id] { return Array(a.content.utf8) }
        guard let tok = idToToken[id] else { return [] }
        return tok.compactMap { ByteLevel.charToByte[$0] }
    }

    /// Encodes text. Added/special tokens that appear literally in the text are
    /// emitted as their IDs unless `allowSpecial` is false. Does not prepend
    /// BOS; use `addBOS` for that.
    public func encode(_ text: String, addBOS: Bool = false, allowSpecial: Bool = true) throws -> [Int] {
        var out: [Int] = []
        if addBOS, let bos = bosTokenID { out.append(bos) }
        let ordinary = { (part: String) throws in
            let text = self.nfc ? part.precomposedStringWithCanonicalMapping : part
            try regexPieces(self.preTokenizer, text) { try self.encodeWord($0, into: &out) }
        }
        if allowSpecial {
            try addedSplitter.split(text, ordinary: ordinary, special: { out.append($0) })
        } else {
            try ordinary(text)
        }
        return out
    }

    private func encodeWord(_ word: String, into out: inout [Int]) throws {
        if let hit = cache.get(word) { out.append(contentsOf: hit); return }
        let bytes = Array(word.utf8)
        let ids: [Int]
        if ignoreMerges, let id = vocab[String(bytes.map { ByteLevel.byteToChar[Int($0)] })] {
            ids = [id]
        } else {
            ids = try bpe(bytes.map { b in
                guard let id = byteIDs[Int(b)] else {
                    throw TokenizerError.unknownSymbol(String(ByteLevel.byteToChar[Int(b)]))
                }
                return id
            })
        }
        cache.put(word, ids)
        out.append(contentsOf: ids)
    }

    static func pairKey(_ a: Int, _ b: Int) -> Int { (a << 32) | b }

    /// Applies merges to a sequence of symbol ids: repeatedly merge the
    /// adjacent pair with the lowest merge rank, leftmost on ties (the order
    /// Hugging Face tokenizers uses). Min-heap with lazy invalidation:
    /// O(n log n) in the word length.
    func bpe(_ initial: [Int]) -> [Int] {
        let n = initial.count
        if n <= 1 { return initial }
        // Parts form a linked list keyed by start position.
        var sym = initial
        var next = Array(1...n)
        var prev = Array(-1..<(n - 1))
        var alive = [Bool](repeating: true, count: n)
        var heap = MergeHeap()

        func pushPair(_ p: Int) {
            let m = next[p]
            guard m < n, let merge = merges[Self.pairKey(sym[p], sym[m])] else { return }
            heap.push(.init(rank: merge.rank, start: p, end: next[m]))
        }
        for p in 0..<(n - 1) { pushPair(p) }

        while let e = heap.pop() {
            let p = e.start
            // Stale if the left part was absorbed or either part has changed
            // since this entry was pushed (parts only grow, so the span pins it).
            guard alive[p], next[p] < n, next[next[p]] == e.end else { continue }
            let m = next[p]
            sym[p] = merges[Self.pairKey(sym[p], sym[m])]!.id
            alive[m] = false
            next[p] = next[m]
            if next[p] < n { prev[next[p]] = p }
            pushPair(p)
            if prev[p] >= 0 { pushPair(prev[p]) }
        }
        var out: [Int] = []
        var p = 0
        while p < n { out.append(sym[p]); p = next[p] }
        return out
    }

    // MARK: Decoding

    public func decode(_ ids: [Int], skipSpecialTokens: Bool = false) -> String {
        var bytes: [UInt8] = []
        var text = ""
        func flush() {
            text += String(decoding: bytes, as: UTF8.self)
            bytes.removeAll(keepingCapacity: true)
        }
        for id in ids {
            if let a = addedIDs[id] {
                if skipSpecialTokens && a.special { continue }
                flush(); text += a.content
                continue
            }
            guard let tok = idToToken[id] else { continue }
            for ch in tok {
                if let b = ByteLevel.charToByte[ch] { bytes.append(b) }
            }
        }
        flush()
        return text
    }
}

/// GPT-2's reversible byte <-> printable-character mapping.
enum ByteLevel {
    static let byteToChar: [Character] = {
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b); cs.append(256 + n); n += 1
        }
        var table = [Character](repeating: " ", count: 256)
        for (b, c) in zip(bs, cs) { table[b] = Character(Unicode.Scalar(UInt32(c))!) }
        return table
    }()

    static let charToByte: [Character: UInt8] = {
        var d: [Character: UInt8] = [:]
        for (b, c) in byteToChar.enumerated() { d[c] = UInt8(b) }
        return d
    }()
}
