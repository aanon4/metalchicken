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

    private let mergeRanks: [Pair: Int]
    private let preTokenizer: NSRegularExpression
    private let ignoreMerges: Bool
    private let addedSplitter: SpecialTokenSplitter
    private let addedIDs: [Int: AddedToken]
    private let cache = EncodeCache()

    struct Pair: Hashable { let a: String, b: String }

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
            throw TokenizerError.unsupported("normalizer")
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
        var ranks: [Pair: Int] = [:]
        for (i, m) in ((model["merges"] as? [Any]) ?? []).enumerated() {
            let pair: Pair
            if let arr = m as? [String], arr.count == 2 {
                pair = Pair(a: arr[0], b: arr[1])
            } else if let s = m as? String, let sp = s.firstIndex(of: " ") {
                pair = Pair(a: String(s[..<sp]), b: String(s[s.index(after: sp)...]))
            } else {
                throw TokenizerError.badFormat("merge #\(i)")
            }
            if ranks[pair] == nil { ranks[pair] = i }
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
        self.mergeRanks = ranks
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

    /// Encodes text. Added/special tokens that appear literally in the text are
    /// emitted as their IDs. Does not prepend BOS; use `addBOS` for that.
    public func encode(_ text: String, addBOS: Bool = false) throws -> [Int] {
        var out: [Int] = []
        if addBOS, let bos = bosTokenID { out.append(bos) }
        try addedSplitter.split(text, ordinary: { part in
            try regexPieces(preTokenizer, part) { try encodeWord($0, into: &out) }
        }, special: { out.append($0) })
        return out
    }

    private func encodeWord(_ word: String, into out: inout [Int]) throws {
        if let hit = cache.get(word) { out.append(contentsOf: hit); return }
        let mapped = word.utf8.map { ByteLevel.byteToChar[Int($0)] }
        var ids: [Int] = []
        if ignoreMerges, let id = vocab[String(mapped)] {
            ids = [id]
        } else {
            for sym in bpe(mapped.map { String($0) }) {
                guard let id = vocab[sym] else { throw TokenizerError.unknownSymbol(sym) }
                ids.append(id)
            }
        }
        cache.put(word, ids)
        out.append(contentsOf: ids)
    }

    /// Repeatedly merges the adjacent pair with the lowest rank.
    func bpe(_ initial: [String]) -> [String] {
        var parts = initial
        while parts.count > 1 {
            var best: (rank: Int, index: Int)? = nil
            for i in 0..<(parts.count - 1) {
                if let r = mergeRanks[Pair(a: parts[i], b: parts[i + 1])], r < (best?.rank ?? .max) {
                    best = (r, i)
                }
            }
            guard let (_, i) = best else { break }
            let a = parts[i], b = parts[i + 1]
            // Merge every non-overlapping occurrence of this pair, left to right.
            var merged: [String] = []
            merged.reserveCapacity(parts.count)
            var j = 0
            while j < parts.count {
                if j < parts.count - 1, parts[j] == a, parts[j + 1] == b {
                    merged.append(a + b); j += 2
                } else {
                    merged.append(parts[j]); j += 1
                }
            }
            parts = merged
        }
        return parts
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
