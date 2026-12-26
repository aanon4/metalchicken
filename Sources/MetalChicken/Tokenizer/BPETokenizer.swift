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

/// BPE tokenizer loaded from a Hugging Face `tokenizer.json`: byte-level
/// (GPT-2 family) or sentencepiece-style with byte fallback (Llama 2,
/// Mistral; `TokenizerPipeline`). Encoding: split out added/special tokens,
/// normalize, pre-tokenize, map to initial symbols (bytes in the byte-level
/// alphabet, or Unicode scalars with `<0xXX>` byte tokens for those missing
/// from the vocabulary), then apply merges by rank.
public final class BPETokenizer: Tokenizer, @unchecked Sendable {
    public struct AddedToken: Sendable, Equatable {
        public let id: Int
        public let content: String
        public let special: Bool
    }

    /// Token text -> id, keyed by exact scalars (see ExactString).
    public let vocab: [ExactString: Int]
    public let idToToken: [Int: String]
    public let addedTokens: [AddedToken]
    public let bosTokenID: Int?
    public let eosTokenID: Int?

    /// (left id << 32 | right id) -> merge rank and the merged token's id.
    private let merges: [Int: (rank: Int, id: Int)]
    /// Vocab id of each single byte-level symbol, nil if absent.
    private let byteIDs: [Int?]
    private let preTokenizer: TokenizerPipeline.PreTokenizer
    private let ignoreMerges: Bool
    /// Applied to text outside added tokens (NFC: Qwen2 / Qwen3).
    private let normalizers: [TokenizerPipeline.Normalizer]
    /// Sentencepiece-style models: the decoder chain (nil: byte-level),
    /// `<0xXX>` token ids by byte (byte_fallback), the unknown token.
    private let decodeSteps: [TokenizerPipeline.DecodeStep]?
    private let byteTokenIDs: [Int?]
    private let byteTokenValue: [Int: UInt8]
    private let unkID: Int?
    private let fuseUnk: Bool
    private let addedSplitter: SpecialTokenSplitter
    private let addedIDs: [Int: AddedToken]
    private let cache = EncodeCache()


    /// GPT-2 pre-tokenizer pattern (used by ByteLevel with use_regex = true).
    public static let gpt2Pattern =
        #"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"#

    /// transformers' `LlamaTokenizer` (tokenizer_class LlamaTokenizer[Fast]
    /// on a file that is not byte-level) ignores the file's normalizer,
    /// pre-tokenizer and decoder and uses Metaspace, prepending "▁" at the
    /// input's start (`legacy` false, its default) or to every stretch of
    /// text (`legacy` true), or never (`add_prefix_space` false); decoding
    /// strips one leading space when it prepends.
    public struct LlamaPipeline: Sendable, Equatable {
        public var legacy = false
        public var addPrefixSpace = true
        public init(legacy: Bool = false, addPrefixSpace: Bool = true) {
            self.legacy = legacy
            self.addPrefixSpace = addPrefixSpace
        }
    }

    public convenience init(contentsOf url: URL, bosToken: String? = nil, eosToken: String? = nil) throws {
        var bos = bosToken, eos = eosToken
        var llama: LlamaPipeline? = nil, gemma = false
        // Pick up bos/eos (when not given) and the class from a sibling tokenizer_config.json.
        let cfgURL = url.deletingLastPathComponent().appendingPathComponent("tokenizer_config.json")
        if let data = try? Data(contentsOf: cfgURL),
           let cfg = try? JSONObject.parseDictionaries(data) as? [String: Any] {
            func tok(_ v: Any?) -> String? { (v as? String) ?? ((v as? [String: Any])?["content"] as? String) }
            bos = bos ?? tok(cfg["bos_token"])
            eos = eos ?? tok(cfg["eos_token"])
            if let c = cfg["tokenizer_class"] as? String, c == "LlamaTokenizer" || c == "LlamaTokenizerFast" {
                llama = LlamaPipeline(legacy: (cfg["legacy"] as? Bool) ?? false,
                                      addPrefixSpace: (cfg["add_prefix_space"] as? Bool) ?? true)
            }
            if let c = cfg["tokenizer_class"] as? String, c == "GemmaTokenizer" || c == "GemmaTokenizerFast" {
                gemma = true
            }
        }
        // transformers also picks GemmaTokenizer by the model's type.
        let configURL = url.deletingLastPathComponent().appendingPathComponent("config.json")
        if let data = try? Data(contentsOf: configURL),
           let cfg = try? JSONObject.parseDictionaries(data) as? [String: Any] {
            let types = [cfg["model_type"] as? String, (cfg["text_config"] as? [String: Any])?["model_type"] as? String]
            if types.contains(where: { $0.map(Self.gemmaModelTypes.contains) ?? false }) { gemma = true; llama = nil }
            // AutoTokenizer overrides a LlamaTokenizer class for these
            // (config.json's own model_type only).
            if let t = cfg["model_type"] as? String, Self.notLlamaTokenizerModelTypes.contains(t) { llama = nil }
        }
        try self.init(json: Data(contentsOf: url), bosToken: bos, eosToken: eos, llama: llama, gemma: gemma)
    }

    /// Model types for which transformers' AutoTokenizer does not load a
    /// tokenizer_class of LlamaTokenizer as one: their registered tokenizer
    /// is a generic backend (the file read as written) or, for types it
    /// lists as having wrong hub classes, its own class. From transformers
    /// 5.27.1's TOKENIZER_MAPPING_NAMES and
    /// MODELS_WITH_INCORRECT_HUB_TOKENIZER_CLASS (Phi-3 says LlamaTokenizer
    /// and is read as written; TinyLlama, model type llama, is rebuilt).
    static let notLlamaTokenizerModelTypes: Set<String> = [
        "EvollaModel", "arctic", "aria", "beam", "bigbird_pegasus", "canary", "chatlm", "cohere_asr",
        "ernie4_5", "ernie4_5_moe", "flex_olmo", "fuyu", "glm", "glm4", "glm4_moe", "glm4_moe_lite", "glm4v",
        "glm4v_moe", "glm_image", "glmasr", "got_ocr2", "gpt_bigcode", "gradium_phonon_tts", "granite",
        "granitemoe", "granitemoehybrid", "granitemoeshared", "h2ovl_chat", "hyperclovax",
        "hyperclovax_vision_v2", "hyperclovax_vlm", "internlm2", "internlm3", "iquestcoder", "jamba",
        "kimi_k25", "kimi_linear", "kosmos-2", "llava", "llava_next", "mimo_v2_flash", "minicpm3",
        "minicpm_ocr", "minicpmv", "minicpmv4_6", "minicpmv4_7", "minimax_m2", "ministral", "ministral3",
        "mistral", "mistral3", "mistral_large4", "mixtral", "modernbert", "modernbert-decoder", "molmo",
        "molmo2", "nemo_speechlm", "nemotron", "nvfp4", "nystromformer", "olmo2", "olmo3", "olmo_hybrid",
        "omniasr", "opencua", "openvla", "paddleocr_vl", "pegasus_x", "persimmon", "phi3", "phi3_v",
        "phimoe", "pix2struct", "pixtral", "pocket_tts", "qwen2", "qwen3_5", "qwen3_5_moe",
        "qwen3_5_moe_text", "qwen4_exp", "siglip2", "smolvlm", "stablelm", "step3_vl", "umt5", "vipllava",
        "voxtral", "voxtral_realtime", "xlm-roberta-xl"
    ]

    /// Model types transformers tokenizes with GemmaTokenizer.
    static let gemmaModelTypes: Set<String> = ["gemma", "gemma2", "gemma3", "gemma3_text"]

    /// `llama`: the file is read as transformers' LlamaTokenizer reads it;
    /// `gemma`: as its GemmaTokenizer does (spaces normalized to "▁", no
    /// prefix, decoder without a strip; its Split-on-space pre-tokenizer
    /// finds no spaces after that normalizer). Both are ignored for
    /// byte-level files, which transformers loads as written.
    public init(json data: Data, bosToken: String? = nil, eosToken: String? = nil,
                llama: LlamaPipeline? = nil, gemma: Bool = false) throws {
        guard let root = try JSONObject.parseDictionaries(data) as? [String: Any],
              let model = root["model"] as? [String: Any]
        else { throw TokenizerError.badFormat("no model section") }
        guard (model["type"] as? String) == "BPE" else {
            throw TokenizerError.unsupported("model type \(model["type"] ?? "nil")")
        }
        var normalizers = try TokenizerPipeline.Normalizer.parse(root["normalizer"])
        // GemmaTokenizer's own pipeline replaces the file's (whose Split on
        // " " sees no spaces after its normalizer).
        var pre = gemma ? .none : try TokenizerPipeline.PreTokenizer.parse(root["pre_tokenizer"])
        var decodeSteps: [TokenizerPipeline.DecodeStep]? = nil
        if !pre.isByteLevel {
            if gemma {
                normalizers = [.replace(" ", "\u{2581}")]
                pre = .none
                decodeSteps = [.replace("\u{2581}", " "), .byteFallback, .fuse]
            } else if let llama {
                normalizers = []
                let prepend: TokenizerPipeline.Prepend =
                    llama.addPrefixSpace ? (llama.legacy ? .always : .first) : .never
                pre = .metaspace(replacement: "\u{2581}", prepend: prepend, split: false)
                decodeSteps = [.replace("\u{2581}", " "), .byteFallback, .fuse]
                    + (llama.addPrefixSpace ? [.strip(" ", start: 1, stop: 0)] : [])
            } else {
                decodeSteps = try TokenizerPipeline.DecodeStep.parse(root["decoder"])
            }
        }
        for key in ["continuing_subword_prefix", "end_of_word_suffix", "dropout"] {
            if let v = model[key], !(v is NSNull), (v as? String) != "" { throw TokenizerError.unsupported("BPE \(key)") }
        }
        let byteFallback = (model["byte_fallback"] as? Bool) ?? false
        if byteFallback && pre.isByteLevel { throw TokenizerError.unsupported("byte_fallback in a byte-level BPE") }
        // A vocabulary with canonically equal tokens parses as an ordered
        // JSONObject (JSONObject.parseDictionaries keeps every key).
        let vocabPairs: [(String, Any)]
        if let d = model["vocab"] as? [String: Any] {
            vocabPairs = Array(d)
        } else if let o = model["vocab"] as? JSONObject {
            vocabPairs = o.pairs
        } else {
            throw TokenizerError.badFormat("model.vocab missing")
        }
        var vocab: [ExactString: Int] = [:]
        vocab.reserveCapacity(vocabPairs.count)
        for (k, v) in vocabPairs {
            guard let id = (v as? NSNumber)?.intValue else { throw TokenizerError.badFormat("vocab id for \(k)") }
            vocab[ExactString(k)] = id
        }
        func id(_ s: String) -> Int? { vocab[ExactString(s)] }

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
            guard let ia = id(a), let ib = id(b), let merged = id(a + b) else {
                throw TokenizerError.badFormat("merge #\(i) (\(a) \(b)) refers to a token not in vocab")
            }
            let key = Self.pairKey(ia, ib)
            if merges[key] == nil { merges[key] = (i, merged) }
        }

        self.preTokenizer = pre
        self.normalizers = normalizers
        self.decodeSteps = decodeSteps
        self.byteTokenIDs = (0..<256).map { byteFallback ? id(String(format: "<0x%02X>", $0)) : nil }
        var byteValue: [Int: UInt8] = [:]
        if byteFallback { for b in 0..<256 { if let i = id(String(format: "<0x%02X>", b)) { byteValue[i] = UInt8(b) } } }
        self.byteTokenValue = byteValue
        self.unkID = (model["unk_token"] as? String).flatMap(id)
        self.fuseUnk = (model["fuse_unk"] as? Bool) ?? false

        var added: [AddedToken] = []
        for a in (root["added_tokens"] as? [[String: Any]]) ?? [] {
            guard let id = (a["id"] as? NSNumber)?.intValue, let content = a["content"] as? String else {
                throw TokenizerError.badFormat("added_tokens entry")
            }
            added.append(AddedToken(id: id, content: content, special: (a["special"] as? Bool) ?? false))
        }
        var idToToken: [Int: String] = [:]
        for (k, v) in vocab { idToToken[v] = k.string }
        for a in added { idToToken[a.id] = a.content }

        self.vocab = vocab
        self.idToToken = idToToken
        self.merges = merges
        self.byteIDs = ByteLevel.byteToChar.map { id(String($0)) }
        self.ignoreMerges = (model["ignore_merges"] as? Bool) ?? false
        self.addedTokens = added
        let byContent = Dictionary(added.map { (ExactString($0.content), $0) }, uniquingKeysWith: { a, _ in a })
        self.addedIDs = Dictionary(added.map { ($0.id, $0) }, uniquingKeysWith: { a, _ in a })
        self.addedSplitter = try SpecialTokenSplitter(byContent.mapValues(\.id))
        self.bosTokenID = bosToken.flatMap { byContent[ExactString($0)]?.id ?? id($0) }
        self.eosTokenID = eosToken.flatMap { byContent[ExactString($0)]?.id ?? id($0) }
    }

    /// The splitting steps of the supported byte-level shapes:
    /// ByteLevel(use_regex: true), or a Sequence of Split (Regex, Isolated,
    /// or Removed inverted: matches only; Granite 4) and Punctuation
    /// (Isolated or Contiguous; Falcon-H1) and Digits (StarCoder2) steps
    /// around one ByteLevel (its regex, if used, splits at its place). A Split after the ByteLevel sees mapped
    /// characters: only ASCII digit patterns are taken there (digits map to
    /// themselves).
    static func preTokenizerSteps(_ any: Any?) throws -> [TokenizerPipeline.SplitStep] {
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
            return [.regex(try NSRegularExpression(pattern: gpt2Pattern), gaps: true)]
        case "Sequence":
            let steps = (pt["pretokenizers"] as? [[String: Any]]) ?? []
            var out: [TokenizerPipeline.SplitStep] = [], sawByteLevel = false, sawSplit = false
            for step in steps {
                switch step["type"] as? String {
                case "Split":
                    let behavior = step["behavior"] as? String, invert = (step["invert"] as? Bool) == true
                    guard let p = (step["pattern"] as? [String: Any])?["Regex"] as? String,
                          (behavior == "Isolated" && !invert) || (behavior == "Removed" && invert)
                    else { throw TokenizerError.unsupported("Split pre-tokenizer variant") }
                    if sawByteLevel && p != "[0-9]" {
                        throw TokenizerError.unsupported("Split '\(p)' after ByteLevel")
                    }
                    out.append(.regex(try NSRegularExpression(pattern: p), gaps: !invert))
                    sawSplit = true
                case "Punctuation":
                    let behavior = (step["behavior"] as? String) ?? "Isolated"
                    guard behavior == "Isolated" || behavior == "Contiguous", !sawByteLevel else {
                        throw TokenizerError.unsupported("Punctuation pre-tokenizer \(behavior)")
                    }
                    out.append(.punctuation(contiguous: behavior == "Contiguous"))
                case "Digits":
                    guard !sawByteLevel else { throw TokenizerError.unsupported("Digits after ByteLevel") }
                    out.append(.digits(contiguous: (step["individual_digits"] as? Bool) != true))
                    sawSplit = true
                case "ByteLevel":
                    try checkByteLevel(step)
                    guard !sawByteLevel else { throw TokenizerError.unsupported("two ByteLevel steps") }
                    // Its own regex splits before the byte mapping (StarCoder2: Digits, then this).
                    if (step["use_regex"] as? Bool) ?? true {
                        out.append(.regex(try NSRegularExpression(pattern: gpt2Pattern), gaps: true))
                    }
                    sawByteLevel = true
                default:
                    throw TokenizerError.unsupported("pre-tokenizer step \(step["type"] ?? "nil")")
                }
            }
            guard sawSplit, sawByteLevel else { throw TokenizerError.unsupported("Sequence without Split and ByteLevel") }
            return out
        default:
            throw TokenizerError.unsupported("pre_tokenizer \(type)")
        }
    }

    public var vocabSize: Int { (idToToken.keys.max() ?? -1) + 1 }

    // MARK: Encoding

    public func isSpecial(_ id: Int) -> Bool { addedIDs[id]?.special ?? false }

    public func tokenBytes(_ id: Int) -> [UInt8] {
        if let a = addedIDs[id] { return Array(a.content.utf8) }
        if let b = byteTokenValue[id] { return [b] }
        guard let tok = idToToken[id] else { return [] }
        if let steps = decodeSteps {
            // The token's text as it appears inside a decoded sequence (the
            // replacements only: no strip of a leading space).
            var t = tok
            for case .replace(let a, let b) in steps { t = t.replacingOccurrences(of: a, with: b) }
            for case .metaspace(let r, _) in steps { t = t.replacingOccurrences(of: r, with: " ") }
            return Array(t.utf8)
        }
        return tok.compactMap { ByteLevel.charToByte[$0] }
    }

    /// Encodes text. Added/special tokens that appear literally in the text are
    /// emitted as their IDs unless `allowSpecial` is false. Does not prepend
    /// BOS; use `addBOS` for that.
    public func encode(_ text: String, addBOS: Bool = false, allowSpecial: Bool = true) throws -> [Int] {
        var out: [Int] = []
        if addBOS, let bos = bosTokenID { out.append(bos) }
        var atStart = true   // Metaspace "first": only text at the input's start
        let ordinary = { (part: String) throws in
            let text = TokenizerPipeline.Normalizer.apply(self.normalizers, part)
            try self.preTokenizer.words(text, atStart: atStart) { try self.encodeWord($0, into: &out) }
            atStart = false
        }
        if allowSpecial {
            try addedSplitter.split(text, ordinary: ordinary, special: { out.append($0); atStart = false })
        } else {
            try ordinary(text)
        }
        return out
    }

    private func encodeWord(_ word: String, into out: inout [Int]) throws {
        if decodeSteps != nil { return try encodeScalars(word, into: &out) }
        if let hit = cache.get(word) { out.append(contentsOf: hit); return }
        let bytes = Array(word.utf8)
        let ids: [Int]
        if ignoreMerges, let id = vocab[ExactString(String(bytes.map { ByteLevel.byteToChar[Int($0)] }))] {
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

    /// Sentencepiece-style: symbols are Unicode scalars; one missing from
    /// the vocabulary becomes its UTF-8 bytes as `<0xXX>` tokens (byte
    /// fallback, if all exist), else the unknown token (runs fused into one
    /// with fuse_unk), as the tokenizers library's BPE. Without a
    /// pre-tokenizer a word is all text between added tokens, so only short
    /// words are cached.
    private func encodeScalars(_ word: String, into out: inout [Int]) throws {
        let cacheable = word.utf8.count <= 256
        if cacheable, let hit = cache.get(word) { out.append(contentsOf: hit); return }
        if ignoreMerges, let id = vocab[ExactString(word)] {
            out.append(id)
            if cacheable { cache.put(word, [id]) }
            return
        }
        var symbols: [Int] = []
        var lastUnk = false
        for s in word.unicodeScalars {
            let str = String(s)
            if let id = vocab[ExactString(str)] { symbols.append(id); lastUnk = false; continue }
            let bytes = str.utf8.map { byteTokenIDs[Int($0)] }
            if !bytes.isEmpty, bytes.allSatisfy({ $0 != nil }) {
                symbols += bytes.map { $0! }
                lastUnk = false
                continue
            }
            guard let unk = unkID else { throw TokenizerError.unknownSymbol(str) }
            if !(fuseUnk && lastUnk) { symbols.append(unk) }
            lastUnk = true
        }
        let ids = bpe(symbols)
        if cacheable { cache.put(word, ids) }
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
        decode(ids, skipSpecialTokens: skipSpecialTokens, continuation: false)
    }

    public func decode(_ ids: [Int], skipSpecialTokens: Bool, continuation: Bool) -> String {
        if var steps = decodeSteps {
            if continuation {
                // Leading-space strips apply at the start of a whole text only.
                steps = steps.map {
                    switch $0 {
                    case .strip(let c, _, let stop): .strip(c, start: 0, stop: stop)
                    case .metaspace(let r, _): .metaspace(r, .never)
                    default: $0
                    }
                }
            }
            // Added tokens' text goes through the decoder too (as tokenizers).
            let tokens = ids.compactMap { id -> String? in
                if let a = addedIDs[id] { return skipSpecialTokens && a.special ? nil : a.content }
                return idToToken[id]
            }
            return TokenizerPipeline.DecodeStep.apply(steps, tokens)
        }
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
