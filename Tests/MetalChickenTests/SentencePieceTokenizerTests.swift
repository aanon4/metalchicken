import Foundation
import Testing
@testable import MetalChicken

/// Sentencepiece-style BPE tokenizers (byte fallback) against transformers'
/// AutoTokenizer: TinyLlama (a legacy Prepend file that transformers' LlamaTokenizer
/// reads as Metaspace "first") and Mistral v0.3 (Metaspace, read as written).
enum SentencePieceFixtures {
    struct Case: Decodable, Sendable {
        let text: String
        let ids: [Int]
        let ids_with_bos: [Int]
        let decoded: String
        let decoded_skip_special: String
    }
    struct Cases: Decodable {
        struct LongCase: Decodable { let text: String; let ids: [Int] }
        let tokenizer_class: String
        let bos_token_id: Int
        let eos_token_id: Int
        let vocab_size: Int
        let cases: [Case]
        let long_cases: [LongCase]
    }
    static let names = ["tinyllama-1.1b-chat", "mistral-7b-instruct-v0.3"]
    static func dir(_ name: String) -> URL { TestPaths.models.appendingPathComponent("\(name)-tokenizer") }
    static var available: Bool {
        names.allSatisfy { FileManager.default.fileExists(atPath: dir($0).appendingPathComponent("tokenizer.json").path) }
    }
    static let tokenizers: [String: BPETokenizer] = Dictionary(uniqueKeysWithValues: names.map {
        ($0, try! BPETokenizer(contentsOf: dir($0).appendingPathComponent("tokenizer.json")))
    })
    static func load(_ name: String, variant: String = "") -> Cases {
        let url = TestPaths.reference("\(name)-tokenizer").appendingPathComponent("tokenizer_cases\(variant).json")
        return try! JSONDecoder().decode(Cases.self, from: Data(contentsOf: url))
    }
    static let cases: [String: Cases] = Dictionary(uniqueKeysWithValues: names.map { ($0, load($0)) })

    static func check(_ tok: BPETokenizer, _ ref: Cases, _ name: String) throws {
        for c in ref.cases {
            let d = c.text.debugDescription.prefix(50)
            #expect(try tok.encode(c.text) == c.ids, "\(name) \(d)")
            #expect(try tok.encode(c.text, addBOS: true) == c.ids_with_bos, "\(name) \(d) with BOS")
            #expect(tok.decode(c.ids) == c.decoded, "\(name) \(d) decode")
            #expect(tok.decode(c.ids, skipSpecialTokens: true) == c.decoded_skip_special, "\(name) \(d) decode skip")
        }
        #expect(tok.bosTokenID == ref.bos_token_id && tok.eosTokenID == ref.eos_token_id)
        #expect(tok.vocabSize == ref.vocab_size)
    }
}

@Suite(.enabled(if: SentencePieceFixtures.available, "run tools/fetch_models.sh tokenizers"))
struct SentencePieceTokenizerTests {
    @Test(arguments: SentencePieceFixtures.names)
    func matchesTransformers(_ name: String) throws {
        try SentencePieceFixtures.check(SentencePieceFixtures.tokenizers[name]!, SentencePieceFixtures.cases[name]!, name)
    }

    /// TinyLlama's file with transformers' `legacy=True` ("▁" prepended to
    /// every stretch of text) and `add_prefix_space=False` (never; no strip).
    @Test(arguments: [("-legacy", BPETokenizer.LlamaPipeline(legacy: true)),
                      ("-no-prefix-space", BPETokenizer.LlamaPipeline(addPrefixSpace: false))])
    func llamaPipelineOptionsMatchTransformers(_ variant: String, _ llama: BPETokenizer.LlamaPipeline) throws {
        let url = SentencePieceFixtures.dir("tinyllama-1.1b-chat").appendingPathComponent("tokenizer.json")
        let tok = try BPETokenizer(json: Data(contentsOf: url), bosToken: "<s>", eosToken: "</s>", llama: llama)
        try SentencePieceFixtures.check(tok, SentencePieceFixtures.load("tinyllama-1.1b-chat", variant: variant),
                                        "tinyllama\(variant)")
    }

    /// Long words (no pre-tokenizer: a word is all text between added
    /// tokens), checked for correctness and against quadratic merging.
    @Test(arguments: SentencePieceFixtures.names)
    func longTextMatchesTransformers(_ name: String) throws {
        let tok = SentencePieceFixtures.tokenizers[name]!
        let clock = ContinuousClock()
        for c in SentencePieceFixtures.cases[name]!.long_cases {
            var ids: [Int] = []
            let t = try clock.measure { ids = try tok.encode(c.text) }
            #expect(ids == c.ids, "\(name) long \(c.text.prefix(20))")
            #expect(t < .seconds(2), "\(name): \(t)")
        }
    }

    /// Each token's bytes join to the text's UTF-8, with the spaces "▁"
    /// stands for (the decoder strips one leading space, tokenBytes does not).
    @Test(arguments: SentencePieceFixtures.names)
    func tokenBytes(_ name: String) throws {
        let tok = SentencePieceFixtures.tokenizers[name]!
        let text = "Größe 🐔 鸡 ok \u{1}"
        let ids = try tok.encode(text)
        #expect(ids.flatMap { tok.tokenBytes($0) } == Array((" " + text).utf8))
        #expect(tok.decode(ids) == text)
        // Generated tokens after a prompt keep their leading space.
        #expect(tok.decode(ids, skipSpecialTokens: true, continuation: true) == " " + text)
    }

    /// Without byte fallback, scalars missing from the vocabulary become
    /// the unknown token, a run of them one token with fuse_unk.
    @Test(arguments: [true, false])
    func unknownScalars(fuse: Bool) throws {
        let json = """
        {"model": {"type": "BPE", "vocab": {"<unk>": 0, "a": 1, "b": 2, "ab": 3, "\u{2581}": 4, "\u{2581}ab": 5},
                   "merges": ["a b", "\u{2581} ab"], "unk_token": "<unk>", "fuse_unk": \(fuse), "byte_fallback": false},
         "pre_tokenizer": {"type": "Metaspace", "replacement": "\u{2581}", "prepend_scheme": "first", "split": false},
         "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "\u{2581}"}, "content": " "},
                     {"type": "Fuse"}, {"type": "Strip", "content": " ", "start": 1, "stop": 0}]},
         "added_tokens": []}
        """
        let tok = try BPETokenizer(json: Data(json.utf8))
        #expect(try tok.encode("xyab ab") == (fuse ? [4, 0, 3, 5] : [4, 0, 0, 3, 5]))
        #expect(tok.decode([4, 0, 3, 5]) == "<unk>ab ab")
    }

    /// The decoder and pipeline pieces on their own.
    @Test func pipelinePieces() throws {
        typealias D = TokenizerPipeline.DecodeStep
        let chain: [D] = [.replace("▁", " "), .byteFallback, .fuse, .strip(" ", start: 1, stop: 0)]
        #expect(D.apply(chain, ["▁Hi", "<0xF0>", "<0x9F>", "<0x90>", "<0x94>", "▁x"]) == "Hi🐔 x")
        #expect(D.apply(chain, ["<0xF0>", "<0x9F>", "a"]) == "\u{FFFD}\u{FFFD}a")
        #expect(D.apply([.strip("x", start: 2, stop: 1)], ["xxxaxx"]) == "xax")
        #expect(D.byteToken("<0x0A>") == 10 && D.byteToken("<0x0G>") == nil && D.byteToken("<0x0A") == nil)
        typealias P = TokenizerPipeline.PreTokenizer
        var words: [String] = []
        P.metaspace(replacement: "▁", prepend: .first, split: true).words("a b  c", atStart: true) { words.append($0) }
        #expect(words == ["▁a", "▁b", "▁", "▁c"])
        words = []
        P.metaspace(replacement: "▁", prepend: .first, split: false).words("a b", atStart: false) { words.append($0) }
        #expect(words == ["a▁b"])
        #expect(TokenizerPipeline.Normalizer.apply([.prepend("▁"), .replace(" ", "▁")], "a b") == "▁a▁b")
        #expect(TokenizerPipeline.Normalizer.apply([.prepend("▁")], "") == "")
    }

    /// The file's own pipeline (as the tokenizers library reads it, without
    /// transformers' LlamaTokenizer override) for TinyLlama's legacy file:
    /// "▁" prepended to every stretch of text, even after added tokens.
    @Test func legacyFileAsWritten() throws {
        let url = SentencePieceFixtures.dir("tinyllama-1.1b-chat").appendingPathComponent("tokenizer.json")
        let tok = try BPETokenizer(json: Data(contentsOf: url), bosToken: "<s>", eosToken: "</s>")
        // From the tokenizers library (0.23.3) on the same file.
        #expect(try tok.encode(" leading space") == [29871, 8236, 2913])
        #expect(try tok.encode("<s>Hello</s> there<s>  x") == [1, 15043, 2, 29871, 727, 1, 259, 921])
        #expect(tok.decode([1, 15043, 2, 29871, 727, 1, 259, 921]) == "<s> Hello</s>  there<s>   x")
    }

    /// A LlamaTokenizer class is rebuilt for model type llama but read as
    /// written for one AutoTokenizer overrides (phi3), as transformers
    /// does: the same TinyLlama files with each config.json.
    @Test(arguments: [("llama", [8236, 2913]), ("phi3", [29871, 8236, 2913])])
    func llamaClassFollowsModelType(_ modelType: String, _ expected: [Int]) throws {
        let src = SentencePieceFixtures.dir("tinyllama-1.1b-chat")
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("llama-class-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        for f in ["tokenizer.json", "tokenizer_config.json"] {
            try FileManager.default.copyItem(at: src.appendingPathComponent(f), to: dir.appendingPathComponent(f))
        }
        try Data(#"{"model_type": "\#(modelType)"}"#.utf8).write(to: dir.appendingPathComponent("config.json"))
        let tok = try BPETokenizer(contentsOf: dir.appendingPathComponent("tokenizer.json"))
        #expect(try tok.encode(" leading space") == expected)
    }
}
