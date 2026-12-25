import Foundation
import Testing
@testable import MetalChicken

struct TiktokenCases: Decodable {
    struct LongCase: Decodable { let text: String; let ids: [Int] }
    let bos_token_id: Int?
    let eos_token_id: Int
    let num_base_tokens: Int
    let vocab_size: Int?
    let cases: [TokenizerCase]
    let long_cases: [LongCase]

    static func load(_ name: String) -> TiktokenCases {
        let url = TestPaths.reference("\(name)-tokenizer").appendingPathComponent("tokenizer_cases.json")
        return try! JSONDecoder().decode(TiktokenCases.self, from: Data(contentsOf: url))
    }
}

enum TiktokenFixtures {
    static let names = ["kimi-k2.6", "moonlight-16b-a3b", "qwen4-35b-a3b"]
    static func dir(_ name: String) -> URL { TestPaths.models.appendingPathComponent("\(name)-tokenizer") }
    static var available: Bool {
        names.allSatisfy { FileManager.default.fileExists(atPath: dir($0).appendingPathComponent("tiktoken.model").path) }
    }
    /// Loading parses a 163k-line rank file; do it once per tokenizer.
    static let tokenizers: [String: TiktokenTokenizer] = Dictionary(uniqueKeysWithValues: names.map {
        ($0, try! TiktokenTokenizer(directory: dir($0)))
    })
    static let cases: [String: TiktokenCases] = Dictionary(uniqueKeysWithValues: names.map { ($0, .load($0)) })

    /// (tokenizer name, case index) pairs for parameterized tests.
    static var allCases: [TiktokenCaseRef] {
        names.flatMap { n in cases[n]!.cases.indices.map { TiktokenCaseRef(name: n, index: $0) } }
    }
}

struct TiktokenCaseRef: Sendable, CustomTestStringConvertible {
    let name: String
    let index: Int
    var testDescription: String {
        "\(name): \(TiktokenFixtures.cases[name]!.cases[index].testDescription)"
    }
}

@Suite(.enabled(if: TiktokenFixtures.available, "run tools/fetch_models.sh tokenizers"))
struct TiktokenTests {
    @Test(arguments: TiktokenFixtures.names)
    func specialTokens(_ name: String) throws {
        let tok = try #require(TiktokenFixtures.tokenizers[name])
        let c = try #require(TiktokenFixtures.cases[name])
        #expect(tok.numBaseTokens == c.num_base_tokens)
        #expect(tok.bosTokenID == c.bos_token_id && tok.eosTokenID == c.eos_token_id)
        let vocab = c.vocab_size ?? 163840
        #expect(tok.vocabSize == vocab)
        #expect(tok.isSpecial(c.num_base_tokens) && !tok.isSpecial(c.num_base_tokens - 1))
        #expect(tok.isSpecial(vocab - 1))
    }

    /// Each token's bytes join to the text's UTF-8, including tokens that
    /// hold only part of a character; a special token's are its text.
    @Test(arguments: TiktokenFixtures.names)
    func tokenBytes(_ name: String) throws {
        let tok = try #require(TiktokenFixtures.tokenizers[name])
        let text = "Größe 🐔🦆 鸡肉 ok"
        let ids = try tok.encode(text)
        #expect(ids.flatMap { tok.tokenBytes($0) } == Array(text.utf8))
        #expect(ids.contains { String(validating: tok.tokenBytes($0), as: UTF8.self) == nil }, "a token splits a character")
        let special = tok.numBaseTokens
        #expect(tok.tokenBytes(special) == Array(tok.decode([special]).utf8))
    }

    @Test func qwen4SpecialTokens() throws {
        let q = try #require(TiktokenFixtures.tokenizers["qwen4-35b-a3b"])
        #expect(q.specialTokens["<|im_start|>"] == 248045 && q.specialTokens["<|im_end|>"] == 248046)
        #expect(q.specialTokens["<think>"] == 248068 && q.specialTokens["<|reserved_token_248319|>"] == 248319)
        #expect(q.eosTokenID == 248046 && q.bosTokenID == nil)
        #expect(try loadTokenizer(directory: TiktokenFixtures.dir("qwen4-35b-a3b")) is TiktokenTokenizer)
    }

    @Test func specialNamesDifferBetweenModels() throws {
        let k2 = try #require(TiktokenFixtures.tokenizers["kimi-k2.6"])
        let ml = try #require(TiktokenFixtures.tokenizers["moonlight-16b-a3b"])
        #expect(k2.specialTokens["<think>"] == 163606)
        #expect(ml.specialTokens["<think>"] == nil)
        #expect(k2.specialTokens["[UNK]"] == 163838 && ml.specialTokens["[UNK]"] == 163839)
    }

    @Test(arguments: TiktokenFixtures.allCases)
    func matchesReference(_ ref: TiktokenCaseRef) throws {
        let tok = try #require(TiktokenFixtures.tokenizers[ref.name])
        let c = TiktokenFixtures.cases[ref.name]!.cases[ref.index]
        #expect(try tok.encode(c.text) == c.ids)
        #expect(tok.decode(c.ids) == c.decoded)
        #expect(tok.decode(c.ids, skipSpecialTokens: true) == c.decoded_skip_special)
        let ordinary = try #require(c.ids_ordinary)
        let got = try tok.encode(c.text, addBOS: false, allowSpecial: false)
        #expect(got == ordinary)
        #expect(!got.contains { tok.isSpecial($0) })
    }

    @Test(arguments: TiktokenFixtures.names)
    func longRunsSplitLikeReference(_ name: String) throws {
        let tok = try #require(TiktokenFixtures.tokenizers[name])
        for c in TiktokenFixtures.cases[name]!.long_cases {
            #expect(try tok.encode(c.text) == c.ids, "length \(c.text.count)")
        }
    }

    @Test func loaderPicksTiktoken() throws {
        let tok = try loadTokenizer(directory: TiktokenFixtures.dir("kimi-k2.6"))
        #expect(tok is TiktokenTokenizer)
        #expect(try tok.encode("Hello", addBOS: true).first == 163584)
    }
}

@Suite struct TokenizerChunkingTests {
    @Test func shortTextIsOneChunk() {
        #expect(TiktokenTokenizer.chunks("hello world", maxChars: 400_000, maxRun: 25_000) == ["hello world"])
    }

    @Test func splitsLongRunsAndChunks() {
        // Runs longer than maxRun are cut; the cut starts a new slice.
        #expect(TiktokenTokenizer.chunks("aaaaa  bb", maxChars: 100, maxRun: 3) == ["aaa", "aa  bb"])
        // maxChars chunks are independent.
        #expect(TiktokenTokenizer.chunks("ab cd ef", maxChars: 3, maxRun: 2) == ["ab ", "cd ", "ef"])
        // U+001F counts as space (Python str.isspace).
        #expect(TiktokenTokenizer.isPythonSpace("\u{1F}") && !TiktokenTokenizer.isPythonSpace("\u{200B}"))
    }
}
