import Foundation
import Testing
@testable import MetalChicken

struct TokenizerCase: Decodable, Sendable, CustomTestStringConvertible {
    let text: String
    let ids: [Int]
    let decoded: String
    let decoded_skip_special: String
    /// Special-token text encoded as ordinary text (tiktoken tokenizers).
    var ids_ordinary: [Int]? = nil
    var testDescription: String { text.debugDescription.prefix(40).description }
}

struct TokenizerCases: Decodable {
    struct LongCase: Decodable { let text: String; let ids: [Int] }
    let bos_token_id: Int
    let eos_token_id: Int
    let cases: [TokenizerCase]
    let long_cases: [LongCase]
}

let tinyTokenizerCases: TokenizerCases = {
    let url = TestPaths.reference("tinydeepseekv3-3m").appendingPathComponent("tokenizer_cases.json")
    return try! JSONDecoder().decode(TokenizerCases.self, from: Data(contentsOf: url))
}()

@Suite(.enabled(if: TestPaths.hasTinyModel, "run tools/fetch_models.sh tiny"))
struct TokenizerTests {
    static let tokenizer: BPETokenizer = try! BPETokenizer(
        contentsOf: TestPaths.tinyModel.appendingPathComponent("tokenizer.json"))

    /// Each token's bytes join to the text's UTF-8 (byte-level tokens may
    /// hold part of a character).
    @Test func tokenBytes() throws {
        let text = "Größe 🐔 鸡 ok"
        let ids = try Self.tokenizer.encode(text)
        #expect(ids.flatMap { Self.tokenizer.tokenBytes($0) } == Array(text.utf8))
    }

    @Test func specialTokenIDs() {
        #expect(Self.tokenizer.bosTokenID == tinyTokenizerCases.bos_token_id)
        #expect(Self.tokenizer.eosTokenID == tinyTokenizerCases.eos_token_id)
        #expect(Self.tokenizer.vocabSize == 1003)
    }

    @Test(arguments: tinyTokenizerCases.cases)
    func matchesHuggingFace(_ c: TokenizerCase) throws {
        let ids = try Self.tokenizer.encode(c.text)
        #expect(ids == c.ids)
        #expect(Self.tokenizer.decode(c.ids) == c.decoded)
        #expect(Self.tokenizer.decode(c.ids, skipSpecialTokens: true) == c.decoded_skip_special)
    }

    /// Single words thousands of characters long, checked for correctness and
    /// as a guard against a merge loop whose cost grows with word length.
    @Test func longWordsMatchHuggingFace() throws {
        let clock = ContinuousClock()
        for c in tinyTokenizerCases.long_cases {
            var ids: [Int] = []
            let elapsed = try clock.measure { ids = try Self.tokenizer.encode(c.text) }
            #expect(ids == c.ids, "length \(c.text.count)")
            #expect(elapsed < .seconds(2), "length \(c.text.count) took \(elapsed)")
        }
    }

    @Test func addBOS() throws {
        let ids = try Self.tokenizer.encode("Once upon", addBOS: true)
        #expect(ids.first == 1000)
        #expect(Array(ids.dropFirst()) == (try Self.tokenizer.encode("Once upon")))
    }

    @Test func referencePromptTokenizesIdentically() throws {
        let ref = try ReferenceFixture("tinydeepseekv3-3m")
        let prompt = ref.manifest["prompt"] as! String
        #expect(try Self.tokenizer.encode(prompt, addBOS: true) == ref.inputIDs)
    }
}
