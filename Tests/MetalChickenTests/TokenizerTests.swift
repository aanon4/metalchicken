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

/// Split pre-tokenizers: "Isolated" keeps the text between matches as
/// pieces; inverted "Removed" (Granite 4) keeps only the matches.
@Suite struct SplitPreTokenizerTests {
    static func tokenizer(behavior: String, invert: Bool) throws -> BPETokenizer {
        // Byte-level symbols: "Ġ" is the space byte. No merges: one token per byte.
        let json = """
        {"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "Ġ": 2, "!": 3}, "merges": []},
         "added_tokens": [], "normalizer": null,
         "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": "[a-z]+"}, "behavior": "\(behavior)", "invert": \(invert)},
            {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}]},
         "decoder": {"type": "ByteLevel", "add_prefix_space": true, "trim_offsets": true, "use_regex": true}}
        """
        return try BPETokenizer(json: Data(json.utf8))
    }

    @Test func gapsKeptOrDropped() throws {
        #expect(try Self.tokenizer(behavior: "Isolated", invert: false).encode("ab b!") == [0, 1, 2, 1, 3])
        #expect(try Self.tokenizer(behavior: "Removed", invert: true).encode("ab b!") == [0, 1, 1])
        #expect(throws: TokenizerError.self) { _ = try Self.tokenizer(behavior: "Removed", invert: false) }
    }
}
