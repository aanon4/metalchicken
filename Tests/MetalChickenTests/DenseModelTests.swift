import Foundation
import Testing
@testable import MetalChicken

/// A real Llama-family checkpoint (Qwen/Qwen3-1.7B, BF16, revision 70d244cc,
/// from the Hugging Face cache) against transformers in float32
/// (tools/reference/dense_reference.py). Opt-in: METALCHICKEN_SLOW_TESTS=1,
/// the model in the hub cache (`hf download Qwen/Qwen3-1.7B --revision
/// 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e --exclude "*.py"`) and the
/// reference in Models/qwen3-1.7b/reference.
@Suite(.serialized) struct DenseModelTests {
    struct Reference: Decodable {
        let prompt_ids: [Int]
        let last_logits: [Float]
        let generated: [Int]
        let margins: [Float]
        struct Case: Decodable { let text: String; let ids: [Int] }
        let tokenizer_cases: [Case]
    }

    static let id = "Qwen/Qwen3-1.7B@70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    static var referenceURL: URL { TestPaths.models.appendingPathComponent("qwen3-1.7b/reference/reference.json") }
    static var directory: URL? { ModelCatalog(modelsDirectories: [], gpuBudget: Int.max / 2).resolve(id)?.directory }
    static var enabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && directory != nil
            && FileManager.default.fileExists(atPath: referenceURL.path)
    }
    static func reference() throws -> Reference {
        try JSONDecoder().decode(Reference.self, from: Data(contentsOf: referenceURL))
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs Qwen3-1.7B in the hub cache + dense_reference.py"))
    func logitsAndGreedyMatchReference() throws {
        let ref = try Self.reference()
        let model = try MetalChicken.Model(directory: Self.directory!, context: MetalContext())
        let logits = try model.makeSession(maxContext: 64).forward(ref.prompt_ids)
        // Measured max abs error 7.8e-5, logits up to 26 (2026-12-25, M1 Pro).
        let c = Comparison(logits, ref.last_logits, atol: 5e-4, rtol: 0)
        #expect(c.passed, "Qwen3-1.7B last-token logits: \(c)")
        #expect(argmax(logits) == argmax(ref.last_logits))
        let out = try model.makeSession(maxContext: 64)
            .generateGreedy(prompt: ref.prompt_ids, maxNewTokens: ref.generated.count, stopAtEOS: false)
        #expect(out == ref.generated)
    }

    /// tokenizer.json with its NFC normalizer, as the tokenizers library.
    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs Qwen3-1.7B in the hub cache + dense_reference.py"))
    func tokenizerMatchesReference() throws {
        let ref = try Self.reference()
        let tok = try loadTokenizer(directory: Self.directory!)
        for c in ref.tokenizer_cases {
            #expect(try tok.encode(c.text) == c.ids, "\(c.text)")
        }
    }
}
