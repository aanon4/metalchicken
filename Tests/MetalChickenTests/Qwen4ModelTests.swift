import Foundation
import Testing
@testable import MetalChicken

/// Qwen4-35B-A3B (int4 experts, int8 n-gram table) end to end against
/// transformers (tools/reference/qwen4_reference.py). Slow with the
/// reference kernels and needs ~45 GB of downloaded weights, so opt-in:
/// METALCHICKEN_SLOW_TESTS=1, plus the converted model and generated reference.
@Suite(.serialized) struct Qwen4ModelTests {
    static var enabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1"
            && TestPaths.hasQwen4Int4
            && FileManager.default.fileExists(atPath: TestPaths.qwen4Reference.appendingPathComponent("greedy.json").path)
    }

    static func load() throws -> MetalChicken.Model {
        try MetalChicken.Model(directory: TestPaths.qwen4Int4, context: MetalContext())
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen4 + qwen4_reference.py"))
    func promptMatchesReference() throws {
        let ref = try ReferenceFixture(name: "qwen4", directory: TestPaths.qwen4Reference)
        let model = try Self.load()
        let ids = ref.inputIDs
        let s = try model.makeSession(maxContext: 64)
        let logits = try s.forward(ids)
        let expected = try ref.activation("logits").values
        // Measured max abs error 2.9e-5 (2026-12-23, M1 Pro).
        let c = Comparison(logits, expected, atol: 2e-4, rtol: 0)
        #expect(c.passed, "Qwen4 last-token logits: \(c)")
        #expect(argmax(logits) == argmax(expected))
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen4 + qwen4_reference.py"))
    func greedyMatchesReference() throws {
        let g = try JSONDecoder().decode(GreedyReference.self,
            from: Data(contentsOf: TestPaths.qwen4Reference.appendingPathComponent("greedy.json")))
        let model = try Self.load()
        let s = try model.makeSession(maxContext: g.prompt_ids.count + g.generated.count)
        let out = try s.generateGreedy(prompt: g.prompt_ids, maxNewTokens: g.generated.count, stopAtEOS: false)
        #expect(out == g.generated)
    }

    /// The MTP head has no transformers reference (it ignores mtp.*): its
    /// wiring is checked by how often its draft for token t + 2 equals the
    /// main model's greedy prediction, teacher-forced on the model's own
    /// greedy text. Measured 2026-12-24 (M1 Pro): 72.6% on this prose prompt,
    /// 78.6% over three prompts (code 90.5%); a wrong wiring gives ~0 (an
    /// ungrouped hidden norm: 68.4% here).
    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen4 + qwen4_reference.py"))
    func mtpDraftsAgree() throws {
        let model = try Self.load()
        #expect(model.mtp != nil)
        let prompt = try loadTokenizer(directory: TestPaths.qwen4Int4).encode("The history of the printing press begins")
        let gen = try model.makeSession(maxContext: 160, maxChunk: 160)
            .generateGreedy(prompt: prompt, maxNewTokens: 96, stopAtEOS: false)
        let (main, draft) = try model.makeSession(maxContext: 160, maxChunk: 160).mtpAcceptance(prompt + gen)
        let range = (prompt.count - 1)..<main.count
        let rate = Double(range.filter { main[$0] == draft[$0] }.count) / Double(range.count)
        #expect(rate >= 0.7, "MTP draft agreement \(rate)")
    }

    /// Speculative decoding with the MTP head gives exactly the greedy
    /// tokens. Measured 2026-12-24 (M1 Pro, weights locked, 128 tokens):
    /// 21.6 -> 27.5 tok/s on this prompt (54 of 73 drafts accepted).
    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen4 + qwen4_reference.py"))
    func speculativeMatchesGreedy() throws {
        let model = try Self.load()
        let prompt = try loadTokenizer(directory: TestPaths.qwen4Int4).encode("The history of the printing press begins")
        let greedy = try model.makeSession(maxContext: 160).generateGreedy(prompt: prompt, maxNewTokens: 64, stopAtEOS: false)
        // Default draft vocabulary, all of it, and a tiny one (most drafts
        // rejected): the same tokens every time.
        for dv in [Session.defaultDraftVocabulary, nil, 512] {
            let s = try model.makeSession(maxContext: 160)
            let spec = try s.generateSpeculative(prompt: prompt, maxNewTokens: 64, stopAtEOS: false, draftVocabulary: dv)
            #expect(spec == greedy, "draft vocabulary \(String(describing: dv))")
            if dv != 512 {
                #expect(s.lastSpeculativeStats.accepted * 2 > s.lastSpeculativeStats.cycles, "\(s.lastSpeculativeStats)")
            }
        }
    }
}
