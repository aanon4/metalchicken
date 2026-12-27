import Foundation
import Testing
@testable import MetalChicken

/// Qwen4-35B-A3B end to end against transformers
/// (tools/reference/qwen4_reference.py), each converted copy against its
/// own reference (transformers on that copy's weights dequantised): `int4`
/// (int4 experts, int8 n-gram table; Models/qwen4-35b-a3b/reference) and
/// `int4-linears` (`chicken convert .../int4 .../int4-linears --linears
/// --head`: also attention, shared experts, DeltaNet, hyper reads, MTP and
/// head int4; reference-linears). Slow and needs ~45 GB of weights, so
/// opt-in: METALCHICKEN_SLOW_TESTS=1, plus the copies and references.
@Suite(.serialized) struct Qwen4ModelTests {
    struct Copy: Sendable, CustomTestStringConvertible {
        let folder, reference: String
        var directory: URL { TestPaths.models.appendingPathComponent("qwen4-35b-a3b/\(folder)") }
        var referenceDirectory: URL { TestPaths.models.appendingPathComponent("qwen4-35b-a3b/\(reference)") }
        var testDescription: String { folder }
        var available: Bool {
            FileManager.default.fileExists(atPath: directory.appendingPathComponent("model.safetensors.index.json").path)
                && FileManager.default.fileExists(atPath: referenceDirectory.appendingPathComponent("greedy.json").path)
        }
    }
    static let copies = [Copy(folder: "int4", reference: "reference"),
                         Copy(folder: "int4-linears", reference: "reference-linears")].filter(\.available)

    static var enabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && !copies.isEmpty
    }

    static func load(_ c: Copy) throws -> MetalChicken.Model {
        try MetalChicken.Model(directory: c.directory, context: MetalContext())
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen4 + qwen4_reference.py"), arguments: copies)
    func promptMatchesReference(_ c: Copy) throws {
        let ref = try ReferenceFixture(name: "qwen4", directory: c.referenceDirectory)
        let model = try Self.load(c)
        let ids = ref.inputIDs
        let s = try model.makeSession(maxContext: 64)
        let logits = try s.forward(ids)
        let expected = try ref.activation("logits").values
        // Measured max abs error 2.9e-5 (2026-12-23, M1 Pro).
        let cmp = Comparison(logits, expected, atol: 2e-4, rtol: 0)
        print("LOGITS Qwen4 \(c.folder): \(cmp)")
        #expect(cmp.passed, "Qwen4 \(c.folder) last-token logits: \(cmp)")
        #expect(argmax(logits) == argmax(expected))
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen4 + qwen4_reference.py"), arguments: copies)
    func greedyMatchesReference(_ c: Copy) throws {
        let g = try JSONDecoder().decode(GreedyReference.self,
            from: Data(contentsOf: c.referenceDirectory.appendingPathComponent("greedy.json")))
        let model = try Self.load(c)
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
    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen4 + qwen4_reference.py"), arguments: copies)
    func mtpDraftsAgree(_ c: Copy) throws {
        let model = try Self.load(c)
        #expect(model.mtp != nil)
        let prompt = try loadTokenizer(directory: c.directory).encode("The history of the printing press begins")
        let gen = try model.makeSession(maxContext: 160, maxChunk: 160)
            .generateGreedy(prompt: prompt, maxNewTokens: 96, stopAtEOS: false)
        let (main, draft) = try model.makeSession(maxContext: 160, maxChunk: 160).mtpAcceptance(prompt + gen)
        let range = (prompt.count - 1)..<main.count
        let rate = Double(range.filter { main[$0] == draft[$0] }.count) / Double(range.count)
        print("MTP Qwen4 \(c.folder): draft agreement \(rate)")
        // int4-linears (2026-12-27): 68.4%, its head and main model both
        // quantised further; the wiring check is the int4 copy's bar.
        #expect(rate >= (c.folder == "int4" ? 0.7 : 0.65), "MTP draft agreement \(rate)")
    }

    /// Speculative decoding with the MTP head gives exactly the greedy
    /// tokens. Measured 2026-12-24 (M1 Pro, weights locked, 128 tokens):
    /// 21.6 -> 27.5 tok/s on this prompt (54 of 73 drafts accepted).
    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen4 + qwen4_reference.py"), arguments: copies)
    func speculativeMatchesGreedy(_ c: Copy) throws {
        let model = try Self.load(c)
        let prompt = try loadTokenizer(directory: c.directory).encode("The history of the printing press begins")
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
