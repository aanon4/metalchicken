import Foundation
import Testing
@testable import MetalChicken

/// Qwen4-35B-A3B end to end against transformers
/// (tools/reference/qwen4_reference.py), each converted copy against its
/// own reference (transformers on that copy's weights dequantised): `int4`
/// (int4 experts, int8 n-gram table; Models/qwen4-35b-a3b/reference) and
/// `int4-linears` (`metalchicken convert .../int4 .../int4-linears --linears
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

    /// The copy cut to its first `layers` layers, with the indexer's budget
    /// replaced if given: links to its files beside an edited config.json.
    static func cut(_ c: Copy, layers n: Int, budget: Int? = nil, in dir: URL) throws -> URL {
        let fm = FileManager.default, out = dir.appendingPathComponent("cut-\(budget ?? 0)")
        try fm.createDirectory(at: out, withIntermediateDirectories: true)
        for f in try fm.contentsOfDirectory(atPath: c.directory.path) where f != "config.json" {
            try fm.createSymbolicLink(at: out.appendingPathComponent(f),
                                      withDestinationURL: c.directory.resolvingSymlinksInPath().appendingPathComponent(f))
        }
        let data = try Data(contentsOf: c.directory.appendingPathComponent("config.json"))
        var root = try #require(JSONSerialization.jsonObject(with: data) as? [String: Any])
        var text = root["text_config"] as? [String: Any] ?? root
        let all = try #require(text["num_hidden_layers"] as? Int)
        text["num_hidden_layers"] = n
        for (k, v) in text { if let list = v as? [Any], list.count == all { text[k] = Array(list[..<n]) } }
        if let budget { text["indexer_budget"] = budget }
        if root["text_config"] != nil { root["text_config"] = text } else { root = text }
        try JSONSerialization.data(withJSONObject: root).write(to: out.appendingPathComponent("config.json"))
        return out
    }

    /// Attention over selected keys on real weights: a prompt past the
    /// indexer's 2048-token budget (the transformers reference's 12 tokens
    /// select everything) through the first 4 layers, the last of which is
    /// the first attention layer, so every kernel gets the same input.
    /// Prefill over all keys at once and in 64-key blocks match the reference
    /// attention (measured 1.9e-6). Not the whole model: on this prompt it
    /// amplifies any rounding (~10x per 4 layers, whichever kernel changes).
    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen4 + qwen4_reference.py"), arguments: copies)
    func selectedKeysMatchReferenceAttention(_ c: Copy) throws {
        let names = ["Ada", "Boris", "Chen", "Dalia", "Emeka", "Farah", "Goran"], goods = ["lamps", "maps", "ropes", "seeds", "clocks"]
        let text = "A ledger of a market. " + (1...260).map { i in
            "On day \(i), \(names[i % 7]) sold \(i * 37 % 91 + 2) \(goods[i * 3 % 5]) to \(names[(i * 5 + 1) % 7])."
        }.joined(separator: " ") + " On day 261,"
        let ids = try loadTokenizer(directory: c.directory).encode(text)
        #expect(ids.count > 4000)
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("qwen4-cut-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: tmp) }
        let sparse = try Self.cut(c, layers: 4, in: tmp), dense = try Self.cut(c, layers: 4, budget: 1 << 20, in: tmp)
        func run(_ dir: URL, _ attention: KernelFamily, whole: Int) throws -> [Float] {
            var t = KernelTuning.builtIn(for: try MetalContext().info)
            t.numerics.attentionKernels = attention
            t.numerics.attentionWholeFrom = whole
            let model = try MetalChicken.Model(directory: dir, context: MetalContext(tuning: t))
            return try model.makeSession(maxContext: ids.count, maxChunk: 512).forward(ids)
        }
        let ref = try run(sparse, .reference, whole: 0), all = try run(dense, .reference, whole: 0)
        let effect = zip(ref, all).map { abs($0 - $1) }.max()!
        #expect(effect > 1e-3, "selection should matter: \(effect)")
        let blocks = try run(sparse, .fast, whole: 0), whole = try run(sparse, .fast, whole: 16)
        #expect(whole != blocks, "the whole-key kernels did not run")
        for (name, got) in [("blocks", blocks), ("whole", whole)] {
            let cmp = Comparison(got, ref, atol: 2e-5, rtol: 0)
            print("LOGITS Qwen4 \(c.folder) 4 layers, \(ids.count) tokens, \(name) vs reference attention: \(cmp) (selection: \(effect))")
            #expect(cmp.passed, "\(name): \(cmp)")
        }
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
