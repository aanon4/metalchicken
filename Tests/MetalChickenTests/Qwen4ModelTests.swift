import Foundation
import Testing
@testable import MetalChicken

/// Qwen4-35B-A3B end to end against transformers
/// (tools/reference/qwen4_reference.py), each converted copy against its
/// own reference (transformers on that copy's weights dequantised): `int4`
/// (int4 experts, int8 n-gram table; Models/qwen4-35b-a3b/reference) and
/// `int4-linears` (`metalchicken get qwen4-35b-a3b --format int4-linears`:
/// also attention, shared experts, DeltaNet, MTP and head int4, fitted
/// scales; reference-linears). Slow and needs ~45 GB of weights, so
/// opt-in: METALCHICKEN_SLOW_TESTS=1, plus the copies and references.
@Suite(.serialized) struct Qwen4ModelTests {
    struct Copy: Sendable, CustomTestStringConvertible {
        let folder, reference: String
        /// References for `promptMatchesReference`: folders in `reference` ("": itself).
        var prompts = [""]
        var directory: URL { TestPaths.models.appendingPathComponent("qwen4-35b-a3b/\(folder)") }
        var referenceDirectory: URL { TestPaths.models.appendingPathComponent("qwen4-35b-a3b/\(reference)") }
        var testDescription: String { folder }
        var available: Bool {
            FileManager.default.fileExists(atPath: directory.appendingPathComponent("model.safetensors.index.json").path)
                && prompts.allSatisfy { FileManager.default.fileExists(atPath: referenceDirectory.appendingPathComponent("\($0)/forward.safetensors").path) }
                && FileManager.default.fileExists(atPath: referenceDirectory.appendingPathComponent("greedy.json").path)
        }
    }
    static let copies = [Copy(folder: "int4", reference: "reference"),
                         // Its own prompt (which `greedy.json` continues) has two experts 9.5e-7 apart (layer 31).
                         // These: 9 and 20 tokens, for linear_lanes' tiles of 16 and of 32 rows.
                         Copy(folder: "int4-linears", reference: "reference-linears", prompts: ["monday", "bread"])].filter(\.available)

    static var enabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && !copies.isEmpty
    }

    /// Waits for the memory of the test before: macOS can take longer to let go
    /// of a model than the 5 s that loading waits.
    static func load(_ c: Copy) throws -> MetalChicken.Model {
        for _ in 0..<8 {
            do { return try MetalChicken.Model(directory: c.directory, context: MetalContext.accurate()) }
            catch MetalChickenError.outOfMemory { continue }
        }
        return try MetalChicken.Model(directory: c.directory, context: MetalContext.accurate())
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh qwen4 + qwen4_reference.py"), arguments: copies)
    func promptMatchesReference(_ c: Copy) throws {
        let model = try Self.load(c)
        for prompt in c.prompts {
            let ref = try ReferenceFixture(name: "qwen4", directory: c.referenceDirectory.appendingPathComponent(prompt))
            // Where the last chosen and the first refused expert are closer, rounding
            // picks one, and the logits move by ~0.01 whichever kernel is right.
            let gap = try (0..<model.arch.layers.count).map { try Self.closestChoice(ref, layer: $0) }.min()!
            try #require(gap >= 5e-5, "\(c.referenceDirectory.path)/\(prompt): expert choices \(gap) apart: take another prompt")
            let s = try model.makeSession(maxContext: 64)
            let logits = try s.forward(ref.inputIDs)
            let expected = try ref.activation("logits").values
            // Measured max abs error 2.9e-5 (2026-12-23, M1 Pro).
            let cmp = Comparison(logits, expected, atol: 2e-4, rtol: 0)
            print("LOGITS Qwen4 \(c.folder) \(prompt) (\(ref.inputIDs.count) tokens): \(cmp)")
            #expect(cmp.passed, "Qwen4 \(c.folder) \(prompt) last-token logits: \(cmp)")
            #expect(argmax(logits) == argmax(expected))
        }
    }

    /// The least distance between the scores of the last expert chosen and the first refused.
    static func closestChoice(_ ref: ReferenceFixture, layer: Int) throws -> Float {
        let scores = try ref.activation("layers.\(layer).router.logits"), experts = scores.cols
        let k = try ref.activation("layers.\(layer).router.weights").cols
        return stride(from: 0, to: scores.values.count, by: experts).map { t in
            let best = scores.values[t..<(t + experts)].sorted(by: >)
            return best[k - 1] - best[k]
        }.min()!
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
            var t = try MetalContext.accurate().tuning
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
        // int4-linears: 68.4% with the largest value's scales, 72.6% fitted
        // (2026-12-29); the wiring check is the int4 copy's bar.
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

    /// The hyper-connections' weights in 16 bits are let go where all reads are in 8 bits, and pieces of any size then
    /// run no kernel that takes them; of the draft model's tables only the ids it scores stay.
    @Test(.enabled(if: enabled && hasNeuralAccelerators, "set METALCHICKEN_SLOW_TESTS=1; needs an apple10 GPU"), arguments: copies)
    func unreadWeightsAreLetGo(_ c: Copy) throws {
        let folder = c.directory.resolvingSymlinksInPath().deletingLastPathComponent().appendingPathComponent(BlockDraft.folder)
        guard c.folder == "int4-linears", FileManager.default.fileExists(atPath: folder.path) else { return }
        let ctx = try MetalContext()
        guard ctx.tuning.numerics.int8Hyper else { return }
        let model = try MetalChicken.Model(directory: c.directory, context: ctx, draft: folder), w = model.weights, d = model.blockDraft!.weights
        func size(_ w: ModelWeights, _ names: (String) -> Bool) throws -> Int {
            try w.store.tensorNames.filter(names).reduce(0) { try $0 + w.store.info($1).byteCount }
        }
        let files = w.store.files.filter { w.gpuFileNames.contains($0.url.lastPathComponent) && ModelWeights.staysInMemory($0) }.reduce(0) { $0 + $1.mappedByteCount }
        let hyper = try size(w) { HyperWeights.isProjection($0) && !$0.hasPrefix("mtp.") }, slack = 400 * 16384
        #expect(hyper > 600_000_000 && abs(files + (w.narrowed?.length ?? 0) - hyper - w.keptBytes) < slack)
        let tables = try size(d) { $0.hasSuffix("_codebook") }, rows = BlockDraft.defaultVocabulary * model.blockDraft!.spec.selectorRank * 2 * 2
        #expect(abs(d.store.files[0].mappedByteCount - tables + rows - d.keptBytes) < slack)
        let s = try model.makeSession(maxContext: 256, maxWindow: 1)
        for n in [1, 9, 20, 31, 32, 100] { _ = try s.forward((0..<n).map { 1000 + $0 }) }
        let used = model.ops.pipelineNames.filter { $0.hasPrefix("hc_") }
        #expect(used.contains("hc_down_decode_bf16_int8") && used.contains { $0.hasPrefix("hc_down_int8") })
        #expect(!used.contains { $0.hasPrefix("hc_mix") || $0.hasPrefix("hc_down_inject") || $0.hasPrefix("hc_up_mix_tensor") || $0.hasSuffix("_bf16_bf16") }, "\(used)")
    }

    /// The rows its draft model reads: the same from a chunk (whose hyper-connection reads would leave
    /// only 16-bit rows) as from single tokens. The fixtures' layers are too narrow for that.
    @Test(.enabled(if: enabled && hasNeuralAccelerators, "set METALCHICKEN_SLOW_TESTS=1; needs an apple10 GPU"), arguments: copies)
    func draftRowsFromChunks(_ c: Copy) throws {
        let folder = c.directory.resolvingSymlinksInPath().deletingLastPathComponent().appendingPathComponent(BlockDraft.folder)
        guard c.folder == "int4-linears", FileManager.default.fileExists(atPath: folder.path) else { return }
        let model = try MetalChicken.Model(directory: c.directory, context: MetalContext.accurate(), draft: folder), spec = model.blockDraft!.spec
        let text = "The locks of the old canal were built by hand, and each of them took a crew of forty most of a year. "
        let tokens = Array(try loadTokenizer(directory: c.directory).encode((0..<12).map { "\($0 + 1). " + ($0 % 3 == 1 ? text.uppercased() : text) }.joined()).prefix(300))
        try #require(tokens.count == 300)
        #expect(spec.reads.contains { model.layers[$0.layer].mixers[0].mixer.readsOnlySplit(model.ops, rows: tokens.count) })
        func rows(_ chunk: Int) throws -> [Float] {
            let batch = try model.makeBatch(maxRows: 320, maxContext: 320, maxWindow: 1), width = spec.reads.count * spec.hidden
            try batch.useBlockDraft()
            let s = try model.makeSession(maxContext: 320, maxWindow: 1, batch: batch)
            return try stride(from: 0, to: tokens.count, by: chunk).flatMap { at in
                let piece = Array(tokens[at..<min(at + chunk, tokens.count)])
                _ = try s.forward(piece)
                return batch.blockDraft!.read.floats(count: piece.count * width)
            }
        }
        let chunk = try rows(tokens.count), single = try rows(1)
        // The first 50 tokens: from the 64th on this text has near-tied experts, which rounding decides.
        let width = spec.reads.count * spec.hidden
        let errors = (0..<50).map { t in
            let r = t * width..<(t + 1) * width
            let e = zip(chunk[r], single[r]).reduce(0.0) { $0 + pow(Double($1.0 - $1.1), 2) }, size = single[r].reduce(0.0) { $0 + pow(Double($1), 2) }
            return (e / size).squareRoot()
        }
        print("DRAFT ROWS of a chunk: relative error at most \(errors.max()!)")
        #expect(errors.max()! < 1e-3)
    }
}
