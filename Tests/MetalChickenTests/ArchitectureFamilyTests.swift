import Foundation
import Testing
@testable import MetalChicken

/// The family registry and the engine's capability check: every family
/// adapter's fixture parses to a description the engine runs; each switch
/// it cannot run yet is refused by name (by Model and the catalog); the
/// description's norm offset and names really drive the engine.
@Suite struct ArchitectureFamilyTests {
    static func fixture(_ name: String) -> URL { TestPaths.fixtures.appendingPathComponent("models/\(name)") }

    @Test func registry() throws {
        let types = ModelArchitecture.supportedFamilies.flatMap(\.modelTypes)
        #expect(Set(types).count == types.count, "a model_type in two families")
        for (name, family) in [("synthetic-mla", "DeepSeek-V3"), ("synthetic-int4", "DeepSeek-V3"),
                               ("synthetic-qwen4", "Qwen4"), ("synthetic-qwen4-int4", "Qwen4")] {
            let a = try ModelArchitecture.load(directory: Self.fixture(name))
            #expect(a.family == family && a.unsupportedFeatures.isEmpty, "\(name): \(a.unsupportedFeatures)")
            #expect(a.summary.contains("engine         supported"))
        }
        // An unknown family names the ones there are.
        do {
            _ = try ModelArchitecture.parse(json: Data(#"{"model_type": "llama"}"#.utf8))
            Issue.record("parsed an unknown family")
        } catch let e as ConfigError {
            #expect(e.description.contains("model_type 'llama'") && e.description.contains("Qwen4: qwen4_moe_text"))
        }
    }

    /// Each switch the engine cannot run yet is named, and Model refuses it.
    @Test func unsupportedSwitchesAreNamed() throws {
        let qwen = try ModelArchitecture.load(directory: Self.fixture("synthetic-qwen4"))
        let mla = try ModelArchitecture.load(directory: Self.fixture("synthetic-mla"))
        func attention(_ a: ModelArchitecture, _ change: (inout AttentionSpec) -> Void) -> ModelArchitecture {
            var a = a
            a.layers = a.layers.map { l in
                var l = l
                if case .attention(var s) = l.mixer { change(&s); l.mixer = .attention(s) }
                return l
            }
            return a
        }
        var otherRope = qwen.rope
        otherRope.theta *= 2
        var cases: [(ModelArchitecture, String)] = [
            (attention(qwen) { $0.qkvBias = true }, "attention q/k/v biases"),
            (attention(qwen) { $0.outputBias = true }, "attention output bias"),
            (attention(qwen) { $0.slidingWindow = 64 }, "sliding-window attention"),
            (attention(qwen) { $0.logitSoftcap = 50 }, "attention logit softcapping"),
            (attention(qwen) { $0.sinks = true }, "attention sinks"),
            (attention(qwen) { $0.qkNorm = false }, "attention without q/k norms"),
            (attention(qwen) { $0.outputGate = false }, "attention without an output gate"),
            (attention(qwen) { $0.rope = nil }, "attention layers without rope"),
            (attention(qwen) { $0.rope = otherRope }, "per-layer rope settings"),
        ]
        var q = qwen; q.activation = .geluTanh; cases.append((q, "activation gelu_pytorch_tanh"))
        q = qwen; q.mlpBias = true; cases.append((q, "FFN biases"))
        q = qwen; q.gatedFFN = false; cases.append((q, "ungated FFN"))
        q = qwen; q.embeddingScale = 8; cases.append((q, "scaled token embeddings"))
        q = qwen; q.finalLogitSoftcap = 30; cases.append((q, "final logit softcapping"))
        q = qwen; q.norm.placement = .sandwich; cases.append((q, "sandwich norm placement"))
        q = qwen; q.norm.kind = .layer; cases.append((q, "layer norms"))
        q = qwen; q.residual = .single; cases.append((q, "a single residual stream outside MLA models (no hyper-connections)"))
        q = qwen; q.layers[0].ffn = .dense(intermediateSize: 64); cases.append((q, "dense FFN layers outside MLA models"))
        var m = mla; m.norm.weightOffset = 1; cases.append((m, "(1 + w) norms with MLA"))
        m = mla; m.residual = .hyper(streams: 2, rank: 4)
        cases.append((m, "MLA layers alongside other mixers or with hyper-connections"))

        let ctx = try MetalContext()
        for (arch, reason) in cases {
            #expect(arch.unsupportedFeatures == [reason], "\(reason): \(arch.unsupportedFeatures)")
            let dir = arch.family == "Qwen4" ? Self.fixture("synthetic-qwen4") : Self.fixture("synthetic-mla")
            #expect {
                _ = try MetalChicken.Model(arch: arch, store: WeightStore(directory: dir), context: ctx)
            } throws: { e in
                (e as? ConfigError) == .unsupported(reason)
            }
        }
    }

    /// The catalog shows the engine's reasons.
    @Test func catalogNamesMissingSwitches() throws {
        let root = PrefixCacheTests.tempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = root.appendingPathComponent("biased")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: Self.fixture("synthetic-qwen4"), to: dir)
        try Data("{}".utf8).write(to: dir.appendingPathComponent("tokenizer.json"))
        let url = dir.appendingPathComponent("config.json")
        var config = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        config["attention_bias"] = true
        try JSONSerialization.data(withJSONObject: config).write(to: url)
        let c = ModelCatalog(huggingFaceCache: nil, modelsDirectories: [root], gpuBudget: 64 << 30)
        #expect(c.entries.first?.support.reason == "not supported yet: attention q/k/v biases, attention output bias")
    }

    /// The norm offset comes from the description (it was hard-coded): the
    /// same weights with offset 0 give other logits.
    @Test func normOffsetDrivesTheEngine() throws {
        let dir = Self.fixture("synthetic-qwen4")
        let arch = try ModelArchitecture.load(directory: dir)
        let ctx = try MetalContext()
        func logits(_ a: ModelArchitecture) throws -> [Float] {
            let model = try MetalChicken.Model(arch: a, store: WeightStore(directory: dir), context: ctx)
            return try model.makeSession(maxContext: 32).forward([1, 5, 9, 2])
        }
        var plain = arch
        plain.norm.weightOffset = 0
        let a = try logits(arch), b = try logits(plain)
        #expect(a.count == b.count && a != b)
        #expect(try logits(arch) == a)
    }

    @Test func weightRoots() {
        var n = WeightNames.standard
        n.roots = ["model.language_model.", "model."]
        #expect(n.root { $0 == "model.language_model.embed_tokens.weight" } == "model.language_model.")
        #expect(n.root { $0 == "model.embed_tokens.weight" } == "model.")
        #expect(n.root { _ in false } == "model.language_model.")
        #expect(n.layer("model.", 3) == "model.layers.3")
    }
}
