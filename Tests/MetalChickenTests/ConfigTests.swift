import Foundation
import Testing
@testable import MetalChicken

@Suite struct ConfigTests {
    func mla(_ a: ModelArchitecture) -> MLASpec {
        guard case .mla(let m) = a.attention else { fatalError() }
        return m
    }
    func moe(_ a: ModelArchitecture, layer: Int) -> MoESpec? {
        if case .moe(let m) = a.layers[layer].ffn { return m }
        return nil
    }

    @Test func tinyDeepseek() throws {
        let a = try ModelArchitecture.load(contentsOf: TestPaths.config("tinydeepseekv3-3m"))
        #expect(a.modelType == "deepseek_v3")
        #expect(a.wrapperModelType == nil)
        #expect(a.hiddenSize == 216 && a.vocabSize == 1024 && a.numLayers == 5)
        #expect(a.tieWordEmbeddings)
        let m = mla(a)
        #expect(m.numHeads == 8 && m.qLoraRank == 64 && m.kvLoraRank == 64)
        #expect(m.qkNopeHeadDim == 16 && m.qkRopeHeadDim == 16 && m.vHeadDim == 32)
        #expect(m.kvCacheEntryWidth == 80)
        #expect(a.rope == RopeSpec(theta: 10000, dim: 16, interleaved: true, kind: .standard))
        #expect(a.layers[0].ffn == .dense(intermediateSize: 432))
        #expect(a.layers[1...].allSatisfy { $0.ffn.isMoE })
        let e = try #require(moe(a, layer: 1))
        #expect(e.numRoutedExperts == 4 && e.topK == 1 && e.numSharedExperts == 1)
        #expect(e.expertIntermediateSize == 128)
        #expect(e.router == RouterSpec(scoring: .sigmoid, usesCorrectionBias: true, normalizeTopK: true,
                                       routedScalingFactor: 2.5, numGroups: 1, topKGroups: 1))
        #expect(a.bosTokenID == 1000 && a.eosTokenIDs == [1001])
        #expect(a.rmsNormEps == 1e-6)
    }

    @Test func moonlightHasNoQueryCompression() throws {
        let a = try ModelArchitecture.load(contentsOf: TestPaths.config("moonlight-16b-a3b"))
        #expect(a.numLayers == 27 && a.hiddenSize == 2048 && a.vocabSize == 163840)
        #expect(!a.tieWordEmbeddings)
        let m = mla(a)
        #expect(m.qLoraRank == nil)
        #expect(m.numHeads == 16 && m.kvLoraRank == 512 && m.kvCacheEntryWidth == 576)
        #expect(a.rope.theta == 50000 && a.rope.kind == .standard)
        #expect(a.layers[0].ffn == .dense(intermediateSize: 11264))
        let e = try #require(moe(a, layer: 26))
        #expect(e.numRoutedExperts == 64 && e.topK == 6 && e.numSharedExperts == 2)
        #expect(e.sharedIntermediateSize == 2 * 1408)
        #expect(e.router.routedScalingFactor == 2.446)
        #expect(a.storedDType == "bfloat16")
        #expect(abs(m.softmaxScale - Float(1 / 192.0.squareRoot())) < 1e-7)
    }

    @Test func kimiK26NestedTextConfig() throws {
        let a = try ModelArchitecture.load(contentsOf: TestPaths.config("kimi-k2.6"))
        #expect(a.wrapperModelType == "kimi_k25")
        #expect(a.modelType == "kimi_k2")
        #expect(a.numLayers == 61 && a.hiddenSize == 7168)
        #expect(a.eosTokenIDs == [163586] && a.padTokenID == 163839)
        let m = mla(a)
        #expect(m.numHeads == 64 && m.qLoraRank == 1536 && m.qkHeadDim == 192 && m.vHeadDim == 128)
        #expect(a.layers.filter { $0.ffn.isMoE }.count == 60)
        let e = try #require(moe(a, layer: 1))
        #expect(e.numRoutedExperts == 384 && e.topK == 8 && e.expertIntermediateSize == 2048)
        #expect(a.quantMethod == "compressed-tensors")
        guard case .int4Grouped(let group, let ignore) = a.quantization else {
            Issue.record("expected int4: \(String(describing: a.quantization))"); return
        }
        #expect(group == 32 && ignore.contains("re:.*shared_experts.*"))
        guard case .yarn(let y) = a.rope.kind else { Issue.record("expected yarn"); return }
        #expect(y.factor == 64 && y.originalMaxPositionEmbeddings == 4096)
        #expect(y.betaFast == 32 && y.attentionFactor == 1)
        let mscale = 0.1 * log(64.0) + 1
        #expect(abs(Double(m.softmaxScale) - mscale * mscale / 192.0.squareRoot()) < 1e-6)
    }

    @Test func kimiK2InstructYarn() throws {
        let a = try ModelArchitecture.load(contentsOf: TestPaths.config("kimi-k2-instruct"))
        #expect(a.quantMethod == "fp8")
        #expect(a.quantization == .unsupported("fp8"))
        guard case .yarn(let y) = a.rope.kind else { Issue.record("expected yarn"); return }
        #expect(y.factor == 32 && y.betaFast == 1)
    }

    @Test func rejectsUnknownModelsAndMissingFields() throws {
        let unknown = #"{"model_type": "llama", "hidden_size": 8}"#
        #expect(throws: ConfigError.unsupported("model_type 'llama'")) {
            try ModelArchitecture.parse(json: Data(unknown.utf8))
        }
        var cfg = try JSONSerialization.jsonObject(
            with: Data(contentsOf: TestPaths.config("tinydeepseekv3-3m"))) as! [String: Any]
        cfg.removeValue(forKey: "kv_lora_rank")
        #expect(throws: ConfigError.missingField("kv_lora_rank")) {
            try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: cfg))
        }
        cfg["kv_lora_rank"] = "64"
        #expect(throws: ConfigError.badField("kv_lora_rank")) {
            try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: cfg))
        }
    }

    /// Rope inverse frequencies and attention scale against transformers.
    @Test(arguments: [
        ("tinydeepseekv3-3m", TestPaths.config("tinydeepseekv3-3m")),
        ("synthetic-mla", TestPaths.syntheticModel.appendingPathComponent("config.json")),
    ])
    func ropeMatchesReference(name: String, config: URL) throws {
        let a = try ModelArchitecture.load(contentsOf: config)
        let ref = try ReferenceFixture(name)
        let expected = try ref.activation("rope.inv_freq").values
        expectClose(a.rope.inverseFrequencies().map(Float.init), expected, atol: 0, rtol: 2e-6, "\(name) inv_freq")
        #expect(abs(a.rope.attentionFactor - ref.double("rope_attention_scaling")) < 1e-9)
        #expect(abs(Double(mla(a).softmaxScale) - ref.double("attention_scaling")) < 1e-7)
    }

    @Test func syntheticModelConfig() throws {
        let a = try ModelArchitecture.load(contentsOf: TestPaths.syntheticModel.appendingPathComponent("config.json"))
        #expect(mla(a).qLoraRank == nil)
        let e = try #require(moe(a, layer: 1))
        #expect(e.router.numGroups == 2 && e.router.topKGroups == 1 && e.topK == 2)
        guard case .yarn(let y) = a.rope.kind else { Issue.record("expected yarn"); return }
        #expect(y.factor == 4)
    }
}
