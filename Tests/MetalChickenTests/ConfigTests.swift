import Foundation
import Testing
@testable import MetalChicken

@Suite struct ConfigTests {
    func mla(_ a: ModelArchitecture) -> MLASpec {
        guard let m = a.mla else { fatalError() }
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
        #expect(a.layers[1...].allSatisfy { $0.ffn?.isMoE == true })
        let e = try #require(moe(a, layer: 1))
        #expect(e.numRoutedExperts == 4 && e.topK == 1 && e.numSharedExperts == 1)
        #expect(e.expertIntermediateSize == 128)
        #expect(e.router == RouterSpec(scoring: .sigmoid, usesCorrectionBias: true, normalizeTopK: true,
                                       routedScalingFactor: 2.5, numGroups: 1, topKGroups: 1))
        #expect(a.bosTokenID == 1000 && a.eosTokenIDs == [1001])
        #expect(a.rmsNormEps == 1e-6)
    }

    /// Generation stops on generation_config.json's EOS IDs too (Qwen4 ends
    /// chat turns with <|im_end|>, absent from config.json); the n-gram reset
    /// token stays config.json's.
    @Test func generationConfigAddsStopTokens() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.copyItem(at: TestPaths.fixtures.appendingPathComponent("configs/qwen4-35b-a3b.json"),
                                         to: dir.appendingPathComponent("config.json"))
        #expect(try ModelArchitecture.load(directory: dir).eosTokenIDs == [248044])
        try Data(#"{"bos_token_id": 248044, "eos_token_id": [248046, 248044]}"#.utf8)
            .write(to: dir.appendingPathComponent("generation_config.json"))
        let a = try ModelArchitecture.load(directory: dir)
        #expect(a.eosTokenIDs == [248044, 248046])
        #expect(a.ngram?.resetTokenID == 248044)
    }

    @Test func qwen4NestedTextConfig() throws {
        let a = try ModelArchitecture.load(contentsOf: TestPaths.config("qwen4-35b-a3b"))
        #expect(a.wrapperModelType == "qwen4_moe" && a.modelType == "qwen4_moe_text")
        #expect(a.numLayers == 40 && a.hiddenSize == 2048 && a.vocabSize == 248320)
        #expect(a.residual == .hyper(streams: 4, rank: 256) && a.norm.weightOffset == 1)
        // 10 x (3 DeltaNet + 1 attention).
        let kinds = a.layers.map { l -> Character in if case .gatedDeltaNet = l.mixer { "L" } else { "A" } }
        #expect(String(kinds) == String(repeating: "LLLA", count: 10))
        guard case .gatedDeltaNet(let d) = a.layers[0].mixer, case .attention(let at) = a.layers[3].mixer,
              let ix = at.indexer, case .moe(let e) = a.layers[0].ffn else { Issue.record("layer kinds"); return }
        #expect(d == GatedDeltaNetSpec(numKeyHeads: 16, numValueHeads: 32, keyHeadDim: 128, valueHeadDim: 128, convKernel: 4))
        #expect(d.convDim == 8192)
        #expect(at.numHeads == 16 && at.numKVHeads == 2 && at.headDim == 256 && at.outputGate)
        #expect(ix == IndexerSpec(numHeads: 4, numKVHeads: 1, headDim: 128, compressRatio: 4, budget: 2048))
        #expect(a.rope == RopeSpec(theta: 10_000_000, dim: 64, interleaved: false, kind: .standard))
        #expect(e.numRoutedExperts == 256 && e.topK == 8 && e.expertIntermediateSize == 512)
        #expect(e.sharedExpertGate && e.sharedIntermediateSize == 512 && e.router.scoring == .softmax)
        let g = try #require(a.ngram)
        #expect(g.layer == 1 && g.ngramSize == 3 && g.heads == 16 && g.headDim == 128 && g.tableShards == 128)
        #expect(g.convKernel == 4 && g.convDilation == 3 && g.resetTokenID == 248044)
        let m = try #require(a.mtp)
        #expect(m.numLayers == 1 && m.mixers == [a.layers[3].mixer])
        #expect(a.eosTokenIDs == [248044] && a.maxPositionEmbeddings == 1_048_576)
        #expect(a.mla == nil && !a.isDeepseekShaped)
        #expect(a.summary.contains("Gated DeltaNet"))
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
        #expect(a.layers.filter { $0.ffn?.isMoE == true }.count == 60)
        let e = try #require(moe(a, layer: 1))
        #expect(e.numRoutedExperts == 384 && e.topK == 8 && e.expertIntermediateSize == 2048)
        #expect(a.quantMethod == "compressed-tensors")
        guard case .int4Grouped(let group, let ignore, _, _) = a.quantization else {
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
        let unknown = #"{"model_type": "falcon", "hidden_size": 8}"#
        #expect {
            try ModelArchitecture.parse(json: Data(unknown.utf8))
        } throws: { e in
            guard case ConfigError.unsupported(let m) = e else { return false }
            return m.hasPrefix("model_type 'falcon' (no recipe; supported: ")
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
