import Foundation
import Testing
@testable import MetalChicken

/// Checks the reference fixtures against straightforward CPU maths on weights
/// read by our loader. This validates the loader, the harness, and our reading
/// of the transformers conventions (Linear layout, RMSNorm, tying) before any
/// GPU kernel is compared against the same fixtures in milestone 3.
@Suite struct ReferenceHarnessTests {
    struct Model: Sendable {
        let name: String
        let weights: URL
        let available: Bool
    }

    static let models = [
        Model(name: "synthetic-mla", weights: TestPaths.syntheticModel, available: true),
        Model(name: "tinydeepseekv3-3m", weights: TestPaths.tinyModel, available: TestPaths.hasTinyModel),
        // synthetic-mla with int4 routed experts (Kimi K2.6's format).
        Model(name: "synthetic-int4", weights: TestPaths.fixtures.appendingPathComponent("models/synthetic-int4"),
              available: true),
        // DeepSeek-V2: softmax routers, group_limited_greedy with a q LoRA, and greedy with YaRN.
        Model(name: "synthetic-deepseek-v2",
              weights: TestPaths.fixtures.appendingPathComponent("models/synthetic-deepseek-v2"), available: true),
        Model(name: "synthetic-deepseek-v2-lite",
              weights: TestPaths.fixtures.appendingPathComponent("models/synthetic-deepseek-v2-lite"), available: true),
    ]

    /// Models run end to end (whole-model tests): the MLA models, the
    /// hyper-connection Qwen4 fixtures and the Llama-shaped dense family.
    static let endToEndModels = models + [
        Model(name: Qwen4ReferenceTests.name, weights: Qwen4ReferenceTests.weights, available: true),
        // Heads wide enough for attention/attend_step.
        Model(name: "synthetic-qwen4-wide", weights: TestPaths.fixtures.appendingPathComponent("models/synthetic-qwen4-wide"), available: true),
        Model(name: "synthetic-qwen4-int4", weights: TestPaths.fixtures.appendingPathComponent("models/synthetic-qwen4-int4"),
              available: true),
        // Every Linear int4 (DeltaNet's qkv / z / out, attention, shared experts, MTP) and the head.
        Model(name: "synthetic-qwen4-linears-int4",
              weights: TestPaths.fixtures.appendingPathComponent("models/synthetic-qwen4-linears-int4"), available: true),
    ] + denseModels

    /// Random dense models built with transformers' Llama, Qwen2, Qwen3,
    /// Mistral and Gemma 3 classes (make_fixtures.py dense_family_model;
    /// Mistral with a window of 5 on every layer, Qwen2 windowed on layers
    /// 1-2, Gemma 3 with sandwich norms and per-layer rope), and the
    /// first two with every Linear and the head int4 (quantize_int4.py
    /// --linears --head).
    static let denseModels = ["synthetic-llama", "synthetic-qwen2", "synthetic-qwen3", "synthetic-mistral",
                              "synthetic-qwen2-window", "synthetic-gemma3", "synthetic-mixtral",
                              "synthetic-qwen3-moe", "synthetic-qwen2-moe", "synthetic-mixtral-int4",
                              "synthetic-qwen2-moe-int4", "synthetic-llama-int4",
                              "synthetic-qwen2-int4", "synthetic-gpt-oss", "synthetic-gpt-oss-mxfp4", "synthetic-granite",
                              "synthetic-granite-moe", "synthetic-granite-moe-int4", "synthetic-bamba",
                              "synthetic-falcon-h1", "synthetic-falcon-h1-gate", "synthetic-nemotron-h", "synthetic-nemotron-h-moe", "synthetic-nemotron-h-latent", "synthetic-nemotron-h-moe-int4", "synthetic-olmo2", "synthetic-phi3", "synthetic-phi3-longrope",
                              "synthetic-starcoder2", "synthetic-glm", "synthetic-glm4",
                              "synthetic-llama-mlp-bias", "synthetic-cohere", "synthetic-qwen3_5",
                              "synthetic-qwen3_5-moe", "synthetic-qwen3_5-int4", "synthetic-muse-glimmer",
                              "synthetic-muse-glimmer-int4", "synthetic-dory2", "synthetic-dory2-int4"].map {
        Model(name: $0, weights: TestPaths.fixtures.appendingPathComponent("models/\($0)"), available: true)
    }

    @Test(arguments: models)
    func embeddingNormsAndHead(_ model: Model) throws {
        try #require(model.available, "model weights not downloaded")
        let arch = try ModelArchitecture.load(contentsOf: model.weights.appendingPathComponent("config.json"))
        let w = try WeightStore(directory: model.weights)
        let ref = try ReferenceFixture(model.name)
        let ids = ref.inputIDs
        let h = arch.hiddenSize, t = ids.count

        // Embedding lookup.
        let table = try w.floats("model.embed_tokens.weight")
        let embed = ids.flatMap { table[($0 * h)..<($0 * h + h)] }
        expectClose(embed, try ref.activation("embed").values, atol: 0, rtol: 0, "embed")

        // Every layer: input RMSNorm, post-attention RMSNorm, and the residual
        // sum layer.output = layer.input + attn_out + ffn_out.
        for i in 0..<arch.numLayers {
            let p = "layers.\(i)"
            let x = try ref.activation("\(p).input").values
            let n1 = rmsNorm(x, rows: t, dim: h, try w.floats("model.\(p).input_layernorm.weight"), eps: arch.rmsNormEps)
            expectClose(n1, try ref.activation("\(p).attn_norm").values, atol: 1e-5, rtol: 1e-5, "\(p) attn_norm")

            let attn = try ref.activation("\(p).attn_out").values
            let mid = zip(x, attn).map(+)
            let n2 = rmsNorm(mid, rows: t, dim: h, try w.floats("model.\(p).post_attention_layernorm.weight"),
                             eps: arch.rmsNormEps)
            expectClose(n2, try ref.activation("\(p).ffn_norm").values, atol: 1e-5, rtol: 1e-5, "\(p) ffn_norm")

            let out = zip(mid, try ref.activation("\(p).ffn_out").values).map(+)
            expectClose(out, try ref.activation("\(p).output").values, atol: 1e-5, rtol: 1e-5, "\(p) residual")
        }

        // First MLA projection of layer 0: kv_a_proj_with_mqa(attn_norm), checking
        // the [out, in] weight layout. Width = kv_lora + rope.
        guard let mla = arch.mla else { Issue.record("expected MLA"); return }
        let n0 = try ref.activation("layers.0.attn_norm").values
        let kvA = linear(n0, rows: t, inDim: h, try w.floats("model.layers.0.self_attn.kv_a_proj_with_mqa.weight"),
                         outDim: mla.kvCacheEntryWidth)
        expectClose(kvA, try ref.activation("layers.0.self_attn.kv_a_proj_with_mqa").values,
                    atol: 1e-5, rtol: 1e-4, "kv_a_proj")

        // LM head (tied to the embedding when configured).
        let headName = arch.tieWordEmbeddings ? "model.embed_tokens.weight" : "lm_head.weight"
        let logits = linear(try ref.activation("final_norm").values, rows: t, inDim: h,
                            try w.floats(headName), outDim: arch.vocabSize)
        expectClose(logits, try ref.activation("logits").values, atol: 1e-4, rtol: 1e-4, "logits")
    }

    @Test func routerFixtureIsCanonical() throws {
        let ref = try ReferenceFixture("synthetic-mla")
        let idx = try ref.activation("layers.1.router.indices")
        #expect(idx.cols == 2 && idx.rows == ref.inputIDs.count)
        for r in 0..<idx.rows {
            let a = idx.values[r * 2], b = idx.values[r * 2 + 1]
            #expect(a < b)  // sorted by expert index, distinct
            // n_group 2, topk_group 1: both experts come from the same group of 4.
            #expect(Int(a) / 4 == Int(b) / 4)
        }
    }
}
