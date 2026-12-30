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
                               ("synthetic-qwen4", "Qwen4"), ("synthetic-qwen4-int4", "Qwen4"),
                               ("synthetic-llama", "Llama"), ("synthetic-qwen2", "Llama"), ("synthetic-qwen3", "Llama"),
                               ("synthetic-granite", "Granite hybrid"), ("synthetic-bamba", "Bamba"),
                               ("synthetic-falcon-h1", "Falcon-H1"), ("synthetic-nemotron-h", "Nemotron-H"), ("synthetic-nemotron-h-moe", "Nemotron-H"),
                               ("synthetic-nemotron-h-latent", "Nemotron-H"),
                               ("synthetic-olmo2", "Llama"), ("synthetic-phi3", "Llama"), ("synthetic-phi3-longrope", "Llama"), ("synthetic-starcoder2", "Llama"),
                               ("synthetic-glm", "Llama"), ("synthetic-glm4", "Llama"), ("synthetic-cohere", "Llama"),
                               ("synthetic-deepseek-v2", "DeepSeek-V2"), ("synthetic-deepseek-v2-lite", "DeepSeek-V2"),
                               ("synthetic-qwen3_5", "Qwen3.5"), ("synthetic-qwen3_5-moe", "Qwen3.5")] {
            let a = try ModelArchitecture.load(directory: Self.fixture(name))
            #expect(a.family == family && a.unsupportedFeatures.isEmpty, "\(name): \(a.unsupportedFeatures)")
            #expect(a.summary.contains("engine         supported"))
        }
        // An unknown family names the ones there are.
        do {
            _ = try ModelArchitecture.parse(json: Data(#"{"model_type": "falcon"}"#.utf8))
            Issue.record("parsed an unknown family")
        } catch let e as ConfigError {
            #expect(e.description.contains("model_type 'falcon'") && e.description.contains("Qwen4: qwen4_moe_text")
                    && e.description.contains("Llama: ") && e.description.contains("mistral"))
        }
    }

    /// Each switch the engine cannot run yet is named, and Model refuses it.
    @Test func unsupportedSwitchesAreNamed() throws {
        let qwen = try ModelArchitecture.load(directory: Self.fixture("synthetic-qwen4"))
        let mla = try ModelArchitecture.load(directory: Self.fixture("synthetic-mla"))
        let llama = try ModelArchitecture.load(directory: Self.fixture("synthetic-llama"))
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
            (attention(qwen) { $0.slidingWindow = 64 }, "sliding-window attention with an indexer"),
            (attention(qwen) { $0.logitSoftcap = 50 }, "attention logit softcapping"),
            (attention(qwen) { $0.sinks = true }, "attention sinks with MLA or hyper-connections"),
            (attention(qwen) { $0.qkNorm = false }, "attention output gate without q/k norms"),
            (attention(qwen) { $0.rope = nil }, "attention layers without rope with hyper-connections"),
            (attention(qwen) { $0.rope = otherRope }, "per-layer rope settings"),
        ]
        var q = qwen; q.activation = .geluTanh
        cases.append((q, "activation gelu_pytorch_tanh in experts; activation gelu_pytorch_tanh with hyper-connections"))
        q = qwen; q.activation = .gelu; cases.append((q, "activation gelu; activation gelu in experts; activation gelu with hyper-connections"))
        q = qwen; q.mlpBias = true; cases.append((q, "FFN biases with MLA, hyper-connections or experts"))
        q = qwen; q.gatedFFN = false; cases.append((q, "ungated FFN with MLA or hyper-connections"))
        q = qwen; q.embeddingScale = 8; cases.append((q, "scaled token embeddings with hyper-connections"))
        q = qwen; q.finalLogitSoftcap = 30; cases.append((q, "final logit softcapping with an MTP head"))
        // Muse Glimmer's switches are checked on one stream only.
        q = qwen; q.embeddingNorm = true
        cases.append((q, "embedding norm or separate output-norm eps / final-norm offset with MLA or hyper-connections"))
        cases.append((attention(qwen) { $0.gateProjection = true }, "attention gate projection with hyper-connections"))
        q = qwen; q.norm.placement = .sandwich; cases.append((q, "sandwich norm placement with hyper-connections"))
        q = qwen; q.norm.placement = .post
        cases.append((q, "post norm placement outside one-stream classic layers; post norm placement with hyper-connections"))
        q = qwen; q.norm.kind = .layer
        cases.append((q, "layer norms outside one-stream pre-norm layers; layer norms with q / k norms"))
        var l = llama; l.norm.placement = .sandwich; cases.append((l, "sandwich norms without their names"))
        q = qwen
        q.rope.kind = .yarn(YarnSpec(factor: 2, originalMaxPositionEmbeddings: 64, betaFast: 32, betaSlow: 1, mscale: 0,
                                     mscaleAllDim: 0, attentionFactor: 1, truncate: true))
        q = attention(q) { $0.rope = q.rope }
        // (The MTP head's attention keeps the old rope: per-layer settings too.)
        cases.append((q, "YaRN rope with hyper-connections; per-layer rope settings"))
        func moe(_ a: ModelArchitecture, _ change: (inout MoESpec) -> Void) -> ModelArchitecture {
            var a = a
            a.layers = a.layers.map { l in
                var l = l
                if case .moe(var s) = l.ffn { change(&s); l.ffn = .moe(s) }
                return l
            }
            return a
        }
        cases.append((moe(qwen) { $0.expertBias = true },
                      "expert biases, clamped, ungated or latent experts or router logit bias with hyper-connections"))
        cases.append((moe(mla) { $0.expertActivation = .clampedSwiGLU(alpha: 1.702, limit: 7) },
                      "expert biases, clamped, ungated or latent experts or router logit bias with MLA"))
        cases.append((moe(mla) { $0.router.logitBias = true },
                      "router logit bias with sigmoid scoring; expert biases, clamped, ungated or latent experts or router logit bias with MLA"))
        var m = mla; m.norm.weightOffset = 1; cases.append((m, "(1 + w) norms with MLA"))
        m = mla; m.residual = .hyper(streams: 2, rank: 4)
        cases.append((m, "MLA layers alongside other mixers or with hyper-connections"))
        m = mla
        m.rope.kind = .llama3(Llama3RopeSpec(factor: 8, lowFreqFactor: 1, highFreqFactor: 4, originalMaxPositionEmbeddings: 32))
        cases.append((m, "llama3 rope with MLA"))
        m = mla; m.embeddingScale = 4; cases.append((m, "scaled token embeddings with MLA"))
        m = mla; m.norm.placement = .sandwich; cases.append((m, "sandwich norm placement with MLA"))
        m = mla; m.residualScale = 0.5; cases.append((m, "residual or logit multipliers with MLA"))
        m = mla; m.logitScale = 0.5; cases.append((m, "residual or logit multipliers with MLA"))
        // Nemotron-H MoE: relu2 experts need the relu2 dense activation they share.
        var n = try ModelArchitecture.load(directory: Self.fixture("synthetic-nemotron-h-moe"))
        n.activation = .silu
        cases.append((n, "ungated relu2 experts with dense activation silu"))
        // Granite: a dt clamp (transformers clamps in prefill only), Mamba2 with
        // hyper-connections.
        let granite = try ModelArchitecture.load(directory: Self.fixture("synthetic-granite"))
        var g = granite
        g.layers = g.layers.map { l in
            var l = l
            if case .mamba2(var s) = l.mixer { s.timeStepMax = 10; l.mixer = .mamba2(s) }
            return l
        }
        cases.append((g, "Mamba2 time_step_limit"))
        g = granite; g.residual = .hyper(streams: 2, rank: 4)
        cases.append((g, "scaled token embeddings with hyper-connections; residual or logit multipliers with hyper-connections; "
            + "Mamba2 with hyper-connections; "
            + "attention layers without rope with hyper-connections"))

        let ctx = try MetalContext.accurate()
        for (arch, reason) in cases {
            #expect(arch.unsupportedFeatures.joined(separator: "; ") == reason, "\(reason): \(arch.unsupportedFeatures)")
            let dir = Self.fixture(["Qwen4": "synthetic-qwen4", "Llama": "synthetic-llama",
                                    "Granite hybrid": "synthetic-granite", "Bamba": "synthetic-bamba",
                                    "Falcon-H1": "synthetic-falcon-h1", "Nemotron-H": "synthetic-nemotron-h"][arch.family] ?? "synthetic-mla")
            #expect {
                _ = try MetalChicken.Model(arch: arch, store: WeightStore(directory: dir), context: ctx)
            } throws: { e in
                (e as? ConfigError) == .unsupported(reason)
            }
        }
    }

    /// Phi-3 longrope read as Phi3Config and transformers' longrope init do
    /// (values from tools: transformers 5.x on the same configs): "su" /
    /// "yarn" aliases, the top-level original length wins (default 4096),
    /// factor and attention factor defaults, short then long frequencies.
    @Test func phi3Longrope() throws {
        func parse(_ extra: [String: Any]) throws -> RopeSpec {
            var c: [String: Any] = ["model_type": "phi3", "hidden_size": 64, "num_hidden_layers": 1,
                                    "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 96,
                                    "vocab_size": 32, "rms_norm_eps": 1e-5]
            c.merge(extra) { $1 }
            return try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: c)).rope
        }
        let cases: [([String: Any], Int, Double, [Float], [Float])] = [
            (["max_position_embeddings": 128, "original_max_position_embeddings": 32,
              "rope_scaling": ["type": "su", "short_factor": [1, 2, 3, 4, 5, 6, 7, 8], "long_factor": Array(repeating: 2, count: 8),
                               "original_max_position_embeddings": 8]],
             32, 1.1832159566199232, [1.0, 0.15811388194561005, 0.03333333507180214], [0.5, 0.15811388194561005, 0.05000000074505806]),
            (["max_position_embeddings": 131072,
              "rope_scaling": ["type": "yarn", "short_factor": Array(repeating: 1.5, count: 8),
                               "long_factor": Array(repeating: 4, count: 8), "factor": 8.0]],
             4096, 1.118033988749895, [0.6666666865348816, 0.21081849932670593, 0.06666667014360428], [0.25, 0.07905694097280502, 0.02500000037252903]),
            (["max_position_embeddings": 64, "original_max_position_embeddings": 64, "partial_rotary_factor": 0.5,
              "rope_scaling": ["rope_type": "longrope", "short_factor": [1, 1, 1, 1], "long_factor": [3, 3, 3, 3],
                               "attention_factor": 0.9]],
             64, 0.9, [1.0, 0.10000000149011612, 0.009999999776482582], [0.3333333432674408, 0.03333333507180214, 0.0033333334140479565]),
        ]
        for (extra, from, factor, short, long) in cases {
            let r = try parse(extra)
            #expect(r.longFrom == from)
            #expect(abs(r.attentionFactor - factor) < 1e-12)
            let t = r.frequencyTable(), half = r.dim / 2
            #expect(t.count == 2 * half)
            for i in 0..<3 {
                #expect(abs(t[i] - short[i]) <= 1e-6 * short[i])
                #expect(abs(t[half + i] - long[i]) <= 1e-6 * long[i])
            }
        }
        // Wrong lengths are refused; other rope kinds have one set.
        #expect(throws: ConfigError.self) {
            try parse(["max_position_embeddings": 64,
                       "rope_scaling": ["type": "longrope", "short_factor": [1, 1], "long_factor": [1, 1]]])
        }
        #expect(try parse([:]).longFrom == nil)
        // Elsewhere longrope is refused where the kernels do not take it.
        var mla = try ModelArchitecture.load(directory: Self.fixture("synthetic-mla"))
        mla.rope.kind = .longrope(LongRopeSpec(shortFactor: [1], longFactor: [1], originalMaxPositionEmbeddings: 4,
                                               attentionFactor: 1))
        #expect(mla.unsupportedFeatures.contains("longrope with MLA"))
    }

    /// The Llama-family adapter sets each member's switches as transformers'
    /// modeling files do.
    @Test func llamaFamilySwitches() throws {
        func parse(_ type: String, _ extra: [String: Any] = [:]) throws -> ModelArchitecture {
            var c: [String: Any] = ["model_type": type, "hidden_size": 64, "num_hidden_layers": 4,
                                    "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 96,
                                    "vocab_size": 256, "rms_norm_eps": 1e-5]
            c.merge(extra) { $1 }
            return try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: c))
        }
        func attn(_ a: ModelArchitecture, _ i: Int = 0) -> AttentionSpec {
            guard case .attention(let s) = a.layers[i].mixer else { fatalError("not attention") }
            return s
        }
        let llama = try parse("llama", ["attention_bias": true, "mlp_bias": true])
        #expect(attn(llama).qkvBias && attn(llama).outputBias && llama.mlpBias && !attn(llama).qkNorm)
        #expect(attn(llama).headDim == 16 && attn(llama).numKVHeads == 2 && llama.residual == .single)
        #expect(!llama.layers.contains { ($0.ffn?.isMoE ?? false) } && llama.family == "Llama")
        let qwen2 = try parse("qwen2", ["attention_bias": false])
        #expect(attn(qwen2).qkvBias && !attn(qwen2).outputBias && qwen2.unsupportedFeatures.isEmpty)
        let qwen3 = try parse("qwen3", ["head_dim": 32])
        #expect(attn(qwen3).qkNorm && attn(qwen3).headDim == 32 && !attn(qwen3).qkvBias)
        #expect(attn(qwen3).softmaxScale == Float(1 / Double(32).squareRoot()))
        // Sliding windows: Mistral on every layer when set; Qwen by layer.
        let mistral = try parse("mistral", ["sliding_window": 16, "attention_bias": true])
        #expect((0..<4).allSatisfy { attn(mistral, $0).slidingWindow == 16 } && !attn(mistral).qkvBias)
        #expect((0..<4).allSatisfy { attn(try! parse("mistral"), $0).slidingWindow == nil })
        let q2w = try parse("qwen2", ["sliding_window": 8, "use_sliding_window": true, "max_window_layers": 2])
        #expect((0..<4).map { attn(q2w, $0).slidingWindow } == [nil, nil, 8, 8])
        let types = ["sliding_attention", "full_attention", "full_attention", "sliding_attention"]
        let q3t = try parse("qwen3", ["sliding_window": 8, "use_sliding_window": true, "layer_types": types])
        #expect((0..<4).map { attn(q3t, $0).slidingWindow } == [8, nil, nil, 8])
        // Without use_sliding_window the config drops the window, layer_types or not.
        let q3n = try parse("qwen3", ["sliding_window": 8, "layer_types": types])
        #expect((0..<4).allSatisfy { attn(q3n, $0).slidingWindow == nil })
        // Llama ignores sliding_window.
        #expect((0..<4).allSatisfy { attn(try! parse("llama", ["sliding_window": 8]), $0).slidingWindow == nil })
        #expect((0..<4).allSatisfy { attn(try! parse("qwen2", ["sliding_window": 8]), $0).slidingWindow == nil })
        // Rope: llama3 scaling, partial rotary; unknown types refused.
        let scaled = try parse("llama", ["rope_scaling": ["rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                                          "high_freq_factor": 4.0,
                                                          "original_max_position_embeddings": 32],
                                         "rope_theta": 500000.0])
        guard case .llama3(let l) = scaled.rope.kind else { Issue.record("llama3 rope"); return }
        #expect(l.factor == 8 && scaled.rope.theta == 500000 && attn(scaled).rope == scaled.rope)
        #expect(throws: ConfigError.unsupported("rope type 'dynamic'")) {
            try parse("llama", ["rope_scaling": ["rope_type": "dynamic", "factor": 2.0]])
        }
        #expect(throws: ConfigError.badField("num_key_value_heads")) { try parse("llama", ["num_key_value_heads": 3]) }
    }

    /// The 2026-12-26 members' switches and their config classes' defaults
    /// (checked against transformers 5.27.1's Olmo2 / Phi3 / Starcoder2 /
    /// Glm / Glm4 configs).
    @Test func smallFamilySwitches() throws {
        func parse(_ type: String, _ extra: [String: Any] = [:], eps: Bool = true) throws -> ModelArchitecture {
            var c: [String: Any] = ["model_type": type, "hidden_size": 64, "num_hidden_layers": 2,
                                    "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 96,
                                    "vocab_size": 256]
            c.merge(extra) { $1 }
            return try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: c))
        }
        func attn(_ a: ModelArchitecture) -> AttentionSpec {
            guard case .attention(let s) = a.layers[0].mixer else { fatalError("not attention") }
            return s
        }
        let olmo = try parse("olmo2")
        #expect(olmo.norm.placement == .post && attn(olmo).qkNorm && attn(olmo).qkNormWhole && olmo.norm.eps == 1e-5)
        #expect(olmo.names.attnOutNorm == "post_attention_layernorm" && olmo.unsupportedFeatures.isEmpty)
        let phi = try parse("phi3", ["sliding_window": 7, "partial_rotary_factor": 0.5])
        #expect(phi.names.fusedQKV == "qkv_proj" && phi.names.gateUp == "gate_up_proj" && attn(phi).slidingWindow == 7)
        #expect(attn(phi).rope?.dim == 8 && !attn(phi).rope!.interleaved && !attn(phi).qkvBias)
        let sc = try parse("starcoder2")
        #expect(sc.norm.kind == .layer && sc.norm.bias && sc.norm.eps == 1e-5 && sc.tieWordEmbeddings)
        #expect(!sc.gatedFFN && sc.mlpBias && attn(sc).qkvBias && attn(sc).outputBias)
        #expect(sc.activation == .geluTanh && sc.names.up == "c_fc" && sc.names.down == "c_proj")
        #expect(sc.unsupportedFeatures.isEmpty)
        let scNoBias = try parse("starcoder2", ["use_bias": false, "tie_word_embeddings": false])
        #expect(!scNoBias.mlpBias && !attn(scNoBias).qkvBias && !scNoBias.tieWordEmbeddings)
        for type in ["glm", "glm4"] {
            // head_dim 128 and partial factor 0.5 by default; rope_parameters' factor wins.
            let g = try parse(type)
            #expect(attn(g).headDim == 128 && attn(g).rope?.dim == 64 && attn(g).rope!.interleaved)
            #expect(attn(g).qkvBias && !attn(g).outputBias && g.names.gateUp == "gate_up_proj" && g.names.fusedQKV == nil)
            #expect(g.norm.eps == 1.5625e-7 && g.unsupportedFeatures.isEmpty)
            #expect(g.norm.placement == (type == "glm4" ? .sandwich : .pre))
            let top = try parse(type, ["head_dim": 16, "partial_rotary_factor": 1.0])
            #expect(attn(top).rope?.dim == 16)
            let nested = try parse(type, ["head_dim": 16, "partial_rotary_factor": 1.0,
                                          "rope_parameters": ["rope_type": "default", "rope_theta": 1e4,
                                                              "partial_rotary_factor": 0.25]])
            #expect(attn(nested).rope?.dim == 4)
        }
        #expect(try parse("glm4").names.ffnOutNorm == "post_mlp_layernorm")
        // Cohere: parallel blocks, LayerNorm without bias, interleaved full rope, logit scale.
        let co = try parse("cohere", ["attention_bias": true])
        #expect(co.parallelBlocks && co.norm.kind == .layer && !co.norm.bias && co.norm.eps == 1e-5)
        #expect(co.logitScale == 0.0625 && co.tieWordEmbeddings && attn(co).rope!.interleaved && attn(co).rope?.dim == 16)
        #expect(attn(co).qkvBias && attn(co).outputBias && co.unsupportedFeatures.isEmpty)
        #expect(try parse("cohere", ["logit_scale": 0.5]).logitScale == 0.5)
        #expect(throws: ConfigError.self) { try parse("cohere", ["use_qk_norm": true]) }
    }

    /// DeepSeek-V2 as transformers' DeepseekV2: softmax over all experts, no
    /// renormalization, groups ranked by their best score only under
    /// group_limited_greedy, MoE on every layer from first_k_dense_replace.
    @Test func deepseekV2Router() throws {
        func parse(_ extra: [String: Any]) throws -> ModelArchitecture {
            var c: [String: Any] = ["model_type": "deepseek_v2", "hidden_size": 64, "num_hidden_layers": 4,
                                    "num_attention_heads": 4, "intermediate_size": 96, "vocab_size": 256,
                                    "kv_lora_rank": 32, "qk_nope_head_dim": 16, "qk_rope_head_dim": 8, "v_head_dim": 16,
                                    "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                                    "n_shared_experts": 1, "first_k_dense_replace": 1, "moe_layer_freq": 2,
                                    "norm_topk_prob": true, "scoring_func": "sigmoid", "n_group": 4, "topk_group": 2]
            c.merge(extra) { $1 }
            return try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: c))
        }
        func router(_ a: ModelArchitecture) -> RouterSpec? {
            if case .moe(let m) = a.layers[1].ffn { m.router } else { nil }
        }
        let greedy = try parse([:])
        #expect(greedy.family == "DeepSeek-V2" && greedy.unsupportedFeatures.isEmpty)
        let g = try #require(router(greedy))
        #expect(g.scoring == .softmax && !g.normalizeTopK && !g.usesCorrectionBias && g.numGroups == 1)
        #expect(greedy.layers.map { $0.ffn?.isMoE == true } == [false, true, true, true])
        let limited = try #require(router(try parse(["topk_method": "group_limited_greedy"])))
        #expect(limited.numGroups == 4 && limited.topKGroups == 2 && limited.groupScore == .max)
        #expect(throws: ConfigError.self) { try parse(["topk_method": "noaux_tc"]) }
        // V3 keeps its own rules.
        var v3 = ["model_type": "deepseek_v3", "topk_method": "noaux_tc"] as [String: Any]
        v3["scoring_func"] = "sigmoid"
        v3["moe_layer_freq"] = 1
        let r3 = try #require(router(try parse(v3)))
        #expect(r3.scoring == .sigmoid && r3.normalizeTopK && r3.groupScore == .sumOfTopTwo && r3.usesCorrectionBias)
    }

    /// The Llama family's MoE members, configs as the Hub writes them.
    @Test func llamaMoEConfigs() throws {
        func parse(_ type: String, _ extra: [String: Any]) throws -> ModelArchitecture {
            var c: [String: Any] = ["model_type": type, "hidden_size": 64, "num_hidden_layers": 4,
                                    "num_attention_heads": 4, "num_key_value_heads": 2, "intermediate_size": 96,
                                    "vocab_size": 256]
            c.merge(extra) { $1 }
            return try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: c))
        }
        func moe(_ a: ModelArchitecture, _ i: Int) -> MoESpec? {
            if case .moe(let m) = a.layers[i].ffn { m } else { nil }
        }
        let mixtral = try parse("mixtral", ["num_local_experts": 8, "num_experts_per_tok": 2, "sliding_window": NSNull(),
                                            "rope_theta": 1e6])
        #expect(mixtral.family == "Llama" && mixtral.unsupportedFeatures.isEmpty && mixtral.names == .mixtral)
        let m0 = try #require(moe(mixtral, 0))
        #expect(m0.numRoutedExperts == 8 && m0.topK == 2 && m0.expertIntermediateSize == 96 && m0.numSharedExperts == 0)
        #expect(m0.router.scoring == .softmax && m0.router.normalizeTopK && !m0.router.usesCorrectionBias)
        #expect((0..<4).allSatisfy { moe(mixtral, $0) == m0 })
        if case .attention(let a) = mixtral.layers[0].mixer { #expect(!a.qkNorm && !a.qkvBias && a.slidingWindow == nil) }
        // Qwen3-30B-A3B's shape: num_experts, every layer sparse, renormalized.
        let q3 = try parse("qwen3_moe", ["num_experts": 16, "num_experts_per_tok": 4, "moe_intermediate_size": 32,
                                         "decoder_sparse_step": 1, "mlp_only_layers": [Int](), "norm_topk_prob": true,
                                         "head_dim": 32])
        #expect(q3.unsupportedFeatures.isEmpty && (0..<4).allSatisfy { moe(q3, $0)?.numRoutedExperts == 16 })
        #expect(moe(q3, 0)?.router.normalizeTopK == true && moe(q3, 0)?.expertIntermediateSize == 32)
        if case .attention(let a) = q3.layers[0].mixer { #expect(a.qkNorm && a.headDim == 32) }
        // Qwen1.5-MoE's shape: a gated shared expert, not renormalized by default;
        // sparse every 2nd layer except layer 3.
        let q2 = try parse("qwen2_moe", ["num_experts": 6, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
                                         "shared_expert_intermediate_size": 64, "decoder_sparse_step": 2,
                                         "mlp_only_layers": [3]])
        #expect(q2.unsupportedFeatures.isEmpty)
        #expect([moe(q2, 0) == nil, moe(q2, 1) != nil, moe(q2, 2) == nil, moe(q2, 3) == nil] == [true, true, true, true])
        let s1 = try #require(moe(q2, 1))
        #expect(s1.numSharedExperts == 1 && s1.sharedIntermediateSize == 64 && s1.sharedExpertGate && !s1.router.normalizeTopK)
        if case .dense(let w) = q2.layers[0].ffn { #expect(w == 96) } else { Issue.record("layer 0 not dense") }
        if case .attention(let a) = q2.layers[0].mixer { #expect(a.qkvBias && !a.outputBias && !a.qkNorm) }
        #expect(throws: ConfigError.self) { try parse("mixtral", ["num_local_experts": 2, "num_experts_per_tok": 3]) }
        #expect(throws: ConfigError.self) { try parse("qwen3_moe", ["num_experts_per_tok": 2, "moe_intermediate_size": 8]) }
    }

    /// Gemma 3 configs as the Hub writes them (rope_theta, rope_local_base_freq,
    /// rope_scaling, sliding_window_pattern) and as transformers 5 does
    /// (rope_parameters per layer type, layer_types).
    @Test func gemma3Configs() throws {
        func parse(_ extra: [String: Any]) throws -> ModelArchitecture {
            var c: [String: Any] = ["model_type": "gemma3_text", "hidden_size": 64, "num_hidden_layers": 7,
                                    "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 32,
                                    "intermediate_size": 96, "vocab_size": 256]
            c.merge(extra) { $1 }
            return try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: c))
        }
        func attn(_ a: ModelArchitecture, _ i: Int) -> AttentionSpec {
            guard case .attention(let s) = a.layers[i].mixer else { fatalError("not attention") }
            return s
        }
        let hub = try parse(["rope_theta": 1_000_000, "rope_local_base_freq": 10_000, "sliding_window": 512,
                             "rope_scaling": ["rope_type": "linear", "factor": 8.0], "query_pre_attn_scalar": 256,
                             "sliding_window_pattern": 3])
        #expect(hub.family == "Gemma 3" && hub.unsupportedFeatures.isEmpty)
        #expect((0..<7).map { attn(hub, $0).slidingWindow } == [512, 512, nil, 512, 512, nil, 512])
        #expect(attn(hub, 2).rope == RopeSpec(theta: 1_000_000, dim: 32, interleaved: false, kind: .linear(factor: 8)))
        #expect(attn(hub, 0).rope == RopeSpec(theta: 10_000, dim: 32, interleaved: false, kind: .standard))
        #expect(attn(hub, 0).softmaxScale == Float(1 / 16.0) && attn(hub, 0).qkNorm)
        #expect(hub.embeddingScale == Float(8) && hub.norm.weightOffset == 1 && hub.norm.placement == .sandwich)
        #expect(hub.activation == .geluTanh && hub.tieWordEmbeddings && hub.names == .gemma)
        // Defaults: every 6th layer full, theta 1M / 10k, window 4096, scalar 256.
        let plain = try parse([:])
        #expect((0..<7).map { attn(plain, $0).slidingWindow != nil } == [true, true, true, true, true, false, true])
        #expect(attn(plain, 5).rope?.theta == 1_000_000 && attn(plain, 0).rope?.theta == 10_000)
        #expect(attn(plain, 0).slidingWindow == 4096 && attn(plain, 0).softmaxScale == Float(1 / 16.0))
        let v5 = try parse(["layer_types": ["full_attention"] + Array(repeating: "sliding_attention", count: 6),
                            "rope_parameters": ["full_attention": ["rope_type": "default", "rope_theta": 5.0e5],
                                                "sliding_attention": ["rope_type": "default", "rope_theta": 2.0e4]]])
        #expect(attn(v5, 0).slidingWindow == nil && attn(v5, 0).rope?.theta == 5e5 && attn(v5, 1).rope?.theta == 2e4)
        #expect(throws: ConfigError.self) { try parse(["use_bidirectional_attention": true]) }
        // The final softcap runs (checked on synthetic-muse-glimmer).
        let capped = try parse(["final_logit_softcapping": 30])
        #expect(capped.finalLogitSoftcap == 30 && capped.unsupportedFeatures.isEmpty)
    }

    /// The catalog shows the engine's reasons.
    @Test func catalogNamesMissingSwitches() throws {
        let root = PrefixCacheTests.tempDir()
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = root.appendingPathComponent("biased")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: Self.fixture("synthetic-llama"), to: dir)
        try Data("{}".utf8).write(to: dir.appendingPathComponent("tokenizer.json"))
        let url = dir.appendingPathComponent("config.json")
        var config = try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as! [String: Any]
        config["hidden_act"] = "gelu"
        try JSONSerialization.data(withJSONObject: config).write(to: url)
        let rev = String(repeating: "ab12", count: 10)
        try JSONEncoder().encode(ModelCatalog.ConvertedInfo(source: "test/biased", revision: rev, format: "bf16"))
            .write(to: dir.appendingPathComponent(ModelCatalog.convertedInfoFile))
        let book = try ModelCatalogTests.book(["biased": #"{"instance": 1, "repo": "test/biased", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}}"#])
        let c = ModelCatalog(instances: book, modelsDirectories: [root], gpuBudget: 64 << 30)
        #expect(c.entries.first?.copies.first?.support.reason == "not supported yet: activation gelu")
    }

    /// The norm offset comes from the description (it was hard-coded): the
    /// same weights with offset 0 give other logits.
    @Test func normOffsetDrivesTheEngine() throws {
        let dir = Self.fixture("synthetic-qwen4")
        let arch = try ModelArchitecture.load(directory: dir)
        let ctx = try MetalContext.accurate()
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

/// Bamba's rope fraction as BambaConfig resolves it: rope_parameters'
/// partial_rotary_factor when given there, else 0.5 (also over a top-level
/// partial_rotary_factor, which the config class overrides).
@Suite struct BambaRopeTests {
    static func ropeDim(_ extra: String) throws -> Int {
        let json = """
        {"model_type": "bamba", "hidden_size": 256, "num_hidden_layers": 2, "num_attention_heads": 4,
         "num_key_value_heads": 2, "intermediate_size": 512, "vocab_size": 100, "attn_layer_indices": [1],
         "mamba_n_heads": 8, "mamba_d_state": 16 \(extra)}
        """
        let a = try ModelArchitecture.parse(json: Data(json.utf8))
        guard case .attention(let s) = a.layers[1].mixer, case .mamba2 = a.layers[0].mixer else { return -1 }
        return s.rope?.dim ?? 0
    }

    @Test func partialRotaryFactor() throws {
        #expect(try Self.ropeDim("") == 32)                                   // head 64, default 0.5
        #expect(try Self.ropeDim(", \"partial_rotary_factor\": 1.0") == 32)   // top level: overridden
        #expect(try Self.ropeDim(", \"rope_parameters\": {\"rope_theta\": 1e4, \"partial_rotary_factor\": 1.0}") == 64)
        #expect(try Self.ropeDim(", \"rope_parameters\": {\"rope_theta\": 1e4, \"partial_rotary_factor\": 0.25}") == 16)
    }
}

/// Nemotron-H's layer list as NemotronHConfig resolves it: hybrid_override_pattern
/// (M Mamba2, * attention, - MLP) or layers_block_type, legacy names included.
@Suite struct NemotronHLayerTests {
    static func kinds(_ extra: String) throws -> [String] {
        let json = """
        {"model_type": "nemotron_h", "hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2,
         "head_dim": 16, "mamba_num_heads": 8, "mamba_head_dim": 16, "n_groups": 2, "vocab_size": 100 \(extra)}
        """
        return try ModelArchitecture.parse(json: Data(json.utf8)).layers.map { l in
            guard let m = l.mixers.first else { return l.ffn == nil ? "?" : "mlp" }
            switch m.mixer {
            case .mamba2: return l.ffn == nil ? "linear_attention" : "?"
            case .attention: return l.ffn == nil ? "full_attention" : "?"
            default: return "?"
            }
        }
    }

    @Test func layerTypes() throws {
        // Both lists as NemotronHConfig prints them.
        #expect(try Self.kinds(", \"hybrid_override_pattern\": \"M-*-M\"")
                == ["linear_attention", "mlp", "full_attention", "mlp", "linear_attention"])
        #expect(try Self.kinds(", \"layers_block_type\": [\"mamba\", \"attention\", \"mlp\"]")
                == ["linear_attention", "full_attention", "mlp"])
    }
}

/// Config files with Python's bare non-finite floats (json.dumps writes
/// Infinity / -Infinity / NaN), read as transformers 5's {"__float__"} form.
@Suite struct PythonFloatConfigTests {
    @Test func bareInfinityIsRead() throws {
        let json = #"{"a": [0.0, Infinity], "b": -Infinity, "c": NaN, "s": "Infinity, NaN \" -Infinity", "d": 1e5}"#
        let fixed = try #require(ModelArchitecture.pythonFloatsWrapped(Data(json.utf8)))
        let o = try #require(try JSONSerialization.jsonObject(with: fixed) as? [String: Any])
        #expect((o["s"] as? String) == "Infinity, NaN \" -Infinity")
        #expect((o["b"] as? [String: Any])?["__float__"] as? String == "-Infinity")
        #expect((o["c"] as? [String: Any])?["__float__"] as? String == "NaN")
        #expect(Fields(o).optDoubleList("a") == [0, .infinity])
        #expect(ModelArchitecture.pythonFloatsWrapped(Data(#"{"a": "Infinity"}"#.utf8)) == nil)
    }
}
