import Foundation

extension ModelArchitecture {
    /// Nemotron-H (`nemotron_h`), as transformers' modeling_nemotron_h.py
    /// builds it: one stream; every layer is one block, an RMSNorm (`norm`)
    /// then its `mixer`, added to the residual: Mamba2 (gate then grouped
    /// norm, as Granite's), GQA attention without rope (head_dim**-0.5, no
    /// biases), or an ungated MLP down(act(up x)) (mlp_hidden_act, relu2 by
    /// default). Layer types from layers_block_type / layer_types (legacy
    /// "mamba" / "attention" read as linear_attention / full_attention) or
    /// hybrid_override_pattern (M Mamba2, * attention, - MLP, E MoE).
    /// Checkpoints store the decoder under `backbone.` (transformers renames
    /// it to `model.` on load), embeddings `embeddings`, final norm `norm_f`.
    /// MoE layers (Nemotron 3, `mixer` of a "moe" block): DeepSeek-V3's
    /// router (`gate`: sigmoid + e_score_correction_bias, n_group groups by
    /// their top-2 sums, topk_group kept, renormalized, routed_scaling_factor),
    /// ungated relu2 experts (`experts.E.up_proj` / `down_proj`), the shared
    /// expert `shared_experts` (ungated relu2, moe_shared_expert_intermediate_size;
    /// always present, whatever n_shared_experts says, as transformers builds
    /// it) and optional latent projections (moe_latent_size: fc1 / fc2 around
    /// the routed experts). Defaults are the config class's.
    static func parseNemotronH(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        let hidden = c.optInt("hidden_size") ?? 4096
        let heads = c.optInt("num_attention_heads") ?? 32
        let kvHeads = c.optInt("num_key_value_heads") ?? 8
        guard hidden > 0, heads > 0, kvHeads >= 1, heads % kvHeads == 0 else {
            throw ConfigError.badField("num_key_value_heads")
        }
        let headDim = c.optInt("head_dim") ?? 128
        guard headDim > 0 else { throw ConfigError.badField("head_dim") }
        let eps = Float(c.optDouble("layer_norm_epsilon") ?? 1e-5)

        let types: [String]
        if let t = c.optStringList("layers_block_type") ?? c.optStringList("layer_types") {
            types = t
        } else if let pattern = c.optString("hybrid_override_pattern") {
            types = try pattern.map { ch -> String in
                switch ch {
                case "M": return "linear_attention"
                case "*": return "full_attention"
                case "-": return "mlp"
                case "E": return "moe"
                default: throw ConfigError.badField("hybrid_override_pattern")
                }
            }
        } else {
            types = ["linear_attention", "moe", "full_attention", "mlp"]
        }
        guard !types.isEmpty else { throw ConfigError.badField("layers_block_type") }

        func int(_ keys: String..., default d: Int) -> Int {
            for k in keys { if let v = c.optInt(k) { return v } }
            return d
        }
        let mHeads = int("mamba_num_heads", default: 128), mHeadDim = int("mamba_head_dim", default: 64)
        let groups = int("n_groups", "mamba_n_groups", default: 8)
        guard mHeads > 0, mHeadDim > 0, groups > 0, mHeads % groups == 0 else { throw ConfigError.badField("n_groups") }
        var dtMin: Float = 0, dtMax: Float = .infinity
        if let lim = c.optDoubleList("time_step_limit") ?? c.optDoubleList("mamba_dt_limit") {
            guard lim.count == 2 else { throw ConfigError.badField("time_step_limit") }
            dtMin = Float(lim[0]); dtMax = Float(lim[1])
        }
        let useBias = c.optBool("use_bias") ?? false
        let mamba = Mamba2Spec(numHeads: mHeads, headDim: mHeadDim, stateSize: int("ssm_state_size", default: 128),
                               groups: groups, convKernel: int("conv_kernel", "mamba_d_conv", default: 4),
                               convBias: c.optBool("use_conv_bias") ?? c.optBool("mamba_conv_bias") ?? true,
                               projBias: useBias, timeStepMin: dtMin, timeStepMax: dtMax, normEps: eps)
        guard (c.optString("mamba_hidden_act") ?? "silu") == "silu" else { throw ConfigError.unsupported("mamba_hidden_act") }

        let rope = try parseRope(c, dim: headDim, interleaved: false)   // unused: the attention has none
        let attention = MixerSpec.attention(AttentionSpec(
            numHeads: heads, numKVHeads: kvHeads, headDim: headDim,
            softmaxScale: Float(1 / Double(headDim).squareRoot()), outputGate: false, qkNorm: false,
            qkvBias: false, outputBias: false, rope: nil))
        let mlp = FFNSpec.dense(intermediateSize: c.optInt("intermediate_size") ?? 21504)
        func moe() throws -> FFNSpec {
            guard (c.optString("mlp_hidden_act") ?? "relu2") == "relu2" else {
                throw ConfigError.unsupported("Nemotron-H experts with mlp_hidden_act \(c.optString("mlp_hidden_act")!)")
            }
            guard c.optBool("mlp_bias") != true else { throw ConfigError.unsupported("Nemotron-H expert biases") }
            let experts = int("n_routed_experts", "num_local_experts", default: 8)
            let groups = int("n_group", default: 1), topKGroups = int("topk_group", default: 1)
            guard experts > 0, groups > 0, experts % groups == 0, topKGroups >= 1, topKGroups <= groups else {
                throw ConfigError.badField("n_group")
            }
            let latent = c.optInt("moe_latent_size")
            if let l = latent, l <= 0 { throw ConfigError.badField("moe_latent_size") }
            return .moe(MoESpec(
                numRoutedExperts: experts, numSharedExperts: 1, topK: int("num_experts_per_tok", default: 2),
                expertIntermediateSize: int("moe_intermediate_size", default: 7688),
                router: RouterSpec(scoring: .sigmoid, usesCorrectionBias: true,
                                   normalizeTopK: c.optBool("norm_topk_prob") ?? true,
                                   routedScalingFactor: Float(c.optDouble("routed_scaling_factor") ?? 1),
                                   numGroups: groups, topKGroups: topKGroups),
                sharedIntermediateSize: int("moe_shared_expert_intermediate_size", default: 7688),
                expertActivation: .relu2Ungated, latentSize: latent))
        }
        let layers: [LayerSpec] = try types.enumerated().map { i, t in
            switch t {
            case "linear_attention", "mamba": return LayerSpec(index: i, mixers: [MixerBranch(.mamba2(mamba))], ffn: nil)
            case "full_attention", "attention": return LayerSpec(index: i, mixers: [MixerBranch(attention)], ffn: nil)
            case "mlp": return LayerSpec(index: i, mixers: [], ffn: mlp)
            case "moe": return LayerSpec(index: i, mixers: [], ffn: try moe())
            default: throw ConfigError.unsupported("layers_block_type entry '\(t)'")
            }
        }
        var names = WeightNames.standard
        names.roots = ["backbone.", "model."]
        names.embed = "embeddings"
        names.inputNorm = "norm"
        names.attention = "mixer"
        names.mamba = "mixer"
        names.mlp = "mixer"
        names.finalNorm = "norm_f"

        let act: Activation
        switch c.optString("mlp_hidden_act") ?? "relu2" {
        case "relu2": act = .relu2
        case "silu": act = .silu
        case let a: throw ConfigError.unsupported("mlp_hidden_act \(a)")
        }
        let quantConfig = c.optObject("quantization_config")
        return ModelArchitecture(
            family: "Nemotron-H",
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: c.optInt("vocab_size") ?? 131072,
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 4096,
            norm: NormSpec(eps: eps, weightOffset: 0, placement: .pre),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? false,
            activation: act,
            gatedFFN: false,
            mlpBias: c.optBool("mlp_bias") ?? false,
            embeddingScale: nil,
            finalLogitSoftcap: nil,
            names: names,
            rope: rope,
            layers: layers,
            residual: .single,
            ngram: nil,
            mtp: nil,
            bosTokenID: c.optInt("bos_token_id") ?? 1,
            eosTokenIDs: c.contains("eos_token_id") ? c.optIntList("eos_token_id") : [2],
            padTokenID: c.optInt("pad_token_id"),
            quantMethod: quantConfig?.optString("quant_method"),
            quantization: quantConfig.map(WeightQuantization.parse),
            storedDType: c.optString("torch_dtype") ?? c.optString("dtype"))
    }
}
