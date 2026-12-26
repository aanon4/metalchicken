import Foundation

extension ModelArchitecture {
    /// Granite 4.0-H (`granitemoehybrid`), as transformers'
    /// modeling_granitemoehybrid.py builds it: one stream, pre RMSNorms
    /// (input_layernorm, post_attention_layernorm), each layer a Mamba2
    /// mixer (`mamba`) or GQA attention (`self_attn`; rope only with
    /// position_embedding_type "rope", else none; softmax scale
    /// attention_multiplier), then the FFN: `shared_mlp` (fused gate / up
    /// `input_linear`, `output_linear`) alone, or with routed experts
    /// (`block_sparse_moe`, top-k then softmax of the selected = our softmax
    /// renormalized) when num_local_experts > 0. Embeddings times
    /// embedding_multiplier, block outputs times residual_multiplier, logits
    /// divided by logits_scaling. Defaults are the config class's.
    /// The Mamba2 mixer's shape from the mamba_* fields (Granite, Bamba;
    /// defaults their config classes'; mamba_d_head "auto" = inner / heads).
    /// `inner`: the mixer's width when the family gives it (Falcon-H1's
    /// mamba_d_ssm), else mamba_expand * hidden.
    static func parseMamba2(_ c: Fields, hidden: Int, eps: Float, inner given: Int? = nil) throws -> Mamba2Spec {
        let mHeads = c.optInt("mamba_n_heads") ?? 128
        let expand = c.optInt("mamba_expand") ?? 2
        let inner = given ?? expand * hidden
        guard mHeads > 0, inner % mHeads == 0 else { throw ConfigError.badField("mamba_n_heads") }
        let mHeadDim = c.optInt("mamba_d_head") ?? inner / mHeads   // "auto" is not an int
        guard mHeadDim * mHeads == inner else { throw ConfigError.badField("mamba_d_head") }
        let groups = c.optInt("mamba_n_groups") ?? 1
        guard groups > 0, mHeads % groups == 0, inner % groups == 0 else { throw ConfigError.badField("mamba_n_groups") }
        var dtMin: Float = 0, dtMax: Float = .infinity
        if let lim = c.optDoubleList("time_step_limit") {
            guard lim.count == 2 else { throw ConfigError.badField("time_step_limit") }
            dtMin = Float(lim[0]); dtMax = Float(lim[1])
        }
        let mamba = Mamba2Spec(numHeads: mHeads, headDim: mHeadDim, stateSize: c.optInt("mamba_d_state") ?? 256,
                               groups: groups, convKernel: c.optInt("mamba_d_conv") ?? 4,
                               convBias: c.optBool("mamba_conv_bias") ?? true,
                               projBias: c.optBool("mamba_proj_bias") ?? false,
                               timeStepMin: dtMin, timeStepMax: dtMax, normEps: eps)
        guard mamba.stateSize > 0, mamba.convKernel > 0 else { throw ConfigError.badField("mamba_d_state") }
        return mamba
    }

    static func parseGraniteHybrid(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        let hidden = try c.int("hidden_size")
        let numLayers = try c.int("num_hidden_layers")
        let heads = try c.int("num_attention_heads")
        let kvHeads = c.optInt("num_key_value_heads") ?? heads
        guard hidden > 0, numLayers > 0, heads > 0, hidden % heads == 0 else {
            throw ConfigError.badField("num_attention_heads")
        }
        guard kvHeads >= 1, heads % kvHeads == 0 else { throw ConfigError.badField("num_key_value_heads") }
        let headDim = hidden / heads
        let eps = Float(c.optDouble("rms_norm_eps") ?? 1e-6)

        let mamba = try parseMamba2(c, hidden: hidden, eps: eps)

        let rope: RopeSpec = try parseRope(c, dim: headDim, interleaved: false)
        let usesRope = c.optString("position_embedding_type") == "rope"
        let attention = MixerSpec.attention(AttentionSpec(
            numHeads: heads, numKVHeads: kvHeads, headDim: headDim,
            softmaxScale: Float(c.optDouble("attention_multiplier") ?? 1), outputGate: false, qkNorm: false,
            qkvBias: c.optBool("attention_bias") ?? false, outputBias: c.optBool("attention_bias") ?? false,
            rope: usesRope ? rope : nil))

        let types = c.optStringList("layer_types") ?? c.optStringList("layers_block_type")
            ?? Array(repeating: "linear_attention", count: numLayers)
        guard types.count == numLayers else { throw ConfigError.badField("layer_types") }
        let mixers: [MixerSpec] = try types.map {
            switch $0 {
            case "mamba", "linear_attention": return .mamba2(mamba)
            case "attention", "full_attention": return attention
            default: throw ConfigError.unsupported("layer_types entry '\($0)'")
            }
        }

        let shared = c.optInt("shared_intermediate_size") ?? 1024
        let experts = c.optInt("num_local_experts") ?? 8
        let ffn: FFNSpec
        if experts > 0 {
            let topK = c.optInt("num_experts_per_tok") ?? 2
            guard topK > 0, topK <= experts else { throw ConfigError.badField("num_experts_per_tok") }
            let router = RouterSpec(scoring: .softmax, usesCorrectionBias: false, normalizeTopK: true,
                                    routedScalingFactor: 1, numGroups: 1, topKGroups: 1)
            var moe = MoESpec(numRoutedExperts: experts, numSharedExperts: 1, topK: topK,
                              expertIntermediateSize: c.optInt("intermediate_size") ?? 11008, router: router)
            moe.sharedIntermediateSize = shared
            ffn = .moe(moe)
        } else {
            ffn = .dense(intermediateSize: shared)
        }
        let layers = (0..<numLayers).map { LayerSpec(index: $0, mixer: mixers[$0], ffn: ffn) }
        var names = WeightNames.standard
        names.mlp = "shared_mlp"
        names.gateUp = "input_linear"
        names.down = "output_linear"
        names.moe = "block_sparse_moe"
        names.router = "router.layer"
        (names.fusedExpertGateUp, names.fusedExpertDown) = ("input_linear", "output_linear")
        names.layerSharedExpert = "shared_mlp"

        guard (c.optString("hidden_act") ?? "silu") == "silu" else { throw ConfigError.unsupported("hidden_act") }
        let logitsScaling = c.optDouble("logits_scaling") ?? 1
        guard logitsScaling > 0 else { throw ConfigError.badField("logits_scaling") }
        let embedding = c.optDouble("embedding_multiplier") ?? 1, residual = c.optDouble("residual_multiplier") ?? 1
        let quantConfig = c.optObject("quantization_config")
        var arch = ModelArchitecture(
            family: "Granite hybrid",
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: try c.int("vocab_size"),
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 2048,
            norm: NormSpec(eps: eps, weightOffset: 0, placement: .pre),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? false,
            activation: .silu,
            gatedFFN: true,
            mlpBias: false,
            embeddingScale: embedding == 1 ? nil : Float(embedding),
            finalLogitSoftcap: nil,
            names: names,
            rope: rope,
            layers: layers,
            residual: .single,
            ngram: nil,
            mtp: nil,
            bosTokenID: c.optInt("bos_token_id"),
            eosTokenIDs: c.optIntList("eos_token_id"),
            padTokenID: c.optInt("pad_token_id"),
            quantMethod: quantConfig?.optString("quant_method"),
            quantization: quantConfig.map(WeightQuantization.parse),
            storedDType: c.optString("torch_dtype") ?? c.optString("dtype"))
        arch.residualScale = residual == 1 ? nil : Float(residual)
        arch.logitScale = logitsScaling == 1 ? nil : Float(1 / logitsScaling)
        return arch
    }
}
