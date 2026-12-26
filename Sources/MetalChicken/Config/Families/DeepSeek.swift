import Foundation

extension ModelArchitecture {
    /// DeepSeek-V3 / Kimi K2: MLA on every layer, dense then MoE FFNs
    /// (sigmoid or softmax router, groups, correction bias, shared experts).
    /// DeepSeek-V2 (as transformers' DeepseekV2): the same layers with a
    /// softmax router over all experts, never renormalized (norm_topk_prob
    /// and scoring_func unread), times routed_scaling_factor; topk_method
    /// greedy (groups unused) or group_limited_greedy (groups ranked by
    /// their best probability); MoE on every layer from
    /// first_k_dense_replace (moe_layer_freq unread).
    static func parseDeepSeek(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        let v2 = modelType == "deepseek_v2"
        let activation = try parseActivation(c)
        if c.optBool("attention_bias") == true {
            throw ConfigError.unsupported("attention_bias = true")
        }
        // num_nextn_predict_layers (MTP) is ignored: those layers are stored
        // after the main layers and are not part of the forward pass.

        let hidden = try c.int("hidden_size")
        let numLayers = try c.int("num_hidden_layers")
        let numHeads = try c.int("num_attention_heads")
        let ropeDim = try c.int("qk_rope_head_dim")
        let nope = try c.int("qk_nope_head_dim")

        // DeepSeek checkpoints (original HF code) rotate interleaved pairs; the
        // transformers 5.x port makes this explicit with `rope_interleave`.
        let rope = try parseRope(c, dim: ropeDim, interleaved: c.optBool("rope_interleave") ?? true)
        let kind = rope.kind

        // Softmax scale, matching DeepSeek-V3: qk_head_dim^-0.5, times
        // yarn_mscale(factor, mscale_all_dim)^2 under YaRN.
        var scale = 1.0 / Double(nope + ropeDim).squareRoot()
        if case .yarn(let y) = kind, y.mscaleAllDim != 0 {
            let m = YarnSpec.getMscale(y.factor, y.mscaleAllDim)
            scale *= m * m
        }

        let attention = MixerSpec.mla(MLASpec(
            numHeads: numHeads,
            qLoraRank: c.optInt("q_lora_rank"),
            kvLoraRank: try c.int("kv_lora_rank"),
            qkNopeHeadDim: nope,
            qkRopeHeadDim: ropeDim,
            vHeadDim: try c.int("v_head_dim"),
            softmaxScale: Float(scale)))
        if let kvHeads = c.optInt("num_key_value_heads"), kvHeads != numHeads {
            throw ConfigError.unsupported("MLA with num_key_value_heads (\(kvHeads)) != num_attention_heads (\(numHeads))")
        }

        // FFN per layer: MoE when routed experts exist, the layer is past the
        // first `first_k_dense_replace`, and it falls on `moe_layer_freq`.
        let dense = FFNSpec.dense(intermediateSize: try c.int("intermediate_size"))
        var moe: FFNSpec? = nil
        if let routed = c.optInt("n_routed_experts"), routed > 0 {
            let scoringStr = v2 ? "softmax" : c.optString("scoring_func") ?? "sigmoid"
            guard let scoring = RouterSpec.Scoring(rawValue: scoringStr) else {
                throw ConfigError.unsupported("scoring_func '\(scoringStr)'")
            }
            // transformers 5.x DeepseekV3 always has the correction bias and
            // drops `topk_method`; older configs say "noaux_tc".
            let topkMethod = c.optString("topk_method") ?? (v2 ? "greedy" : "noaux_tc")
            let bias: Bool
            switch topkMethod {
            case "noaux_tc" where !v2: bias = true
            case "greedy", "group_limited_greedy": bias = false
            default: throw ConfigError.unsupported("topk_method '\(topkMethod)'")
            }
            let topK = try c.int("num_experts_per_tok")
            guard topK >= 1, topK <= routed else { throw ConfigError.badField("num_experts_per_tok") }
            // V2's greedy ignores the groups.
            let grouped = !v2 || topkMethod == "group_limited_greedy"
            let groups = grouped ? c.optInt("n_group") ?? 1 : 1
            let topKGroups = grouped ? c.optInt("topk_group") ?? 1 : 1
            guard groups >= 1, routed % groups == 0, topKGroups >= 1, topKGroups <= groups else {
                throw ConfigError.badField("n_group/topk_group")
            }
            moe = .moe(MoESpec(
                numRoutedExperts: routed,
                numSharedExperts: c.optInt("n_shared_experts") ?? 0,
                topK: topK,
                expertIntermediateSize: try c.int("moe_intermediate_size"),
                router: RouterSpec(
                    scoring: scoring,
                    usesCorrectionBias: bias,
                    normalizeTopK: v2 ? false : c.optBool("norm_topk_prob") ?? false,
                    routedScalingFactor: Float(c.optDouble("routed_scaling_factor") ?? 1),
                    numGroups: groups,
                    topKGroups: topKGroups,
                    groupScore: v2 ? .max : .sumOfTopTwo)))
        }
        let firstDense = c.optInt("first_k_dense_replace") ?? 0
        let freq = v2 ? 1 : max(c.optInt("moe_layer_freq") ?? 1, 1)
        let layers = (0..<numLayers).map { i in
            LayerSpec(index: i, mixer: attention, ffn: (moe != nil && i >= firstDense && i % freq == 0) ? moe! : dense)
        }

        let quantConfig = c.optObject("quantization_config")
        let quant = quantConfig?.optString("quant_method")

        return ModelArchitecture(
            family: v2 ? "DeepSeek-V2" : "DeepSeek-V3",
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: try c.int("vocab_size"),
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 4096,
            norm: NormSpec(eps: Float(c.optDouble("rms_norm_eps") ?? 1e-6)),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? false,
            activation: activation,
            gatedFFN: true,
            mlpBias: c.optBool("mlp_bias") ?? false,
            embeddingScale: nil,
            finalLogitSoftcap: nil,
            names: .standard,
            rope: rope,
            layers: layers,
            residual: .single,
            ngram: nil,
            mtp: nil,
            bosTokenID: c.optInt("bos_token_id"),
            eosTokenIDs: c.optIntList("eos_token_id"),
            padTokenID: c.optInt("pad_token_id"),
            quantMethod: quant,
            quantization: quantConfig.map(WeightQuantization.parse),
            storedDType: c.optString("torch_dtype") ?? c.optString("dtype"))
    }
}
