import Foundation

extension ModelArchitecture {
    /// The Llama-shaped dense family: Llama (2, 3.x, SmolLM), Mistral, Qwen2
    /// / 2.5, Qwen3. Pre-norm RMSNorm decoder with grouped-query attention,
    /// half-split rope and a gated SiLU MLP; members differ in switches
    /// (as transformers' modeling files set them):
    ///  - llama: `attention_bias` on q / k / v / o, `mlp_bias`, rope scaling
    ///  - mistral: no biases; `sliding_window` (when set) on every layer
    ///  - qwen2: q / k / v biases always, o none; sliding layers by
    ///    `layer_types` (or `use_sliding_window` + `max_window_layers`)
    ///  - qwen3: per-head q / k norms; `attention_bias` on q / k / v / o;
    ///    sliding layers as qwen2
    /// and their MoE members, attention as the dense relative:
    ///  - mixtral (as mistral): every layer MoE, softmax top-k renormalized
    ///    (`num_local_experts`, experts `intermediate_size` wide;
    ///    `block_sparse_moe.experts.N.w1 / w3 / w2`)
    ///  - qwen2_moe (as qwen2), qwen3_moe (as qwen3): MoE layers every
    ///    `decoder_sparse_step` except `mlp_only_layers` (dense
    ///    `intermediate_size`), experts `moe_intermediate_size`, softmax
    ///    top-k renormalized if `norm_topk_prob`; qwen2_moe adds a shared
    ///    expert (`shared_expert_intermediate_size`) with a sigmoid gate
    static func parseLlama(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        // The dense relative whose attention a MoE member shares.
        let base = ["mixtral": "mistral", "qwen2_moe": "qwen2", "qwen3_moe": "qwen3"][modelType] ?? modelType
        let hidden = try c.int("hidden_size")
        let numLayers = try c.int("num_hidden_layers")
        let heads = try c.int("num_attention_heads")
        let kvHeads = c.optInt("num_key_value_heads") ?? heads
        guard hidden > 0, numLayers > 0, heads > 0 else { throw ConfigError.badField("num_attention_heads") }
        guard kvHeads >= 1, heads % kvHeads == 0 else { throw ConfigError.badField("num_key_value_heads") }
        let headDim = c.optInt("head_dim") ?? hidden / heads
        guard headDim > 0, headDim % 2 == 0 else { throw ConfigError.badField("head_dim") }
        let partial = c.optObject("rope_parameters")?.optDouble("partial_rotary_factor")
            ?? c.optDouble("partial_rotary_factor") ?? 1
        let ropeDim = Int(Double(headDim) * partial)
        guard ropeDim > 0, ropeDim % 2 == 0, ropeDim <= headDim else { throw ConfigError.badField("partial_rotary_factor") }
        let rope = try parseRope(c, dim: ropeDim, interleaved: false)

        let qkvBias: Bool, outputBias: Bool
        switch base {
        case "qwen2": qkvBias = true; outputBias = false
        case "mistral": qkvBias = false; outputBias = false
        default:
            let b = c.optBool("attention_bias") ?? false
            qkvBias = b; outputBias = b
        }
        let mlpBias = modelType == "llama" ? c.optBool("mlp_bias") ?? false : false

        // Sliding-window layers. Qwen2 / Qwen3 configs drop sliding_window
        // unless use_sliding_window is set (even for layers layer_types marks
        // sliding), as their configuration classes do.
        let window = ["qwen2", "qwen3"].contains(base) && c.optBool("use_sliding_window") != true
            ? nil : c.optInt("sliding_window")
        var sliding = Array(repeating: false, count: numLayers)
        switch base {
        case "mistral":
            if window != nil { sliding = Array(repeating: true, count: numLayers) }
        case "qwen2", "qwen3":
            if let types = c.optStringList("layer_types") {
                guard types.count == numLayers else { throw ConfigError.badField("layer_types") }
                sliding = try types.map {
                    switch $0 {
                    case "full_attention": return false
                    case "sliding_attention": return true
                    default: throw ConfigError.unsupported("layer_types entry '\($0)'")
                    }
                }
            } else if window != nil {
                let from = c.optInt("max_window_layers") ?? numLayers
                sliding = (0..<numLayers).map { $0 >= from }
            }
            if window == nil { sliding = Array(repeating: false, count: numLayers) }
        default:
            break
        }

        func attention(sliding: Bool) -> MixerSpec {
            .attention(AttentionSpec(
                numHeads: heads, numKVHeads: kvHeads, headDim: headDim,
                softmaxScale: Float(1 / Double(headDim).squareRoot()), outputGate: false,
                qkNorm: base == "qwen3", qkvBias: qkvBias, outputBias: outputBias,
                slidingWindow: sliding ? window : nil, rope: rope))
        }
        let ffns = try Self.llamaFFNs(c, modelType: modelType, numLayers: numLayers)
        let layers = (0..<numLayers).map { LayerSpec(index: $0, mixer: attention(sliding: sliding[$0]), ffn: ffns[$0]) }

        let quantConfig = c.optObject("quantization_config")
        return ModelArchitecture(
            family: "Llama",
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: try c.int("vocab_size"),
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 4096,
            norm: NormSpec(eps: Float(c.optDouble("rms_norm_eps") ?? 1e-6)),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? false,
            activation: try parseActivation(c),
            gatedFFN: true,
            mlpBias: mlpBias,
            embeddingScale: nil,
            finalLogitSoftcap: nil,
            names: modelType == "mixtral" ? .mixtral : .standard,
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
    }

    /// Each layer's FFN: dense, or for the MoE members, as their modeling
    /// files choose.
    static func llamaFFNs(_ c: Fields, modelType: String, numLayers: Int) throws -> [FFNSpec] {
        func router(normalize: Bool) -> RouterSpec {
            RouterSpec(scoring: .softmax, usesCorrectionBias: false, normalizeTopK: normalize,
                       routedScalingFactor: 1, numGroups: 1, topKGroups: 1)
        }
        func positive(_ key: String) throws -> Int {
            let v = try c.int(key)
            guard v > 0 else { throw ConfigError.badField(key) }
            return v
        }
        // The expert count under either name (transformers' attribute_map
        // aliases num_experts and num_local_experts; it writes the latter).
        func numExperts() throws -> Int {
            try positive(c.optInt("num_local_experts") != nil ? "num_local_experts" : "num_experts")
        }
        switch modelType {
        case "mixtral":
            let experts = try numExperts(), topK = try positive("num_experts_per_tok")
            guard topK <= experts else { throw ConfigError.badField("num_experts_per_tok") }
            let moe = FFNSpec.moe(MoESpec(numRoutedExperts: experts, numSharedExperts: 0, topK: topK,
                                          expertIntermediateSize: try positive("intermediate_size"),
                                          router: router(normalize: true)))
            return Array(repeating: moe, count: numLayers)
        case "qwen2_moe", "qwen3_moe":
            let experts = try numExperts(), topK = try positive("num_experts_per_tok")
            guard topK <= experts else { throw ConfigError.badField("num_experts_per_tok") }
            let step = c.optInt("decoder_sparse_step") ?? 1
            guard step > 0 else { throw ConfigError.badField("decoder_sparse_step") }
            let denseOnly = Set(c.optIntList("mlp_only_layers") ?? [])
            let shared = modelType == "qwen2_moe" ? c.optInt("shared_expert_intermediate_size") ?? 0 : 0
            let moe = FFNSpec.moe(MoESpec(
                numRoutedExperts: experts, numSharedExperts: shared > 0 ? 1 : 0, topK: topK,
                expertIntermediateSize: try positive("moe_intermediate_size"),
                router: router(normalize: c.optBool("norm_topk_prob") ?? false),
                sharedIntermediateSize: shared, sharedExpertGate: shared > 0))
            let dense = FFNSpec.dense(intermediateSize: try c.int("intermediate_size"))
            return (0..<numLayers).map { !denseOnly.contains($0) && ($0 + 1) % step == 0 ? moe : dense }
        default:
            return Array(repeating: .dense(intermediateSize: try c.int("intermediate_size")), count: numLayers)
        }
    }
}
