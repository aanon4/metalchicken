import Foundation

extension ModelArchitecture {
    /// Bamba (`bamba`), as transformers' modeling_bamba.py builds it: one
    /// stream, pre RMSNorms (input_layernorm, pre_ff_layernorm), each layer
    /// a Mamba2 mixer (`mamba`, the same mixer as Granite 4.0-H's) or GQA
    /// attention (`self_attn`, head_dim**-0.5, half-split rope on the first
    /// partial_rotary_factor of each head), then a dense SwiGLU MLP
    /// (`feed_forward`); final_layernorm. Attention layers from layer_types
    /// or attn_layer_indices. The rope fraction is rope_parameters'
    /// partial_rotary_factor if given there, else 0.5: BambaConfig forces
    /// 0.5 otherwise (even over a top-level partial_rotary_factor).
    /// Defaults are the config class's.
    static func parseBamba(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        let hidden = try c.int("hidden_size")
        let numLayers = try c.int("num_hidden_layers")
        let heads = try c.int("num_attention_heads")
        let kvHeads = c.optInt("num_key_value_heads") ?? heads
        guard hidden > 0, numLayers > 0, heads > 0 else { throw ConfigError.badField("num_attention_heads") }
        guard kvHeads >= 1, heads % kvHeads == 0 else { throw ConfigError.badField("num_key_value_heads") }
        let headDim = c.optInt("head_dim") ?? hidden / heads
        guard headDim > 0 else { throw ConfigError.badField("head_dim") }
        let eps = Float(c.optDouble("rms_norm_eps") ?? 1e-5)
        let mamba = try parseMamba2(c, hidden: hidden, eps: eps)

        let factor = c.optObject("rope_parameters")?.optDouble("partial_rotary_factor") ?? 0.5
        let ropeDim = Int(Double(headDim) * factor)
        guard factor > 0, factor <= 1, ropeDim % 2 == 0, ropeDim > 0 else {
            throw ConfigError.badField("partial_rotary_factor")
        }
        let rope = try parseRope(c, dim: ropeDim, interleaved: false)
        let bias = c.optBool("attention_bias") ?? false
        let attention = MixerSpec.attention(AttentionSpec(
            numHeads: heads, numKVHeads: kvHeads, headDim: headDim,
            softmaxScale: Float(1 / Double(headDim).squareRoot()), outputGate: false, qkNorm: false,
            qkvBias: bias, outputBias: bias, rope: rope))

        let types: [String]
        if let t = c.optStringList("layer_types") ?? c.optStringList("layers_block_type") {
            types = t
        } else {
            let attn = Set(c.optIntList("attn_layer_indices"))
            types = (0..<numLayers).map { attn.contains($0) ? "full_attention" : "linear_attention" }
        }
        guard types.count == numLayers else { throw ConfigError.badField("layer_types") }
        let mixers: [MixerSpec] = try types.map {
            switch $0 {
            case "mamba", "linear_attention": return .mamba2(mamba)
            case "attention", "full_attention": return attention
            default: throw ConfigError.unsupported("layer_types entry '\($0)'")
            }
        }
        let ffn = FFNSpec.dense(intermediateSize: try c.int("intermediate_size"))
        let layers = (0..<numLayers).map { LayerSpec(index: $0, mixer: mixers[$0], ffn: ffn) }
        var names = WeightNames.standard
        names.mlp = "feed_forward"
        names.ffnNorm = "pre_ff_layernorm"
        names.finalNorm = "final_layernorm"

        guard (c.optString("hidden_act") ?? "silu") == "silu" else { throw ConfigError.unsupported("hidden_act") }
        let quantConfig = c.optObject("quantization_config")
        return ModelArchitecture(
            family: "Bamba",
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: try c.int("vocab_size"),
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 262144,
            norm: NormSpec(eps: eps, weightOffset: 0, placement: .pre),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? false,
            activation: .silu,
            gatedFFN: true,
            mlpBias: c.optBool("mlp_bias") ?? false,
            embeddingScale: nil,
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
    }
}
