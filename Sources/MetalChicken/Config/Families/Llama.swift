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
    static func parseLlama(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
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
        switch modelType {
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
        let window = ["qwen2", "qwen3"].contains(modelType) && c.optBool("use_sliding_window") != true
            ? nil : c.optInt("sliding_window")
        var sliding = Array(repeating: false, count: numLayers)
        switch modelType {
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
                qkNorm: modelType == "qwen3", qkvBias: qkvBias, outputBias: outputBias,
                slidingWindow: sliding ? window : nil, rope: rope))
        }
        let ffn = FFNSpec.dense(intermediateSize: try c.int("intermediate_size"))
        let layers = (0..<numLayers).map { LayerSpec(index: $0, mixer: attention(sliding: sliding[$0]), ffn: ffn) }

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
            names: .standard,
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
