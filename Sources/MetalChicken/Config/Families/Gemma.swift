import Foundation

extension ModelArchitecture {
    /// Gemma 3 text models (`gemma3_text`: the 270M / 1B checkpoints, and the
    /// `text_config` of the multimodal `gemma3` ones), as transformers'
    /// modeling_gemma3.py builds them: sandwich (1 + w) RMSNorms (input /
    /// post-attention / pre-FFN / post-FFN), embeddings scaled by
    /// sqrt(hidden), per-head (1 + w) q / k norms, softmax scale
    /// query_pre_attn_scalar^-0.5, gated GELU-tanh MLP, tied head. Layers
    /// alternate sliding-window attention (rope theta rope_local_base_freq,
    /// default 10k) and full attention (rope_theta, default 1M, with the
    /// config's rope scaling), by `layer_types` or every
    /// `sliding_window_pattern`-th (default 6) layer full.
    static func parseGemma3(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        let hidden = try c.int("hidden_size")
        let numLayers = try c.int("num_hidden_layers")
        let heads = try c.int("num_attention_heads")
        let kvHeads = c.optInt("num_key_value_heads") ?? heads
        guard hidden > 0, numLayers > 0, heads > 0 else { throw ConfigError.badField("num_attention_heads") }
        guard kvHeads >= 1, heads % kvHeads == 0 else { throw ConfigError.badField("num_key_value_heads") }
        let headDim = c.optInt("head_dim") ?? 256
        guard headDim > 0, headDim % 2 == 0 else { throw ConfigError.badField("head_dim") }
        if c.optBool("use_bidirectional_attention") == true {
            throw ConfigError.unsupported("bidirectional attention")
        }

        // Layer types: explicit, else every pattern-th layer full.
        let sliding: [Bool]
        if let types = c.optStringList("layer_types") {
            guard types.count == numLayers else { throw ConfigError.badField("layer_types") }
            sliding = try types.map {
                switch $0 {
                case "full_attention": return false
                case "sliding_attention": return true
                default: throw ConfigError.unsupported("layer_types entry '\($0)'")
                }
            }
        } else {
            let pattern = c.optInt("sliding_window_pattern") ?? 6
            guard pattern > 0 else { throw ConfigError.badField("sliding_window_pattern") }
            sliding = (0..<numLayers).map { ($0 + 1) % pattern != 0 }
        }
        let window = c.optInt("sliding_window") ?? 4096
        guard window > 0 else { throw ConfigError.badField("sliding_window") }

        // Rope per layer type: rope_parameters {full_attention, sliding_attention}
        // (transformers 5), else rope_theta + rope_scaling (full) and
        // rope_local_base_freq (sliding).
        func rope(_ params: Fields?, theta: Double) throws -> RopeSpec {
            let type = params?.optString("rope_type") ?? params?.optString("type") ?? "default"
            let t = params?.optDouble("rope_theta") ?? theta
            let kind: RopeSpec.Kind
            switch type {
            case "default": kind = .standard
            case "linear":
                guard let f = params?.optDouble("factor"), f > 0 else { throw ConfigError.badField("rope factor") }
                kind = .linear(factor: f)
            default: throw ConfigError.unsupported("rope type '\(type)'")
            }
            return RopeSpec(theta: t, dim: headDim, interleaved: false, kind: kind)
        }
        let ropeParams = c.optObject("rope_parameters")
        let fullRope: RopeSpec, slidingRope: RopeSpec
        if let rp = ropeParams, rp.optObject("full_attention") != nil || rp.optObject("sliding_attention") != nil {
            fullRope = try rope(rp.optObject("full_attention"), theta: c.optDouble("rope_theta") ?? 1_000_000)
            slidingRope = try rope(rp.optObject("sliding_attention"), theta: c.optDouble("rope_local_base_freq") ?? 10_000)
        } else {
            let theta = ropeParams?.optDouble("rope_theta") ?? c.optDouble("rope_theta") ?? 1_000_000
            fullRope = try rope(ropeParams ?? c.optObject("rope_scaling"), theta: theta)
            slidingRope = RopeSpec(theta: c.optDouble("rope_local_base_freq") ?? 10_000, dim: headDim,
                                   interleaved: false, kind: .standard)
        }

        let scalar = c.optDouble("query_pre_attn_scalar") ?? 256
        guard scalar > 0 else { throw ConfigError.badField("query_pre_attn_scalar") }
        let bias = c.optBool("attention_bias") ?? false
        let softcap = c.optDouble("attn_logit_softcapping").map(Float.init)
        func attention(_ s: Bool) -> MixerSpec {
            .attention(AttentionSpec(
                numHeads: heads, numKVHeads: kvHeads, headDim: headDim,
                softmaxScale: Float(1 / scalar.squareRoot()), outputGate: false, qkNorm: true,
                qkvBias: bias, outputBias: bias, slidingWindow: s ? window : nil, logitSoftcap: softcap,
                rope: s ? slidingRope : fullRope))
        }
        let ffn = FFNSpec.dense(intermediateSize: try c.int("intermediate_size"))
        let layers = (0..<numLayers).map { LayerSpec(index: $0, mixer: attention(sliding[$0]), ffn: ffn) }

        let quantConfig = c.optObject("quantization_config")
        return ModelArchitecture(
            family: "Gemma 3",
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: try c.int("vocab_size"),
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 131_072,
            norm: NormSpec(eps: Float(c.optDouble("rms_norm_eps") ?? 1e-6), weightOffset: 1, placement: .sandwich),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? true,
            activation: try parseActivation(c, key: "hidden_activation", default: "gelu_pytorch_tanh"),
            gatedFFN: true,
            mlpBias: false,
            embeddingScale: Float(Double(hidden).squareRoot()),
            finalLogitSoftcap: c.optDouble("final_logit_softcapping").map(Float.init),
            names: .gemma,
            rope: fullRope,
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
