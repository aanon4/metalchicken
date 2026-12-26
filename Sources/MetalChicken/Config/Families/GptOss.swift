import Foundation

extension ModelArchitecture {
    /// gpt-oss (`gpt_oss`: gpt-oss-20b / 120b), as transformers'
    /// modeling_gpt_oss.py builds it: pre RMSNorms on one stream, GQA
    /// attention with q / k / v / o biases and a learned softmax sink per head,
    /// layers alternating sliding-window (128) and full attention (by
    /// `layer_types`, else even layers sliding), half-split YaRN rope (theta
    /// 150k, factor 32, cos / sin times the attention factor), softmax scale
    /// head_dim^-0.5; every layer MoE: router logits with a bias, top-k then
    /// a softmax over the selected (= our softmax router renormalized),
    /// experts with biases and the clamped GLU (swiglu_alpha 1.702,
    /// swiglu_limit 7). Defaults are the config class's.
    static func parseGptOss(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        let hidden = try c.int("hidden_size")
        let numLayers = try c.int("num_hidden_layers")
        let heads = try c.int("num_attention_heads")
        let kvHeads = c.optInt("num_key_value_heads") ?? heads
        guard hidden > 0, numLayers > 0, heads > 0 else { throw ConfigError.badField("num_attention_heads") }
        guard kvHeads >= 1, heads % kvHeads == 0 else { throw ConfigError.badField("num_key_value_heads") }
        let headDim = c.optInt("head_dim") ?? hidden / heads
        guard headDim > 0, headDim % 2 == 0 else { throw ConfigError.badField("head_dim") }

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
            sliding = (0..<numLayers).map { ($0 + 1) % 2 != 0 }
        }
        let window = c.optInt("sliding_window") ?? 128
        guard window > 0 else { throw ConfigError.badField("sliding_window") }

        // Rope: the config's, else the config class's YaRN default.
        let rope: RopeSpec
        if c.optObject("rope_parameters")?.optString("rope_type") != nil || c.optObject("rope_scaling") != nil {
            rope = try parseRope(c, dim: headDim, interleaved: false)
        } else {
            let factor = 32.0
            rope = RopeSpec(theta: c.optObject("rope_parameters")?.optDouble("rope_theta") ?? c.optDouble("rope_theta") ?? 150_000,
                            dim: headDim, interleaved: false,
                            kind: .yarn(YarnSpec(factor: factor, originalMaxPositionEmbeddings: 4096, betaFast: 32,
                                                 betaSlow: 1, mscale: 0, mscaleAllDim: 0,
                                                 attentionFactor: YarnSpec.getMscale(factor), truncate: false)))
        }

        let bias = c.optBool("attention_bias") ?? true
        func attention(_ s: Bool) -> MixerSpec {
            .attention(AttentionSpec(
                numHeads: heads, numKVHeads: kvHeads, headDim: headDim,
                softmaxScale: Float(1 / Double(headDim).squareRoot()), outputGate: false, qkNorm: false,
                qkvBias: bias, outputBias: bias, slidingWindow: s ? window : nil, sinks: true, rope: rope))
        }
        let experts = c.optInt("num_local_experts") ?? c.optInt("num_experts") ?? 128
        let topK = c.optInt("num_experts_per_tok") ?? c.optInt("experts_per_token") ?? 4
        guard experts > 0, topK > 0, topK <= experts else { throw ConfigError.badField("num_experts_per_tok") }
        let alpha = c.optDouble("swiglu_alpha") ?? 1.702, limit = c.optDouble("swiglu_limit") ?? 7.0
        var router = RouterSpec(scoring: .softmax, usesCorrectionBias: false, normalizeTopK: true,
                                routedScalingFactor: 1, numGroups: 1, topKGroups: 1)
        router.logitBias = true
        let moe = MoESpec(numRoutedExperts: experts, numSharedExperts: 0, topK: topK,
                          expertIntermediateSize: c.optInt("intermediate_size") ?? 2880, router: router,
                          expertBias: true, expertActivation: .clampedSwiGLU(alpha: Float(alpha), limit: Float(limit)))
        let layers = (0..<numLayers).map { LayerSpec(index: $0, mixer: attention(sliding[$0]), ffn: .moe(moe)) }
        var names = WeightNames.standard
        names.router = "router"

        let quantConfig = c.optObject("quantization_config")
        return ModelArchitecture(
            family: "gpt-oss",
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: try c.int("vocab_size"),
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 131_072,
            norm: NormSpec(eps: Float(c.optDouble("rms_norm_eps") ?? 1e-5), weightOffset: 0, placement: .pre),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? false,
            activation: .silu,
            gatedFFN: true,
            mlpBias: false,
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
