import Foundation

extension ModelArchitecture {
    /// Falcon-H1 (`falcon_h1`), as transformers' modeling_falcon_h1.py
    /// builds it: one stream, pre RMSNorms (input_layernorm,
    /// pre_ff_layernorm); every layer runs a Mamba2 mixer (`mamba`) and GQA
    /// attention (`self_attn`) side by side on the normed input, the mixer
    /// on it times ssm_in_multiplier and attention on it times
    /// attention_in_multiplier, their outputs times ssm_out_multiplier /
    /// attention_out_multiplier summed into the residual; then a dense
    /// SwiGLU MLP (`feed_forward`: gate times mlp_multipliers[0] before the
    /// activation, output times [1]); final_layernorm. Mamba2's in_proj
    /// sections times ssm_multipliers (z, x, B, C, dt), its output gate and
    /// norm by mamba_rms_norm / mamba_norm_before_gate, width mamba_d_ssm
    /// (absent: the class's 1024; null: mamba_expand * hidden). Keys times
    /// key_multiplier before rope (folded into the softmax scale: rope and
    /// the score are linear in k). Embeddings times embedding_multiplier,
    /// logits times lm_head_multiplier. Defaults are the config class's.
    static func parseFalconH1(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        let hidden = try c.int("hidden_size")
        let numLayers = try c.int("num_hidden_layers")
        let heads = try c.int("num_attention_heads")
        let kvHeads = c.optInt("num_key_value_heads") ?? 8
        guard hidden > 0, numLayers > 0, heads > 0 else { throw ConfigError.badField("num_attention_heads") }
        guard kvHeads >= 1, heads % kvHeads == 0 else { throw ConfigError.badField("num_key_value_heads") }
        let headDim = c.optInt("head_dim") ?? hidden / heads
        guard headDim > 0, headDim % 2 == 0 else { throw ConfigError.badField("head_dim") }
        let eps = Float(c.optDouble("rms_norm_eps") ?? 1e-5)
        guard (c.optString("hidden_act") ?? "silu") == "silu" else {
            throw ConfigError.unsupported("hidden_act")   // also the Mamba2 convolution's activation
        }

        func scale(_ key: String) -> Float? {
            let v = Float(c.optDouble(key) ?? 1)
            return v == 1 ? nil : v
        }
        let inner = c.contains("mamba_d_ssm") ? c.optInt("mamba_d_ssm") : 1024
        var mamba = try parseMamba2(c, hidden: hidden, eps: eps, inner: inner)
        if c.optBool("projectors_bias") ?? false { mamba.projBias = true }   // out_proj bias (refused)
        mamba.outputNorm = !(c.optBool("mamba_rms_norm") ?? false) ? .gateOnly
            : (c.optBool("mamba_norm_before_gate") ?? true) ? .normThenGate : .gateThenNorm
        if let m = c.optDoubleList("ssm_multipliers") {
            guard m.count == 5 else { throw ConfigError.badField("ssm_multipliers") }
            if m.contains(where: { $0 != 1 }) { mamba.projScales = m.map(Float.init) }
        }

        let rope = try parseRope(c, dim: headDim, interleaved: false)
        let bias = c.optBool("attention_bias") ?? false
        let keyScale = Double(c.optDouble("key_multiplier") ?? 1)
        let attention = MixerSpec.attention(AttentionSpec(
            numHeads: heads, numKVHeads: kvHeads, headDim: headDim,
            softmaxScale: Float(keyScale / Double(headDim).squareRoot()), outputGate: false, qkNorm: false,
            qkvBias: bias, outputBias: bias, rope: rope))
        let mixers = [MixerBranch(.mamba2(mamba), inputScale: scale("ssm_in_multiplier"),
                                  outputScale: scale("ssm_out_multiplier")),
                      MixerBranch(attention, inputScale: scale("attention_in_multiplier"),
                                  outputScale: scale("attention_out_multiplier"))]
        let ffn = FFNSpec.dense(intermediateSize: c.optInt("intermediate_size") ?? 14336)
        let layers = (0..<numLayers).map { LayerSpec(index: $0, mixers: mixers, ffn: ffn) }
        var names = WeightNames.standard
        names.mlp = "feed_forward"
        names.ffnNorm = "pre_ff_layernorm"
        names.finalNorm = "final_layernorm"

        var mlpGate: Float? = nil, mlpOut: Float? = nil
        if let m = c.optDoubleList("mlp_multipliers") {
            guard m.count == 2 else { throw ConfigError.badField("mlp_multipliers") }
            mlpGate = m[0] == 1 ? nil : Float(m[0])
            mlpOut = m[1] == 1 ? nil : Float(m[1])
        }
        let quantConfig = c.optObject("quantization_config")
        var a = ModelArchitecture(
            family: "Falcon-H1",
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: c.optInt("vocab_size") ?? 128000,
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 8192,
            norm: NormSpec(eps: eps, weightOffset: 0, placement: .pre),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? false,
            activation: .silu,
            gatedFFN: true,
            mlpBias: c.optBool("mlp_bias") ?? false,
            embeddingScale: scale("embedding_multiplier"),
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
        a.logitScale = scale("lm_head_multiplier")
        a.mlpGateScale = mlpGate
        a.mlpOutputScale = mlpOut
        return a
    }
}
