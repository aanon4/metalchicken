import Foundation

extension ModelArchitecture {
    /// Qwen4-MoE text model (`qwen4_moe_text`, possibly under `text_config`
    /// of `qwen4_moe`): Gated DeltaNet and indexed-attention layers,
    /// hyper-connections, hashed n-gram embedding, softmax router with a
    /// gated shared expert. Vision settings are ignored (text only).
    static func parseQwen4(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        let activation = try parseActivation(c)
        let gateType = c.optString("output_gate_type") ?? "sigmoid"
        guard gateType == "sigmoid" else { throw ConfigError.unsupported("output_gate_type '\(gateType)'") }

        let hidden = try c.int("hidden_size")
        let numLayers = try c.int("num_hidden_layers")
        let heads = try c.int("num_attention_heads")
        let headDim = c.optInt("head_dim") ?? hidden / heads
        let kvHeads = try c.int("num_key_value_heads")
        guard kvHeads >= 1, heads % kvHeads == 0 else { throw ConfigError.badField("num_key_value_heads") }

        // Rope: partial and half-split. M-RoPE sections only matter for
        // image/video positions; for text all three position ids are equal and
        // it reduces to standard rope.
        let rp = c.optObject("rope_parameters")
        let partial = rp?.optDouble("partial_rotary_factor") ?? c.optDouble("partial_rotary_factor") ?? 1
        let ropeDim = Int(Double(headDim) * partial)
        guard ropeDim > 0, ropeDim % 2 == 0, ropeDim <= headDim else { throw ConfigError.badField("partial_rotary_factor") }
        let rope = try parseRope(c, dim: ropeDim, interleaved: false)

        var indexer: IndexerSpec? = nil
        if let ih = c.optInt("indexer_n_heads") {
            let ratio = try c.int("indexer_compress_ratio"), budget = try c.int("indexer_budget")
            guard ratio >= 1, budget >= ratio, budget % ratio == 0 else { throw ConfigError.badField("indexer_budget") }
            let ihd = try c.int("indexer_head_dim")
            guard ihd >= ropeDim else { throw ConfigError.badField("indexer_head_dim") }
            let ikv = c.optInt("indexer_kv_heads") ?? 1
            guard ikv == 1 else { throw ConfigError.unsupported("indexer_kv_heads \(ikv)") }
            indexer = IndexerSpec(numHeads: ih, numKVHeads: ikv, headDim: ihd, compressRatio: ratio, budget: budget)
        }
        let bias = c.optBool("attention_bias") ?? false
        let attention = MixerSpec.attention(AttentionSpec(
            numHeads: heads, numKVHeads: kvHeads, headDim: headDim,
            softmaxScale: Float(1 / Double(headDim).squareRoot()), outputGate: true, qkNorm: true,
            qkvBias: bias, outputBias: bias, rope: rope, indexer: indexer))
        let kh = try c.int("linear_num_key_heads"), vh = try c.int("linear_num_value_heads")
        guard kh >= 1, vh % kh == 0 else { throw ConfigError.badField("linear_num_value_heads") }
        let deltaNet = MixerSpec.gatedDeltaNet(GatedDeltaNetSpec(
            numKeyHeads: kh, numValueHeads: vh, keyHeadDim: try c.int("linear_key_head_dim"),
            valueHeadDim: try c.int("linear_value_head_dim"), convKernel: try c.int("linear_conv_kernel_dim")))

        func mixer(_ type: String, _ field: String) throws -> MixerSpec {
            switch type {
            case "linear_attention": return deltaNet
            case "full_attention", "indexed_attention": return attention
            default: throw ConfigError.unsupported("\(field) entry '\(type)'")
            }
        }
        let types: [String]
        if let t = c.optStringList("layer_types") {
            types = t
        } else if let interval = c.optInt("full_attention_interval"), interval >= 1 {
            types = (0..<numLayers).map { ($0 + 1) % interval == 0 ? "full_attention" : "linear_attention" }
        } else {
            throw ConfigError.missingField("layer_types")
        }
        guard types.count == numLayers else { throw ConfigError.badField("layer_types") }

        let experts = try c.int("num_experts"), topK = try c.int("num_experts_per_tok")
        guard topK >= 1, topK <= experts else { throw ConfigError.badField("num_experts_per_tok") }
        if let step = c.optInt("decoder_sparse_step"), step != 1 { throw ConfigError.unsupported("decoder_sparse_step \(step)") }
        if let only = c.dict["mlp_only_layers"] as? [Any], !only.isEmpty { throw ConfigError.unsupported("mlp_only_layers") }
        let sharedInter = c.optInt("shared_expert_intermediate_size") ?? 0
        let moe = FFNSpec.moe(MoESpec(
            numRoutedExperts: experts, numSharedExperts: sharedInter > 0 ? 1 : 0, topK: topK,
            expertIntermediateSize: try c.int("moe_intermediate_size"),
            router: RouterSpec(scoring: .softmax, usesCorrectionBias: false,
                               normalizeTopK: c.optBool("norm_topk_prob") ?? true,
                               routedScalingFactor: 1, numGroups: 1, topKGroups: 1),
            sharedIntermediateSize: sharedInter, sharedExpertGate: sharedInter > 0))
        let layers = try types.enumerated().map { i, t in
            LayerSpec(index: i, mixer: try mixer(t, "layer_types"), ffn: moe)
        }

        let streams = c.optInt("hc_count") ?? 1
        let residual: ResidualSpec = streams > 1 ? .hyper(streams: streams, rank: try c.int("hc_lowrank")) : .single
        guard streams >= 1 else { throw ConfigError.badField("hc_count") }

        let eos = c.optIntList("eos_token_id")
        var ngram: NGramSpec? = nil
        let pleIDs = c.optIntList("ple_layer_ids")
        if !pleIDs.isEmpty {
            guard pleIDs.count == 1 else { throw ConfigError.unsupported("n-gram embedding at \(pleIDs.count) layers") }
            let id = pleIDs[0]   // one-indexed
            guard id >= 1, id <= numLayers else { throw ConfigError.badField("ple_layer_ids") }
            guard case .hyper = residual else { throw ConfigError.unsupported("n-gram embedding without hyper-connections") }
            let n = c.optInt("ngram_size") ?? 3, perHead = try c.int("heads_per_ngram")
            let dim = try c.int("ple_embed_dim")
            guard n >= 2, perHead >= 1, dim % ((n - 1) * perHead) == 0 else { throw ConfigError.badField("ple_embed_dim") }
            guard let reset = eos.first else { throw ConfigError.missingField("eos_token_id") }
            ngram = NGramSpec(layer: id - 1, ngramSize: n, headsPerNgram: perHead, embedDim: dim,
                              convKernel: try c.int("ple_conv_kernel_size"), resetTokenID: reset,
                              tableShards: c.optInt("split_ngram_parts") ?? 512)
        }

        var mtp: MTPSpec? = nil
        let mtpLayers = c.optInt("num_mtp_layers") ?? c.optInt("mtp_num_hidden_layers") ?? 0
        if mtpLayers > 0 {
            let t = c.optStringList("mtp_layer_types") ?? c.optObject("mtp")?.optStringList("layer_types")
                ?? Array(repeating: "full_attention", count: mtpLayers)
            guard t.count == mtpLayers else { throw ConfigError.badField("mtp_layer_types") }
            mtp = MTPSpec(numLayers: mtpLayers, mixers: try t.map { try mixer($0, "mtp_layer_types") })
        }

        let quantConfig = c.optObject("quantization_config")
        var names = WeightNames.standard
        // The published checkpoint nests the text model (multimodal wrapper).
        names.roots = ["model.language_model.", "model."]
        return ModelArchitecture(
            family: "Qwen4",
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: try c.int("vocab_size"),
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 4096,
            norm: NormSpec(eps: Float(c.optDouble("rms_norm_eps") ?? 1e-6), weightOffset: 1),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? false,
            activation: activation,
            gatedFFN: true,
            mlpBias: false,
            embeddingScale: nil,
            finalLogitSoftcap: nil,
            names: names,
            rope: rope,
            layers: layers,
            residual: residual,
            ngram: ngram,
            mtp: mtp,
            bosTokenID: c.optInt("bos_token_id"),
            eosTokenIDs: eos,
            padTokenID: c.optInt("pad_token_id"),
            quantMethod: quantConfig?.optString("quant_method"),
            quantization: quantConfig.map(WeightQuantization.parse),
            storedDType: c.optString("torch_dtype") ?? c.optString("dtype"))
    }
}
