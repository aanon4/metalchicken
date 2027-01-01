import Foundation

/// A block draft (DFlash2 and alike): a small model that guesses a whole
/// block of tokens in one pass from rows it reads out of the main model, which
/// then checks them. Described by its own config.json, like any model;
/// `tools/reference/dflash2_model.py` is the same in PyTorch.
public struct BlockDraftSpec: Sendable, Equatable {
    /// Rows of the main model a draft reads.
    public enum Source: Sendable, Equatable {
        /// The residual stream as it enters the layer (the mean of several streams).
        case residual
        /// The normed input of the layer's mixer (hyper-connections: the streams' mix).
        case mixerInput
    }
    public struct Read: Sendable, Equatable {
        public var source: Source
        /// The main model's layer; `residual` at its layer count: what leaves the last.
        public var layer: Int
    }

    public var hidden, vocabSize, layers, intermediate: Int
    public var normEps: Float
    /// Its window counts from a row's own position, or with `causal` false from the block's end.
    public var attention: AttentionSpec
    /// Rows of a block see only the rows before them (and themselves).
    public var causal: Bool
    /// The last token and the tokens guessed.
    public var blockSize: Int
    public var maskToken: Int
    /// In the order their rows lie side by side.
    public var reads: [Read]
    /// Taps and values per kernel of the convolutions around each block (0 taps: none).
    public var convTaps, convGroup: Int
    /// Rank and candidates per row of the selector (0: the head's best tokens are the guesses).
    public var selectorRank, selectorTopK: Int
    public var quantization: WeightQuantization?

    /// Tokens guessed at once.
    public var guesses: Int { blockSize - 1 }
    /// What a draft made to see the whole conversation sees here: every token more is memory for each chat (gpt-oss-20b's:
    /// 32 KB), and the main model checks the guesses anyway.
    static let fullWindow = 4096
    var window: Int { attention.slidingWindow! }

    public static func load(directory: URL, for arch: ModelArchitecture) throws -> BlockDraftSpec {
        try parse(json: Data(contentsOf: directory.appendingPathComponent("config.json")), for: arch)
    }

    /// Refuses what it does not know: a setting left unread would only show as bad guesses.
    static func parse(json: Data, for arch: ModelArchitecture) throws -> BlockDraftSpec {
        guard let top = try JSONSerialization.jsonObject(with: json) as? [String: Any] else { throw ConfigError.notAnObject }
        let c = Fields(top)
        func no(_ what: String) -> ConfigError { .unsupported("draft model: \(what)") }
        guard (c.optStringList("architectures") ?? []).contains(where: { $0.hasPrefix("DFlash") }), let f = c.optObject("dflash_config") else {
            throw no("not a DFlash draft (\(c.optStringList("architectures")?.joined(separator: ", ") ?? "no architectures"))")
        }
        let known: Set<String> = ["block_size", "target_layer_ids", "num_target_layers", "mask_token_id", "mask_token", "attention_mode",
                                  "conv_kernel_size", "conv_group_size", "selector_rank", "selector_top_k", "output_multiplier",
                                  "final_logit_softcapping", "projector_type", "attention_sink_bias", "attention_value_scale",
                                  "target_hidden_reduction", "capture_final_norm"]
        if let k = f.dict.keys.sorted().first(where: { !known.contains($0) && !(f.dict[$0] is NSNull) }) { throw no("dflash_config.\(k)") }
        for k in ["final_logit_softcapping", "projector_type", "attention_value_scale"] where !(f.dict[k] is NSNull?) { throw no("dflash_config.\(k)") }
        guard (f.optString("attention_mode") ?? "gqa") == "gqa", (f.optDouble("output_multiplier") ?? 1) == 1 else {
            throw no("attention_mode or output_multiplier")
        }
        for (o, k) in [(f, "attention_sink_bias"), (f, "capture_final_norm"), (c, "attention_sink_bias")]
        where o.optBool(k) == true { throw no(k) }
        guard (c.optString("hidden_act") ?? "silu") == "silu" else { throw no("hidden_act") }
        guard (c.optObject("rope_parameters")?.optDouble("rope_theta") ?? c.optDouble("rope_theta")) != nil else { throw ConfigError.missingField("rope_theta") }
        guard (c.optDouble("partial_rotary_factor") ?? 1) == 1 else { throw no("partial_rotary_factor") }

        let hidden = try c.int("hidden_size"), vocab = try c.int("vocab_size"), layers = try c.int("num_hidden_layers")
        guard (c.optInt("draft_vocab_size") ?? vocab) == vocab else { throw no("draft_vocab_size") }
        guard hidden == arch.hiddenSize, vocab == arch.vocabSize else {
            throw no("made for another model (hidden size \(hidden), vocabulary \(vocab); this one has \(arch.hiddenSize), \(arch.vocabSize))")
        }
        guard arch.embeddingScale == nil, !arch.embeddingNorm else { throw no("beside a model that scales or norms its embeddings") }
        guard arch.loop == nil else { throw no("beside a looped model") }
        let kinds = Set(c.optStringList("layer_types") ?? []), sliding = c.optBool("use_sliding_window") != false ? c.optInt("sliding_window") : nil
        guard kinds.isSubset(of: ["sliding_attention", "full_attention"]), sliding.map({ $0 > 0 }) ?? !kinds.contains("sliding_attention") else {
            throw no("layer_types or sliding_window")
        }
        // One window for all layers; those without one among others with one: that.
        let window = kinds == ["full_attention"] ? fullWindow : sliding ?? fullWindow
        let heads = try c.int("num_attention_heads"), kv = c.optInt("num_key_value_heads") ?? heads
        let dim = c.optInt("head_dim") ?? hidden / max(heads, 1)
        let block = try f.optInt("block_size") ?? c.int("block_size"), mask = try f.int("mask_token_id")
        let taps = f.optInt("conv_kernel_size") ?? 0, group = f.optInt("conv_group_size") ?? 0
        let rank = f.optInt("selector_rank") ?? 0, topK = f.optInt("selector_top_k") ?? 0
        guard block > 1, block <= 32, mask >= 0, mask < vocab, layers > 0, heads > 0, kv > 0, heads % kv == 0, dim > 0, dim % 2 == 0,
              taps >= 0, taps <= 8, taps == 0 || group > 0 && group % 4 == 0 && hidden % group == 0, (rank > 0) == (topK > 0), topK >= 0, topK <= 64
        else { throw no("sizes out of range") }

        guard let ids = f.dict["target_layer_ids"] as? [Int], !ids.isEmpty else { throw ConfigError.missingField("dflash_config.target_layer_ids") }
        let streams = arch.residual.streams
        let how = f.optString("target_hidden_reduction") ?? "none"
        let reads: [Read] = try ids.map { id in
            switch how {
            case "none" where streams == 1, "stream_mean" where streams > 1:
                // What layer `id` writes; an n-gram embedding would be added before the next reads it.
                guard arch.ngram?.layer != id + 1 else { throw no("reads the layer before the n-gram embedding") }
                return Read(source: .residual, layer: id + 1)
            case "next_layer_mix": return Read(source: .mixerInput, layer: id + 1)
            case "none": throw no("target_hidden_reduction is needed: this model has \(streams) residual streams")
            default: throw no("target_hidden_reduction \(how)")
            }
        }
        for r in reads {
            let last = r.source == .residual ? arch.numLayers : arch.numLayers - 1
            guard r.layer > 0, r.layer <= last, r.source == .residual || !arch.layers[r.layer].mixers.isEmpty else {
                throw no("target_layer_ids: no such row in this model")
            }
        }
        let rope = try ModelArchitecture.parseRope(c, dim: dim, interleaved: false)
        switch rope.kind {
        case .standard, .yarn: break
        default: throw no("rope_type")
        }
        var attention = AttentionSpec(numHeads: heads, numKVHeads: kv, headDim: dim, softmaxScale: 1 / Float(dim).squareRoot(), qkNorm: true,
                                      slidingWindow: window, rope: rope)
        if c.optBool("attention_bias") == true { (attention.qkvBias, attention.outputBias) = (true, true) }
        return BlockDraftSpec(hidden: hidden, vocabSize: vocab, layers: layers, intermediate: try c.int("intermediate_size"),
                              normEps: Float(try c.double("rms_norm_eps")), attention: attention, causal: c.optBool("is_causal") ?? false,
                              blockSize: block, maskToken: mask, reads: reads, convTaps: taps, convGroup: group, selectorRank: rank,
                              selectorTopK: topK, quantization: c.optObject("quantization_config").map(WeightQuantization.parse))
    }
}
