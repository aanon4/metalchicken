import Foundation

// Turns a Hugging Face config.json into a model-independent architecture
// description. Nothing downstream reads config.json directly: kernels and the
// layer chain are built from `ModelArchitecture`.

public enum ConfigError: Error, CustomStringConvertible, Equatable {
    case notAnObject
    case missingField(String)
    case badField(String)
    case unsupported(String)

    public var description: String {
        switch self {
        case .notAnObject: "config.json is not a JSON object"
        case .missingField(let f): "config.json is missing required field '\(f)'"
        case .badField(let f): "config.json field '\(f)' has an unexpected type or value"
        case .unsupported(let m): "unsupported model configuration: \(m)"
        }
    }
}

// MARK: - Architecture description

public struct ModelArchitecture: Sendable, Equatable {
    /// `model_type` of the text model (e.g. deepseek_v3, kimi_k2).
    public var modelType: String
    /// `model_type` of the wrapping config when the text model is nested
    /// under `text_config` (e.g. kimi_k25), else nil.
    public var wrapperModelType: String?

    public var vocabSize: Int
    public var hiddenSize: Int
    public var maxPositionEmbeddings: Int
    public var rmsNormEps: Float
    public var tieWordEmbeddings: Bool
    public var activation: Activation

    public var rope: RopeSpec
    public var layers: [LayerSpec]
    /// How blocks read and write the residual stream.
    public var residual: ResidualSpec
    /// Added to every RMSNorm weight: 1 for checkpoints that store (scale - 1)
    /// (Qwen3-Next / Qwen4: out = norm(x) * (1 + w)), else 0.
    public var normWeightOffset: Float
    /// Hashed n-gram embedding injected before one layer (Qwen4 "PLE").
    public var ngram: NGramSpec?
    /// Multi-token-prediction layers stored with the checkpoint (not part of
    /// the main forward pass).
    public var mtp: MTPSpec?

    public var bosTokenID: Int?
    public var eosTokenIDs: [Int]
    public var padTokenID: Int?

    /// Raw `quantization_config.quant_method`, if any.
    public var quantMethod: String?
    /// Interpreted `quantization_config` (nil: unquantised).
    public var quantization: WeightQuantization?
    /// Weight dtype recorded in the config (`torch_dtype` / `dtype`), e.g. bfloat16.
    public var storedDType: String?

    public var numLayers: Int { layers.count }

    /// The MLA spec shared by this model's MLA layers, if it has any.
    public var mla: MLASpec? {
        for l in layers { if case .mla(let m) = l.mixer { return m } }
        return nil
    }
    /// Whether every layer is DeepSeek-shaped (MLA, single residual stream).
    public var isDeepseekShaped: Bool {
        residual == .single && layers.allSatisfy { if case .mla = $0.mixer { true } else { false } }
    }
}

/// How a checkpoint's quantised weights are stored.
public enum WeightQuantization: Sendable, Equatable {
    /// compressed-tensors "pack-quantized", symmetric int4 with one BF16 scale
    /// per `groupSize` inputs (Kimi K2 / K2.6 native). Linear `<p>.weight`
    /// becomes `<p>.weight_packed` (I32 [out, in/8], value k of a word at bits
    /// 4k, stored q+8), `<p>.weight_scale` (BF16 [out, in/groupSize]) and
    /// `<p>.weight_shape` (I32 [2]). `ignore` lists the modules left
    /// unquantised (regexes prefixed "re:", or exact names). `int8Rows` are
    /// the targets of int8 per-row groups (symmetric, F32 scale per row:
    /// `<p>.weight` I8 [rows, d] and `<p>.weight_scale` F32 [rows]); the
    /// converter uses one for Qwen4's n-gram table, which is read on the CPU.
    case int4Grouped(groupSize: Int, ignore: [String], int8Rows: [String] = [])
    /// A scheme this engine does not read yet (e.g. "fp8").
    case unsupported(String)

    static func parse(_ q: Fields) -> WeightQuantization {
        let method = q.optString("quant_method") ?? "unknown"
        let unsupported = WeightQuantization.unsupported(method + (q.optString("format").map { " / " + $0 } ?? ""))
        guard method == "compressed-tensors", q.optString("format") == "pack-quantized",
              let groups = q.optObject("config_groups") else { return unsupported }
        // One int4 group (the routed experts), plus any int8 per-row groups.
        var groupSize: Int? = nil
        var int8Rows: [String] = []
        for key in groups.dict.keys.sorted() {
            guard let g = groups.optObject(key), let w = g.optObject("weights"),
                  w.optString("type") == "int", w.optBool("symmetric") == true, w.optBool("dynamic") != true
            else { return unsupported }
            if w.optInt("num_bits") == 4, w.optString("strategy") == "group", let size = w.optInt("group_size"),
               size > 0, groupSize == nil, (g.optString("format") ?? "pack-quantized") == "pack-quantized" {
                groupSize = size
            } else if w.optInt("num_bits") == 8, w.optString("strategy") == "channel",
                      g.optString("format") == "int-quantized", (w.optString("scale_dtype") ?? "float32") == "float32",
                      let targets = g.dict["targets"] as? [String] {
                int8Rows += targets
            } else {
                return unsupported
            }
        }
        guard let size = groupSize else { return unsupported }
        let ignore = (q.dict["ignore"] as? [String]) ?? []
        return .int4Grouped(groupSize: size, ignore: ignore, int8Rows: int8Rows)
    }
}

public enum Activation: String, Sendable, Equatable {
    case silu
}

/// The token-mixing block of a layer.
public enum MixerSpec: Sendable, Equatable {
    /// DeepSeek multi-head latent attention.
    case mla(MLASpec)
    /// Grouped-query attention whose keys may be chosen by an indexer
    /// (Qwen Sparse Attention); without an indexer, full causal attention.
    case indexedAttention(IndexedAttentionSpec)
    /// Gated DeltaNet linear attention (recurrent state per head).
    case gatedDeltaNet(GatedDeltaNetSpec)
}

/// Qwen-style attention: q projected with a per-head output gate, per-head
/// q/k RMSNorm, partial rope (the first `rope.dim` dims of each head,
/// half-split), grouped KV heads.
public struct IndexedAttentionSpec: Sendable, Equatable {
    public var numHeads: Int
    public var numKVHeads: Int
    public var headDim: Int
    public var softmaxScale: Float
    /// q_proj also produces a sigmoid gate per output element.
    public var outputGate: Bool
    public var indexer: IndexerSpec?
}

/// Picks the keys each query attends to: keys are averaged over consecutive
/// groups of `compressRatio` positions, scored against indexer queries, and
/// the best groups up to `budget` tokens are kept, plus the unfinished group.
public struct IndexerSpec: Sendable, Equatable {
    public var numHeads: Int
    public var numKVHeads: Int
    public var headDim: Int
    public var compressRatio: Int
    public var budget: Int
}

public struct GatedDeltaNetSpec: Sendable, Equatable {
    public var numKeyHeads: Int
    public var numValueHeads: Int
    public var keyHeadDim: Int
    public var valueHeadDim: Int
    public var convKernel: Int

    public var keyDim: Int { numKeyHeads * keyHeadDim }
    public var valueDim: Int { numValueHeads * valueHeadDim }
    /// Channels of the causal convolution: q, k and v.
    public var convDim: Int { 2 * keyDim + valueDim }
}

public enum ResidualSpec: Sendable, Equatable {
    /// One residual stream: x += block(norm(x)).
    case single
    /// Gated hyper-connections: `streams` copies of the hidden state; each
    /// block reads a gated mix of them (low-rank `rank` gate) and adds its
    /// output to each stream with a learned weight. Norms live inside.
    case hyper(streams: Int, rank: Int)

    public var streams: Int { if case .hyper(let n, _) = self { n } else { 1 } }
}

/// Qwen4 hashed n-gram embedding ("PLE"): for each token, bigram and trigram
/// hashes of the preceding tokens (reset after EOS) index a large table;
/// the rows are projected and gated into every residual stream before
/// `layer`.
public struct NGramSpec: Sendable, Equatable {
    /// 0-based index of the layer the embedding is injected before.
    public var layer: Int
    public var ngramSize: Int
    public var headsPerNgram: Int
    public var embedDim: Int
    public var convKernel: Int
    /// Token that resets the n-gram history (and pads it at the start).
    public var resetTokenID: Int
    /// Number of `shard_K` tensors the table is stored in.
    public var tableShards: Int

    /// Hash heads: (ngramSize - 1) * headsPerNgram.
    public var heads: Int { (ngramSize - 1) * headsPerNgram }
    public var headDim: Int { embedDim / heads }
    /// Convolution dilation (= ngramSize).
    public var convDilation: Int { ngramSize }
}

public struct MTPSpec: Sendable, Equatable {
    public var numLayers: Int
    public var mixers: [MixerSpec]
}

/// DeepSeek-style multi-head latent attention.
public struct MLASpec: Sendable, Equatable {
    public var numHeads: Int
    /// nil means no query compression: q is projected straight from the hidden state.
    public var qLoraRank: Int?
    public var kvLoraRank: Int
    public var qkNopeHeadDim: Int
    public var qkRopeHeadDim: Int
    public var vHeadDim: Int
    /// Softmax scale, including the YaRN mscale correction when present.
    public var softmaxScale: Float

    public var qkHeadDim: Int { qkNopeHeadDim + qkRopeHeadDim }
    /// Width of one compressed KV-cache entry (latent + shared rope key).
    public var kvCacheEntryWidth: Int { kvLoraRank + qkRopeHeadDim }
}

public struct RopeSpec: Sendable, Equatable {
    public enum Kind: Sendable, Equatable {
        case standard
        case yarn(YarnSpec)
    }
    public var theta: Double
    /// Rotary dimension (the rope part of each head).
    public var dim: Int
    /// true: rotate interleaved pairs (x0,x1),(x2,x3)...; false: rotate halves.
    public var interleaved: Bool
    public var kind: Kind

    /// Multiplier applied to cos/sin (YaRN "attention_factor"); 1 for standard rope.
    public var attentionFactor: Double {
        if case .yarn(let y) = kind { return y.attentionFactor }
        return 1
    }

    /// Inverse frequency per rotated pair (dim/2 values), matching
    /// transformers' default and YaRN rope initialisation.
    public func inverseFrequencies() -> [Double] {
        let half = dim / 2
        let ext = (0..<half).map { 1.0 / pow(theta, Double(2 * $0) / Double(dim)) }
        guard case .yarn(let y) = kind else { return ext }
        func correctionDim(_ rotations: Double) -> Double {
            Double(dim) * log(Double(y.originalMaxPositionEmbeddings) / (rotations * 2 * .pi)) / (2 * log(theta))
        }
        var low = correctionDim(y.betaFast), high = correctionDim(y.betaSlow)
        if y.truncate { low = floor(low); high = ceil(high) }
        low = max(low, 0); high = min(high, Double(dim - 1))
        if low == high { high += 0.001 }
        return (0..<half).map { i in
            let ramp = min(max((Double(i) - low) / (high - low), 0), 1)
            let extrapolationWeight = 1 - ramp
            let interp = ext[i] / y.factor
            return interp * (1 - extrapolationWeight) + ext[i] * extrapolationWeight
        }
    }
}

public struct YarnSpec: Sendable, Equatable {
    public var factor: Double
    public var originalMaxPositionEmbeddings: Int
    public var betaFast: Double
    public var betaSlow: Double
    public var mscale: Double
    public var mscaleAllDim: Double
    /// Multiplier on cos/sin, explicit or derived as transformers does.
    public var attentionFactor: Double
    public var truncate: Bool

    static func getMscale(_ scale: Double, _ mscale: Double = 1) -> Double {
        scale <= 1 ? 1 : 0.1 * mscale * log(scale) + 1
    }
}

public struct LayerSpec: Sendable, Equatable {
    public var index: Int
    public var mixer: MixerSpec
    public var ffn: FFNSpec
}

public enum FFNSpec: Sendable, Equatable {
    case dense(intermediateSize: Int)
    case moe(MoESpec)

    public var isMoE: Bool { if case .moe = self { true } else { false } }
}

public struct MoESpec: Sendable, Equatable {
    public var numRoutedExperts: Int
    public var numSharedExperts: Int
    public var topK: Int
    public var expertIntermediateSize: Int
    public var router: RouterSpec
    /// Shared experts are one MLP of this width (DeepSeek: numShared * expertIntermediate).
    public var sharedIntermediateSize: Int
    /// The shared expert's output is scaled by sigmoid(gate . x) (Qwen).
    public var sharedExpertGate: Bool

    public init(numRoutedExperts: Int, numSharedExperts: Int, topK: Int, expertIntermediateSize: Int,
                router: RouterSpec, sharedIntermediateSize: Int? = nil, sharedExpertGate: Bool = false) {
        self.numRoutedExperts = numRoutedExperts
        self.numSharedExperts = numSharedExperts
        self.topK = topK
        self.expertIntermediateSize = expertIntermediateSize
        self.router = router
        self.sharedIntermediateSize = sharedIntermediateSize ?? numSharedExperts * expertIntermediateSize
        self.sharedExpertGate = sharedExpertGate
    }
}

public struct RouterSpec: Sendable, Equatable {
    public enum Scoring: String, Sendable, Equatable { case sigmoid, softmax }
    public var scoring: Scoring
    /// Selection-only bias added to scores before top-k (DeepSeek-V3 "noaux_tc").
    public var usesCorrectionBias: Bool
    public var normalizeTopK: Bool
    public var routedScalingFactor: Float
    public var numGroups: Int
    public var topKGroups: Int
}

// MARK: - Parsing

extension ModelArchitecture {
    public static func load(contentsOf url: URL) throws -> ModelArchitecture {
        try parse(json: Data(contentsOf: url))
    }

    /// A model directory: config.json, plus the end-of-sequence IDs of
    /// generation_config.json (what generation stops on in transformers;
    /// Qwen4 lists <|im_end|> there but not in config.json), after config's.
    public static func load(directory: URL) throws -> ModelArchitecture {
        var a = try load(contentsOf: directory.appendingPathComponent("config.json"))
        let gen = directory.appendingPathComponent("generation_config.json")
        if FileManager.default.fileExists(atPath: gen.path) {
            guard let g = try JSONSerialization.jsonObject(with: Data(contentsOf: gen)) as? [String: Any] else {
                throw ConfigError.notAnObject
            }
            let ids: [Int]
            switch g["eos_token_id"] {
            case nil, is NSNull: ids = []
            case let i as Int: ids = [i]
            case let l as [Int]: ids = l
            default: throw ConfigError.badField("generation_config eos_token_id")
            }
            for i in ids where !a.eosTokenIDs.contains(i) { a.eosTokenIDs.append(i) }
        }
        return a
    }

    public static func parse(json data: Data) throws -> ModelArchitecture {
        guard let top = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw ConfigError.notAnObject
        }
        var wrapper: String? = nil
        var root = top
        if let text = top["text_config"] as? [String: Any] {
            wrapper = top["model_type"] as? String
            root = text
        }
        return try parse(Fields(root, outer: wrapper == nil ? nil : top), wrapperModelType: wrapper)
    }

    static let deepseekFamily: Set<String> = ["deepseek_v3", "kimi_k2"]
    static let qwen4Family: Set<String> = ["qwen4_moe_text"]

    static func parse(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        if qwen4Family.contains(modelType) { return try parseQwen4(c, wrapperModelType: wrapperModelType) }
        guard deepseekFamily.contains(modelType) else {
            throw ConfigError.unsupported("model_type '\(modelType)'")
        }

        let act = c.optString("hidden_act") ?? "silu"
        guard let activation = Activation(rawValue: act) else {
            throw ConfigError.unsupported("hidden_act '\(act)'")
        }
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

        // Rope: transformers 5.x uses `rope_parameters`; older configs use
        // `rope_theta` + `rope_scaling`.
        let ropeParams = c.optObject("rope_parameters")
        let ropeScaling = c.optObject("rope_scaling")
        let theta = ropeParams?.optDouble("rope_theta") ?? c.optDouble("rope_theta") ?? 10000
        let ropeSource = ropeParams ?? ropeScaling
        let ropeType = ropeSource?.optString("rope_type") ?? ropeSource?.optString("type") ?? "default"
        let kind: RopeSpec.Kind
        switch ropeType {
        case "default":
            kind = .standard
        case "yarn":
            guard let s = ropeSource else { throw ConfigError.missingField("rope_scaling") }
            let origMax = try s.int("original_max_position_embeddings")
            let factor = try s.optDouble("factor")
                ?? Double(try c.int("max_position_embeddings")) / Double(origMax)
            let mscale = s.optDouble("mscale") ?? 0
            let mscaleAllDim = s.optDouble("mscale_all_dim") ?? 0
            let attentionFactor = s.optDouble("attention_factor")
                ?? ((mscale != 0 && mscaleAllDim != 0)
                    ? YarnSpec.getMscale(factor, mscale) / YarnSpec.getMscale(factor, mscaleAllDim)
                    : YarnSpec.getMscale(factor))
            // transformers treats a 0/missing beta as the default (`or 32` / `or 1`).
            let betaFast = s.optDouble("beta_fast").flatMap { $0 == 0 ? nil : $0 } ?? 32
            let betaSlow = s.optDouble("beta_slow").flatMap { $0 == 0 ? nil : $0 } ?? 1
            kind = .yarn(YarnSpec(
                factor: factor,
                originalMaxPositionEmbeddings: origMax,
                betaFast: betaFast,
                betaSlow: betaSlow,
                mscale: mscale,
                mscaleAllDim: mscaleAllDim,
                attentionFactor: attentionFactor,
                truncate: s.optBool("truncate") ?? true))
        default:
            throw ConfigError.unsupported("rope type '\(ropeType)'")
        }
        // DeepSeek checkpoints (original HF code) rotate interleaved pairs; the
        // transformers 5.x port makes this explicit with `rope_interleave`.
        let interleaved = c.optBool("rope_interleave") ?? true
        let rope = RopeSpec(theta: theta, dim: ropeDim, interleaved: interleaved, kind: kind)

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
            let scoringStr = c.optString("scoring_func") ?? "sigmoid"
            guard let scoring = RouterSpec.Scoring(rawValue: scoringStr) else {
                throw ConfigError.unsupported("scoring_func '\(scoringStr)'")
            }
            // transformers 5.x DeepseekV3 always has the correction bias and
            // drops `topk_method`; older configs say "noaux_tc".
            let topkMethod = c.optString("topk_method") ?? "noaux_tc"
            let bias: Bool
            switch topkMethod {
            case "noaux_tc": bias = true
            case "greedy", "group_limited_greedy": bias = false
            default: throw ConfigError.unsupported("topk_method '\(topkMethod)'")
            }
            let topK = try c.int("num_experts_per_tok")
            guard topK >= 1, topK <= routed else { throw ConfigError.badField("num_experts_per_tok") }
            let groups = c.optInt("n_group") ?? 1
            let topKGroups = c.optInt("topk_group") ?? 1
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
                    normalizeTopK: c.optBool("norm_topk_prob") ?? false,
                    routedScalingFactor: Float(c.optDouble("routed_scaling_factor") ?? 1),
                    numGroups: groups,
                    topKGroups: topKGroups)))
        }
        let firstDense = c.optInt("first_k_dense_replace") ?? 0
        let freq = max(c.optInt("moe_layer_freq") ?? 1, 1)
        let layers = (0..<numLayers).map { i in
            LayerSpec(index: i, mixer: attention, ffn: (moe != nil && i >= firstDense && i % freq == 0) ? moe! : dense)
        }

        let quantConfig = c.optObject("quantization_config")
        let quant = quantConfig?.optString("quant_method")

        return ModelArchitecture(
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: try c.int("vocab_size"),
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 4096,
            rmsNormEps: Float(c.optDouble("rms_norm_eps") ?? 1e-6),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? false,
            activation: activation,
            rope: rope,
            layers: layers,
            residual: .single,
            normWeightOffset: 0,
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

// MARK: - Qwen4

extension ModelArchitecture {
    /// Qwen4-MoE text model (`qwen4_moe_text`, possibly under `text_config`
    /// of `qwen4_moe`): Gated DeltaNet and indexed-attention layers,
    /// hyper-connections, hashed n-gram embedding, softmax router with a
    /// gated shared expert. Vision settings are ignored (text only).
    static func parseQwen4(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
        let act = c.optString("hidden_act") ?? "silu"
        guard let activation = Activation(rawValue: act) else { throw ConfigError.unsupported("hidden_act '\(act)'") }
        if c.optBool("attention_bias") == true { throw ConfigError.unsupported("attention_bias = true") }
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
        let ropeType = rp?.optString("rope_type") ?? "default"
        guard ropeType == "default" else { throw ConfigError.unsupported("rope type '\(ropeType)'") }
        let theta = rp?.optDouble("rope_theta") ?? c.optDouble("rope_theta") ?? 10000
        let partial = rp?.optDouble("partial_rotary_factor") ?? c.optDouble("partial_rotary_factor") ?? 1
        let ropeDim = Int(Double(headDim) * partial)
        guard ropeDim > 0, ropeDim % 2 == 0, ropeDim <= headDim else { throw ConfigError.badField("partial_rotary_factor") }
        let rope = RopeSpec(theta: theta, dim: ropeDim, interleaved: false, kind: .standard)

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
        let attention = MixerSpec.indexedAttention(IndexedAttentionSpec(
            numHeads: heads, numKVHeads: kvHeads, headDim: headDim,
            softmaxScale: Float(1 / Double(headDim).squareRoot()), outputGate: true, indexer: indexer))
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
        return ModelArchitecture(
            modelType: modelType,
            wrapperModelType: wrapperModelType,
            vocabSize: try c.int("vocab_size"),
            hiddenSize: hidden,
            maxPositionEmbeddings: c.optInt("max_position_embeddings") ?? 4096,
            rmsNormEps: Float(c.optDouble("rms_norm_eps") ?? 1e-6),
            tieWordEmbeddings: c.optBool("tie_word_embeddings") ?? false,
            activation: activation,
            rope: rope,
            layers: layers,
            residual: residual,
            normWeightOffset: 1,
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

/// Typed access to a JSON object. `outer`, when set, is consulted for keys
/// missing from the nested text config (token IDs, tie_word_embeddings, ...).
struct Fields {
    let dict: [String: Any]
    let outer: [String: Any]?

    init(_ dict: [String: Any], outer: [String: Any]? = nil) {
        self.dict = dict
        self.outer = outer
    }

    private func value(_ key: String) -> Any? {
        let v = dict[key] ?? outer?[key]
        return v is NSNull ? nil : v
    }

    private func number(_ key: String) throws -> NSNumber? {
        guard let v = value(key) else { return nil }
        guard let n = v as? NSNumber, CFGetTypeID(n) != CFBooleanGetTypeID() else {
            throw ConfigError.badField(key)
        }
        return n
    }

    func optInt(_ key: String) -> Int? {
        guard let n = try? number(key) else { return nil }
        let d = n.doubleValue
        return d == d.rounded() ? n.intValue : nil
    }
    func int(_ key: String) throws -> Int {
        if value(key) == nil { throw ConfigError.missingField(key) }
        guard let v = optInt(key) else { throw ConfigError.badField(key) }
        return v
    }
    func optDouble(_ key: String) -> Double? { (try? number(key))?.doubleValue }
    func double(_ key: String) throws -> Double {
        if value(key) == nil { throw ConfigError.missingField(key) }
        guard let v = optDouble(key) else { throw ConfigError.badField(key) }
        return v
    }
    func optBool(_ key: String) -> Bool? { value(key) as? Bool }
    func optString(_ key: String) -> String? { value(key) as? String }
    func string(_ key: String) throws -> String {
        guard let v = optString(key) else { throw ConfigError.missingField(key) }
        return v
    }
    func optObject(_ key: String) -> Fields? {
        (value(key) as? [String: Any]).map { Fields($0) }
    }
    func optStringList(_ key: String) -> [String]? {
        guard let a = value(key) as? [Any] else { return nil }
        let s = a.compactMap { $0 as? String }
        return s.count == a.count ? s : nil
    }
    /// An int, or a list of ints (eos_token_id may be either).
    func optIntList(_ key: String) -> [Int] {
        if let n = optInt(key) { return [n] }
        return (value(key) as? [Any])?.compactMap { ($0 as? NSNumber)?.intValue } ?? []
    }
}
