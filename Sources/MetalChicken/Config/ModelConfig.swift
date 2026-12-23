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

    public var attention: AttentionSpec
    public var rope: RopeSpec
    public var layers: [LayerSpec]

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
}

/// How a checkpoint's quantised weights are stored.
public enum WeightQuantization: Sendable, Equatable {
    /// compressed-tensors "pack-quantized", symmetric int4 with one BF16 scale
    /// per `groupSize` inputs (Kimi K2 / K2.6 native). Linear `<p>.weight`
    /// becomes `<p>.weight_packed` (I32 [out, in/8], value k of a word at bits
    /// 4k, stored q+8), `<p>.weight_scale` (BF16 [out, in/groupSize]) and
    /// `<p>.weight_shape` (I32 [2]). `ignore` lists the modules left
    /// unquantised (regexes prefixed "re:", or exact names).
    case int4Grouped(groupSize: Int, ignore: [String])
    /// A scheme this engine does not read yet (e.g. "fp8").
    case unsupported(String)

    static func parse(_ q: Fields) -> WeightQuantization {
        let method = q.optString("quant_method") ?? "unknown"
        guard method == "compressed-tensors", q.optString("format") == "pack-quantized",
              let groups = q.optObject("config_groups"), groups.dict.count == 1,
              let g = groups.optObject(groups.dict.keys.first!), let w = g.optObject("weights"),
              w.optInt("num_bits") == 4, w.optString("type") == "int", w.optBool("symmetric") == true,
              w.optString("strategy") == "group", let size = w.optInt("group_size"), size > 0,
              w.optBool("dynamic") != true
        else { return .unsupported(method + (q.optString("format").map { " / " + $0 } ?? "")) }
        let ignore = (q.dict["ignore"] as? [String]) ?? []
        return .int4Grouped(groupSize: size, ignore: ignore)
    }
}

public enum Activation: String, Sendable, Equatable {
    case silu
}

public enum AttentionSpec: Sendable, Equatable {
    case mla(MLASpec)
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

    /// Shared experts are one MLP of width numShared * expertIntermediate.
    public var sharedIntermediateSize: Int { numSharedExperts * expertIntermediateSize }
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

    static func parse(_ c: Fields, wrapperModelType: String?) throws -> ModelArchitecture {
        let modelType = try c.string("model_type")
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

        let attention = AttentionSpec.mla(MLASpec(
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
            LayerSpec(index: i, ffn: (moe != nil && i >= firstDense && i % freq == 0) ? moe! : dense)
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
            attention: attention,
            rope: rope,
            layers: layers,
            bosTokenID: c.optInt("bos_token_id"),
            eosTokenIDs: c.optIntList("eos_token_id"),
            padTokenID: c.optInt("pad_token_id"),
            quantMethod: quant,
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
    /// An int, or a list of ints (eos_token_id may be either).
    func optIntList(_ key: String) -> [Int] {
        if let n = optInt(key) { return [n] }
        return (value(key) as? [Any])?.compactMap { ($0 as? NSNumber)?.intValue } ?? []
    }
}
