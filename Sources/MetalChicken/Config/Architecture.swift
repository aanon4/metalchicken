import Foundation

// The model-independent architecture description. A family adapter
// (`Config/Families/`) maps one family's config.json onto it; the engine
// builds its layers from it and refuses what it cannot run yet
// (`ModelArchitecture.unsupportedFeatures`). Families differ in which
// switches they set, not in the shape of the description: a new family
// is an adapter, plus engine support for any switch it is first to use.

public struct ModelArchitecture: Sendable, Equatable {
    /// The adapter that produced this description (e.g. "DeepSeek-V3").
    public var family: String
    /// `model_type` of the text model (e.g. deepseek_v3, kimi_k2).
    public var modelType: String
    /// `model_type` of the wrapping config when the text model is nested
    /// under `text_config` (e.g. kimi_k25), else nil.
    public var wrapperModelType: String?

    public var vocabSize: Int
    public var hiddenSize: Int
    public var maxPositionEmbeddings: Int
    /// The model's norms (layer, q/k, final, hyper-connection, n-gram);
    /// blocks with norms of their own kind say so (DeltaNet's gated norm).
    public var norm: NormSpec
    public var tieWordEmbeddings: Bool
    /// FFN activation (dense, shared and routed experts).
    public var activation: Activation
    /// FFN projections are gated (act(gate) * up, then down); false: up,
    /// act, down.
    public var gatedFFN: Bool
    /// FFN projections have biases.
    public var mlpBias: Bool
    /// Token embeddings are multiplied by this (Gemma: sqrt(hidden)).
    public var embeddingScale: Float?
    /// Final logits are capped: cap * tanh(logits / cap) (Gemma 2), after
    /// `logitScale`.
    public var finalLogitSoftcap: Float?
    /// Token embeddings (after `embeddingScale`) go through an RMSNorm
    /// without weight, eps `norm.eps` (Muse Glimmer).
    public var embeddingNorm: Bool = false
    /// Tensor names in the checkpoint.
    public var names: WeightNames
    /// Each block's output is multiplied by this before it joins the
    /// residual stream (Granite: residual_multiplier).
    public var residualScale: Float? = nil
    /// Dense MLPs (Falcon-H1's mlp_multipliers): the gate projection times
    /// `mlpGateScale` before the activation, the MLP output times
    /// `mlpOutputScale`; nil: none.
    public var mlpGateScale: Float? = nil
    public var mlpOutputScale: Float? = nil
    /// Final logits are multiplied by this (Granite: 1 / logits_scaling).
    public var logitScale: Float? = nil
    /// Parallel blocks (Cohere): a layer's FFN reads the same normed input
    /// as its mixer, and x + mixer + FFN is the layer's output (no FFN norm).
    public var parallelBlocks: Bool = false

    public var rope: RopeSpec
    public var layers: [LayerSpec]
    /// A stretch of `layers` run several times per token (Dory2).
    public var loop: LoopSpec? = nil
    /// How blocks read and write the residual stream.
    public var residual: ResidualSpec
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
    public var rmsNormEps: Float { norm.eps }

    /// The MLA spec shared by this model's MLA layers, if it has any.
    public var mla: MLASpec? {
        for l in layers { for b in l.mixers { if case .mla(let m) = b.mixer { return m } } }
        return nil
    }
    /// Whether every layer is DeepSeek-shaped (MLA, single residual stream).
    public var isDeepseekShaped: Bool {
        residual == .single && layers.allSatisfy { l in
            l.isClassic && { if case .mla = l.mixers[0].mixer { true } else { false } }()
        }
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
    /// `<p>.weight` I8 [rows, d + 4], the scale's bytes after the row's
    /// values (`int8InlineFormat`), or in older conversions I8 [rows, d]
    /// and `<p>.weight_scale` F32 [rows]); the converter uses one for
    /// Qwen4's n-gram table, which is read on the CPU (`NGramTable`).
    /// `fp4`: the 4-bit values are e2m1 floats instead of integers (gpt-oss's
    /// MXFP4 experts as quantize_int4.py rewrites them: the same packing,
    /// code k of a word at bits 4k as OpenAI's blocks store them (low nibble
    /// first), and a BF16 scale per group, 2^(e - 127) from the checkpoint's
    /// e8m0 exponent byte, exact). Routed experts only.
    case int4Grouped(groupSize: Int, ignore: [String], int8Rows: [String] = [], fp4: Bool = false)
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
        var fp4 = false
        for key in groups.dict.keys.sorted() {
            guard let g = groups.optObject(key), let w = g.optObject("weights"),
                  w.optString("type") == (g.optString("format") == Self.fp4Format ? "float" : "int"),
                  w.optBool("symmetric") == true, w.optBool("dynamic") != true
            else { return unsupported }
            if w.optInt("num_bits") == 4, w.optString("strategy") == "group", let size = w.optInt("group_size"),
               size > 0, groupSize == nil, (g.optString("format") ?? "pack-quantized") == "pack-quantized" {
                groupSize = size
            } else if w.optInt("num_bits") == 4, w.optString("strategy") == "group", let size = w.optInt("group_size"),
                      size > 0, groupSize == nil, g.optString("format") == Self.fp4Format {
                groupSize = size
                fp4 = true
            } else if w.optInt("num_bits") == 8, w.optString("strategy") == "channel",
                      ["int-quantized", Self.int8InlineFormat].contains(g.optString("format")),
                      (w.optString("scale_dtype") ?? "float32") == "float32",
                      let targets = g.dict["targets"] as? [String] {
                int8Rows += targets
            } else {
                return unsupported
            }
        }
        guard let size = groupSize else { return unsupported }
        let ignore = (q.dict["ignore"] as? [String]) ?? []
        return .int4Grouped(groupSize: size, ignore: ignore, int8Rows: int8Rows, fp4: fp4)
    }

    /// The config group format quantize_int4.py writes for rewritten MXFP4
    /// experts (ours: compressed-tensors has no BF16-scaled FP4 format).
    static let fp4Format = "mxfp4-bf16-pack-quantized"

    /// The config group format of int8 rows holding their own scale (ours).
    static let int8InlineFormat = "int-quantized-inline-scale"
}

/// FFN activation, named as config.json's `hidden_act`.
public enum Activation: String, Sendable, Equatable, CaseIterable {
    case silu
    /// GELU, tanh approximation (Gemma).
    case geluTanh = "gelu_pytorch_tanh"
    /// GELU, exact (erf).
    case gelu
    /// max(x, 0)^2 (Nemotron-H's ungated MLPs).
    case relu2

    /// The kernels' selector (`glu_act` in include/common.h); exact GELU
    /// has no kernel (refused by `unsupportedFeatures`).
    var kernelCode: UInt32 {
        switch self {
        case .silu: 0
        case .geluTanh: 1
        case .gelu: 2
        case .relu2: 3
        }
    }
}

/// The model's normalisation.
public struct NormSpec: Sendable, Equatable {
    public enum Kind: String, Sendable, Equatable, CaseIterable {
        case rms
        /// Mean and variance, weight and bias.
        case layer
    }
    /// Where a layer's norms sit around each block.
    public enum Placement: String, Sendable, Equatable, CaseIterable {
        /// x += block(norm(x)).
        case pre
        /// x += norm2(block(norm1(x))) (Gemma 2 / 3).
        case sandwich
        /// x += norm(block(x)) (OLMo 2).
        case post
    }
    public var kind: Kind
    public var eps: Float
    /// Added to every norm weight: 1 for checkpoints that store (scale - 1)
    /// (Qwen3-Next / Qwen4, Gemma: out = norm(x) * (1 + w)), else 0.
    public var weightOffset: Float
    public var placement: Placement
    /// LayerNorms: whether they have a bias (StarCoder2 yes, Cohere no).
    public var bias: Bool = true
    /// The eps of the norms after blocks (sandwich and post placement);
    /// nil: `eps` (Muse Glimmer: 1e-8 after, 1e-5 before).
    public var outputEps: Float? = nil
    /// The final norm's weight offset; nil: `weightOffset` (Muse Glimmer:
    /// (1 + w) layer norms, a plain final norm).
    public var finalWeightOffset: Float? = nil

    public var afterEps: Float { outputEps ?? eps }
    public var finalOffset: Float { finalWeightOffset ?? weightOffset }

    public init(kind: Kind = .rms, eps: Float, weightOffset: Float = 0, placement: Placement = .pre, bias: Bool = true,
                outputEps: Float? = nil, finalWeightOffset: Float? = nil) {
        self.outputEps = outputEps
        self.finalWeightOffset = finalWeightOffset
        self.bias = bias
        self.kind = kind
        self.eps = eps
        self.weightOffset = weightOffset
        self.placement = placement
    }
}

/// Where a family keeps its tensors. Names inside a block (a projection's
/// own name) live with the block's loader until a family needs others.
public struct WeightNames: Sendable, Equatable {
    /// Decoder prefixes tried in order: the first whose token embedding
    /// exists (e.g. "model.language_model." for a multimodal checkpoint).
    public var roots: [String]
    public var embed: String
    public var layers: String
    public var attention: String
    public var linearAttention: String
    public var mlp: String
    public var inputNorm: String
    /// The norm before the FFN ("post_attention_layernorm" in Llama-style
    /// checkpoints, "pre_feedforward_layernorm" in Gemma's).
    public var ffnNorm: String
    /// Sandwich placement: the norms of the attention and FFN outputs.
    public var attnOutNorm: String? = nil
    public var ffnOutNorm: String? = nil
    public var finalNorm: String
    /// Name outside the root (`head(root:)` gives the full one).
    public var head: String
    /// The MoE block of a layer (Mixtral: "block_sparse_moe"; else `mlp`).
    public var moe: String? = nil
    /// A routed expert's gate / up / down projections (Mixtral: w1 / w3 / w2).
    public var expertGate = "gate_proj", expertUp = "up_proj", expertDown = "down_proj"
    /// The router inside the MoE block (gpt-oss: "router").
    public var router = "gate"
    /// The Mamba2 mixer of a layer.
    public var mamba = "mamba"
    /// Dense MLP / shared-expert projections; `gateUp`, when set, names one
    /// fused [2 * inter, hidden] tensor (gate rows first) in place of
    /// `gate` and `up` (Granite: input_linear).
    public var gate = "gate_proj", up = "up_proj", down = "down_proj"
    public var gateUp: String? = nil
    /// Attention's q / k / v as one [q | k | v rows, hidden] tensor read as
    /// row views (Phi-3: qkv_proj); nil: q_proj / k_proj / v_proj.
    public var fusedQKV: String? = nil
    /// Routed experts stored as fused 3-D tensors in the MoE block:
    /// `<gateUp>.weight` [E, 2 * inter, hidden] (gate rows first) and
    /// `<down>.weight` [E, hidden, inter] (Granite MoE: input_linear /
    /// output_linear). Read as per-expert views when present; else one
    /// tensor per expert (as quantize_int4.py writes them).
    public var fusedExpertGateUp: String? = nil, fusedExpertDown: String? = nil
    /// A shared expert beside the MoE block rather than in it: `<layer>.<name>`,
    /// with the MLP names (`gate` / `up` / `down` / `gateUp`) (Granite: shared_mlp).
    public var layerSharedExpert: String? = nil
    public var moeBlock: String { moe ?? mlp }

    /// Hugging Face's usual decoder names (Llama, DeepSeek, Qwen); a
    /// multimodal checkpoint's decoder under model.language_model. or
    /// language_model.model. (Kimi K2.6, Mistral Small 4).
    public static let standard = WeightNames(
        roots: ["model.", "model.language_model.", "language_model.model."], embed: "embed_tokens", layers: "layers", attention: "self_attn",
        linearAttention: "linear_attn", mlp: "mlp", inputNorm: "input_layernorm",
        ffnNorm: "post_attention_layernorm", finalNorm: "norm", head: "lm_head")

    /// Mixtral: its MoE block and expert names.
    public static let mixtral: WeightNames = {
        var n = standard
        n.moe = "block_sparse_moe"
        (n.expertGate, n.expertUp, n.expertDown) = ("w1", "w3", "w2")
        return n
    }()

    /// Gemma 2 / 3: four norms per layer (sandwich placement).
    public static let gemma: WeightNames = {
        var n = standard
        n.ffnNorm = "pre_feedforward_layernorm"
        n.attnOutNorm = "post_attention_layernorm"
        n.ffnOutNorm = "post_feedforward_layernorm"
        return n
    }()

    /// The first root whose embedding is in `contains`, else the first.
    public func root(_ contains: (String) -> Bool) -> String {
        roots.first { contains("\($0)\(embed).weight") } ?? roots[0]
    }
    /// The output head: a wrapped causal model ("language_model.model.")
    /// has it inside the wrapper too ("language_model.lm_head").
    public func head(root: String) -> String { (root.hasPrefix("language_model.") ? "language_model." : "") + head }
    public func layer(_ root: String, _ index: Int) -> String { "\(root)\(layers).\(index)" }
}

/// The token-mixing block of a layer.
public enum MixerSpec: Sendable, Equatable {
    /// DeepSeek multi-head latent attention.
    case mla(MLASpec)
    /// Grouped-query (or multi-head / multi-query) attention with options;
    /// keys may be chosen by an indexer (Qwen Sparse Attention).
    case attention(AttentionSpec)
    /// Gated DeltaNet linear attention (recurrent state per head).
    case gatedDeltaNet(GatedDeltaNetSpec)
    /// Mamba2 selective state space (SSD) block.
    case mamba2(Mamba2Spec)
}

/// Attention with separate q / k / v projections and grouped KV heads.
public struct AttentionSpec: Sendable, Equatable {
    public var numHeads: Int
    public var numKVHeads: Int
    public var headDim: Int
    public var softmaxScale: Float
    /// A sigmoid gate per output element: from q_proj (Qwen), or with
    /// `gateProjection` from its own projection.
    public var outputGate: Bool
    /// With `outputGate`: the gate is `gate_proj(x)` [heads * headDim]
    /// (Muse Glimmer) rather than q_proj's second half of each head.
    public var gateProjection: Bool = false
    /// Per-head norms of q and k before rope (Qwen3, Gemma 3, OLMo 2).
    public var qkNorm: Bool
    /// With `qkNorm`: the norms have weights (false: plain RMS; Muse Glimmer).
    public var qkNormWeight: Bool = true
    /// q_proj holds the gate too (rows [heads * headDim * 2]).
    public var gateInQ: Bool { outputGate && !gateProjection }
    /// With `qkNorm`: one RMSNorm over the whole q / k projection (all
    /// heads, weight [heads * headDim]; OLMo 2) instead of one per head.
    public var qkNormWhole: Bool = false
    /// q / k / v projections have biases (Qwen2).
    public var qkvBias: Bool
    /// The output projection has a bias.
    public var outputBias: Bool
    /// Each query sees only the last `slidingWindow` positions.
    public var slidingWindow: Int?
    /// Attention logits are capped: cap * tanh(s / cap) (Gemma 2).
    public var logitSoftcap: Float?
    /// A learned per-head logit joins each softmax (gpt-oss).
    public var sinks: Bool
    /// Rotary position encoding of this layer; nil: none (NoPE layers).
    public var rope: RopeSpec?
    public var indexer: IndexerSpec?

    public init(numHeads: Int, numKVHeads: Int, headDim: Int, softmaxScale: Float, outputGate: Bool = false,
                qkNorm: Bool = false, qkvBias: Bool = false, outputBias: Bool = false, slidingWindow: Int? = nil,
                logitSoftcap: Float? = nil, sinks: Bool = false, rope: RopeSpec?, indexer: IndexerSpec? = nil,
                qkNormWhole: Bool = false) {
        self.qkNormWhole = qkNormWhole
        self.numHeads = numHeads
        self.numKVHeads = numKVHeads
        self.headDim = headDim
        self.softmaxScale = softmaxScale
        self.outputGate = outputGate
        self.qkNorm = qkNorm
        self.qkvBias = qkvBias
        self.outputBias = outputBias
        self.slidingWindow = slidingWindow
        self.logitSoftcap = logitSoftcap
        self.sinks = sinks
        self.rope = rope
        self.indexer = indexer
    }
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

/// Mamba2 (SSD), as transformers' Mamba2 / Bamba / Granite mixers: in_proj
/// gives z (gate) | x B C (convolved, SiLU) | dt per head; per head h of
/// group g, dt = softplus(dt + dt_bias), S_h = exp(dt * A_h) S_h +
/// dt x_h B_g^T (A = -exp(A_log)), y_h = S_h C_g + D_h x_h; then
/// y * silu(z) is RMS-normed in `groups` groups and projected out.
public struct Mamba2Spec: Sendable, Equatable {
    public var numHeads: Int
    public var headDim: Int
    public var stateSize: Int
    public var groups: Int
    public var convKernel: Int
    public var convBias: Bool
    /// in_proj / out_proj biases.
    public var projBias: Bool
    /// dt clamp (transformers applies it in prefill only); (0, inf): none.
    public var timeStepMin: Float = 0
    public var timeStepMax: Float = .infinity
    /// Eps of the gated output norm.
    public var normEps: Float
    /// The output gate and norm (`mamba2_gated_norm`'s normMode).
    public enum OutputNorm: UInt32, Sendable, Equatable {
        /// y silu(z), then RMS norm per group (Granite, Bamba).
        case gateThenNorm = 0
        /// RMS norm per group, then silu(z) (Falcon-H1's norm_before_gate).
        case normThenGate = 1
        /// y silu(z) alone (Falcon-H1 without mamba_rms_norm; no norm weight).
        case gateOnly = 2
    }
    public var outputNorm: OutputNorm = .gateThenNorm
    /// in_proj outputs times these, by section: z, x, B, C, dt (Falcon-H1's
    /// ssm_multipliers, its "muP vector"); nil: none.
    public var projScales: [Float]? = nil

    public init(numHeads: Int, headDim: Int, stateSize: Int, groups: Int, convKernel: Int, convBias: Bool,
                projBias: Bool, timeStepMin: Float = 0, timeStepMax: Float = .infinity, normEps: Float) {
        self.numHeads = numHeads; self.headDim = headDim; self.stateSize = stateSize; self.groups = groups
        self.convKernel = convKernel; self.convBias = convBias; self.projBias = projBias
        self.timeStepMin = timeStepMin; self.timeStepMax = timeStepMax; self.normEps = normEps
    }

    /// Width of x (heads * headDim).
    public var innerDim: Int { numHeads * headDim }
    /// Channels of the causal convolution: x, B and C.
    public var convDim: Int { innerDim + 2 * groups * stateSize }
    /// Outputs of in_proj: z | x B C | dt.
    public var projDim: Int { innerDim + convDim + numHeads }
}

public struct GatedDeltaNetSpec: Sendable, Equatable {
    public var numKeyHeads: Int
    public var numValueHeads: Int
    public var keyHeadDim: Int
    public var valueHeadDim: Int
    public var convKernel: Int
    /// The activation of z in the gated output norm: norm(core) * act(z).
    public enum Gate: UInt32, Sendable, Equatable {
        /// Qwen4 (its output_gate_type).
        case sigmoid = 0
        /// Qwen3-Next / Qwen3.5 (RMSNormGated's SiLU).
        case silu = 1
    }
    public var outputGate: Gate = .sigmoid
    /// Updates of the state per token (Dory2's Gated DeltaProduct: 3): the
    /// decay once, then S += beta_s (v_s - S k_s) k_s^T for each s in order,
    /// then one read S q. Each has its own k, v and beta.
    public var updates: Int = 1
    /// q_proj / k_proj / v_proj / z_proj / a_proj / b_proj rather than
    /// in_proj_*; the convolution's channels are then all v, all k, q.
    public var separateProjections: Bool = false
    /// The output is core * act(z), then an RMSNorm per key-head group with a
    /// weight of the whole value width (else a norm per value head, then the gate).
    public var groupedNorm: Bool = false

    public var keyDim: Int { numKeyHeads * keyHeadDim }
    public var valueDim: Int { numValueHeads * valueHeadDim }
    /// Channels of the causal convolution: q, and k and v of every update.
    public var convDim: Int { keyDim + updates * (keyDim + valueDim) }
    /// Whether this runs as a Gated DeltaProduct (`Engine/DeltaProduct.swift`).
    public var isProduct: Bool { updates != 1 || separateProjections || groupedNorm }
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
        /// Llama 3.1+ frequency smoothing (only the frequencies change).
        case llama3(Llama3RopeSpec)
        /// Position interpolation: every frequency divided by `factor`
        /// (transformers' "linear"; Gemma 3's global layers).
        case linear(factor: Double)
        /// LongRoPE (Phi-3.5, Phi-4-mini): per-pair frequency divisors, the
        /// long set for sessions whose context passes
        /// `originalMaxPositionEmbeddings`, else the short set; cos / sin
        /// times the attention factor in both.
        case longrope(LongRopeSpec)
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
        if case .longrope(let l) = kind { return l.attentionFactor }
        return 1
    }

    /// longrope's switch: a session whose context passes it takes the
    /// second half of `frequencyTable()` (the long set) at every position;
    /// nil when there is one set.
    public var longFrom: Int? {
        if case .longrope(let l) = kind { return l.originalMaxPositionEmbeddings }
        return nil
    }

    /// What the rope kernels read: `inverseFrequencies()`, then for longrope
    /// the long set (dim / 2 values each).
    public func frequencyTable() -> [Float] {
        var t = inverseFrequencies().map(Float.init)
        if case .longrope(let l) = kind { t += base().enumerated().map { Float($0.element / l.longFactor[$0.offset]) } }
        return t
    }

    private func base() -> [Double] {
        (0..<dim / 2).map { 1.0 / pow(theta, Double(2 * $0) / Double(dim)) }
    }

    /// Inverse frequency per rotated pair (dim/2 values), matching
    /// transformers' default and YaRN rope initialisation.
    public func inverseFrequencies() -> [Double] {
        let half = dim / 2
        let ext = (0..<half).map { 1.0 / pow(theta, Double(2 * $0) / Double(dim)) }
        if case .llama3(let l) = kind { return ext.map(l.adjust) }
        if case .linear(let f) = kind { return ext.map { $0 / f } }
        if case .longrope(let l) = kind { return ext.enumerated().map { $0.element / l.shortFactor[$0.offset] } }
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

/// transformers' `_compute_llama3_parameters`: wavelengths longer than
/// original / lowFreqFactor are divided by `factor`, shorter than
/// original / highFreqFactor kept, and those between blended.
public struct Llama3RopeSpec: Sendable, Equatable {
    public var factor: Double
    public var lowFreqFactor: Double
    public var highFreqFactor: Double
    public var originalMaxPositionEmbeddings: Int

    func adjust(_ invFreq: Double) -> Double {
        let old = Double(originalMaxPositionEmbeddings)
        let wavelen = 2 * Double.pi / invFreq
        if wavelen < old / highFreqFactor { return invFreq }
        if wavelen > old / lowFreqFactor { return invFreq / factor }
        let smooth = (old / wavelen - lowFreqFactor) / (highFreqFactor - lowFreqFactor)
        return (1 - smooth) * invFreq / factor + smooth * invFreq
    }
}

/// transformers' longrope: inv_freq[i] = 1 / (factor[i] * theta^(2i / dim)),
/// the long factors when the session's context passes
/// `originalMaxPositionEmbeddings`, else the short ones (llama.cpp's rule;
/// transformers picks a set per forward call, so its cached generate mixes
/// short keys with long queries past the switch, and the text breaks).
public struct LongRopeSpec: Sendable, Equatable {
    public var shortFactor: [Double]
    public var longFactor: [Double]
    public var originalMaxPositionEmbeddings: Int
    /// cos / sin multiplier: attention_factor, else sqrt(1 + ln(factor) /
    /// ln(original)) for factor > 1 (factor default max / original positions).
    public var attentionFactor: Double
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

/// One mixer of a layer. A layer's mixers each read the layer's normed
/// input and their outputs are summed into one block output (Falcon-H1:
/// attention + Mamba2, the input and each output scaled by its multiplier).
public struct MixerBranch: Sendable, Equatable {
    public var mixer: MixerSpec
    /// The normed input times this before the mixer (nil: 1).
    public var inputScale: Float?
    /// The mixer's output times this before the sum (nil: 1).
    public var outputScale: Float?
    public init(_ mixer: MixerSpec, inputScale: Float? = nil, outputScale: Float? = nil) {
        self.mixer = mixer; self.inputScale = inputScale; self.outputScale = outputScale
    }
}

/// A layer: its mixer block (zero or more mixers, summed) then its FFN
/// block (or none), each with a norm before it and a residual add after.
/// Most layers are one mixer then an FFN ("classic"); Nemotron-H layers
/// are a mixer alone or an FFN alone, Falcon-H1's two mixers and an FFN.
public struct LayerSpec: Sendable, Equatable {
    public var index: Int
    public var mixers: [MixerBranch]
    public var ffn: FFNSpec?
    /// Set by `ModelArchitecture.unrolled` only (not part of the JSON form):
    /// the checkpoint's layer whose weights this one uses (nil: its own
    /// index), and the loop pass whose conditioning it gets (nil: none).
    public var source: Int? = nil
    public var pass: Int? = nil

    public init(index: Int, mixer: MixerSpec, ffn: FFNSpec) {
        self.init(index: index, mixers: [MixerBranch(mixer)], ffn: ffn)
    }
    public init(index: Int, mixers: [MixerBranch], ffn: FFNSpec?) {
        self.index = index; self.mixers = mixers; self.ffn = ffn
    }

    /// One unscaled mixer and an FFN: the only shape outside the general
    /// single-stream path (MLA, hyper-connections, MTP; `unsupportedFeatures`).
    public var isClassic: Bool {
        mixers.count == 1 && mixers[0].inputScale == nil && mixers[0].outputScale == nil && ffn != nil
    }

    /// The mixer of a layer with exactly one (every layer of a classic model).
    public var mixer: MixerSpec {
        get {
            precondition(mixers.count == 1, "layer \(index) has \(mixers.count) mixers")
            return mixers[0].mixer
        }
        set { mixers = [MixerBranch(newValue)] }
    }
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
    /// Routed experts' gate / up / down projections have biases (gpt-oss).
    public var expertBias: Bool
    public var expertActivation: ExpertActivation
    /// Nemotron 3 (LatentMoE): routed experts work in this width, between
    /// `fc1_latent_proj` (hidden -> latent) and `fc2_latent_proj` (latent ->
    /// hidden) around their sum; the router and shared expert read the
    /// hidden state. nil: experts take the hidden state.
    public var latentSize: Int? = nil
    /// The routed experts' input / output width.
    public func expertDim(hidden: Int) -> Int { latentSize ?? hidden }
    /// Experts and shared expert have gate projections (all but relu2Ungated).
    public var gatedExperts: Bool { expertActivation != .relu2Ungated }

    public init(numRoutedExperts: Int, numSharedExperts: Int, topK: Int, expertIntermediateSize: Int,
                router: RouterSpec, sharedIntermediateSize: Int? = nil, sharedExpertGate: Bool = false,
                expertBias: Bool = false, expertActivation: ExpertActivation = .silu, latentSize: Int? = nil) {
        self.numRoutedExperts = numRoutedExperts
        self.numSharedExperts = numSharedExperts
        self.topK = topK
        self.expertIntermediateSize = expertIntermediateSize
        self.router = router
        self.sharedIntermediateSize = sharedIntermediateSize ?? numSharedExperts * expertIntermediateSize
        self.sharedExpertGate = sharedExpertGate
        self.expertBias = expertBias
        self.expertActivation = expertActivation
        self.latentSize = latentSize
    }
}

/// How a routed expert combines its gate and up products.
public enum ExpertActivation: Sendable, Equatable {
    /// silu(g) * u (the model's activation; SiLU is all the experts run).
    case silu
    /// gpt-oss: g = min(g, limit), u = clamp(u, -limit, limit),
    /// g * sigmoid(alpha g) * (u + 1).
    case clampedSwiGLU(alpha: Float, limit: Float)
    /// Nemotron-H: ungated experts down(relu(up x)^2), and an ungated relu2
    /// shared expert. The kernels run them as gate = up with relu(g) * u,
    /// which is relu(u) * u = relu(u)^2 exactly.
    case relu2Ungated
}

public struct RouterSpec: Sendable, Equatable {
    public enum Scoring: String, Sendable, Equatable, CaseIterable { case sigmoid, softmax }
    public var scoring: Scoring
    /// Selection-only bias added to scores before top-k (DeepSeek-V3 "noaux_tc").
    public var usesCorrectionBias: Bool
    public var normalizeTopK: Bool
    public var routedScalingFactor: Float
    public var numGroups: Int
    public var topKGroups: Int
    /// A bias added to the router logits (`<router>.bias`; gpt-oss), before
    /// scoring: it changes the weights as well as the selection.
    public var logitBias = false
    /// How a group of experts is ranked for group-limited routing: the sum
    /// of its two best scores (DeepSeek-V3) or its best score (DeepSeek-V2's
    /// group_limited_greedy, over softmax probabilities).
    public enum GroupScore: String, Sendable, Equatable { case sumOfTopTwo, max }
    public var groupScore: GroupScore = .sumOfTopTwo
}

