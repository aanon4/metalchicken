import Foundation
import Metal

/// The weights of a block draft (`BlockDraftSpec`), beside the main model whose
/// embedding and head it uses. Loaded from a folder of its own.
public final class BlockDraft: @unchecked Sendable {
    /// A convolution around a block: fixed kernels plus some worked out from the block's input.
    struct Conv: Sendable {
        let base: GPUTensor         // [2 (before, after the block), taps, hidden]
        let projection: GPUTensor   // [2 * taps * hidden / group, hidden]
    }
    struct Layer: Sendable {
        let attention: AttentionWeights
        let attentionNorm, mlpNorm: GPUTensor
        let attentionConv, mlpConv: Conv?
        let mlp: SwiGLUWeights
    }
    /// How well a token of one row follows a token of the row before.
    struct Selector: @unchecked Sendable {
        let projection: GPUTensor   // [rank, hidden]
        /// BF16 [vocabulary, rank], read by the CPU: of the token before, and of the candidate.
        let before, after: UnsafePointer<UInt16>
    }

    public let spec: BlockDraftSpec
    public let weights: ModelWeights
    /// What it was made from (the folder's metalchicken.json).
    public let source: ModelSource?
    let fc, contextNorm, norm: GPUTensor
    let layers: [Layer]
    let selector: Selector?
    let invFreq: MTLBuffer
    /// Rows a session's cache has beyond what it must: it is moved this seldom (tests: never enough). Same drafts.
    var spareRows = 1024

    /// The first ids are scored only, unless told otherwise: BPE ids are merge ranks, common tokens first.
    /// Qwen4's draft (11 tasks): as many right guesses as with all 248,320, but 2-6% fewer with 65,536.
    public static let defaultVocabulary = 95_744

    public init(directory: URL, for arch: ModelArchitecture, context: MetalContext) throws {
        let spec = try BlockDraftSpec.load(directory: directory, for: arch), h = spec.hidden
        let w = ModelWeights(store: try WeightStore(directory: directory), device: context.device), q = spec.quantization
        (self.spec, weights, source) = (spec, w, ModelSource.of(directory: directory))
        w.apart = { $0.hasSuffix("_codebook") }     // no GPU work reads them
        fc = try w.linear("fc", out: h, in: spec.reads.count * h, quantization: q)
        contextNorm = try w.tensor("hidden_norm.weight", shape: [h])
        norm = try w.tensor("norm.weight", shape: [h])
        layers = try (0..<spec.layers).map { l in
            let p = "layers.\(l)"
            func conv(_ name: String) throws -> Conv? {
                guard spec.convTaps > 0 else { return nil }
                let base = try w.tensor("\(p).\(name).base_kernel", shape: [2, spec.convTaps, h])
                guard base.dtype == .bf16 else { throw EngineError.unsupportedDType(base.name, base.dtype) }
                return Conv(base: base, projection: try w.linear("\(p).\(name).kernel_projection", out: 2 * spec.convTaps * (h / spec.convGroup), in: h,
                                                                 quantization: q))
            }
            return Layer(attention: try AttentionWeights(weights: w, prefix: "\(p).self_attn", spec: spec.attention, hidden: h, quantization: q),
                         attentionNorm: try w.tensor("\(p).input_layernorm.weight", shape: [h]),
                         mlpNorm: try w.tensor("\(p).post_attention_layernorm.weight", shape: [h]),
                         attentionConv: try conv("attention_conv"), mlpConv: try conv("mlp_conv"),
                         mlp: try SwiGLUWeights(weights: w, prefix: "\(p).mlp", hidden: h, intermediate: spec.intermediate, quantization: q))
        }
        if spec.selectorRank > 0 {
            func table(_ name: String) throws -> UnsafePointer<UInt16> {
                let t = try w.tensor("candidate_selector.\(name)", shape: [spec.vocabSize, spec.selectorRank])
                guard t.dtype == .bf16 else { throw EngineError.unsupportedDType(t.name, t.dtype) }
                w.release(t, butRows: Self.defaultVocabulary)
                return UnsafePointer((t.buffer.contents() + t.offset).bindMemory(to: UInt16.self, capacity: t.elementCount))
            }
            selector = Selector(projection: try w.linear("candidate_selector.hidden_projection", out: spec.selectorRank, in: h, quantization: q),
                                before: try table("predecessor_codebook"), after: try table("successor_codebook"))
        } else {
            selector = nil
        }
        invFreq = try context.floatBuffer(spec.attention.rope!.frequencyTable())
        // Anything left over would be a part of the draft this engine does not run.
        var used: Set<String> = ["fc", "hidden_norm", "norm", "candidate_selector.hidden_projection", "candidate_selector.predecessor_codebook",
                                 "candidate_selector.successor_codebook"]
        for l in 0..<spec.layers {
            for n in ["input_layernorm", "post_attention_layernorm", "attention_conv.kernel_projection", "attention_conv.base_kernel",
                      "mlp_conv.kernel_projection", "mlp_conv.base_kernel", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
                + ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"].map({ "self_attn." + $0 }) { used.insert("layers.\(l).\(n)") }
            if spec.attention.qkvBias { for n in ["q", "k", "v", "o"] { used.insert("layers.\(l).self_attn.\(n)_proj.bias") } }
        }
        for name in w.store.files.flatMap(\.tensors.keys).sorted() {
            var base = name
            for s in [".weight_packed", ".weight_scale", ".weight_shape", ".weight"] where base.hasSuffix(s) { base.removeLast(s.count); break }
            guard used.contains(base) else { throw ConfigError.unsupported("draft model: tensor \(name)") }
        }
    }

    /// Bytes its weights take while it is served.
    static func byteCount(directory: URL) throws -> Int {
        try WeightStore(directory: directory).files.reduce(0) { $0 + $1.mappedByteCount }
    }
}

/// What a draft remembers of one conversation: each layer's keys and values of
/// the last tokens, its window at least. Rows are positions from `base` on; once the buffers
/// are full the last window moves to their start.
final class BlockDraftCache: @unchecked Sendable {
    let layers: [AttentionCache]
    let window: Int
    /// Positions from `base` on it may hold; the buffers have a key block more, so that
    /// `savedRows` from any `firstKept` lie inside them.
    let capacity: Int
    /// The position of the first row, in whole key blocks.
    private(set) var base = 0

    /// `maxRows`: most tokens of one step.
    init(context: MetalContext, spec: BlockDraftSpec, maxRows: Int, maxContext: Int, spare: Int = 1024) throws {
        window = spec.window
        let most = Self.capacity(spec, maxRows: max(maxRows, spare), maxContext: maxContext)
        capacity = most - AttentionScratch.splitKeys
        layers = try (0..<spec.layers).map { _ in try AttentionCache(context: context, spec: spec.attention, maxPositions: most) }
    }

    /// Rows for a window, a step and a block.
    static func capacity(_ s: BlockDraftSpec, maxRows: Int, maxContext: Int) -> Int {
        AttentionCache.paddedPositions(min(maxContext + s.blockSize, s.window + AttentionScratch.splitKeys + maxRows + s.blockSize)) + AttentionScratch.splitKeys
    }

    /// Rows of its buffers.
    var bufferRows: Int { capacity + AttentionScratch.splitKeys }

    var byteCount: Int { layers.reduce(0) { $0 + $1.byteCount(bufferRows) } }

    /// The first position a draft made at `position` may still look at, in whole key blocks.
    func firstKept(_ position: Int) -> Int {
        max(0, position - window) / AttentionScratch.splitKeys * AttentionScratch.splitKeys
    }

    /// Rows from `firstKept` on that a saved state has, whatever its length.
    var savedRows: Int { min(window, capacity) + AttentionScratch.splitKeys }

    /// Whether rows for positions up to `end` fit where they are.
    func holds(_ end: Int) -> Bool { end - base <= capacity }

    /// Makes room for positions up to `end` by moving the last window before `position`.
    /// No step on the GPU, or encoded, may use the cache.
    /// Returns whether rows moved: steps encoded before are then void.
    @discardableResult
    func makeRoom(at position: Int, to end: Int) -> Bool {
        guard !holds(end) else { return false }
        let first = max(base, firstKept(position)), rows = max(0, position - first)
        for c in layers {
            for b in [c.keys, c.values] { memmove(b.contents(), b.contents() + (first - base) * c.keyRowBytes, rows * c.keyRowBytes) }
        }
        base = first
        precondition(holds(end), "a step of \(end - position) rows is too long for the draft's cache")
        return true
    }

    /// Starts over with the rows from `first` on (written by the caller).
    func reset(from first: Int = 0) { base = first }
}
