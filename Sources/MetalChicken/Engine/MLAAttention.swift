import Foundation
import Metal

/// Weights of one MLA attention block (HF DeepseekV3 naming).
public struct MLAWeights: Sendable {
    public enum Query: Sendable {
        case direct(GPUTensor)                                   // q_proj
        case compressed(a: GPUTensor, norm: GPUTensor, b: GPUTensor)  // q_a_proj, q_a_layernorm, q_b_proj
    }
    public let query: Query
    public let kvA: GPUTensor       // kv_a_proj_with_mqa [kvLora + rope, hidden]
    public let kvANorm: GPUTensor   // kv_a_layernorm [kvLora]
    public let kvB: GPUTensor       // kv_b_proj [heads * (nope + v), kvLora]
    public let o: GPUTensor         // o_proj [hidden, heads * v]

    /// `prefix`: the layer's attention block (e.g. "model.layers.3.self_attn").
    public init(weights: ModelWeights, prefix p: String, spec m: MLASpec, hidden: Int) throws {
        let qOut = m.numHeads * m.qkHeadDim
        if let r = m.qLoraRank {
            query = .compressed(a: try weights.tensor("\(p).q_a_proj.weight", shape: [r, hidden]),
                                norm: try weights.tensor("\(p).q_a_layernorm.weight", shape: [r]),
                                b: try weights.tensor("\(p).q_b_proj.weight", shape: [qOut, r]))
        } else {
            query = .direct(try weights.tensor("\(p).q_proj.weight", shape: [qOut, hidden]))
        }
        kvA = try weights.tensor("\(p).kv_a_proj_with_mqa.weight", shape: [m.kvCacheEntryWidth, hidden])
        kvANorm = try weights.tensor("\(p).kv_a_layernorm.weight", shape: [m.kvLoraRank])
        kvB = try weights.tensor("\(p).kv_b_proj.weight",
                                 shape: [m.numHeads * (m.qkNopeHeadDim + m.vHeadDim), m.kvLoraRank])
        o = try weights.tensor("\(p).o_proj.weight", shape: [hidden, m.numHeads * m.vHeadDim])
    }
}

/// Latent KV cache: per layer, one row per position of
/// [kvLora normed latent | rope key, rotated], float32.
public final class KVCache: @unchecked Sendable {
    public let spec: MLASpec
    public private(set) var maxPositions: Int
    public private(set) var layers: [MTLBuffer]

    public init(context: MetalContext, spec: MLASpec, numLayers: Int, maxPositions: Int) throws {
        self.spec = spec
        self.maxPositions = maxPositions
        // Padded to whole split-key blocks (zero-filled): head-batched
        // attention reads a block's rows past the last position (masked).
        let bytes = Self.layerBytes(maxPositions, spec)
        layers = try (0..<numLayers).map { _ in try context.cacheBuffer(bytes) }
    }

    private static func layerBytes(_ positions: Int, _ spec: MLASpec) -> Int {
        (positions + MLAAttention.splitKeys - 1) / MLAAttention.splitKeys * MLAAttention.splitKeys * spec.kvCacheEntryWidth * 4
    }

    /// Bytes of a cache for `positions`.
    func byteCount(_ positions: Int) -> Int { layers.count * Self.layerBytes(positions, spec) }

    /// See `AttentionCache.resize`.
    func resize(_ c: MetalContext, to positions: Int, keeping rows: Int) throws {
        let bytes = Self.layerBytes(positions, spec)
        for i in layers.indices { layers[i] = try c.cacheBuffer(bytes, copying: layers[i], bytes: rowOffset(rows)) }
        maxPositions = positions
    }

    /// Byte offset of a position's row.
    public func rowOffset(_ position: Int) -> Int { position * spec.kvCacheEntryWidth * 4 }
}

/// Scratch buffers for one attention call of up to `maxTokens` tokens.
public final class MLAScratch: @unchecked Sendable {
    public let maxTokens: Int
    public let maxContext: Int
    let kvA, qA, qANorm, q, qAbs, scores, outLatent, attnV: MTLBuffer
    /// Split-key attention partials for `splitGroup` tokens at a time:
    /// per (token, head, block) the unnormalised output [kvLora] and (m, l).
    let partO, partML: MTLBuffer
    let maxSplits: Int
    let splitGroup: Int
    /// Tokens per pass of the whole-key kernels, at most (tests; any value
    /// gives the same bits).
    var wholeTokens: Int?
    /// Budget for the split-key partials.
    static let splitBudgetBytes = 64 << 20

    /// `splitGroup` overrides how many tokens share one split-key pass (tests).
    public init(context: MetalContext, spec m: MLASpec, maxTokens: Int, maxContext: Int,
                splitGroup group: Int? = nil) throws {
        self.maxTokens = maxTokens
        self.maxContext = maxContext
        let t = maxTokens, h = m.numHeads
        maxSplits = (maxContext + MLAAttention.splitKeys - 1) / MLAAttention.splitKeys
        let perToken = h * maxSplits * (m.kvLoraRank + 2) * 4
        splitGroup = group ?? max(1, min(maxTokens, Self.splitBudgetBytes / max(perToken, 1)))
        // Also the whole-key kernels' scores, at least `wholeMinTokens` rows of them.
        partO = try context.floatBuffer(count: h * maxSplits * max(splitGroup * m.kvLoraRank,
                                                                   MLAAttention.wholeMinTokens * MLAAttention.splitKeys))
        partML = try context.floatBuffer(count: splitGroup * h * maxSplits * 2)
        kvA = try context.floatBuffer(count: t * m.kvCacheEntryWidth)
        qA = try context.floatBuffer(count: t * (m.qLoraRank ?? 1))
        qANorm = try context.floatBuffer(count: t * (m.qLoraRank ?? 1))
        q = try context.floatBuffer(count: t * h * m.qkHeadDim)
        qAbs = try context.floatBuffer(count: t * h * m.kvLoraRank)
        scores = try context.floatBuffer(count: t * h * maxContext)
        outLatent = try context.floatBuffer(count: t * h * m.kvLoraRank)
        attnV = try context.floatBuffer(count: t * h * m.vHeadDim)
    }
}

/// Absorbed multi-head latent attention, built from reference kernels.
public final class MLAAttention: @unchecked Sendable {
    public let spec: MLASpec
    public let rope: RopeSpec
    public let eps: Float
    let invFreq: MTLBuffer
    /// Attention kernels: `.fast` uses mla/attention_split.metal and mla/project_fast.metal where possible,
    /// `.reference` the reference kernels only (tests compare the two).
    /// Defaults to the context's tuning.
    public var kernels: KernelFamily
    var fastKernels: Bool {
        switch kernels {
        case .reference: false
        case .fast, .tensor: true
        }
    }
    /// Shape thresholds of the head-batched kernel (performance-only).
    var tuning: KernelTuning.Performance
    /// Keys per block in split-key attention (kSplitKeys in mla/attention_split.metal).
    static let splitKeys = 64
    static let headBatchedMaxRows = 64    // kHBMaxRows: heads x tokens per threadgroup
    static let mergeThreads = 128         // kMergeThreads: latent columns per merge threadgroup
    /// Tokens per head-batched attention threadgroup, at most (fewer when
    /// heads x tokens would pass `headBatchedMaxRows`). Results do not depend on it.
    public var attentionTokensPerGroup: Int
    /// Tokens of a sequence from which its attention runs over all keys at
    /// once (mla/attention_whole.metal; 0: never).
    var wholeFrom: Int
    /// Forces the head-batched kernel's shape (paired row tiles, threads per
    /// threadgroup) instead of choosing by threadgroup count. Tests only:
    /// every shape gives the same bits.
    var headBatchedShape: (paired: Bool, threads: Int)? = nil
    struct SplitParams {
        var tokens, heads, kvLora, rope, entryWidth, qkHead, nope, maxSplits: UInt32
        var scale: Float
        var tokensPerGroup: UInt32 = 1
    }

    public init(context: MetalContext, spec: MLASpec, rope: RopeSpec, eps: Float) throws {
        precondition(rope.dim == spec.qkRopeHeadDim, "rope dim must equal qk_rope_head_dim")
        self.spec = spec
        self.rope = rope
        self.eps = eps
        invFreq = try context.floatBuffer(rope.inverseFrequencies().map(Float.init))
        kernels = context.tuning.numerics.attentionKernels
        tuning = context.tuning.performance
        attentionTokensPerGroup = tuning.attentionTokensPerGroup
        wholeFrom = context.tuning.numerics.attentionWholeFrom
    }

    // Mirrors of the Metal parameter structs.
    struct RopeParams {
        var rows, heads, dim, inStride, inHeadStride, outStride, outHeadStride, interleaved: UInt32
        var attnFactor: Float
        var longFrom: UInt32 = .max
    }
    struct AbsorbParams { var tokens, heads, nope, vDim, qkHead, kvLora: UInt32 }
    struct AttnParams {
        var tokens, heads, kvLora, rope, entryWidth, qkHead, nope, maxContext: UInt32
        var scale: Float
    }


    /// Encodes attention for `tokens` consecutive positions starting at
    /// `startPosition`: writes their KV rows into `cache`, attends causally over
    /// cache rows 0...position, and writes [tokens, hidden] to `out`.
    /// `positions` holds Int32 startPosition + t for each token.
    ///
    /// `heads` restricts the computation to a range of heads (a partition
    /// plan's share): `out` is then this node's partial sum of o_proj, and the
    /// sum over all nodes' partials is the full output. The KV cache is always
    /// written in full (it is replicated on every node).
    public func encode(_ enc: MTLComputeCommandEncoder, ops: Ops, weights w: MLAWeights,
                       x: BufferSlice, out: BufferSlice, tokens: Int, startPosition: Int,
                       positions: BufferSlice, cache: MTLBuffer, scratch: MLAScratch,
                       heads: Range<Int>? = nil) throws {
        try encode(enc, ops: ops, weights: w, x: x, out: out, tokens: tokens,
                   sequences: [Sequence(row: 0, tokens: tokens, start: startPosition, cache: cache)],
                   positions: positions, scratch: scratch, heads: heads)
    }

    /// One sequence's rows of a batched attention step.
    public struct Sequence {
        public let row, tokens, start: Int
        public let cache: MTLBuffer
        public init(row: Int, tokens: Int, start: Int, cache: MTLBuffer) {
            self.row = row
            self.tokens = tokens
            self.start = start
            self.cache = cache
        }
    }

    /// Attention over the rows of several sequences side by side
    /// (`positions`: every row's position): projections, q absorb, v
    /// expand and o run over all `tokens` rows; the cache writes (latent
    /// norm, key rope), query rope and attention per sequence.
    public func encode(_ enc: MTLComputeCommandEncoder, ops: Ops, weights w: MLAWeights,
                       x: BufferSlice, out: BufferSlice, tokens: Int, sequences: [Sequence],
                       positions allPositions: BufferSlice, scratch: MLAScratch,
                       heads: Range<Int>? = nil) throws {
        let m = spec, t = tokens, width = m.kvCacheEntryWidth
        let owned = heads ?? 0..<m.numHeads
        let h = owned.count
        precondition(owned.lowerBound >= 0 && owned.upperBound <= m.numHeads, "head range out of bounds")
        precondition(t <= scratch.maxTokens, "chunk larger than scratch")
        for sq in sequences {
            precondition(sq.start + sq.tokens <= scratch.maxContext, "context larger than scratch")
            precondition((sq.start + sq.tokens) * width * 4 <= sq.cache.length, "context larger than cache")
        }
        func cacheRow(_ sq: Sequence) -> BufferSlice { BufferSlice(sq.cache, offset: sq.start * width * 4) }
        func rowPositions(_ sq: Sequence) -> BufferSlice { allPositions.advanced(byBytes: sq.row * 4) }

        // KV: latent (normed) and rotated rope key go straight into the cache.
        // Fused: one mla_prepare dispatch does the norm and both ropes once q exists.
        let fusedPrepare = fastKernels && ops.fusedDecode
        try ops.linear(enc, x: x, weight: w.kvA, out: BufferSlice(scratch.kvA), rows: t)
        if !fusedPrepare {
            for sq in sequences {
                let kvA = BufferSlice(scratch.kvA, offset: sq.row * width * 4)
                try ops.rmsNorm(enc, x: kvA, weight: w.kvANorm, out: cacheRow(sq), rows: sq.tokens, eps: eps,
                                inStride: width, outStride: width)
                try encodeRope(enc, ops: ops, in: kvA.advanced(byBytes: m.kvLoraRank * 4),
                               out: cacheRow(sq).advanced(byBytes: m.kvLoraRank * 4), positions: rowPositions(sq),
                               rows: sq.tokens, heads: 1, inStride: width, inHeadStride: 0, outStride: width,
                               outHeadStride: 0)
            }
        }

        let hidden = w.o.shape[0]
        guard h > 0 else {
            if fusedPrepare {
                for sq in sequences {
                    try encodePrepare(enc, ops: ops, weights: w, scratch: scratch, cacheRow: cacheRow(sq),
                                      q: BufferSlice(scratch.q), positions: rowPositions(sq), tokens: sq.tokens,
                                      heads: 0, row: sq.row)
                }
            }
            try ops.zero(enc, out: out, count: t * hidden)
            return
        }
        let qRows = (owned.lowerBound * m.qkHeadDim)..<(owned.upperBound * m.qkHeadDim)
        let kvBRows = (owned.lowerBound * (m.qkNopeHeadDim + m.vHeadDim))..<(owned.upperBound * (m.qkNopeHeadDim + m.vHeadDim))
        let kvB = w.kvB.rows(kvBRows)
        let o = w.o.columns((owned.lowerBound * m.vHeadDim)..<(owned.upperBound * m.vHeadDim))

        // Queries for the owned heads: [t, h, qkHead].
        let q = BufferSlice(scratch.q)
        switch w.query {
        case .direct(let wq):
            try ops.linear(enc, x: x, weight: wq.rows(qRows), out: q, rows: t)
        case .compressed(let a, let norm, let b):
            try ops.linear(enc, x: x, weight: a, out: BufferSlice(scratch.qA), rows: t)
            try ops.rmsNorm(enc, x: BufferSlice(scratch.qA), weight: norm, out: BufferSlice(scratch.qANorm),
                            rows: t, eps: eps)
            try ops.linear(enc, x: BufferSlice(scratch.qANorm), weight: b.rows(qRows), out: q, rows: t)
        }
        for sq in sequences {
            let qs = q.advanced(byBytes: sq.row * h * m.qkHeadDim * 4)
            if fusedPrepare {
                try encodePrepare(enc, ops: ops, weights: w, scratch: scratch, cacheRow: cacheRow(sq), q: qs,
                                  positions: rowPositions(sq), tokens: sq.tokens, heads: h, row: sq.row)
            } else {
                let qRot = qs.advanced(byBytes: m.qkNopeHeadDim * 4)
                try encodeRope(enc, ops: ops, in: qRot, out: qRot, positions: rowPositions(sq), rows: sq.tokens, heads: h,
                               inStride: h * m.qkHeadDim, inHeadStride: m.qkHeadDim,
                               outStride: h * m.qkHeadDim, outHeadStride: m.qkHeadDim)
            }
        }

        let absorb = AbsorbParams(tokens: UInt32(t), heads: UInt32(h), nope: UInt32(m.qkNopeHeadDim),
                                  vDim: UInt32(m.vHeadDim), qkHead: UInt32(m.qkHeadDim), kvLora: UInt32(m.kvLoraRank))
        // Prefill chunks: absorb and expand as one tiled matrix product per head.
        let perHead = (m.qkNopeHeadDim + m.vHeadDim) * kvB.rowStride   // kvB elements per head
        let absorbMM = Ops.BatchedLinear(batches: h, rows: t, outDim: m.kvLoraRank, inDim: m.qkNopeHeadDim,
                                         xRow: h * m.qkHeadDim, xBatch: m.qkHeadDim,
                                         yRow: h * m.kvLoraRank, yBatch: m.kvLoraRank,
                                         wBatch: perHead, wOut: 1, wK: kvB.rowStride)
        let expandMM = Ops.BatchedLinear(batches: h, rows: t, outDim: m.vHeadDim, inDim: m.kvLoraRank,
                                         xRow: h * m.kvLoraRank, xBatch: m.kvLoraRank,
                                         yRow: h * m.vHeadDim, yBatch: m.vHeadDim,
                                         wBatch: perHead, wOut: kvB.rowStride, wK: 1)
        let vOffset = kvB.offset + m.qkNopeHeadDim * kvB.rowStride * kvB.dtype.byteSize
        let prefill = fastKernels && ops.fastLinear && ops.matrixRows(t)
        let absorbBatched = prefill && ops.batchedLinearSupported(absorbMM, dtype: kvB.dtype, offset: kvB.offset)
        let expandBatched = prefill && ops.batchedLinearSupported(expandMM, dtype: kvB.dtype, offset: vOffset)

        // Absorb q_nope into latent space.
        if absorbBatched {
            try ops.batchedLinear(enc, x: q, weights: kvB.buffer, offset: kvB.offset, dtype: kvB.dtype,
                                  out: BufferSlice(scratch.qAbs), absorbMM)
        } else if fastKernels && m.kvLoraRank % 8 == 0
                    && (kvB.dtype == .f32 || (kvB.dtype == .bf16 && kvB.offset % 4 == 0)) {
            let pq = try ops.weightPipeline("mla_absorb_q_fast", kvB)
            enc.setComputePipelineState(pq)
            ops.bind(enc, q, 0)
            enc.setBuffer(kvB.buffer, offset: kvB.offset, index: 1)
            ops.bind(enc, BufferSlice(scratch.qAbs), 2)
            ops.set(enc, absorb, index: 3)
            let cols = 256   // kAbsorbCols
            enc.launchThreadgroups(MTLSize(width: (m.kvLoraRank + cols - 1) / cols, height: h, depth: t),
                                   threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        } else {
            let pq = try ops.weightPipeline("mla_absorb_q", kvB)
            enc.setComputePipelineState(pq)
            ops.bind(enc, q, 0)
            enc.setBuffer(kvB.buffer, offset: kvB.offset, index: 1)
            ops.bind(enc, BufferSlice(scratch.qAbs), 2)
            ops.set(enc, absorb, index: 3)
            dispatch3D(enc, pq, m.kvLoraRank, h, t)
        }

        // Attention over the latent cache: several sequences in one split and
        // one merge where the head-batched kernels apply, else per sequence.
        let headBatchedAll = fastKernels && h % 8 == 0 && h <= Self.headBatchedMaxRows && m.kvLoraRank % 8 == 0
            && m.qkRopeHeadDim % 8 == 0
        let anyWhole = sequences.contains { usesWhole(tokens: $0.tokens, heads: h, ops: ops) }
        if headBatchedAll && !anyWhole && sequences.count > 1 && sequences.count <= Self.maxSequences && t <= scratch.splitGroup {
            try encodeAttentionMulti(enc, ops: ops, sequences: sequences, rows: t, heads: h, q: q,
                                     positions: allPositions, scratch: scratch)
        } else {
        for sq in sequences {
        let t = sq.tokens, startPosition = sq.start, cache = sq.cache, positions = rowPositions(sq)
        let latentBase = sq.row * h * m.kvLoraRank * 4, qBase = sq.row * h * m.qkHeadDim * 4
        if usesWhole(tokens: t, heads: h, ops: ops) {
            try encodeWhole(enc, ops: ops, tokens: t, start: startPosition, heads: h,
                            qAbs: BufferSlice(scratch.qAbs, offset: latentBase), q: q.advanced(byBytes: qBase),
                            cache: cache, positions: positions,
                            out: BufferSlice(scratch.outLatent, offset: latentBase), scratch: scratch)
        } else if fastKernels {
            // Split-key: blocks of splitKeys keys in parallel, then a fixed-order
            // merge; tokens in groups so the partials fit their scratch.
            let headBatched = h % 8 == 0 && h <= Self.headBatchedMaxRows && m.kvLoraRank % 8 == 0
                && m.qkRopeHeadDim % 8 == 0
            let ps0 = try ops.pipeline(headBatched ? "mla_attention_split_hb" : "mla_attention_split")
            let psPaired = headBatched ? try ops.pipeline("mla_attention_split_hb_paired") : ps0
            let pm = try ops.pipeline("mla_attention_merge")
            let tg = MTLSize(width: 256, height: 1, depth: 1)
            var g0 = 0
            while g0 < t {
                let g = min(scratch.splitGroup, t - g0)
                let blocks = (startPosition + g0 + g + Self.splitKeys - 1) / Self.splitKeys
                let perGroup = max(1, min(attentionTokensPerGroup, Self.headBatchedMaxRows / max(h, 1)))
                let params = SplitParams(tokens: UInt32(g), heads: UInt32(h), kvLora: UInt32(m.kvLoraRank),
                                         rope: UInt32(m.qkRopeHeadDim), entryWidth: UInt32(width),
                                         qkHead: UInt32(m.qkHeadDim), nope: UInt32(m.qkNopeHeadDim),
                                         maxSplits: UInt32(scratch.maxSplits), scale: m.softmaxScale,
                                         tokensPerGroup: UInt32(perGroup))
                let pos = positions.advanced(byBytes: g0 * 4)
                // Head-batched shape (identical results for every choice; tuning
                // values swept on M1 Pro): few threadgroups -> unpaired row tiles,
                // wide threadgroups; many -> paired row tiles, then narrow ones.
                let groups = blocks * ((g + perGroup - 1) / perGroup)
                let shape = headBatchedShape
                    ?? (paired: groups >= tuning.attentionPairedFrom,
                        threads: groups < tuning.attentionNarrowFrom ? tuning.attentionWideThreads
                                                                     : tuning.attentionNarrowThreads)
                let ps = shape.paired ? psPaired : ps0
                let hbThreads = min(shape.threads, ps.maxTotalThreadsPerThreadgroup / 32 * 32)
                enc.setComputePipelineState(ps)
                ops.bind(enc, BufferSlice(scratch.qAbs, offset: latentBase + g0 * h * m.kvLoraRank * 4), 0)
                ops.bind(enc, q.advanced(byBytes: qBase + g0 * h * m.qkHeadDim * 4), 1)
                enc.setBuffer(cache, offset: 0, index: 2)
                ops.bind(enc, pos, 3)
                ops.bind(enc, BufferSlice(scratch.partO), 4)
                ops.bind(enc, BufferSlice(scratch.partML), 5)
                ops.set(enc, params, index: 6)
                if headBatched {
                    enc.launchThreadgroups(MTLSize(width: blocks, height: (g + perGroup - 1) / perGroup, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: hbThreads, height: 1, depth: 1))
                } else {
                    enc.launchThreadgroups(MTLSize(width: h, height: blocks, depth: g), threadsPerThreadgroup: tg)
                }
                enc.setComputePipelineState(pm)
                ops.bind(enc, BufferSlice(scratch.partO), 0)
                ops.bind(enc, BufferSlice(scratch.partML), 1)
                ops.bind(enc, pos, 2)
                ops.bind(enc, BufferSlice(scratch.outLatent, offset: latentBase + g0 * h * m.kvLoraRank * 4), 3)
                ops.set(enc, params, index: 4)
                enc.launchThreadgroups(MTLSize(width: h, height: g,
                                               depth: (m.kvLoraRank + Self.mergeThreads - 1) / Self.mergeThreads),
                                       threadsPerThreadgroup: MTLSize(width: Self.mergeThreads, height: 1, depth: 1))
                g0 += g
            }
        } else {
            let pa = try ops.pipeline("mla_attention")
            enc.setComputePipelineState(pa)
            ops.bind(enc, BufferSlice(scratch.qAbs, offset: latentBase), 0)
            ops.bind(enc, q.advanced(byBytes: qBase), 1)
            enc.setBuffer(cache, offset: 0, index: 2)
            ops.bind(enc, positions, 3)
            ops.bind(enc, BufferSlice(scratch.scores), 4)
            ops.bind(enc, BufferSlice(scratch.outLatent, offset: latentBase), 5)
            ops.set(enc, AttnParams(tokens: UInt32(t), heads: UInt32(h), kvLora: UInt32(m.kvLoraRank),
                                    rope: UInt32(m.qkRopeHeadDim), entryWidth: UInt32(width), qkHead: UInt32(m.qkHeadDim),
                                    nope: UInt32(m.qkNopeHeadDim), maxContext: UInt32(scratch.maxContext),
                                    scale: m.softmaxScale), index: 6)
            enc.launchThreadgroups(MTLSize(width: h, height: t, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        }
        }

        // Expand latent output to per-head values, then project (partial over owned heads).
        if expandBatched {
            try ops.batchedLinear(enc, x: BufferSlice(scratch.outLatent), weights: kvB.buffer, offset: vOffset,
                                  dtype: kvB.dtype, out: BufferSlice(scratch.attnV), expandMM)
            try ops.linear(enc, x: BufferSlice(scratch.attnV), weight: o, out: out, rows: t)
            return
        }
        let fastExpand = fastKernels && m.kvLoraRank % 8 == 0
            && (kvB.dtype == .f32 || (kvB.dtype == .bf16 && kvB.offset % 4 == 0))
        let pv = fastExpand ? try ops.weightPipeline("mla_expand_v_fast", kvB)
                            : try ops.weightPipeline("mla_expand_v", kvB)
        enc.setComputePipelineState(pv)
        ops.bind(enc, BufferSlice(scratch.outLatent), 0)
        enc.setBuffer(kvB.buffer, offset: kvB.offset, index: 1)
        ops.bind(enc, BufferSlice(scratch.attnV), 2)
        ops.set(enc, absorb, index: 3)
        if fastExpand {
            let rows = 4   // kExpandRows
            enc.launchThreadgroups(MTLSize(width: (m.vHeadDim + rows - 1) / rows, height: h, depth: t),
                                   threadsPerThreadgroup: MTLSize(width: 32 * rows, height: 1, depth: 1))
        } else {
            dispatch3D(enc, pv, m.vHeadDim, h, t)
        }

        try ops.linear(enc, x: BufferSlice(scratch.attnV), weight: o, out: out, rows: t)
    }

    /// One sequence of `encodeAttentionMulti` (MLASequence in mla/attention_split.metal).
    struct MLASequence { var cache: UInt64; var row0, tokens: UInt32 }
    static let maxSequences = 4096 / MemoryLayout<MLASequence>.stride   // setBytes limit

    /// Head-batched split-key attention of several sequences (rows side by
    /// side, each over its own cache) in one split and one merge dispatch:
    /// one token per threadgroup, each running exactly the per-sequence
    /// kernel's code for that token (results do not depend on tokens per
    /// group or on the threadgroup shape), so the bits are the same. At
    /// short context a sequence alone fills one threadgroup per key block.
    func encodeAttentionMulti(_ enc: MTLComputeCommandEncoder, ops: Ops, sequences: [Sequence], rows t: Int,
                              heads h: Int, q: BufferSlice, positions: BufferSlice, scratch: MLAScratch) throws {
        let m = spec, width = m.kvCacheEntryWidth
        var table = sequences.map { MLASequence(cache: $0.cache.gpuAddress, row0: UInt32($0.row), tokens: UInt32($0.tokens)) }
        for sq in sequences { enc.useResource(sq.cache, usage: .read) }
        var count = UInt32(table.count)
        let blocks = sequences.map { ($0.start + $0.tokens + Self.splitKeys - 1) / Self.splitKeys }.max() ?? 1
        let params = SplitParams(tokens: UInt32(t), heads: UInt32(h), kvLora: UInt32(m.kvLoraRank),
                                 rope: UInt32(m.qkRopeHeadDim), entryWidth: UInt32(width),
                                 qkHead: UInt32(m.qkHeadDim), nope: UInt32(m.qkNopeHeadDim),
                                 maxSplits: UInt32(scratch.maxSplits), scale: m.softmaxScale, tokensPerGroup: 1)
        let groups = blocks * t
        let shape = headBatchedShape
            ?? (paired: groups >= tuning.attentionPairedFrom,
                threads: groups < tuning.attentionNarrowFrom ? tuning.attentionWideThreads : tuning.attentionNarrowThreads)
        let ps = try ops.pipeline(shape.paired ? "mla_attention_split_hb_multi_paired" : "mla_attention_split_hb_multi")
        enc.setComputePipelineState(ps)
        ops.bind(enc, BufferSlice(scratch.qAbs), 0)
        ops.bind(enc, q, 1)
        enc.setBytes(&table, length: table.count * MemoryLayout<MLASequence>.stride, index: 2)
        ops.bind(enc, positions, 3)
        ops.bind(enc, BufferSlice(scratch.partO), 4)
        ops.bind(enc, BufferSlice(scratch.partML), 5)
        ops.set(enc, params, index: 6)
        enc.setBytes(&count, length: 4, index: 7)
        enc.launchThreadgroups(MTLSize(width: blocks, height: t, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: min(shape.threads, ps.maxTotalThreadsPerThreadgroup / 32 * 32),
                                                              height: 1, depth: 1))
        let pm = try ops.pipeline("mla_attention_merge")
        enc.setComputePipelineState(pm)
        ops.bind(enc, BufferSlice(scratch.partO), 0)
        ops.bind(enc, BufferSlice(scratch.partML), 1)
        ops.bind(enc, positions, 2)
        ops.bind(enc, BufferSlice(scratch.outLatent), 3)
        ops.set(enc, params, index: 4)
        enc.launchThreadgroups(MTLSize(width: h, height: t, depth: (m.kvLoraRank + Self.mergeThreads - 1) / Self.mergeThreads),
                               threadsPerThreadgroup: MTLSize(width: Self.mergeThreads, height: 1, depth: 1))
    }

    struct PrepParams {
        var tokens, heads, kvLora, rope, entryWidth, qkHead, nope, interleaved: UInt32
        var attnFactor, eps: Float
    }

    /// mla_prepare: latent norm and key rope into the cache rows, query rope
    /// in place for `heads` heads. Bit-identical to rmsNorm + two encodeRope.
    func encodePrepare(_ enc: MTLComputeCommandEncoder, ops: Ops, weights w: MLAWeights, scratch: MLAScratch,
                       cacheRow: BufferSlice, q: BufferSlice, positions: BufferSlice, tokens: Int, heads: Int,
                       row: Int = 0) throws {
        let m = spec
        let p = try ops.weightPipeline("mla_prepare", w.kvANorm)
        enc.setComputePipelineState(p)
        ops.bind(enc, BufferSlice(scratch.kvA, offset: row * m.kvCacheEntryWidth * 4), 0)
        enc.setBuffer(w.kvANorm.buffer, offset: w.kvANorm.offset, index: 1)
        ops.bind(enc, cacheRow, 2)
        ops.bind(enc, q, 3)
        ops.bind(enc, positions, 4)
        enc.setBuffer(invFreq, offset: 0, index: 5)
        ops.set(enc, PrepParams(tokens: UInt32(tokens), heads: UInt32(heads), kvLora: UInt32(m.kvLoraRank),
                                rope: UInt32(rope.dim), entryWidth: UInt32(m.kvCacheEntryWidth),
                                qkHead: UInt32(m.qkHeadDim), nope: UInt32(m.qkNopeHeadDim),
                                interleaved: rope.interleaved ? 1 : 0, attnFactor: Float(rope.attentionFactor), eps: eps),
                index: 6)
        enc.launchThreadgroups(MTLSize(width: tokens, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: ops.normThreads, height: 1, depth: 1))
    }

    func encodeRope(_ enc: MTLComputeCommandEncoder, ops: Ops, in: BufferSlice, out: BufferSlice,
                    positions: BufferSlice, rows: Int, heads: Int,
                    inStride: Int, inHeadStride: Int, outStride: Int, outHeadStride: Int) throws {
        let p = try ops.pipeline("rope")
        enc.setComputePipelineState(p)
        ops.bind(enc, `in`, 0); ops.bind(enc, out, 1); ops.bind(enc, positions, 2)
        enc.setBuffer(invFreq, offset: 0, index: 3)
        ops.set(enc, RopeParams(rows: UInt32(rows), heads: UInt32(heads), dim: UInt32(rope.dim),
                                inStride: UInt32(inStride), inHeadStride: UInt32(inHeadStride),
                                outStride: UInt32(outStride), outHeadStride: UInt32(outHeadStride),
                                interleaved: rope.interleaved ? 1 : 0, attnFactor: Float(rope.attentionFactor)),
                index: 4)
        dispatch3D(enc, p, rope.dim / 2, heads, rows)
    }

    func dispatch3D(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ x: Int, _ y: Int, _ z: Int) {
        let w = min(p.threadExecutionWidth, max(x, 1))
        let hh = max(1, min(p.maxTotalThreadsPerThreadgroup / w, y))
        enc.launchThreads(MTLSize(width: x, height: y, depth: z),
                          threadsPerThreadgroup: MTLSize(width: w, height: hh, depth: 1))
    }
}
