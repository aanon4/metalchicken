import Metal

/// The indexer's scores and choice for prompt chunks on the neural
/// accelerators (attention/indexer_chunk.metal).
extension Ops {
    struct ChunkScoreParams {
        var tokens, heads, groups, stride, budgetGroups, startPos, ratio: UInt32
        var scale: Float
    }

    /// Groups per row of the scores, which the kernels take 32 at a time.
    static func pickStride(_ groups: Int) -> Int { (groups + 31) / 32 * 32 }

    /// Whether the chunks that attend on the accelerators choose their groups so: by the layer only.
    func usesChunkIndexer(_ w: AttentionWeights, ropeDim: Int, scratch s: AttentionScratch) -> Bool {
        guard let ix = w.spec.indexer, let q = w.indexQNorm, let k = w.indexKNorm, w.largestIndexNorms != nil, s.indexHalves != nil,
              s.tileBlocks != nil, s.kernels != .reference else { return false }
        return Self.chunkIndexerDims.contains(ix.headDim) && ix.budget >= ix.compressRatio && ropeDim % 8 == 0 && ropeDim <= ix.headDim
            && q.dtype == k.dtype && (q.dtype == .bf16 || q.dtype == .f32)
    }
    static let chunkIndexerDims = [32, 64, 128]

    /// The powers of two that queries and keys are rounded with, and the one
    /// that makes any of their scores fit a half.
    static func indexScales(_ w: AttentionWeights, norm: NormSpec) -> (q: Float, k: Float, scores: Float) {
        let ix = w.spec.indexer!, off = abs(norm.weightOffset), largest = w.largestIndexNorms!
        // (A rotation makes a value at most sqrt(2) times the pair's larger one.)
        let q = boundScale(weight: (largest.q + off) * Float(2).squareRoot(), dim: ix.headDim)
        let k = boundScale(weight: (largest.k + off) * Float(2).squareRoot(), dim: ix.headDim)
        // Each head's |q| |k| <= dim x the norms' largest weights.
        let most = Float(ix.numHeads * ix.headDim) * (largest.q + off) * (largest.k + off)
        return (q, k, most > 0 && most.isFinite ? Float(sign: .plus, exponent: 14 - Int(most.exponent), significand: 1) / q / k : 1)
    }

    /// The indexer's queries of all rows from their projection `raw`: normed, roped, rounded.
    func indexQueries(_ enc: MTLComputeCommandEncoder, w: AttentionWeights, raw: BufferSlice, rows: Int, norm: NormSpec,
                      positions: BufferSlice, invFreq: MTLBuffer, ropeDim: Int, scratch s: AttentionScratch) throws {
        let ix = w.spec.indexer!, qn = w.indexQNorm!, h = s.indexHalves!
        enc.setComputePipelineState(try hybridPipeline("qsa_prep_d\(ix.headDim)_\(qn.dtype == .bf16 ? "bf16" : "f32")"))
        for (i, b) in [raw, raw, raw, raw, qn.slice, qn.slice, positions, BufferSlice(invFreq), BufferSlice(h.q), BufferSlice(h.scale)].enumerated() {
            bind(enc, b, i)
        }
        set(enc, AttendPrepParams(qHeads: UInt32(ix.numHeads), kHeads: 0, qStride: UInt32(ix.headDim), ropeDim: UInt32(ropeDim), eps: norm.eps,
                                  offset: norm.weightOffset, attnFactor: 1, splitScale: Self.indexScales(w, norm: norm).q, floats: 0, codes: 0), index: 10)
        enc.launchThreadgroups(MTLSize(width: ix.numHeads, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// The groups each token of one sequence's chunk picks, a bit per group, into `picks`
    /// (rows of `pickStride(groups)` bits). `q`: its rows of `indexQueries`.
    func pickGroups(_ enc: MTLComputeCommandEncoder, q: BufferSlice, keys: MTLBuffer, picks: BufferSlice, tokens t: Int, groups: Int, start: Int,
                    indexer ix: IndexerSpec, scales: (q: Float, k: Float, scores: Float), scratch s: AttentionScratch) throws {
        let d = ix.headDim, stride = Self.pickStride(groups), halves = BufferSlice(s.indexHalves!.keys), scores = BufferSlice(s.scores!)
        precondition(t >= 16 && t * stride * 2 <= s.scores!.length && stride * d * 2 <= s.indexHalves!.keys.length, "indexer scratch too small")
        enc.setComputePipelineState(try pipeline("qsa_index_keys"))
        enc.setBuffer(keys, offset: 0, index: 0); bind(enc, halves, 1); set(enc, scales.k, index: 2)
        enc.launchThreads(MTLSize(width: groups * d / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        let p = ChunkScoreParams(tokens: UInt32(t), heads: UInt32(ix.numHeads), groups: UInt32(groups), stride: UInt32(stride),
                                 budgetGroups: UInt32(ix.budget / ix.compressRatio), startPos: UInt32(start), ratio: UInt32(ix.compressRatio), scale: scales.scores)
        enc.setComputePipelineState(try pipeline("qsa_index_scores_d\(d)"))
        bind(enc, q, 0); bind(enc, halves, 1); bind(enc, scores, 2); set(enc, p, index: 3)
        enc.launchThreadgroups(MTLSize(width: stride / 32, height: (t + 15) / 16, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        try pickBest(enc, scores: scores, picks: picks, params: p)
    }

    /// `qsa_index_pick` alone: any number of simdgroups up to 32 gives the same bits.
    func pickBest(_ enc: MTLComputeCommandEncoder, scores: BufferSlice, picks: BufferSlice, params p: ChunkScoreParams, simdgroups: Int? = nil) throws {
        enc.setComputePipelineState(try pipeline("qsa_index_pick"))
        bind(enc, scores, 0); bind(enc, picks, 1); set(enc, p, index: 2)
        enc.launchThreadgroups(MTLSize(width: Int(p.tokens), height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32 * (simdgroups ?? (p.tokens < 256 ? 16 : 8)), height: 1, depth: 1))
    }
}
