import Metal

/// What stands between the linears and the products of a prompt chunk's
/// attention, in fewer passes (attention/prep_tensor.metal).
extension Ops {
    struct AttendPrepParams {
        var qHeads, kHeads, qStride, ropeDim: UInt32
        var eps, offset, attnFactor, splitScale: Float
        var floats, codes: UInt32
        var halves: UInt32 = 0
    }

    /// Whether a run of `rows` prepares its heads with `qsa_prep`: by its class
    /// of linears, which its sequences share, and the layer only, since every
    /// row's q and k must have the bits they have alone (`headNormRope` sums
    /// in another order).
    func usesAttendPrep(_ w: AttentionWeights, rows: Int, ropeDim: Int, scratch s: AttentionScratch) -> Bool {
        let a = w.spec
        guard attentionTensorFrom > 0, linearClass(rows: rows).tensorRows > 0, s.qSplit != nil, s.kernels != .reference,
              let r = a.rope, !r.interleaved, r.longFrom == nil, ropeDim % 8 == 0, ropeDim <= a.headDim,
              let q = w.qNorm, let k = w.kNorm, !a.qkNormWhole, w.largestQNorm != nil else { return false }
        return q.dtype == k.dtype && (q.dtype == .bf16 || q.dtype == .f32)
    }

    /// Every row's q and k heads normed and roped: q into `s.qSplit` (a head
    /// a row, all with one power of two; or `codes`, a scale each) and, with `floats`, `s.q`.
    func attendPrep(_ enc: MTLComputeCommandEncoder, w: AttentionWeights, q: BufferSlice, k: BufferSlice, kOut: BufferSlice, rows: Int,
                    norm: NormSpec, positions: BufferSlice, invFreq: MTLBuffer, ropeDim: Int, floats: Bool, codes: Bool = false,
                    halves: Bool = false, scratch s: AttentionScratch) throws {
        let a = w.spec, split = s.qSplit!, qn = w.qNorm!, kn = w.kNorm!, factor = Float(a.rope?.attentionFactor ?? 1)
        // A rotation makes a value at most sqrt(2) times the pair's larger one.
        let bound = (w.largestQNorm! + abs(norm.weightOffset)) * abs(factor) * Float(2).squareRoot()
        enc.setComputePipelineState(try hybridPipeline("qsa_prep_d\(a.headDim)_\(qn.dtype == .bf16 ? "bf16" : "f32")"))
        for (i, b) in [q, BufferSlice(s.q), k, kOut, qn.slice, kn.slice, positions, BufferSlice(invFreq), split.halves, split.scale].enumerated() {
            bind(enc, b, i)
        }
        set(enc, AttendPrepParams(qHeads: UInt32(a.numHeads), kHeads: UInt32(a.numKVHeads), qStride: UInt32(a.gateInQ ? 2 * a.headDim : a.headDim),
                                  ropeDim: UInt32(ropeDim), eps: norm.eps, offset: norm.weightOffset, attnFactor: factor,
                                  splitScale: Self.boundScale(weight: bound, dim: a.headDim), floats: floats ? 1 : 0, codes: codes ? 1 : 0, halves: halves ? 1 : 0), index: 10)
        enc.launchThreadgroups(MTLSize(width: a.numHeads + a.numKVHeads, height: rows, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Whether q's projection and the attention's output pass from launch to launch in 16 bits: where that
    /// projection and the last one run in 8 bits, so by the sequences' class of rows, like these. (A value over
    /// 65504 becomes that.)
    func usesNarrowAttention(_ w: AttentionWeights, rows n: Int, sequences: [AttentionSequence], ropeDim: Int, scratch s: AttentionScratch) -> Bool {
        let a = w.spec
        return s.narrow && a.outputGate && a.gateInQ && w.gate == nil && w.qBias == nil && a.numHeads * a.headDim <= 8192
            && [w.q, w.o].allSatisfy { usesInt8($0, rows: n) && usesTensorLinear($0, rows: n) } && usesAttendPrep(w, rows: n, ropeDim: ropeDim, scratch: s)
            && sequences.allSatisfy { $0.cache.format == .codes && $0.tokens >= max(Self.int8MinRows, attentionTensorFrom, matmulMinRows) }
    }

    struct GateSplitParams { var width, headDim, gateStride, halves: UInt32 }

    /// The gated output and its projection, the gated rows written only as the
    /// product reads them (the same bits); false if the projection runs elsewhere. `halves`: what `x` and `gate` hold.
    func gateAndProject(_ enc: MTLComputeCommandEncoder, w: AttentionWeights, x: BufferSlice, gate: BufferSlice, gateStride: Int,
                        out: BufferSlice, rows: Int, halves: Bool = false) throws -> Bool {
        let a = w.spec, width = a.numHeads * a.headDim
        guard usesTensorLinear(w.o, rows: rows), a.headDim % 4 == 0, let n = [1, 2, 4].first(where: { width <= 2048 * $0 }) else { return false }
        let split = try splitRows(rows: rows, inDim: width)
        let to = rowsTarget(split, for: w.o, rows: rows)
        enc.setComputePipelineState(try hybridPipeline("qsa_gate_\(to.kind)_n\(n)"))
        for (i, b) in [x, gate, to.values, to.scales, split.sums].enumerated() { bind(enc, b, i) }
        set(enc, GateSplitParams(width: UInt32(width), headDim: UInt32(a.headDim), gateStride: UInt32(gateStride), halves: halves ? 1 : 0), index: 5)
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        try tensorProduct(enc, split, weight: w.o, out: out,
                          params: LinearParams(rows: UInt32(rows), inDim: UInt32(width), outDim: UInt32(w.o.shape[0]), inStride: UInt32(width),
                                               outStride: UInt32(w.o.shape[0]), wStride: UInt32(w.o.rowStride), groupShift: UInt32(w.o.int4?.groupShift ?? 0)))
        return true
    }
}
