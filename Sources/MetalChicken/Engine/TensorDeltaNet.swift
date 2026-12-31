import Metal

/// DeltaNet layers of prompt chunks on the neural accelerators
/// (recurrent/deltanet_tensor.metal, deltanet_gate_tensor.metal;
/// `numerics.deltaNetKernels` `.tensor`).
extension Ops {
    static let deltaNetTensorBlock = 16   // kDTBlock

    /// Whether a chunked recurrence (`usesChunkedDeltaNet`) runs there.
    func usesTensorDeltaNet(_ dp: DeltaParams) -> Bool {
        deltaNetKernels == .tensor && (dp.kDim == 64 || dp.kDim == 128) && dp.vDim % 16 == 0
            && dp.vHeads % dp.kHeads == 0 && context.hasLaneLayout
    }

    /// The recurrence's inputs: normed q and k and convolved v (rows of q | k |
    /// v), or the projections' q | k | v rows with the convolution's history
    /// and weights (the kernels then do all of it).
    enum DeltaNetInput {
        case convolved(q: BufferSlice, k: BufferSlice, v: BufferSlice)
        case projected(qkv: BufferSlice, history: BufferSlice, conv: GPUTensor)
    }

    /// One sequence's convolution, q / k norms and recurrence without the
    /// steps between; false (nothing encoded) if its shape or tokens need the other kernels.
    func tensorDeltaNet(_ enc: MTLComputeCommandEncoder, w: DeltaNetWeights, _ q: DeltaNetSequence, qkv: BufferSlice,
                        beta: BufferSlice, decay: BufferSlice, scratch s: DeltaNetScratch) throws -> Bool {
        let d = w.spec, dp = deltaParams(d, tokens: q.tokens)
        guard usesChunkedDeltaNet(dp), usesTensorDeltaNet(dp), q.mid == nil, q.mid2 == nil, d.convKernel == 4,   // kDTTaps
              w.conv.dtype == .bf16 || w.conv.dtype == .f32 else { return false }
        let rows = qkv.advanced(byBytes: q.row * d.convDim * 4), history = BufferSlice(q.state.conv[q.from])
        try convHistory(enc, x: rows, stateIn: history, stateOut: BufferSlice(q.state.conv[q.to]),
                        params: ConvParams(tokens: dp.tokens, channels: dp.convDim, taps: 4, dilation: 1, stateRows: 3))
        let gate = q.row * d.numValueHeads * 4
        try deltaNetTensor(enc, .projected(qkv: rows, history: history, conv: w.conv), beta: beta.advanced(byBytes: gate),
                           decay: decay.advanced(byBytes: gate), stateIn: q.state.recurrent[q.from],
                           stateOut: q.state.recurrent[q.to], core: BufferSlice(s.core, offset: q.row * d.valueDim * 4),
                           params: dp, scratch: s.chunk)
        return true
    }

    func deltaNetTensor(_ enc: MTLComputeCommandEncoder, _ input: DeltaNetInput, beta: BufferSlice, decay: BufferSlice,
                        stateIn: MTLBuffer, stateOut: MTLBuffer, core: BufferSlice, params dp: DeltaParams,
                        scratch: MTLBuffer) throws {
        let c = Self.deltaNetTensorBlock, halves = context.tuning.numerics.tensorHalves
        let blocks = (Int(dp.tokens) + c - 1) / c
        let keyBytes = blocks * Int(dp.kHeads) * halves * 2 * c * Int(dp.kDim) * 2
        let solutionBytes = 4 * 3 * c + halves * c * 2 * c * 2   // DTSolution
        precondition(scratch.length >= keyBytes + blocks * Int(dp.vHeads) * solutionBytes)
        let keys = BufferSlice(scratch), solutions = BufferSlice(scratch, offset: keyBytes)
        let first, second, values, history, weights: BufferSlice, suffix: String
        switch input {
        case .convolved(let q, let k, let v):
            (first, second, values, history, weights, suffix) = (q, k, v, v, v, "")   // the last two unread
        case .projected(let qkv, let h, let conv):
            (first, second, values, history, weights) = (qkv, h, qkv, h, conv.slice)
            suffix = conv.dtype == .bf16 ? "_conv_bf16" : "_conv_f32"
        }
        enc.setComputePipelineState(try hybridPipeline("deltanet_tensor_prep_k\(dp.kDim)\(suffix)"))
        for (i, b) in [first, second, beta, decay, keys, solutions].enumerated() { bind(enc, b, i) }
        set(enc, dp, index: 6)
        bind(enc, weights, 7)
        enc.launchThreadgroups(MTLSize(width: blocks, height: Int(dp.kHeads), depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(try hybridPipeline("deltanet_tensor_scan_k\(dp.kDim)\(suffix)"))
        for (i, b) in [values, keys, solutions, BufferSlice(stateIn), BufferSlice(stateOut), core].enumerated() { bind(enc, b, i) }
        set(enc, dp, index: 6)
        bind(enc, weights, 7)
        bind(enc, history, 8)
        enc.launchThreadgroups(MTLSize(width: Int(dp.vDim) / 16, height: Int(dp.vHeads), depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
    }

    struct DeltaGateParams { var heads, silu: UInt32; var eps: Float }

    /// The output's gated norm and projection, the normed rows written only as
    /// the product reads them; false if the projection runs elsewhere.
    func tensorGate(_ enc: MTLComputeCommandEncoder, w: DeltaNetWeights, eps: Float, scratch s: DeltaNetScratch,
                    out: BufferSlice, rows n: Int) throws -> Bool {
        let d = w.spec
        guard deltaNetKernels == .tensor, d.valueHeadDim == 128, d.numValueHeads <= 64, usesTensorLinear(w.out, rows: n),
              w.norm.dtype == .bf16 || w.norm.dtype == .f32 else { return false }
        let split = try splitRows(rows: n, inDim: d.valueDim)
        let each = [1, 2, 4].first { 16 * $0 >= d.numValueHeads }!   // kDGGroups
        let to = rowsTarget(split, for: w.out, rows: n)
        enc.setComputePipelineState(try hybridPipeline("deltanet_gate_\(to.kind)_n\(each)_\(w.norm.dtype == .bf16 ? "bf16" : "f32")"))
        for (i, b) in [BufferSlice(s.core), BufferSlice(s.z), w.norm.slice, to.values, to.scales, split.sums].enumerated() {
            bind(enc, b, i)
        }
        set(enc, DeltaGateParams(heads: UInt32(d.numValueHeads), silu: d.outputGate == .silu ? 1 : 0, eps: eps), index: 6)
        enc.launchThreadgroups(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        try tensorProduct(enc, split, weight: w.out, out: out,
                          params: LinearParams(rows: UInt32(n), inDim: UInt32(d.valueDim), outDim: UInt32(w.out.shape[0]),
                                               inStride: UInt32(d.valueDim), outStride: UInt32(w.out.shape[0]),
                                               wStride: UInt32(w.out.rowStride), groupShift: UInt32(w.out.int4?.groupShift ?? 0)))
        return true
    }
}
