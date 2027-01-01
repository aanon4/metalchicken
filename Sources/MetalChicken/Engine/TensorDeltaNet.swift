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
    /// `narrow`: these rows are halves, and so are the outputs, by blocks (`narrowDeltaNet`).
    enum DeltaNetInput {
        case convolved(q: BufferSlice, k: BufferSlice, v: BufferSlice)
        case projected(qkv: BufferSlice, history: BufferSlice, conv: GPUTensor, narrow: Bool)
    }

    /// The kernels' scratch for a sequence: keys and queries, then values (include/deltanet_tensor.h), then the solutions.
    static func deltaNetTensorBytes(_ dp: DeltaParams, halves: Int) -> (solutions: Int, total: Int) {
        let c = deltaNetTensorBlock, blocks = (Int(dp.tokens) + c - 1) / c, vDim = Int(dp.vDim)
        let keys = blocks * Int(dp.kHeads) * halves * 2 * c * Int(dp.kDim) * 2                  // dt_keys_at
        let values = blocks * Int(dp.vHeads) * (halves * vDim + (vDim + 127) / 128 * 2) * c * 2   // dt_values_size
        let solution = 4 * 3 * c + halves * c * 2 * c * 2                                         // DTSolution
        return (keys + values, keys + values + blocks * Int(dp.vHeads) * solution)
    }

    /// One sequence's convolution, q / k norms and recurrence without the
    /// steps between; false (nothing encoded) if its shape or tokens need the other kernels.
    func tensorDeltaNet(_ enc: MTLComputeCommandEncoder, w: DeltaNetWeights, _ q: DeltaNetSequence, qkv: BufferSlice,
                        beta: BufferSlice, decay: BufferSlice, scratch s: DeltaNetScratch) throws -> Bool {
        let d = w.spec, dp = deltaParams(d, tokens: q.tokens)
        guard usesChunkedDeltaNet(dp), usesTensorDeltaNet(dp), q.mid == nil, q.mid2 == nil, d.convKernel == 4,   // kDTTaps
              w.conv.dtype == .bf16 || w.conv.dtype == .f32 else { return false }
        try deltaNetProjected(enc, w: w, q, qkv: qkv.advanced(byBytes: q.row * d.convDim * 4), narrow: false, beta: beta, decay: decay,
                              core: BufferSlice(s.core, offset: q.row * d.valueDim * 4), scratch: s)
        return true
    }

    /// That sequence's rows of `qkv` and outputs `core`; beta and decay of the whole step.
    private func deltaNetProjected(_ enc: MTLComputeCommandEncoder, w: DeltaNetWeights, _ q: DeltaNetSequence, qkv: BufferSlice,
                                   narrow: Bool, beta: BufferSlice, decay: BufferSlice, core: BufferSlice, scratch s: DeltaNetScratch) throws {
        let d = w.spec, dp = deltaParams(d, tokens: q.tokens), history = BufferSlice(q.state.conv[q.from])
        try convHistory(enc, x: qkv, stateIn: history, stateOut: BufferSlice(q.state.conv[q.to]),
                        params: ConvParams(tokens: dp.tokens, channels: dp.convDim, taps: 4, dilation: 1, stateRows: 3), narrow: narrow)
        let gate = q.row * d.numValueHeads * 4
        try deltaNetTensor(enc, .projected(qkv: qkv, history: history, conv: w.conv, narrow: narrow), beta: beta.advanced(byBytes: gate),
                           decay: decay.advanced(byBytes: gate), stateIn: q.state.recurrent[q.from],
                           stateOut: q.state.recurrent[q.to], core: core, params: dp, scratch: s.chunk)
    }

    /// Whether a layer's rows pass from launch to launch in 16 bits: where its three large products
    /// run in 8 bits, so by the sequences' class of rows, like these.
    func usesNarrowDeltaNet(_ w: DeltaNetWeights, rows n: Int) -> Bool {
        let d = w.spec, dp = deltaParams(d, tokens: Self.int8MinRows)
        return d.updates == 1 && d.convKernel == 4 && d.valueHeadDim == 128 && usesTensorDeltaNet(dp) && usesChunkedDeltaNet(dp)
            && [w.qkv, w.z, w.out].allSatisfy { usesInt8($0, rows: n) && usesTensorLinear($0, rows: n) }
            && [w.conv, w.norm].allSatisfy { $0.dtype == .bf16 || $0.dtype == .f32 }
    }

    /// A whole layer with its projections' results and the recurrence's outputs as halves: the
    /// chunk's memory traffic is most of what the steps around the products cost. False (nothing
    /// encoded): it runs as before, in float32. A value over 65504 becomes that.
    func narrowDeltaNet(_ enc: MTLComputeCommandEncoder, w: DeltaNetWeights, x: BufferSlice, split ready: SplitRows?, out: BufferSlice, rows n: Int,
                        sequences: [DeltaNetSequence], eps: Float, scratch s: DeltaNetScratch) throws -> Bool {
        let d = w.spec, heads = d.numValueHeads
        guard usesNarrowDeltaNet(w, rows: n),
              sequences.allSatisfy({ $0.mid == nil && $0.mid2 == nil && $0.tokens >= Self.int8MinRows }) else { return false }
        let split = try ready ?? splitRows(rows: n, inDim: w.qkv.shape[1])
        if ready == nil { try encodeSplit(enc, x: x, into: split, rows: n, width: w.qkv.shape[1]) }
        func product(_ rows: SplitRows, _ w: GPUTensor, to y: BufferSlice, narrow: Bool) throws {
            let (o, i) = (UInt32(w.shape[0]), UInt32(w.shape[1]))
            try tensorProduct(enc, rows, weight: w, out: y,
                              params: LinearParams(rows: UInt32(n), inDim: i, outDim: o, inStride: i, outStride: o, wStride: UInt32(w.rowStride),
                                                   groupShift: UInt32(w.int4?.groupShift ?? 0)), narrow: narrow)
        }
        let qkv = BufferSlice(s.qkv), z = BufferSlice(s.z), beta = BufferSlice(s.beta), decay = BufferSlice(s.decay)
        try product(split, w.qkv, to: qkv, narrow: true)
        try product(split, w.z, to: z, narrow: true)
        try deltaNetGates(enc, w: w, x: x, split: split, rows: n, beta: beta, decay: decay, scratch: s)
        // Each sequence's outputs are whole blocks, so up to 15 rows longer than it: at least 64, they fit in float32's place.
        var place = 0, cores: [BufferSlice] = []
        for q in sequences {
            cores.append(BufferSlice(s.core, offset: place * d.valueDim * 2))
            place += (q.tokens + Self.deltaNetTensorBlock - 1) / Self.deltaNetTensorBlock * Self.deltaNetTensorBlock
            try deltaNetProjected(enc, w: w, q, qkv: qkv.advanced(byBytes: q.row * d.convDim * 2), narrow: true, beta: beta, decay: decay,
                                  core: cores.last!, scratch: s)
        }
        precondition(place * d.valueDim * 2 <= s.core.length)
        let normed = try splitRows(rows: n, inDim: d.valueDim), to = rowsTarget(normed, for: w.out, rows: n)
        precondition(to.kind == "codes")
        enc.setComputePipelineState(try weightPipeline("deltanet_gate_blocks", w.norm))
        bind(enc, w.norm.slice, 2)
        set(enc, DeltaGateParams(heads: UInt32(heads), silu: d.outputGate == .silu ? 1 : 0, eps: eps), index: 6)
        for (q, core) in zip(sequences, cores) {
            bind(enc, core, 0)
            bind(enc, z.advanced(byBytes: q.row * d.valueDim * 2), 1)
            bind(enc, to.values.advanced(byBytes: q.row * d.valueDim), 3)
            bind(enc, to.scales.advanced(byBytes: q.row * (d.valueDim / 64) * 4), 4)
            set(enc, UInt32(q.tokens), index: 5)
            enc.launchThreadgroups(MTLSize(width: (q.tokens + Self.deltaNetTensorBlock - 1) / Self.deltaNetTensorBlock, height: heads, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        try product(normed, w.out, to: out, narrow: false)
        return true
    }

    func deltaNetTensor(_ enc: MTLComputeCommandEncoder, _ input: DeltaNetInput, beta: BufferSlice, decay: BufferSlice,
                        stateIn: MTLBuffer, stateOut: MTLBuffer, core: BufferSlice, params dp: DeltaParams,
                        scratch: MTLBuffer) throws {
        let c = Self.deltaNetTensorBlock, halves = context.tuning.numerics.tensorHalves
        let blocks = (Int(dp.tokens) + c - 1) / c
        let bytes = Self.deltaNetTensorBytes(dp, halves: halves)
        precondition(scratch.length >= bytes.total)
        let keys = BufferSlice(scratch), solutions = BufferSlice(scratch, offset: bytes.solutions)
        let first, second, values, weights: BufferSlice, prep: String, scan: String   // scan: reads `values` only if convolved
        switch input {
        case .convolved(let q, let k, let v):
            (first, second, values, weights, prep, scan) = (q, k, v, v, "", "")           // weights unread
        case .projected(let qkv, let history, let conv, let narrow):
            (first, second, values, weights) = (qkv, history, qkv, conv.slice)
            scan = narrow ? "_conv_half" : "_conv"
            prep = (conv.dtype == .bf16 ? "_conv_bf16" : "_conv_f32") + (narrow ? "_half" : "")
        }
        enc.setComputePipelineState(try hybridPipeline("deltanet_tensor_prep_k\(dp.kDim)\(prep)"))
        for (i, b) in [first, second, beta, decay, keys, solutions].enumerated() { bind(enc, b, i) }
        set(enc, dp, index: 6)
        bind(enc, weights, 7)
        enc.launchThreadgroups(MTLSize(width: blocks, height: Int(dp.kHeads), depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        enc.setComputePipelineState(try hybridPipeline("deltanet_tensor_scan_k\(dp.kDim)\(scan)"))
        for (i, b) in [values, keys, solutions, BufferSlice(stateIn), BufferSlice(stateOut), core].enumerated() { bind(enc, b, i) }
        set(enc, dp, index: 6)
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
