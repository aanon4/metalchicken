import Foundation
import Metal

// MARK: - Gated DeltaProduct (Dory2)

/// A Gated DeltaNet with several state updates per token
/// (`GatedDeltaNetSpec.updates`), separate projections and a grouped output norm.
public struct DeltaProductWeights: Sendable {
    public let spec: GatedDeltaNetSpec
    public let v, k, q, z, b, a: GPUTensor
    public let conv: GPUTensor          // [convDim, 1, kernel]: every v, every k, q
    public let aLog, dtBias: GPUTensor  // [vHeads]
    public let norm: GPUTensor          // [valueDim]
    public let out: GPUTensor           // [hidden, valueDim]

    init(weights w: ModelWeights, prefix p: String, spec d: GatedDeltaNetSpec, hidden: Int,
         quantization: WeightQuantization? = nil) throws {
        spec = d
        func linear(_ name: String, _ out: Int) throws -> GPUTensor {
            try w.linear("\(p).\(name)", out: out, in: hidden, quantization: quantization)
        }
        v = try linear("v_proj", d.updates * d.valueDim)
        k = try linear("k_proj", d.updates * d.keyDim)
        q = try linear("q_proj", d.keyDim)
        z = try linear("z_proj", d.valueDim)
        b = try linear("b_proj", d.updates * d.numValueHeads)
        a = try linear("a_proj", d.numValueHeads)
        conv = try w.tensor("\(p).conv1d.weight", shape: [d.convDim, 1, d.convKernel])
        let h = [d.numValueHeads]
        let aLog = try w.tensor("\(p).A_log", shape: h), dtBias = try w.tensor("\(p).dt_bias", shape: h)
        let same = aLog.dtype == dtBias.dtype   // the gate kernel takes one type for both
        self.aLog = same ? aLog : try w.floatCopy("\(p).A_log", shape: h)
        self.dtBias = same ? dtBias : try w.floatCopy("\(p).dt_bias", shape: h)
        norm = try w.tensor("\(p).norm.weight", shape: [d.valueDim])
        out = try w.linear("\(p).out_proj", out: hidden, in: d.valueDim, quantization: quantization)
    }

    var byteCount: Int { totalBytes([v, k, q, z, b, a, conv, aLog, dtBias, norm, out]) }
}

/// Scratch of a DeltaProduct block for `maxTokens` rows; the recurrence's
/// buffers hold `updates` virtual tokens per row.
final class DeltaProductScratch: @unchecked Sendable {
    let mixed, conv, z, a, b, beta, decay, qn, kn, values, core, read, normed, chunk: MTLBuffer
    init(context c: MetalContext, spec d: GatedDeltaNetSpec, maxTokens t: Int) throws {
        let n = t * d.updates
        mixed = try c.floatBuffer(count: t * d.convDim)
        conv = try c.floatBuffer(count: t * d.convDim)
        z = try c.floatBuffer(count: t * d.valueDim)
        a = try c.floatBuffer(count: t * d.numValueHeads)
        b = try c.floatBuffer(count: n * d.numValueHeads)
        beta = try c.floatBuffer(count: n * d.numValueHeads)
        decay = try c.floatBuffer(count: n * d.numValueHeads)
        qn = try c.floatBuffer(count: n * d.keyDim)
        kn = try c.floatBuffer(count: n * d.keyDim)
        values = try c.floatBuffer(count: n * (2 * d.keyDim + d.valueDim))
        core = try c.floatBuffer(count: n * d.valueDim)
        read = try c.floatBuffer(count: t * d.valueDim)
        normed = try c.floatBuffer(count: t * d.valueDim)
        chunk = try c.floatBuffer(count: Ops.deltaNetChunkScratchFloats(spec: d, tokens: n))
    }
}

extension Ops {
    struct DeltaProductParams { var tokens, updates, kHeads, vHeads, kDim, vDim, convDim, outDim: UInt32 }

    /// DeltaProduct over the rows of several sequences side by side (as
    /// `deltaNet`): the projections, gates, output norm and output projection
    /// run over all `n` rows, the convolution and recurrence per sequence.
    func deltaProduct(_ enc: MTLComputeCommandEncoder, w: DeltaProductWeights, x: BufferSlice, out: BufferSlice, tokens n: Int,
                      sequences: [DeltaNetSequence], eps: Float, scratch s: DeltaProductScratch) throws {
        let d = w.spec, m = d.updates, recWidth = 2 * d.keyDim + d.valueDim
        // The convolution's channels in the checkpoint's order: every v, every k, q.
        try linear(enc, x: x, weight: w.v, out: BufferSlice(s.mixed), rows: n, outStride: d.convDim)
        try linear(enc, x: x, weight: w.k, out: BufferSlice(s.mixed, offset: m * d.valueDim * 4), rows: n, outStride: d.convDim)
        try linear(enc, x: x, weight: w.q, out: BufferSlice(s.mixed, offset: m * (d.valueDim + d.keyDim) * 4), rows: n,
                   outStride: d.convDim)
        try linear(enc, x: x, weight: w.z, out: BufferSlice(s.z), rows: n)
        try linear(enc, x: x, weight: w.b, out: BufferSlice(s.b), rows: n)
        try linear(enc, x: x, weight: w.a, out: BufferSlice(s.a), rows: n)
        let pp = DeltaProductParams(tokens: UInt32(n), updates: UInt32(m), kHeads: UInt32(d.numKeyHeads),
                                    vHeads: UInt32(d.numValueHeads), kDim: UInt32(d.keyHeadDim), vDim: UInt32(d.valueHeadDim),
                                    convDim: UInt32(d.convDim), outDim: UInt32(recWidth))
        let pg = try weightPipeline("delta_product_gates", w.aLog)
        enc.setComputePipelineState(pg)
        bind(enc, BufferSlice(s.a), 0); bind(enc, BufferSlice(s.b), 1)
        bind(enc, w.aLog.slice, 2); bind(enc, w.dtBias.slice, 3)
        bind(enc, BufferSlice(s.beta), 4); bind(enc, BufferSlice(s.decay), 5); set(enc, pp, index: 6)
        grid(enc, pg, m * d.numValueHeads, n)
        for q in sequences {
            let conv = BufferSlice(s.conv, offset: q.row * d.convDim * 4), first = q.row * m
            try causalConv(enc, x: BufferSlice(s.mixed, offset: q.row * d.convDim * 4), weight: w.conv, out: conv,
                           stateIn: BufferSlice(q.state.conv[q.from]), stateOut: BufferSlice(q.state.conv[q.to]),
                           tokens: q.tokens, channels: d.convDim, kernel: d.convKernel, dilation: 1)
            var qp = pp
            qp.tokens = UInt32(q.tokens)
            let pe = try pipeline("delta_product_expand")
            enc.setComputePipelineState(pe)
            bind(enc, conv, 0); bind(enc, BufferSlice(s.qn, offset: first * d.keyDim * 4), 1)
            bind(enc, BufferSlice(s.kn, offset: first * d.keyDim * 4), 2)
            bind(enc, BufferSlice(s.values, offset: first * recWidth * 4), 3); set(enc, qp, index: 4)
            simdgroups(enc, d.numKeyHeads, q.tokens * m)
            var dp = DeltaParams(tokens: UInt32(q.tokens * m), kHeads: pp.kHeads, vHeads: pp.vHeads, kDim: pp.kDim,
                                 vDim: pp.vDim, convDim: UInt32(recWidth))
            // Up to each state wanted inside the step (after tokens 1 and 2, for
            // drafts), then the rest: the per-token kernels give the same bits
            // however a step is split, and are chosen by the step's tokens.
            var state = q.from, done = 0
            for (slot, end) in [(q.mid, 1), (q.mid2, 2), (q.to, q.tokens)] {
                guard let slot else { continue }
                precondition(end > done && end <= q.tokens, "a state inside the step")
                dp.tokens = UInt32((end - done) * m)
                try deltaNetRecurrence(enc, qn: s.qn, kn: s.kn, conv: s.values, beta: s.beta, decay: s.decay,
                                       stateIn: q.state.recurrent[state], stateOut: q.state.recurrent[slot], core: s.core,
                                       params: dp, chunkScratch: q.tokens >= deltaNetChunkFrom ? s.chunk : nil,
                                       row: first + done * m)
                (state, done) = (slot, end)
            }
        }
        let pr = try pipeline("delta_product_read")
        enc.setComputePipelineState(pr)
        bind(enc, BufferSlice(s.core), 0); bind(enc, BufferSlice(s.read), 1); set(enc, pp, index: 2)
        grid(enc, pr, d.valueDim, n)
        // y silu(z), then an RMSNorm per key head's group: Mamba2's gated norm.
        let np = Mamba2Params(tokens: UInt32(n), heads: pp.vHeads, headDim: pp.vDim, stateSize: 0, groups: pp.kHeads,
                              convDim: 0, innerDim: UInt32(d.valueDim), dtMin: 0, dtMax: .infinity, eps: eps,
                              normMode: Mamba2Spec.OutputNorm.gateThenNorm.rawValue)
        let pn = try weightPipeline("mamba2_gated_norm", w.norm)
        enc.setComputePipelineState(pn)
        bind(enc, BufferSlice(s.read), 0); bind(enc, BufferSlice(s.z), 1); bind(enc, w.norm.slice, 2)
        bind(enc, BufferSlice(s.normed), 3); set(enc, np, index: 4)
        enc.launchThreadgroups(MTLSize(width: d.numKeyHeads, height: n, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: normThreads, height: 1, depth: 1))
        try linear(enc, x: BufferSlice(s.normed), weight: w.out, out: out, rows: n)
    }
}
