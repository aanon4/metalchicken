import Foundation
import Metal

// MARK: - Mamba2 (SSD) block

/// A Mamba2 mixer's weights. in_proj is read as three row views (z, x B C,
/// dt), so each part is its own linear.
public struct Mamba2Weights: Sendable {
    public let spec: Mamba2Spec
    public let z, xbc, dt: GPUTensor   // rows of in_proj [projDim, hidden]
    public let conv: GPUTensor         // [convDim, 1, kernel]
    public let convBias: BufferSlice?  // F32 [convDim]
    /// F32 A_log [heads] | dt_bias [heads] | D [heads].
    public let headParams: BufferSlice
    public let norm: GPUTensor?        // [innerDim]; nil with outputNorm .gateOnly
    /// x | B | C column scales (`projScales`), F32 [convDim].
    public let xbcScale: BufferSlice?
    public let out: GPUTensor          // [hidden, innerDim]

    init(weights w: ModelWeights, prefix p: String, spec m: Mamba2Spec, hidden: Int,
         quantization: WeightQuantization? = nil) throws {
        spec = m
        guard !m.projBias else { throw ConfigError.unsupported("Mamba2 in_proj / out_proj biases") }
        let proj = try w.linear("\(p).in_proj", out: m.projDim, in: hidden, quantization: quantization)
        let i = m.innerDim
        z = proj.rows(0..<i)
        xbc = proj.rows(i..<(i + m.convDim))
        dt = proj.rows((i + m.convDim)..<m.projDim)
        conv = try w.tensor("\(p).conv1d.weight", shape: [m.convDim, 1, m.convKernel])
        func floats(_ name: String, _ count: Int) throws -> [Float] {
            let v = try w.store.floats(name)
            guard v.count == count else { throw EngineError.shapeMismatch(name, expected: [count], actual: [v.count]) }
            return v
        }
        func buffer(_ v: [Float], _ name: String) throws -> BufferSlice {
            guard let b = w.device.makeBuffer(bytes: v, length: v.count * 4, options: .storageModeShared) else {
                throw EngineError.bufferCreationFailed(name)
            }
            return BufferSlice(b)
        }
        convBias = m.convBias ? try buffer(try floats("\(p).conv1d.bias", m.convDim), "\(p).conv1d.bias") : nil
        let h = m.numHeads
        headParams = try buffer(try floats("\(p).A_log", h) + floats("\(p).dt_bias", h) + floats("\(p).D", h),
                                "\(p) head parameters")
        norm = m.outputNorm == .gateOnly ? nil : try w.tensor("\(p).norm.weight", shape: [i])
        if let s = m.projScales {
            guard s.count == 5 else { throw ConfigError.badField("Mamba2 projScales (5 sections)") }
            let gs = m.groups * m.stateSize
            xbcScale = try buffer([Float](repeating: s[1], count: i) + [Float](repeating: s[2], count: gs)
                                  + [Float](repeating: s[3], count: gs), "\(p) x B C scales")
        } else {
            xbcScale = nil
        }
        out = try w.linear("\(p).out_proj", out: hidden, in: i, quantization: quantization)
    }

    var byteCount: Int { [z, xbc, dt, conv, out].reduce(norm?.byteCount ?? 0) { $0 + $1.byteCount } }
}

/// Scratch for a Mamba2 block of up to `maxTokens` rows.
final class Mamba2Scratch: @unchecked Sendable {
    let z, xbc, conv, dtRaw, dt, decay, y, normed: MTLBuffer
    /// The chunked scan's scratch (`Ops.mamba2ChunkScratchFloats`).
    let chunk: MTLBuffer
    init(context c: MetalContext, spec m: Mamba2Spec, maxTokens t: Int, from buffers: BufferSource? = nil) throws {
        let source = buffers ?? c
        chunk = try source.floatBuffer(count: Ops.mamba2ChunkScratchFloats(m, tokens: t))
        z = try source.floatBuffer(count: t * m.innerDim)
        xbc = try source.floatBuffer(count: t * m.convDim)
        conv = try source.floatBuffer(count: t * m.convDim)
        dtRaw = try source.floatBuffer(count: t * m.numHeads)
        dt = try source.floatBuffer(count: t * m.numHeads)
        decay = try source.floatBuffer(count: t * m.numHeads)
        y = try source.floatBuffer(count: t * m.innerDim)
        normed = try source.floatBuffer(count: t * m.innerDim)
    }
}

extension Ops {
    struct Mamba2Params {
        var tokens, heads, headDim, stateSize, groups, convDim, innerDim: UInt32
        var dtMin, dtMax, eps: Float
        var normMode: UInt32
    }

    /// The recurrence over one sequence's `tokens`: conv [tokens, convDim]
    /// (x | B | C after the conv), dt and decay [tokens, heads], head
    /// parameters (A_log | dt_bias | D), state in -> out, y [tokens, innerDim];
    /// `stateMid` gets the state after the first token. Fast or reference by
    /// `mamba2Kernels`.
    func mamba2Scan(_ enc: MTLComputeCommandEncoder, spec m: Mamba2Spec, params: Mamba2Params, tokens: Int,
                    conv: BufferSlice, dt: BufferSlice, decay: BufferSlice, headParams: BufferSlice,
                    stateIn: BufferSlice, stateOut: BufferSlice, stateMid: BufferSlice?, y: BufferSlice,
                    chunkScratch: MTLBuffer? = nil) throws {
        var qp = params
        qp.tokens = UInt32(tokens)
        if stateMid == nil, let scratch = chunkScratch, usesChunkedMamba2(m, tokens: tokens),
           scratch.length >= 4 * Self.mamba2ChunkScratchFloats(m, tokens: tokens) {
            let chunks = (tokens + Self.mamba2Chunk - 1) / Self.mamba2Chunk
            let pc = try hybridPipeline("mamba2_chunk_cb")
            enc.setComputePipelineState(pc)
            bind(enc, conv, 0); bind(enc, BufferSlice(scratch), 1); set(enc, qp, index: 2)
            enc.launchThreadgroups(MTLSize(width: chunks, height: m.groups, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            let pd = try hybridPipeline("mamba2_chunk_decay")
            enc.setComputePipelineState(pd)
            bind(enc, dt, 0); bind(enc, headParams, 1); bind(enc, BufferSlice(scratch), 2); set(enc, qp, index: 3)
            enc.launchThreadgroups(MTLSize(width: chunks, height: m.numHeads, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            let ps = try hybridPipeline("mamba2_chunk_state_s\(m.stateSize / 8)")
            enc.setComputePipelineState(ps)
            bind(enc, conv, 0); bind(enc, stateIn, 1); bind(enc, stateOut, 2); bind(enc, y, 3)
            set(enc, qp, index: 4); bind(enc, BufferSlice(scratch), 5)
            enc.launchThreadgroups(MTLSize(width: m.headDim / 8, height: m.numHeads, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            return
        }
        let fast = mamba2FastScan(m)
        let ps = try hybridPipeline(fast.map { "mamba2_scan_fast_r\($0)" } ?? "mamba2_scan")
        enc.setComputePipelineState(ps)
        bind(enc, conv, 0); bind(enc, dt, 1); bind(enc, decay, 2); bind(enc, headParams, 3)
        bind(enc, stateIn, 4); bind(enc, stateOut, 5); bind(enc, y, 6)
        set(enc, qp, index: 7)
        bind(enc, stateMid ?? stateOut, 8)
        set(enc, UInt32(stateMid == nil ? UInt32.max : 0), index: 9)
        if fast != nil {
            let rows = Self.mamba2RowsPerGroup
            enc.launchThreadgroups(MTLSize(width: (m.headDim + rows - 1) / rows, height: m.numHeads, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32 * rows, height: 1, depth: 1))
        } else {
            grid(enc, ps, m.headDim, m.numHeads)
        }
    }

    /// Simdgroups (state rows) per threadgroup of mamba2_scan_fast (kMSRowsPerGroup).
    static let mamba2RowsPerGroup = 4
    /// Chunked scan: tokens per group and floats of a per-(group, head)
    /// decay block (kM2Chunk, kM2DecayBlock in recurrent/mamba2_chunked.metal).
    static let mamba2Chunk = 32, mamba2DecayBlock = 32 * 32 + 4 * 64 + 32

    /// Whether `mamba2Scan` runs the chunked kernels for `tokens` tokens
    /// (without a mid state).
    func usesChunkedMamba2(_ m: Mamba2Spec, tokens: Int) -> Bool {
        guard case .fast = mamba2Kernels, mamba2ChunkFrom > 0, tokens >= mamba2ChunkFrom else { return false }
        return m.stateSize % 8 == 0 && [1, 2, 4, 8, 16, 32].contains(m.stateSize / 8) && m.headDim % 8 == 0
    }

    /// Floats of chunked-scan scratch for `tokens` tokens: C B^T per (token
    /// group, B/C group), a partial group's padded C and B, then a decay
    /// block per (token group, head).
    static func mamba2ChunkScratchFloats(_ m: Mamba2Spec, tokens: Int) -> Int {
        let c = mamba2Chunk, chunks = max(1, (tokens + c - 1) / c)
        return chunks * m.groups * c * c + m.groups * 2 * c * m.stateSize + chunks * m.numHeads * mamba2DecayBlock
    }

    /// The fast scan's state entries per lane, or nil for the reference
    /// kernel (by `mamba2Kernels`; states of up to 256).
    func mamba2FastScan(_ m: Mamba2Spec) -> Int? {
        guard case .fast = mamba2Kernels else { return nil }
        return [1, 2, 4, 8].first { 32 * $0 >= m.stateSize }
    }

    static func mamba2Params(_ m: Mamba2Spec, tokens: Int) -> Mamba2Params {
        Mamba2Params(tokens: UInt32(tokens), heads: UInt32(m.numHeads), headDim: UInt32(m.headDim),
                     stateSize: UInt32(m.stateSize), groups: UInt32(m.groups), convDim: UInt32(m.convDim),
                     innerDim: UInt32(m.innerDim), dtMin: m.timeStepMin, dtMax: m.timeStepMax, eps: m.normEps,
                     normMode: m.outputNorm.rawValue)
    }

    /// Mamba2 over the rows of several sequences side by side (as
    /// `deltaNet`): the projections, gates, gated norm and output projection
    /// run over all `n` rows; the convolution and the scan per sequence with
    /// its own state (slot `from` read, `to` written).
    func mamba2(_ enc: MTLComputeCommandEncoder, w: Mamba2Weights, x: BufferSlice, out: BufferSlice, tokens n: Int,
                sequences: [DeltaNetSequence], scratch s: Mamba2Scratch, keep: RecurrentInputs? = nil) throws {
        let m = w.spec, at = keep?.row ?? 0
        let xbc = BufferSlice(keep?.x ?? s.xbc, offset: at * m.convDim * 4)
        let dt = BufferSlice(keep?.a ?? s.dt, offset: at * m.numHeads * 4)
        let decay = BufferSlice(keep?.b ?? s.decay, offset: at * m.numHeads * 4)
        try linear(enc, x: x, weight: w.z, out: BufferSlice(s.z), rows: n)
        try linear(enc, x: x, weight: w.xbc, out: xbc, rows: n)
        try linear(enc, x: x, weight: w.dt, out: BufferSlice(s.dtRaw), rows: n)
        if let ps = m.projScales {   // Falcon-H1: in_proj outputs times their section's multiplier
            try scale(enc, x: BufferSlice(s.z), by: ps[0], count: n * m.innerDim)
            try scaleColumns(enc, x: xbc, by: w.xbcScale!, cols: m.convDim, count: n * m.convDim)
            try scale(enc, x: BufferSlice(s.dtRaw), by: ps[4], count: n * m.numHeads)
        }
        let mp = Self.mamba2Params(m, tokens: n)
        let pg = try hybridPipeline("mamba2_gates")
        enc.setComputePipelineState(pg)
        bind(enc, BufferSlice(s.dtRaw), 0); bind(enc, w.headParams, 1)
        bind(enc, dt, 2); bind(enc, decay, 3); set(enc, mp, index: 4)
        grid(enc, pg, m.numHeads, n)
        for q in sequences { try mamba2States(enc, w: w, q, xbc: xbc, dt: dt, decay: decay, scratch: s) }
        let pn = try w.norm.map { try weightPipeline("mamba2_gated_norm", $0) } ?? hybridPipeline("mamba2_gated_norm_f32")
        enc.setComputePipelineState(pn)
        bind(enc, BufferSlice(s.y), 0); bind(enc, BufferSlice(s.z), 1)
        if let nw = w.norm { enc.setBuffer(nw.buffer, offset: nw.offset, index: 2) } else { bind(enc, BufferSlice(s.z), 2) }
        bind(enc, BufferSlice(s.normed), 3); set(enc, mp, index: 4)
        enc.launchThreadgroups(MTLSize(width: m.groups, height: n, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: normThreads, height: 1, depth: 1))
        try linear(enc, x: BufferSlice(s.normed), weight: w.out, out: out, rows: n)
    }

    /// One sequence's convolution and scan (its rows of `xbc`, `dt` and
    /// `decay` from `q.row`), from its states `from` to `to`.
    func mamba2States(_ enc: MTLComputeCommandEncoder, w: Mamba2Weights, _ q: DeltaNetSequence, xbc: BufferSlice,
                      dt: BufferSlice, decay: BufferSlice, scratch s: Mamba2Scratch) throws {
        let m = w.spec
        let xbc = xbc.advanced(byBytes: q.row * m.convDim * 4), conv = BufferSlice(s.conv, offset: q.row * m.convDim * 4)
        try causalConv(enc, x: xbc, weight: w.conv, out: conv,
                       stateIn: BufferSlice(q.state.conv[q.from]), stateOut: BufferSlice(q.state.conv[q.to]),
                       tokens: q.tokens, channels: m.convDim, kernel: m.convKernel, dilation: 1, bias: w.convBias)
        try mamba2Scan(enc, spec: m, params: Self.mamba2Params(m, tokens: q.tokens), tokens: q.tokens, conv: conv,
                       dt: dt.advanced(byBytes: q.row * m.numHeads * 4),
                       decay: decay.advanced(byBytes: q.row * m.numHeads * 4), headParams: w.headParams,
                       stateIn: BufferSlice(q.state.recurrent[q.from]), stateOut: BufferSlice(q.state.recurrent[q.to]),
                       // A speculative step's state after its first token (else never written).
                       stateMid: q.mid.map { BufferSlice(q.state.recurrent[$0]) },
                       y: BufferSlice(s.y, offset: q.row * m.innerDim * 4), chunkScratch: s.chunk)
    }
}
