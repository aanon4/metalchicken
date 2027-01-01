import Foundation
import Metal

// Blocks of the general step path (hyper-connections, Gated DeltaNet,
// attention with its options, n-gram embedding), encoded with the kernels
// in Kernels/ (attention/, recurrent/, hyper/, core/rows). Shapes and norms come from the architecture
// description; weight names follow transformers.

// MARK: - Kernel wrappers

extension Ops {

    struct NormRowsParams { var rows, dim, groups, inStride, outStride: UInt32; var eps, offset: Float }
    struct HyperParams { var tokens, hidden, streams: UInt32 }
    struct ConvParams { var tokens, channels, taps, dilation, stateRows: UInt32; var bias: UInt32 = 0 }
    struct DeltaParams { var tokens, kHeads, vHeads, kDim, vDim, convDim: UInt32 }
    struct MulSigmoidParams { var rows, cols, xStride, gStride: UInt32; var act: UInt32 = 0 }
    struct CompressParams { var firstGroup, groups, ratio, dim, ropeDim: UInt32; var eps, offset: Float }
    struct ScoreParams { var tokens, heads, dim, ratio, groups, startPos: UInt32; var scale: Float }
    struct SelectParams { var tokens, groups, budgetGroups, startPos, ratio: UInt32 }
    struct QSAParams {
        var tokens, heads, kvHeads, headDim, startPos, ratio, hasIndexer, groups: UInt32
        var scale: Float
        var window: UInt32 = 0
        var sinks: UInt32 = 0
    }
    struct QSASplitParams {
        var tokens, heads, kvHeads, headDim, startPos, ratio, hasIndexer, groups, maxBlocks: UInt32
        var scale: Float
        var window: UInt32 = 0
        var sinks: UInt32 = 0
        var headGroups: UInt32 = 1
    }
    struct RopeParams {
        var rows, heads, dim, inStride, inHeadStride, outStride, outHeadStride, interleaved: UInt32
        var attnFactor: Float
        var longFrom: UInt32 = .max
    }

    func hybridPipeline(_ name: String) throws -> MTLComputePipelineState { try pipeline(name) }

    /// `deltanet_recurrent_fast`: state columns per simdgroup and simdgroups per threadgroup
    /// (kDNColumns, kDNColumnGroups).
    static let deltaNetColumns = 2, deltaNetColumnGroups = 4
    /// Tokens per `deltanet_conv_norm` threadgroup, a simdgroup each (kDNConvTokens).
    static let deltaNetConvTokens = 8
    /// Largest key head dim the fast recurrence takes (32 lanes x 8 rows).
    static let deltaNetMaxKeyDim = 256
    /// Chunked recurrence: tokens per group and state columns per
    /// threadgroup (kDNChunk, kDNChunkCols in recurrent/deltanet_chunked.metal).
    static let deltaNetChunk = 32, deltaNetChunkCols = 16

    /// Whether `deltaNetRecurrence` runs the chunked kernels for these params.
    func usesChunkedDeltaNet(_ dp: DeltaParams) -> Bool {
        guard deltaNetKernels != .reference, deltaNetChunkFrom > 0, Int(dp.tokens) >= deltaNetChunkFrom else { return false }
        return dp.kDim % 8 == 0 && dp.kDim <= 128 && dp.vDim % UInt32(Self.deltaNetChunkCols) == 0
    }

    /// Floats of chunk scratch for `tokens` tokens (DNChunkLayout).
    static func deltaNetChunkScratchFloats(kDim: Int, vDim: Int, vHeads: Int, tokens: Int) -> Int {
        let c = deltaNetChunk
        let block = c * (3 * kDim + 2 * vDim) + c * c + 4 + 16 * c
        return max(1, (tokens + c - 1) / c) * vHeads * block
    }
    static func deltaNetChunkScratchFloats(spec d: GatedDeltaNetSpec, tokens: Int) -> Int {
        deltaNetChunkScratchFloats(kDim: d.keyHeadDim, vDim: d.valueHeadDim, vHeads: d.numValueHeads, tokens: tokens)
    }

    func grid(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ width: Int, _ height: Int = 1) {
        let w = min(p.threadExecutionWidth, max(width, 1))
        let h = max(1, min(p.maxTotalThreadsPerThreadgroup / w, height))
        enc.launchThreads(MTLSize(width: max(width, 1), height: max(height, 1), depth: 1),
                          threadsPerThreadgroup: MTLSize(width: w, height: h, depth: 1))
    }

    func simdgroups(_ enc: MTLComputeCommandEncoder, _ width: Int, _ height: Int) {
        enc.launchThreadgroups(MTLSize(width: width, height: height, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// RMSNorm of `dim`-wide rows times (offset + w); the weight may hold
    /// several dim-wide parts (row r uses part r % parts). With `gate`
    /// (values, row stride) the result is then multiplied by sigmoid(gate),
    /// or silu(gate) with `silu`, in the same dispatch (bit-identical to
    /// `mulSigmoid` after it).
    public func normRows(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, out: BufferSlice,
                         rows: Int, dim: Int, eps: Float, offset: Float,
                         inStride: Int? = nil, outStride: Int? = nil, gate: (BufferSlice, Int)? = nil,
                         silu: Bool = false) throws {
        precondition(w.elementCount % dim == 0, "norm weight is not a whole number of rows")
        let p = try weightPipeline(gate == nil ? "norm_rows" : "norm_rows_gate", w)
        enc.setComputePipelineState(p)
        bind(enc, x, 0); enc.setBuffer(w.buffer, offset: w.offset, index: 1); bind(enc, out, 2)
        set(enc, NormRowsParams(rows: UInt32(rows), dim: UInt32(dim), groups: UInt32(w.elementCount / dim),
                                inStride: UInt32(inStride ?? dim), outStride: UInt32(outStride ?? dim),
                                eps: eps, offset: offset), index: 3)
        if let (g, stride) = gate { bind(enc, g, 4); set(enc, UInt32(stride), index: 5); set(enc, UInt32(silu ? 1 : 0), index: 6) }
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: normThreads, height: 1, depth: 1))
    }

    public func scaleSiLU(_ enc: MTLComputeCommandEncoder, x: BufferSlice, scale: Float, count: Int) throws {
        let p = try hybridPipeline("scale_silu")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); set(enc, scale, index: 1); set(enc, UInt32(count), index: 2)
        grid(enc, p, count)
    }

    /// x[r, c] *= sigmoid(g[r, c]), or silu(g[r, c]) with `silu`.
    public func mulSigmoid(_ enc: MTLComputeCommandEncoder, x: BufferSlice, gate: BufferSlice, rows: Int, cols: Int,
                           xStride: Int? = nil, gateStride: Int? = nil, silu: Bool = false) throws {
        let p = try hybridPipeline("mul_sigmoid")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, gate, 1)
        set(enc, MulSigmoidParams(rows: UInt32(rows), cols: UInt32(cols), xStride: UInt32(xStride ?? cols),
                                  gStride: UInt32(gateStride ?? cols), act: silu ? 1 : 0), index: 2)
        grid(enc, p, cols, rows)
    }

    /// x += a + b.
    public func addSum(_ enc: MTLComputeCommandEncoder, x: BufferSlice, _ a: BufferSlice, _ b: BufferSlice, count: Int) throws {
        let p = try hybridPipeline("add_sum")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, a, 1); bind(enc, b, 2); set(enc, UInt32(count), index: 3)
        grid(enc, p, count)
    }

    func hyperParams(_ tokens: Int, _ hidden: Int, _ streams: Int) -> HyperParams {
        HyperParams(tokens: UInt32(tokens), hidden: UInt32(hidden), streams: UInt32(streams))
    }

    /// Copies x [tokens, hidden] into every stream of [tokens, streams * hidden].
    /// `narrow`: in BF16.
    public func hyperExpand(_ enc: MTLComputeCommandEncoder, x: BufferSlice, streams: BufferSlice, tokens: Int,
                            hidden: Int, count: Int, narrow: Bool = false) throws {
        let p = try hybridPipeline(narrow ? "hc_expand_bf16" : "hc_expand")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, streams, 1); set(enc, hyperParams(tokens, hidden, count), index: 2)
        grid(enc, p, count * hidden, tokens)
    }

    /// Rotates the first `dim` dims of each head (half-split) in place or
    /// into `out`, cos / sin times `attnFactor` (YaRN's attention factor).
    public func ropeHalf(_ enc: MTLComputeCommandEncoder, x: BufferSlice, out: BufferSlice? = nil, positions: BufferSlice,
                         invFreq: MTLBuffer, rows: Int, heads: Int, headStride: Int, dim: Int, rowStride: Int,
                         attnFactor: Float = 1, interleaved: Bool = false, longFrom: Int? = nil) throws {
        let p = try pipeline("rope")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, out ?? x, 1); bind(enc, positions, 2); enc.setBuffer(invFreq, offset: 0, index: 3)
        set(enc, RopeParams(rows: UInt32(rows), heads: UInt32(heads), dim: UInt32(dim), inStride: UInt32(rowStride),
                            inHeadStride: UInt32(headStride), outStride: UInt32(rowStride),
                            outHeadStride: UInt32(headStride), interleaved: interleaved ? 1 : 0,
                            attnFactor: attnFactor, longFrom: longFrom.map { UInt32($0) } ?? .max), index: 4)
        let tw = min(p.threadExecutionWidth, max(dim / 2, 1))
        enc.launchThreads(MTLSize(width: dim / 2, height: heads, depth: rows),
                          threadsPerThreadgroup: MTLSize(width: tw, height: 1, depth: 1))
    }

    struct HeadNormRopeParams {
        var rows, qHeads, kHeads, headDim, qInStride, kInStride, qNorm, kNorm: UInt32
        var eps, offset: Float
        var rope: RopeParams
    }

    /// Whether `attention` can prepare q and k heads with `head_norm_rope`
    /// (one sequence, fused decode kernels on): rope, per-head norms on
    /// both or neither (same weight type, one head wide), head dim <= 512.
    func canFuseHeadNormRope(_ w: AttentionWeights) -> Bool {
        let a = w.spec
        guard fusedDecode, a.rope != nil, !a.qkNormWhole, a.headDim <= 512 else { return false }
        switch (w.qNorm, w.kNorm) {
        case (nil, nil): return true
        case let (q?, k?): return q.dtype == k.dtype && q.elementCount == a.headDim && k.elementCount == a.headDim
        default: return false
        }
    }

    /// q and k heads of `rows` rows in one dispatch: per head, the RMS norm
    /// (if weights are given) then rope, bit-identical to `normRows` +
    /// `ropeHalf` on each. Sources are head units `qInStride` / headDim apart.
    func headNormRope(_ enc: MTLComputeCommandEncoder, q: BufferSlice, qOut: BufferSlice, qInStride: Int, qHeads: Int,
                      k: BufferSlice, kOut: BufferSlice, kHeads: Int, qNorm: GPUTensor?, kNorm: GPUTensor?, rows: Int,
                      headDim: Int, eps: Float, offset: Float, positions: BufferSlice, invFreq: MTLBuffer, ropeDim: Int,
                      attnFactor: Float, interleaved: Bool, longFrom: Int?) throws {
        let p = try qNorm.map { try weightPipeline("head_norm_rope", $0) } ?? pipeline("head_norm_rope_f32")
        enc.setComputePipelineState(p)
        bind(enc, q, 0); bind(enc, qOut, 1); bind(enc, k, 2); bind(enc, kOut, 3)
        if let qn = qNorm, let kn = kNorm {
            enc.setBuffer(qn.buffer, offset: qn.offset, index: 4); enc.setBuffer(kn.buffer, offset: kn.offset, index: 5)
        } else {
            bind(enc, q, 4); bind(enc, q, 5)   // unread
        }
        bind(enc, positions, 6); enc.setBuffer(invFreq, offset: 0, index: 7)
        let rope = RopeParams(rows: UInt32(rows), heads: 0, dim: UInt32(ropeDim), inStride: 0, inHeadStride: 0, outStride: 0,
                              outHeadStride: 0, interleaved: interleaved ? 1 : 0, attnFactor: attnFactor,
                              longFrom: longFrom.map { UInt32($0) } ?? .max)
        set(enc, HeadNormRopeParams(rows: UInt32(rows), qHeads: UInt32(qHeads), kHeads: UInt32(kHeads),
                                    headDim: UInt32(headDim), qInStride: UInt32(qInStride), kInStride: UInt32(headDim),
                                    qNorm: qNorm == nil ? 0 : 1, kNorm: kNorm == nil ? 0 : 1, eps: eps, offset: offset,
                                    rope: rope), index: 8)
        enc.launchThreadgroups(MTLSize(width: qHeads + kHeads, height: rows, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: normThreads, height: 1, depth: 1))
    }

    /// Causal depthwise conv + SiLU over `tokens` rows with `state` holding
    /// the previous (kernel - 1) * dilation inputs; writes the next state.
    public func causalConv(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, out: BufferSlice,
                           stateIn: BufferSlice, stateOut: BufferSlice, tokens: Int, channels: Int, kernel: Int,
                           dilation: Int, bias: BufferSlice? = nil) throws {
        let cp = ConvParams(tokens: UInt32(tokens), channels: UInt32(channels), taps: UInt32(kernel),
                            dilation: UInt32(dilation), stateRows: UInt32((kernel - 1) * dilation),
                            bias: bias == nil ? 0 : 1)
        let p = try weightPipeline("causal_conv_silu", w)
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, stateIn, 1); enc.setBuffer(w.buffer, offset: w.offset, index: 2); bind(enc, out, 3)
        set(enc, cp, index: 4); bind(enc, bias ?? x, 5)   // unread without a bias
        grid(enc, p, channels, tokens)
        try convHistory(enc, x: x, stateIn: stateIn, stateOut: stateOut, params: cp)
    }

    /// The convolution's next history: the last rows of [stateIn; x].
    func convHistory(_ enc: MTLComputeCommandEncoder, x: BufferSlice, stateIn: BufferSlice, stateOut: BufferSlice,
                     params cp: ConvParams, narrow: Bool = false) throws {
        let pu = try hybridPipeline(narrow ? "conv_state_update_half" : "conv_state_update")
        enc.setComputePipelineState(pu)
        bind(enc, x, 0); bind(enc, stateIn, 1); bind(enc, stateOut, 2); set(enc, cp, index: 3)
        grid(enc, pu, Int(cp.channels), Int(cp.stateRows))
    }
}

// MARK: - Hyper-connections

public struct HyperWeights: Sendable {
    public let norm: GPUTensor      // [streams * hidden]
    public let down: GPUTensor      // [rank, streams * hidden]
    public let up: GPUTensor        // [streams * hidden, rank]
    public let inject: GPUTensor?   // [streams, streams * hidden]
    /// The norm's largest magnitude (nil: not finite), which bounds a read's result.
    let largestNorm: Float?
    /// The projections in 8 bits (`numerics.hyperBits`).
    var codes: (down: HyperCodes, up: HyperCodes)?

    /// Float only: with 4 bits here Qwen4 broke (its kernels: Archive/Kernels/hyper), so no converter writes them.
    init(weights w: ModelWeights, prefix p: String, hidden: Int, streams: Int, rank: Int, inject: Bool,
         quantization: WeightQuantization? = nil) throws {
        let width = streams * hidden
        norm = try w.tensor("\(p).hc_norm.weight", shape: [width])
        down = try w.linear("\(p).input_mix_weight_down", out: rank, in: width, quantization: quantization)
        up = try w.linear("\(p).input_mix_weight_up", out: width, in: rank, quantization: quantization)
        guard down.int4 == nil, up.int4 == nil else { throw ConfigError.unsupported("int4 '\(p)': hyper-connections must be float") }
        self.inject = inject ? try w.tensor("\(p).block_inject_weight.weight", shape: [streams, width]) : nil
        largestNorm = norm.largestMagnitude()
        if let context = w.narrowsHyper { codes = try codes(context) }
    }

    init(norm: GPUTensor, down: GPUTensor, up: GPUTensor, inject: GPUTensor?) {
        precondition(down.int4 == nil && up.int4 == nil, "float hyper-connections")
        self.norm = norm; self.down = down; self.up = up; self.inject = inject
        largestNorm = norm.largestMagnitude()
    }

    /// The power of two that suits every normed stream, and so the read's result (a
    /// mean of them, each times less than 1); 0: no bound known.
    func rowPower(offset: Float, hidden: Int) -> Float {
        largestNorm.map { Ops.boundScale(weight: $0 + abs(offset), dim: hidden) } ?? 0
    }
}

/// Scratch for hyper-connection reads of up to `maxTokens` rows.
final class HyperScratch: @unchecked Sendable {
    let xn, up, down, inject: MTLBuffer
    let low: Ops.SplitRows?          // down as split rows (TensorHyper.swift)
    /// The down projection by stream, and what the norms leave for the second stage of
    /// decode-sized reads (`Ops.decodeHyperRead`).
    let downParts: MTLBuffer?, injectParts: MTLBuffer
    /// `buffers`: for what only one read uses; the rest is read by later work, or small.
    init(context: MetalContext, maxTokens t: Int, hidden: Int, streams: Int, rank: Int, from buffers: BufferSource? = nil) throws {
        let source = buffers ?? context
        let held = max(t, Ops.tensorLinearTile)              // hyper/hyper_int8's tiles read whole
        xn = try source.floatBuffer(count: held * streams * hidden)
        up = try source.floatBuffer(count: held * streams * max(hidden, rank))
        down = try context.floatBuffer(count: t * rank)
        inject = try context.floatBuffer(count: t * streams)
        downParts = rank % Ops.tensorLinearTile == 0 ? try context.floatBuffer(count: t * Ops.hyperDecodeStreams * rank) : nil
        injectParts = try context.floatBuffer(count: t * streams * 6)
        low = rank % Ops.tensorLinearTile == 0 ? try Ops.SplitRows(context, rows: t, inDim: rank) : nil
    }
}

extension Ops {
    /// Block input from the streams: mixed [tokens, hidden]; with injection
    /// weights, their logits go to `s.inject` [tokens, streams] from row
    /// `injectRow` (where the matching `hyperWrite` reads them: the runs of
    /// a batched step each keep their own rows until their writes).
    /// `write`: the last block's output, not yet in the streams: written first
    /// (`hyperWrite` with the logits at `injectRow`). `split`: the result as split
    /// rows too (or only), where `writesSplit`.
    func hyperRead(_ enc: MTLComputeCommandEncoder, w: HyperWeights, streams x: BufferSlice, mixed: BufferSlice,
                   tokens: Int, hidden: Int, count n: Int, norm: NormSpec, scratch s: HyperScratch,
                   injectRow: Int = 0, write y: BufferSlice? = nil, split: HyperSplit? = nil) throws {
        if takesTensorHyper(w, rows: tokens, hidden: hidden, streams: n) {
            try tensorHyperRead(enc, w: w, streams: x, mixed: mixed, rows: tokens, hidden: hidden, streams: n, norm: norm,
                                scratch: s, injectRow: injectRow, write: y, split: split)
            return
        }
        precondition(split == nil, "split rows from the float kernels")
        let injectOut = BufferSlice(s.inject, offset: injectRow * n * 4)
        if takesDecodeHyper(w, rows: tokens, hidden: hidden, streams: n) {
            return try decodeHyperRead(enc, w: w, streams: x, mixed: mixed, rows: tokens, hidden: hidden, streams: n, norm: norm,
                                       scratch: s, inject: injectOut, write: y)
        }
        if let y {
            try hyperWrite(enc, streams: x, y: y, tokens: tokens, hidden: hidden, count: n, scratch: s, injectRow: injectRow)
        }
        try normRows(enc, x: x, weight: w.norm, out: BufferSlice(s.xn), rows: tokens * n, dim: hidden, eps: norm.eps, offset: norm.weightOffset)
        if canFuseHyperRead(w, tokens: tokens) {
            // Bit-identical to the dispatches below.
            let rank = w.down.shape[0], width = w.down.shape[1], injectOuts = w.inject?.shape[0] ?? 0
            let rowsPer = 8   // kLinRows in include/linear.h
            let wi = w.inject ?? w.down
            enc.setComputePipelineState(try weightPipeline("hc_down_inject", w.down))
            bind(enc, BufferSlice(s.xn), 0)
            enc.setBuffer(w.down.buffer, offset: w.down.offset, index: 1)
            enc.setBuffer(wi.buffer, offset: wi.offset, index: 2)
            bind(enc, BufferSlice(s.down), 3); bind(enc, injectOut, 4)
            let downShift = bindScales(enc, w.down, index: 8)
            set(enc, LinearParams(rows: UInt32(tokens), inDim: UInt32(width), outDim: UInt32(rank), inStride: UInt32(width),
                                  outStride: UInt32(rank), wStride: UInt32(w.down.rowStride), groupShift: downShift), index: 5)
            set(enc, UInt32(injectOuts), index: 6); set(enc, 1 / Float(n), index: 7)
            enc.launchThreadgroups(MTLSize(width: rank + injectOuts, height: (tokens + rowsPer - 1) / rowsPer, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            let upRows = Ops.linearFastBlockRows(tokens)
            let pu = try weightPipeline("hc_up_mix_r\(upRows)", w.up)
            enc.setComputePipelineState(pu)
            bind(enc, BufferSlice(s.down), 0)
            enc.setBuffer(w.up.buffer, offset: w.up.offset, index: 1)
            bind(enc, BufferSlice(s.xn), 2); bind(enc, mixed, 3)
            let upShift = bindScales(enc, w.up, index: 6)
            set(enc, LinearParams(rows: UInt32(tokens), inDim: UInt32(rank), outDim: UInt32(width), inStride: UInt32(rank),
                                  outStride: UInt32(width), wStride: UInt32(w.up.rowStride), groupShift: upShift), index: 4)
            set(enc, hyperParams(tokens, hidden, n), index: 5)
            let simdgroups = 4, outs = simdgroups * 1   // kLinOutsPerGroup, x kHcUpOuts in hyper/hyper.metal
            enc.launchThreadgroups(MTLSize(width: (hidden + outs - 1) / outs, height: (tokens + upRows - 1) / upRows, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32 * simdgroups, height: 1, depth: 1))
            return
        }
        try linear(enc, x: BufferSlice(s.xn), weight: w.down, out: BufferSlice(s.down), rows: tokens)
        try scaleSiLU(enc, x: BufferSlice(s.down), scale: 1 / Float(n), count: tokens * w.down.shape[0])
        try linear(enc, x: BufferSlice(s.down), weight: w.up, out: BufferSlice(s.up), rows: tokens)
        let p = try hybridPipeline("hc_mix")
        enc.setComputePipelineState(p)
        bind(enc, BufferSlice(s.xn), 0); bind(enc, BufferSlice(s.up), 1); bind(enc, mixed, 2)
        set(enc, hyperParams(tokens, hidden, n), index: 3)
        grid(enc, p, hidden, tokens)
        if let inj = w.inject {
            try linear(enc, x: BufferSlice(s.xn), weight: inj, out: injectOut, rows: tokens)
        }
    }

    /// Whether `hyperRead` can run its fused decode kernels: exactly when the
    /// unfused path would run the down and inject projections on
    /// `linear_wide` and the up projection on `linear_fast`.
    func canFuseHyperRead(_ w: HyperWeights, tokens: Int) -> Bool {
        guard fusedDecode, linearKernel(w.down, rows: tokens) == .wide, linearKernel(w.up, rows: tokens) == .perRow else { return false }
        if let inj = w.inject {
            guard linearKernel(inj, rows: tokens) == .wide, inj.int4 == nil, inj.dtype == w.down.dtype,
                  inj.rowStride == w.down.rowStride else { return false }
        }
        return true
    }

    /// streams += y * 2 sigmoid(inject / streams), per stream.
    func hyperWrite(_ enc: MTLComputeCommandEncoder, streams x: BufferSlice, y: BufferSlice, tokens: Int, hidden: Int,
                    count n: Int, scratch s: HyperScratch, injectRow: Int = 0) throws {
        let p = try hybridPipeline("hc_write")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, y, 1); bind(enc, BufferSlice(s.inject, offset: injectRow * n * 4), 2)
        set(enc, hyperParams(tokens, hidden, n), index: 3)
        grid(enc, p, n * hidden, tokens)
    }
}

// MARK: - Gated DeltaNet

public struct DeltaNetWeights: Sendable {
    public let spec: GatedDeltaNetSpec
    public let qkv, z, b, a: GPUTensor
    public let conv: GPUTensor          // [convDim, 1, kernel]
    public let aLog, dtBias: GPUTensor  // [vHeads]
    public let norm: GPUTensor          // [vDim per head]
    public let out: GPUTensor           // [hidden, valueDim]
    /// Everything that reads the block's input.
    var inputLinears: [GPUTensor?] { [qkv, z, b, a] }

    /// qkv, z and out may be int4 (`quantize_int4.py --linears`); b and a stay float.
    init(weights w: ModelWeights, prefix p: String, spec d: GatedDeltaNetSpec, hidden: Int,
         quantization: WeightQuantization? = nil) throws {
        spec = d
        qkv = try w.linear("\(p).in_proj_qkv", out: d.convDim, in: hidden, quantization: quantization)
        z = try w.linear("\(p).in_proj_z", out: d.valueDim, in: hidden, quantization: quantization)
        b = try w.tensor("\(p).in_proj_b.weight", shape: [d.numValueHeads, hidden])
        a = try w.tensor("\(p).in_proj_a.weight", shape: [d.numValueHeads, hidden])
        conv = try w.tensor("\(p).conv1d.weight", shape: [d.convDim, 1, d.convKernel])
        let aLog = try w.tensor("\(p).A_log", shape: [d.numValueHeads])
        let dtBias = try w.tensor("\(p).dt_bias", shape: [d.numValueHeads])
        if aLog.dtype == dtBias.dtype {
            self.aLog = aLog; self.dtBias = dtBias
        } else {
            // The gate kernels take one type for both (Qwen3.5 stores A_log F32, dt_bias BF16).
            self.aLog = try w.floatCopy("\(p).A_log", shape: [d.numValueHeads])
            self.dtBias = try w.floatCopy("\(p).dt_bias", shape: [d.numValueHeads])
        }
        norm = try w.tensor("\(p).norm.weight", shape: [d.valueHeadDim])
        out = try w.linear("\(p).out_proj", out: hidden, in: d.valueDim, quantization: quantization)
    }

    init(spec: GatedDeltaNetSpec, qkv: GPUTensor, z: GPUTensor, b: GPUTensor, a: GPUTensor, conv: GPUTensor,
         aLog: GPUTensor, dtBias: GPUTensor, norm: GPUTensor, out: GPUTensor) {
        self.spec = spec; self.qkv = qkv; self.z = z; self.b = b; self.a = a; self.conv = conv
        self.aLog = aLog; self.dtBias = dtBias; self.norm = norm; self.out = out
    }
}

final class DeltaNetScratch: @unchecked Sendable {
    let qkv, conv, z, a, b, beta, decay, qn, kn, core, normed: MTLBuffer
    let chunk: MTLBuffer   // deltanet_chunk_prep tiles
    init(context c: MetalContext, spec d: GatedDeltaNetSpec, maxTokens t: Int, from buffers: BufferSource? = nil) throws {
        let source = buffers ?? c
        qkv = try source.floatBuffer(count: t * d.convDim)
        conv = try source.floatBuffer(count: t * d.convDim)
        z = try source.floatBuffer(count: t * d.valueDim)
        a = try source.floatBuffer(count: t * d.numValueHeads)
        b = try source.floatBuffer(count: t * d.numValueHeads)
        beta = try source.floatBuffer(count: t * d.numValueHeads)
        decay = try source.floatBuffer(count: t * d.numValueHeads)
        qn = try source.floatBuffer(count: t * d.keyDim)
        kn = try source.floatBuffer(count: t * d.keyDim)
        core = try source.floatBuffer(count: t * d.valueDim)
        normed = try source.floatBuffer(count: t * d.valueDim)
        chunk = try source.floatBuffer(count: max(Ops.deltaNetChunkScratchFloats(spec: d, tokens: t),
                                                  Ops.deltaNetTensorBytes(Ops.deltaParams(d, tokens: t), halves: c.tuning.numerics.tensorHalves).total / 4))
    }
}

/// Per-sequence recurrent state of one DeltaNet or Mamba2 layer: the recurrent state and the
/// convolution history, one copy per state slot (a step reads slot k and
/// writes slot k + 1, so steps queued past a stop can be dropped).
final class DeltaNetState: @unchecked Sendable {
    let recurrent: [MTLBuffer]   // [vHeads, vDim, kDim]: S[h] ([kDim, vDim]) column by column
    let conv: [MTLBuffer]        // [kernel - 1, convDim]
    convenience init(context c: MetalContext, spec d: GatedDeltaNetSpec, slots: Int) throws {
        try self.init(context: c, recurrentFloats: d.numValueHeads * d.keyHeadDim * d.valueHeadDim,
                      convFloats: (d.convKernel - 1) * d.convDim, slots: slots)
    }
    /// Mamba2: [heads, headDim, stateSize] and the conv history of x B C.
    convenience init(context c: MetalContext, spec m: Mamba2Spec, slots: Int) throws {
        try self.init(context: c, recurrentFloats: m.numHeads * m.headDim * m.stateSize,
                      convFloats: (m.convKernel - 1) * m.convDim, slots: slots)
    }
    init(context c: MetalContext, recurrentFloats: Int, convFloats: Int, slots: Int) throws {
        recurrent = try (0..<slots).map { _ in try c.floatBuffer(count: recurrentFloats) }
        conv = try (0..<slots).map { _ in try c.floatBuffer(count: convFloats) }
    }
    func clear(slot: Int) {
        memset(recurrent[slot].contents(), 0, recurrent[slot].length)
        memset(conv[slot].contents(), 0, conv[slot].length)
    }
}

extension Ops {
    /// Gated DeltaNet on x [tokens, hidden] -> out [tokens, hidden], reading
    /// state slot `from` and writing slot `to`.
    func deltaNet(_ enc: MTLComputeCommandEncoder, w: DeltaNetWeights, x: BufferSlice, out: BufferSlice, tokens n: Int,
                  state: DeltaNetState, from: Int, to: Int, eps: Float, scratch s: DeltaNetScratch,
                  mid: Int? = nil) throws {
        try deltaNet(enc, w: w, x: x, out: out, tokens: n,
                     sequences: [DeltaNetSequence(row: 0, tokens: n, state: state, from: from, to: to, mid: mid)],
                     eps: eps, scratch: s)
    }

    /// One sequence's rows of a batched DeltaNet step.
    struct DeltaNetSequence {
        let row, tokens: Int
        let state: DeltaNetState
        let from, to: Int
        /// Slots for the states after its first and second tokens (nil: not kept).
        let mid: Int?
        var mid2: Int? = nil
    }

    /// Where a block's recurrence inputs of a step stay when its states may
    /// have to be redone for fewer tokens (`Batch.redo`): the convolution's
    /// inputs and two values per head (beta and decay; Mamba2: dt and decay),
    /// from row `row`.
    struct RecurrentInputs {
        let x, a, b: MTLBuffer
        var row = 0
    }

    /// DeltaNet over the rows of several sequences side by side: the
    /// projections, gates, output norm and output projection run over all
    /// `n` rows; the convolution, q/k norms and recurrence per sequence
    /// with its own state.
    func deltaNet(_ enc: MTLComputeCommandEncoder, w: DeltaNetWeights, x: BufferSlice, out: BufferSlice, tokens n: Int,
                  sequences: [DeltaNetSequence], eps: Float, scratch s: DeltaNetScratch, keep: RecurrentInputs? = nil,
                  input: InputRows? = nil) throws {
        let d = w.spec
        let qkvRows = BufferSlice(keep?.x ?? s.qkv, offset: (keep?.row ?? 0) * d.convDim * 4)
        let betaRows = BufferSlice(keep?.a ?? s.beta, offset: (keep?.row ?? 0) * d.numValueHeads * 4)
        let decayRows = BufferSlice(keep?.b ?? s.decay, offset: (keep?.row ?? 0) * d.numValueHeads * 4)
        let dp = deltaParams(d, tokens: n)
        let split = try inputSplit(enc, input, x: x, rows: n, for: w.inputLinears)
        let power = input?.power ?? 0
        if keep == nil, try narrowDeltaNet(enc, w: w, x: x, split: split, out: out, rows: n, sequences: sequences, eps: eps, scratch: s) { return }
        var ready: DecodeRows?
        let qkv: LaunchStep = { try self.linear(enc, x: x, weight: w.qkv, out: qkvRows, rows: n, split: split, power: power, ready: ready) }
        let z: LaunchStep = { try self.linear(enc, x: x, weight: w.z, out: BufferSlice(s.z), rows: n, split: split, power: power, ready: ready) }
        // The fused kernels below are bit-identical to the dispatches they replace.
        let fusedGates = canFuseDeltaNetGates(w, tokens: n)
        func gates() throws {
            if fusedGates {
                func suffix(_ t: GPUTensor) -> String { t.dtype == .bf16 ? "bf16" : "f32" }
                let pg = try pipeline("deltanet_ba_gates_\(suffix(w.b))_\(suffix(w.aLog))")
                enc.setComputePipelineState(pg)
                bind(enc, x, 0)
                for (i, t) in [w.b, w.a, w.aLog, w.dtBias].enumerated() { enc.setBuffer(t.buffer, offset: t.offset, index: 1 + i) }
                bind(enc, betaRows, 5); bind(enc, decayRows, 6)
                let inDim = w.b.shape[1]
                set(enc, LinearParams(rows: UInt32(n), inDim: UInt32(inDim), outDim: UInt32(d.numValueHeads),
                                      inStride: UInt32(inDim), outStride: UInt32(d.numValueHeads),
                                      wStride: UInt32(w.b.rowStride)), index: 7)
                let rowsPer = 8   // kLinRows in include/linear.h
                enc.launchThreadgroups(MTLSize(width: d.numValueHeads, height: (n + rowsPer - 1) / rowsPer, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            } else {
                try deltaNetGates(enc, w: w, x: x, split: split, rows: n, beta: betaRows, decay: decayRows, scratch: s)
            }
        }
        func fusedConv(_ q: DeltaNetSequence) -> Bool { fusedDecode && q.tokens < matmulMinRows }
        func convolve(_ q: DeltaNetSequence) throws { try deltaNetConvolve(enc, w: w, q, qkv: qkvRows, scratch: s) }
        func recur(_ q: DeltaNetSequence) throws { try deltaNetRecur(enc, w: w, q, beta: betaRows, decay: decayRows, scratch: s) }
        // Decode: every part is one launch, on buffers of its own (chunked
        // recurrences are two, and share their scratch). z and the gates need
        // only x. z runs beside qkv (M5 Max, Qwen4, us per layer at 1 / 8 tokens
        // 81 / 91; beside the convolutions 83 / 94, beside the recurrence 82 / 95).
        func chunked(_ q: DeltaNetSequence) -> Bool {
            var qp = dp
            qp.tokens = UInt32(q.tokens)
            return usesChunkedDeltaNet(qp)
        }
        if fusedGates && sequences.allSatisfy({ fusedConv($0) && !chunked($0) }) {
            ready = try decodeRows(enc, x: x, rows: n, for: [w.qkv, w.z], power: power)
            try enc.launchLanes([qkv], [z])
            try enc.launchLanes([[gates, {}]] + sequences.map { q in [{ try convolve(q) }, { try recur(q) }] })
        } else {
            try qkv()
            try z()
            try gates()
            for q in sequences {
                if try tensorDeltaNet(enc, w: w, q, qkv: qkvRows, beta: betaRows, decay: decayRows, scratch: s) { continue }
                try convolve(q)
                try recur(q)
            }
        }
        if try tensorGate(enc, w: w, eps: eps, scratch: s, out: out, rows: n) { return }
        if fusedDecode {
            try normRows(enc, x: BufferSlice(s.core), weight: w.norm, out: BufferSlice(s.normed),
                         rows: n * d.numValueHeads, dim: d.valueHeadDim, eps: eps, offset: 0,
                         gate: (BufferSlice(s.z), d.valueHeadDim), silu: d.outputGate == .silu)
        } else {
            try normRows(enc, x: BufferSlice(s.core), weight: w.norm, out: BufferSlice(s.normed),
                         rows: n * d.numValueHeads, dim: d.valueHeadDim, eps: eps, offset: 0)
            try mulSigmoid(enc, x: BufferSlice(s.normed), gate: BufferSlice(s.z), rows: n, cols: d.valueDim,
                           silu: d.outputGate == .silu)
        }
        try linear(enc, x: BufferSlice(s.normed), weight: w.out, out: out, rows: n)
    }

    /// beta and decay of every row, from the b and a projections.
    func deltaNetGates(_ enc: MTLComputeCommandEncoder, w: DeltaNetWeights, x: BufferSlice, split: SplitRows?, rows n: Int,
                       beta: BufferSlice, decay: BufferSlice, scratch s: DeltaNetScratch) throws {
        try linear(enc, x: x, weight: w.b, out: BufferSlice(s.b), rows: n, split: split)
        try linear(enc, x: x, weight: w.a, out: BufferSlice(s.a), rows: n, split: split)
        let pg = try weightPipeline("deltanet_gates", w.aLog)
        enc.setComputePipelineState(pg)
        bind(enc, BufferSlice(s.a), 0); bind(enc, BufferSlice(s.b), 1)
        enc.setBuffer(w.aLog.buffer, offset: w.aLog.offset, index: 2)
        enc.setBuffer(w.dtBias.buffer, offset: w.dtBias.offset, index: 3)
        bind(enc, beta, 4); bind(enc, decay, 5); set(enc, deltaParams(w.spec, tokens: n), index: 6)
        grid(enc, pg, w.spec.numValueHeads, n)
    }

    /// One sequence's convolution and q / k norms: rows of `qkv` (its rows
    /// from `q.row`) and history `from` -> the scratch's rows, history `to`.
    func deltaNetConvolve(_ enc: MTLComputeCommandEncoder, w: DeltaNetWeights, _ q: DeltaNetSequence, qkv: BufferSlice,
                          scratch s: DeltaNetScratch) throws {
        let d = w.spec, qp = deltaParams(d, tokens: q.tokens)
        let state = q.state, from = q.from, to = q.to
        let qkv = qkv.advanced(byBytes: q.row * d.convDim * 4), conv = BufferSlice(s.conv, offset: q.row * d.convDim * 4)
        let qn = BufferSlice(s.qn, offset: q.row * d.keyDim * 4), kn = BufferSlice(s.kn, offset: q.row * d.keyDim * 4)
        if fusedDecode && q.tokens < matmulMinRows {
            let cp = ConvParams(tokens: UInt32(q.tokens), channels: UInt32(d.convDim), taps: UInt32(d.convKernel),
                                dilation: 1, stateRows: UInt32(d.convKernel - 1))
            let pc = try weightPipeline("deltanet_conv_norm", w.conv)
            enc.setComputePipelineState(pc)
            bind(enc, qkv, 0); bind(enc, BufferSlice(state.conv[from]), 1)
            enc.setBuffer(w.conv.buffer, offset: w.conv.offset, index: 2)
            bind(enc, conv, 3); bind(enc, BufferSlice(state.conv[to]), 4)
            bind(enc, qn, 5); bind(enc, kn, 6)
            set(enc, cp, index: 7); set(enc, qp, index: 8)
            let per = Self.deltaNetConvTokens
            enc.launchThreadgroups(MTLSize(width: (d.convDim + d.keyHeadDim - 1) / d.keyHeadDim, height: (q.tokens + per - 1) / per, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32 * min(q.tokens, per), height: 1, depth: 1))
        } else {
            try causalConv(enc, x: qkv, weight: w.conv, out: conv,
                           stateIn: BufferSlice(state.conv[from]), stateOut: BufferSlice(state.conv[to]),
                           tokens: q.tokens, channels: d.convDim, kernel: d.convKernel, dilation: 1)
            let pn = try hybridPipeline("deltanet_qk_norm")
            enc.setComputePipelineState(pn)
            bind(enc, conv, 0); bind(enc, qn, 1); bind(enc, kn, 2)
            set(enc, qp, index: 3)
            simdgroups(enc, d.numKeyHeads, q.tokens)
        }
    }

    /// One sequence's recurrence after `deltaNetConvolve`.
    func deltaNetRecur(_ enc: MTLComputeCommandEncoder, w: DeltaNetWeights, _ q: DeltaNetSequence, beta: BufferSlice,
                       decay: BufferSlice, scratch s: DeltaNetScratch) throws {
        let state = q.state
        try deltaNetRecurrence(enc, qn: s.qn, kn: s.kn, conv: s.conv, beta: beta, decay: decay,
                               stateIn: state.recurrent[q.from], stateOut: state.recurrent[q.to], core: s.core,
                               params: deltaParams(w.spec, tokens: q.tokens), chunkScratch: s.chunk,
                               stateMid: q.mid.map { state.recurrent[$0] }, stateMid2: q.mid2.map { state.recurrent[$0] },
                               row: q.row)
    }

    func deltaParams(_ d: GatedDeltaNetSpec, tokens: Int) -> DeltaParams { Self.deltaParams(d, tokens: tokens) }
    static func deltaParams(_ d: GatedDeltaNetSpec, tokens: Int) -> DeltaParams {
        DeltaParams(tokens: UInt32(tokens), kHeads: UInt32(d.numKeyHeads), vHeads: UInt32(d.numValueHeads),
                    kDim: UInt32(d.keyHeadDim), vDim: UInt32(d.valueHeadDim), convDim: UInt32(d.convDim))
    }

    /// Whether `deltaNet` can compute beta and decay with the b and a
    /// projections in one dispatch: exactly when the unfused path would run
    /// both on `linear_wide`.
    func canFuseDeltaNetGates(_ w: DeltaNetWeights, tokens: Int) -> Bool {
        return fusedDecode && linearKernel(w.b, rows: tokens) == .wide && linearKernel(w.a, rows: tokens) == .wide
            && w.a.dtype == w.b.dtype && w.a.rowStride == w.b.rowStride && w.a.shape == w.b.shape
    }

    /// The gated delta rule over `params.tokens` tokens (normalised q, k
    /// [tokens, kHeads, kDim]; v inside the conv output; beta, decay
    /// [tokens, vHeads]) from `stateIn` to `stateOut` ([vHeads, vDim, kDim]),
    /// writing `core` [tokens, vHeads, vDim]. Fast or reference kernel by
    /// `deltaNetKernels`. The token buffers are read and written from token
    /// `row` (one sequence of a batched step).
    func deltaNetRecurrence(_ enc: MTLComputeCommandEncoder, qn qnBuf: MTLBuffer, kn knBuf: MTLBuffer,
                            conv convBuf: MTLBuffer, beta betaRows: BufferSlice, decay decayRows: BufferSlice,
                            stateIn: MTLBuffer, stateOut: MTLBuffer, core coreBuf: MTLBuffer, params dp: DeltaParams,
                            chunkScratch: MTLBuffer? = nil, stateMid: MTLBuffer? = nil, stateMid2: MTLBuffer? = nil,
                            row: Int = 0) throws {
        let keyWidth = Int(dp.kHeads * dp.kDim), valueWidth = Int(dp.vHeads * dp.vDim)
        func at(_ b: MTLBuffer, _ width: Int) -> BufferSlice { BufferSlice(b, offset: row * width * 4) }
        let qn = at(qnBuf, keyWidth), kn = at(knBuf, keyWidth), conv = at(convBuf, Int(dp.convDim))
        let gate = row * Int(dp.vHeads) * 4
        let beta = betaRows.advanced(byBytes: gate), decay = decayRows.advanced(byBytes: gate), core = at(coreBuf, valueWidth)
        if stateMid == nil && stateMid2 == nil, let scratch = chunkScratch, usesChunkedDeltaNet(dp),
           scratch.length >= 4 * Self.deltaNetChunkScratchFloats(kDim: Int(dp.kDim), vDim: Int(dp.vDim),
                                                                  vHeads: Int(dp.vHeads), tokens: Int(dp.tokens)) {
            if usesTensorDeltaNet(dp) {
                return try deltaNetTensor(enc, .convolved(q: qn, k: kn, v: conv), beta: beta, decay: decay,
                                          stateIn: stateIn, stateOut: stateOut, core: core, params: dp, scratch: scratch)
            }
            let groups = (Int(dp.tokens) + Self.deltaNetChunk - 1) / Self.deltaNetChunk
            let pp = try hybridPipeline("deltanet_chunk_prep")
            enc.setComputePipelineState(pp)
            for (i, b) in [qn, kn, conv, beta, decay, BufferSlice(scratch)].enumerated() { bind(enc, b, i) }
            set(enc, dp, index: 6)
            enc.launchThreadgroups(MTLSize(width: groups, height: Int(dp.vHeads), depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            let ps = try hybridPipeline("deltanet_chunk_state")
            enc.setComputePipelineState(ps)
            for (i, b) in [BufferSlice(scratch), BufferSlice(stateIn), BufferSlice(stateOut), core].enumerated() {
                bind(enc, b, i)
            }
            set(enc, dp, index: 4)
            bind(enc, qn, 5)
            bind(enc, kn, 6)
            enc.launchThreadgroups(MTLSize(width: Int(dp.vDim) / Self.deltaNetChunkCols, height: Int(dp.vHeads), depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            return
        }
        let fastRecurrent: Bool = switch deltaNetKernels {
        case .reference: false
        case .fast, .tensor: Int(dp.kDim) <= Self.deltaNetMaxKeyDim && Int(dp.vDim) % Self.deltaNetColumns == 0
        }
        // Rows per lane: the smallest instantiated power of two with 32 R >= kDim.
        let rows = [1, 2, 4, 8].first { 32 * $0 >= Int(dp.kDim) } ?? 8
        let whole = 32 * rows == Int(dp.kDim) ? "_whole" : ""
        let pr = try hybridPipeline(fastRecurrent ? "deltanet_recurrent_fast_r\(rows)\(whole)" : "deltanet_recurrent")
        enc.setComputePipelineState(pr)
        for (i, b) in [qn, kn, conv, beta, decay, BufferSlice(stateIn), BufferSlice(stateOut), core].enumerated() {
            bind(enc, b, i)
        }
        set(enc, dp, index: 8)
        // The states after tokens 0 and 1 also go to stateMid and stateMid2 (if given).
        bind(enc, BufferSlice(stateMid ?? stateOut), 9)
        set(enc, SIMD2<UInt32>(stateMid == nil ? .max : 0, stateMid2 == nil ? .max : 1), index: 10)
        bind(enc, BufferSlice(stateMid2 ?? stateOut), 11)
        if fastRecurrent {
            let groups = Self.deltaNetColumnGroups, cols = Self.deltaNetColumns * groups
            enc.launchThreadgroups(MTLSize(width: (Int(dp.vDim) + cols - 1) / cols, height: Int(dp.vHeads), depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32 * groups, height: 1, depth: 1))
        } else {
            grid(enc, pr, Int(dp.vDim), Int(dp.vHeads))
        }
    }
}

// MARK: - Indexed attention

public struct AttentionWeights: Sendable {
    public let spec: AttentionSpec
    public let q, k, v, o: GPUTensor
    /// Per-head q / k norms (`spec.qkNorm`).
    public let qNorm, kNorm: GPUTensor?
    /// `spec.gateProjection`: the output gate's own projection.
    public let gate: GPUTensor?
    /// Biases (`spec.qkvBias`, `spec.outputBias`).
    public let qBias, kBias, vBias, oBias: GPUTensor?
    /// Indexer: query rows and key row of index_qk_proj, and their norms.
    public let indexQ, indexK, indexQNorm, indexKNorm: GPUTensor?
    /// `spec.sinks`: one softmax logit per head (`<p>.sinks`), as F32.
    public let sinks: BufferSlice?
    /// The q norm's largest magnitude (nil: none, or not finite), which bounds the queries.
    let largestQNorm: Float?
    /// The same of the indexer's query and key norms.
    let largestIndexNorms: (q: Float, k: Float)?
    /// Everything that reads the block's input.
    var inputLinears: [GPUTensor?] { [q, k, v, gate, indexQ, indexK] }

    /// Projections may be int4 under an int4 `quantization` (`ModelWeights.linear`).
    /// `normOffset`: the model's norm weight offset (weightless q / k norms
    /// get weights 1 - offset).
    init(weights w: ModelWeights, prefix p: String, spec a: AttentionSpec, hidden: Int,
         quantization: WeightQuantization? = nil, fusedQKV: String? = nil, normOffset: Float = 0) throws {
        spec = a
        let hd = a.headDim
        let qRows = a.numHeads * hd * (a.gateInQ ? 2 : 1), kvRows = a.numKVHeads * hd
        if let f = fusedQKV {
            guard !a.qkvBias else { throw ConfigError.unsupported("fused q / k / v with biases") }
            let all = try w.linear("\(p).\(f)", out: qRows + 2 * kvRows, in: hidden, quantization: quantization)
            q = all.rows(0..<qRows)
            k = all.rows(qRows..<(qRows + kvRows))
            v = all.rows((qRows + kvRows)..<(qRows + 2 * kvRows))
        } else {
            q = try w.linear("\(p).q_proj", out: qRows, in: hidden, quantization: quantization)
            k = try w.linear("\(p).k_proj", out: kvRows, in: hidden, quantization: quantization)
            v = try w.linear("\(p).v_proj", out: kvRows, in: hidden, quantization: quantization)
        }
        o = try w.linear("\(p).o_proj", out: hidden, in: a.numHeads * hd, quantization: quantization)
        let qnDim = a.qkNormWhole ? a.numHeads * hd : hd, knDim = a.qkNormWhole ? kvRows : hd
        if !a.qkNorm {
            qNorm = nil; kNorm = nil
        } else if a.qkNormWeight {
            qNorm = try w.tensor("\(p).q_norm.weight", shape: [qnDim])
            kNorm = try w.tensor("\(p).k_norm.weight", shape: [knDim])
        } else {
            qNorm = try w.constant("\(p).q_norm (none)", value: 1 - normOffset, count: qnDim)
            kNorm = try w.constant("\(p).k_norm (none)", value: 1 - normOffset, count: knDim)
        }
        largestQNorm = qNorm?.largestMagnitude()
        gate = a.outputGate && a.gateProjection
            ? try w.linear("\(p).gate_proj", out: a.numHeads * hd, in: hidden, quantization: quantization) : nil
        qBias = a.qkvBias ? try w.tensor("\(p).q_proj.bias", shape: [qRows]) : nil
        kBias = a.qkvBias ? try w.tensor("\(p).k_proj.bias", shape: [kvRows]) : nil
        vBias = a.qkvBias ? try w.tensor("\(p).v_proj.bias", shape: [kvRows]) : nil
        oBias = a.outputBias ? try w.tensor("\(p).o_proj.bias", shape: [hidden]) : nil
        if a.sinks {
            let v = try w.store.floats("\(p).sinks")
            guard v.count == a.numHeads else {
                throw EngineError.shapeMismatch("\(p).sinks", expected: [a.numHeads], actual: [v.count])
            }
            guard let b = w.device.makeBuffer(bytes: v, length: v.count * 4, options: .storageModeShared) else {
                throw EngineError.bufferCreationFailed("\(p).sinks")
            }
            sinks = BufferSlice(b)
        } else {
            sinks = nil
        }
        if let ix = a.indexer {
            let qk = try w.tensor("\(p).indexer.index_qk_proj.weight", shape: [(ix.numHeads + 1) * ix.headDim, hidden])
            indexQ = qk.rows(0..<(ix.numHeads * ix.headDim))
            indexK = qk.rows((ix.numHeads * ix.headDim)..<((ix.numHeads + 1) * ix.headDim))
            indexQNorm = try w.tensor("\(p).indexer.q_layernorm.weight", shape: [ix.headDim])
            indexKNorm = try w.tensor("\(p).indexer.k_layernorm.weight", shape: [ix.headDim])
        } else {
            indexQ = nil; indexK = nil; indexQNorm = nil; indexKNorm = nil
        }
        largestIndexNorms = Self.largest(indexQNorm, indexKNorm)
    }
    private static func largest(_ q: GPUTensor?, _ k: GPUTensor?) -> (q: Float, k: Float)? {
        guard let q = q?.largestMagnitude(), let k = k?.largestMagnitude() else { return nil }
        return (q, k)
    }

    /// Of tensors made elsewhere (tests), without biases and sinks.
    init(spec: AttentionSpec, q: GPUTensor, k: GPUTensor, v: GPUTensor, o: GPUTensor, qNorm: GPUTensor?, kNorm: GPUTensor?,
         gate: GPUTensor? = nil, index: (q: GPUTensor, k: GPUTensor, qNorm: GPUTensor, kNorm: GPUTensor)? = nil) {
        (self.spec, self.q, self.k, self.v, self.o, self.qNorm, self.kNorm, self.gate) = (spec, q, k, v, o, qNorm, kNorm, gate)
        (indexQ, indexK, indexQNorm, indexKNorm) = (index?.q, index?.k, index?.qNorm, index?.kNorm)
        (qBias, kBias, vBias, oBias, sinks) = (nil, nil, nil, nil, nil)
        largestQNorm = qNorm?.largestMagnitude()
        largestIndexNorms = Self.largest(indexQNorm, indexKNorm)
    }
}

/// Positional caches of one attention layer: keys (normed, roped), values,
/// raw indexer keys and compressed indexer keys. Rows past the sequence are
/// rewritten when those positions are fed again, so no slots are needed.
final class AttentionCache: @unchecked Sendable {
    /// [paddedPositions(maxPositions), kvHeads * headDim]: whole key blocks,
    /// so the prefill matrix kernel may read 8-key tiles past the last
    /// position.
    private(set) var keys, values: MTLBuffer
    private(set) var rawIndexKeys, indexKeys: MTLBuffer?   // [maxPositions, d], [maxPositions / compressRatio, d]
    /// (key, value) scales of codes [paddedPositions(maxPositions), kvHeads].
    private(set) var scales: MTLBuffer?
    /// Bytes per position of keys / values, of their scales, of raw index keys, and
    /// positions per compressed index key (0: no indexer).
    let keyRowBytes, scaleRowBytes, indexRowBytes, compressRatio: Int
    /// How keys and values are held (`Ops.cacheFormat`).
    enum Format {
        /// float32.
        case floats
        /// A position's values rounded to halves, then what that left, in the bytes
        /// of its floats: prompt chunks read only the first half.
        case split
        /// int8, with a scale per head (`scales`; include/attend_codes.h).
        case codes
    }
    let format: Format
    static func paddedPositions(_ n: Int) -> Int {
        let k = AttentionScratch.splitKeys
        return (n + k - 1) / k * k
    }
    init(context c: MetalContext, spec a: AttentionSpec, maxPositions: Int, format: Format = .floats) throws {
        self.format = format
        keyRowBytes = a.numKVHeads * a.headDim * (format == .codes ? 1 : 4)
        scaleRowBytes = format == .codes ? a.numKVHeads * 8 : 0
        indexRowBytes = (a.indexer?.headDim ?? 0) * 4
        compressRatio = a.indexer?.compressRatio ?? 0
        let rows = Self.paddedPositions(maxPositions)
        keys = try c.cacheBuffer(rows * keyRowBytes)
        values = try c.cacheBuffer(rows * keyRowBytes)
        scales = format == .codes ? try c.cacheBuffer(rows * scaleRowBytes) : nil
        rawIndexKeys = a.indexer == nil ? nil : try c.cacheBuffer(maxPositions * indexRowBytes)
        indexKeys = a.indexer == nil ? nil : try c.cacheBuffer(indexGroups(maxPositions) * indexRowBytes)
    }

    private func indexGroups(_ positions: Int) -> Int { compressRatio == 0 ? 0 : max(positions / compressRatio, 1) }

    /// Bytes of a cache for `positions`.
    func byteCount(_ positions: Int) -> Int {
        Self.paddedPositions(positions) * (2 * keyRowBytes + scaleRowBytes) + (positions + indexGroups(positions)) * indexRowBytes
    }

    /// Moves the cache to buffers for `positions`, keeping its first `rows`.
    /// No encoded step may still use the old ones.
    func resize(_ c: MetalContext, to positions: Int, keeping rows: Int) throws {
        let padded = Self.paddedPositions(positions)
        keys = try c.cacheBuffer(padded * keyRowBytes, copying: keys, bytes: rows * keyRowBytes)
        values = try c.cacheBuffer(padded * keyRowBytes, copying: values, bytes: rows * keyRowBytes)
        if let s = scales { scales = try c.cacheBuffer(padded * scaleRowBytes, copying: s, bytes: rows * scaleRowBytes) }
        if let raw = rawIndexKeys, let ik = indexKeys {
            rawIndexKeys = try c.cacheBuffer(positions * indexRowBytes, copying: raw, bytes: rows * indexRowBytes)
            indexKeys = try c.cacheBuffer(indexGroups(positions) * indexRowBytes, copying: ik, bytes: rows / compressRatio * indexRowBytes)
        }
    }
}

extension MetalContext {
    /// A zeroed buffer for a positional cache, starting with `bytes` of `old`.
    func cacheBuffer(_ length: Int, copying old: MTLBuffer? = nil, bytes: Int = 0) throws -> MTLBuffer {
        guard let b = device.makeBuffer(length: length, options: .storageModeShared) else {
            throw EngineError.bufferCreationFailed("attention cache")
        }
        if let old, bytes > 0 { memcpy(b.contents(), old.contents(), bytes) }
        return b
    }
}

final class AttentionScratch: @unchecked Sendable {
    let qg, q, out: MTLBuffer
    let indexQRaw, indexQ, scores: MTLBuffer?
    /// A chunk's choice of groups: bytes [tokens, groups], bits (attention/indexer_chunk) or a generation step's lists.
    let selected: MTLBuffer?
    let maxGroups: Int
    /// The indexer's queries of all rows (and a scale each) and one sequence's keys in halves
    /// (attention/indexer_chunk; tests unset it).
    var indexHalves: (q: MTLBuffer, scale: MTLBuffer, keys: MTLBuffer)?
    /// `.fast`: split-key attention (attention/decode, matrix + merge) where
    /// the shapes allow; `.reference`: `qsa_attention`. From the context's
    /// `numerics.attentionKernels`; tests override it.
    var kernels: KernelFamily
    /// Split-key partials for `splitTokens` tokens at a time: per (token,
    /// head, block) the unnormalised output [headDim] and (m, l).
    let partO, partML: MTLBuffer?
    /// Of `partO`, for the whole-key kernels' scores (the buffer may be longer).
    let scoreBytes: Int
    /// The keys a pass's tiles need (attention/whole_picked; with an indexer; tests set it).
    var picks: MTLBuffer?
    /// The blocks a tile's tokens picked (attention/attend_tensor; with an indexer).
    let tileBlocks: MTLBuffer?
    /// Whether `usesNarrowAttention` may say yes (tests: no, for comparison).
    var narrow = true
    /// q as split rows, a head each (attention/prep_tensor; tests unset it), or where caches hold
    /// codes, q's codes in place of the halves and their scales in place of the powers of two.
    var qSplit: Ops.SplitRows?
    let maxBlocks: Int
    let splitTokens: Int
    /// Decode threadgroups wanted at least, by splitting a KV head's query
    /// heads (`performance.attentionSplitMinThreadgroups`; tests change it).
    var splitMinThreadgroups = 1
    /// Head groups per KV head for a decode dispatch of `threadgroups`
    /// (KV heads x blocks x tokens): enough to reach `splitMinThreadgroups`,
    /// at most one per query head; any value gives the same bits.
    func headGroups(_ perKV: Int, threadgroups: Int) -> Int {
        let want = min(perKV, max(1, (splitMinThreadgroups + threadgroups - 1) / max(threadgroups, 1)))
        let perGroup = (perKV + want - 1) / want
        return (perKV + perGroup - 1) / perGroup
    }
    /// Tokens per pass of the whole-key kernels, at most (tests; any value
    /// from Ops.wholeMinTokens gives the same bits).
    var wholeTokens: Int?
    /// Keys per split block (= kQSASplitKeys in include/attention.h).
    static let splitKeys = 64
    /// Tokens per prefill matrix threadgroup (= kQSAMMTokens in attention/matrix.metal).
    static let mmTokens = 4
    /// Budget for the split-key partials.
    static let splitBudgetBytes = 64 << 20
    /// Budget for the whole-key kernels' scores (`performance.attentionScoreTokens`).
    static let scoreBudgetBytes = 256 << 20

    /// Whether the split-key kernels take this shape (their fixed-size arrays).
    static func splitSupported(_ a: AttentionSpec) -> Bool {
        a.numKVHeads > 0 && a.numHeads % a.numKVHeads == 0 && a.numHeads / a.numKVHeads <= 32 && a.headDim <= 512
    }

    /// Decode kernel (attention/decode.metal): threads per threadgroup (=
    /// kQSADecodeThreads), head dims at most (kQSADecodeMaxDim), query heads
    /// per threadgroup at most (its largest NH).
    static let decodeThreads = 64, decodeMaxDim = 256, decodeMaxHeads = 8
    /// Merge (attention/merge.metal): block subsets for `blocks` blocks (=
    /// qsa_merge_subsets; the sum order depends on it, never on the launch),
    /// and threads for a merge whose tokens have up to `blocks` blocks.
    static func mergeSubsets(_ blocks: Int, headDim hd: Int) -> Int {
        min(max(blocks / 8, 1), min(1024 / hd, 64))
    }
    static func mergeThreads(_ blocks: Int, headDim hd: Int) -> Int {
        max(32, (mergeSubsets(blocks, headDim: hd) * hd + 31) / 32 * 32)
    }
    /// Whether chunks may run the decode kernel (else the reference: other head sizes' split
    /// kernels are archived, no model has them).
    static func decodeSupported(_ a: AttentionSpec) -> Bool {
        splitSupported(a) && a.headDim % 4 == 0 && a.headDim <= decodeMaxDim
    }
    /// A decode dispatch of `threadgroups` (KV heads x blocks x tokens):
    /// head groups per KV head (at most decodeMaxHeads heads each, and
    /// enough to reach `splitMinThreadgroups`), the kernel's NH (a power of
    /// two >= heads per group) and dims per thread. Any head grouping gives
    /// the same bits.
    func decodeShape(_ a: AttentionSpec, threadgroups: Int) -> (headGroups: Int, nh: Int, dpt: Int, kind: String) {
        let perKV = a.numHeads / a.numKVHeads
        var hg = max(headGroups(perKV, threadgroups: threadgroups),
                     (perKV + Self.decodeMaxHeads - 1) / Self.decodeMaxHeads)
        let hpg = (perKV + hg - 1) / hg
        hg = (perKV + hpg - 1) / hpg
        let nh = [1, 2, 4, 8].first { $0 >= hpg }!
        let dpt = a.headDim <= 64 ? 1 : a.headDim <= 128 ? 2 : 4
        // The score algorithm by heads per KV head (8 lanes per key up to 2).
        return (hg, nh, dpt, perKV <= 2 ? "g" : "h")
    }

    init(context c: MetalContext, spec a: AttentionSpec, maxTokens t: Int, maxPositions: Int,
         splitTokens group: Int? = nil, from buffers: BufferSource? = nil) throws {
        let source = buffers ?? c
        kernels = c.tuning.numerics.attentionKernels
        splitMinThreadgroups = c.tuning.performance.attentionSplitMinThreadgroups
        if Self.splitSupported(a) {
            maxBlocks = (maxPositions + Self.splitKeys - 1) / Self.splitKeys
            let perToken = a.numHeads * maxBlocks * (a.headDim + 2) * 4
            splitTokens = max(1, min(t, group ?? Self.splitBudgetBytes / perToken))
            // Also the whole-key kernels' scores: `attentionScoreTokens` rows if they fit their
            // budget, at least wholeMinTokens; their keys from an aligned position (one block
            // more at most).
            let perRow = a.numHeads * (maxBlocks + 1) * Self.splitKeys
            // Not where every chunk runs on the accelerators, which keep no scores.
            let tensor = Ops.hasTensorAttention(a, c) && c.tuning.numerics.attentionTensorFrom <= c.tuning.numerics.matmulMinRows
            let fit = tensor ? 0 : min(c.tuning.performance.attentionScoreTokens, Self.scoreBudgetBytes / (a.numHeads * maxBlocks * Self.splitKeys * 4))
            let floats = max(a.numHeads * splitTokens * maxBlocks * a.headDim, min(t, max(fit, Ops.wholeMinTokens)) * perRow)
            partO = try source.floatBuffer(count: floats)
            scoreBytes = floats * 4
            partML = try source.floatBuffer(count: splitTokens * a.numHeads * maxBlocks * 2)
            let tiles = min(t, max(fit, splitTokens * a.headDim, Ops.wholeMinTokens)) / MLAAttention.wholeTileRows + 1
            picks = tensor || a.indexer == nil || c.tuning.performance.attentionPickedFrom == 0 ? nil
                : try source.floatBuffer(count: tiles * Ops.wholePickWords(keys: maxBlocks * Self.splitKeys))
        } else {
            maxBlocks = 0; splitTokens = 0; scoreBytes = 0; partO = nil; partML = nil; picks = nil
        }
        tileBlocks = a.indexer != nil && Ops.hasTensorAttention(a, c)
            ? try (Ops.smallTileTokens(a, c) ?? Ops.attendTileTokens(a, ratio: a.indexer?.compressRatio)).map {
                try source.floatBuffer(count: Ops.attendWords(tokens: t, tile: $0, positions: maxPositions))
            } : nil
        qSplit = Ops.hasTensorAttention(a, c) ? try Ops.SplitRows(c, rows: t * a.numHeads, inDim: a.headDim, from: source) : nil
        qg = try source.floatBuffer(count: t * a.numHeads * a.headDim * 2)
        q = try source.floatBuffer(count: t * a.numHeads * a.headDim)
        out = try source.floatBuffer(count: t * a.numHeads * a.headDim)
        if let ix = a.indexer {
            maxGroups = max(maxPositions / ix.compressRatio, 1)
            indexQRaw = try source.floatBuffer(count: t * ix.numHeads * ix.headDim)
            indexQ = try source.floatBuffer(count: t * ix.numHeads * ix.headDim)
            scores = try source.floatBuffer(count: t * max(maxGroups, 32))
            // Bytes, or generation steps' lists.
            selected = try source.floatBuffer(count: max((t * maxGroups + 3) / 4, t * Ops.stepListStride(a, maxGroups: maxGroups)))
            indexHalves = tileBlocks == nil ? nil
                : (try source.floatBuffer(count: t * ix.numHeads * ix.headDim / 2), try source.floatBuffer(count: t * ix.numHeads),
                   try source.floatBuffer(count: Ops.pickStride(maxGroups) * ix.headDim / 2))
        } else {
            maxGroups = 0; indexQRaw = nil; indexQ = nil; scores = nil; selected = nil
        }
    }
}

extension Ops {
    /// Indexed attention for `tokens` consecutive positions from `start`:
    /// writes this chunk's keys/values (and indexer keys) into the cache.
    func attention(_ enc: MTLComputeCommandEncoder, w: AttentionWeights, x: BufferSlice,
                          out: BufferSlice, tokens n: Int, start: Int, positions: BufferSlice, invFreq: MTLBuffer,
                          ropeDim: Int, cache c: AttentionCache, norm: NormSpec,
                          scratch s: AttentionScratch) throws {
        try attention(enc, w: w, x: x, out: out, tokens: n,
                             sequences: [AttentionSequence(row: 0, tokens: n, start: start, cache: c)],
                             positions: positions, invFreq: invFreq, ropeDim: ropeDim, norm: norm, scratch: s)
    }

    /// One sequence's rows of a batched attention step.
    struct AttentionSequence {
        let row, tokens, start: Int
        let cache: AttentionCache
        /// The session's context: longrope takes its long factors at every
        /// position when this passes the switch (llama.cpp's rule; mixing
        /// sets by position breaks the text past it), else the short ones.
        var context: Int = 0
    }

    /// Indexed attention over the rows of several sequences side by side
    /// (`positions`: every row's position): projections, norms and rope
    /// run over all `n` rows; cache writes, indexer groups, selection and
    /// attention per sequence over its own cache.
    func attention(_ enc: MTLComputeCommandEncoder, w: AttentionWeights, x: BufferSlice,
                          out: BufferSlice, tokens n: Int, sequences: [AttentionSequence], positions: BufferSlice,
                          invFreq: MTLBuffer, ropeDim: Int, norm: NormSpec, scratch s: AttentionScratch,
                          input: InputRows? = nil) throws {
        let split = try inputSplit(enc, input, x: x, rows: n, for: w.inputLinears), power = input?.power ?? 0
        if usesStepAttention(w, sequences: sequences, scratch: s) {
            let gated = try stepAttention(enc, w: w, x: x, rows: n, sequences: sequences, positions: positions, invFreq: invFreq, ropeDim: ropeDim,
                                          norm: norm, scratch: s, split: split, power: power)
            return try gateAndOutput(enc, w: w, x: x, out: out, rows: n, scratch: s, split: split, gated: gated)
        }
        let a = w.spec, hd = a.headDim, heads = a.numHeads, kvh = a.numKVHeads
        let row = kvh * hd
        let af = Float(a.rope?.attentionFactor ?? 1)   // YaRN: cos / sin scaled, as transformers
        // NoPE layers (Granite 4.0-H): no rotary encoding at all.
        // longrope: 0 (every position long) for a session whose context passes
        // the switch, else nil (short).
        func longFrom(_ q: AttentionSequence) -> Int? {
            guard let f = a.rope?.longFrom, q.context > f else { return nil }
            return 0
        }
        func rope(_ enc: MTLComputeCommandEncoder, x: BufferSlice, positions: BufferSlice, invFreq: MTLBuffer, rows: Int,
                  heads: Int, headStride: Int, dim: Int, rowStride: Int, attnFactor: Float, longFrom: Int? = nil) throws {
            guard let r = a.rope else { return }
            // Interleaved (GLM): pairs (2i, 2i + 1) by inv_freq[i], kept in place, as transformers.
            try ropeHalf(enc, x: x, positions: positions, invFreq: invFreq, rows: rows, heads: heads,
                         headStride: headStride, dim: dim, rowStride: rowStride, attnFactor: attnFactor,
                         interleaved: r.interleaved, longFrom: longFrom)
        }
        // Rope over all n rows: one dispatch, or (longrope) one per run of
        // consecutive sequences with the same factor set.
        func ropeAll(_ enc: MTLComputeCommandEncoder, x: BufferSlice, heads: Int, rowStride: Int) throws {
            guard a.rope?.longFrom != nil else {
                return try rope(enc, x: x, positions: positions, invFreq: invFreq, rows: n, heads: heads,
                                headStride: hd, dim: ropeDim, rowStride: rowStride, attnFactor: af)
            }
            precondition(sequences.first?.row == 0 && sequences.last.map { $0.row + $0.tokens } == n
                         && zip(sequences, sequences.dropFirst()).allSatisfy { $0.row + $0.tokens == $1.row },
                         "sequences must tile the rows")
            var i = 0
            while i < sequences.count {
                var j = i
                while j + 1 < sequences.count, longFrom(sequences[j + 1]) == longFrom(sequences[i]) { j += 1 }
                let r0 = sequences[i].row, r1 = sequences[j].row + sequences[j].tokens
                try rope(enc, x: x.advanced(byBytes: r0 * rowStride * 4), positions: positions.advanced(byBytes: r0 * 4),
                         invFreq: invFreq, rows: r1 - r0, heads: heads, headStride: hd, dim: ropeDim,
                         rowStride: rowStride, attnFactor: af, longFrom: longFrom(sequences[i]))
                i = j + 1
            }
        }
        // q = q_proj(x) (+ bias), then the per-head norm (from the gated
        // projection's q halves, or in place), then rope.
        precondition(a.qkNorm || !a.gateInQ, "a gated q projection without q / k norms is twice as wide as s.q (`unsupportedFeatures`)")
        let qOut = a.qkNorm ? s.qg : s.q
        let narrow = usesNarrowAttention(w, rows: n, sequences: sequences, ropeDim: ropeDim, scratch: s)
        // One sequence's new keys and values: straight into its cache, unless that takes them in 16 or 8 bits.
        let format = sequences.first?.cache.format ?? .floats
        precondition(sequences.allSatisfy { $0.cache.format == format }, "caches of one format")
        let direct = format == .floats && sequences.count == 1 ? sequences.first : nil
        func kSlot(_ q: AttentionSequence) -> BufferSlice { BufferSlice(q.cache.keys, offset: q.start * row * 4) }
        func vSlot(_ q: AttentionSequence) -> BufferSlice { BufferSlice(q.cache.values, offset: q.start * row * 4) }
        // One sequence: q, k and v projections in one dispatch where they
        // allow it (k straight into its slot unless it is normed first).
        if let q = direct {
            try linears(enc, x: x, [(w.q, BufferSlice(qOut)), (w.k, w.kNorm != nil ? BufferSlice(s.out) : kSlot(q)),
                                    (w.v, vSlot(q))], rows: n, split: split, power: power)
        } else if narrow {
            let rows = try split ?? splitRows(rows: n, inDim: w.q.shape[1]), (o, i) = (UInt32(w.q.shape[0]), UInt32(w.q.shape[1]))
            if split == nil { try encodeSplit(enc, x: x, into: rows, rows: n, width: w.q.shape[1]) }
            try tensorProduct(enc, rows, weight: w.q, out: BufferSlice(qOut),
                              params: LinearParams(rows: UInt32(n), inDim: i, outDim: o, inStride: i, outStride: o, wStride: UInt32(w.q.rowStride),
                                                   groupShift: UInt32(w.q.int4?.groupShift ?? 0)), narrow: true)
        } else {
            try linear(enc, x: x, weight: w.q, out: BufferSlice(qOut), rows: n, split: split, power: power)
        }
        if let b = w.qBias { try addBias(enc, x: BufferSlice(qOut), bias: b, rows: n) }
        // One sequence: q and k norms and rope in one dispatch below, where allowed.
        // Chunks on the accelerators: likewise for any sequences, q as their split rows.
        let tensorPrep = usesAttendPrep(w, rows: n, ropeDim: ropeDim, scratch: s)
        let fusedPrep = !tensorPrep && direct != nil && canFuseHeadNormRope(w)
        func onAccelerators(_ q: AttentionSequence) -> Bool {
            let ratio = a.indexer.flatMap { (q.start + q.tokens) / $0.compressRatio > 0 ? $0.compressRatio : nil }
            return usesTensorAttention(a, tokens: q.tokens, ratio: ratio, scratch: s)
        }
        // A chunk whose last token still sees every indexer group needs no choice: the
        // accelerators' tiles then walk the same keys in the same order, for the same bits.
        func seesAll(_ q: AttentionSequence) -> Bool {
            guard let ix = a.indexer else { return true }
            return (q.start + q.tokens) / ix.compressRatio <= ix.budget / ix.compressRatio && onAccelerators(q)
        }
        let chunkIndexer = usesChunkIndexer(w, ropeDim: ropeDim, scratch: s)
        func picksInHalves(_ q: AttentionSequence) -> Bool { chunkIndexer && onAccelerators(q) && !seesAll(q) }
        func prepare(kOut: BufferSlice) throws {
            try attendPrep(enc, w: w, q: BufferSlice(qOut), k: BufferSlice(s.out), kOut: kOut, rows: n, norm: norm, positions: positions,
                           invFreq: invFreq, ropeDim: ropeDim, floats: !sequences.allSatisfy(onAccelerators), codes: format == .codes, halves: narrow, scratch: s)
        }
        // Norm units: one head, or (qkNormWhole) a token's whole projection.
        let qUnit = a.qkNormWhole ? heads : 1, kUnit = a.qkNormWhole ? kvh : 1
        if let qn = w.qNorm, !fusedPrep, !tensorPrep {
            try normRows(enc, x: BufferSlice(s.qg), weight: qn, out: BufferSlice(s.q), rows: n * heads / qUnit,
                         dim: hd * qUnit, eps: norm.eps, offset: norm.weightOffset,
                         inStride: a.gateInQ ? 2 * hd : hd * qUnit, outStride: hd * qUnit)
        }
        if !fusedPrep && !tensorPrep { try ropeAll(enc, x: BufferSlice(s.q), heads: heads, rowStride: heads * hd) }
        // Keys and values: k_proj (+ bias), [norm], rope; v_proj (+ bias).
        // One sequence: into its slots (above). Several, or 16- or 8-bit caches: computed for all
        // rows in s.out (the same per-row operations), then scattered to
        // each cache in one dispatch.
        if tensorPrep, let q = direct {
            if let b = w.kBias { try addBias(enc, x: BufferSlice(s.out), bias: b, rows: n) }
            try prepare(kOut: kSlot(q))
            if let b = w.vBias { try addBias(enc, x: vSlot(q), bias: b, rows: n) }
        } else if fusedPrep, let q = direct, let r = a.rope {
            let kSlot = kSlot(q)
            let kIn = w.kNorm != nil ? BufferSlice(s.out) : kSlot
            if let b = w.kBias { try addBias(enc, x: kIn, bias: b, rows: n) }
            try headNormRope(enc, q: BufferSlice(qOut), qOut: BufferSlice(s.q), qInStride: a.gateInQ ? 2 * hd : hd,
                             qHeads: heads, k: kIn, kOut: kSlot, kHeads: kvh, qNorm: w.qNorm, kNorm: w.kNorm, rows: n,
                             headDim: hd, eps: norm.eps, offset: norm.weightOffset, positions: positions,
                             invFreq: invFreq, ropeDim: ropeDim, attnFactor: af, interleaved: r.interleaved,
                             longFrom: longFrom(q))
            if let b = w.vBias { try addBias(enc, x: vSlot(q), bias: b, rows: n) }
        } else if let q = direct {
            let kSlot = kSlot(q)
            if let kn = w.kNorm {
                if let b = w.kBias { try addBias(enc, x: BufferSlice(s.out), bias: b, rows: n) }
                try normRows(enc, x: BufferSlice(s.out, offset: q.row * row * 4), weight: kn, out: kSlot,
                             rows: q.tokens * kvh / kUnit, dim: hd * kUnit, eps: norm.eps, offset: norm.weightOffset)
            } else if let b = w.kBias {
                try addBias(enc, x: kSlot, bias: b, rows: n)
            }
            try rope(enc, x: kSlot, positions: positions.advanced(byBytes: q.row * 4), invFreq: invFreq,
                         rows: q.tokens, heads: kvh, headStride: hd, dim: ropeDim, rowStride: row, attnFactor: af,
                         longFrom: longFrom(q))
            if let b = w.vBias { try addBias(enc, x: vSlot(q), bias: b, rows: n) }
        } else {
            try linear(enc, x: x, weight: w.k, out: BufferSlice(s.out), rows: n, split: split, power: power)
            if let b = w.kBias { try addBias(enc, x: BufferSlice(s.out), bias: b, rows: n) }
            if tensorPrep {
                try prepare(kOut: BufferSlice(s.out))
            } else {
                if let kn = w.kNorm {
                    try normRows(enc, x: BufferSlice(s.out), weight: kn, out: BufferSlice(s.out), rows: n * kvh / kUnit,
                                 dim: hd * kUnit, eps: norm.eps, offset: norm.weightOffset)
                }
                try ropeAll(enc, x: BufferSlice(s.out), heads: kvh, rowStride: row)
            }
            try storeRows(enc, BufferSlice(s.out), .keys, spec: a, rows: n, sequences: sequences)
            try linear(enc, x: x, weight: w.v, out: BufferSlice(s.out), rows: n, split: split, power: power)
            if let b = w.vBias { try addBias(enc, x: BufferSlice(s.out), bias: b, rows: n) }
            try storeRows(enc, BufferSlice(s.out), .values, spec: a, rows: n, sequences: sequences)
        }

        var indexer: (ix: IndexerSpec, qn: MTLBuffer, scores: MTLBuffer, sel: MTLBuffer, ikn: GPUTensor)? = nil
        if let ix = a.indexer, let iq = w.indexQ, let ik = w.indexK, let iqn = w.indexQNorm, let ikn = w.indexKNorm,
           let qRaw = s.indexQRaw, let qn = s.indexQ, let scores = s.scores, let sel = s.selected,
           sequences.allSatisfy({ $0.cache.rawIndexKeys != nil && $0.cache.indexKeys != nil }) {
            indexer = (ix, qn, scores, sel, ikn)
            let d = ix.headDim
            if !sequences.allSatisfy(seesAll) {
                try linear(enc, x: x, weight: iq, out: BufferSlice(qRaw), rows: n, split: split, power: power)
            }
            if sequences.contains(where: picksInHalves) {
                try indexQueries(enc, w: w, raw: BufferSlice(qRaw), rows: n, norm: norm, positions: positions, invFreq: invFreq, ropeDim: ropeDim, scratch: s)
            }
            if sequences.contains(where: { !seesAll($0) && !picksInHalves($0) }) {
                try normRows(enc, x: BufferSlice(qRaw), weight: iqn, out: BufferSlice(qn), rows: n * ix.numHeads, dim: d,
                             eps: norm.eps, offset: norm.weightOffset)
                try ropeHalf(enc, x: BufferSlice(qn), positions: positions, invFreq: invFreq, rows: n, heads: ix.numHeads,
                             headStride: d, dim: ropeDim, rowStride: ix.numHeads * d)
            }
            if sequences.count == 1, let q = sequences.first {
                try linear(enc, x: x, weight: ik, out: BufferSlice(q.cache.rawIndexKeys!, offset: q.start * d * 4), rows: n, split: split, power: power)
            } else {
                try linear(enc, x: x, weight: ik, out: BufferSlice(s.out), rows: n, split: split, power: power)
                try scatterRows(enc, BufferSlice(s.out), width: d, rows: n, targets: sequences.map {
                    ($0.row, $0.tokens, BufferSlice($0.cache.rawIndexKeys!, offset: $0.start * d * 4))
                })
            }
        }
        // Per sequence: its indexer groups and selection (rows of `selected`
        // from q.row * maxGroups, so every selection is kept until attention; bits from the next whole word).
        var selections: [(ratio: Int, groups: Int)] = []
        func pickOffset(_ q: AttentionSequence) -> Int { (q.row * s.maxGroups + 3) / 4 * 4 }
        for q in sequences {
            let c = q.cache, start = q.start, t = q.tokens
            var ratio = 1, groups = 0
            if let (ix, qn, scores, sel, ikn) = indexer, let keys = c.indexKeys {
                ratio = ix.compressRatio
                let d = ix.headDim
                groups = (start + t) / ratio
                // Groups completed by this chunk.
                let first = start / ratio
                if groups > first {
                    try compressGroups(enc, c, from: first, to: groups, ratio: ratio, dim: d, weight: ikn, norm: norm, invFreq: invFreq, ropeDim: ropeDim)
                }
                if seesAll(q) {
                    groups = 0
                } else if picksInHalves(q) {
                    precondition(groups <= s.maxGroups && pickOffset(q) + t * Self.pickStride(groups) / 8 <= (q.row + t) * s.maxGroups, "indexer scratch too small")
                    try pickGroups(enc, q: BufferSlice(s.indexHalves!.q, offset: q.row * ix.numHeads * d * 2), keys: keys,
                                   picks: BufferSlice(sel, offset: pickOffset(q)), tokens: t, groups: groups, start: start, indexer: ix,
                                   scales: Self.indexScales(w, norm: norm), scratch: s)
                } else if groups > 0 {
                    precondition(groups <= s.maxGroups, "indexer scratch too small")
                    try groupScores(enc, q: BufferSlice(qn, offset: q.row * ix.numHeads * d * 4), keys: BufferSlice(keys),
                                    scores: BufferSlice(scores), tokens: t, heads: ix.numHeads, dim: d, ratio: ratio,
                                    groups: groups, start: start, matrix: s.kernels != .reference && usesWholeAttention(tokens: t))
                    try selectGroups(enc, scores: scores, selected: BufferSlice(sel, offset: q.row * s.maxGroups), tokens: t,
                                     groups: groups, budget: ix.budget / ratio, start: start, ratio: ratio,
                                     fast: s.kernels != .reference)
                }
            }
            selections.append((ratio, indexer != nil ? groups : 0))
        }
        if canBatchQSA(sequences, rows: n, spec: a, scratch: s) {
            try qsaAttentionMulti(enc, sequences: sequences, selections: selections, rows: n, spec: a, scratch: s,
                                  sinks: w.sinks?.buffer)
        } else {
            for (q, sel) in zip(sequences, selections) {
                let row = q.row * heads, prepared = tensorPrep && onAccelerators(q) ? s.qSplit! : nil
                let split = format == .codes ? prepared?.codesInPlace(from: row, width: hd) : prepared?.from(row)
                try qsaAttention(enc, q: BufferSlice(s.q, offset: row * hd * 4), keys: q.cache.keys,
                                 values: q.cache.values, selected: s.selected, out: s.out, tokens: q.tokens,
                                 start: q.start, spec: a, ratio: sel.ratio, groups: sel.groups, scratch: s,
                                 outRow: q.row, selectedOffset: picksInHalves(q) ? pickOffset(q) : q.row * s.maxGroups, sinks: w.sinks?.buffer,
                                 split: split, format: format, scales: q.cache.scales, bits: picksInHalves(q), halves: narrow)
            }
        }
        try gateAndOutput(enc, w: w, x: x, out: out, rows: n, scratch: s, split: split, gated: false, halves: narrow)
    }

    /// The rest of `attention` from s.out: the output gate, unless `gated` already, and the output projection.
    private func gateAndOutput(_ enc: MTLComputeCommandEncoder, w: AttentionWeights, x: BufferSlice, out: BufferSlice, rows n: Int,
                               scratch s: AttentionScratch, split: SplitRows?, gated: Bool, halves: Bool = false) throws {
        let a = w.spec, hd = a.headDim, heads = a.numHeads
        var projected = false
        if let g = w.gate {
            // Its own projection of the block input (q is done with s.qg).
            try linear(enc, x: x, weight: g, out: BufferSlice(s.qg), rows: n, split: split)
            projected = try gateAndProject(enc, w: w, x: BufferSlice(s.out), gate: BufferSlice(s.qg), gateStride: hd, out: out, rows: n)
            if !projected { try mulSigmoid(enc, x: BufferSlice(s.out), gate: BufferSlice(s.qg), rows: n * heads, cols: hd) }
        } else if a.outputGate, !gated {
            let g = BufferSlice(s.qg, offset: hd * (halves ? 2 : 4))
            projected = try gateAndProject(enc, w: w, x: BufferSlice(s.out), gate: g, gateStride: 2 * hd, out: out, rows: n, halves: halves)
            precondition(projected || !halves, "halves that nobody reads")
            if !projected { try mulSigmoid(enc, x: BufferSlice(s.out), gate: g, rows: n * heads, cols: hd, xStride: hd, gateStride: 2 * hd) }
        }
        if !projected { try linear(enc, x: BufferSlice(s.out), weight: w.o, out: out, rows: n) }
        if let b = w.oBias { try addBias(enc, x: out, bias: b, rows: n) }
    }

    /// The compressed keys of a cache's groups `from` ..< `to`.
    func compressGroups(_ enc: MTLComputeCommandEncoder, _ c: AttentionCache, from first: Int, to groups: Int, ratio: Int, dim d: Int,
                        weight: GPUTensor, norm: NormSpec, invFreq: MTLBuffer, ropeDim: Int) throws {
        enc.setComputePipelineState(try weightPipeline("qsa_compress", weight))
        enc.setBuffer(c.rawIndexKeys, offset: 0, index: 0); enc.setBuffer(weight.buffer, offset: weight.offset, index: 1)
        enc.setBuffer(invFreq, offset: 0, index: 2); enc.setBuffer(c.indexKeys, offset: 0, index: 3)
        set(enc, CompressParams(firstGroup: UInt32(first), groups: UInt32(groups - first), ratio: UInt32(ratio),
                                dim: UInt32(d), ropeDim: UInt32(ropeDim), eps: norm.eps, offset: norm.weightOffset), index: 4)
        enc.launchThreadgroups(MTLSize(width: groups - first, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: normThreads, height: 1, depth: 1))
    }

    /// selected[t, g] = 1 for the `budget` best of each token's complete
    /// indexer groups, the lowest index first among equals. `fast` or not,
    /// and any number of simdgroups per token, give the same selection.
    func selectGroups(_ enc: MTLComputeCommandEncoder, scores: MTLBuffer, selected: BufferSlice, tokens t: Int, groups: Int,
                      budget: Int, start: Int, ratio: Int, fast: Bool, simdgroups: Int? = nil) throws {
        let fast = fast && groups >= 4   // its loads
        let ps = try hybridPipeline(fast ? "qsa_select_fast" : "qsa_select")
        enc.setComputePipelineState(ps)
        bind(enc, BufferSlice(scores), 0); bind(enc, selected, 1)
        set(enc, SelectParams(tokens: UInt32(t), groups: UInt32(groups), budgetGroups: UInt32(budget),
                              startPos: UInt32(start), ratio: UInt32(ratio)), index: 2)
        guard fast else { return grid(enc, ps, groups, t) }
        let sgs = min(simdgroups ?? Self.selectSimdgroups(tokens: t, groups: groups), ps.maxTotalThreadsPerThreadgroup / 32, 32)
        enc.launchThreadgroups(MTLSize(width: t, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32 * sgs, height: 1, depth: 1))
    }

    /// Simdgroups per token: enough to fill the GPU with few tokens, each
    /// with a few rows of 128 groups.
    static func selectSimdgroups(tokens: Int, groups: Int) -> Int {
        max(1, min(16, 256 / max(tokens, 1), groups / 128))
    }

    /// Attention of `tokens` queries (`q`: [tokens, heads, headDim], roped)
    /// from position `start` over the cached keys and values (rows
    /// [kvHeads * headDim] by position): every earlier position, or with
    /// `selected` ([tokens, groups] flags) only the selected complete
    /// indexer groups and the unfinished one. Writes `out` [tokens, heads,
    /// headDim]. `split`: q's rows, split already (a chunk on the accelerators
    /// only; `q` is not read then). Split-key or reference kernels by `scratch.kernels` and
    /// the head size; with the split-key ones, chunks of at least `matmulMinRows` tokens compute
    /// the block partials on simdgroup matrices (headDim a multiple of 8;
    /// `keys` and `values` padded to whole key blocks, as
    /// `AttentionCache` makes them). Writes from row `outRow` of `out`.
    /// `format` of `keys` and `values`, and their `scales`: as `AttentionCache`'s. `halves`: what `out` gets (`usesNarrowAttention`).
    func qsaAttention(_ enc: MTLComputeCommandEncoder, q: BufferSlice, keys: MTLBuffer, values: MTLBuffer,
                      selected: MTLBuffer?, out: MTLBuffer, tokens n: Int, start: Int, spec a: AttentionSpec,
                      ratio: Int, groups: Int, scratch s: AttentionScratch, outRow: Int = 0,
                      selectedOffset: Int = 0, sinks: MTLBuffer? = nil, split: SplitRows? = nil, format: AttentionCache.Format = .floats, scales: MTLBuffer? = nil,
                      bits: Bool = false, halves: Bool = false) throws {
        precondition(a.sinks == (sinks != nil), "attention sinks: spec and weights disagree")
        let hd = a.headDim, heads = a.numHeads, kvh = a.numKVHeads
        let outBase = outRow * heads * hd * (halves ? 2 : 4)
        let useIndexer: UInt32 = selected != nil && groups > 0 ? 1 : 0
        let matrix = n >= matmulMinRows && hd % 8 == 0
        let fast: Bool = switch s.kernels {
        case .reference: false
        case .fast, .tensor: matrix ? AttentionScratch.splitSupported(a) : AttentionScratch.decodeSupported(a)
        }
        if fast, let partO = s.partO, let partML = s.partML {
            // Split-key: blocks of keys in parallel per KV head (all its query
            // heads at once), then a fixed-order merge; tokens in passes so the
            // partials fit their scratch.
            precondition(start + n <= s.maxBlocks * AttentionScratch.splitKeys, "attention scratch too small")
            if usesTensorAttention(a, tokens: n, ratio: useIndexer == 1 ? ratio : nil, scratch: s) {
                return try encodeTensorAttention(enc, q: q, keys: keys, values: values,
                                                 selected: useIndexer == 1 ? selected.map { BufferSlice($0, offset: selectedOffset) } : nil,
                                                 out: BufferSlice(out, offset: outBase), tokens: n, start: start, spec: a,
                                                 groups: groups, blocks: s.tileBlocks, sinks: sinks, split: split, format: format, scales: scales, bits: bits, halves: halves)
            }
            precondition(split == nil, "q only as split rows")
            if n < matmulMinRows, a.indexer == nil, useIndexer == 0, takesStepAttention(a, scratch: s) {
                let one = QSASequence(keys: keys.gpuAddress, values: values.gpuAddress, selected: (scales ?? keys).gpuAddress, row0: 0, tokens: UInt32(n),
                                      startPos: UInt32(start), groups: 1, hasIndexer: 0, pad: 0)
                return try attendStep(enc, q: q, table: nil, sequences: [one], reads: [keys, values] + (scales.map { [$0] } ?? []), rows: n, positions: start + n, listed: false,
                                      out: BufferSlice(out, offset: outBase), spec: a, scratch: s, sinks: sinks, format: format)
            }
            precondition(format == .floats, "a kernel that reads float32 caches")
            if matrix && usesWholeAttention(tokens: n) {
                return try encodeWholeAttention(enc, q: q, keys: keys, values: values,
                                                selected: selected.map { BufferSlice($0, offset: selectedOffset) },
                                                out: BufferSlice(out, offset: outBase), tokens: n, start: start, spec: a,
                                                ratio: ratio, groups: groups, scores: partO, scoreBytes: s.scoreBytes, picks: s.picks, maxTokens: s.wholeTokens,
                                                sinks: sinks)
            }
            let pm = try hybridPipeline("qsa_attention_merge")
            var t0 = 0
            while t0 < n {
                let g = min(s.splitTokens, n - t0)
                let blocks = (start + t0 + g - 1) / AttentionScratch.splitKeys + 1
                let shape = s.decodeShape(a, threadgroups: kvh * blocks * g)
                let ps = try hybridPipeline(matrix ? "qsa_attention_mm_f32" : "qsa_attention_decode_\(shape.kind)\(shape.nh)_d\(shape.dpt)_f32")
                var params = QSASplitParams(tokens: UInt32(g), heads: UInt32(heads), kvHeads: UInt32(kvh),
                                            headDim: UInt32(hd), startPos: UInt32(start + t0), ratio: UInt32(ratio),
                                            hasIndexer: useIndexer, groups: UInt32(max(groups, 1)),
                                            maxBlocks: UInt32(s.maxBlocks), scale: a.softmaxScale,
                                            window: UInt32(a.slidingWindow ?? 0), sinks: sinks != nil ? 1 : 0)
                enc.setComputePipelineState(ps)
                bind(enc, q.advanced(byBytes: t0 * heads * hd * 4), 0)
                bind(enc, BufferSlice(keys), 1); bind(enc, BufferSlice(values), 2)
                bind(enc, selected.map { BufferSlice($0, offset: selectedOffset + t0 * max(groups, 1)) } ?? q, 3)
                bind(enc, BufferSlice(partO), 4); bind(enc, BufferSlice(partML), 5)
                set(enc, params, index: 6)
                if matrix {
                    let tt = AttentionScratch.mmTokens
                    enc.launchThreadgroups(MTLSize(width: kvh, height: blocks, depth: (g + tt - 1) / tt),
                                           threadsPerThreadgroup: MTLSize(width: 32 * tt, height: 1, depth: 1))
                } else {
                    params.headGroups = UInt32(shape.headGroups)
                    set(enc, params, index: 6)
                    enc.launchThreadgroups(MTLSize(width: kvh * shape.headGroups, height: blocks, depth: g),
                                           threadsPerThreadgroup: MTLSize(width: AttentionScratch.decodeThreads,
                                                                          height: 1, depth: 1))
                }
                enc.setComputePipelineState(pm)
                bind(enc, BufferSlice(partO), 0); bind(enc, BufferSlice(partML), 1)
                bind(enc, BufferSlice(out, offset: outBase + t0 * heads * hd * 4), 2)
                set(enc, params, index: 3)
                enc.setBuffer(sinks ?? partML, offset: 0, index: 4)
                enc.launchThreadgroups(MTLSize(width: heads, height: g, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: AttentionScratch.mergeThreads(blocks, headDim: hd),
                                                                      height: 1, depth: 1))
                t0 += g
            }
        } else {
            let pa = try hybridPipeline("qsa_attention_f32")
            enc.setComputePipelineState(pa)
            bind(enc, q, 0); bind(enc, BufferSlice(keys), 1); bind(enc, BufferSlice(values), 2)
            bind(enc, selected.map { BufferSlice($0, offset: selectedOffset) } ?? q, 3)
            bind(enc, BufferSlice(out, offset: outBase), 4)
            set(enc, QSAParams(tokens: UInt32(n), heads: UInt32(heads), kvHeads: UInt32(kvh), headDim: UInt32(hd),
                               startPos: UInt32(start), ratio: UInt32(ratio), hasIndexer: useIndexer,
                               groups: UInt32(max(groups, 1)), scale: a.softmaxScale,
                               window: UInt32(a.slidingWindow ?? 0), sinks: sinks != nil ? 1 : 0), index: 5)
            enc.setBuffer(sinks ?? keys, offset: 0, index: 6)
            simdgroups(enc, heads, n)
        }
    }
}

extension Ops {
    /// One sequence of `qsaAttentionMulti` (QSASequence in include/attention.h).
    struct QSASequence {
        var keys, values, selected: UInt64
        var row0, tokens, startPos, groups, hasIndexer, pad: UInt32
    }
    static let maxQSASequences = 4096 / MemoryLayout<QSASequence>.stride   // setBytes limit

    /// Whether `qsaAttentionMulti` serves these sequences exactly as
    /// `qsaAttention` would one by one: several of them, the decode kernel,
    /// each below the matrix-kernel threshold, and the step's rows within
    /// one pass of the partials.
    func canBatchQSA(_ sequences: [AttentionSequence], rows: Int, spec: AttentionSpec,
                     scratch s: AttentionScratch) -> Bool {
        guard sequences.count > 1, sequences.count <= Self.maxQSASequences, s.kernels == .fast,
              AttentionScratch.decodeSupported(spec), s.partO != nil, rows <= s.splitTokens else { return false }
        return sequences.allSatisfy { $0.tokens < matmulMinRows }
    }

    /// Split-key attention of several sequences in one dispatch (and one
    /// merge): each token runs exactly the per-token code of `qsaAttention`
    /// over its own sequence's caches and selection (`selections`: ratio and
    /// groups per sequence, rows of `scratch.selected` from row * maxGroups),
    /// so the results are bit-identical. At short context a sequence's
    /// split fills only (KV heads x blocks) threadgroups; side by side they
    /// fill the GPU.
    /// `written`: the table of the sequences, in a buffer that the GPU may still
    /// change; `sequences` then say how far each may reach.
    func qsaAttentionMulti(_ enc: MTLComputeCommandEncoder, sequences: [AttentionSequence],
                           selections: [(ratio: Int, groups: Int)], rows n: Int, spec a: AttentionSpec,
                           scratch s: AttentionScratch, sinks: MTLBuffer? = nil, table written: BufferSlice? = nil) throws {
        precondition(a.sinks == (sinks != nil), "attention sinks: spec and weights disagree")
        guard let partO = s.partO, let partML = s.partML else { return }
        if a.indexer == nil, takesStepAttention(a, scratch: s) {
            return try attendStep(enc, q: BufferSlice(s.q), table: written, sequences: sequences.map { QSASequence($0) },
                                  reads: sequences.flatMap(\.cache.read), rows: n,
                                  positions: sequences.map { $0.start + $0.tokens }.max() ?? 1, listed: false, out: BufferSlice(s.out), spec: a,
                                  scratch: s, sinks: sinks, format: sequences[0].cache.format)
        }
        precondition(sequences.allSatisfy { $0.cache.format == .floats }, "a kernel that reads float32 caches")
        let hd = a.headDim, heads = a.numHeads, kvh = a.numKVHeads
        let sel = s.selected
        var table: [QSASequence] = []
        var blocks = 1
        for (q, g) in zip(sequences, selections) {
            precondition(q.start + q.tokens <= s.maxBlocks * AttentionScratch.splitKeys, "attention scratch too small")
            blocks = max(blocks, (q.start + q.tokens - 1) / AttentionScratch.splitKeys + 1)
            let useIndexer = sel != nil && g.groups > 0
            table.append(QSASequence(keys: q.cache.keys.gpuAddress, values: q.cache.values.gpuAddress,
                                     selected: (sel ?? q.cache.keys).gpuAddress + UInt64(useIndexer ? q.row * s.maxGroups : 0),
                                     row0: UInt32(q.row), tokens: UInt32(q.tokens), startPos: UInt32(q.start),
                                     groups: UInt32(max(g.groups, 1)), hasIndexer: useIndexer ? 1 : 0, pad: 0))
            enc.useResource(q.cache.keys, usage: .read)
            enc.useResource(q.cache.values, usage: .read)
        }
        if let sel { enc.useResource(sel, usage: .read) }
        var count = UInt32(table.count)
        var params = QSASplitParams(tokens: UInt32(n), heads: UInt32(heads), kvHeads: UInt32(kvh), headDim: UInt32(hd),
                                    startPos: 0, ratio: UInt32(selections.first?.ratio ?? 1), hasIndexer: 0, groups: 1,
                                    maxBlocks: UInt32(s.maxBlocks), scale: a.softmaxScale,
                                    window: UInt32(a.slidingWindow ?? 0), sinks: sinks != nil ? 1 : 0)
        precondition(AttentionScratch.decodeSupported(a), "heads the decode kernel takes")
        func bindTable(_ index: Int) {
            if let written { return bind(enc, written, index) }
            enc.setBytes(&table, length: table.count * MemoryLayout<QSASequence>.stride, index: index)
        }
        bind(enc, BufferSlice(s.q), 0)
        bindTable(1)
        enc.setBytes(&count, length: 4, index: 2)
        bind(enc, BufferSlice(partO), 4); bind(enc, BufferSlice(partML), 5)
        let shape = s.decodeShape(a, threadgroups: kvh * blocks * n)
        enc.setComputePipelineState(try hybridPipeline("qsa_attention_decode_multi_\(shape.kind)\(shape.nh)_d\(shape.dpt)_f32"))
        params.headGroups = UInt32(shape.headGroups)
        set(enc, params, index: 6)
        enc.launchThreadgroups(MTLSize(width: kvh * shape.headGroups, height: blocks, depth: n),
                               threadsPerThreadgroup: MTLSize(width: AttentionScratch.decodeThreads, height: 1, depth: 1))
        let pm = try hybridPipeline("qsa_attention_merge_multi")
        enc.setComputePipelineState(pm)
        bind(enc, BufferSlice(partO), 0); bind(enc, BufferSlice(partML), 1); bind(enc, BufferSlice(s.out), 2)
        set(enc, params, index: 3)
        bindTable(4)
        enc.setBytes(&count, length: 4, index: 5)
        enc.setBuffer(sinks ?? partML, offset: 0, index: 6)
        enc.launchThreadgroups(MTLSize(width: heads, height: n, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: AttentionScratch.mergeThreads(blocks, headDim: hd),
                                                              height: 1, depth: 1))
    }
}

// MARK: - N-gram embedding

/// The hashed n-gram table, read on the CPU (it is far too large to make
/// resident for the GPU): BF16 or F32 `shard_K` tensors concatenated in K
/// order, or int8 rows with one F32 scale each, as the converter writes
/// them: the scale right after its row's values (I8 [rows, headDim + 4]),
/// so a cold row is one SSD read. Copies converted before 2026-12-28 keep
/// the scales in a tensor of their own (a second read per row).
public final class NGramTable: @unchecked Sendable {
    public let spec: NGramSpec
    let multipliers, sizes, offsets: [Int64]
    /// Rows of one table shard: BF16 / F32, or int8 with a F32 scale per
    /// row, after its values (`scales` nil) or in `scales`.
    struct Shard {
        let firstRow: Int, rows: Int
        let base: UnsafeRawPointer
        let dtype: DType
        let scales: UnsafePointer<Float>?
    }
    let shards: [Shard]
    public let totalRows: Int
    /// Bytes of the F32 scale stored after an int8 row's values.
    static let scaleBytes = 4
    /// Keeps the shards' files mapped: reads ahead may outlive the model.
    private let store: WeightStore
    /// Reads ahead waiting for the next lookup to finish (`readAhead`).
    private let aheadLock = NSLock()
    private var ahead: [[Int32]] = []
    private let aheadQueue = DispatchQueue(label: "metalchicken.ngram-ahead", qos: .userInitiated)
    /// Tests: the rows read ahead, if set.
    var aheadLog: [[Int]]? = nil

    init(store: WeightStore, prefix p: String, spec g: NGramSpec) throws {
        self.store = store
        spec = g
        func ints(_ name: String) throws -> [Int64] {
            let info = try store.info(name)
            guard info.dtype == .i64 else { throw EngineError.unsupportedDType(name, info.dtype) }
            return try store.bytes(name).bindMemory(to: Int64.self).map { $0 }
        }
        let e = "\(p).ple_embedding"
        multipliers = try ints("\(e).layer_multipliers")
        sizes = try ints("\(e).ngram_heads_vocab_sizes")
        offsets = try ints("\(e).ngram_heads_offsets")
        guard multipliers.count == g.ngramSize, sizes.count == g.heads, offsets.count == g.heads else {
            throw ConfigError.badField("n-gram hash parameters")
        }
        var shards: [Shard] = []
        var row = 0
        for k in 0..<g.tableShards {
            let name = "\(e).ngram_embedding.shard_\(k).weight"
            let info = try store.info(name)
            let inline = info.dtype == .i8 && info.shape.last == g.headDim + Self.scaleBytes
            guard info.shape.count == 2, inline || info.shape[1] == g.headDim else {
                throw EngineError.shapeMismatch(name, expected: [-1, g.headDim], actual: info.shape)
            }
            // Rows are read here and there: without this macOS reads what lies around each as well.
            func scattered(_ name: String) throws {
                let b = try store.bytes(name), page = Int(getpagesize()), from = UInt(bitPattern: b.baseAddress!) / UInt(page) * UInt(page)
                madvise(UnsafeMutableRawPointer(bitPattern: from), Int(UInt(bitPattern: b.baseAddress!) - from) + b.count, MADV_RANDOM)
            }
            try scattered(name)
            var scales: UnsafePointer<Float>? = nil
            switch info.dtype {
            case .bf16, .f32: break
            case .i8 where inline: break
            case .i8:
                let sName = "\(e).ngram_embedding.shard_\(k).weight_scale"
                let s = try store.info(sName)
                guard s.dtype == .f32 else { throw EngineError.unsupportedDType(sName, s.dtype) }
                guard s.shape == [info.shape[0]] || s.shape == [info.shape[0], 1] else {
                    throw EngineError.shapeMismatch(sName, expected: [info.shape[0]], actual: s.shape)
                }
                try scattered(sName)
                scales = try store.bytes(sName).bindMemory(to: Float.self).baseAddress
            default: throw EngineError.unsupportedDType(name, info.dtype)
            }
            shards.append(Shard(firstRow: row, rows: info.shape[0], base: try store.bytes(name).baseAddress!,
                                dtype: info.dtype, scales: scales))
            row += info.shape[0]
        }
        self.shards = shards
        totalRows = row
        guard let last = offsets.last, let size = sizes.last, Int(last + size) <= totalRows else {
            throw ConfigError.badField("n-gram table smaller than its hash range")
        }
    }

    /// Table rows for the token at `pos` of `history` (tokens by position).
    func rows(history: UnsafePointer<Int32>, pos: Int) -> [Int] {
        let reset = Int64(spec.resetTokenID)
        func shifted(_ s: Int) -> Int64 {
            if s == 0 { return Int64(history[pos]) }
            if pos - s < 0 { return reset }
            for q in (pos - s)..<pos where Int64(history[q]) == reset { return reset }
            return Int64(history[pos - s])
        }
        var out: [Int] = []
        out.reserveCapacity(spec.heads)
        for n in 2...spec.ngramSize {
            var mixed = shifted(0) &* multipliers[0]
            for q in 1..<n { mixed ^= shifted(q) &* multipliers[q] }
            for h in 0..<spec.headsPerNgram {
                let head = (n - 2) * spec.headsPerNgram + h
                var r = mixed % sizes[head]
                if r < 0 { r += sizes[head] }
                out.append(Int(r + offsets[head]))
            }
        }
        return out
    }

    /// Writes the [embedDim] embeddings of the tokens at `positions` of
    /// `history` to `out` (one row of embedDim per token). The table is not
    /// resident (20 GB on Qwen4): a decode token's 16 rows are cold pages, read from the SSD one fault at a time if
    /// done in order (measured ~9 ms for 2 tokens on M1 Pro), so the rows
    /// are copied concurrently, letting the SSD serve the faults together.
    func embed(history: UnsafePointer<Int32>, positions: Range<Int>, out: UnsafeMutablePointer<Float>) {
        embed([Lookup(history: history, positions: positions, out: out)])
    }

    /// One sequence's part of a lookup: the tokens at `positions` of its
    /// `history`, written to `out` (one row of embedDim per token).
    struct Lookup {
        let history: UnsafePointer<Int32>
        let positions: Range<Int>
        let out: UnsafeMutablePointer<Float>
    }

    /// Looks up several sequences' tokens at once: every row of every
    /// sequence is copied in one concurrent pass, so the cold pages of all
    /// of them are faulted together rather than one sequence after another.
    func embed(_ lookups: [Lookup]) {
        let heads = spec.heads, hd = spec.headDim
        var work: [(dst: UnsafeMutablePointer<Float>, row: Int)] = []
        work.reserveCapacity(lookups.reduce(0) { $0 + $1.positions.count } * heads)
        for l in lookups {
            for (i, pos) in l.positions.enumerated() {
                for (h, r) in rows(history: l.history, pos: pos).enumerated() {
                    work.append((l.out + i * spec.embedDim + h * hd, r))
                }
            }
        }
        // Read only; each destination belongs to one item, each item to one lane.
        nonisolated(unsafe) let items = work
        Self.inLanes(items.count) { range in
            for k in range { self.copyRow(items[k].row, to: items[k].dst) }
        }
        startReadsAhead()
    }

    /// Runs `body` over all of 0 ..< n, in lanes at the same time. Many cold rows are waited for, not computed, and
    /// Dispatch runs no more lanes than there are cores: large n gets threads of its own (2,048 tokens' rows from
    /// the SSD of an M5 Max: ~200 ms with 16, ~110 with 64; more are no faster).
    static func inLanes(_ n: Int, threadsFrom: Int = 2048, _ body: @escaping @Sendable (StrideTo<Int>) -> Void) {
        let lanes = min(n, n >= threadsFrom ? 64 : 32)
        guard n >= threadsFrom else {
            return DispatchQueue.concurrentPerform(iterations: lanes) { body(stride(from: $0, to: n, by: lanes)) }
        }
        let done = DispatchGroup()
        for lane in 0..<lanes {
            done.enter()
            let t = Thread { body(stride(from: lane, to: n, by: lanes)); done.leave() }
            t.qualityOfService = .userInitiated
            t.start()
        }
        done.wait()
    }

    /// Says that the tokens at `range` of `sequence` (from its start) come
    /// in a later step: once the next lookup is done, their rows are read in
    /// the background, so that step finds their pages in memory instead of
    /// waiting for the SSD with the GPU idle (new text on M5 Max: ~64 ms
    /// per 512 tokens). After the lookup, not beside it: both would share
    /// the SSD. Changes no result; call it for one chunk ahead (a row is a
    /// 16 KB page: ~130 MB per 512 tokens).
    func readAhead(_ sequence: [Int], range: Range<Int>) {
        guard !range.isEmpty else { return }
        // With the tokens before it that its first n-grams reach back to
        // (at the start of the sequence there are none, as in `rows`).
        let from = max(0, range.lowerBound - (spec.ngramSize - 1))
        // The first element counts those tokens.
        let part = [Int32(range.lowerBound - from)] + sequence[from..<range.upperBound].map { Int32($0) }
        aheadLock.withLock { ahead.append(part) }
    }

    private func startReadsAhead() {
        let parts = aheadLock.withLock { let a = ahead; ahead = []; return a }
        for part in parts {
            aheadQueue.async { [self] in
                let skip = Int(part[0]), n = part.count - 1 - skip, hd = spec.headDim
                let work = part.withUnsafeBufferPointer { p in
                    (0..<n).flatMap { rows(history: p.baseAddress! + 1, pos: skip + $0) }
                }
                aheadLock.withLock { aheadLog?.append(work) }
                Self.inLanes(work.count) { range in
                    withUnsafeTemporaryAllocation(of: Float.self, capacity: hd) { unused in
                        for k in range { self.copyRow(work[k], to: unused.baseAddress!) }
                    }
                }
            }
        }
    }

    /// Tests: waits for the reads ahead started so far.
    func finishReadsAhead() { aheadQueue.sync {} }

    /// Writes the [embedDim] embedding of the token at `pos` to `out`.
    func embed(history: UnsafePointer<Int32>, pos: Int, out: UnsafeMutablePointer<Float>) {
        let hd = spec.headDim
        for (h, r) in rows(history: history, pos: pos).enumerated() { copyRow(r, to: out + h * hd) }
    }

    /// Copies table row `r` ([headDim], dequantised) to `dst`.
    func copyRow(_ r: Int, to dst: UnsafeMutablePointer<Float>) {
        let hd = spec.headDim
        do {
            // Shards are few: a linear scan from the end is fine.
            guard let sh = shards.last(where: { $0.firstRow <= r }) else { return }
            let local = r - sh.firstRow
            switch sh.dtype {
            case .bf16:
                let src = sh.base.assumingMemoryBound(to: UInt16.self) + local * hd
                for i in 0..<hd { dst[i] = Float(bitPattern: UInt32(src[i]) << 16) }
            case .i8:
                let row = sh.base + local * (sh.scales == nil ? hd + Self.scaleBytes : hd)
                let src = row.assumingMemoryBound(to: Int8.self)
                // Not aligned: rows start anywhere in the file.
                let scale = sh.scales?[local] ?? (row + hd).loadUnaligned(as: Float.self)
                for i in 0..<hd { dst[i] = Float(src[i]) * scale }
            default:
                let src = sh.base.assumingMemoryBound(to: Float.self) + local * hd
                for i in 0..<hd { dst[i] = src[i] }
            }
        }
    }
}

public struct NGramWeights: Sendable {
    public let keyProj, valueProj: GPUTensor
    public let normKey, normQuery, normConv: GPUTensor
    public let conv: GPUTensor   // [streams * hidden, 1, kernel]
    /// The same in 8 bits, for prompt chunks (`numerics.hyperBits`).
    var codes: NGramCodes?

    init(weights w: ModelWeights, prefix p: String, spec g: NGramSpec, hidden: Int, streams: Int) throws {
        let width = streams * hidden
        keyProj = try w.tensor("\(p).key_proj.weight", shape: [width, g.embedDim])
        valueProj = try w.tensor("\(p).value_proj.weight", shape: [hidden, g.embedDim])
        normKey = try w.tensor("\(p).norm_key.weight", shape: [width])
        normQuery = try w.tensor("\(p).norm_query.weight", shape: [width])
        normConv = try w.tensor("\(p).norm_conv.weight", shape: [width])
        conv = try w.tensor("\(p).conv1d.weight", shape: [width, 1, g.convKernel])
        if let context = w.narrowsHyper { codes = try NGramCodes(self, spec: g, hidden: hidden, streams: streams, context: context) }
    }

    init(keyProj: GPUTensor, valueProj: GPUTensor, normKey: GPUTensor, normQuery: GPUTensor, normConv: GPUTensor, conv: GPUTensor) {
        (self.keyProj, self.valueProj, self.normKey, self.normQuery, self.normConv, self.conv) = (keyProj, valueProj, normKey, normQuery, normConv, conv)
    }
}

final class NGramScratch: @unchecked Sendable {
    let embedding: MTLBuffer   // [maxTokens, embedDim], written by the CPU, maybe while earlier layers run
    let key, query, value, gated, gatedNormed, conv: MTLBuffer
    init(context c: MetalContext, spec g: NGramSpec, maxTokens t: Int, hidden: Int, streams: Int, from buffers: BufferSource? = nil) throws {
        let source = buffers ?? c
        embedding = try c.floatBuffer(count: t * g.embedDim)
        key = try source.floatBuffer(count: t * streams * hidden)
        // (Or `ngram_codes`' rows: whole tiles of whole groups.)
        query = try source.floatBuffer(count: max(t * streams * hidden, (max(t, Ops.tensorLinearTile) * (g.embedDim + LinearCodes.group) * 17 + 63) / 64))
        value = try source.floatBuffer(count: t * hidden)
        gated = try source.floatBuffer(count: t * streams * hidden)
        gatedNormed = try source.floatBuffer(count: t * streams * hidden)
        conv = try source.floatBuffer(count: t * streams * hidden)
    }
}

extension Ops {
    /// streams += n-gram injection, from the CPU-written embedding rows.
    func ngramInject(_ enc: MTLComputeCommandEncoder, w: NGramWeights, spec g: NGramSpec, streams x: BufferSlice,
                     tokens n: Int, hidden: Int, count: Int, norm: NormSpec, convIn: BufferSlice, convOut: BufferSlice,
                     scratch s: NGramScratch) throws {
        try ngramInject(enc, w: w, spec: g, streams: x, tokens: n, hidden: hidden, count: count, norm: norm,
                        sequences: [NGramSequence(row: 0, tokens: n, convIn: convIn, convOut: convOut)], scratch: s)
    }

    /// One sequence of a batched n-gram injection: its rows and conv state.
    struct NGramSequence {
        let row, tokens: Int
        let convIn, convOut: BufferSlice
    }

    /// The injection for several sequences' rows side by side (`streams`
    /// and the looked-up embeddings from row 0): everything but the causal
    /// convolution is per row and runs once over all rows; the convolution
    /// runs per sequence with its own state (the same operations per row,
    /// so the same bits).
    func ngramInject(_ enc: MTLComputeCommandEncoder, w: NGramWeights, spec g: NGramSpec, streams x: BufferSlice,
                     tokens n: Int, hidden: Int, count: Int, norm: NormSpec, sequences: [NGramSequence],
                     embeddingRow: Int = 0, scratch s: NGramScratch, keep: BufferSlice? = nil) throws {
        let width = count * hidden
        let inputs = keep ?? BufferSlice(s.gatedNormed)     // the convolution's
        // The CPU lookup fills the rows of every sequence of a step at once
        // (these sequences' from `embeddingRow`).
        let emb = BufferSlice(s.embedding, offset: embeddingRow * g.embedDim * 4)
        try linear(enc, x: emb, weight: w.keyProj, out: BufferSlice(s.gated), rows: n)
        try normRows(enc, x: BufferSlice(s.gated), weight: w.normKey, out: BufferSlice(s.key), rows: n * count,
                     dim: hidden, eps: norm.eps, offset: norm.weightOffset)
        try linear(enc, x: emb, weight: w.valueProj, out: BufferSlice(s.value), rows: n)
        try normRows(enc, x: x, weight: w.normQuery, out: BufferSlice(s.query), rows: n * count, dim: hidden,
                     eps: norm.eps, offset: norm.weightOffset)
        let p = try hybridPipeline("ple_gate")
        enc.setComputePipelineState(p)
        bind(enc, BufferSlice(s.key), 0); bind(enc, BufferSlice(s.query), 1); bind(enc, BufferSlice(s.value), 2)
        bind(enc, BufferSlice(s.gated), 3); set(enc, hyperParams(n, hidden, count), index: 4)
        simdgroups(enc, count, n)
        try normRows(enc, x: BufferSlice(s.gated), weight: w.normConv, out: inputs, rows: n * count,
                     dim: hidden, eps: norm.eps, offset: norm.weightOffset)
        for q in sequences {
            try ngramConvolve(enc, w: w, spec: g, q, inputs: inputs, width: width, scratch: s)
        }
        try addSum(enc, x: x, BufferSlice(s.gated), BufferSlice(s.conv), count: n * width)
    }

    /// One sequence's convolution of the injection (its rows of `inputs`).
    func ngramConvolve(_ enc: MTLComputeCommandEncoder, w: NGramWeights, spec g: NGramSpec, _ q: NGramSequence,
                       inputs: BufferSlice, width: Int, scratch s: NGramScratch) throws {
        try causalConv(enc, x: inputs.advanced(byBytes: q.row * width * 4), weight: w.conv,
                       out: BufferSlice(s.conv, offset: q.row * width * 4), stateIn: q.convIn, stateOut: q.convOut,
                       tokens: q.tokens, channels: width, kernel: g.convKernel, dilation: g.convDilation)
    }
}

// MARK: - Weight bytes read per use (profiling)

func totalBytes(_ ts: [GPUTensor?]) -> Int { ts.compactMap { $0 }.reduce(0) { $0 + $1.byteCount } }

extension HyperWeights {
    var byteCount: Int { totalBytes([norm, down, up, inject]) }
}
extension DeltaNetWeights {
    var byteCount: Int { totalBytes([qkv, z, b, a, conv, aLog, dtBias, norm, out]) }
}
extension AttentionWeights {
    var byteCount: Int {
        totalBytes([q, k, v, o, gate, qNorm, kNorm, qBias, kBias, vBias, oBias, indexQ, indexK, indexQNorm, indexKNorm])
    }
}
extension SwiGLUWeights {
    var byteCount: Int { totalBytes([gate, up, down]) }
}
extension NGramWeights {
    var byteCount: Int { totalBytes([keyProj, valueProj, normKey, normQuery, normConv, conv]) }
}
extension MoEWeights {
    /// Routed expert bytes read for one token: topK experts x (gate, up, down).
    var routedBytesPerToken: Int {
        let perValue: Double
        switch expertFormat {
        case .f32: perValue = 4
        case .bf16: perValue = 2
        case .int4(let g), .fp4(let g): perValue = 0.5 + 2 / Double(g)
        }
        return Int(Double(spec.topK * 3 * router.shape[1] * spec.expertIntermediateSize) * perValue)
    }
    /// Router, shared expert and gate, plus routed experts for `tokens` tokens
    /// (at most every expert once).
    func bytesRead(tokens: Int) -> Int {
        let routed = routedBytesPerToken * min(tokens, max(spec.numRoutedExperts / max(spec.topK, 1), 1))
        return routed + totalBytes([router, bias, sharedGate, shared?.gate, shared?.up, shared?.down])
    }
}
