import Metal

/// Linears of decode-sized steps on the GPU's neural accelerators, with
/// float32 accuracy (core/linear_decode.metal, hyper/hyper_decode.metal,
/// include/decode.h): 8 rows take about the time of one. A row's bits do not
/// depend on how many rows a step has, so steps that check drafts still give
/// the tokens of one token at a time.
extension Ops {
    /// kDecodeRuns in include/decode.h: runs of k per tile.
    static let decodeRuns = 16
    /// Rows of a tile of the hyper-connections' kernels, and of the linears' with two products per activation ...
    static let decodeTileRows = 8
    /// ... or as many as `numerics.decodeHalves` lets the linears have (kDecodeTileRows in include/decode.h).
    private var linearTileRows: Int { 16 / context.tuning.numerics.decodeProducts }
    /// Outputs from which these kernels are used (fewer do not fill the GPU:
    /// `linear_wide` is faster).
    static let decodeMinOutputs = 64

    /// Mirrors `DecodePowers`.
    struct DecodePowers { var weights: Float, second: Float = 1, rows: Float }

    /// Whether decode-sized linears of this weight run `linear_decode`.
    func takesDecodeLinear(_ w: GPUTensor) -> Bool {
        switch decodeKernels {
        case .reference, .fast: false
        case .tensor: takesTensorLinear(w) && w.shape[0] >= Self.decodeMinOutputs && context.hasDecodeLayout
        }
    }

    private func groups(_ outputs: Int, rows: Int, of tile: Int = Ops.decodeTileRows) -> MTLSize {
        MTLSize(width: (outputs + Self.tensorLinearTile - 1) / Self.tensorLinearTile,
                height: (rows + tile - 1) / tile, depth: 1)
    }
    /// Which kernel (the kinds of tiles in include/decode.h: the same bits), and its threads: tiles of more than 8 rows have kernels of their own.
    private func tile(rows: Int, ready: Bool) -> (kernel: String, threads: MTLSize) {
        if ready { return ("_ready", MTLSize(width: 16 * Self.decodeRuns, height: 1, depth: 1)) }
        return (linearTileRows == 16 && rows > 8 ? "_two" : "", MTLSize(width: 32 * Self.decodeRuns, height: 1, depth: 1))
    }

    /// Rows prepared once for all decode linears that read them: halves after a power of two per run of k, and the powers' inverses.
    struct DecodeRows {
        let halves, undo: BufferSlice
    }

    /// Prepares x's rows (a launch; in the model's `tensorScratch`: until the next call) if the decode linears among `weights`
    /// gain by it, else nil: then each tile sees to its own. The bits are the same.
    func decodeRows(_ enc: MTLComputeCommandEncoder, x: BufferSlice, rows: Int, for weights: [GPUTensor?], power: Float = 0,
                    inStride: Int? = nil) throws -> DecodeRows? {
        guard linearTileRows == 16, rows >= max(decodeRowsFrom.rows, 1) else { return nil }
        let readers = weights.compactMap { $0 }.filter { linearKernel($0, rows: rows) == .decode }
        guard let inDim = readers.first?.shape[1], readers.reduce(0, { $0 + $1.shape[0] }) >= decodeRowsFrom.outputs else { return nil }
        precondition(readers.allSatisfy { $0.shape[1] == inDim }, "products over one input")
        let halves = BufferSlice(try tensorScratch(bytes: rows * (inDim * 2 + Self.decodeRuns * 4)))
        let r = DecodeRows(halves: halves, undo: halves.advanced(byBytes: rows * inDim * 2))
        enc.setComputePipelineState(try pipeline("linear_decode_rows"))
        bind(enc, x, 0); bind(enc, r.halves, 1); bind(enc, r.undo, 2)
        let n = UInt32(inDim)
        set(enc, LinearParams(rows: UInt32(rows), inDim: n, outDim: n, inStride: UInt32(inStride ?? inDim), outStride: n, wStride: n, groupShift: 0), index: 3)
        set(enc, power, index: 4)
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32 * Self.decodeRuns, height: 1, depth: 1))
        return r
    }

    /// y = x w^T. `power`: a power of two that suits every row of x (`boundScale`); 0: measured. Without `ready` rows
    /// it prepares them itself, where that pays and the launch need not be a single one (in a lane).
    func decodeLinear(_ enc: MTLComputeCommandEncoder, x: BufferSlice, weight w: GPUTensor, out: BufferSlice, params p: LinearParams,
                      power: Float, ready: DecodeRows? = nil) throws {
        let ready = try ready ?? (Overlap.stage == nil ? decodeRows(enc, x: x, rows: Int(p.rows), for: [w], power: power, inStride: Int(p.inStride)) : nil)
        let tile = tile(rows: Int(p.rows), ready: ready != nil)
        enc.setComputePipelineState(try weightPipeline("linear_decode\(tile.kernel)", w))
        bind(enc, ready?.halves ?? x, 0)
        if let ready { bind(enc, ready.undo, 6) }
        enc.setBuffer(w.buffer, offset: w.offset, index: 1)
        bind(enc, out, 2)
        set(enc, p, index: 3)
        _ = bindScales(enc, w, index: 4)
        set(enc, DecodePowers(weights: w.decodePower, rows: power), index: 5)
        enc.launchThreadgroups(groups(Int(p.outDim), rows: Int(p.rows), of: linearTileRows), threadsPerThreadgroup: tile.threads)
    }

    /// out = act(x gate^T) * (x up^T) in one launch, the bits of three.
    func decodeSwiGLU(_ enc: MTLComputeCommandEncoder, x: BufferSlice, gate: GPUTensor, up: GPUTensor, out: BufferSlice, rows: Int,
                      activation: Activation, power: Float, ready: DecodeRows? = nil) throws {
        precondition(gate.shape == up.shape && gate.dtype == up.dtype && gate.rowStride == up.rowStride && gate.int4?.groupSize == up.int4?.groupSize,
                     "unsupported fused SwiGLU")
        let n = UInt32(gate.shape[1]), m = UInt32(gate.shape[0])
        let ready = try ready ?? (Overlap.stage == nil ? decodeRows(enc, x: x, rows: rows, for: [gate, up], power: power) : nil)
        let tile = tile(rows: rows, ready: ready != nil)
        enc.setComputePipelineState(try weightPipeline("linear_decode_swiglu\(tile.kernel)", gate))
        bind(enc, ready?.halves ?? x, 0)
        if let ready { bind(enc, ready.undo, 8) }
        enc.setBuffer(gate.buffer, offset: gate.offset, index: 1)
        enc.setBuffer(up.buffer, offset: up.offset, index: 2)
        bind(enc, out, 3)
        let shift = bindScales(enc, gate, index: 5)
        _ = bindScales(enc, up, index: 6)
        set(enc, LinearParams(rows: UInt32(rows), inDim: n, outDim: m, inStride: n, outStride: m, wStride: UInt32(gate.rowStride),
                              groupShift: shift, activation: activation.kernelCode), index: 4)
        set(enc, DecodePowers(weights: gate.decodePower, second: up.decodePower, rows: power), index: 7)
        enc.launchThreadgroups(groups(Int(m), rows: rows, of: linearTileRows), threadsPerThreadgroup: tile.threads)
    }

    /// Whether a hyper-connection read of `rows` rows runs its projections on these kernels. In 8 bits any number
    /// does that is not a prompt chunk's (`takesInt8Hyper`): the other kernels read the weights in 16.
    func takesDecodeHyper(_ w: HyperWeights, rows: Int, hidden: Int, streams n: Int) -> Bool {
        guard n <= Self.hyperDecodeStreams, hidden % Self.tensorLinearTile == 0, Self.decodeNormValues(hidden) != nil,
              [w.down, w.up].allSatisfy({ linearKernel($0, rows: rows) == .decode || w.codesInSteps(hidden) != nil && fastLinear && takesDecodeLinear($0) }),
              w.norm.int4 == nil, w.norm.dtype == .bf16 || w.norm.dtype == .f32 else { return false }
        guard let i = w.inject else { return true }
        return i.int4 == nil && i.dtype == w.norm.dtype && i.rowStride == n * hidden
    }

    /// `hc_norm_decode`'s variant (values of four per thread); nil if too wide.
    static func decodeNormValues(_ hidden: Int) -> Int? { [1, 2, 4, 8].first { hidden / 4 <= hyperNormThreads * $0 } }

    /// Mirrors `HyperDecodeParams`.
    private struct HyperDecodeParams {
        var rows, hidden, streams, write, inject: UInt32
        var eps, offset, scale: Float
    }
    /// kHDThreads and kHDRuns in hyper/hyper_decode.metal.
    static let hyperNormThreads = 256, hyperDownRuns = 4
    /// Streams these kernels take at most.
    static let hyperDecodeStreams = 4

    /// A hyper-connection read (`hyperRead`): norm and inject logits by stream beside the
    /// down projection of each stream, not normed yet; then the rest, and the [write].
    func decodeHyperRead(_ enc: MTLComputeCommandEncoder, w: HyperWeights, streams x: BufferSlice, mixed: BufferSlice, rows: Int,
                         hidden: Int, streams n: Int, norm: NormSpec, scratch s: HyperScratch, inject: BufferSlice, write y: BufferSlice?) throws {
        func params(_ w: GPUTensor) -> LinearParams {
            LinearParams(rows: UInt32(rows), inDim: UInt32(w.shape[1]), outDim: UInt32(w.shape[0]), inStride: UInt32(w.shape[1]),
                         outStride: UInt32(w.shape[0]), wStride: UInt32(w.rowStride), groupShift: UInt32(w.int4?.groupShift ?? 0))
        }
        guard let down = s.downParts else { preconditionFailure("a rank of whole tiles") }
        let p = HyperDecodeParams(rows: UInt32(rows), hidden: UInt32(hidden), streams: UInt32(n), write: y == nil ? 0 : 1,
                                  inject: w.inject == nil ? 0 : 1, eps: norm.eps, offset: norm.weightOffset, scale: 1 / Float(n))
        let format = w.norm.dtype == .f32 ? "f32" : "bf16"
        let codes = w.codesInSteps(hidden)
        func weight(_ kernel: String, _ w: GPUTensor, _ c: HyperCodes?, at index: Int, scales: Int) throws {
            enc.setComputePipelineState(try c == nil ? weightPipeline("\(kernel)_\(format)", w) : pipeline("\(kernel)_bf16_int8"))
            enc.setBuffer(c?.codes ?? w.buffer, offset: c == nil ? w.offset : 0, index: index)
            if let c { enc.setBuffer(c.scales, offset: 0, index: scales) } else { _ = bindScales(enc, w, index: scales) }
        }
        let norms = { [self] in
            enc.setComputePipelineState(try weightPipeline("hc_norm_decode_n\(Self.decodeNormValues(hidden)!)", w.norm))
            bind(enc, x, 0)
            bind(enc, y ?? x, 1)
            bind(enc, inject, 2)
            enc.setBuffer(w.norm.buffer, offset: w.norm.offset, index: 3)
            let wi = w.inject ?? w.norm
            enc.setBuffer(wi.buffer, offset: wi.offset, index: 4)
            bind(enc, BufferSlice(s.injectParts), 5)
            set(enc, p, index: 6)
            enc.launchThreadgroups(MTLSize(width: n, height: rows, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: Self.hyperNormThreads, height: 1, depth: 1))
        }
        let downs = { [self] in
            try weight("hc_down_decode", w.down, codes?.down, at: 1, scales: 4)
            bind(enc, x, 0)
            bind(enc, BufferSlice(down), 2)
            set(enc, params(w.down), index: 3)
            set(enc, DecodePowers(weights: w.down.decodePower, rows: 0), index: 5)
            bind(enc, y ?? x, 6)
            bind(enc, inject, 7)
            enc.setBuffer(w.norm.buffer, offset: w.norm.offset, index: 8)
            set(enc, p, index: 9)
            let tiles = groups(w.down.shape[0], rows: rows)
            enc.launchThreadgroups(MTLSize(width: tiles.width, height: n, depth: tiles.height),
                                   threadsPerThreadgroup: MTLSize(width: 32 * Self.hyperDownRuns, height: 1, depth: 1))
        }
        try enc.launchLanes([downs], [norms])       // the long one first

        try weight("hc_up_mix_decode", w.up, codes?.up, at: 1, scales: 6)
        bind(enc, BufferSlice(down), 0)
        bind(enc, y ?? x, 2)
        bind(enc, mixed, 3)
        set(enc, params(w.up), index: 4)
        set(enc, p, index: 5)
        set(enc, DecodePowers(weights: w.up.decodePower, rows: 0), index: 7)
        bind(enc, BufferSlice(s.injectParts), 8)
        bind(enc, inject, 9)
        bind(enc, x, 10)
        enc.setBuffer(w.norm.buffer, offset: w.norm.offset, index: 11)
        enc.launchThreadgroups(groups(hidden, rows: rows), threadsPerThreadgroup: MTLSize(width: 64 * n, height: 1, depth: 1))
    }
}

extension GPUTensor {
    /// An int4 matrix's power of two for these kernels: brings its largest
    /// scale to [2^11, 2^12), so that |q * scale| stays below half's 2^15 (1 for floats).
    var decodePower: Float {
        guard let q = int4 else { return 1 }
        let m = q.largest.value
        guard m > 0, m.isFinite else { return 1 }
        return Float(sign: .plus, exponent: min(max(11 - Int(m.exponent), -60), 60), significand: 1)
    }

    /// The largest magnitude of a matrix's BF16 scales, read by the CPU when
    /// first asked for (Qwen4: 110 MB in all); views share their matrix's.
    final class LargestScale: @unchecked Sendable {
        private let scales: BufferSlice, count: Int
        private let lock = NSLock()
        private var known: Float?
        init(_ scales: BufferSlice, count: Int) { (self.scales, self.count) = (scales, count) }

        var value: Float {
            lock.withLock {
                if let known { return known }
                let p = (scales.buffer.contents() + scales.offset).bindMemory(to: UInt16.self, capacity: count)
                // BF16 magnitudes order as integers.
                var m = SIMD16<UInt16>(repeating: 0), rest: UInt16 = 0, i = 0
                let mask = SIMD16<UInt16>(repeating: 0x7FFF)
                while i + 16 <= count {
                    m = pointwiseMax(m, UnsafeRawPointer(p + i).loadUnaligned(as: SIMD16<UInt16>.self) & mask)
                    i += 16
                }
                while i < count { rest = max(rest, p[i] & 0x7FFF); i += 1 }
                let v = Float(bitPattern: UInt32(max(rest, m.max())) << 16)
                known = v
                return v
            }
        }
    }
}
