import Metal

/// Mirrors `HyperTensorParams` in hyper/hyper_tensor.metal.
struct HyperTensorParams { var rows, hidden, streams, write, inject: UInt32; var eps, offset: Float }

/// Hyper-connection reads of prompt chunks on the neural accelerators, in
/// fewer passes over memory (hyper/hyper_tensor.metal).
extension Ops {
    /// `hc_norm_split`'s variant (values of four per thread, 512 threads a
    /// row) for streams of `width` values in all; nil if too wide.
    static func hyperNormValues(width: Int) -> Int? {
        let threads = 512   // kHTThreads
        return [1, 4, 8].first { width / 4 <= threads * $0 }
    }

    func takesTensorHyper(_ w: HyperWeights, rows: Int, hidden: Int, streams n: Int) -> Bool {
        guard hyperKernels == .tensor, n <= 4, hidden % Self.tensorLinearTile == 0,   // kHTStreams
              Self.hyperNormValues(width: n * hidden) != nil,
              w.norm.int4 == nil, w.norm.dtype == .bf16 || w.norm.dtype == .f32,
              usesTensorLinear(w.down, rows: rows), usesTensorLinear(w.up, rows: rows) else { return false }
        guard let i = w.inject else { return true }
        return i.int4 == nil && i.dtype == w.norm.dtype && i.rowStride == n * hidden
    }

    func tensorHyperRead(_ enc: MTLComputeCommandEncoder, w: HyperWeights, streams x: BufferSlice, mixed: BufferSlice,
                         rows: Int, hidden: Int, streams n: Int, norm: NormSpec, scratch s: HyperScratch,
                         injectRow: Int, write y: BufferSlice?) throws {
        let width = n * hidden, rank = w.down.shape[0], format = w.norm.dtype == .bf16 ? "bf16" : "f32"
        let inv = BufferSlice(s.inv, offset: injectRow * n * 4), down = BufferSlice(s.down)
        let p = HyperTensorParams(rows: UInt32(rows), hidden: UInt32(hidden), streams: UInt32(n), write: y == nil ? 0 : 1,
                                  inject: w.inject == nil ? 0 : 1, eps: norm.eps, offset: norm.weightOffset)
        func linear(_ w: GPUTensor) -> LinearParams {
            LinearParams(rows: UInt32(rows), inDim: UInt32(w.shape[1]), outDim: UInt32(w.shape[0]),
                         inStride: UInt32(w.shape[1]), outStride: UInt32(w.shape[0]), wStride: UInt32(w.rowStride),
                         groupShift: UInt32(w.int4?.groupShift ?? 0))
        }
        let normed = try splitRows(rows: rows, inDim: width)
        enc.setComputePipelineState(try pipeline("hc_norm_split_n\(Self.hyperNormValues(width: width)!)_\(format)"))
        bind(enc, x, 0)
        bind(enc, y ?? x, 1)
        bind(enc, BufferSlice(s.inject, offset: injectRow * n * 4), 2)
        enc.setBuffer(w.norm.buffer, offset: w.norm.offset, index: 3)
        let inject = w.inject ?? w.norm
        enc.setBuffer(inject.buffer, offset: inject.offset, index: 4)
        bind(enc, normed.halves, 5)
        bind(enc, normed.scale, 6)
        bind(enc, normed.sums, 7)
        bind(enc, inv, 8)
        set(enc, p, index: 9)
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))

        try tensorProduct(enc, normed, weight: w.down, out: down, params: linear(w.down))
        try scaleSiLU(enc, x: down, scale: 1 / Float(n), count: rows * rank)

        let low = try splitRows(rows: rows, inDim: rank), up = linear(w.up)
        try encodeSplit(enc, x: down, into: low, params: up)
        enc.setComputePipelineState(try pipeline("hc_up_mix_tensor_\(w.up.int4 == nil ? "bf16" : "int4")_\(format)"))
        bind(enc, low.halves, 0)
        enc.setBuffer(w.up.buffer, offset: w.up.offset, index: 1)
        bind(enc, mixed, 2)
        set(enc, up, index: 3)
        _ = bindScales(enc, w.up, index: 4)
        bind(enc, low.scale, 5)
        bind(enc, low.sums, 6)
        bind(enc, x, 7)
        enc.setBuffer(w.norm.buffer, offset: w.norm.offset, index: 8)
        bind(enc, inv, 9)
        set(enc, p, index: 10)
        let tile = Self.tensorLinearTile
        enc.launchThreadgroups(MTLSize(width: hidden / tile, height: (rows + tile - 1) / tile, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32 * n, height: 1, depth: 1))
    }
}
