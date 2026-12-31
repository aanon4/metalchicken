import Metal

/// Mirrors `HyperTensorParams` in hyper/hyper_tensor.metal.
struct HyperTensorParams {
    var rows, hidden, streams, write, inject: UInt32
    var eps, offset: Float
    var mixed: UInt32, splitScale: Float
}

extension Model.Mixer {
    /// Whether everything that reads the block's input reads its split rows.
    func readsOnlySplit(_ ops: Ops, rows: Int) -> Bool {
        switch self {
        case .gatedDeltaNet(let w): ops.readsOnlySplit(w.inputLinears, rows: rows)
        case .attention(let w): ops.readsOnlySplit(w.inputLinears, rows: rows)
        case .deltaProduct, .mamba2, .mla: false
        }
    }
}

extension HybridScratch {
    /// The block input's split rows from `row`: `ready` if the hyper read `hp` of these rows wrote them.
    func inputRows(_ ops: Ops, row: Int, rows: Int, _ hp: HyperWeights?) -> Ops.InputRows? {
        inputSplit.map {
            Ops.InputRows(split: $0.from(row),
                          ready: hp.map { ops.writesSplit($0, rows: rows, hidden: hidden, streams: streamCount) } ?? false,
                          power: hp.map { $0.rowPower(offset: normOffset, hidden: hidden) } ?? 0)
        }
    }

    /// What a run's hyper read is to write beside `mixed`, or instead of it if
    /// everything in the block reads only split rows (`onlySplit`, given its operations and rows).
    func hyperSplit(_ run: Batch.Run, _ hp: HyperWeights, onlySplit: (Ops, Int) -> Bool) -> HyperSplit? {
        guard let input = inputRows(run.ops, row: run.row0, rows: run.tokens, hp), input.ready else { return nil }
        return HyperSplit(rows: input.split, float: !onlySplit(run.ops, run.tokens))
    }
}

/// Where a hyper-connection read writes the block's input as split rows, and
/// whether something needs it in float32 too.
struct HyperSplit { let rows: Ops.SplitRows; var float = true }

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

    /// Whether such a read can write its result as split rows: the values' bound
    /// gives every row the same power of two, so no row has to be seen whole first.
    func writesSplit(_ w: HyperWeights, rows: Int, hidden: Int, streams n: Int) -> Bool {
        takesTensorHyper(w, rows: rows, hidden: hidden, streams: n) && w.largestNorm != nil
    }

    /// 2^(14 - exponent of the bound), as `xt_scale`, for values of at most
    /// `weight` times an RMS-normed row's of `dim` (whose largest is sqrt(dim)).
    static func boundScale(weight: Float, dim: Int) -> Float {
        let bound = weight * Float(dim).squareRoot()
        return bound > 0 && bound.isFinite ? Float(sign: .plus, exponent: 14 - Int(bound.exponent), significand: 1) : 1
    }

    func tensorHyperRead(_ enc: MTLComputeCommandEncoder, w: HyperWeights, streams x: BufferSlice, mixed: BufferSlice,
                         rows: Int, hidden: Int, streams n: Int, norm: NormSpec, scratch s: HyperScratch,
                         injectRow: Int, write y: BufferSlice?, split: HyperSplit? = nil) throws {
        let width = n * hidden, rank = w.down.shape[0], format = w.norm.dtype == .bf16 ? "bf16" : "f32"
        let down = BufferSlice(s.down)
        let largest = split == nil ? nil : w.largestNorm
        precondition(split == nil || largest != nil, "split rows without a bound")
        let p = HyperTensorParams(rows: UInt32(rows), hidden: UInt32(hidden), streams: UInt32(n), write: y == nil ? 0 : 1,
                                  inject: w.inject == nil ? 0 : 1, eps: norm.eps, offset: norm.weightOffset, mixed: split?.float == false ? 0 : 1,
                                  splitScale: largest.map { Self.boundScale(weight: $0 + abs(norm.weightOffset), dim: hidden) } ?? 0)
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
        set(enc, p, index: 8)
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))

        try tensorProduct(enc, normed, weight: w.down, out: down, params: linear(w.down))

        // Rows of their own: the mix still reads the normed ones.
        guard let low = s.low else { preconditionFailure("a rank of whole tiles") }
        let up = linear(w.up)
        enc.setComputePipelineState(try pipeline("hc_silu_split"))
        for (i, b) in [down, low.halves, low.scale, low.sums].enumerated() { bind(enc, b, i) }
        set(enc, UInt32(rank), index: 4)
        set(enc, 1 / Float(n), index: 5)
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.setComputePipelineState(try pipeline("hc_up_mix_tensor_bf16"))
        bind(enc, low.halves, 0)
        enc.setBuffer(w.up.buffer, offset: w.up.offset, index: 1)
        bind(enc, mixed, 2)
        set(enc, up, index: 3)
        _ = bindScales(enc, w.up, index: 4)
        bind(enc, low.scale, 5)
        bind(enc, low.sums, 6)
        bind(enc, normed.halves, 7)
        bind(enc, normed.scale, 8)
        set(enc, p, index: 9)
        for (i, b) in [split?.rows.halves, split?.rows.scale, split?.rows.sums].enumerated() { bind(enc, b ?? mixed, 10 + i) }
        let tile = Self.tensorLinearTile
        enc.launchThreadgroups(MTLSize(width: hidden / tile, height: (rows + tile - 1) / tile, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32 * n, height: 1, depth: 1))
    }
}

/// Mirrors `HyperInt8Params` in hyper/hyper_int8.metal.
private struct HyperInt8Params {
    var rows, hidden, streams, rank, write, inject: UInt32
    var eps, offset: Float
    var mixed: UInt32, splitScale: Float
}

/// The same in 8 bits (hyper/hyper_int8.metal), over streams in BF16 (`HybridScratch.streams16`).
extension Ops {
    /// Whether such a read of a prompt chunk does so. A step asks once for a run's rows: all its reads must agree.
    func takesInt8Hyper(_ w: HyperWeights, rows: Int, hidden: Int, streams n: Int) -> Bool {
        w.codes != nil && hidden % HyperCodes.group == 0 && takesTensorHyper(w, rows: rows, hidden: hidden, streams: n)
    }

    /// `hyperRead` over BF16 streams. `sum`: the last block's output as its experts' rows, instead of `write`.
    func int8HyperRead(_ enc: MTLComputeCommandEncoder, w: HyperWeights, streams x: BufferSlice, mixed: BufferSlice, rows: Int,
                       hidden: Int, streams n: Int, norm: NormSpec, scratch s: HyperScratch, injectRow: Int, write y: BufferSlice?,
                       sum: ExpertSum? = nil, split: HyperSplit?) throws {
        guard let weights = w.codes else { preconditionFailure("hyper-connections without weights in 8 bits") }
        let width = n * hidden, rank = w.down.shape[0], tile = Self.tensorLinearTile, held = max(rows, tile)
        let largest = split == nil ? nil : w.largestNorm
        precondition(split == nil || largest != nil, "split rows without a bound")
        let p = HyperInt8Params(rows: UInt32(rows), hidden: UInt32(hidden), streams: UInt32(n), rank: UInt32(rank), write: y == nil && sum == nil ? 0 : 1,
                                inject: w.inject == nil ? 0 : 1, eps: norm.eps, offset: norm.weightOffset, mixed: split?.float == false ? 0 : 1,
                                splitScale: largest.map { Self.boundScale(weight: $0 + abs(norm.weightOffset), dim: hidden) } ?? 0)
        let codes = BufferSlice(s.xn), scales = codes.advanced(byBytes: held * width)
        let low = BufferSlice(s.up), lowScales = low.advanced(byBytes: held * rank)
        let logits = BufferSlice(s.inject, offset: injectRow * n * 4), rowTiles = (rows + tile - 1) / tile

        enc.setComputePipelineState(try pipeline("hc_norm_\(sum == nil ? "int8" : "experts")_n\(Self.hyperNormValues(width: width)!)"))
        let wi = w.inject ?? w.norm
        for (i, b) in [x, sum.map { BufferSlice($0.codes) } ?? y ?? x, logits, BufferSlice(w.norm.buffer, offset: w.norm.offset),
                       BufferSlice(wi.buffer, offset: wi.offset), codes, scales].enumerated() { bind(enc, b, i) }
        set(enc, p, index: 7)
        if let sum {
            for (i, b) in [sum.scales, sum.slotRow, sum.weights, sum.sharedGate].enumerated() { bind(enc, BufferSlice(b), 8 + i) }
            set(enc, sum.slots, index: 12)
        }
        enc.launchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))

        // By the sequences' class of rows: another number of runs gives other bits.
        let runs = tensorLinearOneRunFrom > 0 && linearClass(rows: rows).tensorRows * rank >= tensorLinearOneRunFrom ? 1 : 4
        enc.setComputePipelineState(try pipeline("hc_down_int8_r\(runs)"))
        for (i, b) in [codes, scales, BufferSlice(weights.down.codes), BufferSlice(weights.down.scales), low, lowScales].enumerated() { bind(enc, b, i) }
        set(enc, p, index: 6)
        enc.launchThreadgroups(MTLSize(width: rank / tile, height: rowTiles, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32 * runs, height: 1, depth: 1))

        enc.setComputePipelineState(try pipeline("hc_up_mix_int8"))
        for (i, b) in [low, lowScales, BufferSlice(weights.up.codes), BufferSlice(weights.up.scales), codes, scales, mixed,
                       split?.rows.halves ?? mixed, split?.rows.scale ?? mixed, split?.rows.sums ?? mixed].enumerated() { bind(enc, b, i) }
        set(enc, p, index: 10)
        enc.launchThreadgroups(MTLSize(width: hidden / tile, height: rowTiles, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32 * n, height: 1, depth: 1))
    }

    /// Rows of streams, `count` values, from float32 to BF16, or back.
    func narrowStreams(_ enc: MTLComputeCommandEncoder, _ x: BufferSlice, to y: BufferSlice, count: Int) throws {
        try convertStreams(enc, "hc_to_bf16", x, y, count)
    }
    func widenStreams(_ enc: MTLComputeCommandEncoder, _ x: BufferSlice, to y: BufferSlice, count: Int) throws {
        try convertStreams(enc, "hc_from_bf16", x, y, count)
    }
    private func convertStreams(_ enc: MTLComputeCommandEncoder, _ kernel: String, _ x: BufferSlice, _ y: BufferSlice, _ count: Int) throws {
        let p = try pipeline(kernel)
        enc.setComputePipelineState(p)
        bind(enc, x, 0)
        bind(enc, y, 1)
        grid(enc, p, count)
    }
}
