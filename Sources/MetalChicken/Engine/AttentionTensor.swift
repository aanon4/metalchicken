import Metal

/// General attention of prompt chunks on the neural accelerators
/// (attention/attend_tensor.metal, attention/attend_int8.metal).
extension Ops {
    static let attendRows = 32, attendBlock = 4   // kAttendRows, kAttendBlock

    struct AttendParams {
        var tokens, heads, kvHeads, headDim, startPos, hasIndexer, groups, tileTokens, listStride, window, sinks: UInt32
        var scale: Float
        var halves: UInt32 = 0
    }

    /// Tokens per tile, if the kernel takes this shape: at most 32 rows with
    /// all query heads of a KV head; with an indexer (groups of `ratio`
    /// keys) a bit for each beside a block's number.
    static func attendTileTokens(_ a: AttentionSpec, ratio: Int?, rows: Int = attendRows) -> Int? {
        guard [64, 128, 256].contains(a.headDim), a.numKVHeads > 0, a.numHeads % a.numKVHeads == 0 else { return nil }
        let t = rows / (a.numHeads / a.numKVHeads)
        guard let ratio else { return t > 0 ? t : nil }
        return t > 0 && ratio == attendBlock ? min(t, 8) : nil
    }

    /// Tokens per tile of 16 rows (attention/attend_int8), where that is fewer: nil where chunks never take them.
    static func smallTileTokens(_ a: AttentionSpec, _ c: MetalContext) -> Int? {
        let n = c.tuning.numerics
        guard n.attentionSmallTilesFrom > 0, n.int8Attention, let r = a.indexer?.compressRatio, let t = attendTileTokens(a, ratio: r, rows: 16),
              let wide = attendTileTokens(a, ratio: r), t < wide else { return nil }
        return t
    }

    /// UInt32s of the tiles' block lists.
    static func attendWords(tokens: Int, tile: Int, positions: Int) -> Int {
        (tokens + tile - 1) / tile * (positions / attendBlock + 2)
    }

    /// The kernels such a chunk runs (`Model.prepareKernels`).
    static func attendPipelines(_ a: AttentionSpec, format: AttentionCache.Format, small: Bool = false) -> [String] {
        (a.indexer.map { ["qsa_tile_blocks_bits"] + (chunkIndexerDims.contains($0.headDim) ? ["qsa_index_scores_d\($0.headDim)"] : []) } ?? [])
            + (format == .codes ? ["scatter_codes_d\(a.headDim)"] : ["linear_split_rows"]) + [attendKernel(a, format)]
            + (small ? [attendKernel(a, format, small: true)] : [])
    }
    private static func attendKernel(_ a: AttentionSpec, _ format: AttentionCache.Format, small: Bool = false) -> String {
        switch format {
        case .floats: "qsa_attend_d\(a.headDim)_f32"
        case .split: "qsa_attend_d\(a.headDim)_split"
        case .codes: "qsa_attend_int8_\(small ? "small_" : "")d\(a.headDim)"
        }
    }

    /// Whether this shape's prompt chunks may run on the accelerators.
    static func hasTensorAttention(_ a: AttentionSpec, _ c: MetalContext) -> Bool {
        c.tuning.numerics.attentionTensorFrom > 0 && c.tuning.numerics.tensorHalves == 1
            && attendTileTokens(a, ratio: a.indexer?.compressRatio) != nil && c.hasAttendLayout
    }

    /// Whether a chunk of `n` tokens of one sequence does: by its own tokens
    /// only. `ratio`: the indexer's, nil without a selection.
    func usesTensorAttention(_ a: AttentionSpec, tokens n: Int, ratio: Int?, scratch s: AttentionScratch) -> Bool {
        attentionTensorFrom > 0 && n >= max(attentionTensorFrom, matmulMinRows) && (ratio == nil || s.tileBlocks != nil)
            && Self.attendTileTokens(a, ratio: ratio) != nil && Self.hasTensorAttention(a, context)
    }

    /// `qsaAttention` for such a chunk. `split`: q in 16 bits, or for a cache of codes in 8 (`AttentionScratch.qSplit`).
    /// `bits`: `selected` is from `pickGroups`. `halves`: what `out` gets.
    func encodeTensorAttention(_ enc: MTLComputeCommandEncoder, q: BufferSlice, keys: MTLBuffer, values: MTLBuffer,
                               selected: BufferSlice?, out: BufferSlice, tokens n: Int, start: Int, spec a: AttentionSpec,
                               groups: Int, blocks: MTLBuffer?, sinks: MTLBuffer?,
                               split: SplitRows? = nil, format: AttentionCache.Format = .floats, scales: MTLBuffer? = nil,
                               bits: Bool = false, halves narrow: Bool = false) throws {
        // Tiles by the model, not by whether this chunk had to choose: a row's bits go by its tile.
        let hd = a.headDim, few = format == .codes && start + n >= context.tuning.numerics.attentionSmallTilesFrom ? Self.smallTileTokens(a, context) : nil
        let tile = few ?? Self.attendTileTokens(a, ratio: a.indexer == nil ? nil : Self.attendBlock)!
        let tiles = (n + tile - 1) / tile, stride = (start + n) / Self.attendBlock + 2
        var p = AttendParams(tokens: UInt32(n), heads: UInt32(a.numHeads), kvHeads: UInt32(a.numKVHeads), headDim: UInt32(hd),
                             startPos: UInt32(start), hasIndexer: selected == nil ? 0 : 1, groups: UInt32(max(groups, 1)),
                             tileTokens: UInt32(tile), listStride: UInt32(stride), window: UInt32(a.slidingWindow ?? 0),
                             sinks: sinks == nil ? 0 : 1, scale: a.softmaxScale, halves: narrow ? 1 : 0)
        precondition(!narrow || format == .codes, "only attend_int8 writes halves")
        let halves = try split ?? splitRows(rows: n * a.numHeads, inDim: hd)
        if split == nil, format == .codes {
            try storeCodes(enc, q, headDim: hd, heads: a.numHeads, rows: n, scaleStride: 1, targets: [(0, n, halves.halves, halves.scale)])
        } else if split == nil {
            try encodeSplit(enc, x: q, into: halves, rows: n * a.numHeads, width: hd)
        }
        if let selected {
            precondition(blocks.map { tiles * stride * 4 <= $0.length } ?? false, "attention scratch too small")
            enc.setComputePipelineState(try hybridPipeline(bits ? "qsa_tile_blocks_bits" : "qsa_tile_blocks"))
            if bits { p.groups = UInt32(Self.pickStride(groups) / 32) }
            bind(enc, selected, 0)
            enc.setBuffer(blocks, offset: 0, index: 1)
            set(enc, p, index: 2)
            enc.launchThreadgroups(MTLSize(width: tiles, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        enc.setComputePipelineState(try hybridPipeline(Self.attendKernel(a, format, small: few != nil)))
        bind(enc, halves.halves, 0)
        enc.setBuffer(keys, offset: 0, index: 1)
        enc.setBuffer(values, offset: 0, index: 2)
        bind(enc, out, 3)
        set(enc, p, index: 4)
        enc.setBuffer(selected == nil ? keys : blocks, offset: 0, index: 5)
        enc.setBuffer(sinks ?? keys, offset: 0, index: 6)
        bind(enc, halves.scale, 7)
        if format == .codes { enc.setBuffer(scales!, offset: 0, index: 8) }
        enc.launchThreadgroups(MTLSize(width: a.numKVHeads, height: tiles, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: hd, height: 1, depth: 1))
    }
}
