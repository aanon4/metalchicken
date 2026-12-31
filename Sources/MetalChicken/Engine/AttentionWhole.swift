import Metal

/// General prefill attention over all keys at once (attention/whole.metal).
extension Ops {
    static let wholeKeyAlign = 128   // kQSAWholeKeyAlign
    /// Tokens a pass has room for at least: passes are of nearly equal
    /// size, so each has at least the 8 tokens a tile needs.
    static let wholeMinTokens = 16

    struct QSAWholeParams {
        var tokens, heads, kvHeads, headDim, startPos, ratio, hasIndexer, groups, keyBase, keys, window, sinks: UInt32
        var scale: Float
    }

    /// A chunk of `t` tokens in as few passes of at most `room` as possible,
    /// their sizes at most one apart (so more than room / 2 - 1 each).
    /// With room for whole tiles: passes of whole tiles where the last one is
    /// not too small, as a pass's last tile takes a full one's time.
    static func wholePasses(_ t: Int, room: Int) -> [Range<Int>] {
        let tile = MLAAttention.wholeTileRows, whole = room / tile * tile
        if whole > 0, t > whole, t % whole == 0 || t % whole >= wholeMinTokens {
            return stride(from: 0, to: t, by: whole).map { $0..<min($0 + whole, t) }
        }
        let n = (t + room - 1) / room
        return (0..<n).map { ($0 * t / n)..<(($0 + 1) * t / n) }
    }

    /// Whether a prefill chunk of `n` tokens of one sequence runs these
    /// kernels rather than `qsa_attention_mm`.
    func usesWholeAttention(tokens n: Int) -> Bool {
        attentionWholeFrom > 0 && n >= max(attentionWholeFrom, Self.wholeMinTokens)
    }

    /// `qsaAttention` for such a chunk; the scores live in the split
    /// kernels' partials, in passes of as many tokens as fit there.
    func encodeWholeAttention(_ enc: MTLComputeCommandEncoder, q: BufferSlice, keys: MTLBuffer, values: MTLBuffer,
                              selected: BufferSlice?, out: BufferSlice, tokens n: Int, start: Int,
                              spec a: AttentionSpec, ratio: Int, groups: Int, scores S: MTLBuffer, scoreBytes: Int,
                              picks: MTLBuffer?, maxTokens: Int?, sinks: MTLBuffer?, format: String) throws {
        let heads = a.numHeads, hd = a.headDim, align = Self.wholeKeyAlign, block = AttentionScratch.splitKeys
        let rows = MLAAttention.wholeTileRows, cols = MLAAttention.wholeTileCols
        let ps = try hybridPipeline("qsa_whole_scores_\(format)"), pm = try hybridPipeline("qsa_whole_softmax")
        let po = try hybridPipeline("qsa_whole_output_\(format)")
        let simd = MTLSize(width: 32, height: 1, depth: 1)
        let picks = attentionPickedFrom > 0 && start + n >= attentionPickedFrom && a.slidingWindow == nil && selected != nil && groups > 0
            ? picks : nil
        /// S's keys for the tokens `r` of the chunk.
        func keyRange(_ r: Range<Int>) -> Range<Int> {
            let lo = a.slidingWindow.map { max(0, start + r.lowerBound + 1 - $0) } ?? 0
            return (lo / align * align)..<((start + r.upperBound + block - 1) / block * block)
        }
        var room = min(n, maxTokens ?? n)
        while room > Self.wholeMinTokens,
              Self.wholePasses(n, room: room).contains(where: { $0.count * heads * keyRange($0).count * 4 > scoreBytes }) {
            room = max(Self.wholeMinTokens, room * 7 / 8)
        }
        for r in Self.wholePasses(n, room: room) {
            let g = r.count, k = keyRange(r), t0 = r.lowerBound
            precondition(g >= 8 && g * heads * k.count * 4 <= scoreBytes, "attention scratch too small")
            let p = QSAWholeParams(tokens: UInt32(g), heads: UInt32(heads), kvHeads: UInt32(a.numKVHeads),
                                   headDim: UInt32(hd), startPos: UInt32(start + t0), ratio: UInt32(ratio),
                                   hasIndexer: selected != nil && groups > 0 ? 1 : 0, groups: UInt32(max(groups, 1)),
                                   keyBase: UInt32(k.lowerBound), keys: UInt32(k.count),
                                   window: UInt32(a.slidingWindow ?? 0), sinks: sinks != nil ? 1 : 0,
                                   scale: a.softmaxScale)
            let tiles = (g + rows - 1) / rows
            if let picks, tiles * Self.wholePickWords(keys: k.count) * 4 <= picks.length {
                try encodePickedPass(enc, p, tiles: tiles, q: q.advanced(byBytes: t0 * heads * hd * 4), keys: keys, values: values,
                                     selected: selected!.advanced(byBytes: t0 * groups), out: out.advanced(byBytes: t0 * heads * hd * 4),
                                     scores: S, picks: picks, sinks: sinks, format: format)
                continue
            }
            enc.setComputePipelineState(ps)
            bind(enc, q.advanced(byBytes: t0 * heads * hd * 4), 0)
            bind(enc, BufferSlice(keys), 1); bind(enc, BufferSlice(S), 2)
            set(enc, p, index: 3)
            enc.launchThreadgroups(MTLSize(width: k.count / cols, height: tiles, depth: heads), threadsPerThreadgroup: simd)
            enc.setComputePipelineState(pm)
            bind(enc, selected?.advanced(byBytes: t0 * max(groups, 1)) ?? q, 0)
            bind(enc, BufferSlice(S), 1)
            set(enc, p, index: 2)
            enc.setBuffer(sinks ?? S, offset: 0, index: 3)
            enc.launchThreadgroups(MTLSize(width: g, height: heads, depth: 1), threadsPerThreadgroup: simd)
            enc.setComputePipelineState(po)
            bind(enc, BufferSlice(S), 0); bind(enc, BufferSlice(values), 1)
            bind(enc, out.advanced(byBytes: t0 * heads * hd * 4), 2)
            set(enc, p, index: 3)
            enc.launchThreadgroups(MTLSize(width: (hd + cols - 1) / cols, height: tiles, depth: heads),
                                   threadsPerThreadgroup: simd)
        }
    }

    /// UInt32s of a tile's picks (attention/whole_picked.metal: picks_stride).
    static func wholePickWords(keys: Int) -> Int { 1 + (keys / 8 + 31) / 32 + keys / 8 }

    /// A pass over only the keys its tiles' tokens picked (same bits).
    private func encodePickedPass(_ enc: MTLComputeCommandEncoder, _ p: QSAWholeParams, tiles: Int, q: BufferSlice,
                                  keys: MTLBuffer, values: MTLBuffer, selected: BufferSlice, out: BufferSlice,
                                  scores S: MTLBuffer, picks: MTLBuffer, sinks: MTLBuffer?, format: String) throws {
        let cols = MLAAttention.wholeTileCols, simd = MTLSize(width: 32, height: 1, depth: 1)
        func launch(_ name: String, _ buffers: [BufferSlice], params: Int, _ grid: MTLSize) throws {
            enc.setComputePipelineState(try hybridPipeline(name))
            for (i, b) in buffers.enumerated() { bind(enc, b, i < params ? i : i + 1) }
            set(enc, p, index: params)
            enc.launchThreadgroups(grid, threadsPerThreadgroup: simd)
        }
        let S = BufferSlice(S), picks = BufferSlice(picks), heads = Int(p.heads)
        try launch("qsa_picked_bits", [selected, picks], params: 2, MTLSize(width: (Int(p.keys) / 8 + 31) / 32, height: tiles, depth: 1))
        try launch("qsa_picked_list", [picks], params: 1, MTLSize(width: tiles, height: 1, depth: 1))
        try launch("qsa_picked_scores_\(format)", [q, BufferSlice(keys), S, picks], params: 3,
                   MTLSize(width: Int(p.keys) / cols, height: tiles, depth: heads))
        try launch("qsa_picked_softmax", [selected, S, sinks.map { BufferSlice($0) } ?? S, picks], params: 2,
                   MTLSize(width: Int(p.tokens), height: heads, depth: 1))
        try launch("qsa_picked_output_\(format)", [S, BufferSlice(values), out, picks], params: 3,
                   MTLSize(width: (Int(p.headDim) + cols - 1) / cols, height: tiles, depth: heads))
    }
}
