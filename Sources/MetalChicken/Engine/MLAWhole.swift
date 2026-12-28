import Metal

/// Prefill attention over all keys at once (mla/attention_whole.metal).
extension MLAAttention {
    static let wholeTileRows = 32, wholeTileCols = 32   // 8 x kWholeRows / kWholeCols

    /// Tokens a pass has room for at least; a chunk's passes are of equal
    /// size, so each has at least 4 tokens (8 rows with 2 heads).
    static let wholeMinTokens = 8

    struct WholeParams {
        var tokens, heads, kvLora, rope, entryWidth, qkHead, nope, keys: UInt32
        var scale: Float
    }

    /// Whether a sequence with `tokens` rows in the step runs the whole-key
    /// kernels: by its own tokens only, so batched sequences keep their bits.
    func usesWhole(tokens: Int, heads h: Int) -> Bool {
        fastKernels && wholeFrom > 0 && tokens >= max(wholeFrom, Self.wholeMinTokens) && h >= 2
            && spec.kvLoraRank % 8 == 0 && spec.qkRopeHeadDim % 8 == 0
    }

    /// Attention of `t` tokens from position `start` into `out` [t, h, kvLora].
    /// The scores [tokens x h, keys] live in the split kernels' partials, in
    /// passes of as many tokens as fit there (`scratch.wholeTokens` at most).
    func encodeWhole(_ enc: MTLComputeCommandEncoder, ops: Ops, tokens t: Int, start: Int, heads h: Int,
                     qAbs: BufferSlice, q: BufferSlice, cache: MTLBuffer, positions: BufferSlice,
                     out: BufferSlice, scratch: MLAScratch) throws {
        let m = spec, block = Self.splitKeys
        let scores = try ops.pipeline("mla_whole_scores"), softmax = try ops.pipeline("mla_whole_softmax")
        let output = try ops.pipeline("mla_whole_output")
        let simd = MTLSize(width: 32, height: 1, depth: 1), S = BufferSlice(scratch.partO)
        let maxKeys = (start + t + block - 1) / block * block
        let room = min(scratch.partO.length / (h * maxKeys * 4), scratch.wholeTokens ?? t)
        precondition(room >= Self.wholeMinTokens, "attention scratch too small")
        let passes = (t + room - 1) / room, pass = (t + passes - 1) / passes
        for t0 in stride(from: 0, to: t, by: pass) {
            let g = min(pass, t - t0), rows = g * h
            let keys = (start + t0 + g + block - 1) / block * block
            let p = WholeParams(tokens: UInt32(g), heads: UInt32(h), kvLora: UInt32(m.kvLoraRank),
                                rope: UInt32(m.qkRopeHeadDim), entryWidth: UInt32(m.kvCacheEntryWidth),
                                qkHead: UInt32(m.qkHeadDim), nope: UInt32(m.qkNopeHeadDim), keys: UInt32(keys),
                                scale: m.softmaxScale)
            let pos = positions.advanced(byBytes: t0 * 4)
            let rowTiles = (rows + Self.wholeTileRows - 1) / Self.wholeTileRows
            enc.setComputePipelineState(scores)
            ops.bind(enc, qAbs.advanced(byBytes: t0 * h * m.kvLoraRank * 4), 0)
            ops.bind(enc, q.advanced(byBytes: t0 * h * m.qkHeadDim * 4), 1)
            enc.setBuffer(cache, offset: 0, index: 2)
            ops.bind(enc, pos, 3)
            ops.bind(enc, S, 4)
            ops.set(enc, p, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: keys / Self.wholeTileCols, height: rowTiles, depth: 1),
                                     threadsPerThreadgroup: simd)
            enc.setComputePipelineState(softmax)
            ops.bind(enc, pos, 0)
            ops.bind(enc, S, 1)
            ops.set(enc, p, index: 2)
            enc.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: simd)
            enc.setComputePipelineState(output)
            ops.bind(enc, S, 0)
            enc.setBuffer(cache, offset: 0, index: 1)
            ops.bind(enc, pos, 2)
            ops.bind(enc, out.advanced(byBytes: t0 * h * m.kvLoraRank * 4), 3)
            ops.set(enc, p, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (m.kvLoraRank + Self.wholeTileCols - 1) / Self.wholeTileCols,
                                             height: rowTiles, depth: 1), threadsPerThreadgroup: simd)
        }
    }
}
