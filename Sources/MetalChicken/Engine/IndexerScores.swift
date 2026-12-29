import Metal

extension Ops {
    /// scores[t, g] = dim^-0.5 * sum over heads of relu(q . key) for the
    /// groups complete at each token, else -infinity. `matrix`: prefill chunks
    /// may take the tiled kernel (its sums round differently).
    func groupScores(_ enc: MTLComputeCommandEncoder, q: BufferSlice, keys: BufferSlice, scores: BufferSlice,
                     tokens t: Int, heads: Int, dim d: Int, ratio: Int, groups: Int, start: Int, matrix: Bool) throws {
        let tile = MLAAttention.wholeTileRows   // 8 x kWholeRows = 8 x kWholeCols in include/whole.h
        let tiled = matrix && t >= 8 && groups >= tile && d % 8 == 0
        enc.setComputePipelineState(try pipeline(tiled ? "qsa_scores_mm" : "qsa_scores"))
        bind(enc, q, 0)
        bind(enc, keys, 1)
        bind(enc, scores, 2)
        set(enc, ScoreParams(tokens: UInt32(t), heads: UInt32(heads), dim: UInt32(d), ratio: UInt32(ratio),
                             groups: UInt32(groups), startPos: UInt32(start), scale: 1 / Float(d).squareRoot()), index: 3)
        if tiled {
            enc.launchThreadgroups(MTLSize(width: (groups + tile - 1) / tile, height: (t + tile - 1) / tile, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else {
            simdgroups(enc, groups, t)
        }
    }
}
