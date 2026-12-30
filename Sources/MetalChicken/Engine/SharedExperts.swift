import Foundation
import Metal

/// Decode-sized steps whose tokens read the experts they have in common once
/// (moe/experts_shared): the bits of the per-token kernels (moe/experts_fast).
extension MoEFFN {
    /// kSharedPass, and what one threadgroup computes: 4 simdgroups of 2 gate / up or 4 down outputs.
    static let sharedPass = 256, sharedUnits = 8, sharedOutputs = 16
    private struct SharedParams { var slots, groups: UInt32 }

    /// Whether `tokens` tokens run so rather than each on its own.
    func sharesReads(_ w: MoEWeights, tokens: Int) -> Bool {
        sharedFrom > 0 && tokens >= sharedFrom && w.expertFormat.kernelSuffix == "int4" && spec.expertActivation != .relu2Ungated
            && w.localExpertIntermediate > 0 && w.localExpertIntermediate % Self.sharedUnits == 0
            && spec.expertDim(hidden: hidden) % Self.sharedOutputs == 0
    }

    /// The launches from the chosen experts (`s.indices`) to `s.y`.
    func sharedReads<P: BitwiseCopyable>(_ enc: MTLComputeCommandEncoder, ops: Ops, weights w: MoEWeights, x: BufferSlice, tokens: Int,
                        scratch s: MoEScratch, params: P) throws -> [LaunchStep] {
        let slots = tokens * spec.topK, passes = (slots + Self.sharedPass - 1) / Self.sharedPass
        let tileBytes = 24, tiles = try s.sharedTiles(ops.context)
        let counts = BufferSlice(tiles, offset: s.maxTokens * spec.topK * tileBytes)
        var steps: [LaunchStep] = [{
            enc.setComputePipelineState(try ops.pipeline("moe_shared_tiles"))
            ops.bind(enc, BufferSlice(s.indices), 0)
            ops.bind(enc, BufferSlice(tiles), 1)
            ops.bind(enc, counts, 2)
            ops.set(enc, SharedParams(slots: UInt32(slots), groups: 0), index: 3)
            enc.launchThreadgroups(MTLSize(width: passes, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: Self.sharedPass, height: 1, depth: 1))
        }]
        for (name, from, to, perTile) in [
            ("moe_gate_up_shared_int4", x, BufferSlice(s.h), w.localExpertIntermediate / Self.sharedUnits),
            ("moe_down_shared_int4", BufferSlice(s.h), BufferSlice(s.y), spec.expertDim(hidden: hidden) / Self.sharedOutputs),
        ] {
            for pass in 0..<passes {
                let first = pass * Self.sharedPass
                let groups = min(min(slots - first, Self.sharedPass) * perTile, sharedGroups)
                steps.append {
                    enc.setComputePipelineState(try ops.pipeline(name))
                    ops.bind(enc, from, 0)
                    enc.setBuffer(w.expertTable, offset: 0, index: 1)
                    ops.bind(enc, BufferSlice(tiles, offset: first * tileBytes), 2)
                    ops.bind(enc, to, 3)
                    ops.set(enc, params, index: 4)
                    ops.set(enc, SharedParams(slots: UInt32(slots), groups: UInt32(groups)), index: 5)
                    ops.bind(enc, counts.advanced(byBytes: pass * 4), 6)
                    enc.launchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                }
            }
        }
        return steps
    }
}
