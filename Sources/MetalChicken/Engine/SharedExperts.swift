import Foundation
import Metal

/// Decode-sized steps whose tokens read the experts they have in common once
/// (moe/experts_shared): the bits of the per-token kernels (moe/experts_fast).
extension MoEFFN {
    /// What a threadgroup of 4 simdgroups computes at a time: 1 gate / up output each, or 2 down outputs.
    static let sharedUnits = 4, sharedOutputs = 8
    private struct SharedParams { var runs: UInt32 }

    /// Whether `tokens` tokens run so rather than each on its own.
    func sharesReads(_ w: MoEWeights, tokens: Int) -> Bool {
        sharedFrom > 0 && tokens >= sharedFrom && ["int4", "fp4"].contains(w.expertFormat.kernelSuffix) && spec.expertActivation != .relu2Ungated
            && w.localExpertIntermediate > 0 && w.localExpertIntermediate % Self.sharedUnits == 0
            && spec.expertDim(hidden: hidden) % Self.sharedOutputs == 0
    }

    /// The two launches from the chosen experts (`s.indices`) to `s.y`.
    func sharedReads<P: BitwiseCopyable>(_ enc: MTLComputeCommandEncoder, ops: Ops, weights w: MoEWeights, x: BufferSlice, tokens: Int,
                        scratch s: MoEScratch, params: P) -> [LaunchStep] {
        let slots = tokens * spec.topK
        // Longer runs read faster (and fewer threadgroups find nothing to do), but end later: too late for few rows.
        let long = tokens >= 12
        let format = w.expertFormat.kernelSuffix
        return [("moe_gate_up_shared_\(format)", x, BufferSlice(s.h), w.localExpertIntermediate / Self.sharedUnits, sharedRuns ?? (long ? 4 : 2)),
                ("moe_down_shared_\(format)", BufferSlice(s.h), BufferSlice(s.y), spec.expertDim(hidden: hidden) / Self.sharedOutputs, sharedRuns ?? (long ? 8 : 4)),
        ].map { name, from, to, pieces, runs in {
            enc.setComputePipelineState(try ops.pipeline(name))
            ops.bind(enc, from, 0)
            enc.setBuffer(w.expertTable, offset: 0, index: 1)
            ops.bind(enc, BufferSlice(s.indices), 2)
            ops.bind(enc, to, 3)
            ops.set(enc, params, index: 4)
            ops.set(enc, SharedParams(runs: UInt32(runs)), index: 5)
            enc.launchThreadgroups(MTLSize(width: slots, height: (pieces + runs - 1) / runs, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } }
    }
}
