import Foundation
import Metal

/// Buffers only moe/experts_lanes.metal needs, whose x, h and y are 16-bit
/// rows times powers of two: made at the first chunk that needs them.
final class LaneExpertScratch: @unchecked Sendable {
    private let slots, hidden, expertDim, tokens: Int
    private var ownRows: Ops.SplitRows?, inverse: MTLBuffer?, outputs: (codes: MTLBuffer, scales: MTLBuffer)?
    private let lock = NSLock()

    init(slots: Int, hidden: Int, expertDim: Int, tokens: Int) {
        (self.slots, self.hidden, self.expertDim, self.tokens) = (slots, hidden, expertDim, tokens)
    }

    /// For x (or LatentMoE's fc1(x)) as `linear_split_rows` writes it, where
    /// the block's input has no split rows of its own (`Ops.InputRows`).
    func rows(_ context: MetalContext) throws -> Ops.SplitRows {
        lock.lock(); defer { lock.unlock() }
        if let ownRows { return ownRows }
        let r = try Ops.SplitRows(context, rows: tokens, inDim: max(hidden, expertDim))
        ownRows = r
        return r
    }

    /// What y's halves are to be multiplied by, per 32 values and row (`lane_segment`).
    func yInverse(_ context: MetalContext) throws -> MTLBuffer {
        lock.lock(); defer { lock.unlock() }
        if let inverse { return inverse }
        let b = try context.floatBuffer(count: slots * expertDim / 32)
        inverse = b
        return b
    }

    /// The experts' outputs in 8 bits (moe/experts_int8). Not from the blocks' shared buffers:
    /// the hyper-connection read after the block adds them up (`ExpertSum`).
    func codes(_ context: MetalContext) throws -> (codes: MTLBuffer, scales: MTLBuffer) {
        lock.lock(); defer { lock.unlock() }
        if let outputs { return outputs }
        let o = (codes: try context.floatBuffer(count: slots * expertDim / 4), scales: try context.floatBuffer(count: slots * expertDim / 64))
        outputs = o
        return o
    }
}

/// A block's output that is still its experts' rows in 8 bits, for `hc_norm_experts`
/// to add up (include/expert_sum.h).
struct ExpertSum {
    let codes, scales, slotRow, weights, sharedGate: MTLBuffer
    /// Routed slots per token, whether the shared expert is one more, and is gated.
    let slots: SIMD3<UInt32>
}

extension MoEFFN {
    /// Whether these tokens' experts leave their rows in 8 bits, every expert's: nothing is then missing from their sum.
    func leavesSum(_ w: MoEWeights, _ ops: Ops, tokens: Int) -> Bool {
        sumsInReads && kinds(w, ops, tokens: tokens).lanes && runsCodes(w.expertFormat, ops, tokens: tokens) && w.latentOut == nil
            && (w.shared == nil || w.laneShared && laneSharedExpert)
    }
    /// What `encode(leavesSum: true)` left of the last tokens it ran.
    func sum(_ w: MoEWeights, _ context: MetalContext, scratch s: MoEScratch) throws -> ExpertSum {
        let y = try s.lanes.codes(context)
        return ExpertSum(codes: y.codes, scales: y.scales, slotRow: s.slotRow, weights: s.weights, sharedGate: s.sharedGate,
                         slots: SIMD3(UInt32(spec.topK), w.shared == nil ? 0 : 1, w.sharedGate == nil ? 0 : 1))
    }
}
