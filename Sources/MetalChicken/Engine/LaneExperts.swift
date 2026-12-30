import Foundation
import Metal

/// Buffers only moe/experts_lanes.metal needs, whose x, h and y are 16-bit
/// rows times powers of two: made at the first chunk that needs them.
final class LaneExpertScratch: @unchecked Sendable {
    private let slots, hidden, expertDim, tokens: Int
    private var ownRows: Ops.SplitRows?, inverse: MTLBuffer?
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
}
