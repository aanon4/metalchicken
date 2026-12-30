import Foundation
import Metal

/// Buffers only moe/experts_lanes.metal needs, whose x, h and y are 16-bit
/// rows times powers of two: made at the first chunk that runs them.
final class LaneExpertScratch: @unchecked Sendable {
    struct Buffers {
        /// x (or LatentMoE's fc1(x)) as `linear_split_rows` writes it.
        let x: Ops.SplitRows
        /// What y's halves are to be multiplied by, per 32 values and row (`lane_segment`).
        let yInverse: MTLBuffer
    }

    private let slots, hidden, expertDim, tokens: Int
    private var made: Buffers?
    private let lock = NSLock()

    init(slots: Int, hidden: Int, expertDim: Int, tokens: Int) {
        (self.slots, self.hidden, self.expertDim, self.tokens) = (slots, hidden, expertDim, tokens)
    }

    func buffers(_ context: MetalContext) throws -> Buffers {
        lock.lock(); defer { lock.unlock() }
        if let made { return made }
        let width = max(hidden, expertDim), size = Ops.SplitRows.bytes(rows: tokens, inDim: width)
        let b = Buffers(x: Ops.SplitRows(try context.floatBuffer(count: size / 4), rows: tokens, inDim: width),
                        yInverse: try context.floatBuffer(count: slots * expertDim / 32))
        made = b
        return b
    }
}
