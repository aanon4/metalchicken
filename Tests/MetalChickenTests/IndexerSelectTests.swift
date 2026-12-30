import Foundation
import Metal
import Testing
@testable import MetalChicken

/// The indexer's group selection: `qsa_select_fast` against the reference
/// kernel and a sort.
@Suite struct IndexerSelectTests {
    /// Runs the selection on `scores` [tokens, groups]; also its GPU time (best of `reps`).
    static func select(_ ops: Ops, _ scores: [Float], tokens: Int, groups: Int, budget: Int, start: Int, ratio: Int,
                       fast: Bool, simdgroups: Int? = nil, reps: Int = 1) throws -> (flags: [UInt8], ms: Double) {
        let ctx = ops.context, x = try ctx.floatBuffer(scores)
        let out = try #require(ctx.device.makeBuffer(length: tokens * groups + 64, options: .storageModeShared))
        memset(out.contents(), 7, out.length)
        var best = Double.infinity
        for _ in 0..<reps {
            let cmd = try #require(ctx.queue.makeCommandBuffer()), enc = try #require(cmd.makeComputeCommandEncoder())
            try ops.selectGroups(enc, scores: x, selected: BufferSlice(out), tokens: tokens, groups: groups, budget: budget,
                                 start: start, ratio: ratio, fast: fast, simdgroups: simdgroups)
            enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
            #expect(cmd.error == nil)
            best = min(best, (cmd.gpuEndTime - cmd.gpuStartTime) * 1e3)
        }
        let p = out.contents().bindMemory(to: UInt8.self, capacity: out.length)
        #expect((tokens * groups..<out.length).allSatisfy { p[$0] == 7 }, "wrote past the selection")
        return ([UInt8](UnsafeBufferPointer(start: p, count: tokens * groups)), best)
    }

    /// Scores as the indexer makes them (never negative, -infinity for the
    /// incomplete groups), some with many equal ones, and any floats.
    static func scores(_ kind: Int, tokens: Int, groups: Int, start: Int, ratio: Int) -> [Float] {
        var rng = SplitMix(seed: UInt64(kind * 1000 + groups))
        return (0..<tokens * groups).map { i in
            let t = i / groups, g = i % groups, r = rng.next(), u = Float(r >> 40) / Float(1 << 24)
            if g >= (start + t + 1) / ratio { return -.infinity }
            switch kind {
            case 0: return u * 3
            case 1: return Float(r % 5) * 0.25                               // ties everywhere
            case 2: return r % 10 == 0 ? u : (r % 2 == 0 ? 0 : -0.0)         // mostly 0 and -0
            case 3: return 1.5                                               // all equal
            default: return (u - 0.5) * pow(10, Float(r % 60) - 30)          // both signs, all sizes
            }
        }
    }

    @Test(arguments: 0..<5) func matchesReferenceAndSort(_ kind: Int) throws {
        let ops = Ops(context: try MetalContext.accurate())
        for (tokens, start, ratio, budget) in [(1, 8191, 4, 512), (40, 1000, 4, 100), (64, 0, 4, 8), (33, 2047, 4, 512),
                                               (17, 5, 4, 2), (3, 700, 1, 129), (20, 4100, 4, 1), (512, 3584, 4, 512)] {
            let groups = (start + tokens) / ratio
            let x = Self.scores(kind, tokens: tokens, groups: groups, start: start, ratio: ratio)
            let ref = try Self.select(ops, x, tokens: tokens, groups: groups, budget: budget, start: start, ratio: ratio, fast: false).flags
            for t in [0, tokens / 2, tokens - 1] {
                let n = min((start + t + 1) / ratio, groups)
                let order = (0..<n).sorted { (x[t * groups + $0], $1) > (x[t * groups + $1], $0) }
                let want = Set(order.prefix(budget))
                #expect((0..<groups).allSatisfy { (ref[t * groups + $0] == 1) == want.contains($0) }, "reference, kind \(kind), token \(t)")
            }
            for sgs in [nil, 1, 2, 5, 32] {
                let got = try Self.select(ops, x, tokens: tokens, groups: groups, budget: budget, start: start, ratio: ratio,
                                          fast: true, simdgroups: sgs).flags
                #expect(got == ref, "kind \(kind), \(tokens) tokens, \(groups) groups, budget \(budget), \(sgs ?? 0) simdgroups")
            }
        }
    }
}
