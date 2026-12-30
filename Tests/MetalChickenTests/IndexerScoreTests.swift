import Foundation
import Metal
import Testing
@testable import MetalChicken

/// The indexer's group scores: the tiled kernel of prefill chunks against the
/// one-by-one kernel and double-precision sums.
@Suite struct IndexerScoreTests {
    struct Case: Sendable, CustomTestStringConvertible {
        let tokens, heads, dim, ratio, start: Int
        var groups: Int { (start + tokens) / ratio }
        var testDescription: String { "\(tokens) tokens from \(start), \(heads) heads x \(dim), groups of \(ratio)" }
    }
    static let cases: [Case] = [
        .init(tokens: 32, heads: 4, dim: 128, ratio: 4, start: 96),      // whole tiles
        .init(tokens: 45, heads: 4, dim: 128, ratio: 4, start: 700),
        .init(tokens: 8, heads: 1, dim: 8, ratio: 1, start: 24),         // the least
        .init(tokens: 17, heads: 3, dim: 40, ratio: 2, start: 130),
        .init(tokens: 70, heads: 2, dim: 64, ratio: 1, start: 0),        // most groups incomplete
        .init(tokens: 512, heads: 4, dim: 128, ratio: 4, start: 3000),
    ]
    static func run(_ ops: Ops, _ c: Case, q: [Float], keys: [Float], first: Int = 0, tokens: Int? = nil, matrix: Bool) throws -> [Float] {
        let ctx = ops.context, t = tokens ?? c.tokens, width = c.heads * c.dim, groups = (c.start + first + t) / c.ratio
        let out = try ctx.floatBuffer([Float](repeating: -7, count: t * groups + 32))
        let qb = try ctx.floatBuffer(Array(q[(first * width)..<((first + t) * width)])), kb = try ctx.floatBuffer(keys)
        try ctx.run { enc in
            try ops.groupScores(enc, q: BufferSlice(qb), keys: BufferSlice(kb), scores: BufferSlice(out), tokens: t, heads: c.heads,
                                dim: c.dim, ratio: c.ratio, groups: groups, start: c.start + first, matrix: matrix)
        }
        let all = out.floats(count: t * groups + 32)
        #expect(all[(t * groups)...].allSatisfy { $0 == -7 }, "wrote past the scores")
        return Array(all[..<(t * groups)])
    }

    @Test(arguments: cases) func matchesOneByOne(_ c: Case) throws {
        let ops = Ops(context: try MetalContext.accurate())
        var rng = SplitMix(seed: UInt64(c.tokens * 31 + c.dim))
        let q = (0..<c.tokens * c.heads * c.dim).map { _ in Float(rng.normal()) }
        // Past the last group the cache holds anything.
        let keys = (0..<(c.groups + 40) * c.dim).map { $0 < c.groups * c.dim ? Float(rng.normal()) : .nan }
        let got = try Self.run(ops, c, q: q, keys: keys, matrix: true)
        #expect(ops.pipelineNames == ["qsa_scores_mm"])
        let one = try Self.run(ops, c, q: q, keys: keys, matrix: false)
        for t in 0..<c.tokens {
            for g in 0..<c.groups {
                let i = t * c.groups + g
                guard g < (c.start + t + 1) / c.ratio else {
                    #expect(got[i] == -.infinity && one[i] == -.infinity, "token \(t) sees group \(g)")
                    continue
                }
                let near = abs(got[i] - one[i]) <= 1e-5 * max(1, abs(one[i]))
                if !near || (t % 7 == 0 && g % 13 == 0) {
                    let want = (0..<c.heads).reduce(0.0) { s, h in
                        s + max(0, (0..<c.dim).reduce(0.0) { $0 + Double(q[(t * c.heads + h) * c.dim + $1]) * Double(keys[g * c.dim + $1]) })
                    } / Double(c.dim).squareRoot()
                    #expect(near && abs(Double(got[i]) - want) <= 1e-5 * max(1, want), "token \(t) group \(g): \(got[i]), \(one[i]), \(want)")
                }
            }
        }
        // A token's bits do not depend on the chunk it is in.
        if c.tokens >= 24 {
            let first = 5, n = c.tokens - 13, groups = (c.start + first + n) / c.ratio
            if groups >= 32 {
                let part = try Self.run(ops, c, q: q, keys: keys, first: first, tokens: n, matrix: true)
                for t in 0..<n {
                    #expect(Array(part[(t * groups)..<((t + 1) * groups)]) == Array(got[((first + t) * c.groups)..<((first + t) * c.groups + groups)]))
                }
            }
        }
    }

    /// Few tokens or groups, and other dims, keep the one-by-one kernel.
    @Test func selection() throws {
        for (c, tiled) in [(Case(tokens: 7, heads: 2, dim: 16, ratio: 1, start: 90), false), (Case(tokens: 8, heads: 2, dim: 16, ratio: 1, start: 23), false),
                           (Case(tokens: 8, heads: 2, dim: 12, ratio: 1, start: 90), false), (Case(tokens: 8, heads: 2, dim: 16, ratio: 1, start: 24), true)] {
            let ops = Ops(context: try MetalContext.accurate())
            _ = try Self.run(ops, c, q: [Float](repeating: 1, count: c.tokens * c.heads * c.dim), keys: [Float](repeating: 1, count: c.groups * c.dim), matrix: true)
            #expect(ops.pipelineNames == [tiled ? "qsa_scores_mm" : "qsa_scores"], "\(c)")
        }
    }
}
