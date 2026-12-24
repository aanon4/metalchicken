import Foundation
import Metal
import Testing
@testable import MetalChicken

/// hybrid/qsa_split (split-key indexed attention) against hybrid/qsa.metal's
/// qsa_attention on random caches, queries and group selections.
@Suite struct FastIndexedAttentionTests {
    struct Shape {
        var heads, kvHeads, headDim: Int
        var ratio: Int?          // indexer group size; nil: no indexer
    }

    /// Selection flag of complete group g for the token at position `pos`:
    /// a fixed pattern (independent of chunking) with whole runs of
    /// unselected groups, so some key blocks are entirely masked.
    static func selected(pos: Int, group g: Int) -> Bool {
        if (g / 8) % 3 == 1 { return false }             // runs of 8 groups masked for everyone
        return (pos * 31 + g * 17) % 5 != 0
    }

    /// Attention output for `positions` tokens, run in `chunks`.
    static func run(_ sh: Shape, positions: Int, chunks: [Int], fast: Bool, splitTokens: Int? = nil,
                    simdgroups: Int? = nil) throws -> [Float] {
        let ctx = try MetalContext(), ops = Ops(context: ctx)
        let spec = IndexedAttentionSpec(numHeads: sh.heads, numKVHeads: sh.kvHeads, headDim: sh.headDim,
                                        softmaxScale: 1 / Float(sh.headDim).squareRoot(), outputGate: false,
                                        indexer: nil)
        let maxChunk = chunks.max()!
        let scratch = try IndexedAttentionScratch(context: ctx, spec: spec, maxTokens: maxChunk,
                                                  maxPositions: positions, splitTokens: splitTokens)
        scratch.kernels = fast ? .fast : .reference
        scratch.splitSimdgroups = simdgroups
        var rng = SplitMix(seed: 11)
        let row = sh.kvHeads * sh.headDim, qRow = sh.heads * sh.headDim
        let keys = try ctx.floatBuffer((0..<(positions * row)).map { _ in 2 * Float(rng.normal()) })
        let values = try ctx.floatBuffer((0..<(positions * row)).map { _ in Float(rng.normal()) })
        let qAll = (0..<(positions * qRow)).map { _ in Float(rng.normal()) }
        let q = try ctx.floatBuffer(count: maxChunk * qRow)
        let out = try ctx.floatBuffer(count: maxChunk * qRow)
        let maxGroups = max(positions / (sh.ratio ?? 1), 1)
        let sel = try #require(ctx.device.makeBuffer(length: maxChunk * maxGroups, options: .storageModeShared))
        var result: [Float] = []
        var start = 0
        for n in chunks {
            precondition(start + n <= positions)
            qAll[(start * qRow)..<((start + n) * qRow)].withUnsafeBytes {
                q.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            var groups = 0
            if let r = sh.ratio {
                groups = (start + n) / r
                let p = sel.contents().bindMemory(to: UInt8.self, capacity: maxChunk * maxGroups)
                for t in 0..<n { for g in 0..<groups { p[t * groups + g] = Self.selected(pos: start + t, group: g) ? 1 : 0 } }
            }
            try ctx.run { enc in
                try ops.qsaAttention(enc, q: BufferSlice(q), keys: keys, values: values,
                                     selected: sh.ratio == nil ? nil : sel, out: out, tokens: n, start: start,
                                     spec: spec, ratio: sh.ratio ?? 1, groups: groups, scratch: scratch)
            }
            result += out.floats(count: n * qRow)
            start += n
        }
        return result
    }

    static let shapes: [Shape] = [
        Shape(heads: 16, kvHeads: 2, headDim: 256, ratio: 4),    // Qwen4
        Shape(heads: 6, kvHeads: 2, headDim: 40, ratio: 3),      // dims not a multiple of 32
        Shape(heads: 4, kvHeads: 4, headDim: 64, ratio: nil),    // no indexer, MHA
        Shape(heads: 32, kvHeads: 1, headDim: 72, ratio: 2),     // 32 query heads per KV head
    ]

    /// Fast matches the reference, for prefill, decode and mixed chunks,
    /// over several key blocks with masked runs.
    @Test(arguments: shapes.indices)
    func matchesReference(_ i: Int) throws {
        let sh = Self.shapes[i], n = 300
        let ref = try Self.run(sh, positions: n, chunks: [n], fast: false)
        for chunks in [[n], [130, 1, 1, 64, 104], [200] + Array(repeating: 1, count: 100)] {
            let fast = try Self.run(sh, positions: n, chunks: chunks, fast: true)
            #expect(ref.contains { $0 != 0 })
            expectClose(fast, ref, atol: 2e-5, rtol: 1e-4, "shape \(i) chunks \(chunks.prefix(3))")
        }
    }

    /// Each token's result does not depend on the chunking, on how many
    /// tokens share a pass of the partials scratch, or on the threadgroup size.
    @Test(arguments: shapes.indices)
    func chunkingIsBitIdentical(_ i: Int) throws {
        let sh = Self.shapes[i], n = 200
        let whole = try Self.run(sh, positions: n, chunks: [n], fast: true)
        #expect(try Self.run(sh, positions: n, chunks: [n], fast: true, splitTokens: 7) == whole)
        #expect(try Self.run(sh, positions: n, chunks: [65, 1, 63, 71], fast: true, splitTokens: 3) == whole)
        #expect(try Self.run(sh, positions: n, chunks: [100] + Array(repeating: 1, count: 100), fast: true) == whole)
        // Fewer simdgroups than query heads per KV head (each loops over heads).
        #expect(try Self.run(sh, positions: n, chunks: [n], fast: true, simdgroups: 1) == whole)
        #expect(try Self.run(sh, positions: n, chunks: [n], fast: true, simdgroups: 3) == whole)
    }
}
