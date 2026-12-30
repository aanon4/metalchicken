import Foundation
import Metal
import Testing
@testable import MetalChicken

/// mla/attention_whole (prefill attention over all keys at once) against
/// mla/attention_ref, and its independence of passes, chunks and neighbours.
@Suite struct WholeAttentionTests {
    typealias Fast = FastAttentionTests
    static var models: [ReferenceHarnessTests.Model] {
        ReferenceHarnessTests.models.filter(\.available)
            + (TestPaths.hasMoonlightInt4 ? [.init(name: "moonlight", weights: TestPaths.moonlightInt4, available: true)] : [])
    }

    /// Whole and partial key blocks, ragged last row tiles, some of the heads,
    /// garbage in the cache past each token.
    @Test(arguments: models)
    func matchesReference(_ m: ReferenceHarnessTests.Model) throws {
        for (start, tokens, heads) in [(0, 16, nil), (0, 64, nil), (37, 27, nil), (100, 41, 1..<3), (0, 50, 1..<4),
                                       (700, 33, nil)] as [(Int, Int, Range<Int>?)] {
            let ref = try Fast.run(m, start: start, tokens: tokens, fast: false, heads: heads, garbagePastStart: true)
            let whole = try Fast.run(m, start: start, tokens: tokens, fast: true, heads: heads, garbagePastStart: true, whole: 1)
            let split = try Fast.run(m, start: start, tokens: tokens, fast: true, heads: heads, garbagePastStart: true)
            let c = Comparison(whole, ref, atol: 1e-5, rtol: 1e-4)
            #expect(c.passed, "start \(start) tokens \(tokens): \(c)")
            #expect(ref.contains { abs($0) > 1e-3 })
            #expect(whole != split, "the whole-key kernels did not run")
        }
    }

    /// Any number of tokens per pass gives the same bits.
    @Test(arguments: models)
    func passesAreBitIdentical(_ m: ReferenceHarnessTests.Model) throws {
        let one = try Fast.run(m, start: 50, tokens: 45, fast: true, garbagePastStart: true, whole: 1)
        for per in [8, 13, 30] {
            let other = try Fast.run(m, start: 50, tokens: 45, fast: true, garbagePastStart: true, whole: 1, wholeTokens: per)
            #expect(one.map(\.bitPattern) == other.map(\.bitPattern), "\(per) tokens per pass")
        }
    }

    /// Scores that overflow exp unless the row's maximum is subtracted.
    @Test func largeScoresStayFinite() throws {
        let m = ReferenceHarnessTests.models[0]
        let ref = try Fast.run(m, start: 140, tokens: 20, fast: false, cacheScale: 300)
        let whole = try Fast.run(m, start: 140, tokens: 20, fast: true, cacheScale: 300, whole: 1)
        #expect(ref.allSatisfy(\.isFinite) && whole.allSatisfy(\.isFinite))
        let c = Comparison(whole, ref, atol: 1e-3, rtol: 1e-4)
        #expect(c.passed, "\(c)")
    }

    /// The attention step alone (its inputs fixed): sequences side by side, and
    /// one sequence cut into chunks, give each token the bits of a single call.
    @Test(arguments: models)
    func chunksAndNeighboursKeepTheirBits(_ m: ReferenceHarnessTests.Model) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        let arch = try ModelArchitecture.load(contentsOf: m.weights.appendingPathComponent("config.json"))
        let spec = try #require(arch.mla)
        let attn = try MLAAttention(context: ctx, spec: spec, rope: arch.rope, eps: arch.rmsNormEps)
        let w = try MLAWeights(weights: ModelWeights(store: try WeightStore(directory: m.weights), device: ctx.device),
                               prefix: "model.layers.\(arch.numLayers - 1).self_attn", spec: spec, hidden: arch.hiddenSize)
        attn.kernels = .fast
        attn.wholeFrom = 16
        let t = 90, h = spec.numHeads, L = spec.kvLoraRank
        var rng = SplitMix(seed: 5)
        func random(_ n: Int) throws -> MTLBuffer { try ctx.floatBuffer((0..<n).map { _ in Float(rng.normal()) }) }
        let qAbs = try random(t * h * L), q = try random(t * h * spec.qkHeadDim)
        let cache = try random(128 * spec.kvCacheEntryWidth)
        let pos = try ctx.int32Buffer((0..<t).map { Int32($0) })
        let scratch = try MLAScratch(context: ctx, spec: spec, maxTokens: t, maxContext: t)
        func run(_ chunks: [Range<Int>]) throws -> [UInt32] {
            let out = try ctx.floatBuffer(count: t * h * L)
            try ctx.run { enc in
                for c in chunks {
                    try attn.encodeWhole(enc, ops: ops, tokens: c.count, start: c.lowerBound, heads: h,
                                         qAbs: BufferSlice(qAbs, offset: c.lowerBound * h * L * 4),
                                         q: BufferSlice(q, offset: c.lowerBound * h * spec.qkHeadDim * 4), cache: cache,
                                         positions: BufferSlice(pos, offset: c.lowerBound * 4),
                                         out: BufferSlice(out, offset: c.lowerBound * h * L * 4), scratch: scratch)
                }
            }
            return out.floats(count: t * h * L).map(\.bitPattern)
        }
        let whole = try run([0..<t])
        let three = try run([0..<16, 16..<49, 49..<90]), two = try run([0..<71, 71..<90])
        #expect(three == whole)
        #expect(two == whole)

        // A later key with huge scores changes nothing for the tokens before it.
        let W = spec.kvCacheEntryWidth, cp = cache.contents().bindMemory(to: Float.self, capacity: 128 * W)
        for i in 17 * W ..< 18 * W { cp[i] *= 1e4 }
        let loud = try run([0..<t])
        #expect(Array(loud[..<(17 * h * L)]) == Array(whole[..<(17 * h * L)]))
        #expect(loud != whole)
        for i in 17 * W ..< 18 * W { cp[i] /= 1e4 }

        // Two sequences (20 and 33 tokens, own caches) in one step.
        let H = arch.hiddenSize, x = try random(53 * H)
        let parts = [(row: 0, tokens: 20, start: 30), (row: 20, tokens: 33, start: 0)]
        let positions = try ctx.int32Buffer(parts.flatMap { p in (0..<p.tokens).map { Int32(p.start + $0) } })
        func step(_ ps: [(row: Int, tokens: Int, start: Int)]) throws -> [UInt32] {
            // Projections over the same 53 rows each time; only the attention's sequences differ.
            let out = try ctx.floatBuffer(count: 53 * H)
            let seqs = try ps.map { p in
                let c = try KVCache(context: ctx, spec: spec, numLayers: 1, maxPositions: 128).layers[0]
                memcpy(c.contents(), cache.contents(), 64 * spec.kvCacheEntryWidth * 4)
                return MLAAttention.Sequence(row: p.row, tokens: p.tokens, start: p.start, cache: c)
            }
            let scratch = try MLAScratch(context: ctx, spec: spec, maxTokens: 53, maxContext: 128)
            try ctx.run { enc in
                try attn.encode(enc, ops: ops, weights: w, x: BufferSlice(x), out: BufferSlice(out), tokens: 53,
                                sequences: seqs, positions: BufferSlice(positions), scratch: scratch)
            }
            return out.floats(count: 53 * H).map(\.bitPattern)
        }
        let both = try step(parts), first = try step([parts[0]]), second = try step([parts[1]])
        #expect(Array(both[..<(20 * H)]) == Array(first[..<(20 * H)]))
        #expect(Array(both[(20 * H)...]) == Array(second[(20 * H)...]))
    }

    /// By a sequence's own tokens; off by default (M1 Pro's kernels unchanged).
    @Test func selection() throws {
        let m = try #require(Self.models.first)
        let ctx = try MetalContext(tuning: KernelTuning())
        let arch = try ModelArchitecture.load(contentsOf: m.weights.appendingPathComponent("config.json"))
        let spec = try #require(arch.mla)
        let attn = try MLAAttention(context: ctx, spec: spec, rope: arch.rope, eps: arch.rmsNormEps)
        #expect(!attn.usesWhole(tokens: 512, heads: 8))
        attn.wholeFrom = 16
        #expect(attn.usesWhole(tokens: 16, heads: 8) && !attn.usesWhole(tokens: 15, heads: 8))
        #expect(!attn.usesWhole(tokens: 16, heads: 1))
        attn.wholeFrom = 1
        #expect(!attn.usesWhole(tokens: 7, heads: 8))
        attn.kernels = .reference
        #expect(!attn.usesWhole(tokens: 16, heads: 8))
    }
}
