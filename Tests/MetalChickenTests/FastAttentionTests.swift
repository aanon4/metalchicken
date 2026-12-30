import Foundation
import Metal
import Testing
@testable import MetalChicken

/// mla/attention_split + mla/project_fast against mla/attention_ref on identical inputs.
@Suite struct FastAttentionTests {
    /// Runs one MLA layer for `tokens` new positions after `start` cached ones
    /// (cache pre-filled with random rows), with fast or reference kernels.
    static func run(_ m: ReferenceHarnessTests.Model, start: Int, tokens: Int, fast: Bool,
                    heads: Range<Int>? = nil, cacheScale: Float = 1, splitGroup: Int? = nil,
                    garbagePastStart: Bool = false, tokensPerGroup: Int? = nil, fused: Bool = true,
                    withCache: Bool = false, shape: (paired: Bool, threads: Int)? = nil,
                    whole: Int = 0, wholeTokens: Int? = nil) throws -> [Float] {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.fusedDecode = fused
        let arch = try ModelArchitecture.load(contentsOf: m.weights.appendingPathComponent("config.json"))
        guard let spec = arch.mla else { throw ConfigError.unsupported("mla") }
        let weights = ModelWeights(store: try WeightStore(directory: m.weights), device: ctx.device)
        let w = try MLAWeights(weights: weights, prefix: "model.layers.\(arch.numLayers - 1).self_attn", spec: spec,
                               hidden: arch.hiddenSize)
        let attn = try MLAAttention(context: ctx, spec: spec, rope: arch.rope, eps: arch.rmsNormEps)
        attn.kernels = fast ? .fast : .reference
        if let tokensPerGroup { attn.attentionTokensPerGroup = tokensPerGroup }
        attn.headBatchedShape = shape
        attn.wholeFrom = whole
        let maxCtx = start + tokens
        let cache = try KVCache(context: ctx, spec: spec, numLayers: 1, maxPositions: maxCtx)
        var rng = SplitMix(seed: 3)
        let cp = cache.layers[0].contents().bindMemory(to: Float.self, capacity: start * spec.kvCacheEntryWidth)
        for i in 0..<(start * spec.kvCacheEntryWidth) { cp[i] = cacheScale * Float(rng.normal()) }
        if garbagePastStart {   // every row past the cached ones, padding included
            let all = cache.layers[0].length / 4
            let gp = cache.layers[0].contents().bindMemory(to: Float.self, capacity: all)
            for i in (start * spec.kvCacheEntryWidth)..<all { gp[i] = 5 * Float(rng.normal()) }
        }
        let scratch = try MLAScratch(context: ctx, spec: spec, maxTokens: tokens, maxContext: maxCtx, splitGroup: splitGroup)
        scratch.wholeTokens = wholeTokens
        let h = arch.hiddenSize
        let x = try ctx.floatBuffer((0..<(tokens * h)).map { _ in Float(rng.normal()) })
        let pos = try ctx.int32Buffer((0..<tokens).map { Int32(start + $0) })
        let out = try ctx.floatBuffer(count: tokens * h)
        try ctx.run { enc in
            try attn.encode(enc, ops: ops, weights: w, x: BufferSlice(x), out: BufferSlice(out), tokens: tokens,
                            startPosition: start, positions: BufferSlice(pos), cache: cache.layers[0],
                            scratch: scratch, heads: heads)
        }
        let result = out.floats(count: tokens * h)
        return withCache ? result + cache.layers[0].floats(count: cache.layers[0].length / 4) : result
    }

    /// The head-batched kernel's shapes (paired or single row tiles, 256 or
    /// 512 threads) give the same bits, for decode and multi-token chunks.
    /// (Models with heads % 8 == 0: the tiny model, Moonlight.)
    @Test func headBatchedShapesAreBitIdentical() throws {
        var models = ReferenceHarnessTests.models.filter { $0.available && $0.name.hasPrefix("tiny") }
        if TestPaths.hasMoonlightInt4 {
            models.append(.init(name: "moonlight", weights: TestPaths.moonlightInt4, available: true))
        }
        try #require(!models.isEmpty, "needs the tiny model or Moonlight (heads % 8 == 0)")
        // 1, 12, 40 and 70 blocks: every automatic choice, plus a multi-token chunk.
        for m in models { for (start, tokens) in [(5, 1), (700, 1), (2500, 1), (4400, 1), (300, 6), (100, 40)] {
            let auto = try Self.run(m, start: start, tokens: tokens, fast: true)
            #expect(auto.contains { $0 != 0 })
            for paired in [false, true] {
                for threads in [256, 512] {
                    let forced = try Self.run(m, start: start, tokens: tokens, fast: true, shape: (paired, threads))
                    #expect(forced.map(\.bitPattern) == auto.map(\.bitPattern),
                            "\(m.name) start \(start) tokens \(tokens) paired \(paired) threads \(threads)")
                }
            }
        } }
    }

    /// mla_prepare (fused norm + ropes) gives the same output and cache bits
    /// as the separate dispatches, with all, some and no heads owned.
    @Test(arguments: ReferenceHarnessTests.models)
    func fusedPrepareIsBitIdentical(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        for (start, tokens, heads) in [(5, 1, nil), (300, 6, nil), (0, 40, nil), (10, 3, 1..<3), (7, 2, 0..<0)] as [(Int, Int, Range<Int>?)] {
            let separate = try Self.run(m, start: start, tokens: tokens, fast: true, heads: heads, fused: false, withCache: true)
            let fused = try Self.run(m, start: start, tokens: tokens, fast: true, heads: heads, fused: true, withCache: true)
            #expect(fused.map(\.bitPattern) == separate.map(\.bitPattern), "start \(start) tokens \(tokens) heads \(String(describing: heads))")
        }
    }

    struct Case: Sendable, CustomTestStringConvertible {
        let model: ReferenceHarnessTests.Model, start: Int, tokens: Int
        var heads: Range<Int>? = nil
        var testDescription: String { "\(model.name) start \(start) tokens \(tokens)" + (heads.map { " heads \($0)" } ?? "") }
    }
    static var cases: [Case] {
        ReferenceHarnessTests.models.flatMap { m in
            [Case(model: m, start: 0, tokens: 1), Case(model: m, start: 5, tokens: 1),
             Case(model: m, start: 700, tokens: 1), Case(model: m, start: 300, tokens: 6),
             Case(model: m, start: 10, tokens: 3, heads: 1..<3),
             Case(model: m, start: 100, tokens: 40), Case(model: m, start: 0, tokens: 50, heads: 1..<3),   // prefill kernels
             Case(model: m, start: 8300, tokens: 2)]   // > 128 blocks: several merge weight chunks
        }
    }

    @Test(arguments: cases)
    func fastMatchesReference(_ c: Case) throws {
        try #require(c.model.available, "model weights not downloaded")
        let ref = try Self.run(c.model, start: c.start, tokens: c.tokens, fast: false, heads: c.heads)
        let fast = try Self.run(c.model, start: c.start, tokens: c.tokens, fast: true, heads: c.heads)
        let cmp = Comparison(fast, ref, atol: 1e-5, rtol: 1e-4)
        #expect(cmp.passed, "\(c.testDescription): \(cmp)")
    }

    /// Tokens split into several split-key groups (group 3 over 10 tokens,
    /// spanning a block boundary at 256) give the same bits as one group.
    @Test func tokenGroupsAreBitExact() throws {
        let m = ReferenceHarnessTests.models[0]
        let one = try Self.run(m, start: 250, tokens: 10, fast: true)
        let grouped = try Self.run(m, start: 250, tokens: 10, fast: true, splitGroup: 3)
        #expect(one == grouped)
        let ref = try Self.run(m, start: 250, tokens: 10, fast: false)
        #expect(Comparison(one, ref, atol: 1e-5, rtol: 1e-4).passed)
    }

    /// Rows past a token's position (later tokens' slots, block padding) hold
    /// garbage; attention must ignore them exactly as the reference does.
    @Test(arguments: [10, 60, 64, 100])
    func keysPastPositionAreIgnored(start: Int) throws {
        for m in ReferenceHarnessTests.models where m.available {
            for tokens in [1, 13] {
                let ref = try Self.run(m, start: start, tokens: tokens, fast: false, garbagePastStart: true)
                let fast = try Self.run(m, start: start, tokens: tokens, fast: true, garbagePastStart: true)
                let cmp = Comparison(fast, ref, atol: 1e-5, rtol: 1e-4)
                #expect(cmp.passed, "\(m.name) start \(start) tokens \(tokens): \(cmp)")
            }
        }
    }

    /// Head-batched attention gives the same bits however many tokens share a
    /// threadgroup (30 tokens from 50: across a block boundary, ragged groups).
    @Test func tokensPerGroupIsBitExact() throws {
        for m in ReferenceHarnessTests.models where m.available {
            let one = try Self.run(m, start: 50, tokens: 30, fast: true, garbagePastStart: true, tokensPerGroup: 1)
            for per in [3, 8] {
                let other = try Self.run(m, start: 50, tokens: 30, fast: true, garbagePastStart: true, tokensPerGroup: per)
                #expect(one == other, "\(m.name) tokens per group \(per)")
            }
        }
    }

    /// Scores large enough that exp overflows unless the true maximum over all
    /// keys is subtracted (keys spread over every simdgroup).
    @Test func largeScoresStayFinite() throws {
        let m = ReferenceHarnessTests.models[0]
        let ref = try Self.run(m, start: 40, tokens: 1, fast: false, cacheScale: 300)
        let fast = try Self.run(m, start: 40, tokens: 1, fast: true, cacheScale: 300)
        #expect(ref.allSatisfy(\.isFinite) && fast.allSatisfy(\.isFinite))
        let cmp = Comparison(fast, ref, atol: 1e-3, rtol: 1e-4)
        #expect(cmp.passed, "\(cmp)")
    }

    @Test func moonlightShapes() throws {
        try #require(TestPaths.hasMoonlightInt4, "Moonlight int4 not downloaded")
        let m = ReferenceHarnessTests.Model(name: "moonlight", weights: TestPaths.moonlightInt4, available: true)
        for (start, tokens) in [(31, 1), (1000, 1), (40, 4), (100, 30)] {
            let ref = try Self.run(m, start: start, tokens: tokens, fast: false)
            let fast = try Self.run(m, start: start, tokens: tokens, fast: true)
            let cmp = Comparison(fast, ref, atol: 1e-4, rtol: 1e-4)
            #expect(cmp.passed, "Moonlight start \(start) tokens \(tokens): \(cmp)")
        }
    }
}
