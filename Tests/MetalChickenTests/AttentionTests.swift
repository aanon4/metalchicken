import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Absorbed MLA attention (reference kernels) against transformers' attention
/// output for every layer, run as one prefill and as prefill + decode steps.
@Suite struct AttentionTests {
    typealias Model = ReferenceHarnessTests.Model

    /// Tolerance for attention output: the absorbed form reorders float32 sums
    /// relative to transformers' expanded form.
    static let atol: Float = 1e-5, rtol: Float = 1e-4

    /// Runs attention for layer `layer` over the reference prompt split into
    /// chunks of the given sizes, returning [tokens, hidden].
    static func run(_ s: GPUOpsTests.Setup, layer: Int, chunks: [Int]) throws -> [Float] {
        let m = s.mla, t = s.tokens, hidden = s.hidden
        precondition(chunks.reduce(0, +) == t)
        let attn = try MLAAttention(context: s.ctx, spec: m, rope: s.arch.rope, eps: s.arch.rmsNormEps)
        let weights = try MLAWeights(weights: s.weights, prefix: "model.layers.\(layer).self_attn", spec: m, hidden: hidden)
        let cache = try KVCache(context: s.ctx, spec: m, numLayers: 1, maxPositions: t)
        let scratch = try MLAScratch(context: s.ctx, spec: m, maxTokens: chunks.max()!, maxContext: t)
        let x = try s.input("layers.\(layer).attn_norm")
        let out = try s.ctx.floatBuffer(count: t * hidden)
        var start = 0
        for n in chunks {
            let positions = try s.ctx.int32Buffer((start..<(start + n)).map(Int32.init))
            try s.ctx.run { enc in
                try attn.encode(enc, ops: s.ops, weights: weights,
                                x: BufferSlice(x, offset: start * hidden * 4),
                                out: BufferSlice(out, offset: start * hidden * 4),
                                tokens: n, startPosition: start, positions: BufferSlice(positions),
                                cache: cache.layers[0], scratch: scratch)
            }
            start += n
        }
        return out.floats(count: t * hidden)
    }

    @Test(arguments: GPUOpsTests.models)
    func prefillMatchesReference(_ model: Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        for i in 0..<s.arch.numLayers {
            let got = try Self.run(s, layer: i, chunks: [s.tokens])
            let c = Comparison(got, try s.expected("layers.\(i).attn_out"), atol: Self.atol, rtol: Self.rtol)
            #expect(c.passed, "\(model.name) layer \(i) attn_out: \(c)")
        }
    }

    /// Prefill of all but three tokens, then three single-token decode steps:
    /// must match the reference too (cache rows written in earlier calls are
    /// read back correctly, positions and causal limits line up).
    @Test(arguments: GPUOpsTests.models)
    func prefillThenDecodeMatchesReference(_ model: Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        let chunks = [s.tokens - 3, 1, 1, 1]
        for i in 0..<s.arch.numLayers {
            let got = try Self.run(s, layer: i, chunks: chunks)
            let c = Comparison(got, try s.expected("layers.\(i).attn_out"), atol: Self.atol, rtol: Self.rtol)
            #expect(c.passed, "\(model.name) layer \(i) chunks \(chunks): \(c)")
        }
    }

    /// Splitting the prompt into chunks must not change results at all: each
    /// query's sums run over the same cache rows in the same order.
    @Test(arguments: GPUOpsTests.models)
    func chunkingIsBitExact(_ model: Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        let whole = try Self.run(s, layer: 0, chunks: [s.tokens])
        let split = try Self.run(s, layer: 0, chunks: [2, s.tokens - 5, 1, 2])
        #expect(whole == split)
    }
}
