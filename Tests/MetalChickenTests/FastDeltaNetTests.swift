import Foundation
import Metal
import Testing
@testable import MetalChicken

/// recurrent/deltanet_fast (register-state recurrence) against recurrent/deltanet's
/// deltanet_recurrent on random inputs.
@Suite struct FastDeltaNetTests {
    struct Shape { var kHeads, vHeads, kDim, vDim: Int }

    static let shapes: [Shape] = [
        Shape(kHeads: 16, vHeads: 32, kDim: 128, vDim: 128),   // Qwen4
        Shape(kHeads: 2, vHeads: 6, kDim: 40, vDim: 18),       // dims not multiples of 32 or 4
        Shape(kHeads: 3, vHeads: 3, kDim: 256, vDim: 8),       // the largest key dim
    ]

    /// Runs `tokens` tokens in `chunks` from a random state; returns every
    /// token's output, then the final state.
    static func run(_ sh: Shape, tokens: Int, chunks: [Int], fast: Bool, chunked: Bool = false,
                    decayScale: Float = 0.3, tensorHalves: Int? = nil, roundKeys: Bool = false,
                    scale: Float = 1, betaShift: Float = 0) throws -> [Float] {
        let ctx = try MetalContext.accurate(tensorHalves: tensorHalves ?? 2), ops = Ops(context: ctx)
        ops.deltaNetKernels = tensorHalves != nil ? .tensor : fast ? .fast : .reference
        ops.deltaNetChunkFrom = chunked ? 16 : 0
        var rng = SplitMix(seed: 5)
        func randoms(_ n: Int, _ f: (Float) -> Float = { $0 }) -> [Float] { (0..<n).map { _ in f(Float(rng.normal())) } }
        // q, k unit-norm-ish rows (as after deltanet_qk_norm), beta and decay in (0, 1).
        func unitRows(_ rows: Int, _ dim: Int) -> [Float] {
            var x = randoms(rows * dim)
            for r in 0..<rows {
                let n = (0..<dim).reduce(Float(0)) { $0 + x[r * dim + $1] * x[r * dim + $1] }.squareRoot()
                for i in 0..<dim { x[r * dim + i] /= n }
            }
            return roundKeys ? x.map { Float(Float16($0)) } : x
        }
        let convDim = 2 * sh.kHeads * sh.kDim + sh.vHeads * sh.vDim
        let qAll = unitRows(tokens * sh.kHeads, sh.kDim), kAll = unitRows(tokens * sh.kHeads, sh.kDim)
        let convAll = randoms(tokens * convDim) { scale * $0 }
        let betaAll = randoms(tokens * sh.vHeads) { 1 / (1 + exp(betaShift - $0)) }
        let decayAll = randoms(tokens * sh.vHeads) { exp(-decayScale * abs($0)) }
        let stateCount = sh.vHeads * sh.kDim * sh.vDim
        let states = [try ctx.floatBuffer(randoms(stateCount) { betaShift == 0 ? 0.5 * scale * $0 : 0 }), try ctx.floatBuffer(count: stateCount)]
        let maxChunk = chunks.max()!
        let qn = try ctx.floatBuffer(count: maxChunk * sh.kHeads * sh.kDim)
        let kn = try ctx.floatBuffer(count: maxChunk * sh.kHeads * sh.kDim)
        let conv = try ctx.floatBuffer(count: maxChunk * convDim)
        let beta = try ctx.floatBuffer(count: maxChunk * sh.vHeads), decay = try ctx.floatBuffer(count: maxChunk * sh.vHeads)
        let core = try ctx.floatBuffer(count: maxChunk * sh.vHeads * sh.vDim)
        let scratch = chunked ? try ctx.floatBuffer(count: Ops.deltaNetChunkScratchFloats(
            kDim: sh.kDim, vDim: sh.vDim, vHeads: sh.vHeads, tokens: maxChunk)) : nil
        func fill(_ b: MTLBuffer, _ all: [Float], _ start: Int, _ n: Int, _ width: Int) {
            all[(start * width)..<((start + n) * width)].withUnsafeBytes {
                b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
        }
        var out: [Float] = []
        var start = 0, slot = 0
        for n in chunks {
            fill(qn, qAll, start, n, sh.kHeads * sh.kDim); fill(kn, kAll, start, n, sh.kHeads * sh.kDim)
            fill(conv, convAll, start, n, convDim)
            fill(beta, betaAll, start, n, sh.vHeads); fill(decay, decayAll, start, n, sh.vHeads)
            let dp = Ops.DeltaParams(tokens: UInt32(n), kHeads: UInt32(sh.kHeads), vHeads: UInt32(sh.vHeads),
                                     kDim: UInt32(sh.kDim), vDim: UInt32(sh.vDim), convDim: UInt32(convDim))
            try ctx.run { enc in
                try ops.deltaNetRecurrence(enc, qn: qn, kn: kn, conv: conv, beta: BufferSlice(beta), decay: BufferSlice(decay),
                                           stateIn: states[slot], stateOut: states[1 - slot], core: core, params: dp,
                                           chunkScratch: scratch)
            }
            out += core.floats(count: n * sh.vHeads * sh.vDim)
            slot = 1 - slot
            start += n
            if tensorHalves != nil && n >= 16 {
                #expect(ops.pipelineNames.contains { $0.hasPrefix("deltanet_tensor_scan") })
            }
        }
        precondition(start == tokens)
        return out + states[slot].floats(count: stateCount)
    }

    /// Close to the reference over a long sequence, for prefill, decode and
    /// mixed chunks (outputs and final state).
    @Test(arguments: shapes.indices)
    func matchesReference(_ i: Int) throws {
        let sh = Self.shapes[i], n = 300
        let ref = try Self.run(sh, tokens: n, chunks: [n], fast: false)
        #expect(ref.contains { $0 != 0 })
        for chunks in [[n], [1, 130, 1, 64, 104], Array(repeating: 1, count: n)] {
            let fast = try Self.run(sh, tokens: n, chunks: chunks, fast: true)
            expectClose(fast, ref, atol: 1e-5, rtol: 1e-4, "shape \(i) chunks \(chunks.prefix(3))")
        }
    }

    /// The state between chunks is stored exactly, so chunking changes nothing.
    @Test(arguments: shapes.indices)
    func chunkingIsBitIdentical(_ i: Int) throws {
        let sh = Self.shapes[i], n = 120
        let whole = try Self.run(sh, tokens: n, chunks: [n], fast: true)
        #expect(try Self.run(sh, tokens: n, chunks: [7, 1, 100, 12], fast: true) == whole)
        #expect(try Self.run(sh, tokens: n, chunks: Array(repeating: 1, count: n), fast: true) == whole)
    }

    /// Shapes the chunked kernels take (kDim % 8, kDim <= 128, vDim % 16).
    static let chunkShapes: [Shape] = [
        Shape(kHeads: 16, vHeads: 32, kDim: 128, vDim: 128),   // Qwen4
        Shape(kHeads: 2, vHeads: 4, kDim: 40, vDim: 32),
        Shape(kHeads: 1, vHeads: 2, kDim: 128, vDim: 16),
    ]

    /// The chunked recurrence (groups of 32 on matrix units) is close to the
    /// reference: whole and partial groups, chunks below the threshold
    /// (per-token kernel) mixed in, ordinary and very strong decay. At the
    /// Qwen4 shape the oracle is the per-token fast kernel (itself checked
    /// against the reference above): the reference takes ~140 ms per run
    /// there, and several at once trip the GPU watchdog.
    @Test(arguments: chunkShapes.indices, [Float(0.3), 30])
    func chunkedMatchesReference(_ i: Int, decayScale: Float) throws {
        let sh = Self.chunkShapes[i], n = 300
        let ref = try Self.run(sh, tokens: n, chunks: [n], fast: i == 0, decayScale: decayScale)
        #expect(ref.allSatisfy(\.isFinite) && ref.contains { $0 != 0 })
        for chunks in [[n], [1, 130, 1, 64, 104], [17, 33, 250]] {
            let c = try Self.run(sh, tokens: n, chunks: chunks, fast: true, chunked: true, decayScale: decayScale)
            expectClose(c, ref, atol: 2e-5, rtol: 2e-4, "shape \(i) decay \(decayScale) chunks \(chunks.prefix(3))")
        }
    }
}
