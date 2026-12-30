import Foundation
import Metal
import Testing
@testable import MetalChicken

/// mamba2_scan_fast (state rows in registers) and the chunked scan
/// (recurrent/mamba2_chunked) against the reference mamba2_scan on random
/// inputs, at shapes the fixtures do not reach: every entries-per-lane and
/// state-fragment variant, partial lanes, partial token groups.
@Suite struct Mamba2ScanTests {
    static let specs: [Mamba2Spec] = [
        .init(numHeads: 48, headDim: 64, stateSize: 128, groups: 1, convKernel: 4, convBias: true,
              projBias: false, normEps: 1e-5),                                          // Granite 4.0-H
        .init(numHeads: 6, headDim: 7, stateSize: 33, groups: 3, convKernel: 4, convBias: true,
              projBias: false, normEps: 1e-5),                                          // 2 per lane, partial
        .init(numHeads: 4, headDim: 5, stateSize: 256, groups: 2, convKernel: 4, convBias: true,
              projBias: false, normEps: 1e-5),                                          // the largest state
        .init(numHeads: 2, headDim: 3, stateSize: 20, groups: 1, convKernel: 4, convBias: true,
              projBias: false, normEps: 1e-5),                                          // under one lane each
    ]

    /// Shapes the chunked scan takes (state % 8, head dim % 8).
    static let chunkedSpecs: [Mamba2Spec] = [
        specs[0],
        .init(numHeads: 8, headDim: 16, stateSize: 16, groups: 2, convKernel: 4, convBias: true,
              projBias: false, normEps: 1e-5),                                          // the fixtures
        .init(numHeads: 4, headDim: 40, stateSize: 256, groups: 2, convKernel: 4, convBias: true,
              projBias: false, normEps: 1e-5),                                          // partial row block, NF 32
        .init(numHeads: 3, headDim: 8, stateSize: 8, groups: 3, convKernel: 4, convBias: true,
              projBias: false, normEps: 1e-5),                                          // NF 1
        .init(numHeads: 4, headDim: 64, stateSize: 64, groups: 1, convKernel: 4, convBias: true,
              projBias: false, normEps: 1e-5),                                          // NF 8
    ]

    /// Runs `chunks` from a random state; returns every output, the final
    /// state, then the state after the first token of the chunk `midChunk`.
    /// Chunks of `chunkFrom` tokens or more run the chunked scan (0: never).
    static func run(_ m: Mamba2Spec, chunks: [Int], midChunk: Int, kernels: KernelFamily,
                    chunkFrom: Int = 0) throws -> [Float] {
        let ctx = try MetalContext.accurate()
        let ops = Ops(context: ctx)
        ops.mamba2Kernels = kernels
        ops.mamba2ChunkFrom = chunkFrom
        let scratch = try ctx.floatBuffer(count: Ops.mamba2ChunkScratchFloats(m, tokens: chunks.max()!))
        var rng = SplitMix(seed: 11)
        func randoms(_ n: Int, _ f: (Float) -> Float = { $0 }) -> [Float] { (0..<n).map { _ in f(Float(rng.normal())) } }
        let tokens = chunks.reduce(0, +)
        let conv = randoms(tokens * m.convDim)
        let dt = randoms(tokens * m.numHeads) { log(1 + exp($0)) }
        let hp = randoms(3 * m.numHeads)
        // As mamba2_gates: decay = exp(-exp(A_log) dt).
        let decay = dt.indices.map { exp(dt[$0] * -exp(hp[$0 % m.numHeads])) }
        let head = try ctx.floatBuffer(hp)
        let stateCount = m.numHeads * m.headDim * m.stateSize
        let states = try (0..<3).map { _ in try ctx.floatBuffer(count: stateCount) }
        memcpy(states[0].contents(), randoms(stateCount), stateCount * 4)
        let y = try ctx.floatBuffer(count: tokens * m.innerDim)
        var start = 0, slot = 0
        for (ci, n) in chunks.enumerated() {
            let cb = try ctx.floatBuffer(Array(conv[(start * m.convDim)..<((start + n) * m.convDim)]))
            let db = try ctx.floatBuffer(Array(dt[(start * m.numHeads)..<((start + n) * m.numHeads)]))
            let ab = try ctx.floatBuffer(Array(decay[(start * m.numHeads)..<((start + n) * m.numHeads)]))
            try ctx.run { enc in
                try ops.mamba2Scan(enc, spec: m, params: Ops.mamba2Params(m, tokens: n), tokens: n,
                                   conv: BufferSlice(cb), dt: BufferSlice(db), decay: BufferSlice(ab),
                                   headParams: BufferSlice(head), stateIn: BufferSlice(states[slot]),
                                   stateOut: BufferSlice(states[1 - slot]),
                                   stateMid: ci == midChunk ? BufferSlice(states[2]) : nil,
                                   y: BufferSlice(y, offset: start * m.innerDim * 4), chunkScratch: scratch)
            }
            slot = 1 - slot
            start += n
        }
        return y.floats(count: tokens * m.innerDim) + states[slot].floats(count: stateCount)
            + states[2].floats(count: stateCount)
    }

    @Test(arguments: specs)
    func fastMatchesReference(_ m: Mamba2Spec) throws {
        let chunks = [7, 2, 1, 23]
        let fast = try Self.run(m, chunks: chunks, midChunk: 1, kernels: .fast)
        let ref = try Self.run(m, chunks: chunks, midChunk: 1, kernels: .reference)
        expectClose(fast, ref, atol: 1e-4, rtol: 1e-4, "state \(m.stateSize)")
        // Another chunking (its mid state also after 8 tokens) gives the
        // same bits: outputs, final and mid states.
        #expect(try Self.run(m, chunks: [7, 3, 23], midChunk: 1, kernels: .fast) == fast)
    }

    @Test(arguments: chunkedSpecs)
    func chunkedMatchesReference(_ m: Mamba2Spec) throws {
        let ops = Ops(context: try MetalContext.accurate())
        ops.mamba2ChunkFrom = 16
        #expect(ops.usesChunkedMamba2(m, tokens: 16) && !ops.usesChunkedMamba2(m, tokens: 15))
        // Whole and partial token groups, a short chunk between (per token,
        // with the mid state), several groups in one chunk.
        let chunks = [40, 3, 96, 17]
        let chunked = try Self.run(m, chunks: chunks, midChunk: 1, kernels: .fast, chunkFrom: 16)
        let ref = try Self.run(m, chunks: chunks, midChunk: 1, kernels: .reference)
        expectClose(chunked, ref, atol: 2e-4, rtol: 2e-4, "state \(m.stateSize)")
        #expect(chunked != (try Self.run(m, chunks: chunks, midChunk: 1, kernels: .fast)), "the chunked kernels ran")
        #expect(try Self.run(m, chunks: chunks, midChunk: 1, kernels: .fast, chunkFrom: 16) == chunked)
    }
}

extension Mamba2Spec: CustomTestStringConvertible {
    public var testDescription: String { "\(numHeads)x\(headDim) state \(stateSize) groups \(groups)" }
}
