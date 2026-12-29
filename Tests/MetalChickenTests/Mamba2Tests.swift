import Foundation
import Metal
import Testing
@testable import MetalChicken

/// The Mamba2 block (Engine/Mamba2.swift, recurrent/mamba2.metal) on the
/// synthetic Granite 4.0-H and Bamba fixtures: against transformers' mixer
/// outputs, across chunkings, and the speculative mid-step state.
@Suite struct Mamba2Tests {
    static let models = ["synthetic-granite", "synthetic-bamba"].map {
        ReferenceHarnessTests.Model(name: $0, weights: TestPaths.fixtures.appendingPathComponent("models/\($0)"),
                                    available: true)
    }

    struct Layer {
        let index: Int
        let weights: Mamba2Weights
    }

    static func layers(_ s: GPUOpsTests.Setup) throws -> [Layer] {
        try s.arch.layers.compactMap { l in
            guard case .mamba2(let m) = l.mixer else { return nil }
            return Layer(index: l.index, weights: try Mamba2Weights(weights: s.weights, prefix: "model.layers.\(l.index).mamba",
                                                                   spec: m, hidden: s.hidden))
        }
    }

    /// Runs the block over `x` [tokens, hidden] in `chunks` from a zero
    /// state; returns the outputs and the final recurrent and conv state.
    /// `mid`: a 2-token chunk whose state after its first token goes to a
    /// third slot (returned as the last element).
    /// `kernels`: the scan's kernel family (`Ops.mamba2Kernels`); chunks of
    /// `chunkFrom` tokens or more run the chunked scan (0: never).
    static func run(_ s: GPUOpsTests.Setup, _ l: Layer, x: [Float], chunks: [Int], midChunk: Int? = nil,
                    kernels: KernelFamily = .fast, chunkFrom: Int = 0) throws
        -> (out: [Float], recurrent: [Float], conv: [Float], mid: [Float]) {
        let m = l.weights.spec, h = s.hidden
        let ops = s.ops
        ops.mamba2Kernels = kernels
        ops.mamba2ChunkFrom = chunkFrom
        let tokens = chunks.reduce(0, +)
        let state = try DeltaNetState(context: s.ctx, spec: m, slots: 3)
        for i in 0..<3 { state.clear(slot: i) }
        let scratch = try Mamba2Scratch(context: s.ctx, spec: m, maxTokens: chunks.max()!)
        var out: [Float] = []
        var start = 0, slot = 0
        for (ci, n) in chunks.enumerated() {
            let xb = try s.ctx.floatBuffer(Array(x[(start * h)..<((start + n) * h)]))
            let ob = try s.ctx.floatBuffer(count: n * h)
            let mid = ci == midChunk ? 2 : nil
            try s.ctx.run { enc in
                try ops.mamba2(enc, w: l.weights, x: BufferSlice(xb), out: BufferSlice(ob), tokens: n,
                                 sequences: [Ops.DeltaNetSequence(row: 0, tokens: n, state: state, from: slot,
                                                                  to: 1 - slot, mid: mid)],
                                 scratch: scratch)
            }
            out += ob.floats(count: n * h)
            slot = 1 - slot
            start += n
        }
        precondition(start == tokens)
        let r = m.numHeads * m.headDim * m.stateSize, c = (m.convKernel - 1) * m.convDim
        return (out, state.recurrent[slot].floats(count: r), state.conv[slot].floats(count: c),
                state.recurrent[2].floats(count: r))
    }

    static let families: [KernelFamily] = [.fast, .reference]
    static let cases = models.flatMap { m in families.map { (m, $0) } }

    @Test(arguments: cases)
    func mixerMatchesTransformers(_ model: ReferenceHarnessTests.Model, _ kernels: KernelFamily) throws {
        let s = try GPUOpsTests.Setup(model)
        let ls = try Self.layers(s)
        #expect(ls.count == 3)
        for l in ls {
            let p = "layers.\(l.index)"
            let got = try Self.run(s, l, x: try s.expected("\(p).attn_norm"), chunks: [s.tokens], kernels: kernels).out
            // transformers runs the chunked SSD algorithm (chunks of 8) for the
            // prompt; ours is the per-token recurrence: equal to rounding.
            expectClose(got, try s.expected("\(p).attn_out"), atol: 2e-5, rtol: 1e-4, "\(p) Mamba2 output")
        }
    }

    /// The chunked scan (one partial group of the fixture's tokens, or
    /// groups after a per-token chunk) against transformers and the
    /// per-token scan; the state it leaves continues as the per-token one.
    @Test(arguments: models)
    func chunkedScanMatchesTransformers(_ model: ReferenceHarnessTests.Model) throws {
        let s = try GPUOpsTests.Setup(model)
        for l in try Self.layers(s) {
            let p = "layers.\(l.index)"
            let x = try s.expected("\(p).attn_norm")
            #expect(s.ops.usesChunkedMamba2(l.weights.spec, tokens: s.ops.mamba2ChunkFrom))
            let c = try Self.run(s, l, x: x, chunks: [s.tokens], chunkFrom: 1)
            expectClose(c.out, try s.expected("\(p).attn_out"), atol: 2e-5, rtol: 1e-4, "\(p) chunked output")
            let f = try Self.run(s, l, x: x, chunks: [s.tokens])
            #expect(c.out != f.out, "the chunked kernels ran")
            expectClose(c.recurrent, f.recurrent, atol: 1e-5, rtol: 1e-4, "\(p) chunked state")
            let split = try Self.run(s, l, x: x, chunks: [2, s.tokens - 2], chunkFrom: 3)
            expectClose(split.out, try s.expected("\(p).attn_out"), atol: 2e-5, rtol: 1e-4, "\(p) per token, then chunked")
        }
    }

    /// The fast scan (state rows in registers, sums by simd_sum) against
    /// the reference scan: outputs and states close.
    @Test(arguments: models)
    func fastScanMatchesReference(_ model: ReferenceHarnessTests.Model) throws {
        let s = try GPUOpsTests.Setup(model)
        for l in try Self.layers(s) {
            let x = try s.expected("layers.\(l.index).attn_norm")
            let f = try Self.run(s, l, x: x, chunks: [5, 2, 5], midChunk: 1, kernels: .fast)
            let r = try Self.run(s, l, x: x, chunks: [5, 2, 5], midChunk: 1, kernels: .reference)
            expectClose(f.out, r.out, atol: 1e-6, rtol: 1e-5, "layer \(l.index) outputs")
            expectClose(f.recurrent, r.recurrent, atol: 1e-6, rtol: 1e-5, "layer \(l.index) state")
            expectClose(f.mid, r.mid, atol: 1e-6, rtol: 1e-5, "layer \(l.index) mid state")
            #expect(f.conv == r.conv)
        }
    }

    /// The state carries across chunks: any split gives the same bits.
    @Test(arguments: cases)
    func chunkingsAreBitIdentical(_ model: ReferenceHarnessTests.Model, _ kernels: KernelFamily) throws {
        let s = try GPUOpsTests.Setup(model)
        for l in try Self.layers(s) {
            let x = try s.expected("layers.\(l.index).attn_norm")
            let whole = try Self.run(s, l, x: x, chunks: [s.tokens], kernels: kernels)
            for chunks in [[5, 1, 6], [1, 1, 1, 9], [11, 1]] {
                let split = try Self.run(s, l, x: x, chunks: chunks, kernels: kernels)
                #expect(split.out == whole.out, "layer \(l.index) chunks \(chunks): outputs")
                #expect(split.recurrent == whole.recurrent, "layer \(l.index) chunks \(chunks): recurrent state")
                #expect(split.conv == whole.conv, "layer \(l.index) chunks \(chunks): conv state")
            }
        }
    }

    /// A 2-token step's mid state is the state after its first token alone.
    @Test(arguments: cases)
    func midStateIsAfterFirstToken(_ model: ReferenceHarnessTests.Model, _ kernels: KernelFamily) throws {
        let s = try GPUOpsTests.Setup(model)
        for l in try Self.layers(s) {
            let x = try s.expected("layers.\(l.index).attn_norm")
            let withMid = try Self.run(s, l, x: Array(x[0..<(7 * s.hidden)]), chunks: [5, 2], midChunk: 1, kernels: kernels)
            let six = try Self.run(s, l, x: Array(x[0..<(6 * s.hidden)]), chunks: [5, 1], kernels: kernels)
            #expect(withMid.mid == six.recurrent, "layer \(l.index): mid state")
            #expect(withMid.mid.contains { $0 != 0 })
        }
    }
}
