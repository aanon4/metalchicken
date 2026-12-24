import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Fused decode kernels against the separate dispatches they replace: each
/// must give bit-identical results.
@Suite struct FusedKernelTests {
    static func weight(_ ctx: MetalContext, _ values: [Float], dtype: DType, shape: [Int]) -> GPUTensor {
        let b: MTLBuffer
        if dtype == .bf16 {
            let raw = values.map { UInt16($0.bitPattern >> 16) }
            b = ctx.device.makeBuffer(bytes: raw, length: raw.count * 2, options: .storageModeShared)!
        } else {
            b = ctx.device.makeBuffer(bytes: values, length: values.count * 4, options: .storageModeShared)!
        }
        return GPUTensor(name: "w", dtype: dtype, shape: shape, slice: BufferSlice(b))
    }

    struct NormCase: Sendable, CustomTestStringConvertible {
        let dtype: DType, dim: Int, rows: Int
        var testDescription: String { "\(dtype.rawValue) dim \(dim) rows \(rows)" }
    }

    /// add_rms_norm == add, then rms_norm: the sum written back and the normed rows.
    @Test(arguments: [NormCase(dtype: .bf16, dim: 2048, rows: 1), NormCase(dtype: .bf16, dim: 216, rows: 5),
                      NormCase(dtype: .f32, dim: 300, rows: 3), NormCase(dtype: .bf16, dim: 7168, rows: 2)])
    func addRMSNormIsBitIdentical(_ c: NormCase) throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: UInt64(c.dim * 10 + c.rows))
        let n = c.rows * c.dim
        let x0 = (0..<n).map { _ in Float(rng.normal()) * 3 }
        let d = try ctx.floatBuffer((0..<n).map { _ in Float(rng.normal()) })
        let w = Self.weight(ctx, (0..<c.dim).map { _ in 1 + Float(rng.normal()) * 0.1 }, dtype: c.dtype, shape: [c.dim])

        let xa = try ctx.floatBuffer(x0), outA = try ctx.floatBuffer(count: n)
        try ctx.run { enc in
            try ops.add(enc, BufferSlice(xa), BufferSlice(d), out: BufferSlice(xa), count: n)
            try ops.rmsNorm(enc, x: BufferSlice(xa), weight: w, out: BufferSlice(outA), rows: c.rows, eps: 1e-6)
        }
        let xb = try ctx.floatBuffer(x0), outB = try ctx.floatBuffer(count: n)
        try ctx.run { enc in
            try ops.addRMSNorm(enc, x: BufferSlice(xb), delta: BufferSlice(d), weight: w, out: BufferSlice(outB),
                               rows: c.rows, eps: 1e-6)
        }
        #expect(xb.floats(count: n).map(\.bitPattern) == xa.floats(count: n).map(\.bitPattern))
        #expect(outB.floats(count: n).map(\.bitPattern) == outA.floats(count: n).map(\.bitPattern))
    }

    struct MLPCase: Sendable, CustomTestStringConvertible {
        let dtype: DType, hidden: Int, inter: Int, rows: Int
        var range: Range<Int>? = nil
        var testDescription: String { "\(dtype.rawValue) \(hidden)->\(inter) rows \(rows)" + (range.map { " units \($0)" } ?? "") }
    }

    /// linear_swiglu_fast == linear_fast (gate), linear_fast (up), swiglu, inside a whole MLP.
    @Test(arguments: [MLPCase(dtype: .bf16, hidden: 2048, inter: 1408, rows: 1),
                      MLPCase(dtype: .bf16, hidden: 216, inter: 130, rows: 9),
                      MLPCase(dtype: .f32, hidden: 96, inter: 50, rows: 15),
                      MLPCase(dtype: .bf16, hidden: 128, inter: 96, rows: 3, range: 32..<80)])
    func fusedSwiGLUIsBitIdentical(_ c: MLPCase) throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: UInt64(c.hidden * 7 + c.inter + c.rows))
        func mat(_ o: Int, _ i: Int) -> GPUTensor {
            Self.weight(ctx, (0..<(o * i)).map { _ in Float(rng.normal()) / Float(i).squareRoot() }, dtype: c.dtype,
                        shape: [o, i])
        }
        let gate = mat(c.inter, c.hidden), up = mat(c.inter, c.hidden), down = mat(c.hidden, c.inter)
        let w = SwiGLUWeights(gate: gate, up: up, down: down)
        let x = try ctx.floatBuffer((0..<(c.rows * c.hidden)).map { _ in Float(rng.normal()) })
        let s = try SwiGLUScratch(context: ctx, maxTokens: c.rows, intermediate: c.inter)
        func run(_ fused: Bool) throws -> [Float] {
            ops.fusedDecode = fused
            let out = try ctx.floatBuffer(count: c.rows * c.hidden)
            try ctx.run { enc in
                try ops.swiGLUMLP(enc, weights: w, x: BufferSlice(x), out: BufferSlice(out), rows: c.rows, scratch: s,
                                  intermediate: c.range)
            }
            return out.floats(count: c.rows * c.hidden)
        }
        let separate = try run(false), fused = try run(true)
        #expect(fused.map(\.bitPattern) == separate.map(\.bitPattern))
        #expect(fused.contains { $0 != 0 })
    }

    struct HyperCase: Sendable, CustomTestStringConvertible {
        let dtype: DType, hidden: Int, streams: Int, rank: Int, inject: Bool, tokens: Int
        var testDescription: String {
            "\(dtype.rawValue) \(streams) x \(hidden) rank \(rank)\(inject ? " inject" : "") tokens \(tokens)"
        }
    }

    /// hc_down_inject + hc_up_mix == norm, linear (wide) down, scale_silu,
    /// linear (fast) up, hc_mix and linear (wide) inject.
    @Test(arguments: [HyperCase(dtype: .bf16, hidden: 2048, streams: 4, rank: 256, inject: true, tokens: 1),
                      HyperCase(dtype: .bf16, hidden: 256, streams: 3, rank: 32, inject: true, tokens: 13),
                      HyperCase(dtype: .f32, hidden: 200, streams: 3, rank: 40, inject: false, tokens: 5)])
    func hyperReadIsBitIdentical(_ c: HyperCase) throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: UInt64(c.hidden + c.rank + c.tokens))
        let width = c.streams * c.hidden
        func rand(_ n: Int, _ s: Float) -> [Float] { (0..<n).map { _ in Float(rng.normal()) * s } }
        let w = HyperWeights(norm: Self.weight(ctx, rand(width, 0.1), dtype: c.dtype, shape: [width]),
                             down: Self.weight(ctx, rand(c.rank * width, 0.05), dtype: c.dtype, shape: [c.rank, width]),
                             up: Self.weight(ctx, rand(width * c.rank, 0.2), dtype: c.dtype, shape: [width, c.rank]),
                             inject: c.inject ? Self.weight(ctx, rand(c.streams * width, 0.05), dtype: c.dtype,
                                                            shape: [c.streams, width]) : nil)
        let x = try ctx.floatBuffer(rand(c.tokens * width, 2))
        func run(fused: Bool) throws -> [Float] {
            ops.fusedDecode = fused
            #expect(ops.canFuseHyperRead(w, tokens: c.tokens) == fused)
            let scratch = try HyperScratch(context: ctx, maxTokens: c.tokens, hidden: c.hidden, streams: c.streams,
                                           rank: c.rank)
            let mixed = try ctx.floatBuffer(count: c.tokens * c.hidden)
            try ctx.run { enc in
                try ops.hyperRead(enc, w: w, streams: BufferSlice(x), mixed: BufferSlice(mixed), tokens: c.tokens,
                                  hidden: c.hidden, count: c.streams, eps: 1e-6, scratch: scratch)
            }
            return mixed.floats(count: c.tokens * c.hidden)
                + scratch.down.floats(count: c.tokens * c.rank)
                + (c.inject ? scratch.inject.floats(count: c.tokens * c.streams) : [])
        }
        let plain = try run(fused: false), fused = try run(fused: true)
        #expect(plain.contains { $0 != 0 })
        #expect(fused == plain)
    }
}
