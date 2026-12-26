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
                      HyperCase(dtype: .bf16, hidden: 256, streams: 4, rank: 64, inject: true, tokens: 2),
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
                                  hidden: c.hidden, count: c.streams, norm: NormSpec(eps: 1e-6, weightOffset: 1),
                                  scratch: scratch)
            }
            return mixed.floats(count: c.tokens * c.hidden)
                + scratch.down.floats(count: c.tokens * c.rank)
                + (c.inject ? scratch.inject.floats(count: c.tokens * c.streams) : [])
        }
        let plain = try run(fused: false), fused = try run(fused: true)
        #expect(plain.contains { $0 != 0 })
        #expect(fused == plain)
    }

    struct DeltaCase: Sendable, CustomTestStringConvertible {
        let dtype: DType, gateDType: DType, hidden: Int, kHeads: Int, vHeads: Int, kDim: Int, vDim: Int, taps: Int
        let tokens: Int
        var testDescription: String {
            "\(dtype.rawValue)/\(gateDType.rawValue) hidden \(hidden) k \(kHeads)x\(kDim) v \(vHeads)x\(vDim) "
                + "taps \(taps) tokens \(tokens)"
        }
    }

    /// deltanet_ba_gates, deltanet_conv_norm and norm_rows_gate == the b and
    /// a projections (wide) + deltanet_gates, causal_conv_silu +
    /// conv_state_update + deltanet_qk_norm, and norm_rows + mul_sigmoid:
    /// the block output and the next conv and recurrent states, from a
    /// random state. The last case's b and a are not wide (gates unfused).
    @Test(arguments: [DeltaCase(dtype: .bf16, gateDType: .f32, hidden: 2048, kHeads: 16, vHeads: 32, kDim: 128, vDim: 128,
                                taps: 4, tokens: 1),
                      DeltaCase(dtype: .bf16, gateDType: .bf16, hidden: 256, kHeads: 2, vHeads: 6, kDim: 40, vDim: 24,
                                taps: 4, tokens: 5),
                      DeltaCase(dtype: .f32, gateDType: .f32, hidden: 160, kHeads: 3, vHeads: 3, kDim: 64, vDim: 16,
                                taps: 3, tokens: 13),
                      DeltaCase(dtype: .f32, gateDType: .bf16, hidden: 48, kHeads: 2, vHeads: 8, kDim: 32, vDim: 8,
                                taps: 2, tokens: 3)])
    func deltaNetIsBitIdentical(_ c: DeltaCase) throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: UInt64(c.hidden + c.kDim + c.tokens))
        func rand(_ n: Int, _ s: Float) -> [Float] { (0..<n).map { _ in Float(rng.normal()) * s } }
        let d = GatedDeltaNetSpec(numKeyHeads: c.kHeads, numValueHeads: c.vHeads, keyHeadDim: c.kDim,
                                  valueHeadDim: c.vDim, convKernel: c.taps)
        func wt(_ shape: [Int], _ s: Float, _ dtype: DType? = nil) -> GPUTensor {
            Self.weight(ctx, rand(shape.reduce(1, *), s), dtype: dtype ?? c.dtype, shape: shape)
        }
        let h = c.hidden, sc = 1 / Float(h).squareRoot()
        let w = DeltaNetWeights(spec: d, qkv: wt([d.convDim, h], sc), z: wt([d.valueDim, h], sc),
                                b: wt([c.vHeads, h], sc), a: wt([c.vHeads, h], sc), conv: wt([d.convDim, 1, c.taps], 0.5),
                                aLog: wt([c.vHeads], 0.5, c.gateDType), dtBias: wt([c.vHeads], 0.5, c.gateDType),
                                norm: wt([c.vDim], 0.5), out: wt([h, d.valueDim], 1 / Float(d.valueDim).squareRoot()))
        let x = try ctx.floatBuffer(rand(c.tokens * h, 1))
        let recurrent0 = rand(c.vHeads * c.kDim * c.vDim, 0.3), conv0 = rand((c.taps - 1) * d.convDim, 1)
        func run(fused: Bool) throws -> [Float] {
            ops.fusedDecode = fused
            if c.vHeads * 8 <= h { #expect(ops.canFuseDeltaNetGates(w, tokens: c.tokens) == fused) }
            else { #expect(!ops.canFuseDeltaNetGates(w, tokens: c.tokens)) }
            let state = try DeltaNetState(context: ctx, spec: d, slots: 2)
            recurrent0.withUnsafeBytes { state.recurrent[0].contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            conv0.withUnsafeBytes { state.conv[0].contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            let scratch = try DeltaNetScratch(context: ctx, spec: d, maxTokens: c.tokens)
            let out = try ctx.floatBuffer(count: c.tokens * h)
            try ctx.run { enc in
                try ops.deltaNet(enc, w: w, x: BufferSlice(x), out: BufferSlice(out), tokens: c.tokens, state: state,
                                 from: 0, to: 1, eps: 1e-6, scratch: scratch)
            }
            return out.floats(count: c.tokens * h) + state.conv[1].floats(count: conv0.count)
                + state.recurrent[1].floats(count: recurrent0.count)
        }
        let plain = try run(fused: false), fused = try run(fused: true)
        #expect(plain.contains { $0 != 0 })
        #expect(plain.allSatisfy { $0.isFinite })
        #expect(fused == plain)
    }
}
