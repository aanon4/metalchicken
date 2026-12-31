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
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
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

    /// linear_swiglu_fast == linear_fast (gate), linear_fast (up), swiglu, inside a whole MLP; so linear_decode_swiglu.
    @Test(arguments: [MLPCase(dtype: .bf16, hidden: 2048, inter: 1408, rows: 1),
                      MLPCase(dtype: .bf16, hidden: 216, inter: 130, rows: 9),
                      MLPCase(dtype: .f32, hidden: 96, inter: 50, rows: 15),
                      MLPCase(dtype: .bf16, hidden: 128, inter: 96, rows: 3),
                      MLPCase(dtype: .bf16, hidden: 128, inter: 96, rows: 3, range: 32..<80)], [KernelFamily.fast, .tensor])
    func fusedSwiGLUIsBitIdentical(_ c: MLPCase, decode: KernelFamily) throws {
        guard decode == .fast || hasNeuralAccelerators else { return }
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.decodeKernels = decode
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

    struct MultiCase: Sendable, CustomTestStringConvertible {
        let dtype: String, outs: [Int], inDim: Int, rows: Int
        var testDescription: String { "\(dtype) \(outs) x \(inDim) rows \(rows)" }
    }

    /// linear_fast_multi (attention q, k, v) == one linear_fast per part,
    /// for float, BF16 and int4 weights, 2 and 3 parts, ragged outputs,
    /// every row block; parts that would not run linear_fast fall back.
    @Test(arguments: [MultiCase(dtype: "bf16", outs: [2048, 512, 512], inDim: 2048, rows: 1),
                      MultiCase(dtype: "bf16", outs: [96, 40, 40], inDim: 64, rows: 3),
                      MultiCase(dtype: "f32", outs: [37, 21], inDim: 128, rows: 6),
                      MultiCase(dtype: "int4", outs: [64, 33, 48], inDim: 256, rows: 2),
                      MultiCase(dtype: "int4", outs: [64, 32, 32], inDim: 128, rows: 8),
                      MultiCase(dtype: "bf16", outs: [64, 4, 64], inDim: 512, rows: 1)])   // a wide part: no fusion
    func multiLinearIsBitIdentical(_ c: MultiCase) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: UInt64(c.inDim * 7 + c.rows + c.outs.reduce(0, +)))
        let ws: [GPUTensor] = try c.outs.enumerated().map { i, o in
            if c.dtype == "int4" { return try Int4LinearTests.weights(ctx, out: o, inDim: c.inDim, group: 32, seed: UInt64(i + 1)).int4 }
            return Self.weight(ctx, (0..<(o * c.inDim)).map { _ in Float(rng.normal()) / Float(c.inDim).squareRoot() },
                               dtype: c.dtype == "bf16" ? .bf16 : .f32, shape: [o, c.inDim])
        }
        let x = try ctx.floatBuffer((0..<(c.rows * c.inDim)).map { _ in Float(rng.normal()) })
        func run(_ fused: Bool) throws -> [[Float]] {
            ops.fusedDecode = fused
            let outs = try c.outs.map { try ctx.floatBuffer(count: c.rows * $0) }
            try ctx.run { enc in
                try ops.linears(enc, x: BufferSlice(x), zip(ws, outs).map { ($0, BufferSlice($1)) }, rows: c.rows)
            }
            return zip(outs, c.outs).map { $0.floats(count: c.rows * $1) }
        }
        let separate = try run(false), fused = try run(true)
        for (a, b) in zip(fused, separate) { #expect(a.map(\.bitPattern) == b.map(\.bitPattern)) }
        #expect(fused.allSatisfy { $0.contains { $0 != 0 } })
    }

    struct HeadCase: Sendable, CustomTestStringConvertible {
        let norm: DType?, headDim, ropeDim, qHeads, kHeads, rows: Int
        var gated = false, interleaved = false, longFrom: Int? = nil, factor: Float = 1
        var testDescription: String {
            "\(norm?.rawValue ?? "no norm") hd \(headDim) rope \(ropeDim) \(qHeads)/\(kHeads) rows \(rows)"
                + (gated ? " gated" : "") + (interleaved ? " interleaved" : "") + (longFrom != nil ? " long" : "")
        }
    }

    /// head_norm_rope == normRows (q, k) then ropeHalf (q, k), in place or not.
    @Test(arguments: [HeadCase(norm: .bf16, headDim: 128, ropeDim: 128, qHeads: 16, kHeads: 8, rows: 1),
                      HeadCase(norm: .f32, headDim: 64, ropeDim: 32, qHeads: 4, kHeads: 2, rows: 3, gated: true,
                               interleaved: true, factor: 1.25),
                      HeadCase(norm: nil, headDim: 96, ropeDim: 48, qHeads: 6, kHeads: 3, rows: 2, longFrom: 0),
                      HeadCase(norm: .bf16, headDim: 256, ropeDim: 64, qHeads: 4, kHeads: 2, rows: 5, gated: true)])
    func headNormRopeIsBitIdentical(_ c: HeadCase) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: UInt64(c.headDim * 31 + c.rows))
        func randoms(_ n: Int) -> [Float] { (0..<n).map { _ in Float(rng.normal()) } }
        let hd = c.headDim, qStride = c.gated ? 2 * hd : hd
        let qIn = randoms(c.rows * c.qHeads * qStride), kIn = randoms(c.rows * c.kHeads * hd)
        let qn = c.norm.map { Self.weight(ctx, randoms(hd), dtype: $0, shape: [hd]) }
        let kn = c.norm.map { Self.weight(ctx, randoms(hd), dtype: $0, shape: [hd]) }
        let pos = try ctx.int32Buffer((0..<c.rows).map { Int32(40 + 3 * $0) })
        let inv = try ctx.floatBuffer((0..<c.ropeDim).map { i in pow(10000, -Float(2 * (i % (c.ropeDim / 2))) / Float(c.ropeDim)) * (i < c.ropeDim / 2 ? 1 : 0.5) })
        let offset: Float = c.norm == .f32 ? 1 : 0
        func run(_ fused: Bool) throws -> [Float] {
            let qb = try ctx.floatBuffer(qIn), kb = try ctx.floatBuffer(kIn)
            let qOut = try ctx.floatBuffer(count: c.rows * c.qHeads * hd)
            // Without norms q and k are roped in place (q copied to qOut first, as the attention block keeps q there).
            let kOut = c.norm == nil ? kb : try ctx.floatBuffer(count: c.rows * c.kHeads * hd)
            if c.norm == nil { memcpy(qOut.contents(), qIn, qIn.count * 4) }
            let qSrc = c.norm == nil ? qOut : qb
            try ctx.run { enc in
                if fused {
                    try ops.headNormRope(enc, q: BufferSlice(qSrc), qOut: BufferSlice(qOut), qInStride: c.norm == nil ? hd : qStride,
                                         qHeads: c.qHeads, k: BufferSlice(kb), kOut: BufferSlice(kOut), kHeads: c.kHeads,
                                         qNorm: qn, kNorm: kn, rows: c.rows, headDim: hd, eps: 1e-6, offset: offset,
                                         positions: BufferSlice(pos), invFreq: inv, ropeDim: c.ropeDim, attnFactor: c.factor,
                                         interleaved: c.interleaved, longFrom: c.longFrom)
                } else {
                    if let qn, let kn {
                        try ops.normRows(enc, x: BufferSlice(qb), weight: qn, out: BufferSlice(qOut), rows: c.rows * c.qHeads,
                                         dim: hd, eps: 1e-6, offset: offset, inStride: qStride, outStride: hd)
                        try ops.normRows(enc, x: BufferSlice(kb), weight: kn, out: BufferSlice(kOut), rows: c.rows * c.kHeads,
                                         dim: hd, eps: 1e-6, offset: offset)
                    }
                    for (b, heads) in [(qOut, c.qHeads), (kOut, c.kHeads)] {
                        try ops.ropeHalf(enc, x: BufferSlice(b), positions: BufferSlice(pos), invFreq: inv, rows: c.rows,
                                         heads: heads, headStride: hd, dim: c.ropeDim, rowStride: heads * hd,
                                         attnFactor: c.factor, interleaved: c.interleaved, longFrom: c.longFrom)
                    }
                }
            }
            return qOut.floats(count: c.rows * c.qHeads * hd) + kOut.floats(count: c.rows * c.kHeads * hd)
        }
        let separate = try run(false), fused = try run(true)
        #expect(fused.map(\.bitPattern) == separate.map(\.bitPattern))
    }

    struct HyperCase: Sendable, CustomTestStringConvertible {
        let dtype: DType, hidden: Int, streams: Int, rank: Int, inject: Bool, tokens: Int
        /// Down and up int4 (group 32), the norm and inject projection `dtype`.
        var int4 = false
        var testDescription: String {
            "\(int4 ? "int4/" : "")\(dtype.rawValue) \(streams) x \(hidden) rank \(rank)\(inject ? " inject" : "") tokens \(tokens)"
        }
    }

    /// hc_down_inject + hc_up_mix == norm, linear (wide) down, scale_silu,
    /// linear (fast) up, hc_mix and linear (wide) inject. With int4 down /
    /// up both also equal the same on the weights dequantised to float32.
    @Test(arguments: [HyperCase(dtype: .bf16, hidden: 2048, streams: 4, rank: 256, inject: true, tokens: 1, int4: true),
                      HyperCase(dtype: .f32, hidden: 256, streams: 3, rank: 64, inject: true, tokens: 13, int4: true),
                      HyperCase(dtype: .bf16, hidden: 256, streams: 4, rank: 32, inject: false, tokens: 3, int4: true),
                      HyperCase(dtype: .bf16, hidden: 2048, streams: 4, rank: 256, inject: true, tokens: 1),
                      HyperCase(dtype: .bf16, hidden: 256, streams: 3, rank: 32, inject: true, tokens: 13),
                      HyperCase(dtype: .bf16, hidden: 256, streams: 4, rank: 64, inject: true, tokens: 2),
                      HyperCase(dtype: .f32, hidden: 200, streams: 3, rank: 40, inject: false, tokens: 5)])
    func hyperReadIsBitIdentical(_ c: HyperCase) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.decodeKernels = .fast
        var rng = SplitMix(seed: UInt64(c.hidden + c.rank + c.tokens))
        let width = c.streams * c.hidden
        func rand(_ n: Int, _ s: Float) -> [Float] { (0..<n).map { _ in Float(rng.normal()) * s } }
        let norm = Self.weight(ctx, rand(width, 0.1), dtype: c.dtype, shape: [width])
        let inject = c.inject ? Self.weight(ctx, rand(c.streams * width, 0.05), dtype: c.dtype, shape: [c.streams, width]) : nil
        var w = HyperWeights(norm: norm,
                             down: Self.weight(ctx, rand(c.rank * width, 0.05), dtype: c.dtype, shape: [c.rank, width]),
                             up: Self.weight(ctx, rand(width * c.rank, 0.2), dtype: c.dtype, shape: [width, c.rank]),
                             inject: inject)
        var dequantised: HyperWeights? = nil
        if c.int4 {
            let d = try Int4LinearTests.weights(ctx, out: c.rank, inDim: width, group: 32, seed: 11)
            let u = try Int4LinearTests.weights(ctx, out: width, inDim: c.rank, group: 32, seed: 12)
            w = HyperWeights(norm: norm, down: d.int4, up: u.int4, inject: inject)
            dequantised = HyperWeights(norm: norm, down: d.float, up: u.float, inject: inject)
        }
        let x = try ctx.floatBuffer(rand(c.tokens * width, 2))
        func run(fused: Bool, _ w: HyperWeights, twin: Bool = false) throws -> [Float] {
            ops.fusedDecode = fused
            // The float twin of int4 weights beside a BF16 inject is not fusable (mixed float types).
            if !twin { #expect(ops.canFuseHyperRead(w, tokens: c.tokens) == fused) }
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
        let plain = try run(fused: false, w), fused = try run(fused: true, w)
        #expect(plain.contains { $0 != 0 })
        #expect(fused == plain)
        if let f = dequantised {
            #expect(try run(fused: false, f, twin: true) == plain)
            #expect(try run(fused: true, f, twin: true) == plain)
        }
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
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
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
            let scratch = try DeltaNetScratch(context: ctx, spec: d, maxTokens: c.tokens + 1)
            let after = scratch.conv.contents().advanced(by: c.tokens * d.convDim * 4).bindMemory(to: Float.self, capacity: d.convDim)
            for i in 0..<d.convDim { after[i] = -7 }
            let out = try ctx.floatBuffer(count: c.tokens * h)
            try ctx.run { enc in
                try ops.deltaNet(enc, w: w, x: BufferSlice(x), out: BufferSlice(out), tokens: c.tokens, state: state,
                                 from: 0, to: 1, eps: 1e-6, scratch: scratch)
            }
            // The last block of channels may be narrower than a key head.
            #expect(scratch.conv.floats(count: (c.tokens + 1) * d.convDim)[(c.tokens * d.convDim)...].allSatisfy { $0 == -7 }, "wrote past the rows")
            return out.floats(count: c.tokens * h) + state.conv[1].floats(count: conv0.count)
                + state.recurrent[1].floats(count: recurrent0.count)
        }
        let plain = try run(fused: false), fused = try run(fused: true)
        #expect(plain.contains { $0 != 0 })
        #expect(plain.allSatisfy { $0.isFinite })
        #expect(fused == plain)
    }
}
