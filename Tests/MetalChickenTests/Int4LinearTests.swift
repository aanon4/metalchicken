import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Int4 Linears (quantize_int4.py --linears): every linear kernel on packed
/// int4 weights against the same kernel on the weights dequantised to
/// float32. q * scale is exact in float32 and each int4 kernel runs its
/// float twin's operations in the same order, so the results must be
/// bit-identical, kernel by kernel: reference, decode (row blocks 1-8),
/// wide, fused SwiGLU, both prefill tiles; row and column views.
@Suite struct Int4LinearTests {
    /// Random int4 weights [out, inDim]: (packed + scales tensor, the same
    /// weights as float32).
    static func weights(_ ctx: MetalContext, out: Int, inDim: Int, group: Int,
                        seed: UInt64) throws -> (int4: GPUTensor, float: GPUTensor) {
        var rng = SplitMix(seed: seed)
        var words = [UInt32](repeating: 0, count: out * inDim / 8)
        var scales = [UInt16](repeating: 0, count: out * inDim / group)
        var values = [Float](repeating: 0, count: out * inDim)
        for i in 0..<scales.count {
            let s = Float(rng.normal()).magnitude / 7.5 / Float(inDim).squareRoot() + 1e-4
            scales[i] = UInt16(s.bitPattern >> 16)
        }
        for e in 0..<(out * inDim) {
            let n = UInt32(rng.next() % 16)
            words[e / 8] |= n << (4 * UInt32(e % 8))
            values[e] = Float(Int(n) - 8) * Float(bitPattern: UInt32(scales[e / group]) << 16)
        }
        let wb = ctx.device.makeBuffer(bytes: words, length: words.count * 4, options: .storageModeShared)!
        let sb = ctx.device.makeBuffer(bytes: scales, length: scales.count * 2, options: .storageModeShared)!
        let q = GPUTensor(name: "w", dtype: .i32, shape: [out, inDim], slice: BufferSlice(wb),
                          int4: .init(scales: BufferSlice(sb), groupSize: group))
        let f = GPUTensor(name: "w", dtype: .f32, shape: [out, inDim], slice: BufferSlice(try ctx.floatBuffer(values)))
        return (q, f)
    }

    struct Case: Sendable, CustomTestStringConvertible {
        let out, inDim, rows, group: Int
        var view = ""   // "rows" or "cols"
        var testDescription: String { "\(out)x\(inDim) rows \(rows) group \(group) \(view)" }
    }
    static let cases: [Case] = [
        .init(out: 40, inDim: 64, rows: 1, group: 32),
        .init(out: 37, inDim: 256, rows: 3, group: 32),       // decode block 4, ragged outputs
        .init(out: 64, inDim: 512, rows: 8, group: 128),
        .init(out: 4, inDim: 4096, rows: 2, group: 32),       // wide
        .init(out: 96, inDim: 160, rows: 40, group: 32),      // prefill 32 x 32 tile, ragged k
        .init(out: 1024, inDim: 512, rows: 256, group: 64),   // prefill 64 x 64 tile (whole tiles)
        .init(out: 1030, inDim: 520, rows: 257, group: 8),    // 64 x 64 edge tiles
        .init(out: 48, inDim: 128, rows: 5, group: 32, view: "rows"),
        .init(out: 24, inDim: 192, rows: 20, group: 32, view: "cols"),
    ]

    @Test(arguments: cases, [KernelFamily.fast, .reference])
    func int4MatchesDequantised(_ c: Case, kernels: KernelFamily) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.linearKernels = kernels
        var (q, f) = try Self.weights(ctx, out: c.out, inDim: c.inDim, group: c.group, seed: UInt64(c.out * 7 + c.rows))
        if c.view == "rows" { q = q.rows(8..<40); f = f.rows(8..<40) }
        if c.view == "cols" { q = q.columns(64..<160); f = f.columns(64..<160) }
        let out = q.shape[0], inDim = q.shape[1]
        var rng = SplitMix(seed: 5)
        let x = try ctx.floatBuffer((0..<(c.rows * inDim)).map { _ in Float(rng.normal()) })
        func run(_ w: GPUTensor) throws -> [Float] {
            let y = try ctx.floatBuffer(count: c.rows * out)
            try ctx.run { enc in try ops.linear(enc, x: BufferSlice(x), weight: w, out: BufferSlice(y), rows: c.rows) }
            return y.floats(count: c.rows * out)
        }
        #expect(ops.fastLinearSupported(q))
        let a = try run(q), b = try run(f)
        #expect(a == b, "\(c.testDescription) \(kernels): \(Comparison(a, b, atol: 0, rtol: 0))")
        #expect(a.contains { $0 != 0 })
    }

    /// The fused decode SwiGLU (and the MLP around it) on int4 weights.
    @Test(arguments: [1, 3, 8, 40])
    func swiGLUMatchesDequantised(rows: Int) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.linearKernels = .fast   // `.tensor` takes int4 weights but not float32 ones
        let h = 128, inter = 256
        let g = try Self.weights(ctx, out: inter, inDim: h, group: 32, seed: 1)
        let u = try Self.weights(ctx, out: inter, inDim: h, group: 32, seed: 2)
        let d = try Self.weights(ctx, out: h, inDim: inter, group: 32, seed: 3)
        var rng = SplitMix(seed: 6)
        let x = try ctx.floatBuffer((0..<(rows * h)).map { _ in Float(rng.normal()) })
        let scratch = try SwiGLUScratch(context: ctx, maxTokens: rows, intermediate: inter)
        func run(_ w: SwiGLUWeights) throws -> [Float] {
            let y = try ctx.floatBuffer(count: rows * h)
            try ctx.run { enc in
                try ops.swiGLUMLP(enc, weights: w, x: BufferSlice(x), out: BufferSlice(y), rows: rows, scratch: scratch)
            }
            return y.floats(count: rows * h)
        }
        let a = try run(SwiGLUWeights(gate: g.int4, up: u.int4, down: d.int4))
        let b = try run(SwiGLUWeights(gate: g.float, up: u.float, down: d.float))
        #expect(a == b, "rows \(rows): \(Comparison(a, b, atol: 0, rtol: 0))")
    }

    /// Views keep values and scales in step; byte counts include scales.
    @Test func viewsAndBytes() throws {
        let ctx = try MetalContext.accurate()
        let (q, _) = try Self.weights(ctx, out: 16, inDim: 64, group: 32, seed: 9)
        #expect(q.byteCount == 16 * 64 / 2 + 16 * 2 * 2)
        let r = q.rows(4..<8)
        #expect(r.offset == q.offset + 4 * 64 / 2 && r.int4!.scales.offset == q.int4!.scales.offset + 4 * 2 * 2)
        let c = q.columns(32..<64)
        #expect(c.offset == q.offset + 16 && c.int4!.scales.offset == q.int4!.scales.offset + 2 && c.rowStride == 64)
        #expect(q.columns(0..<64).offset == q.offset)
    }
}
