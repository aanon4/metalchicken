import Foundation
import Metal
import Testing
@testable import MetalChicken

/// `linear_fast` against the reference `linear` kernel.
@Suite struct FastLinearTests {
    struct Shape: Sendable, CustomTestStringConvertible {
        let dtype: DType, out: Int, inDim: Int, rows: Int
        var columns: Range<Int>? = nil
        var testDescription: String { "\(dtype.rawValue) \(out)x\(inDim) rows \(rows)" + (columns.map { " cols \($0)" } ?? "") }
    }
    static let shapes: [Shape] = [
        .init(dtype: .bf16, out: 1, inDim: 8, rows: 1),
        .init(dtype: .bf16, out: 37, inDim: 2048, rows: 1),
        .init(dtype: .bf16, out: 64, inDim: 216, rows: 7),
        .init(dtype: .bf16, out: 130, inDim: 512, rows: 9),
        .init(dtype: .bf16, out: 33, inDim: 72, rows: 20),
        .init(dtype: .f32, out: 50, inDim: 96, rows: 13),
        .init(dtype: .f32, out: 5, inDim: 1000, rows: 1),
        .init(dtype: .bf16, out: 20, inDim: 128, rows: 3, columns: 32..<96),   // partition column view
        .init(dtype: .bf16, out: 20, inDim: 128, rows: 3, columns: 6..<70),    // 4-byte aligned view
        .init(dtype: .bf16, out: 20, inDim: 128, rows: 3, columns: 5..<69),    // misaligned: falls back
        .init(dtype: .bf16, out: 9, inDim: 30, rows: 2),                       // not whole words: falls back
    ]

    @Test(arguments: shapes)
    func fastMatchesReference(_ s: Shape) throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: UInt64(s.out * 1000 + s.inDim + s.rows))
        let wValues = (0..<(s.out * s.inDim)).map { _ in Float(rng.normal()) / Float(s.inDim).squareRoot() }
        let wb: MTLBuffer
        switch s.dtype {
        case .bf16:
            let raw = wValues.map { UInt16($0.bitPattern >> 16) }
            wb = ctx.device.makeBuffer(bytes: raw, length: raw.count * 2, options: .storageModeShared)!
        default:
            wb = try ctx.floatBuffer(wValues)
        }
        var w = GPUTensor(name: "w", dtype: s.dtype, shape: [s.out, s.inDim], slice: BufferSlice(wb))
        if let c = s.columns { w = w.columns(c) }
        let inDim = w.shape[1]
        let x = try ctx.floatBuffer((0..<(s.rows * inDim)).map { _ in Float(rng.normal()) })
        func run(_ fast: Bool) throws -> [Float] {
            ops.fastLinear = fast
            let y = try ctx.floatBuffer(count: s.rows * s.out)
            try ctx.run { enc in try ops.linear(enc, x: BufferSlice(x), weight: w, out: BufferSlice(y), rows: s.rows) }
            return y.floats(count: s.rows * s.out)
        }
        let ref = try run(false), fast = try run(true)
        let c = Comparison(fast, ref, atol: 1e-5, rtol: 1e-5)
        #expect(c.passed, "\(s.testDescription): \(c)")
        let expectFast = inDim % 8 == 0 && (s.dtype == .f32 || (w.rowStride % 2 == 0 && w.offset % 4 == 0))
        #expect(ops.fastLinearSupported(w) == expectFast)
    }

    /// Strided input and output rows (x rows padded, y rows interleaved).
    @Test(arguments: [false, true])
    func stridedRows(fast: Bool) throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx)
        ops.fastLinear = fast
        var rng = SplitMix(seed: 9)
        let out = 12, inDim = 64, rows = 10, inStride = 80, outStride = 20
        let wv = (0..<(out * inDim)).map { _ in Float(rng.normal()) }
        let xs = (0..<(rows * inStride)).map { _ in Float(rng.normal()) }
        let w = GPUTensor(name: "w", dtype: .f32, shape: [out, inDim], slice: BufferSlice(try ctx.floatBuffer(wv)))
        let x = try ctx.floatBuffer(xs)
        let y = try ctx.floatBuffer([Float](repeating: -7, count: rows * outStride))
        try ctx.run { enc in
            try ops.linear(enc, x: BufferSlice(x), weight: w, out: BufferSlice(y), rows: rows,
                           inStride: inStride, outStride: outStride)
        }
        let got = y.floats(count: rows * outStride)
        for r in 0..<rows {
            let expected = (0..<out).map { o in (0..<inDim).reduce(Float(0)) { $0 + wv[o * inDim + $1] * xs[r * inStride + $1] } }
            expectClose(Array(got[(r * outStride)..<(r * outStride + out)]), expected, atol: 1e-4, rtol: 1e-4, "row \(r)")
            #expect(got[(r * outStride + out)..<((r + 1) * outStride)].allSatisfy { $0 == -7 }, "row \(r) padding untouched")
        }
    }

    /// Per-row results do not depend on how many rows share a block.
    @Test func rowBlockingIsBitExact() throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: 5)
        let out = 40, inDim = 256, rows = 19
        let raw = (0..<(out * inDim)).map { _ in UInt16(Float(rng.normal()).bitPattern >> 16) }
        let wb = ctx.device.makeBuffer(bytes: raw, length: raw.count * 2, options: .storageModeShared)!
        let w = GPUTensor(name: "w", dtype: .bf16, shape: [out, inDim], slice: BufferSlice(wb))
        let xs = (0..<(rows * inDim)).map { _ in Float(rng.normal()) }
        let x = try ctx.floatBuffer(xs)
        let all = try ctx.floatBuffer(count: rows * out)
        try ctx.run { enc in try ops.linear(enc, x: BufferSlice(x), weight: w, out: BufferSlice(all), rows: rows) }
        for r in 0..<rows {
            let one = try ctx.floatBuffer(count: out)
            try ctx.run { enc in
                try ops.linear(enc, x: BufferSlice(x, offset: r * inDim * 4), weight: w, out: BufferSlice(one), rows: 1)
            }
            #expect(one.floats(count: out) == all.floats(count: out, offset: r * out * 4), "row \(r)")
        }
    }
}
