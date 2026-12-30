import Foundation
import Metal
import Testing
@testable import MetalChicken

/// `linear_fast` and `linear_wide` against the reference `linear` kernel.
/// Wide ratio 0: always linear_fast; 1: linear_wide when out <= in.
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
        .init(dtype: .bf16, out: 4, inDim: 8192, rows: 3),     // long rows: every wide simdgroup has words
        .init(dtype: .f32, out: 3, inDim: 4104, rows: 9),      // two row blocks, ragged last words
        .init(dtype: .bf16, out: 20, inDim: 128, rows: 3, columns: 32..<96),   // partition column view
        .init(dtype: .bf16, out: 20, inDim: 128, rows: 3, columns: 6..<70),    // 4-byte aligned view
        .init(dtype: .bf16, out: 20, inDim: 128, rows: 3, columns: 5..<69),    // misaligned: falls back
        .init(dtype: .bf16, out: 9, inDim: 30, rows: 2),                       // not whole words: falls back
    ]

    @Test(arguments: shapes, [0, 1])
    func fastMatchesReference(_ s: Shape, wideRatio: Int) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.linearWideRatio = wideRatio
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
            ops.linearKernels = fast ? .fast : .reference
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
    @Test(arguments: [false, true], [0, 1])
    func stridedRows(fast: Bool, wideRatio: Int) throws {
        for rows in [10, 40] {   // 40: tiled matrix kernel when fast
            try stridedRows(fast: fast, rows: rows, wideRatio: wideRatio)
        }
    }

    func stridedRows(fast: Bool, rows: Int, wideRatio: Int) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.linearKernels = fast ? .fast : .reference
        ops.linearWideRatio = wideRatio
        var rng = SplitMix(seed: 9)
        let out = 12, inDim = 64, inStride = 80, outStride = 20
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

    /// Per-row results of `linear_fast` and `linear_wide` do not depend on how
    /// many rows share a block (all row counts here stay below the
    /// matrix-kernel threshold).
    @Test(arguments: [0, 1])
    func rowBlockingIsBitExact(wideRatio: Int) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.matmulMinRows = Int.max
        ops.linearWideRatio = wideRatio
        var rng = SplitMix(seed: 5)
        let out = 40, inDim = 256, rows = 19
        let raw = (0..<(out * inDim)).map { _ in UInt16(Float(rng.normal()).bitPattern >> 16) }
        let wb = ctx.device.makeBuffer(bytes: raw, length: raw.count * 2, options: .storageModeShared)!
        let w = GPUTensor(name: "w", dtype: .bf16, shape: [out, inDim], slice: BufferSlice(wb))
        let xs = (0..<(rows * inDim)).map { _ in Float(rng.normal()) }
        let x = try ctx.floatBuffer(xs)
        var single: [[Float]] = []
        for r in 0..<rows {
            let one = try ctx.floatBuffer(count: out)
            try ctx.run { enc in
                try ops.linear(enc, x: BufferSlice(x, offset: r * inDim * 4), weight: w, out: BufferSlice(one), rows: 1)
            }
            single.append(one.floats(count: out))
        }
        // linear_fast's block size follows the row count (1, 2, 4, 8).
        for n in [2, 3, 4, 5, rows] {
            let all = try ctx.floatBuffer(count: n * out)
            try ctx.run { enc in try ops.linear(enc, x: BufferSlice(x), weight: w, out: BufferSlice(all), rows: n) }
            for r in 0..<n {
                #expect(single[r] == all.floats(count: out, offset: r * out * 4), "rows \(n) row \(r)")
            }
        }
    }
}

/// The fused SwiGLU's row blocks (1, 2, 4, 8 rows) give every row its
/// single-row bits.
@Suite struct FusedSwiGLURowTests {
    @Test(arguments: [DType.bf16, .f32])
    func rowBlockingIsBitExact(dtype: DType) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: 11)
        let out = 40, inDim = 256, rows = 13
        func weight() throws -> GPUTensor {
            let v = (0..<(out * inDim)).map { _ in Float(rng.normal()) / 16 }
            if dtype == .f32 { return GPUTensor(name: "w", dtype: .f32, shape: [out, inDim], slice: BufferSlice(try ctx.floatBuffer(v))) }
            let raw = v.map { UInt16($0.bitPattern >> 16) }
            let b = ctx.device.makeBuffer(bytes: raw, length: raw.count * 2, options: .storageModeShared)!
            return GPUTensor(name: "w", dtype: .bf16, shape: [out, inDim], slice: BufferSlice(b))
        }
        let gate = try weight(), up = try weight()
        let x = try ctx.floatBuffer((0..<(rows * inDim)).map { _ in Float(rng.normal()) })
        var single: [[Float]] = []
        for r in 0..<rows {
            let one = try ctx.floatBuffer(count: out)
            try ctx.run { enc in
                try ops.linearSwiGLU(enc, x: BufferSlice(x, offset: r * inDim * 4), gate: gate, up: up,
                                     out: BufferSlice(one), rows: 1)
            }
            single.append(one.floats(count: out))
        }
        #expect(single.joined().contains { $0 != 0 })
        for n in [2, 3, 4, 5, rows] {
            let all = try ctx.floatBuffer(count: n * out)
            try ctx.run { enc in
                try ops.linearSwiGLU(enc, x: BufferSlice(x), gate: gate, up: up, out: BufferSlice(all), rows: n)
            }
            for r in 0..<n { #expect(single[r] == all.floats(count: out, offset: r * out * 4), "rows \(n) row \(r)") }
        }
    }
}

/// `linear_mm` (tiled matrix kernel for prefill chunks).
@Suite struct MatmulLinearTests {
    static func weights(_ ctx: MetalContext, out: Int, inDim: Int, dtype: DType, seed: UInt64) throws -> GPUTensor {
        var rng = SplitMix(seed: seed)
        let v = (0..<(out * inDim)).map { _ in Float(rng.normal()) / Float(inDim).squareRoot() }
        let b: MTLBuffer
        if dtype == .bf16 {
            let raw = v.map { UInt16($0.bitPattern >> 16) }
            b = ctx.device.makeBuffer(bytes: raw, length: raw.count * 2, options: .storageModeShared)!
        } else {
            b = try ctx.floatBuffer(v)
        }
        return GPUTensor(name: "w", dtype: dtype, shape: [out, inDim], slice: BufferSlice(b))
    }

    struct Shape: Sendable, CustomTestStringConvertible {
        let dtype: DType, out: Int, inDim: Int, rows: Int
        var columns: Range<Int>? = nil
        var testDescription: String { "\(dtype.rawValue) \(out)x\(inDim) rows \(rows)" + (columns.map { " cols \($0)" } ?? "") }
    }
    static let shapes: [Shape] = [
        .init(dtype: .bf16, out: 64, inDim: 64, rows: 32),
        .init(dtype: .bf16, out: 70, inDim: 216, rows: 45),     // ragged everything
        .init(dtype: .f32, out: 33, inDim: 40, rows: 17),
        .init(dtype: .bf16, out: 300, inDim: 2048, rows: 100),
        .init(dtype: .bf16, out: 40, inDim: 128, rows: 20, columns: 6..<70),   // 4-byte aligned column view
    ]

    @Test(arguments: shapes)
    func matchesReference(_ s: Shape) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        var w = try Self.weights(ctx, out: s.out, inDim: s.inDim, dtype: s.dtype, seed: UInt64(s.out + s.rows))
        if let c = s.columns { w = w.columns(c) }
        #expect(ops.fastLinearSupported(w), "\(s.testDescription): tiled kernel not eligible")
        var rng = SplitMix(seed: 1)
        let x = try ctx.floatBuffer((0..<(s.rows * w.shape[1])).map { _ in Float(rng.normal()) })
        func run(_ mm: Bool) throws -> [Float] {
            ops.linearKernels = mm ? .fast : .reference
            ops.matmulMinRows = mm ? 1 : Int.max
            let y = try ctx.floatBuffer(count: s.rows * s.out)
            try ctx.run { enc in try ops.linear(enc, x: BufferSlice(x), weight: w, out: BufferSlice(y), rows: s.rows) }
            return y.floats(count: s.rows * s.out)
        }
        let ref = try run(false), mm = try run(true)
        let c = Comparison(mm, ref, atol: 1e-5, rtol: 1e-4)
        #expect(c.passed, "\(s.testDescription): \(c)")
    }

    /// The 64 x 64 tile (linear_mm64) gives the same bits as the 32 x 32 one.
    // Edge tiles, a k length that is not whole slices, whole tiles only
    // (unchecked loop, direct stores), and both kinds in one dispatch.
    @Test(arguments: shapes + [Shape(dtype: .bf16, out: 130, inDim: 512, rows: 129),
                               Shape(dtype: .f32, out: 64, inDim: 24, rows: 64),
                               Shape(dtype: .bf16, out: 128, inDim: 256, rows: 128),
                               Shape(dtype: .bf16, out: 200, inDim: 272, rows: 136)])
    func largeTileIsBitIdentical(_ s: Shape) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.matmulMinRows = 1
        var w = try Self.weights(ctx, out: s.out, inDim: s.inDim, dtype: s.dtype, seed: UInt64(s.out * 3 + s.rows))
        if let c = s.columns { w = w.columns(c) }
        var rng = SplitMix(seed: 9)
        let x = try ctx.floatBuffer((0..<(s.rows * w.shape[1])).map { _ in Float(rng.normal()) })
        func run(_ large: Bool) throws -> [Float] {
            ops.linearLargeTileFrom = large ? 1 : .max
            let y = try ctx.floatBuffer(count: s.rows * s.out)
            try ctx.run { enc in try ops.linear(enc, x: BufferSlice(x), weight: w, out: BufferSlice(y), rows: s.rows) }
            return y.floats(count: s.rows * s.out)
        }
        let small = try run(false), large = try run(true)
        #expect(small.contains { $0 != 0 })
        #expect(large == small, "\(s.testDescription)")
    }

    /// Matrix-sized chunks of a narrow wide linear run linear_wide, so each
    /// row matches the decode result exactly; wider ones keep linear_mm.
    @Test func narrowChunksUseWideKernel() throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.matmulMinRows = 16
        var rng = SplitMix(seed: 5)
        let rows = 40
        for (out, inDim, expectWide) in [(4, 512, true), (8, 512, true), (9, 512, false), (8, 32, false)] {
            let w = try Self.weights(ctx, out: out, inDim: inDim, dtype: .bf16, seed: UInt64(out))
            let x = try ctx.floatBuffer((0..<(rows * inDim)).map { _ in Float(rng.normal()) })
            func run(rows n: Int, start: Int = 0) throws -> [Float] {
                let y = try ctx.floatBuffer(count: n * out)
                try ctx.run { enc in
                    try ops.linear(enc, x: BufferSlice(x, offset: start * inDim * 4), weight: w, out: BufferSlice(y), rows: n)
                }
                return y.floats(count: n * out)
            }
            let chunk = try run(rows: rows)
            var decode: [Float] = []
            for r in 0..<rows { decode += try run(rows: 1, start: r) }
            #expect((chunk == decode) == expectWide, "\(out) x \(inDim)")
            ops.matmulWideMaxOutputs = 0
            #expect((try run(rows: rows) == chunk) == !expectWide, "\(out) x \(inDim) with the setting off")
            ops.matmulWideMaxOutputs = 8
        }
    }

    /// A row's result does not depend on which rows share its tile.
    @Test func rowTilingIsBitExact() throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.matmulMinRows = 1
        let w = try Self.weights(ctx, out: 50, inDim: 96, dtype: .bf16, seed: 4)
        var rng = SplitMix(seed: 2)
        let rows = 70
        let x = try ctx.floatBuffer((0..<(rows * 96)).map { _ in Float(rng.normal()) })
        let all = try ctx.floatBuffer(count: rows * 50)
        try ctx.run { enc in try ops.linear(enc, x: BufferSlice(x), weight: w, out: BufferSlice(all), rows: rows) }
        for (start, n) in [(0, 1), (3, 17), (31, 2), (40, 30)] {
            let part = try ctx.floatBuffer(count: n * 50)
            try ctx.run { enc in
                try ops.linear(enc, x: BufferSlice(x, offset: start * 96 * 4), weight: w, out: BufferSlice(part), rows: n)
            }
            #expect(part.floats(count: n * 50) == all.floats(count: n * 50, offset: start * 50 * 4), "rows \(start)..<\(start + n)")
        }
    }
}

/// `linear_mm_batched` against a CPU product, both weight layouts.
@Suite struct BatchedLinearTests {
    @Test(arguments: [false, true], [DType.f32, .bf16])
    func matchesCPU(kMajor: Bool, dtype: DType) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        let batches = 3, rows = 37, outDim = 40, inDim = 24
        let xRow = batches * inDim + 5, yRow = batches * outDim + 3
        // Weight per batch: [outDim, inDim] (k contiguous) or [inDim, outDim] (o contiguous), padded rows.
        let wLine = (kMajor ? outDim : inDim) + 2, wLines = kMajor ? inDim : outDim
        let wBatch = wLine * wLines + 4
        var rng = SplitMix(seed: 21)
        var wv = (0..<(batches * wBatch)).map { _ in Float(rng.normal()) }
        if dtype == .bf16 { wv = wv.map { Float(bitPattern: $0.bitPattern & 0xffff0000) } }
        let xs = (0..<(rows * xRow)).map { _ in Float(rng.normal()) }
        let wb: MTLBuffer
        if dtype == .bf16 {
            let raw = wv.map { UInt16($0.bitPattern >> 16) }
            wb = ctx.device.makeBuffer(bytes: raw, length: raw.count * 2, options: .storageModeShared)!
        } else {
            wb = try ctx.floatBuffer(wv)
        }
        let b = Ops.BatchedLinear(batches: batches, rows: rows, outDim: outDim, inDim: inDim,
                                  xRow: xRow, xBatch: inDim, yRow: yRow, yBatch: outDim,
                                  wBatch: wBatch, wOut: kMajor ? 1 : wLine, wK: kMajor ? wLine : 1)
        #expect(ops.batchedLinearSupported(b, dtype: dtype, offset: 0))
        let x = try ctx.floatBuffer(xs)
        let y = try ctx.floatBuffer([Float](repeating: -7, count: rows * yRow))
        try ctx.run { enc in
            try ops.batchedLinear(enc, x: BufferSlice(x), weights: wb, offset: 0, dtype: dtype, out: BufferSlice(y), b)
        }
        let got = y.floats(count: rows * yRow)
        for bi in 0..<batches {
            for r in 0..<rows {
                let expected = (0..<outDim).map { o in
                    (0..<inDim).reduce(Float(0)) { acc, k in
                        acc + xs[r * xRow + bi * inDim + k] * wv[bi * wBatch + o * b.wOut + k * b.wK]
                    }
                }
                let start = r * yRow + bi * outDim
                expectClose(Array(got[start..<(start + outDim)]), expected, atol: 1e-4, rtol: 1e-4, "batch \(bi) row \(r)")
            }
        }
        for r in 0..<rows {
            #expect(got[(r * yRow + batches * outDim)..<((r + 1) * yRow)].allSatisfy { $0 == -7 }, "row \(r) padding")
        }
    }
}
