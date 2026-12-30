import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Prefill linears on TensorOps (core/linear_tensor.metal) against the
/// reference kernel, and the choice between them and the other kernels.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU"))
struct TensorLinearTests {
    struct Shape: Sendable, CustomTestStringConvertible {
        let out, inDim, rows: Int
        var group: Int? = nil                 // int4 scale group (nil: BF16)
        var rowView: Range<Int>? = nil, columns: Range<Int>? = nil
        var testDescription: String {
            "\(group.map { "int4 g\($0)" } ?? "bf16") \(out)x\(inDim) rows \(rows)"
                + (rowView.map { " rows \($0)" } ?? "") + (columns.map { " cols \($0)" } ?? "")
        }
    }
    static let shapes: [Shape] = [
        .init(out: 64, inDim: 64, rows: 64),                        // one threadgroup
        .init(out: 256, inDim: 2048, rows: 100),
        .init(out: 32, inDim: 32, rows: 32),                        // one tile, one k step
        .init(out: 300, inDim: 224, rows: 45),                      // last tiles move back, both ways
        .init(out: 97, inDim: 96, rows: 33),
        .init(out: 200, inDim: 128, rows: 9),                       // fewer rows than a tile
        .init(out: 290, inDim: 256, rows: 40, rowView: 17..<280),
        .init(out: 140, inDim: 256, rows: 40, columns: 6..<198),    // stride > inDim
        .init(out: 64, inDim: 64, rows: 64, group: 32),
        .init(out: 256, inDim: 2048, rows: 100, group: 32),
        .init(out: 32, inDim: 32, rows: 32, group: 32),
        .init(out: 300, inDim: 224, rows: 45, group: 32),
        .init(out: 97, inDim: 96, rows: 33, group: 32),
        .init(out: 200, inDim: 128, rows: 9, group: 32),
        .init(out: 290, inDim: 256, rows: 40, group: 32, rowView: 17..<280),
        .init(out: 140, inDim: 256, rows: 40, group: 32, columns: 64..<192),
    ]

    static func ops(_ ctx: MetalContext, _ kernels: KernelFamily) -> Ops {
        let o = Ops(context: ctx)
        o.linearKernels = kernels
        o.matmulMinRows = 1; o.matmulWideMaxOutputs = 0
        o.tensorLinearMinRows = 1; o.tensorLinearMinWork = 1; o.tensorLinearMinWorkWide = 1
        return o
    }
    /// `x` rows sit `gap` floats apart; so do the results, whose gaps must stay untouched.
    static func run(_ o: Ops, _ w: GPUTensor, _ x: [Float], rows: Int, gap: Int = 0) throws -> [Float] {
        let inDim = w.shape[1], out = w.shape[0]
        var padded = [Float](repeating: .nan, count: rows * (inDim + gap))
        for r in 0..<rows { padded.replaceSubrange((r * (inDim + gap))..<(r * (inDim + gap) + inDim), with: x[(r * inDim)..<((r + 1) * inDim)]) }
        let y = try o.context.floatBuffer([Float](repeating: -7, count: (rows + 64) * (out + gap)))
        let xb = try o.context.floatBuffer(padded)
        try o.context.run { enc in
            try o.linear(enc, x: BufferSlice(xb), weight: w, out: BufferSlice(y), rows: rows,
                         inStride: inDim + gap, outStride: out + gap)
        }
        let all = y.floats(count: (rows + 64) * (out + gap))
        #expect(all[(rows * (out + gap))...].allSatisfy { $0 == -7 }, "wrote past the last row")
        for r in 0..<rows { #expect(all[(r * (out + gap) + out)..<((r + 1) * (out + gap))].allSatisfy { $0 == -7 }, "wrote past row \(r)") }
        return (0..<rows).flatMap { all[($0 * (out + gap))..<($0 * (out + gap) + out)] }
    }

    @Test(arguments: shapes)
    func matchesReference(_ s: Shape) throws {
        let ctx = try MetalContext.accurate()
        var w = try s.group.map { try Int4LinearTests.weights(ctx, out: s.out, inDim: s.inDim, group: $0, seed: 3).int4 }
            ?? MatmulLinearTests.weights(ctx, out: s.out, inDim: s.inDim, dtype: .bf16, seed: 3)
        if let r = s.rowView { w = w.rows(r) }
        if let c = s.columns { w = w.columns(c) }
        let x = BatchedExpertTests.input(s.rows, w.shape[1], seed: 4)
        let o = Self.ops(ctx, .tensor)
        let all = try Self.run(o, w, x, rows: s.rows, gap: 8)
        #expect(o.pipelineNames == ["linear_split_rows", s.group == nil ? "linear_tensor_bf16" : s.rows <= 16 ? "linear_lanes_r16_int4" : "linear_lanes_r32_int4"])
        let c = Comparison(all, try Self.run(Self.ops(ctx, .reference), w, x, rows: s.rows), atol: 1e-5, rtol: 1e-4)
        #expect(c.passed, "\(c)")
        // A row's bits do not depend on the rows beside it.
        let n = max(1, s.rows / 2), first = s.rows / 3, h = w.shape[1], v = w.shape[0]
        let part = try Self.run(o, w, Array(x[(first * h)..<((first + n) * h)]), rows: n)
        #expect(part == Array(all[(first * v)..<((first + n) * v)]))
    }

    /// Int4 rows have the same bits in tiles of 16 and of 32 rows, wherever they
    /// lie, and about those of the kernel for GPUs whose registers' layout is not known.
    @Test(arguments: shapes.filter { $0.group != nil }, [1, 2])
    func tileHeightsKeepTheBits(_ s: Shape, halves: Int) throws {
        var t = KernelTuning.defaults
        t.numerics.tensorHalves = halves
        let ctx = try MetalContext(tuning: t)
        var w = try Int4LinearTests.weights(ctx, out: s.out, inDim: s.inDim, group: 32, seed: 3).int4
        if let r = s.rowView { w = w.rows(r) }
        if let c = s.columns { w = w.columns(c) }
        let h = w.shape[1], v = w.shape[0], x = BatchedExpertTests.input(s.rows, h, seed: 4)
        let o = Self.ops(ctx, .tensor)
        func product(_ kernel: String, tile: Int) throws -> [Float] {
            let y = try ctx.floatBuffer([Float](repeating: -7, count: s.rows * v)), xb = try ctx.floatBuffer(x)
            let split = try o.splitRows(rows: s.rows, inDim: h)
            try ctx.run { enc in
                let p = Ops.LinearParams(rows: UInt32(s.rows), inDim: UInt32(h), outDim: UInt32(v), inStride: UInt32(h),
                                         outStride: UInt32(v), wStride: UInt32(w.rowStride), groupShift: 5)
                try o.encodeSplit(enc, x: BufferSlice(xb), into: split, params: p)
                try o.tensorProduct(enc, split, weight: w, out: BufferSlice(y), params: p, kernel: (kernel, tile))
            }
            return y.floats(count: s.rows * v)
        }
        let high = try product("linear_lanes_r32_int4", tile: 32)
        #expect(try high == product("linear_lanes_r16_int4", tile: 16))
        let c = Comparison(high, try product("linear_tensor_int4", tile: 32), atol: 1e-5, rtol: 1e-4)
        #expect(c.passed, "\(c)")
    }

    /// Int4 products in tiles of 64 rows: as the reference, a row's bits the same
    /// among fewer rows than a tile, and only for enough rows x outputs of the sequence.
    @Test(arguments: shapes.filter { $0.group != nil } + [.init(out: 96, inDim: 256, rows: 150, group: 32)])
    func tallTiles(_ s: Shape) throws {
        let ctx = try MetalContext.accurate(), o = Self.ops(ctx, .tensor)
        var w = try Int4LinearTests.weights(ctx, out: s.out, inDim: s.inDim, group: 32, seed: 3).int4
        if let r = s.rowView { w = w.rows(r) }
        if let c = s.columns { w = w.columns(c) }
        let h = w.shape[1], v = w.shape[0], x = BatchedExpertTests.input(s.rows, h, seed: 4), tall = o.view(linears: o.linearClass(rows: 256))
        tall.tensorLinearTallFrom = 256 * v
        let all = try Self.run(tall, w, x, rows: s.rows, gap: 8)
        #expect(o.pipelineNames == ["linear_split_rows", s.rows < 64 ? "linear_tall_short_int4" : "linear_tall_int4"])
        let c = Comparison(all, try Self.run(Self.ops(ctx, .reference), w, x, rows: s.rows), atol: 1e-5, rtol: 1e-4)
        #expect(c.passed, "\(c)")
        for (first, n) in [(0, 1), (s.rows / 3, max(1, s.rows / 2)), (s.rows - 5, 5)] {
            #expect(try Self.run(tall, w, Array(x[(first * h)..<((first + n) * h)]), rows: n) == Array(all[(first * v)..<((first + n) * v)]))
        }
        tall.tensorLinearTallFrom += 1
        #expect(!tall.usesTallTiles(w, rows: s.rows))
    }

    /// BF16 products with a simdgroup per tile, likewise.
    @Test(arguments: shapes.filter { $0.group == nil } + [.init(out: 96, inDim: 256, rows: 150, group: nil)], [2, 1])
    func oneRunPerTile(_ s: Shape, halves: Int) throws {
        var t = KernelTuning.defaults
        t.numerics.tensorHalves = halves
        let ctx = try MetalContext(tuning: t), o = Self.ops(ctx, .tensor)
        var w = try MatmulLinearTests.weights(ctx, out: s.out, inDim: s.inDim, dtype: .bf16, seed: 3)
        if let r = s.rowView { w = w.rows(r) }
        if let c = s.columns { w = w.columns(c) }
        let h = w.shape[1], v = w.shape[0], x = BatchedExpertTests.input(s.rows, h, seed: 4), run = o.view(linears: o.linearClass(rows: 256))
        run.tensorLinearOneRunFrom = 256 * v
        let all = try Self.run(run, w, x, rows: s.rows, gap: 8)
        #expect(o.pipelineNames == ["linear_split_rows", s.rows < 32 ? "linear_tensor_run_short_bf16" : "linear_tensor_run_bf16"])
        // As linear_tensor's, which rounds the activations alike.
        let c = Comparison(all, try Self.run(Self.ops(ctx, .tensor), w, x, rows: s.rows), atol: 1e-5, rtol: 1e-4)
        #expect(c.passed, "\(c)")
        for (first, n) in [(0, 1), (s.rows / 3, max(1, s.rows / 2)), (s.rows - 5, 5)] {
            #expect(try Self.run(run, w, Array(x[(first * h)..<((first + n) * h)]), rows: n) == Array(all[(first * v)..<((first + n) * v)]))
        }
        run.tensorLinearOneRunFrom += 1
        #expect(!run.usesOneRun(w, rows: s.rows))
    }

    /// One product per activation (`tensorHalves` 1) gives exactly the bits
    /// two give for activations already rounded to 11 bits.
    @Test(arguments: shapes)
    func oneProductRoundsActivations(_ s: Shape) throws {
        func run(_ halves: Int, _ x: [Float]) throws -> [Float] {
            var t = KernelTuning.defaults
            t.numerics.tensorHalves = halves
            let ctx = try MetalContext(tuning: t)
            var w = try s.group.map { try Int4LinearTests.weights(ctx, out: s.out, inDim: s.inDim, group: $0, seed: 3).int4 }
                ?? MatmulLinearTests.weights(ctx, out: s.out, inDim: s.inDim, dtype: .bf16, seed: 3)
            if let r = s.rowView { w = w.rows(r) }
            if let c = s.columns { w = w.columns(c) }
            return try Self.run(Self.ops(ctx, .tensor), w, x, rows: s.rows)
        }
        let inDim = s.columns?.count ?? s.inDim
        var x = BatchedExpertTests.input(s.rows, inDim, seed: 4), rounded = x
        for r in 0..<s.rows {
            let row = (r * inDim)..<((r + 1) * inDim)
            x[row.lowerBound] = 100                  // so its power of two is 2^(14 - 6)
            for i in row { rounded[i] = Float(Float16(x[i] * 256)) / 256 }
        }
        let one = try run(1, x)
        #expect(try one == run(2, rounded))
        #expect(try one != run(2, x))
    }

    /// Activation rows from 1e-4 to 1e5 (and zero, and one large outlier),
    /// weight rows from 2^-30 to 2^14: one relative tolerance everywhere.
    @Test(arguments: [nil, 32] as [Int?])
    func extremeMagnitudes(group: Int?) throws {
        let ctx = try MetalContext.accurate(), out = 200, inDim = 256, rows = 40
        func size(_ o: Int) -> Float { Float(sign: .plus, exponent: 2 * (o % 23) - 30, significand: 1) }
        var rng = SplitMix(seed: 8)
        let w: GPUTensor
        if let group {
            let words = (0..<(out * inDim / 8)).map { _ in UInt32(truncatingIfNeeded: rng.next()) }
            let scales = (0..<(out * inDim / group)).map {
                UInt16((size($0 / (inDim / group)) * (0.5 + 0.5 * Float(rng.next() % 1000) / 1000)).bitPattern >> 16) }
            w = GPUTensor(name: "w", dtype: .i32, shape: [out, inDim],
                          slice: BufferSlice(ctx.device.makeBuffer(bytes: words, length: words.count * 4)!),
                          int4: .init(scales: BufferSlice(ctx.device.makeBuffer(bytes: scales, length: scales.count * 2)!), groupSize: group))
        } else {
            let v = (0..<(out * inDim)).map { UInt16((size($0 / inDim) * Float(rng.normal())).bitPattern >> 16) }
            w = GPUTensor(name: "w", dtype: .bf16, shape: [out, inDim],
                          slice: BufferSlice(ctx.device.makeBuffer(bytes: v, length: v.count * 2)!))
        }
        let sizes: [Float] = [1e-4, 1e-2, 1, 30, 1e3, 1e5, 1, 0]
        var x = (0..<(rows * inDim)).map { sizes[$0 / inDim % 8] * Float(rng.normal()) }
        for r in stride(from: 6, to: rows, by: 8) { x[r * inDim + 17] = 5e4 }
        let a = try Self.run(Self.ops(ctx, .tensor), w, x, rows: rows)
        let b = try Self.run(Self.ops(ctx, .reference), w, x, rows: rows)
        for r in 0..<rows {
            let n = (0..<out).map { b[r * out + $0] / size($0) }, largest = n.map(abs).max()!
            let err = (0..<out).map { abs(a[r * out + $0] / size($0) - n[$0]) }.max()!
            #expect(n.allSatisfy(\.isFinite) && err <= 1e-5 * largest, "row \(r): error \(err) of \(largest)")
        }
    }

    /// Rows (rounded down to a power of two) x outputs decide; weights the
    /// kernel cannot read keep the simdgroup ones.
    @Test func selection() throws {
        let ctx = try MetalContext(tuning: .defaults)
        func kernel(_ out: Int, _ rows: Int, _ dtype: DType = .bf16, _ kernels: KernelFamily = .tensor, inDim: Int = 64,
                    group: Int? = nil, _ view: (Ops) -> Ops = { $0 }) throws -> Ops.LinearKernel {
            let o = Ops(context: ctx)
            (o.linearKernels, o.matmulMinRows, o.matmulWideMaxOutputs, o.linearWideRatio) = (kernels, 40, 8, 8)
            (o.tensorLinearMinRows, o.tensorLinearMinWork, o.tensorLinearMinWorkWide) = (24, 65536, 16384)
            let w = try group.map { try Int4LinearTests.weights(ctx, out: out, inDim: inDim, group: $0, seed: 1).int4 }
                ?? MatmulLinearTests.weights(ctx, out: out, inDim: inDim, dtype: dtype, seed: 1)
            let v = view(o), k = v.linearKernel(w, rows: rows)
            _ = try Self.run(v, w, [Float](repeating: 1, count: rows * inDim), rows: rows)
            let name = switch k {
            case .reference: "linear"
            case .perRow: "linear_fast"
            case .wide: "linear_wide"
            case .matrix: "linear_mm"
            case .decode: "linear_decode"
            case .tensor: group == nil ? "linear_tensor" : "linear_lanes"
            }
            #expect(o.pipelineNames.contains { $0.hasPrefix(name) }, "\(k) but ran \(o.pipelineNames)")
            return k
        }
        #expect(try kernel(512, 128) == .tensor && kernel(511, 128) == .perRow && kernel(512, 127) == .perRow)
        #expect(try kernel(2048, 32) == .tensor && kernel(2048, 31) == .perRow && kernel(2731, 24) == .tensor)
        #expect(try kernel(8192, 23) == .perRow)
        #expect(try kernel(64, 256, inDim: 512) == .tensor && kernel(64, 255, inDim: 512) == .wide)   // outputs x 8 <= inputs
        #expect(try kernel(512, 128, group: 32) == .tensor)
        #expect(try kernel(512, 128, group: 8) == .matrix && kernel(512, 39, group: 8) == .perRow)
        #expect(try kernel(512, 128, .f32) == .matrix && kernel(512, 128, inDim: 72) == .matrix)
        #expect(try kernel(512, 128, .bf16, .fast) == .matrix && kernel(512, 128, .bf16, .reference) == .reference)
        // A view keeps its class for any row count.
        #expect(try kernel(512, 128) { $0.view(linears: .perRow) } == .perRow)
        #expect(try kernel(512, 128) { $0.view(linears: $0.linearClass(rows: 100)) } == .perRow)
        #expect(try kernel(512, 40, .f32) { $0.view(linears: $0.linearClass(rows: 39)) } == .perRow)
    }

    /// Row counts share a class exactly when every weight gets the same kernel.
    @Test func classes() throws {
        let o = Ops(context: try MetalContext(tuning: .defaults))
        (o.linearKernels, o.matmulMinRows, o.tensorLinearMinRows) = (.tensor, 40, 24)
        #expect(o.linearClass(rows: 23) == .perRow)
        let starts = (2...600).filter { o.linearClass(rows: $0) != o.linearClass(rows: $0 - 1) }
        #expect(starts == [24, 32, 40, 64, 128, 256, 512])
        o.linearKernels = .fast
        #expect((2...600).filter { o.linearClass(rows: $0) != o.linearClass(rows: $0 - 1) } == [40])
        #expect(o.linearClass(rows: 600) == .matrix)
    }

    static func model(_ m: ReferenceHarnessTests.Model, minRows: Int, minWork: Int = 1, halves: Int = 2) throws -> MetalChicken.Model {
        var t = KernelTuning.defaults
        t.numerics.tensorHalves = halves
        t.numerics.linearKernels = .tensor
        t.numerics.expertKernels = .tensor
        t.numerics.tensorLinearMinRows = minRows
        t.numerics.tensorLinearMinWork = minWork
        t.numerics.tensorLinearMinWorkWide = (minWork + 1) / 2
        return try MetalChicken.Model(directory: m.weights, context: MetalContext(tuning: t))
    }
    static func prompt(_ m: ReferenceHarnessTests.Model, _ i: Int, _ length: Int) throws -> [Int] {
        let ids = try ReferenceFixture(m.name).inputIDs
        return (0..<length).map { ids[($0 * 5 + i) % ids.count] }
    }

    /// Whole models: a chunk with every eligible linear on TensorOps agrees
    /// with the per-row kernels.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func modelsAgreeWithDecode(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try Self.model(m, minRows: 16), ids = try Self.prompt(m, 0, 40)
        let chunk = try model.makeSession(maxContext: 64).forward(ids)
        let steps = try model.makeSession(maxContext: 64, maxChunk: 1).forward(ids)
        let c = Comparison(chunk, steps, atol: 2e-4, rtol: 1e-3)
        #expect(c.passed, "\(m.name): \(c)")
        let f32 = !model.ops.pipelineNames.contains { $0.hasPrefix("linear_tensor") || $0.hasPrefix("linear_lanes") }
        #expect(!f32 || m.name.hasPrefix("tiny"), "\(m.name): linear_tensor never ran")
    }

    /// Chunks of every class in one step, whose rows add up to larger ones,
    /// with weights that take TensorOps from different row counts: each
    /// session gets its solo bits.
    @Test(arguments: ReferenceHarnessTests.endToEndModels, [2, 1])
    func batchedChunksKeepSoloBits(_ m: ReferenceHarnessTests.Model, halves: Int) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try Self.model(m, minRows: 9, minWork: 1024, halves: halves)   // 32 outputs from 32 rows, 64 from 16, 128 from 9
        let lengths = [8, 9, 12, 16, 23, 34, 41, 31, 1, 5]
        let batch = try model.makeBatch(maxContext: 200)
        let shared = try lengths.indices.map { try model.makeSession(maxContext: 200, requestID: $0, batch: batch) }
        let tokens = try lengths.enumerated().map { try Self.prompt(m, $0.offset, $0.element) }
        let together = try batch.run(StepManifest(step: 0, entries: lengths.indices.map {
            .init(requestID: $0, tokens: tokens[$0], startPosition: 0, logits: .all)
        }), sessions: shared)
        for i in lengths.indices {
            let alone = try model.makeSession(maxContext: 200).forward(tokens[i], logits: .all)
            #expect(together[i] == alone, "\(m.name) session \(i) (\(lengths[i]) tokens)")
        }
        #expect(m.name.hasPrefix("tiny") || model.ops.pipelineNames.contains { $0.hasPrefix("linear_tensor") || $0.hasPrefix("linear_lanes") }, "never ran")
    }
}
