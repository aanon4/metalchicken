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
        .init(out: 128, inDim: 64, rows: 32),                       // one whole tile
        .init(out: 256, inDim: 2048, rows: 100),
        .init(out: 300, inDim: 216, rows: 45),                      // ragged outputs, rows and last k step
        .init(out: 33, inDim: 40, rows: 17),                        // smaller than a tile
        .init(out: 160, inDim: 8, rows: 3),                         // less than one k step
        .init(out: 290, inDim: 256, rows: 40, rowView: 17..<280),
        .init(out: 140, inDim: 256, rows: 40, columns: 6..<206),    // stride > inDim
        .init(out: 128, inDim: 64, rows: 32, group: 32),
        .init(out: 256, inDim: 2048, rows: 100, group: 32),
        .init(out: 300, inDim: 216, rows: 45, group: 8),
        .init(out: 33, inDim: 256, rows: 17, group: 128),
        .init(out: 290, inDim: 256, rows: 40, group: 32, rowView: 17..<280),
        .init(out: 140, inDim: 256, rows: 40, group: 32, columns: 64..<192),
    ]

    static func ops(_ ctx: MetalContext, _ kernels: KernelFamily) -> Ops {
        let o = Ops(context: ctx)
        o.linearKernels = kernels
        o.matmulMinRows = 1; o.matmulWideMaxOutputs = 0
        o.tensorLinearMinRows = 1; o.tensorLinearMinOutputs = 1
        return o
    }
    /// `x` rows sit `gap` floats apart; so do the results, whose gaps must stay untouched.
    static func run(_ o: Ops, _ w: GPUTensor, _ x: [Float], rows: Int, gap: Int = 0) throws -> [Float] {
        let inDim = w.shape[1], out = w.shape[0]
        var padded = [Float](repeating: .nan, count: rows * (inDim + gap))
        for r in 0..<rows { padded.replaceSubrange((r * (inDim + gap))..<(r * (inDim + gap) + inDim), with: x[(r * inDim)..<((r + 1) * inDim)]) }
        let y = try o.context.floatBuffer([Float](repeating: -7, count: rows * (out + gap)))
        let xb = try o.context.floatBuffer(padded)
        try o.context.run { enc in
            try o.linear(enc, x: BufferSlice(xb), weight: w, out: BufferSlice(y), rows: rows,
                         inStride: inDim + gap, outStride: out + gap)
        }
        let all = y.floats(count: rows * (out + gap))
        for r in 0..<rows { #expect(all[(r * (out + gap) + out)..<((r + 1) * (out + gap))].allSatisfy { $0 == -7 }, "wrote past row \(r)") }
        return (0..<rows).flatMap { all[($0 * (out + gap))..<($0 * (out + gap) + out)] }
    }

    @Test(arguments: shapes)
    func matchesReference(_ s: Shape) throws {
        let ctx = try MetalContext()
        var w = try s.group.map { try Int4LinearTests.weights(ctx, out: s.out, inDim: s.inDim, group: $0, seed: 3).int4 }
            ?? MatmulLinearTests.weights(ctx, out: s.out, inDim: s.inDim, dtype: .bf16, seed: 3)
        if let r = s.rowView { w = w.rows(r) }
        if let c = s.columns { w = w.columns(c) }
        let x = BatchedExpertTests.input(s.rows, w.shape[1], seed: 4)
        let o = Self.ops(ctx, .tensor)
        let all = try Self.run(o, w, x, rows: s.rows, gap: 8)
        #expect(o.pipelineNames == ["linear_tensor_\(s.group == nil ? "bf16" : "int4")"])
        let c = Comparison(all, try Self.run(Self.ops(ctx, .reference), w, x, rows: s.rows), atol: 1e-5, rtol: 1e-4)
        #expect(c.passed, "\(c)")
        // A row's bits do not depend on the rows beside it.
        let first = s.rows / 3, n = max(1, s.rows / 2), h = w.shape[1], v = w.shape[0]
        let part = try Self.run(o, w, Array(x[(first * h)..<((first + n) * h)]), rows: n)
        #expect(part == Array(all[(first * v)..<((first + n) * v)]))
    }

    /// Activation rows from 1e-4 to 1e5 (and zero, and one large outlier),
    /// weight rows from 2^-30 to 2^14: one relative tolerance everywhere.
    @Test(arguments: [nil, 8, 32] as [Int?])
    func extremeMagnitudes(group: Int?) throws {
        let ctx = try MetalContext(), out = 200, inDim = 256, rows = 40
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

    /// Rows and outputs decide; F32 weights keep the simdgroup kernel.
    @Test func selection() throws {
        let ctx = try MetalContext(tuning: .defaults)
        func used(_ out: Int, _ rows: Int, _ dtype: DType = .bf16, _ kernels: KernelFamily = .tensor,
                  _ view: (Ops) -> Ops = { $0 }) throws -> Bool {
            let o = Ops(context: ctx)
            o.linearKernels = kernels
            let w = try MatmulLinearTests.weights(ctx, out: out, inDim: 64, dtype: dtype, seed: 1)
            _ = try Self.run(view(o), w, [Float](repeating: 1, count: rows * 64), rows: rows)
            return o.pipelineNames.contains { $0.hasPrefix("linear_tensor") }
        }
        #expect(try used(512, 128))
        #expect(try !used(511, 128) && !used(512, 127) && !used(512, 128, .f32) && !used(512, 128, .bf16, .fast))
        #expect(try !used(512, 128, .bf16, .tensor) { $0.view(linears: .matrix, perTokenExperts: false) })
        #expect(try !used(512, 128, .bf16, .tensor) { $0.view(linears: .perRow, perTokenExperts: false) })
    }

    static func model(_ m: ReferenceHarnessTests.Model, minRows: Int) throws -> MetalChicken.Model {
        var t = KernelTuning.defaults
        t.numerics.linearKernels = .tensor
        t.numerics.expertKernels = .tensor
        t.numerics.tensorLinearMinRows = minRows
        t.numerics.tensorLinearMinOutputs = 1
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
        let f32 = !model.ops.pipelineNames.contains { $0.hasPrefix("linear_tensor") }
        #expect(!f32 || m.name.hasPrefix("tiny"), "\(m.name): linear_tensor never ran")
    }

    /// Chunks of all three classes in one step (per-row, matrix ones whose
    /// rows add up past the TensorOps threshold, TensorOps): each session
    /// gets its solo bits.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func batchedChunksKeepSoloBits(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try Self.model(m, minRows: 24)
        let lengths = [18, 20, 30, 3, 5, 17]
        let batch = try model.makeBatch(maxContext: 128)
        let shared = try lengths.indices.map { try model.makeSession(maxContext: 128, requestID: $0, batch: batch) }
        let tokens = try lengths.enumerated().map { try Self.prompt(m, $0.offset, $0.element) }
        let together = try batch.run(StepManifest(step: 0, entries: lengths.indices.map {
            .init(requestID: $0, tokens: tokens[$0], startPosition: 0, logits: .all)
        }), sessions: shared)
        for i in lengths.indices {
            let alone = try model.makeSession(maxContext: 128).forward(tokens[i], logits: .all)
            #expect(together[i] == alone, "\(m.name) session \(i) (\(lengths[i]) tokens)")
        }
    }
}
