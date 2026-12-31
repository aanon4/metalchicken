import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Hyper-connection reads of prompt chunks (hyper/hyper_tensor.metal) against
/// the kernels they replace.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU"))
struct TensorHyperTests {
    struct Shape: Sendable, CustomTestStringConvertible {
        let hidden, streams, rank, rows: Int
        var dtype = DType.bf16                 // norm and inject projection
        var inject = true, write = true
        var testDescription: String {
            "\(streams) x \(hidden) rank \(rank) rows \(rows) \(dtype.rawValue)"
                + (inject ? "" : ", no inject") + (write ? "" : ", no write")
        }
    }
    static let shapes: [Shape] = [
        .init(hidden: 2048, streams: 4, rank: 256, rows: 70),              // Qwen4
        .init(hidden: 2048, streams: 4, rank: 256, rows: 33),
        .init(hidden: 64, streams: 3, rank: 32, rows: 32),                 // a stream ends inside a simdgroup
        .init(hidden: 96, streams: 3, rank: 64, rows: 9, dtype: .f32),     // fewer rows than a tile
        .init(hidden: 704, streams: 3, rank: 96, rows: 45, dtype: .f32),
        .init(hidden: 3072, streams: 4, rank: 64, rows: 40),               // 8 values of four per thread
        .init(hidden: 4096, streams: 1, rank: 32, rows: 34),
        .init(hidden: 256, streams: 2, rank: 32, rows: 40, inject: false),
        .init(hidden: 256, streams: 4, rank: 32, rows: 40, write: false),
        .init(hidden: 256, streams: 4, rank: 32, rows: 40, inject: false, write: false),
    ]
    struct Result { var mixed, streams, inject: [Float] }

    static func weights(_ ctx: MetalContext, _ s: Shape) throws -> HyperWeights {
        let width = s.streams * s.hidden
        func rand(_ n: Int, _ scale: Float, _ seed: UInt64) -> [Float] {
            var rng = SplitMix(seed: seed)
            return (0..<n).map { _ in Float(rng.normal()) * scale }
        }
        func matrix(_ out: Int, _ inDim: Int, _ seed: UInt64) -> GPUTensor {
            FusedKernelTests.weight(ctx, rand(out * inDim, 1 / Float(inDim).squareRoot(), seed), dtype: .bf16, shape: [out, inDim])
        }
        return HyperWeights(norm: FusedKernelTests.weight(ctx, rand(width, 0.1, 1), dtype: s.dtype, shape: [width]),
                            down: matrix(s.rank, width, 2), up: matrix(width, s.rank, 3),
                            inject: s.inject ? FusedKernelTests.weight(ctx, rand(s.streams * width, 0.02, 4), dtype: s.dtype,
                                                                       shape: [s.streams, width]) : nil)
    }

    /// Rows `range` of the shape's inputs, read by `kernels`; the inject logits sit from row `at`.
    static func run(_ ctx: MetalContext, _ w: HyperWeights, _ s: Shape, _ kernels: KernelFamily, rows range: Range<Int>? = nil,
                    at: Int = 0, ops: Ops? = nil, streams given: [Float]? = nil) throws -> Result {
        let range = range ?? 0..<s.rows, n = range.count, width = s.streams * s.hidden
        func input(_ cols: Int, _ seed: UInt64) -> [Float] {   // rows of very different sizes
            var rng = SplitMix(seed: seed)
            let all = (0..<s.rows * cols).map { Float(rng.normal()) * Float([1, 1e-3, 300][$0 / cols % 3]) }
            return Array(all[range.lowerBound * cols..<range.upperBound * cols])
        }
        let o = ops ?? TensorLinearTests.ops(ctx, .tensor)
        o.hyperKernels = kernels
        let x = try ctx.floatBuffer(given ?? input(width, 5)), y = try ctx.floatBuffer(input(s.hidden, 6))
        let scratch = try HyperScratch(context: ctx, maxTokens: n + at, hidden: s.hidden, streams: s.streams, rank: s.rank)
        let logits = input(s.streams, 7).map { max(-4, min(4, $0)) }
        let held = scratch.inject.contents().bindMemory(to: Float.self, capacity: (n + at) * s.streams)
        for i in 0..<(n + at) * s.streams { held[i] = i < at * s.streams ? -7 : logits[i - at * s.streams] }
        let mixed = try ctx.floatBuffer([Float](repeating: -7, count: (n + 1) * s.hidden))
        try ctx.run { enc in
            try o.hyperRead(enc, w: w, streams: BufferSlice(x), mixed: BufferSlice(mixed), tokens: n, hidden: s.hidden,
                            count: s.streams, norm: NormSpec(eps: 1e-6, weightOffset: 1), scratch: scratch, injectRow: at,
                            write: s.write ? BufferSlice(y) : nil)
        }
        #expect(o.pipelineNames.contains { $0.hasPrefix("hc_norm_split") } == (kernels == .tensor))
        #expect(mixed.floats(count: (n + 1) * s.hidden)[(n * s.hidden)...].allSatisfy { $0 == -7 }, "wrote past the rows")
        let inject = scratch.inject.floats(count: (n + at) * s.streams)
        #expect(inject[..<(at * s.streams)].allSatisfy { $0 == -7 }, "wrote before the row")
        return Result(mixed: mixed.floats(count: n * s.hidden), streams: x.floats(count: n * width),
                      inject: Array(inject[(at * s.streams)...]))
    }

    /// The separate kernels' results, with one product per activation too
    /// (then the normed values in the mix are rounded to 11 bits as well: at
    /// most 2^-11 of a value); the streams exactly.
    @Test(arguments: shapes, [2, 1])
    func matchesSeparateKernels(_ s: Shape, halves: Int) throws {
        let ctx = try MetalContext.accurate(tensorHalves: halves), w = try Self.weights(ctx, s)
        let got = try Self.run(ctx, w, s, .tensor, at: 2), want = try Self.run(ctx, w, s, .fast)
        #expect(got.streams.map(\.bitPattern) == want.streams.map(\.bitPattern))
        let mixed = Comparison(got.mixed, want.mixed, atol: halves == 2 ? 2e-6 : 3e-4, rtol: halves == 2 ? 2e-5 : 0x1p-11)
        #expect(mixed.passed, "mixed: \(mixed)")
        let inject = Comparison(got.inject, want.inject, atol: 3e-5, rtol: 2e-5)
        #expect(inject.passed, "inject: \(inject)")
        #expect(want.mixed.contains { abs($0) > 0.1 } && (!s.inject || want.inject.contains { abs($0) > 0.1 }))
    }

    /// A row's bits do not depend on the rows beside it.
    @Test(arguments: shapes)
    func rowsKeepTheirBits(_ s: Shape) throws {
        let ctx = try MetalContext(), w = try Self.weights(ctx, s)
        let all = try Self.run(ctx, w, s, .tensor), part = s.rows / 3..<s.rows
        let own = try Self.run(ctx, w, s, .tensor, rows: part, at: 3)
        #expect(own.mixed == Array(all.mixed[(part.lowerBound * s.hidden)...]))
        #expect(own.streams == Array(all.streams[(part.lowerBound * s.streams * s.hidden)...]))
        #expect(own.inject == Array(all.inject[(part.lowerBound * s.streams)...]))
    }

    @Test func shapesItLeavesToTheOthers() throws {
        let ctx = try MetalContext(), o = Ops(context: ctx)
        o.hyperKernels = .tensor; o.linearKernels = .tensor
        func takes(_ s: Shape, rows: Int = 512, _ change: (Ops) -> Void = { _ in }) throws -> Bool {
            let v = o.view(linears: o.linearClass(rows: rows))
            change(v)
            return v.takesTensorHyper(try Self.weights(ctx, s), rows: rows, hidden: s.hidden, streams: s.streams)
        }
        let qwen4 = Shape(hidden: 2048, streams: 4, rank: 256, rows: 1)
        #expect(try takes(qwen4) && !takes(qwen4, rows: 4))
        #expect(try !takes(qwen4) { $0.hyperKernels = .fast } && !takes(qwen4) { $0.linearKernels = .fast })
        #expect(try !takes(.init(hidden: 64, streams: 5, rank: 32, rows: 1)))
        #expect(try !takes(.init(hidden: 80, streams: 4, rank: 32, rows: 1)))
        #expect(try !takes(.init(hidden: 4096, streams: 4 + 1, rank: 32, rows: 1)))
        #expect(try !takes(.init(hidden: 8192, streams: 3, rank: 32, rows: 1)))
        #expect(try !takes(.init(hidden: 64, streams: 4, rank: 16, rows: 1)))
    }

    // MARK: - Whole models

    /// synthetic-qwen4 with its low-rank matrices widened from 16 to 32 (or 64) by
    /// zeros (its rank is below a tile): the same function, so its reference holds.
    static let widened = widened(to: 32)
    /// `change`: what to make of a projection [outputs, inputs] of BF16 values.
    static func widened(to rank: Int, _ change: (Data, [Int]) throws -> Data = { d, _ in d }) -> URL {
        let source = Qwen4ReferenceTests.weights
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("tensor-hyper-\(UUID().uuidString)")
        do {
            let fm = FileManager.default
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            for name in try fm.contentsOfDirectory(atPath: source.path) {
                let from = source.appendingPathComponent(name), to = dir.appendingPathComponent(name)
                if name == "config.json" {
                    let text = try String(contentsOf: from, encoding: .utf8)
                    try text.replacingOccurrences(of: "\"hc_lowrank\": 16", with: "\"hc_lowrank\": \(rank)").write(to: to, atomically: true, encoding: .utf8)
                } else if name.hasSuffix(".safetensors") {
                    let file = try SafeTensorsFile(url: from)
                    try SafeTensorsWriter.write(file.tensors.values.map { t in
                        var data = Data(try file.bytes(t.name)), shape = t.shape
                        if t.name.contains("input_mix_weight_down") {
                            data.append(Data(count: data.count * (rank / 16 - 1))); shape[0] = rank
                        } else if t.name.contains("input_mix_weight_up") {
                            let row = data.count / shape[0]
                            data = (0..<shape[0]).reduce(into: Data()) { d, r in
                                d.append(data.subdata(in: r * row..<(r + 1) * row)); d.append(Data(count: row * (rank / 16 - 1)))
                            }
                            shape[1] = rank
                        }
                        if t.name.contains("input_mix_weight_") { data = try change(data, shape) }
                        return .init(name: t.name, dtype: t.dtype, shape: shape, data: data)
                    }, to: to)
                } else {
                    try fm.copyItem(at: from, to: to)
                }
            }
        } catch { fatalError("widened fixture: \(error)") }
        return dir
    }
    static func model(_ halves: Int = 2) throws -> MetalChicken.Model {
        var t = KernelTuning.defaults
        t.numerics.tensorHalves = halves
        t.numerics.linearKernels = .tensor
        t.numerics.hyperKernels = .tensor
        t.numerics.tensorLinearMinRows = 9
        t.numerics.tensorLinearMinWork = 512
        t.numerics.tensorLinearMinWorkWide = 512
        return try MetalChicken.Model(directory: widened, context: MetalContext(tuning: t))
    }

    @Test func modelMatchesTransformers() throws {
        let model = try Self.model(), ref = try ReferenceFixture(Qwen4ReferenceTests.name)
        let logits = try model.makeSession(maxContext: 64).forward(ref.inputIDs, logits: .all)
        let c = Comparison(logits, try ref.activation("logits").values, atol: 1e-4, rtol: 1e-3)
        #expect(c.passed, "\(c)")
        #expect(model.ops.pipelineNames.contains { $0.hasPrefix("hc_up_mix_tensor") }, "never ran")
    }

    /// Sessions whose rows take these kernels beside others whose rows do not.
    @Test(arguments: [2, 1])
    func batchedChunksKeepSoloBits(halves: Int) throws {
        let model = try Self.model(halves), ids = try ReferenceFixture(Qwen4ReferenceTests.name).inputIDs
        let lengths = [8, 9, 12, 16, 23, 34, 41, 31, 1, 5]
        let batch = try model.makeBatch(maxContext: 200)
        let shared = try lengths.indices.map { try model.makeSession(maxContext: 200, requestID: $0, batch: batch) }
        let tokens = lengths.enumerated().map { i, n in (0..<n).map { ids[($0 * 5 + i) % ids.count] } }
        let together = try batch.run(StepManifest(step: 0, entries: lengths.indices.map {
            .init(requestID: $0, tokens: tokens[$0], startPosition: 0, logits: .all)
        }), sessions: shared)
        for i in lengths.indices {
            #expect(try together[i] == model.makeSession(maxContext: 200).forward(tokens[i], logits: .all), "\(lengths[i]) tokens")
        }
    }
}
