import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Hyper-connections in 8 bits (`numerics.hyperBits`): the weights made at load, and
/// the kernels that take them (hyper/hyper_int8, hyper_decode's `_int8`).
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU"))
struct Int8HyperTests {
    typealias Shape = TensorHyperTests.Shape
    static let shapes: [Shape] = [
        .init(hidden: 2048, streams: 4, rank: 256, rows: 70),              // Qwen4
        .init(hidden: 2048, streams: 4, rank: 256, rows: 32),
        .init(hidden: 64, streams: 3, rank: 64, rows: 64),                 // a stream ends inside a simdgroup
        .init(hidden: 256, streams: 3, rank: 128, rows: 25),               // fewer rows than a tile
        .init(hidden: 3072, streams: 4, rank: 64, rows: 40),               // 8 values of four per thread
        .init(hidden: 256, streams: 2, rank: 128, rows: 45, inject: false),
        .init(hidden: 512, streams: 1, rank: 64, rows: 39, write: false),
        .init(hidden: 256, streams: 4, rank: 128, rows: 40, inject: false, write: false),
    ]

    static func context(_ change: (inout KernelTuning) -> Void = { _ in }) throws -> MetalContext {
        var t = KernelTuning.m5Max
        (t.numerics.tensorLinearMinWork, t.numerics.tensorLinearMinWorkWide) = (512, 512)     // small shapes too
        change(&t)
        return try MetalContext(tuning: t)
    }
    static func weights(_ ctx: MetalContext, _ s: Shape) throws -> HyperWeights {
        var w = try TensorHyperTests.weights(ctx, s)
        w.codes = try #require(try w.codes(ctx))
        return w
    }
    /// The float weights the codes stand for.
    static func dequantized(_ ctx: MetalContext, _ w: HyperWeights, _ s: Shape) throws -> HyperWeights {
        let c = try #require(w.codes), width = s.streams * s.hidden
        func f32(_ v: [Float], _ shape: [Int]) -> GPUTensor { FusedKernelTests.weight(ctx, v, dtype: .f32, shape: shape) }
        return HyperWeights(norm: w.norm, down: f32(c.down.values(outputs: s.rank, inputs: width), [s.rank, width]),
                            up: f32(c.up.values(outputs: width, inputs: s.rank), [width, s.rank]), inject: w.inject)
    }

    /// Each weight within half a step of its group's scale, which its largest value reaches; stride, offset, zeros.
    @Test func weightsKeepTheirValues() throws {
        let ctx = try Self.context(), rows = 64, cols = 192, stride = 200
        var rng = SplitMix(seed: 3)
        var all = (0..<(rows + 1) * stride).map { _ in Float(bitPattern: (Float(rng.normal()) * 0.1).bitPattern & 0xFFFF_0000) }
        for k in 64..<128 { all[6 * stride + k] = 0 }                      // a group of zeros in row 5
        all[10 * stride + 70] = -31
        let w = FusedKernelTests.weight(ctx, all, dtype: .bf16, shape: [rows + 1, stride]).rows(1..<rows + 1).columns(0..<cols)
        let c = try #require(try HyperCodes(w, context: ctx)), got = c.values(outputs: rows, inputs: cols)
        for o in 0..<rows { for g in 0..<cols / 64 {
            let exact = (0..<64).map { all[(o + 1) * stride + g * 64 + $0] }, largest = exact.map(abs).max()!
            for k in 0..<64 { #expect(abs(got[o * cols + g * 64 + k] - exact[k]) <= largest / 127 * 0.51, "\(o) \(g * 64 + k)") }
            #expect((0..<64).map { abs(got[o * cols + g * 64 + $0]) }.max()! <= largest * 1.01)
        } }
        all[3 * stride + 5] = .infinity
        #expect(try HyperCodes(FusedKernelTests.weight(ctx, all, dtype: .bf16, shape: [rows + 1, stride]).rows(1..<rows + 1).columns(0..<cols), context: ctx) == nil)
        #expect(!HyperCodes.fits(FusedKernelTests.weight(ctx, all, dtype: .f32, shape: [32, 64])))
        #expect(!HyperCodes.fits(FusedKernelTests.weight(ctx, all, dtype: .bf16, shape: [33, 64])))
        #expect(!HyperCodes.fits(FusedKernelTests.weight(ctx, all, dtype: .bf16, shape: [32, 96])))
    }

    // MARK: - Prompt chunks

    struct Inputs { var x, y, logits: [Float] }
    static func inputs(_ s: Shape) -> Inputs {
        func input(_ cols: Int, _ seed: UInt64) -> [Float] {   // rows of very different sizes
            var rng = SplitMix(seed: seed)
            return (0..<s.rows * cols).map { Float(rng.normal()) * Float([1, 1e-3, 300][$0 / cols % 3]) }
        }
        return Inputs(x: input(s.streams * s.hidden, 5).map { Float(bitPattern: $0.bitPattern & 0xFFFF_0000) }, y: input(s.hidden, 6),
                      logits: input(s.streams, 7).map { max(-4, min(4, $0)) })
    }
    static func bf16(_ v: Double) -> Double {   // to nearest, ties to even
        let f = Float(v), low = f.bitPattern & 0xFFFF, base = f.bitPattern >> 16
        return Double(Float(bitPattern: (base + (low > 0x8000 || low == 0x8000 && base & 1 == 1 ? 1 : 0)) << 16))
    }

    struct Result { var mixed, streams, inject: [Float]; var split: [Float] }
    /// Rows `range` of the inputs through the 8-bit kernels, over BF16 streams.
    static func run(_ ctx: MetalContext, _ w: HyperWeights, _ s: Shape, rows range: Range<Int>? = nil, at: Int = 0, ops given: Ops? = nil,
                    float: Bool = true) throws -> Result {
        let range = range ?? 0..<s.rows, n = range.count, width = s.streams * s.hidden, i = inputs(s), o = given ?? Ops(context: ctx)
        func part(_ v: [Float], _ cols: Int) -> [Float] { Array(v[range.lowerBound * cols..<range.upperBound * cols]) }
        let x = try ctx.floatBuffer(part(i.x, width)), y = try ctx.floatBuffer(part(i.y, s.hidden)), x16 = try ctx.floatBuffer(count: n * width / 2)
        let scratch = try HyperScratch(context: ctx, maxTokens: n + at, hidden: s.hidden, streams: s.streams, rank: s.rank)
        let held = scratch.inject.contents().bindMemory(to: Float.self, capacity: (n + at) * s.streams), logits = part(i.logits, s.streams)
        for j in 0..<(n + at) * s.streams { held[j] = j < at * s.streams ? -7 : logits[j - at * s.streams] }
        let mixed = try ctx.floatBuffer([Float](repeating: -7, count: (n + 1) * s.hidden))
        let split = try Ops.SplitRows(ctx, rows: n, inDim: s.hidden)
        #expect(o.takesInt8Hyper(w, rows: n, hidden: s.hidden, streams: s.streams))
        try ctx.run { enc in
            try o.narrowStreams(enc, BufferSlice(x), to: BufferSlice(x16), count: n * width)
            try o.int8HyperRead(enc, w: w, streams: BufferSlice(x16), mixed: BufferSlice(mixed), rows: n, hidden: s.hidden, streams: s.streams,
                                norm: NormSpec(eps: 1e-6, weightOffset: 1), scratch: scratch, injectRow: at, write: s.write ? BufferSlice(y) : nil,
                                split: HyperSplit(rows: split, float: float))
            try o.widenStreams(enc, BufferSlice(x16), to: BufferSlice(x), count: n * width)
        }
        let all = mixed.floats(count: (n + 1) * s.hidden)
        #expect(all[(float ? n * s.hidden : 0)...].allSatisfy { $0 == -7 }, "wrote past the rows")
        let inject = scratch.inject.floats(count: (n + at) * s.streams)
        #expect(inject[..<(at * s.streams)].allSatisfy { $0 == -7 }, "wrote before the row")
        let halves = (split.halves.buffer.contents() + split.halves.offset).assumingMemoryBound(to: Float16.self)
        let scale = (split.scale.buffer.contents() + split.scale.offset).assumingMemoryBound(to: Float.self)
        return Result(mixed: Array(all[..<(n * s.hidden)]), streams: x.floats(count: n * width), inject: Array(inject[(at * s.streams)...]),
                      split: (0..<n * s.hidden).map { Float(halves[$0]) / scale[$0 / s.hidden] })
    }

    /// Plain loops in double precision over the same codes.
    static func expected(_ w: HyperWeights, _ s: Shape) throws -> (mixed: [Double], streams: [Double], inject: [Double]) {
        let i = inputs(s), n = s.streams, h = s.hidden, width = n * h, c = try #require(w.codes)
        func floats(_ t: GPUTensor) -> [Double] {
            let p = (t.buffer.contents() + t.offset).assumingMemoryBound(to: UInt16.self)
            return (0..<t.shape.reduce(1, *)).map { Double(Float(bitPattern: UInt32(p[$0]) << 16)) }
        }
        let norm = floats(w.norm), wi = w.inject.map(floats)
        var x = i.x.map(Double.init), inject: [Double] = [], normed: [Double] = []
        for r in 0..<s.rows {
            var row: [Double] = [], logits = [Double](repeating: 0, count: n)
            for t in 0..<n {
                let at = r * width + t * h, old = 2 / (1 + exp(-Double(i.logits[r * n + t]) / Double(n)))
                if s.write { for j in 0..<h { x[at + j] = bf16(x[at + j] + Double(i.y[r * h + j]) * old) } }
                let v = (0..<h).map { x[at + $0] }, rms = 1 / (v.reduce(0) { $0 + $1 * $1 } / Double(h) + 1e-6).squareRoot()
                let scaled = (0..<h).map { v[$0] * (1 + norm[t * h + $0]) * rms }
                if let wi { for l in 0..<n { for j in 0..<h { logits[l] += wi[l * width + t * h + j] * scaled[j] } } }
                row += scaled
            }
            inject += wi == nil ? i.logits[r * n..<(r + 1) * n].map(Double.init) : logits
            normed += Int8ActivationTests.rounded(row, group: 64)
        }
        let down = Int8ActivationTests.product(normed, c.down.values(outputs: s.rank, inputs: width).map(Double.init), inner: width)
        let low = Int8ActivationTests.rounded(down.map { let v = $0 / Double(n); return v / (1 + exp(-v)) }, group: 32)
        let up = Int8ActivationTests.product(low, c.up.values(outputs: width, inputs: s.rank).map(Double.init), inner: s.rank)
        let mixed = (0..<s.rows * h).map { at in
            (0..<n).reduce(0.0) { let i = at / h * width + $1 * h + at % h; return $0 + normed[i] / (1 + exp(-up[i])) } / Double(n)
        }
        return (mixed, x, inject)
    }

    static func expectClose(_ got: [Float], _ want: [Double], hidden: Int) {
        let off = zip(got, want).map { abs(Double($0) - $1) }, rows = off.count / hidden
        let good = (0..<rows).filter { r in off[r * hidden..<(r + 1) * hidden].filter { !($0 < 2e-5) }.count <= hidden / 500 }.count
        #expect(good >= rows - max(1, rows / 10) && off.allSatisfy { $0 < 0.03 }, "\(good) of \(rows) rows, at most \(off.max()!)")
    }

    @Test(arguments: shapes)
    func matchesPlainLoops(_ s: Shape) throws {
        let ctx = try Self.context(), w = try Self.weights(ctx, s), got = try Self.run(ctx, w, s, at: 2), want = try Self.expected(w, s)
        // A value halfway between two BF16 values, or two codes, may go either way: a step of one value of the
        // streams, or, where it is one of the down projection's, a little of all of its row.
        #expect(zip(got.streams, want.streams).filter { Double($0) != $1 }.count <= got.streams.count / 10_000)
        #expect(zip(got.streams, want.streams).allSatisfy { abs(Double($0) - $1) <= abs($1) * 0.02 })
        Self.expectClose(got.mixed, want.mixed, hidden: s.hidden)
        #expect(zip(got.inject, want.inject).allSatisfy { abs(Double($0) - $1) < 3e-4 })
        #expect(zip(got.split, got.mixed).allSatisfy { abs($0 - $1) <= abs($1) * 0x1p-11 + 1e-6 }, "split rows")
        #expect(want.mixed.contains { abs($0) > 0.1 } && (!s.inject || want.inject.contains { abs($0) > 0.1 }))
    }

    /// A row's bits do not depend on the rows beside it, nor on which form of the result is asked for.
    @Test(arguments: shapes)
    func rowsKeepTheirBits(_ s: Shape) throws {
        let ctx = try Self.context(), w = try Self.weights(ctx, s), o = Ops(context: ctx), kind = o.linearClass(rows: s.rows), v = o.view(linears: kind)
        let all = try Self.run(ctx, w, s), width = s.streams * s.hidden
        for part in [s.rows / 3..<s.rows, s.rows - 1..<s.rows, 0..<33].filter({ $0.upperBound <= s.rows }) {
            let own = try Self.run(ctx, w, s, rows: part, at: 3, ops: v)
            #expect(own.mixed == Array(all.mixed[part.lowerBound * s.hidden..<part.upperBound * s.hidden]))
            #expect(own.split == Array(all.split[part.lowerBound * s.hidden..<part.upperBound * s.hidden]))
            #expect(own.streams == Array(all.streams[part.lowerBound * width..<part.upperBound * width]))
            #expect(own.inject == Array(all.inject[part.lowerBound * s.streams..<part.upperBound * s.streams]))
        }
        #expect(try Self.run(ctx, w, s, float: false).split == all.split)
    }

    /// Larger classes of rows sum the down product in one run: other bits, the same values.
    @Test func oneRunOfLargeChunks() throws {
        let s = Shape(hidden: 2048, streams: 4, rank: 256, rows: 40)
        let ctx = try Self.context(), w = try Self.weights(ctx, s), o = Ops(context: ctx), v = o.view(linears: o.linearClass(rows: 2048))
        let got = try Self.run(ctx, w, s, ops: v), few = try Self.run(ctx, w, s, rows: 0..<5, ops: v)
        #expect(v.pipelineNames.contains("hc_down_int8_r1") && !v.pipelineNames.contains("hc_down_int8_r4"))
        #expect(few.mixed == Array(got.mixed[..<(5 * s.hidden)]))
        let c = Comparison(got.mixed, try Self.run(ctx, w, s).mixed, atol: 0.03, rtol: 0)
        #expect(c.passed, "\(c)")
        Self.expectClose(got.mixed, try Self.expected(w, s).mixed, hidden: s.hidden)
    }

    // MARK: - Generation steps

    @Test(arguments: [Shape(hidden: 2048, streams: 4, rank: 256, rows: 1), .init(hidden: 2048, streams: 4, rank: 256, rows: 19),
                      .init(hidden: 256, streams: 3, rank: 128, rows: 9), .init(hidden: 512, streams: 2, rank: 128, rows: 5, inject: false),
                      .init(hidden: 256, streams: 1, rank: 256, rows: 8, write: false), .init(hidden: 256, streams: 2, rank: 64, rows: 3)])
    func stepsMatchDequantizedWeights(_ s: Shape) throws {
        let ctx = try Self.context(), w = try Self.weights(ctx, s), o = Ops(context: ctx).decodeView()
        let got = try step(ctx, w, s, o), plain = Ops(context: ctx).decodeView()
        plain.decodeKernels = .fast
        let want = try step(ctx, try Self.dequantized(ctx, w, s), s, plain)
        #expect(o.pipelineNames.contains("hc_down_decode_bf16_int8") && o.pipelineNames.contains("hc_up_mix_decode_bf16_int8"))
        #expect(got.streams == want.streams)
        let mixed = Comparison(got.mixed, want.mixed, atol: 2e-6, rtol: 2e-5), inject = Comparison(got.inject, want.inject, atol: 3e-5, rtol: 2e-5)
        #expect(mixed.passed && inject.passed, "\(mixed) \(inject)")
        for r in 0..<s.rows {      // each row as alone
            #expect(try step(ctx, w, s, o, rows: r..<r + 1).mixed == Array(got.mixed[r * s.hidden..<(r + 1) * s.hidden]))
        }
    }
    /// Short prompt pieces, too: 9 to 31 rows of Qwen4's shape are too few for the chunks' kernels, and took the weights in 16 bits.
    @Test func shortPiecesRunAsSteps() throws {
        let t = KernelTuning.m5Max, ctx = try MetalContext(tuning: t)
        for rows in [8, 9, 16, 31, 32] {
            let s = Shape(hidden: 2048, streams: 4, rank: 256, rows: rows), w = try Self.weights(ctx, s), o = Ops(context: ctx)
            #expect(o.takesInt8Hyper(w, rows: rows, hidden: 2048, streams: 4) == (rows == 32))
            guard rows < 32 else { continue }
            let got = try step(ctx, w, s, o), want = try step(ctx, w, s, o.decodeView())
            #expect(got.mixed == want.mixed && got.streams == want.streams && got.inject == want.inject, "\(rows) rows")
            #expect(o.pipelineNames.filter { $0.hasPrefix("hc_") }.allSatisfy { $0.hasSuffix("int8") || $0.hasPrefix("hc_norm_decode") }, "\(o.pipelineNames)")
        }
    }
    /// Only then may the weights in 16 bits be let go.
    @Test func whenOnlyCodesAreRead() throws {
        let s = Shape(hidden: 2048, streams: 4, rank: 256, rows: 1)
        func only(_ s: Shape, codes: Bool = true, _ change: (inout KernelTuning) -> Void = { _ in }) throws -> Bool {
            var t = KernelTuning.m5Max
            change(&t)
            let ctx = try MetalContext(tuning: t), w = codes ? try Self.weights(ctx, s) : try TensorHyperTests.weights(ctx, s)
            return w.readsOnlyCodes(Ops(context: ctx), hidden: s.hidden, streams: s.streams)
        }
        #expect(try only(s) && !only(s, codes: false))
        #expect(try !only(s) { $0.numerics.decodeKernels = .fast } && !only(s) { $0.numerics.linearKernels = .fast })
        #expect(try !only(.init(hidden: 128, streams: 3, rank: 64, rows: 1)))      // steps of narrow streams take 16 bits
        // Such a model's stay locked (some pages twice: with their neighbours').
        #expect(try Self.model().weights.keptBytes >= Self.model(Self.widened) { $0.numerics.hyperBits = 16 }.weights.keptBytes)
    }
    /// Streams that do not divide into runs of whole groups keep their weights in 16 bits.
    @Test func stepsOfNarrowStreams() throws {
        let ctx = try Self.context(), s = Shape(hidden: 128, streams: 3, rank: 64, rows: 6), o = Ops(context: ctx).decodeView()
        let got = try step(ctx, try Self.weights(ctx, s), s, o), plain = try step(ctx, try TensorHyperTests.weights(ctx, s), s, o)
        #expect(got.mixed == plain.mixed && got.inject == plain.inject && got.streams == plain.streams)
        #expect(o.pipelineNames.contains("hc_down_decode_bf16_bf16") && !o.pipelineNames.contains("hc_down_decode_bf16_int8"))
    }
    func step(_ ctx: MetalContext, _ w: HyperWeights, _ s: Shape, _ o: Ops, rows range: Range<Int>? = nil) throws -> TensorHyperTests.Result {
        let range = range ?? 0..<s.rows, n = range.count, width = s.streams * s.hidden, i = Self.inputs(s)
        func part(_ v: [Float], _ cols: Int) -> [Float] { Array(v[range.lowerBound * cols..<range.upperBound * cols]) }
        let x = try ctx.floatBuffer(part(i.x, width)), y = try ctx.floatBuffer(part(i.y, s.hidden)), mixed = try ctx.floatBuffer(count: n * s.hidden)
        let scratch = try HyperScratch(context: ctx, maxTokens: n, hidden: s.hidden, streams: s.streams, rank: s.rank)
        scratch.inject.contents().copyMemory(from: part(i.logits, s.streams), byteCount: n * s.streams * 4)
        try ctx.run { enc in
            try o.hyperRead(enc, w: w, streams: BufferSlice(x), mixed: BufferSlice(mixed), tokens: n, hidden: s.hidden, count: s.streams,
                            norm: NormSpec(eps: 1e-6, weightOffset: 1), scratch: scratch, write: s.write ? BufferSlice(y) : nil)
        }
        return .init(mixed: mixed.floats(count: n * s.hidden), streams: x.floats(count: n * width), inject: scratch.inject.floats(count: n * s.streams))
    }

    @Test func whenTheyRun() throws {
        let s = Shape(hidden: 256, streams: 4, rank: 64, rows: 40)
        let ctx = try Self.context(), w = try Self.weights(ctx, s), o = Ops(context: ctx)
        #expect(o.takesInt8Hyper(w, rows: 512, hidden: 256, streams: 4) && !o.takesInt8Hyper(w, rows: 4, hidden: 256, streams: 4))
        #expect(!o.takesInt8Hyper(try TensorHyperTests.weights(ctx, s), rows: 512, hidden: 256, streams: 4))
        #expect(!o.decodeView().takesInt8Hyper(w, rows: 40, hidden: 256, streams: 4))
        func narrows(_ change: (inout KernelTuning) -> Void) throws -> Bool { try Self.model(Self.widened, change).narrowsHyper }
        #expect(try narrows { _ in } && !narrows { $0.numerics.hyperBits = 16 } && !narrows { $0.numerics.tensorHalves = 2 })
        #expect(try !narrows { $0.numerics.hyperKernels = .fast } && !narrows { $0.numerics.decodeKernels = .fast })
    }

    // MARK: - Whole models

    /// synthetic-qwen4 with projections of rank 64 (`TensorHyperTests.widened`).
    static let widened = TensorHyperTests.widened(to: 64)
    /// The same model with 4-bit experts and linears: its chunks' experts leave 8-bit rows (`ExpertSum`).
    static let widenedInt4 = TensorHyperTests.widened(Qwen4ReferenceTests.weights.deletingLastPathComponent().appendingPathComponent("synthetic-qwen4-linears-int4"), to: 64)
    static func model(_ dir: URL = widened, _ change: (inout KernelTuning) -> Void = { _ in }) throws -> MetalChicken.Model {
        try MetalChicken.Model(directory: dir, context: context(change))
    }
    static func ids(_ n: Int, _ i: Int = 0) throws -> [Int] {
        let ids = try ReferenceFixture(Qwen4ReferenceTests.name).inputIDs
        return (0..<n).map { ids[($0 * 5 + i) % ids.count] }
    }

    /// The same model with the values its projections have in 8 bits, in BF16.
    static let rounded: URL = {
        let ctx = try! context()
        return TensorHyperTests.widened(to: 64) { data, shape in
            let b = ctx.device.makeBuffer(bytes: [UInt8](data), length: data.count, options: .storageModeShared)!
            let c = try HyperCodes(GPUTensor(name: "w", dtype: .bf16, shape: shape, slice: BufferSlice(b)), context: ctx)!
            return c.values(outputs: shape[0], inputs: shape[1]).reduce(into: Data(capacity: data.count)) { d, v in
                withUnsafeBytes(of: UInt16(Float(bf16(Double(v))).bitPattern >> 16)) { d.append(contentsOf: $0) }
            }
        }
    }()

    /// Close to the model with such weights in 16 bits; what is left is the rounding of streams and normed rows.
    @Test func modelIsCloseToRoundedWeights() throws {
        let model = try Self.model(), tokens = try Self.ids(90), v = model.arch.vocabSize
        func logits(_ m: MetalChicken.Model) throws -> [Float] { try m.makeSession(maxContext: 200).forward(tokens, logits: .all) }
        let got = try logits(model), plain = try logits(Self.model { $0.numerics.hyperBits = 16 })
        let rounded = try logits(MetalChicken.Model(directory: Self.rounded, context: Self.context { $0.numerics.hyperBits = 16 }))
        func distance(_ a: [Float], _ b: [Float]) -> [Float] {
            (0..<tokens.count).map { r in ((0..<v).reduce(Float(0)) { let d = a[r * v + $1] - b[r * v + $1]; return $0 + d * d } / Float(v)).squareRoot() }
        }
        let own = distance(got, rounded)
        #expect(rounded != plain && got != rounded)
        #expect(own.sorted()[45] < 0.03, "\(own.sorted()[45])")
        #expect(model.ops.pipelineNames.contains("hc_up_mix_int8"))
    }

    /// The last row's logits do not depend on whether the last layer runs for the others (`headRuns`).
    @Test func lastRowsAlone() throws {
        let model = try Self.model(), tokens = try Self.ids(75)
        func last(_ short: Bool) throws -> [Float] {
            let s = try model.makeSession(maxContext: 200, speculative: false)
            s.batch.shortensLastLayer = short
            return try s.forward(tokens, logits: .last)
        }
        #expect(try last(true) == last(false))
        #expect(model.ops.pipelineNames.contains("hc_down_int8_r4") && !model.ops.pipelineNames.contains("hc_up_mix_tensor_bf16"))
    }

    /// A read that adds up the last block's experts itself (`hc_norm_experts`) gives the bits of a sum of its own before it.
    @Test func expertsSummedInTheRead() throws {
        let model = try Self.model(Self.widenedInt4), lengths = [3, 70, 65, 9, 130]
        func run(_ scratch: ScratchPoolTests.Scratch = .shared) throws -> (logits: [[Float]], kernels: Set<String>) {
            let batch = try model.makeBatch(maxContext: 400)
            try ScratchPoolTests.prepare(batch, scratch)
            let sessions = try lengths.indices.map { try model.makeSession(maxContext: 300, requestID: $0, batch: batch) }
            let logits = try (0..<2).flatMap { step in
                try batch.run(StepManifest(step: step, entries: lengths.indices.map {
                    .init(requestID: $0, tokens: try Self.ids(lengths[$0], $0 + step), startPosition: step * lengths[$0], logits: .all)
                }), sessions: sessions)
            }
            return (logits, model.ops.pipelineNames)
        }
        model.moe!.sumsInReads = false
        let apart = try run()
        #expect(apart.kernels.contains("moe_combine_codes") && !apart.kernels.contains { $0.hasPrefix("hc_norm_experts") })
        model.moe!.sumsInReads = true
        let one = try run()
        #expect(one.kernels.contains { $0.hasPrefix("hc_norm_experts") })
        #expect(one.logits == apart.logits)
        // What the read needs outlives the block that wrote it.
        #expect(try run(.nans).logits == one.logits && run(.large).logits == one.logits)
        // Hyper-connections in 16 bits take a sum of its own.
        let wide = try Self.model(Self.widenedInt4) { $0.numerics.hyperBits = 16 }, tokens = try Self.ids(130)
        func logits() throws -> [Float] { try wide.makeSession(maxContext: 200).forward(tokens, logits: .all) }
        let sixteen = try logits()
        #expect(wide.ops.pipelineNames.contains("moe_combine_codes") && !wide.ops.pipelineNames.contains { $0.hasPrefix("hc_norm_experts") })
        wide.moe!.sumsInReads = false
        #expect(try logits() == sixteen)
        // A shared expert with a launch of its own is no slot of the token's: nothing may be left out.
        model.moe!.laneSharedExpert = false
        let solo = try model.makeSession(maxContext: 200).forward(tokens, logits: .all)
        model.moe!.sumsInReads = false
        #expect(try model.makeSession(maxContext: 200).forward(tokens, logits: .all) == solo)
    }

    /// Rows that a draft model reads between two layers hold the experts that the read before them added up.
    @Test func draftReadsSummedExperts() throws {
        let m = try BlockDraftTests.changed("qwen4-mean", #""target_layer_ids": \[[^\]]*\]"#, "\"target_layer_ids\": [1, 2]",
                                            model: Self.widenedInt4, Self.context()), tokens = try Self.ids(100)
        func rows(_ sums: Bool) throws -> [Float] {
            m.moe!.sumsInReads = sums
            let batch = try m.makeBatch(maxRows: 128, maxContext: 128, maxWindow: 1)
            try batch.useBlockDraft()
            _ = try m.makeSession(maxContext: 128, maxWindow: 1, batch: batch).forward(tokens, logits: .last)
            return batch.blockDraft!.read.floats(count: tokens.count * 2 * 64)
        }
        let apart = try rows(false)
        #expect(try rows(true) == apart && apart.contains { $0 != 0 })
        #expect(m.ops.pipelineNames.contains { $0.hasPrefix("hc_norm_experts") })
    }
    /// Several chunks of one class, and of others, in a step.
    @Test(arguments: [widened, widenedInt4]) func batchedChunksKeepSoloBits(_ dir: URL) throws {
        let model = try Self.model(dir), lengths = [70, 65, 9, 40, 34, 1, 5, 90, 12, 33]
        let batch = try model.makeBatch(maxContext: 400)
        let shared = try lengths.indices.map { try model.makeSession(maxContext: 200, requestID: $0, batch: batch) }
        for step in 0..<2 {
            let tokens = try lengths.enumerated().map { i, n in try Self.ids(n, i + step) }
            let together = try batch.run(StepManifest(step: step, entries: lengths.indices.map {
                .init(requestID: $0, tokens: tokens[$0], startPosition: step * lengths[$0], logits: .all)
            }), sessions: shared)
            for i in lengths.indices {
                let solo = try model.makeSession(maxContext: 200)
                if step == 1 { _ = try solo.forward(Self.ids(lengths[i], i), logits: .all) }
                #expect(try together[i] == solo.forward(tokens[i], logits: .all), "\(lengths[i]) tokens, step \(step)")
            }
        }
    }

    /// The model's own head reads the streams after a chunk: they are there in float32.
    @Test func headReadsTheStreams() throws {
        let model = try Self.model(), sixteen = try Self.model { $0.numerics.hyperBits = 16 }
        // Of a row's length, over several prompts: one alone may be a near-tied expert away.
        let off = try (0..<8).flatMap { prompt -> [Float] in
            let tokens = try Self.ids(120, prompt)
            func rows(_ m: MetalChicken.Model) throws -> [Float] {
                let s = try m.makeSession(maxContext: 200)
                _ = try s.forward(tokens, logits: .all)
                return s.batch.hybrid!.streams.floats(count: tokens.count * 3 * 64)
            }
            let got = try rows(model), want = try rows(sixteen)
            return (0..<tokens.count).map { r in
                let i = r * 192..<(r + 1) * 192
                return (zip(got[i], want[i]).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) } / want[i].reduce(0) { $0 + $1 * $1 }).squareRoot()
            }
        }.sorted()
        #expect(off[off.count / 2] < 0.03 && off.last! < 0.7 && off[0] > 0, "median \(off[off.count / 2]), largest \(off.last!)")
    }

    /// A draft model that reads the streams between two layers and after the last one gets them with the last
    /// block's output, once.
    @Test func draftReadsTheStreams() throws {
        let last = try Self.model().layers.count - 1, tokens = try Self.ids(60), h = 64
        func model(_ dir: URL, _ change: @escaping (inout KernelTuning) -> Void = { _ in }) throws -> MetalChicken.Model {
            try BlockDraftTests.changed("qwen4-mean", #""target_layer_ids": \[[^\]]*\]"#, "\"target_layer_ids\": [1, \(last)]",
                                        model: dir, Self.context(change))
        }
        let m = try model(Self.widened), spec = m.blockDraft!.spec, n = m.arch.residual.streams
        #expect(m.narrowsHyper && spec.reads == [.init(source: .residual, layer: 2), .init(source: .residual, layer: last + 1)])
        let batch = try m.makeBatch(maxRows: 64, maxContext: 128, maxWindow: 1)
        try batch.useBlockDraft()
        let logits = try m.makeSession(maxContext: 128, maxWindow: 1, batch: batch).forward(tokens, logits: .all)
        let got = batch.blockDraft!.read.floats(count: tokens.count * 2 * h), streams = batch.hybrid!.streams.floats(count: tokens.count * n * h)
        // After the last layer: what the head reads, and that is what it reads without a draft model.
        for r in 0..<tokens.count {
            for i in 0..<h {
                let mean = (0..<n).reduce(Float(0)) { $0 + streams[(r * n + $1) * h + i] } / Float(n)
                #expect(abs(got[(2 * r + 1) * h + i] - mean) <= 1e-5 * max(1, abs(mean)))
            }
        }
        #expect(try logits == Self.model().makeSession(maxContext: 128, maxWindow: 1, speculative: false).forward(tokens, logits: .all))
        // Between two layers: close to the same model in 16 bits.
        let want = try BlockDraftTests.rows(model(Self.rounded) { $0.numerics.hyperBits = 16 }, tokens, .all).rows
        let off = (0..<tokens.count).map { r -> Float in     // of a row's length
            let i = 2 * r * h..<(2 * r + 1) * h
            return (zip(got[i], want[i]).reduce(0) { $0 + ($1.0 - $1.1) * ($1.0 - $1.1) } / want[i].reduce(0) { $0 + $1 * $1 }).squareRoot()
        }
        #expect(off.sorted()[tokens.count / 2] < 0.03, "\(off.sorted()[tokens.count / 2])")
    }
}
