import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Large int4 linears in 8 bits too (`numerics.linearCodesMB`): the weights made at load, and
/// core/linear_codes against plain loops over them.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU"))
struct LinearCodesTests {
    static func context(_ change: (inout KernelTuning) -> Void = { _ in }) throws -> MetalContext {
        var t = KernelTuning.m5Max
        change(&t)
        return try MetalContext(tuning: t)
    }
    /// Int4 weights as published models have them: normal values, each group's largest at -8 or 7.
    static func weights(_ ctx: MetalContext, out: Int, inDim: Int, seed: UInt64) throws -> GPUTensor {
        var rng = SplitMix(seed: seed), words = [UInt32](repeating: 0, count: out * inDim / 8), scales: [UInt16] = []
        for g in 0..<out * inDim / 32 {
            let v = (0..<32).map { _ in Float(rng.normal()) }, s = v.map(abs).max()! / 7.5
            for (i, x) in v.enumerated() { words[(g * 32 + i) / 8] |= UInt32(max(-8, min(7, (x / s).rounded())) + 8) << UInt32(4 * (i % 8)) }
            scales.append(UInt16((s * 0.02 * (g % 5 == 0 ? -1 : 1)).bitPattern >> 16))
        }
        let wb = ctx.device.makeBuffer(bytes: words, length: words.count * 4, options: .storageModeShared)!
        let sb = ctx.device.makeBuffer(bytes: scales, length: scales.count * 2, options: .storageModeShared)!
        return GPUTensor(name: "w", dtype: .i32, shape: [out, inDim], slice: BufferSlice(wb), int4: .init(scales: BufferSlice(sb), groupSize: 32))
    }
    static func narrow(_ ctx: MetalContext, _ w: GPUTensor) throws -> LinearCodes {
        let m = ModelWeights(store: try WeightStore(directory: TestPaths.syntheticModel), device: ctx.device)
        try m.narrow([w], limit: .max)
        return try #require(w.int4?.codes)
    }
    /// Each value within half a step of its group's scale, which is the best of all it could have been; views, zeros.
    @Test func weightsKeepTheirValues() throws {
        let ctx = try Self.context(), all = try Self.weights(ctx, out: 580, inDim: 256, seed: 3)
        let s = (all.int4!.scales.buffer.contents()).assumingMemoryBound(to: UInt16.self)
        for g in [8 * 5 + 2, 8 * 5 + 3, 8 * 9 + 2] { s[g] = 0 }                        // a whole group without values, half of one
        s[8 * 11 + 4] = UInt16(Float(3).bitPattern >> 16)                              // one half dwarfs the other
        let w = all.rows(4..<548).columns(64..<192), c = try Self.narrow(ctx, w)
        let want = Int8ActivationTests.values(w).map(Float.init), got = c.values(outputs: 544, inputs: 128)
        let scales = (c.scales.buffer.contents() + c.scales.offset).assumingMemoryBound(to: UInt16.self)
        var fitted = 0.0, largest = 0.0
        for o in 0..<544 { for g in 0..<2 {
            let at = o * 128 + g * 64, v = Array(want[at..<at + 64]), m = v.map(abs).max()!
            let d = Float(bitPattern: UInt32(scales[o / 32 * 64 + g * 32 + o % 16 / 4 * 8 + o % 32 / 16 * 4 + o % 4]) << 16)
            func error(_ d: Float) -> Double { v.reduce(0) { $0 + pow(Double($1 - ($1 / d).rounded(.toNearestOrEven) * d), 2) } }
            guard m > 0 else { #expect(d == 0 && got[at..<at + 64].allSatisfy { $0 == 0 }); continue }
            #expect(d >= m / 127 && zip(v, got[at...]).allSatisfy { abs($0 - $1) <= d * 0.5001 }, "\(o) \(g)")
            let first = ((m / 127).bitPattern + 0xFFFF) >> 16
            let tried = (0..<UInt32(LinearCodes.candidates)).map { error(Float(bitPattern: (first + $0) << 16)) }
            #expect(error(d) <= tried.min()! * 1.001 + 1e-12, "\(o) \(g)")
            (fitted, largest) = (fitted + error(d), largest + tried[0])
        } }
        #expect(fitted < largest / 2)                                                   // what the fit is for
    }

    @Test func refusesWhatDoesNotFit() throws {
        let ctx = try Self.context(), w = try Self.weights(ctx, out: 1024, inDim: 256, seed: 1)
        #expect(LinearCodes.fits(w) && LinearCodes.fits(w.rows(0..<512)) && LinearCodes.fits(w.columns(32..<96)))
        #expect(!LinearCodes.fits(w.rows(0..<480)) && !LinearCodes.fits(w.rows(0..<528)) && !LinearCodes.fits(w.columns(0..<96)))
        #expect(try !LinearCodes.fits(MatmulLinearTests.weights(ctx, out: 512, inDim: 64, dtype: .bf16, seed: 1)))
        #expect(try !LinearCodes.fits(Int4LinearTests.weights(ctx, out: 512, inDim: 64, group: 64, seed: 1).int4))
        let m = ModelWeights(store: try WeightStore(directory: TestPaths.syntheticModel), device: ctx.device)
        // All or none: which kernels run depends on the model alone. A view has none of its own.
        let v = try Self.weights(ctx, out: 512, inDim: 64, seed: 2), need = 1024 * 264 + 512 * 66
        try m.narrow([w, v], limit: need)
        #expect(m.narrowed == nil && w.int4!.codes == nil && v.int4!.codes == nil)
        try m.narrow([w, v], limit: need + 1 << 14)
        #expect(m.narrowed != nil && w.int4!.codes != nil && v.int4!.codes != nil && w.rows(0..<512).int4!.codes == nil)
        // A scale that is not finite: this one stays in 4 bits.
        let bad = try Self.weights(ctx, out: 512, inDim: 64, seed: 2)
        bad.int4!.scales.buffer.contents().assumingMemoryBound(to: UInt16.self)[700] = 0x7F80
        try m.narrow([bad], limit: .max)
        #expect(bad.int4!.codes == nil)
    }

    struct Shape: Sendable { let out, inDim, rows: Int; var gap = 0, kernel = "linear_codes" }
    static let shapes: [Shape] = [
        .init(out: 512, inDim: 64, rows: 64), .init(out: 2048, inDim: 4096, rows: 100), .init(out: 4096, inDim: 2048, rows: 512),
        .init(out: 544, inDim: 192, rows: 65, gap: 64), .init(out: 8192, inDim: 2048, rows: 71),
        .init(out: 672, inDim: 320, rows: 7, kernel: "linear_codes_short"),
    ]
    /// The kernel against sums over the codes of rows and weights.
    @Test(arguments: shapes)
    func productMatches(_ s: Shape) throws {
        let ctx = try Self.context(), w = try Self.weights(ctx, out: s.out, inDim: s.inDim, seed: 5)
        let m = try Self.narrow(ctx, w).values(outputs: s.out, inputs: s.inDim)
        let x = BatchedExpertTests.input(s.rows, s.inDim, seed: 6)
        // Fewer rows than a tile: as part of a step whose sequences are longer.
        let o = TensorLinearTests.ops(ctx, .tensor).view(linears: .init(matrix: true, tensorRows: 64))
        let got = try TensorLinearTests.run(o, w, x, rows: s.rows, gap: s.gap)
        #expect(o.pipelineNames == ["linear_split_rows", "int8_rows", s.kernel])
        let a = try Int8ActivationTests.coded(o, x, width: s.inDim)
        for r in Set([0, 1, 6, 31, 32, 63, s.rows - 1]).filter({ $0 < s.rows }) { for y in stride(from: r % 3, to: s.out, by: 7) {
            var sum = 0.0, size = 0.0
            for k in 0..<s.inDim { let v = a[r * s.inDim + k] * Double(m[y * s.inDim + k]); sum += v; size += abs(v) }
            #expect(abs(Double(got[r * s.out + y]) - sum) <= 1e-6 * size + 1e-12, "row \(r) output \(y)")
        } }
    }

    /// A row's bits do not depend on what shares its launch, or where in it the row is.
    @Test func rowsKeepTheirBits() throws {
        let ctx = try Self.context(), w = try Self.weights(ctx, out: 1056, inDim: 256, seed: 8), rows = 107
        _ = try Self.narrow(ctx, w)
        let x = BatchedExpertTests.input(rows, 256, seed: 9), o = TensorLinearTests.ops(ctx, .tensor).view(linears: .init(matrix: true, tensorRows: 64))
        let all = try TensorLinearTests.run(o, w, x, rows: rows)
        for r in [0..<1, 5..<36, 40..<107, 31..<63, 106..<107] {
            let some = try TensorLinearTests.run(o, w, Array(x[(r.lowerBound * 256)..<(r.upperBound * 256)]), rows: r.count)
            #expect(some.map(\.bitPattern) == all[(r.lowerBound * 1056)..<(r.upperBound * 1056)].map(\.bitPattern), "\(r)")
        }
    }

    // MARK: - Models

    /// A random model whose linears are wide enough, in int4.
    static func model() throws -> URL {
        let made = try Int8AttentionTests.plainModel("qwen3", hidden: 512, inter: 768), dst = try tempDir()
        defer { try? FileManager.default.removeItem(at: made.dir) }
        try Converter(config: Data(contentsOf: made.dir.appendingPathComponent("config.json")), options: .init(linears: true))
            .convertAll(source: made.dir, into: dst, info: .init(source: "test/model", revision: nil), chatTemplate: nil)
        return dst
    }

    /// Which linears of a model have them, with which settings; locked and unlocked with its files.
    @Test func modelsMakeThem() throws {
        let dir = try Self.model()
        defer { try? FileManager.default.removeItem(at: dir) }
        func codes(_ change: (inout KernelTuning) -> Void) throws -> (model: Model, made: [Bool]) {
            let m = try Model(directory: dir, context: Self.context(change))
            return (m, m.layers.flatMap { l -> [Bool] in
                guard case .attention(let a) = l.mixers[0].mixer, case .dense(let f)? = l.ffn else { return [] }
                return [a.q, a.k, a.v, a.o, f.gate!, f.up, f.down].map { $0.int4!.codes != nil }
            })
        }
        let (m, made) = try codes { _ in }
        #expect(made == Array(repeating: [true, false, false, true, true, true, true], count: 3).flatMap { $0 })   // k and v: 128 outputs
        let bytes = 3 * (2 * 1024 * 512 + 3 * 768 * 512) / 64 * 66
        let region = try #require(m.weights.narrowed)
        #expect((bytes..<bytes + 32768).contains(region.length))
        let off: [(inout KernelTuning) -> Void] = [{ $0.numerics.linearCodesMB = 0 }, { $0.numerics.linearCodesMB = 6 }, { $0.numerics.tensorHalves = 2 },
                                                   { $0.numerics.activationBits = 16 }, { $0.numerics.linearKernels = .fast }]
        for (i, c) in off.enumerated() {
            let (m, made) = try codes(c)
            #expect(made.allSatisfy { !$0 } && m.weights.narrowed == nil, "\(i)")
        }
        #expect(try codes { $0.numerics.linearCodesMB = 7 }.made == made)
        // Locking: once, counted, refused where memory is short.
        let files = m.weights.store.files.filter(ModelWeights.staysInMemory).reduce(0) { $0 + $1.mappedByteCount }
        #expect(m.weights.lockGPUFiles() == .init(locked: files + region.length) && m.weights.lockGPUFiles().locked == files + region.length)
        #expect(m.weights.lockedBytes == files + region.length)
        m.weights.unlockGPUFiles()
        #expect(m.weights.lockedBytes == 0)
        func room(_ bytes: Int) -> SystemMemory {
            var m = SystemMemory(physicalBytes: 100_000_000_000, wiredBytes: { 93_750_000_000 - bytes })
            m.ignoreBelow = 0                                                           // these are small
            return m
        }
        try #require(region.length > files)
        m.weights.memory = room((files + region.length) / 2)
        let r = m.weights.lockGPUFiles()
        #expect(r.locked == files && r.refused == region.length && r.shortage != nil && m.weights.lockedBytes == files)
        m.weights.unlockGPUFiles()
        // A model is refused if they do not fit beside its files.
        let need = files + ModelCatalog.sessionReserve
        #expect(throws: Never.self) { try Model(directory: dir, context: Self.context(), memory: room(need + region.length)) }
        #expect(throws: (any Error).self) { try Model(directory: dir, context: Self.context(), memory: room(need + region.length / 2)) }
    }

    /// Layers that read one matrix share its codes.
    @Test func sharedMatricesHaveOne() throws {
        let ctx = try Self.context(), a = try Self.weights(ctx, out: 512, inDim: 64, seed: 2), b = try Self.weights(ctx, out: 512, inDim: 64, seed: 3)
        func again(_ w: GPUTensor) -> GPUTensor {
            GPUTensor(name: "again", dtype: .i32, shape: w.shape, slice: w.slice, int4: .init(scales: w.int4!.scales, groupSize: 32))
        }
        let m = ModelWeights(store: try WeightStore(directory: TestPaths.syntheticModel), device: ctx.device), all = [a, b, again(a), again(b)]
        try m.narrow(all, limit: 5 * 16384)
        let at = try all.map { try #require($0.int4!.codes).codes.offset }
        #expect(at[0] == at[2] && at[1] == at[3] && at[0] != at[1])
    }

    /// Prompt chunks are hardly further from full accuracy than through the 4-bit weights (rounded activations are
    /// most of it); generation steps, which read those, keep their bits.
    @Test func chunksReadTheCodes() throws {
        let dir = try Self.model()
        defer { try? FileManager.default.removeItem(at: dir) }
        // (Over several prompts: one token's error says little.)
        let prompts = (0..<16).map { n in (0..<130).map { ($0 * 17 + n * 11 + $0 / 7 * n) % 190 + 2 } }, t = prompts[0]
        func chunks(_ m: Model) throws -> [Float] { try prompts.flatMap { try m.makeSession(maxContext: 192).forward($0) } }
        func logits(_ mb: Int) throws -> (chunk: [Float], steps: [Float], names: Set<String>) {
            let model = try Model(directory: dir, context: Self.context { $0.numerics.linearCodesMB = mb })
            let chunk = try chunks(model), s = try model.makeSession(maxContext: 192)
            var steps: [Float] = []
            for i in 0..<20 { steps = try s.forward([t[i]]) }
            return (chunk, steps, Set(model.ops.pipelineNames))
        }
        let with = try logits(2048), without = try logits(0)
        #expect(with.names.contains("linear_codes") && !without.names.contains("linear_codes") && with.steps == without.steps)
        let exact = try chunks(Model(directory: dir, context: .accurate()))
        func error(_ v: [Float]) -> Double { (zip(v, exact).reduce(0.0) { $0 + pow(Double($1.0 - $1.1), 2) } / exact.reduce(0.0) { $0 + Double($1 * $1) }).squareRoot() }
        #expect(error(with.chunk) < 1.1 * error(without.chunk) && error(with.chunk) < 0.05 && with.chunk != without.chunk,
                "\(error(with.chunk)) \(error(without.chunk))")
    }
}
