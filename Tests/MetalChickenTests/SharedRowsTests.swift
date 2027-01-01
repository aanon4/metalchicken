import Foundation
import Metal
import Testing
@testable import MetalChicken

/// A prompt chunk's 16-bit rows, written once by the step before the products
/// that read them (`Ops.InputRows`, attention/prep_tensor, `hc_up_mix_tensor`).
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU")) struct SharedRowsTests {
    static func randoms(_ n: Int, _ seed: UInt64, _ scale: Float = 1) -> [Float] {
        var rng = SplitMix(seed: seed)
        return (0..<n).map { _ in Float(rng.normal()) * scale }
    }
    /// Split rows as values: hi (+ lo), over the row's power of two; and what is wrong with them.
    static func read(_ s: Ops.SplitRows, rows: Int, width: Int, halves: Int) -> (values: [Float], scales: [Float], faults: [String]) {
        let h = (s.halves.buffer.contents() + s.halves.offset).assumingMemoryBound(to: Float16.self)
        let scale = (s.scale.buffer.contents() + s.scale.offset).assumingMemoryBound(to: Float.self)
        let sums = (s.sums.buffer.contents() + s.sums.offset).assumingMemoryBound(to: Float.self)
        var values: [Float] = [], faults: [String] = []
        for r in 0..<rows {
            let row = h + r * width * halves
            let v = (0..<width).map { Float(row[$0]) + (halves == 2 ? Float(row[width + $0]) : 0) }
            if !v.allSatisfy(\.isFinite) || v.contains(where: { abs($0) >= 32768 }) { faults.append("row \(r) too large") }
            for g in 0..<width / 32 {
                let t = v[g * 32..<(g + 1) * 32].reduce(0, +), size = v[g * 32..<(g + 1) * 32].map(abs).reduce(0, +)
                if !(abs(t - sums[r * (width / 32) + g]) <= 1e-5 * size) { faults.append("sum \(r), \(g)") }
            }
            values += v.map { $0 / scale[r] }
        }
        return (values, (0..<rows).map { scale[$0] }, faults)
    }
    /// x as one half (or two) under `scale` holds it.
    static func rounded(_ x: Float, _ scale: Float, _ halves: Int) -> Float {
        let hi = Float(Float16(x * scale))
        return (halves == 1 ? hi : hi + Float(Float16(x * scale - hi))) / scale
    }

    /// The hyper-connection read's rows are its float32 result, rounded; with
    /// `float` false that result is not written. Only its own rows are.
    @Test(arguments: TensorHyperTests.shapes, [2, 1])
    func hyperReads(_ s: TensorHyperTests.Shape, halves: Int) throws {
        let ctx = try MetalContext.accurate(tensorHalves: halves), w = try TensorHyperTests.weights(ctx, s), o = TensorLinearTests.ops(ctx, .tensor)
        o.hyperKernels = .tensor
        #expect(o.writesSplit(w, rows: s.rows, hidden: s.hidden, streams: s.streams))
        let x = Self.randoms(s.rows * s.streams * s.hidden, 5), at = 3
        func run(float: Bool) throws -> (mixed: [Float], rows: Ops.SplitRows) {
            let all = try Ops.SplitRows(ctx, rows: s.rows + at + 33, inDim: s.hidden)
            memset(all.halves.buffer.contents(), 0xff, all.halves.buffer.length)
            let mixed = try ctx.floatBuffer([Float](repeating: -7, count: s.rows * s.hidden)), xb = try ctx.floatBuffer(x)
            let scratch = try HyperScratch(context: ctx, maxTokens: s.rows, hidden: s.hidden, streams: s.streams, rank: s.rank)
            try ctx.run { enc in
                try o.hyperRead(enc, w: w, streams: BufferSlice(xb), mixed: BufferSlice(mixed), tokens: s.rows, hidden: s.hidden,
                                count: s.streams, norm: NormSpec(eps: 1e-6, weightOffset: 1), scratch: scratch,
                                split: HyperSplit(rows: all.from(at), float: float))
            }
            for r in [at - 1, at + s.rows] {
                let row = all.from(r), h = (row.halves.buffer.contents() + row.halves.offset).assumingMemoryBound(to: Float16.self)
                #expect((0..<s.hidden * halves).allSatisfy { h[$0].isNaN }, "wrote row \(r - at)")
                #expect((row.scale.buffer.contents() + row.scale.offset).load(as: Float.self).isNaN)
                #expect((row.sums.buffer.contents() + row.sums.offset).load(as: Float.self).isNaN)
            }
            return (mixed.floats(count: s.rows * s.hidden), all.from(at))
        }
        let both = try run(float: true), got = Self.read(both.rows, rows: s.rows, width: s.hidden, halves: halves)
        #expect(got.faults.isEmpty, "\(got.faults.prefix(3))")
        #expect(got.values == zip(both.mixed, 0...).map { Self.rounded($0, got.scales[$1 / s.hidden], halves) })
        #expect(both.mixed.contains { abs($0) > 0.1 })
        let only = try run(float: false)
        #expect(only.mixed.allSatisfy { $0 == -7 })
        #expect(Self.read(only.rows, rows: s.rows, width: s.hidden, halves: halves).values == got.values)
    }

    /// The bound: the largest value a normed row can have, under the largest weight.
    @Test func boundHolds() throws {
        for (weight, dim) in [(Float(1), 2048), (3.7, 256), (0.01, 64), (900, 4096)] {
            let s = Ops.boundScale(weight: weight, dim: dim), most = weight * Float(dim).squareRoot() * s
            #expect(most >= 16384 * 0.99 && most < 32768, "\(weight) \(dim): \(most)")
        }
        #expect(Ops.boundScale(weight: 0, dim: 64) == 1 && Ops.boundScale(weight: .infinity, dim: 64) == 1)
        let ctx = try MetalContext(), values: [Float] = [0.5, -3, 1, 0]
        for d in [DType.bf16, .f32] {
            #expect(FusedKernelTests.weight(ctx, values, dtype: d, shape: [4]).largestMagnitude() == 3)
            #expect(FusedKernelTests.weight(ctx, values + [.nan], dtype: d, shape: [5]).largestMagnitude() == nil)
        }
    }

    // MARK: - Attention

    struct Block: Sendable, CustomTestStringConvertible {
        var heads = 4, kvHeads = 2, headDim = 256, ropeDim = 64, hidden = 256, indexed = false
        var gate = true, own = false, dtype = DType.bf16, yarn = false
        var testDescription: String { "\(heads)/\(kvHeads) x \(headDim) rope \(ropeDim)\(indexed ? " indexed" : "")\(gate ? own ? " own gate" : " gate" : "") \(dtype.rawValue)" }
        var spec: AttentionSpec {
            let rope = RopeSpec(theta: 10000, dim: ropeDim, interleaved: false,
                                kind: yarn ? .yarn(YarnSpec(factor: 32, originalMaxPositionEmbeddings: 4096, betaFast: 32, betaSlow: 1, mscale: 1, mscaleAllDim: 0, attentionFactor: 1.35, truncate: true)) : .standard)
            var a = AttentionSpec(numHeads: heads, numKVHeads: kvHeads, headDim: headDim, softmaxScale: 1 / Float(headDim).squareRoot(),
                                  outputGate: gate, qkNorm: true, rope: rope,
                                  indexer: indexed ? IndexerSpec(numHeads: 2, numKVHeads: 1, headDim: 128, compressRatio: 4, budget: 16) : nil)
            a.gateProjection = own
            return a
        }
    }
    static let blocks = [Block(indexed: true), Block(heads: 8, kvHeads: 8, headDim: 64, ropeDim: 64, own: true), Block(heads: 6, kvHeads: 2, headDim: 128, gate: false, dtype: .f32, yarn: true),
                         Block(heads: 18, kvHeads: 2, headDim: 128, ropeDim: 128)]   // the gate's two values of four per lane

    static func weights(_ ctx: MetalContext, _ b: Block) -> AttentionWeights {
        let a = b.spec, hd = b.headDim
        var seed: UInt64 = 20
        func wt(_ shape: [Int], _ s: Float, _ d: DType = .bf16) -> GPUTensor {
            seed += 1
            return FusedKernelTests.weight(ctx, randoms(shape.reduce(1, *), seed, s), dtype: d, shape: shape)
        }
        func linear(_ out: Int, _ inDim: Int) -> GPUTensor { wt([out, inDim], 1 / Float(inDim).squareRoot()) }
        return AttentionWeights(spec: a, q: linear(b.heads * hd * (a.gateInQ ? 2 : 1), b.hidden), k: linear(b.kvHeads * hd, b.hidden),
                                v: linear(b.kvHeads * hd, b.hidden), o: linear(b.hidden, b.heads * hd), qNorm: wt([hd], 0.3, b.dtype),
                                kNorm: wt([hd], 0.3, b.dtype), gate: a.gateProjection ? linear(b.heads * hd, b.hidden) : nil,
                                index: a.indexer.map { ix in (linear(ix.numHeads * ix.headDim, b.hidden), linear(ix.headDim, b.hidden),
                                                              wt([ix.headDim], 0.3), wt([ix.headDim], 0.3)) })
    }

    /// q in float32 and as split rows, and k, against `norm_rows` and `rope`.
    @Test(arguments: blocks) func headsMatch(_ b: Block) throws {
        let ctx = try MetalContext.accurate(tensorHalves: 1), o = TensorLinearTests.ops(ctx, .tensor), w = Self.weights(ctx, b), a = b.spec
        let rows = 37, hd = b.headDim, stride = a.gateInQ ? 2 * hd : hd, norm = NormSpec(eps: 1e-6, weightOffset: 1), factor = Float(a.rope!.attentionFactor)
        #expect((factor > 1.2) == b.yarn)
        let s = try AttentionScratch(context: ctx, spec: a, maxTokens: rows, maxPositions: 64)
        let q = try ctx.floatBuffer(Self.randoms(rows * b.heads * stride, 1, 3)), k = try ctx.floatBuffer(Self.randoms(rows * b.kvHeads * hd, 2, 3))
        let pos = try ctx.int32Buffer((0..<rows).map { Int32(1000 + 7 * $0) }), inv = try ctx.floatBuffer((0..<b.ropeDim / 2).map { pow(10000, -Float(2 * $0) / Float(b.ropeDim)) })
        let kOut = try ctx.floatBuffer(count: rows * b.kvHeads * hd), wantQ = try ctx.floatBuffer(count: rows * b.heads * hd), wantK = try ctx.floatBuffer(count: rows * b.kvHeads * hd)
        func prep(_ k: MTLBuffer, _ kOut: MTLBuffer, floats: Bool) throws {
            memset(s.q.contents(), 0xff, s.q.length)
            try ctx.run { enc in
                try o.attendPrep(enc, w: w, q: BufferSlice(q), k: BufferSlice(k), kOut: BufferSlice(kOut), rows: rows, norm: norm,
                                 positions: BufferSlice(pos), invFreq: inv, ropeDim: b.ropeDim, floats: floats, scratch: s)
            }
        }
        try prep(k, kOut, floats: true)
        try ctx.run { enc in
            try o.headNormRope(enc, q: BufferSlice(q), qOut: BufferSlice(wantQ), qInStride: stride, qHeads: b.heads, k: BufferSlice(k),
                               kOut: BufferSlice(wantK), kHeads: b.kvHeads, qNorm: w.qNorm, kNorm: w.kNorm, rows: rows, headDim: hd,
                               eps: norm.eps, offset: 1, positions: BufferSlice(pos), invFreq: inv, ropeDim: b.ropeDim, attnFactor: factor,
                               interleaved: false, longFrom: nil)
        }
        let floats = s.q.floats(count: rows * b.heads * hd), keys = kOut.floats(count: rows * b.kvHeads * hd)
        let cq = Comparison(floats, wantQ.floats(count: floats.count), atol: 3e-6, rtol: 1e-6), ck = Comparison(keys, wantK.floats(count: keys.count), atol: 3e-6, rtol: 1e-6)
        #expect(cq.passed && ck.passed, "q \(cq), k \(ck)")
        let split = Self.read(s.qSplit!, rows: rows * b.heads, width: hd, halves: 1)   // (no sums)
        #expect(!split.faults.contains { $0.hasPrefix("row") })
        #expect(split.values == zip(floats, 0...).map { Self.rounded($0, split.scales[$1 / hd], 1) })
        // k over its source; q as split rows only.
        try prep(k, k, floats: false)
        #expect(k.floats(count: keys.count) == keys && s.q.floats(count: floats.count).allSatisfy(\.isNaN))
        #expect(Self.read(s.qSplit!, rows: rows * b.heads, width: hd, halves: 1).values == split.values)
    }

    /// The largest value there can be, all of a head in one element, stays a number.
    @Test func largestQuery() throws {
        let b = Block(gate: false), ctx = try MetalContext.accurate(tensorHalves: 1), o = TensorLinearTests.ops(ctx, .tensor), hd = b.headDim
        var w = Self.weights(ctx, b)
        let ones = FusedKernelTests.weight(ctx, [Float](repeating: 5, count: hd), dtype: .bf16, shape: [hd])
        w = AttentionWeights(spec: b.spec, q: w.q, k: w.k, v: w.v, o: w.o, qNorm: ones, kNorm: ones)
        var q = [Float](repeating: 0, count: b.heads * hd)
        for h in 0..<b.heads { q[h * hd + 3] = 1e4; q[h * hd + 3 + b.ropeDim / 2] = h % 2 == 0 ? 1e4 : 0 }
        let s = try AttentionScratch(context: ctx, spec: b.spec, maxTokens: 32, maxPositions: 64), qb = try ctx.floatBuffer(q), k = try ctx.floatBuffer(count: b.kvHeads * hd)
        let pos = try ctx.int32Buffer([1]), inv = try ctx.floatBuffer([Float](repeating: -.pi / 4, count: b.ropeDim / 2))
        try ctx.run { enc in
            try o.attendPrep(enc, w: w, q: BufferSlice(qb), k: BufferSlice(k), kOut: BufferSlice(k), rows: 1, norm: NormSpec(eps: 1e-6, weightOffset: 1),
                             positions: BufferSlice(pos), invFreq: inv, ropeDim: b.ropeDim, floats: true, scratch: s)
        }
        let got = Self.read(s.qSplit!, rows: b.heads, width: hd, halves: 1)
        #expect(!got.faults.contains { $0.hasPrefix("row") } && got.values.map(abs).max()! > 90, "\(got.values.map(abs).max()!)")
    }

    /// The gated output's projection has the separate steps' bits.
    @Test(arguments: blocks.filter(\.gate), [2, 1]) func gatesKeepTheBits(_ b: Block, halves: Int) throws {
        let ctx = try MetalContext.accurate(tensorHalves: halves), o = TensorLinearTests.ops(ctx, .tensor), w = Self.weights(ctx, b)
        let rows = 41, width = b.heads * b.headDim, stride = b.spec.gateInQ ? 2 * b.headDim : b.headDim, units = rows * b.heads
        let x = Self.randoms(rows * width, 3).enumerated().map { $1 * [1, 1e-3, 200][$0 / width % 3] }, g = try ctx.floatBuffer(Self.randoms(units * stride, 4, 2))
        func run(_ step: (MTLComputeCommandEncoder, BufferSlice, BufferSlice) throws -> Void) throws -> [Float] {
            let xb = try ctx.floatBuffer(x), out = try ctx.floatBuffer(count: rows * b.hidden)
            try ctx.run { try step($0, BufferSlice(xb), BufferSlice(out)) }
            return out.floats(count: rows * b.hidden)
        }
        let one = try run { enc, x, out in
            let ran = try o.gateAndProject(enc, w: w, x: x, gate: BufferSlice(g), gateStride: stride, out: out, rows: rows)
            #expect(ran)
        }
        let two = try run {
            try o.mulSigmoid($0, x: $1, gate: BufferSlice(g), rows: units, cols: b.headDim, xStride: b.headDim, gateStride: stride)
            try o.linear($0, x: $1, weight: w.o, out: $2, rows: rows)
        }
        #expect(one == two && one.contains { abs($0) > 0.1 })
    }

    /// Whole blocks: close to those that prepare q and k apart, and each
    /// sequence's bits the same beside others, some of which attend elsewhere.
    @Test(arguments: blocks) func attentionBlocks(_ b: Block) throws {
        let ctx = try MetalContext.accurate(tensorHalves: 1), w = Self.weights(ctx, b), a = b.spec
        func run(_ tokens: [Int], ids: [Int]? = nil, apart: Bool = false, share: Bool = true) throws -> (out: [Float], names: Set<String>) {
            let o = TensorLinearTests.ops(ctx, .tensor), n = tokens.reduce(0, +)
            (o.attentionTensorFrom, o.matmulMinRows) = (32, 9)
            let s = try AttentionScratch(context: ctx, spec: a, maxTokens: n, maxPositions: 160)
            if apart { (s.qSplit, s.indexHalves) = (nil, nil) }
            var x: [Float] = [], seqs: [Ops.AttentionSequence] = [], row = 0
            for (i, t) in tokens.enumerated() {
                x += Self.randoms(t * b.hidden, UInt64(60 + (ids?[i] ?? i)))
                seqs.append(.init(row: row, tokens: t, start: 0, cache: try AttentionCache(context: ctx, spec: a, maxPositions: 160)))
                row += t
            }
            let xb = try ctx.floatBuffer(x), out = try ctx.floatBuffer(count: n * b.hidden), pos = try ctx.int32Buffer(tokens.flatMap { (0..<$0).map(Int32.init) })
            let inv = try ctx.floatBuffer((0..<b.ropeDim / 2).map { pow(10000, -Float(2 * $0) / Float(b.ropeDim)) })
            let input = share ? Ops.InputRows(split: try Ops.SplitRows(ctx, rows: n + 32, inDim: b.hidden), ready: false) : nil
            let v = o.view(linears: o.linearClass(rows: 32))     // one run
            try ctx.run { enc in
                try v.attention(enc, w: w, x: BufferSlice(xb), out: BufferSlice(out), tokens: n, sequences: seqs, positions: BufferSlice(pos),
                                invFreq: inv, ropeDim: b.ropeDim, norm: NormSpec(eps: 1e-6, weightOffset: 1), scratch: s, input: input)
            }
            return (out.floats(count: n * b.hidden), Set(o.pipelineNames))
        }
        let all = try run([40, 20, 70]), other = try run([40, 20, 70], apart: true)
        #expect(all.names.contains { $0.hasPrefix("qsa_prep") } && !other.names.contains { $0.hasPrefix("qsa_prep") })
        #expect(all.names.contains { $0.hasPrefix("qsa_attend") } && all.names.contains { $0.hasPrefix("qsa_gate_split") } == b.gate)
        let c = Comparison(all.out, other.out, atol: 3e-3, rtol: 1e-3)
        #expect(c.passed && all.out.contains { abs($0) > 0.1 }, "\(c)")
        #expect(try run([40, 20, 70], share: false).out == all.out)
        for (i, r) in [0..<40, 40..<60, 60..<130].enumerated() {
            #expect(try run([r.count], ids: [i]).out == Array(all.out[(r.lowerBound * b.hidden)..<(r.upperBound * b.hidden)]), "sequence \(i)")
        }
    }

    @Test(arguments: [DType.bf16, .f32], [2, 1]) func oneOutput(_ dtype: DType, halves: Int) throws {
        let ctx = try MetalContext.accurate(tensorHalves: halves), o = TensorLinearTests.ops(ctx, .tensor), rows = 21, n = 416
        let w = FusedKernelTests.weight(ctx, Self.randoms(n, 1, 0.1), dtype: dtype, shape: [1, n])
        let x = Self.randoms(rows * n, 2).enumerated().map { $1 * [1, 1e-3, 200][$0 / n % 3] }
        let s = try Ops.SplitRows(ctx, rows: rows, inDim: n), xb = try ctx.floatBuffer(x), got = try ctx.floatBuffer(count: rows)
        #expect(o.takesOneSplit(w))
        try ctx.run { enc in
            try o.encodeSplit(enc, x: BufferSlice(xb), into: s, rows: rows, width: n)
            try o.linearOne(enc, s, weight: w, out: BufferSlice(got), rows: rows)
        }
        let v = (w.buffer.contents(), dtype == .f32), y = got.floats(count: rows)
        for r in 0..<rows {
            let want = (0..<n).reduce(0.0) { t, i in
                let wi = v.1 ? v.0.load(fromByteOffset: i * 4, as: Float.self) : Float(bitPattern: UInt32(v.0.load(fromByteOffset: i * 2, as: UInt16.self)) << 16)
                return t + Double(wi) * Double(x[r * n + i])
            }
            #expect(abs(Double(y[r]) - want) <= (halves == 2 ? 3e-6 : 2e-3) * Double([1, 1e-3, 200][r % 3]), "row \(r): \(y[r]), \(want)")
        }
    }

    // MARK: - Whole models

    /// Blocks that share their input's rows give what they give when each
    /// linear splits them itself.
    @Test(arguments: ReferenceHarnessTests.endToEndModels) func modelsKeepTheirBits(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        try compare(LastLayerTests.load(m, tensor: true), m.name)
    }
    @Test(arguments: [2, 1]) func hyperConnectionsKeepTheirBits(halves: Int) throws {
        let model = try TensorHyperTests.model(halves)
        try compare(model, "widened")
        #expect(model.ops.pipelineNames.contains { $0.hasPrefix("hc_up_mix_tensor") })
    }
    private func compare(_ model: MetalChicken.Model, _ name: String) throws {
        func logits(shared: Bool) throws -> [Float] {
            let batch = try model.makeBatch(maxContext: 128)
            if !shared { batch.hybrid?.inputSplit = nil }
            let s = try model.makeSession(maxContext: 128, requestID: 0, batch: batch)
            var out: [Float] = []
            for (i, n) in [40, 33, 1, 20].enumerated() {
                let at = s.position, tokens = (0..<n).map { (at + $0) * 17 % 190 + 2 }
                out += try batch.run(StepManifest(step: i, entries: [.init(requestID: 0, tokens: tokens, startPosition: at, logits: .all)]), sessions: [s])[0]
            }
            return out
        }
        #expect(try logits(shared: true) == logits(shared: false), "\(name)")
    }
}
