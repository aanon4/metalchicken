import Foundation
import Metal
import Testing
@testable import MetalChicken

/// The n-gram injection of prompt chunks over streams in BF16 (hyper/ngram_int8), against the
/// general kernels (HybridBlockTests checks those) on the values its codes stand for.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU"))
struct NGramInt8Tests {
    struct Shape: Sendable, CustomStringConvertible {
        var hidden = 2048, streams = 4, embed = 2048, taps = 4, sequences = [70], write = true
        var rows: Int { sequences.reduce(0, +) }
        var width: Int { hidden * streams }
        var description: String { "\(hidden) x \(streams) from \(embed), \(taps) taps, rows \(sequences)\(write ? "" : ", no write")" }
    }
    static let shapes: [Shape] = [
        .init(),                                                                     // Qwen4
        .init(sequences: [64, 9, 40]),
        .init(hidden: 64, streams: 3, embed: 32, sequences: [13, 30]),               // less than a group of inputs, a stream ends inside a simdgroup
        .init(hidden: 256, streams: 2, embed: 96, taps: 3, sequences: [5, 4]),       // fewer rows than a tile, or than the state
        .init(hidden: 3072, streams: 4, embed: 64, taps: 2, sequences: [33]),        // 8 values of four per thread
        .init(hidden: 512, streams: 1, embed: 320, sequences: [37], write: false),
    ]
    static func spec(_ s: Shape) -> NGramSpec {
        NGramSpec(layer: 1, ngramSize: 3, headsPerNgram: 2, embedDim: s.embed, convKernel: s.taps, resetTokenID: 0, tableShards: 1)
    }
    static let norm = NormSpec(eps: 1e-6, weightOffset: 1)

    struct Inputs { var embedding, streams, y, logits: [Float]; var states: [[Float]] }
    static func inputs(_ s: Shape) -> Inputs {
        var g = SplitMix(seed: 77)
        func values(_ n: Int, _ scale: Float) -> [Float] { (0..<n).map { _ in Float(g.normal()) * scale } }
        let state = (s.taps - 1) * 3 * s.width
        return Inputs(embedding: values(s.rows * s.embed, 0.2), streams: values(s.rows * s.width, 3).map(bf16), y: values(s.rows * s.hidden, 0.7),
                      logits: values(s.rows * s.streams, 2), states: s.sequences.map { _ in values(state, 1) })
    }
    static func bf16(_ v: Float) -> Float { Float(Int8HyperTests.bf16(Double(v))) }

    static func weights(_ ctx: MetalContext, _ s: Shape) throws -> NGramWeights {
        var g = SplitMix(seed: 5)
        func tensor(_ shape: [Int], _ scale: Float) -> GPUTensor {
            FusedKernelTests.weight(ctx, (0..<shape.reduce(1, *)).map { _ in Float(g.normal()) * scale }, dtype: .bf16, shape: shape)
        }
        let u = 1 / Float(s.embed).squareRoot()
        var w = NGramWeights(keyProj: tensor([s.width, s.embed], u), valueProj: tensor([s.hidden, s.embed], 3 * u), normKey: tensor([s.width], 0.3),
                             normQuery: tensor([s.width], 0.3), normConv: tensor([s.width], 0.3), conv: tensor([s.width, 1, s.taps], 0.4))
        w.codes = try #require(try NGramCodes(w, spec: spec(s), hidden: s.hidden, streams: s.streams, context: ctx))
        return w
    }

    struct Result: Equatable { var streams: [Float]; var states: [[Float]] }
    /// The rows of `part`, whole sequences.
    static func run(_ ctx: MetalContext, _ w: NGramWeights, _ s: Shape, _ i: Inputs) throws -> Result {
        let o = Ops(context: ctx), scratch = try NGramScratch(context: ctx, spec: spec(s), maxTokens: s.rows, hidden: s.hidden, streams: s.streams)
        for b in [scratch.key, scratch.query, scratch.value, scratch.gated] { memset(b.contents(), 0xFF, b.length) }
        scratch.embedding.contents().copyMemory(from: i.embedding, byteCount: i.embedding.count * 4)
        let x = ctx.device.makeBuffer(bytes: i.streams.map { UInt16($0.bitPattern >> 16) }, length: i.streams.count * 2, options: .storageModeShared)!
        let y = try ctx.floatBuffer(i.y), logits = try ctx.floatBuffer(i.logits), before = try i.states.map { try ctx.floatBuffer($0) }
        let after = try i.states.map { try ctx.floatBuffer(count: $0.count) }
        var row = 0
        let sequences = s.sequences.indices.map { k in
            defer { row += s.sequences[k] }
            return Ops.NGramSequence(row: row, tokens: s.sequences[k], convIn: BufferSlice(before[k]), convOut: BufferSlice(after[k]))
        }
        try ctx.run { enc in
            try o.int8NGramInject(enc, w: w, spec: spec(s), streams: BufferSlice(x), rows: s.rows, hidden: s.hidden, count: s.streams, norm: norm,
                                  sequences: sequences, embeddingRow: 0, scratch: scratch, logits: BufferSlice(logits), write: s.write ? BufferSlice(y) : nil)
        }
        let p = x.contents().bindMemory(to: UInt16.self, capacity: i.streams.count)
        return Result(streams: (0..<i.streams.count).map { Float(bitPattern: UInt32(p[$0]) << 16) }, states: zip(after, i.states).map { $0.floats(count: $1.count) })
    }

    /// The general kernels on the values of the codes, the streams written and rounded as the gate kernel does.
    static func expected(_ ctx: MetalContext, _ w: NGramWeights, _ s: Shape, _ i: Inputs) throws -> Result {
        let c = try #require(w.codes), o = Ops(context: ctx)
        o.linearKernels = .reference
        func plain(_ k: LinearCodes, _ outputs: Int) -> GPUTensor {
            let v = k.values(outputs: outputs, inputs: c.inputs)
            return FusedKernelTests.weight(ctx, (0..<outputs * s.embed).map { v[$0 / s.embed * c.inputs + $0 % s.embed] }, dtype: .f32, shape: [outputs, s.embed])
        }
        let f = NGramWeights(keyProj: plain(c.key, s.width), valueProj: plain(c.value, s.hidden), normKey: w.normKey, normQuery: w.normQuery,
                             normConv: w.normConv, conv: w.conv)
        let scratch = try NGramScratch(context: ctx, spec: spec(s), maxTokens: s.rows, hidden: s.hidden, streams: s.streams)
        let padded = (0..<s.rows * c.inputs).map { $0 % c.inputs < s.embed ? Double(i.embedding[$0 / c.inputs * s.embed + $0 % c.inputs]) : 0 }
        let codes = Int8ActivationTests.rounded(padded, group: 64)
        let embedding = (0..<s.rows * s.embed).map { Float(codes[$0 / s.embed * c.inputs + $0 % s.embed]) }
        scratch.embedding.contents().copyMemory(from: embedding, byteCount: embedding.count * 4)
        var x = i.streams
        if s.write {
            for r in 0..<s.rows { for n in 0..<s.streams {
                let g = 2 / (1 + exp(-i.logits[r * s.streams + n] / Float(s.streams)))
                for j in 0..<s.hidden { x[(r * s.streams + n) * s.hidden + j] = bf16(x[(r * s.streams + n) * s.hidden + j] + g * i.y[r * s.hidden + j]) }
            } }
        }
        let b = try ctx.floatBuffer(x), before = try i.states.map { try ctx.floatBuffer($0) }, after = try i.states.map { try ctx.floatBuffer(count: $0.count) }
        var row = 0
        let sequences = s.sequences.indices.map { k in
            defer { row += s.sequences[k] }
            return Ops.NGramSequence(row: row, tokens: s.sequences[k], convIn: BufferSlice(before[k]), convOut: BufferSlice(after[k]))
        }
        try ctx.run { enc in
            try o.ngramInject(enc, w: f, spec: spec(s), streams: BufferSlice(b), tokens: s.rows, hidden: s.hidden, count: s.streams, norm: norm,
                              sequences: sequences, scratch: scratch)
        }
        return Result(streams: b.floats(count: x.count), states: zip(after, i.states).map { $0.floats(count: $1.count) })
    }

    @Test(arguments: shapes) func matchesTheGeneralKernels(_ s: Shape) throws {
        let ctx = try Int8HyperTests.context(), w = try Self.weights(ctx, s), i = Self.inputs(s)
        let got = try Self.run(ctx, w, s, i), want = try Self.expected(ctx, w, s, i)
        // Streams are rounded to BF16 at the end (half of 2^-7), the rest differs by what halves lose.
        let off = zip(got.streams, want.streams).map { abs($0 - $1) - abs($1) * 0x1p-8 }
        #expect(off.allSatisfy { $0 <= 2e-2 } && off.filter { $0 > 3e-3 }.count <= off.count / 1000, "\(off.max()!)")
        #expect(zip(got.streams, i.streams).contains { $0 != $1 })
        for (a, b) in zip(got.states, want.states) {
            let c = Comparison(a, b, atol: 1e-3, rtol: 2e-3)
            #expect(c.passed, "\(c)")
        }
    }

    /// A sequence's rows and state are the same alone, beside others and read in pieces.
    @Test func sequencesKeepTheirBits() throws {
        let s = Shape(hidden: 256, streams: 3, embed: 160, sequences: [40, 11, 70]), ctx = try Int8HyperTests.context()
        let w = try Self.weights(ctx, s), i = Self.inputs(s), all = try Self.run(ctx, w, s, i)
        func part(_ rows: Range<Int>, _ state: [Float]) throws -> Result {
            func cut(_ v: [Float], _ n: Int) -> [Float] { Array(v[rows.lowerBound * n..<rows.upperBound * n]) }
            var one = s
            one.sequences = [rows.count]
            return try Self.run(ctx, w, one, Inputs(embedding: cut(i.embedding, s.embed), streams: cut(i.streams, s.width), y: cut(i.y, s.hidden),
                                                    logits: cut(i.logits, s.streams), states: [state]))
        }
        var row = 0
        for (k, n) in s.sequences.enumerated() {
            let whole = try part(row..<row + n, i.states[k]), first = try part(row..<row + 5, i.states[k]), rest = try part(row + 5..<row + n, first.states[0])
            #expect(whole.streams == Array(all.streams[row * s.width..<(row + n) * s.width]) && whole.states[0] == all.states[k])
            #expect(first.streams + rest.streams == whole.streams && rest.states == whole.states)
            row += n
        }
    }

    @Test func weightsInEightBits() throws {
        let ctx = try Int8HyperTests.context(), s = Shape(hidden: 64, streams: 3, embed: 96, sequences: [9]), w = try Self.weights(ctx, s), c = try #require(w.codes)
        #expect(c.inputs == 128)
        for (k, t) in [(c.key, w.keyProj), (c.value, w.valueProj)] {
            let n = t.shape[0], v = k.values(outputs: n, inputs: 128), p = (t.buffer.contents() + t.offset).assumingMemoryBound(to: UInt16.self)
            for o in 0..<n { for g in 0..<2 {
                let own = (0..<64).map { at in g * 64 + at < 96 ? Float(bitPattern: UInt32(p[o * 96 + g * 64 + at]) << 16) : 0 }
                let largest = own.map(abs).max()!
                #expect((0..<64).allSatisfy { abs(v[o * 128 + g * 64 + $0] - own[$0]) <= largest / 127 * 0.51 }, "output \(o)")
            } }
        }
        let bad = try Self.weights(ctx, s)
        bad.keyProj.buffer.contents().storeBytes(of: 0x7FC0, toByteOffset: bad.keyProj.offset + 200, as: UInt16.self)
        #expect(try NGramCodes(bad, spec: Self.spec(s), hidden: 64, streams: 3, context: ctx) == nil)
    }

    /// In a model: chunks run these kernels, steps and other settings do not; the last block's experts added up by the gate
    /// kernel or before it give the same bits.
    @Test func inAModel() throws {
        let tokens = try Int8HyperTests.ids(90)
        let model = try Int8HyperTests.model(Int8HyperTests.widenedInt4)
        func logits(_ sums: Bool) throws -> [Float] {
            model.moe!.sumsInReads = sums
            return try model.makeSession(maxContext: 200).forward(tokens, logits: .all)
        }
        let apart = try logits(false)
        #expect(model.ops.pipelineNames.contains { $0.hasPrefix("ngram_gate_int8") } && !model.ops.pipelineNames.contains { $0.hasPrefix("ngram_gate_experts") })
        #expect(try logits(true) == apart)
        #expect(model.ops.pipelineNames.contains { $0.hasPrefix("ngram_gate_experts") } && !model.ops.pipelineNames.contains("ple_gate"))
        #expect(model.ops.pipelineNames.contains("hc_expand_bf16") && !model.ops.pipelineNames.contains("hc_expand"))
        _ = try model.makeSession(maxContext: 200).forward(Array(tokens[..<3]), logits: .all)
        #expect(model.ops.pipelineNames.contains("ple_gate"))
        let wide = try Int8HyperTests.model(Int8HyperTests.widenedInt4) { $0.numerics.hyperBits = 16 }
        #expect(wide.ngram!.weights.codes == nil)
        _ = try wide.makeSession(maxContext: 200).forward(tokens, logits: .all)
        #expect(!wide.ops.pipelineNames.contains { $0.hasPrefix("ngram_gate") })
    }
}
