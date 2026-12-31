import Foundation
import Metal
import Testing
@testable import MetalChicken

/// attention/attend_step, merge_step and indexer_step (attention of generation
/// steps on the neural accelerators) against double precision, and that a row's
/// bits do not depend on the step it is in.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU")) struct StepAttentionTests {
    typealias Shape = FastIndexedAttentionTests.Shape
    typealias Case = AttendTensorTests.Case

    /// A sequence's tokens `at` ..< `at` + `tokens` of a case.
    struct Part { var at: Int, tokens: Int }

    static func ops(_ ctx: MetalContext) -> Ops {
        let o = Ops(context: ctx)
        o.decodeKernels = .tensor
        o.matmulMinRows = 16
        return o
    }
    static func spec(_ sh: Shape, budget: Int) -> AttentionSpec {
        AttentionSpec(numHeads: sh.heads, numKVHeads: sh.kvHeads, headDim: sh.headDim, softmaxScale: 1 / Float(sh.headDim).squareRoot(),
                      outputGate: false, slidingWindow: sh.window, sinks: sh.sinks, rope: nil,
                      indexer: sh.ratio.map { IndexerSpec(numHeads: 4, numKVHeads: 1, headDim: 32, compressRatio: $0, budget: budget) })
    }

    /// Every part as a sequence of one step, rows side by side after `before` others that stay as they
    /// are. What a row does not see of its cache is NaN if all of the step's rows agree on it.
    /// `follows`: the sequences' table lies in a buffer, and the launch knows only a position past the last row's,
    /// as when a draft model's pass follows a step whose results are not known.
    static func run(_ c: Case, _ parts: [Part], follows: Bool = false, before: Int = 0, budget: Int = 64, splitTokens: Int? = nil, gate: [Float]? = nil,
                    listed: Bool? = nil, format: AttentionCache.Format = .floats) throws -> [[Float]] {
        let sh = c.sh, ctx = try MetalContext.accurate(), ops = ops(ctx), a = spec(sh, budget: budget)
        let n = parts.reduce(0) { $0 + $1.tokens }, rows = n + before, row = sh.kvHeads * sh.headDim, qRow = sh.heads * sh.headDim
        let s = try AttentionScratch(context: ctx, spec: a, maxTokens: rows, maxPositions: c.n, splitTokens: splitTokens)
        #expect(ops.takesStepAttention(a, scratch: s))
        let at = parts.flatMap { p in (0..<p.tokens).map { p.at + $0 } }
        var keys = c.keys, values = c.values
        let last = at.max()!
        for j in 0..<keys.count / row where !(j <= last && at.contains { c.sees($0, j) }) {
            for d in j * row..<(j + 1) * row { keys[d] = .nan; values[d] = .nan }
        }
        if format == .split { (keys, values) = (SplitCacheTests.split(keys, width: row), SplitCacheTests.split(values, width: row)) }
        let coded = format == .codes ? Int8AttentionTests.codes(keys: keys, values: values, sh) : nil
        func buffer(_ d: Data) -> MTLBuffer { d.withUnsafeBytes { ctx.device.makeBuffer(bytes: $0.baseAddress!, length: d.count)! } }
        let kb = try coded.map { buffer($0.keys) } ?? ctx.floatBuffer(keys), vb = try coded.map { buffer($0.values) } ?? ctx.floatBuffer(values)
        let scales = coded.map { buffer($0.scales) }
        let q = try ctx.floatBuffer([Float](repeating: .nan, count: before * qRow) + at.flatMap { c.q[($0 * qRow)..<(($0 + 1) * qRow)] })
        let out = try ctx.floatBuffer([Float](repeating: 7, count: (rows + 1) * qRow))
        for b in [s.partO!, s.partML!] { memset(b.contents(), 0xff, b.length) }
        let isListed = listed ?? (sh.ratio != nil), words = Ops.stepListStride(a, maxGroups: s.maxGroups)
        if isListed {
            let lists = s.selected!.contents().assumingMemoryBound(to: UInt32.self)
            for (i, p) in at.enumerated() {
                let see = (0...p / 4).filter { $0 >= (p + 1) / 4 || c.pick(p, $0) }
                precondition(see.count < words, "too many groups picked for the budget")
                for (j, g) in ([see.count] + see).enumerated() { lists[(before + i) * words + j] = UInt32(g) }
            }
        }
        var first = before
        let table = parts.map { p -> Ops.QSASequence in
            defer { first += p.tokens }
            return .init(keys: kb.gpuAddress, values: vb.gpuAddress, selected: scales?.gpuAddress ?? 0, row0: UInt32(first), tokens: UInt32(p.tokens), startPos: UInt32(p.at),
                         groups: 1, hasIndexer: 0, pad: 0)
        }
        // The rows before belong to no sequence.
        let g = try gate.map { try ctx.floatBuffer($0) }
        try ctx.run { enc in
            let written = follows ? ctx.device.makeBuffer(bytes: [table[0]] + table, length: (table.count + 1) * MemoryLayout<Ops.QSASequence>.stride)! : nil
            try ops.attendStep(enc, q: BufferSlice(q), table: written.map { BufferSlice($0, offset: MemoryLayout<Ops.QSASequence>.stride) },
                               sequences: table, reads: [kb, vb] + (scales.map { [$0] } ?? []), rows: rows, positions: follows ? min(last + 9, c.n) : last + 1,
                               listed: isListed, out: BufferSlice(out), spec: a, scratch: s, gate: g.map { BufferSlice($0) }, gateStride: sh.headDim,
                               sinks: try c.sinks.map { try ctx.floatBuffer($0) }, format: format)
        }
        let o = out.floats(count: (rows + 1) * qRow)
        #expect(o[..<(before * qRow)].allSatisfy { $0 == 7 } && o[(rows * qRow)...].allSatisfy { $0 == 7 }, "wrote outside its rows")
        return at.indices.map { Array(o[((before + $0) * qRow)..<((before + $0 + 1) * qRow)]) }
    }

    /// Error of each head's output against double precision, relative to a typical value: the worst.
    static func worst(_ c: Case, _ got: [[Float]], _ at: [Int]) -> Double {
        let hd = c.sh.headDim
        return zip(got, c.oracle(at)).flatMap { g, w in (0..<c.sh.heads).map { h -> Double in
            let e = (h * hd..<(h + 1) * hd).reduce(0.0) { let d = Double(g[$1]) - w[$1]; return $0 + d * d }
            return e.isFinite ? (e / Double(hd)).squareRoot() : .infinity
        } }.max()!
    }

    static let shapes: [Shape] = [
        Shape(heads: 16, kvHeads: 2, headDim: 256, ratio: nil), Shape(heads: 16, kvHeads: 2, headDim: 128, ratio: nil, window: 70),
        Shape(heads: 8, kvHeads: 1, headDim: 64, ratio: nil, window: 5, sinks: true), Shape(heads: 32, kvHeads: 2, headDim: 64, ratio: nil),
        Shape(heads: 16, kvHeads: 1, headDim: 128, ratio: nil, sinks: true), Shape(heads: 64, kvHeads: 8, headDim: 64, ratio: nil, window: 129, sinks: true),
        Shape(heads: 16, kvHeads: 2, headDim: 256, ratio: 4), Shape(heads: 8, kvHeads: 1, headDim: 128, ratio: 4), Shape(heads: 32, kvHeads: 2, headDim: 64, ratio: 4),
    ]
    static func pick(_ p: Int, _ g: Int) -> Bool { FastIndexedAttentionTests.selected(pos: p, group: g) }

    /// Every shape: right, and a row's bits the same alone, with its neighbours, and among other sequences, in passes or not.
    @Test(arguments: shapes.indices) func matchesOracleInAnyStep(_ i: Int) throws {
        let c = Case(Self.shapes[i], n: 1500, pick: Self.pick), budget = 1500
        let parts = [Part(at: 0, tokens: 3), Part(at: 61, tokens: 6), Part(at: 510, tokens: 5), Part(at: 1277, tokens: 8), Part(at: 1499, tokens: 1)]
        let at = parts.flatMap { p in (0..<p.tokens).map { p.at + $0 } }
        let all = try Self.run(c, parts, before: 2, budget: budget)
        let e = Self.worst(c, all, at)
        #expect(e < 3e-6, "\(c.sh): \(e)")
        #expect(try Self.run(c, parts, budget: budget, splitTokens: 1) == all, "in passes")
        #expect(try Self.run(c, parts, follows: true, budget: budget) == all, "after a step")
        var row = 0
        for p in parts {
            #expect(try Self.run(c, [p], budget: budget) == Array(all[row..<row + p.tokens]), "the sequence at \(p.at) by itself")
            #expect(try Self.run(c, [Part(at: p.at + p.tokens - 1, tokens: 1)], budget: budget)[0] == all[row + p.tokens - 1], "one row of \(p.at)")
            row += p.tokens
        }
    }

    /// Long contexts: every slice length, and steps across the places where it changes.
    @Test func longContexts() throws {
        let c = Case(Shape(heads: 8, kvHeads: 1, headDim: 64, ratio: nil), n: 10_600)
        // 8, 20 and 160 blocks of 64 keys.
        let parts = [510, 1278, 10_238].map { Part(at: $0, tokens: 4) } + [Part(at: 5000, tokens: 1), Part(at: 10_599, tokens: 1)]
        let all = try Self.run(c, parts), e = Self.worst(c, all, parts.flatMap { p in (0..<p.tokens).map { p.at + $0 } })
        #expect(e < 3e-6, "\(e)")
        for (i, p) in parts.prefix(3).enumerated() {
            for t in 0..<4 { #expect(try Self.run(c, [Part(at: p.at + t, tokens: 1)])[0] == all[4 * i + t], "position \(p.at + t)") }
        }
    }

    /// Lists that name every group give the bits of no lists: a step whose other sequences choose makes them.
    @Test func everyGroupListedIsNoList() throws {
        for sh in Self.shapes where sh.ratio != nil {
            let c = Case(sh, n: 700), parts = [Part(at: 3, tokens: 2), Part(at: 690, tokens: 9)]
            #expect(try Self.run(c, parts, budget: 1000, listed: true) == Self.run(c, parts, budget: 1000, listed: false), "\(sh)")
        }
    }

    /// Magnitudes far from 1 in single heads, and scores that rise and fall by a lot from one block to the next.
    @Test func extremeMagnitudes() throws {
        let sh = Shape(heads: 16, kvHeads: 2, headDim: 128, ratio: nil)
        var c = Case(sh, n: 400)
        let hd = sh.headDim, qRow = sh.heads * hd, row = sh.kvHeads * hd
        for i in c.q.indices { c.q[i] *= [1, 1e-6, 12, 1e-3, 3, 0, 1e-12, 0.1][i % qRow / hd % 8] }
        for i in c.keys.indices { c.keys[i] *= [0.1, 3, 0.01, 6][i / row / 64 % 4] }
        let at = [399, 200, 64], e = Self.worst(c, try Self.run(c, at.map { Part(at: $0, tokens: 1) }), at)
        #expect(e < 2e-5, "\(e)")
    }

    /// The gate in the merge gives the bits of `mulSigmoid` after it.
    @Test func gateInTheMerge() throws {
        for sh in [Self.shapes[0], Self.shapes[4], Self.shapes[8]] {
            let c = Case(sh, n: 300, pick: Self.pick), parts = [Part(at: 100, tokens: 2), Part(at: 299, tokens: 1)], n = 3 * sh.heads * sh.headDim
            var rng = SplitMix(seed: 5)
            let gate = (0..<n).map { _ in 4 * Float(rng.normal()) }, plain = try Self.run(c, parts, budget: 400).flatMap { $0 }
            let ctx = try MetalContext.accurate(), x = try ctx.floatBuffer(plain), g = try ctx.floatBuffer(gate)
            try ctx.run { try Ops(context: ctx).mulSigmoid($0, x: BufferSlice(x), gate: BufferSlice(g), rows: 3 * sh.heads, cols: sh.headDim) }
            #expect(try Self.run(c, parts, budget: 400, gate: gate).flatMap { $0 } == x.floats(count: n), "\(sh)")
        }
    }

    /// The lists are `qsa_select_fast`'s flags and the unfinished group, whatever the simdgroups.
    @Test(arguments: 0..<5) func listsAreTheSelection(_ kind: Int) throws {
        let ops = Self.ops(try MetalContext.accurate()), ctx = ops.context
        for (tokens, start, budget) in [(1, 8191, 512), (13, 1000, 100), (15, 0, 8), (9, 2040, 512), (5, 17, 4), (8, 4100, 4), (1, 47_003, 512)] {
            let groups = (start + tokens) / 4, words = min(budget, groups) + 2
            let x = IndexerSelectTests.scores(kind, tokens: tokens, groups: groups, start: start, ratio: 4)
            var flags = (0..<tokens * groups).map { UInt8($0 % groups < (start + $0 / groups + 1) / 4 ? 1 : 0) }
            if groups >= 4 {
                flags = try IndexerSelectTests.select(ops, x, tokens: tokens, groups: groups, budget: budget, start: start, ratio: 4, fast: true).flags
            }
            let want = (0..<tokens).map { t in
                (0..<groups).filter { flags[t * groups + $0] == 1 } + ((start + t + 1) % 4 == 0 ? [] : [(start + t + 1) / 4])
            }
            for sgs in [nil, 1, 3, 32] {
                let out = try ctx.floatBuffer([Float](repeating: 7, count: tokens * words + 8)), scores = try ctx.floatBuffer(x)
                try ctx.run { try ops.selectStep($0, scores: BufferSlice(scores), lists: BufferSlice(out), stride: words, tokens: tokens, groups: groups,
                                                 budget: budget, start: start, ratio: 4, simdgroups: sgs) }
                let p = out.contents().assumingMemoryBound(to: UInt32.self)
                #expect((0..<tokens).map { t in (0..<Int(p[t * words])).map { Int(p[t * words + 1 + $0]) } } == want, "kind \(kind), \(tokens) from \(start), \(sgs ?? 0)")
                #expect((0..<8).allSatisfy { p[tokens * words + $0] == Float(7).bitPattern }, "wrote past the lists")
            }
        }
    }

    /// Scores against double precision, for every number of heads; a token's bits alone and with others.
    @Test(arguments: [1, 2, 4, 8]) func scores(_ heads: Int) throws {
        let ops = Self.ops(try MetalContext.accurate()), ctx = ops.context
        for (tokens, start, dim) in [(1, 70, 128), (7, 301, 32), (15, 1023, 128), (3, 130, 48)] {
            let groups = (start + tokens) / 4
            var rng = SplitMix(seed: UInt64(heads * tokens))
            let q = (0..<tokens * heads * dim).map { _ in Float(rng.normal()) }, keys = (0..<groups * dim).map { _ in Float(rng.normal()) }
            let k = try ctx.floatBuffer(keys + [Float](repeating: .nan, count: 40 * dim))
            func run(_ t: Range<Int>) throws -> [Float] {
                let g = (start + t.upperBound) / 4
                let x = try ctx.floatBuffer(Array(q[(t.lowerBound * heads * dim)..<(t.upperBound * heads * dim)])), out = try ctx.floatBuffer([Float](repeating: 7, count: t.count * g + 8))
                try ctx.run { try ops.stepScores($0, q: BufferSlice(x), keys: BufferSlice(k), scores: BufferSlice(out), tokens: t.count, heads: heads, dim: dim,
                                                 ratio: 4, groups: g, start: start + t.lowerBound) }
                let o = out.floats(count: t.count * g + 8)
                #expect(o.suffix(8).allSatisfy { $0 == 7 }, "wrote past the scores")
                return Array(o.dropLast(8))
            }
            let all = try run(0..<tokens)
            for t in 0..<tokens {
                for g in 0..<groups {
                    guard g < (start + t + 1) / 4 else { #expect(all[t * groups + g] == -.infinity); continue }
                    let want = (0..<heads).reduce(0.0) { s, h in
                        s + max(0, (0..<dim).reduce(0.0) { $0 + Double(q[(t * heads + h) * dim + $1]) * Double(keys[g * dim + $1]) })
                    } / Double(dim).squareRoot()
                    #expect(abs(Double(all[t * groups + g]) - want) < 1e-5 * Double(heads), "token \(t), group \(g)")
                }
                let alone = try run(t..<t + 1), n = (start + t + 1) / 4
                #expect(alone .elementsEqual(all[(t * groups)..<(t * groups + n)]), "token \(t) alone")
            }
        }
    }

    /// The wide fixture's steps run these kernels, with and without the indexer's choice, and no older ones.
    @Test func theWideFixtureUsesThem() throws {
        let m = try #require(ReferenceHarnessTests.endToEndModels.first { $0.name == "synthetic-qwen4-wide" })
        let model = try Model(directory: m.weights, context: try MetalContext.accurate())
        let names = { model.ops.pipelineNames.filter { $0.hasPrefix("qsa_") && !$0.contains("compress") } }
        let session = try model.makeSession(maxContext: 64)
        _ = try session.forward([1, 2, 3])
        #expect(names() == ["qsa_attend_step_all_d64", "qsa_merge_step_all"])
        for _ in 0..<6 { _ = try session.forward([5, 6, 7]) }
        #expect(names() == ["qsa_attend_step_all_d64", "qsa_merge_step_all", "qsa_attend_step_listed_d64", "qsa_merge_step_listed", "qsa_scores_step", "qsa_select_step"])
    }
}
