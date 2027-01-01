import Foundation
import Metal
import Testing
@testable import MetalChicken

/// attention/attend_tensor (general prompt attention on the neural
/// accelerators, 16-bit operands) against the double-precision oracle.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU")) struct AttendTensorTests {
    typealias Fast = FastIndexedAttentionTests
    typealias Shape = Fast.Shape

    /// Inputs of one sequence, positions 0 ..< n, and what each token sees.
    struct Case {
        var sh: Shape, n: Int
        var keys: [Float], values: [Float], q: [Float]
        var pick: (Int, Int) -> Bool = { _, _ in true }
        var sinks: [Float]?

        init(_ sh: Shape, n: Int, pick: @escaping (Int, Int) -> Bool = { _, _ in true }) {
            (self.sh, self.n, self.pick) = (sh, n, pick)
            (keys, values, q) = Fast.inputs(sh, positions: n)
            sinks = sh.sinks ? Fast.sinkValues(sh) : nil
        }
        func sees(_ p: Int, _ j: Int) -> Bool {
            if j > p || j <= p - (sh.window ?? .max / 2) { return false }
            guard let r = sh.ratio, j / r < (p + 1) / r else { return true }
            return pick(p, j / r)
        }
        /// Rows [heads * headDim] of the tokens `at`, in double precision.
        func oracle(_ at: [Int]) -> [[Double]] {
            let hd = sh.headDim, row = sh.kvHeads * hd, per = sh.heads / sh.kvHeads
            var out = [[Double]](repeating: [], count: at.count * sh.heads)
            let seen = at.map { p in (0...p).filter { sees(p, $0) } }
            keys.withUnsafeBufferPointer { k in values.withUnsafeBufferPointer { v in q.withUnsafeBufferPointer { q in out.withUnsafeMutableBufferPointer { o in
                nonisolated(unsafe) let (k, v, q, o) = (k, v, q, o)
                DispatchQueue.concurrentPerform(iterations: o.count) { [sinks, sh] i in
                    let h = i % sh.heads, kv = h / per * hd, qh = (at[i / sh.heads] * sh.heads + h) * hd, js = seen[i / sh.heads]
                    var s = [Double](repeating: 0, count: js.count), y = [Double](repeating: 0, count: hd)
                    for (n, j) in js.enumerated() {
                        var t = 0.0
                        for d in 0..<hd { t += Double(q[qh + d]) * Double(k[j * row + kv + d]) }
                        s[n] = t / Double(hd).squareRoot()
                    }
                    let sink = sinks.map { Double($0[h]) } ?? -.infinity, m = max(s.max()!, sink)
                    var z = exp(sink - m)
                    for (n, j) in js.enumerated() {
                        let e = exp(s[n] - m)
                        z += e
                        for d in 0..<hd { y[d] += e * Double(v[j * row + kv + d]) }
                    }
                    o[i] = y.map { $0 / z }
                }
            } } } }
            return at.indices.map { t in (0..<sh.heads).flatMap { out[t * sh.heads + $0] } }
        }
        /// The kernel, in `chunks`; its rows from `outRow` of the output, the
        /// selection `offset` bytes into its buffer. Positions not reached yet
        /// are NaN in the caches, as are the scratch buffers. Caches of split rows have
        /// NaN in the second halves, which it must not read.
        func run(chunks: [Int], outRow: Int = 0, offset: Int = 0, tensor: Int = 16, format: AttentionCache.Format = .floats, smallFrom: Int = 0) throws -> [Float] {
            var t = KernelTuning.builtIn(for: try MetalContext().info)
            t.numerics.tensorHalves = 1
            t.numerics.attentionTensorFrom = tensor
            t.numerics.attentionSmallTilesFrom = smallFrom
            let ctx = try MetalContext(tuning: t), ops = Ops(context: ctx), most = chunks.max()!
            ops.matmulMinRows = 16      // whatever this chip's tuning says
            let spec = AttentionSpec(numHeads: sh.heads, numKVHeads: sh.kvHeads, headDim: sh.headDim,
                                     softmaxScale: 1 / Float(sh.headDim).squareRoot(), outputGate: false, slidingWindow: sh.window,
                                     sinks: sh.sinks, rope: nil,
                                     indexer: sh.ratio.map { IndexerSpec(numHeads: 1, numKVHeads: 1, headDim: 32, compressRatio: $0, budget: 64) })
            let scratch = try AttentionScratch(context: ctx, spec: spec, maxTokens: most + outRow, maxPositions: n)
            #expect(ops.usesTensorAttention(spec, tokens: most, ratio: sh.ratio, scratch: scratch))
            let row = sh.kvHeads * sh.headDim, qRow = sh.heads * sh.headDim, codes = format == .codes
            let coded = codes ? Int8AttentionTests.codes(keys: keys, values: values, sh) : nil
            // Each with its bytes per position.
            let cache = try (coded.map { [($0.keys, row), ($0.values, row), ($0.scales, sh.kvHeads * 8)] } ?? [keys, values].map { a in
                ((format == .split ? SplitCacheTests.split(a, width: row, rest: false) : a).withUnsafeBytes { Data($0) }, row * 4)
            }).map { d, bytes -> (all: Data, bytes: Int, buffer: MTLBuffer) in
                let b = try ctx.floatBuffer(count: (d.count + 3) / 4)
                memset(b.contents(), 0xff, b.length)
                return (d, bytes, b)
            }
            let q = try ctx.floatBuffer(count: (most + outRow) * qRow), out = try ctx.floatBuffer(count: (most + outRow) * qRow)
            let sel = try ctx.floatBuffer(count: (most * n + offset) / 4 + 1), sink = try sinks.map { try ctx.floatBuffer($0) }
            var got: [Float] = [], start = 0
            // (The choice is this test's own, in bytes.)
            func named(_ names: some Sequence<String>) -> Set<String> { Set(names.filter { !$0.hasPrefix("qsa_tile_blocks") && !$0.hasPrefix("qsa_index") }) }
            defer { #expect(named(ops.pipelineNames).symmetricDifference(named(Ops.attendPipelines(spec, format: format, small: smallFrom > 0)))
                .isSubset(of: smallFrom > 0 ? ["qsa_attend_int8_d\(sh.headDim)"] : []), "the kernels prepared are the ones used") }
            for c in chunks {
                for (d, bytes, b) in cache {
                    let r = start * bytes..<(start + c) * bytes
                    d.withUnsafeBytes { b.contents().advanced(by: r.lowerBound).copyMemory(from: $0.baseAddress! + r.lowerBound, byteCount: r.count) }
                }
                self.q[(start * qRow)..<((start + c) * qRow)].withUnsafeBytes { (q.contents() + outRow * qRow * 4).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
                var groups = 0
                memset(sel.contents(), 1, sel.length)
                if let r = sh.ratio {
                    groups = (start + c) / r
                    let s = sel.contents().assumingMemoryBound(to: UInt8.self) + offset
                    for t in 0..<c { for g in 0..<groups { s[t * groups + g] = g < (start + t + 1) / r && pick(start + t, g) ? 1 : 0 } }
                }
                // What an earlier chunk may have left past a list's end: a block that all see.
                if let b = scratch.tileBlocks {
                    b.contents().assumingMemoryBound(to: UInt32.self).update(repeating: 0xff, count: b.length / 4)
                }
                memset(out.contents(), 0xff, out.length)
                try ctx.run { enc in
                    try ops.qsaAttention(enc, q: BufferSlice(q, offset: outRow * qRow * 4), keys: cache[0].buffer, values: cache[1].buffer,
                                         selected: sh.ratio == nil ? nil : sel, out: out, tokens: c, start: start, spec: spec,
                                         ratio: sh.ratio ?? 1, groups: groups, scratch: scratch, outRow: outRow, selectedOffset: offset,
                                         sinks: sink, format: format, scales: codes ? cache[2].buffer : nil)
                }
                let o = out.floats(count: (c + outRow) * qRow)
                let untouched = o[..<(outRow * qRow)].allSatisfy(\.isNaN)
                #expect(untouched, "wrote outside its rows")
                got += o[(outRow * qRow)...]
                start += c
            }
            return got
        }
        /// Error of each head's row against the oracle, relative to a typical value: the worst.
        func worst(_ got: [Float], _ at: [Int]) -> Double {
            let hd = sh.headDim, want = oracle(at)
            let typical = (values.prefix(n * sh.kvHeads * hd).reduce(0.0) { $0 + Double($1 * $1) } / Double(n * sh.kvHeads * hd)).squareRoot()
            return zip(at, want).flatMap { p, w in (0..<sh.heads).map { h -> Double in
                let e = (0..<hd).reduce(0.0) { let d = Double(got[(p * sh.heads + h) * hd + $1]) - w[h * hd + $1]; return $0 + d * d }
                return e.isFinite ? (e / Double(hd)).squareRoot() / typical : .infinity
            } }.max()!
        }
    }

    static let shapes: [Shape] = [
        Shape(heads: 16, kvHeads: 2, headDim: 256, ratio: nil), Shape(heads: 4, kvHeads: 1, headDim: 256, ratio: nil, window: 70),
        Shape(heads: 16, kvHeads: 8, headDim: 128, ratio: nil), Shape(heads: 5, kvHeads: 1, headDim: 128, ratio: nil, window: 5),
        Shape(heads: 4, kvHeads: 4, headDim: 64, ratio: nil), Shape(heads: 64, kvHeads: 8, headDim: 64, ratio: nil, window: 33, sinks: true),
        Shape(heads: 32, kvHeads: 1, headDim: 64, ratio: nil, sinks: true), Shape(heads: 12, kvHeads: 4, headDim: 128, ratio: nil, sinks: true),
    ]
    static func tokens(_ n: Int) -> [Int] { [0, 1, 3, 4, n - 1, n - 2] + stride(from: 7, to: n - 2, by: 29) }

    /// Every number of heads per KV head and head size, windows and sinks, in
    /// one chunk and in ragged ones.
    @Test(arguments: shapes.indices) func matchesOracle(_ i: Int) throws {
        let c = Case(Self.shapes[i], n: 301), at = Self.tokens(c.n)
        for chunks in [[301], [66, 17, 130, 88]] {
            let e = c.worst(try c.run(chunks: chunks), at)
            #expect(e < 1e-3, "\(c.sh), \(chunks): \(e)")
        }
    }

    /// Only what each token picked, whatever the others of its tile did.
    @Test(arguments: [Shape(heads: 16, kvHeads: 2, headDim: 256, ratio: 4), Shape(heads: 8, kvHeads: 2, headDim: 128, ratio: 4),
                      Shape(heads: 8, kvHeads: 8, headDim: 64, ratio: 4, sinks: true)])
    func selection(_ sh: Shape) throws {
        let n = 1203, at = [0, 1, 3, 4, 5, n - 1] + stride(from: 9, to: n - 2, by: 113)
        let picks: [(String, (Int, Int) -> Bool)] = [
            ("usual", { Fast.selected(pos: $0, group: $1) }), ("runs", { p, g in (g / 40 + p / 50) % 3 == 0 }),
            ("sparse", { p, g in (p * 31 + g * 17) % 41 == 0 }), ("all", { _, _ in true })]
        for (name, pick) in picks {
            let c = Case(sh, n: n, pick: { p, g in g == 0 || pick(p, g) })
            for chunks in name == "sparse" ? [[n], [130, 19, 514, 540]] : [[n]] {
                let e = c.worst(try c.run(chunks: chunks), at)
                #expect(e < 1e-3, "\(name), \(chunks): \(e)")
            }
        }
    }

    /// Scores that climb, fall or jump along the keys, so that what was added
    /// up is scaled down again and again, or never.
    @Test(arguments: [0.3, -0.3, 6, -6]) func movingScores(_ slope: Double) throws {
        var c = Case(Shape(heads: 8, kvHeads: 1, headDim: 128, ratio: nil), n: 600)
        for j in 0..<c.keys.count / 128 { c.keys[j * 128] = Float(slope * Double(j)) / 4 }
        for r in 0..<c.q.count / 128 { c.q[r * 128] = 4 }
        let e = c.worst(try c.run(chunks: [600]), [0, 5, 64, 130, 333, 599])
        #expect(e < 2e-2, "\(e)")       // (scores up to 300: rounding them moves the softmax)
    }

    /// Which chunks run on it: never decode-sized ones (up to 8 tokens that check
    /// drafts), nor where two products are asked for; and then no room for scores is kept.
    @Test func whichChunks() throws {
        func scratch(_ a: AttentionSpec, halves: Int, _ change: (Ops) -> Void = { _ in }) throws -> (Ops, AttentionScratch) {
            var t = KernelTuning.m5Max
            t.numerics.tensorHalves = halves
            let ctx = try MetalContext(tuning: t), ops = Ops(context: ctx)
            change(ops)
            return (ops, try AttentionScratch(context: ctx, spec: a, maxTokens: 512, maxPositions: 32768))
        }
        func spec(_ heads: Int, _ kv: Int, _ dim: Int, ratio: Int? = nil) -> AttentionSpec {
            AttentionSpec(numHeads: heads, numKVHeads: kv, headDim: dim, softmaxScale: 1, outputGate: false, sinks: false, rope: nil,
                          indexer: ratio.map { IndexerSpec(numHeads: 1, numKVHeads: 1, headDim: 32, compressRatio: $0, budget: 64) })
        }
        let qwen = spec(16, 2, 256, ratio: 4)
        let (ops, s) = try scratch(qwen, halves: 1), (full, s2) = try scratch(qwen, halves: 2)
        #expect(!ops.usesTensorAttention(qwen, tokens: 23, ratio: 4, scratch: s) && ops.usesTensorAttention(qwen, tokens: 24, ratio: 4, scratch: s))
        #expect(ops.usesTensorAttention(qwen, tokens: 24, ratio: nil, scratch: s), "before the first group is complete")
        #expect(!full.usesTensorAttention(qwen, tokens: 512, ratio: 4, scratch: s2) && s2.tileBlocks == nil && s2.picks != nil)
        #expect(s.partO!.length < s2.partO!.length && s.picks == nil)
        ops.matmulMinRows = 30
        #expect(!ops.usesTensorAttention(qwen, tokens: 29, ratio: 4, scratch: s), "decode kernels' range")
        for (a, tile) in [(qwen, 4), (spec(8, 8, 64), 32), (spec(8, 8, 64, ratio: 4), 8), (spec(5, 1, 128), 6), (spec(32, 1, 64), 1),
                          (spec(33, 1, 64), nil), (spec(4, 2, 32), nil), (spec(4, 2, 96), nil), (spec(16, 2, 256, ratio: 3), nil)] as [(AttentionSpec, Int?)] {
            #expect(Ops.attendTileTokens(a, ratio: a.indexer?.compressRatio) == tile)
        }
    }

    /// The same bits wherever its rows and selection lie.
    @Test(arguments: [Shape(heads: 16, kvHeads: 2, headDim: 256, ratio: 4), Shape(heads: 64, kvHeads: 8, headDim: 64, ratio: nil, window: 33, sinks: true)])
    func placeKeepsTheBits(_ sh: Shape) throws {
        let c = Case(sh, n: 200, pick: { p, g in g == 0 || Fast.selected(pos: p, group: g) })
        let bits = { (x: [Float]) in x.map(\.bitPattern) }
        let want = bits(try c.run(chunks: [90, 110]))
        let moved = bits(try c.run(chunks: [90, 110], outRow: 37, offset: 813))
        #expect(moved == want)
    }
}
