import Foundation
import Metal
import Testing
@testable import MetalChicken

/// attention/indexer_chunk: a prompt chunk's indexer on the neural
/// accelerators, and chunks that need no choice.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU")) struct ChunkIndexerTests {
    /// An attention layer with an indexer, of random weights, and its scratch.
    struct Layer {
        let ops: Ops, w: AttentionWeights, s: AttentionScratch, norm = NormSpec(eps: 1e-6, weightOffset: 1), hidden: Int
        let freq: MTLBuffer, ropeDim = 16

        init(heads: Int = 4, dim: Int = 128, budget: Int = 64, rows: Int, positions: Int, dtype: DType = .bf16, gatedInt4: Bool = false) throws {
            hidden = gatedInt4 ? 512 : 64
            let hd = max(64, dim)       // (an indexer with larger heads than attention's: a float32 cache)
            var t = KernelTuning.builtIn(for: try MetalContext().info)
            t.numerics.tensorHalves = 1
            t.numerics.attentionTensorFrom = 24
            t.numerics.matmulMinRows = 24
            let ctx = try MetalContext(tuning: t)
            ops = Ops(context: ctx)
            let spec = AttentionSpec(numHeads: 16, numKVHeads: 2, headDim: hd, softmaxScale: 0.125, outputGate: gatedInt4, qkNorm: true, sinks: false,
                                     rope: RopeSpec(theta: 10000, dim: 16, interleaved: false, kind: .standard),
                                     indexer: IndexerSpec(numHeads: heads, numKVHeads: 1, headDim: dim, compressRatio: 4, budget: budget))
            func m(_ out: Int, _ inDim: Int, _ seed: Int) throws -> GPUTensor { try MatmulLinearTests.weights(ctx, out: out, inDim: inDim, dtype: dtype, seed: UInt64(seed)) }
            func large(_ out: Int, _ inDim: Int, _ seed: Int) throws -> GPUTensor {
                gatedInt4 ? try Int4LinearTests.weights(ctx, out: out, inDim: inDim, group: 32, seed: UInt64(seed)).int4 : try m(out, inDim, seed)
            }
            func n(_ d: Int, _ seed: Int) throws -> GPUTensor { try m(1, d, seed).rows(0..<1).reshaped([d]) }
            w = AttentionWeights(spec: spec, q: try large(gatedInt4 ? 32 * hd : 16 * hd, hidden, 1), k: try m(2 * hd, hidden, 2), v: try m(2 * hd, hidden, 3), o: try large(hidden, 16 * hd, 4),
                                 qNorm: try n(hd, 5), kNorm: try n(hd, 6), index: (try m(heads * dim, hidden, 7), try m(dim, hidden, 8), try n(dim, 9), try n(dim, 10)))
            s = try AttentionScratch(context: ctx, spec: spec, maxTokens: rows, maxPositions: positions)
            freq = try ctx.floatBuffer((0..<8).map { pow(10000, -Float($0) / 8) })
        }
        /// Runs one step: (sequence, tokens) pairs; the outputs of its rows.
        func step(_ x: [Float], _ caches: [AttentionCache], _ parts: [(Int, Int)], _ start: inout [Int], classOf: Int = 24) throws -> [Float] {
            let n = parts.reduce(0) { $0 + $1.1 }, ctx = ops.context
            let pos = try ctx.floatBuffer(count: n), out = try ctx.floatBuffer(count: n * hidden), xb = try ctx.floatBuffer(x)
            var row = 0
            let seqs = parts.map { i, t -> Ops.AttentionSequence in
                for j in 0..<t { pos.contents().assumingMemoryBound(to: Int32.self)[row + j] = Int32(start[i] + j) }
                defer { row += t; start[i] += t }
                return .init(row: row, tokens: t, start: start[i], cache: caches[i])
            }
            let one = ops.view(linears: ops.linearClass(rows: classOf))       // as sequences that share a step have them
            try ctx.run { enc in
                try one.attention(enc, w: w, x: BufferSlice(xb), out: BufferSlice(out), tokens: n, sequences: seqs, positions: BufferSlice(pos),
                                  invFreq: freq, ropeDim: ropeDim, norm: norm, scratch: s)
            }
            return out.floats(count: n * hidden)
        }
        func cache(_ positions: Int) throws -> AttentionCache {
            try AttentionCache(context: ops.context, spec: w.spec, maxPositions: positions, format: ops.cacheFormat(w, scratch: s))
        }
        var picks: UnsafeMutableRawPointer { s.selected!.contents() }
    }
    static func half(_ b: MTLBuffer) -> UnsafeMutablePointer<Float16> { b.contents().assumingMemoryBound(to: Float16.self) }

    /// Scores against double precision, times the scale that makes them fit; the same bits in any chunk.
    @Test(arguments: [(4, 128, 2048), (4, 32, 300), (2, 64, 41), (1, 128, 16), (3, 32, 24)]) func scores(_ heads: Int, _ dim: Int, _ tokens: Int) throws {
        let start = 501, groups = (start + tokens) / 4, stride = Ops.pickStride(groups)
        let l = try Layer(heads: heads, dim: dim, rows: tokens, positions: start + tokens), ix = l.w.spec.indexer!
        var rng = SplitMix(seed: UInt64(tokens))
        let k = (0..<groups * dim).map { _ in Float(rng.normal()) }, q = (0..<tokens * heads * dim).map { _ in Float16(rng.normal()) }
        let kb = try l.ops.context.floatBuffer(k + [Float](repeating: .nan, count: 64 * dim))
        func run(_ first: Int, _ t: Int) throws -> [UInt16] {
            memset(l.s.scores!.contents(), 0xff, l.s.scores!.length)
            memset(l.s.indexHalves!.keys.contents(), 0xff, l.s.indexHalves!.keys.length)       // NaN past the last group
            q.withUnsafeBytes { l.s.indexHalves!.q.contents().copyMemory(from: $0.baseAddress! + first * heads * dim * 2, byteCount: t * heads * dim * 2) }
            let g = (start + first + t) / 4
            try l.ops.context.run { enc in
                try l.ops.pickGroups(enc, q: BufferSlice(l.s.indexHalves!.q), keys: kb, picks: BufferSlice(l.s.selected!), tokens: t, groups: g,
                                     start: start + first, indexer: ix, scales: (1, 2, 0.25), scratch: l.s)
            }
            let p = Self.half(l.s.scores!), st = Ops.pickStride(g)
            return (0..<t).flatMap { r in (0..<(start + first + r + 1) / 4).map { p[r * st + $0].bitPattern } }
        }
        let all = try run(0, tokens)
        var at = 0
        for t in 0..<tokens {
            let n = (start + t + 1) / 4
            defer { at += n }
            guard t % 37 == 0 || t > tokens - 3 else { continue }
            for g in Swift.stride(from: t % 5, to: n, by: 7) {
                var want = 0.0
                for h in 0..<heads {
                    var dot = 0.0
                    for d in 0..<dim { dot += Double(q[(t * heads + h) * dim + d]) * Double(Float16(k[g * dim + d])) }
                    want += 0.5 * max(dot, 0)
                }
                let got = Double(Float16(bitPattern: all[at + g]))
                #expect(abs(got - want) <= 6e-4 * want + 1e-5, "token \(t), group \(g): \(got), \(want)")
            }
        }
        #expect(at == all.count && stride >= groups)
        if tokens >= 24 {
            let skip = 5, before = (0..<skip).reduce(0) { $0 + (start + $1 + 1) / 4 }
            #expect(try run(skip, tokens - skip) == Array(all[before...]))
        }
    }

    /// The choice against a sort, with ties of every kind and any number of simdgroups.
    @Test(arguments: 0..<5) func choice(_ kind: Int) throws {
        let l = try Layer(rows: 64, positions: 64), ctx = l.ops.context
        for (tokens, start, budget) in [(1, 8191, 512), (40, 1000, 100), (64, 0, 8), (33, 2047, 512), (20, 4100, 1), (64, 30000, 512), (50, 2000, 511)] {
            let groups = (start + tokens) / 4, stride = Ops.pickStride(groups), words = stride / 32
            var rng = SplitMix(seed: UInt64(kind * 1000 + groups))
            let x = (0..<tokens * stride).map { _ -> Float16 in
                let r = rng.next(), u = Float16(r >> 40) / Float16(1 << 12)
                switch kind {
                case 0: return u / 1024
                case 1: return Float16(r % 5) * 0.25
                case 2: return r % 10 == 0 ? u / 4096 : (r % 30 == 1 ? 0 : -0.0)
                case 3: return 1.5
                default: return Float16(bitPattern: UInt16(truncatingIfNeeded: r >> 20) & 0x7bff)       // every size
                }
            }
            let b = try ctx.floatBuffer(count: x.count / 2), out = try ctx.floatBuffer(count: tokens * words + 8)
            x.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            let want = (0..<tokens).map { t -> Set<Int> in
                Set((0..<(start + t + 1) / 4).sorted { (x[t * stride + $0], $1) > (x[t * stride + $1], $0) }.prefix(budget))
            }
            for sgs in [nil, 1, 3, 5, 16, 32] {
                memset(out.contents(), 0x55, out.length)
                let p = Ops.ChunkScoreParams(tokens: UInt32(tokens), heads: 1, groups: UInt32(groups), stride: UInt32(stride), budgetGroups: UInt32(budget),
                                             startPos: UInt32(start), ratio: 4, scale: 1)
                try ctx.run { enc in try l.ops.pickBest(enc, scores: BufferSlice(b), picks: BufferSlice(out), params: p, simdgroups: sgs) }
                let w = out.contents().assumingMemoryBound(to: UInt32.self)
                for t in 0..<tokens {
                    let got = Set((0..<stride).filter { w[t * words + $0 / 32] >> ($0 % 32) & 1 == 1 })
                    #expect(got == want[t], "kind \(kind), token \(t) of \(tokens) from \(start), budget \(budget), \(sgs ?? 0) simdgroups")
                }
                #expect((0..<8).allSatisfy { w[tokens * words + $0] == 0x5555_5555 }, "wrote past the bits")
            }
        }
    }

    /// The tiles' lists from bits are those from bytes.
    @Test(arguments: [(40, 0), (24, 1001), (333, 2047), (64, 4096)]) func lists(_ tokens: Int, _ start: Int) throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx), groups = (start + tokens) / 4, words = Ops.pickStride(groups) / 32
        for tile in [4, 8, 1, 6] {
            let bytes = try ctx.floatBuffer(count: tokens * groups / 4 + 1), bits = try ctx.floatBuffer(count: tokens * words)
            let (b, w) = (bytes.contents().assumingMemoryBound(to: UInt8.self), bits.contents().assumingMemoryBound(to: UInt32.self))
            for t in 0..<tokens {
                for g in 0..<words * 32 {
                    let on = (g * 7 + t / 3 * 11) % 9 == 0 && g < (start + t + 1) / 4
                    if g < groups { b[t * groups + g] = on ? 1 : 0 }
                    // (Not complete yet: nobody's business.)
                    if on || (g >= (start + t + 1) / 4 && g % 2 == 0) { w[t * words + g / 32] |= 1 << (g % 32) }
                }
            }
            let tiles = (tokens + tile - 1) / tile, stride = (start + tokens) / 4 + 2
            func run(_ name: String, _ from: MTLBuffer, _ width: Int) throws -> [[UInt32]] {
                let out = try ctx.floatBuffer(count: tiles * stride)
                try ctx.run { enc in
                    enc.setComputePipelineState(try ops.pipeline(name))
                    enc.setBuffer(from, offset: 0, index: 0); enc.setBuffer(out, offset: 0, index: 1)
                    ops.set(enc, Ops.AttendParams(tokens: UInt32(tokens), heads: 16, kvHeads: 2, headDim: 64, startPos: UInt32(start), hasIndexer: 1, groups: UInt32(width),
                                                  tileTokens: UInt32(tile), listStride: UInt32(stride), window: 0, sinks: 0, scale: 1), index: 2)
                    enc.launchThreadgroups(MTLSize(width: tiles, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                }
                let p = out.contents().assumingMemoryBound(to: UInt32.self)
                return (0..<tiles).map { i in (0...Int(p[i * stride])).map { p[i * stride + $0] } }
            }
            #expect(try run("qsa_tile_blocks_bits", bits, words) == run("qsa_tile_blocks", bytes, groups), "tiles of \(tile)")
        }
    }

    /// A whole layer, several sequences in a step: almost the choices, and so the outputs, of the
    /// float32 indexer, and each sequence's own bits.
    @Test(arguments: [(4, 128, DType.bf16), (2, 64, .f32), (4, 32, .bf16)]) func layer(_ heads: Int, _ dim: Int, _ dtype: DType) throws {
        let steps: [[(Int, Int)]] = [[(0, 190)], [(1, 61), (0, 100)], [(2, 24), (1, 130), (0, 33)], [(1, 77), (2, 95)]], rows = 260
        let x = SharedRowsTests.randoms(rows * 64, 11)
        func run(halves: Bool, only: Int? = nil) throws -> (out: [Int: [[Float]]], picks: [Int: [[Set<Int>]]], names: Set<String>) {
            // (101 groups: where a sequence's choices begin is not always a whole word.)
            let l = try Layer(heads: heads, dim: dim, rows: rows, positions: 404, dtype: dtype), caches = try (0..<3).map { _ in try l.cache(404) }
            if !halves { l.s.indexHalves = nil }
            var start = [0, 0, 0], out: [Int: [[Float]]] = [:], picks: [Int: [[Set<Int>]]] = [:]
            for step in steps {
                // Each sequence's rows of x go by its own position.
                let parts = step.filter { only == nil || $0.0 == only }
                if parts.isEmpty { continue }
                var rowsIn: [Float] = []
                for (i, t) in parts { for j in 0..<t { let r = (start[i] + j * 3 + i * 71) % rows; rowsIn += x[(r * 64)..<(r * 64 + 64)] } }
                let before = start, y = try l.step(rowsIn, caches, parts, &start)
                var row = 0
                for (i, t) in parts {
                    out[i, default: []].append(Array(y[(row * 64)..<((row + t) * 64)]))
                    let groups = (before[i] + t) / 4, mg = l.s.maxGroups
                    if before[i] + t > 64 {
                        let words = Ops.pickStride(groups) / 32, at = (row * mg + 3) / 4 * 4
                        picks[i, default: []].append((0..<t).map { r in Set((0..<(before[i] + r + 1) / 4).filter { g in
                            halves ? l.picks.load(fromByteOffset: at + (r * words + g / 32) * 4, as: UInt32.self) >> (g % 32) & 1 == 1
                                : l.picks.load(fromByteOffset: row * mg + r * groups + g, as: UInt8.self) == 1
                        }) })
                    }
                    row += t
                }
            }
            return (out, picks, Set(l.ops.pipelineNames))
        }
        let got = try run(halves: true), want = try run(halves: false)
        #expect(got.names.isSuperset(of: ["qsa_index_pick", "qsa_tile_blocks_bits"]) && got.names.isDisjoint(with: ["qsa_scores_mm", "qsa_select_fast", "qsa_tile_blocks"]))
        #expect(want.names.isSuperset(of: ["qsa_select_fast", "qsa_tile_blocks"]) && want.names.isDisjoint(with: ["qsa_index_pick"]))
        var different = 0, tokens = 0
        for i in 0..<3 {
            for (a, b) in zip(got.picks[i]!, want.picks[i]!) {
                for (x, y) in zip(a, b) { tokens += 1; different += x.subtracting(y).count; #expect(x.count == y.count && x.count <= 16) }
            }
            #expect(try run(halves: true, only: i).out[i] == got.out[i], "sequence \(i) alone")
        }
        #expect(tokens > 400 && different * 20 < tokens, "\(different) of \(tokens) tokens' choices")
    }

    /// q and the output as halves between the launches: nearly the same, each sequence its own bits, and only
    /// where all of a step's sequences are of that class.
    @Test func rowsInHalves() throws {
        let rows = 300, steps: [[(Int, Int)]] = [[(0, 130)], [(1, 100), (0, 90), (2, 64)], [(2, 77)]]
        let x = SharedRowsTests.randoms(rows * 512, 21)
        func run(_ narrow: Bool, only: Int? = nil, steps: [[(Int, Int)]] = steps) throws -> (out: [Int: [[Float]]], names: Set<String>) {
            let l = try Layer(dim: 64, rows: rows, positions: 400, gatedInt4: true), caches = try (0..<3).map { _ in try l.cache(400) }
            #expect(l.s.narrow && caches[0].format == .codes)
            l.s.narrow = narrow
            var start = [0, 0, 0], out: [Int: [[Float]]] = [:]
            for step in steps {
                let parts = step.filter { only == nil || $0.0 == only }
                if parts.isEmpty { continue }
                var xs: [Float] = []
                for (i, t) in parts { let r = (start[i] + i * 31) % 100; xs += x[(r * 512)..<((r + t) * 512)] }
                let y = try l.step(xs, caches, parts, &start, classOf: parts.allSatisfy { $0.1 >= 64 } ? 64 : 24)
                var row = 0
                for (i, t) in parts { out[i, default: []].append(Array(y[(row * 512)..<((row + t) * 512)])); row += t }
            }
            return (out, Set(l.ops.pipelineNames))
        }
        let got = try run(true), want = try run(false)
        #expect(got.names.contains("linear_int8_int4_half") && !want.names.contains("linear_int8_int4_half"))
        for i in 0..<3 {
            for (a, b) in zip(got.out[i]!, want.out[i]!) {
                func size(_ v: [Float]) -> Double { (v.reduce(0.0) { $0 + Double($1 * $1) } / Double(v.count)).squareRoot() }
                // (A few codes of queries and outputs are one more or less.)
                let e = size(zip(a, b).map { $0 - $1 }) / size(b)
                #expect(e > 0 && e < 0.01, "sequence \(i): \(e)")
            }
            #expect(try run(true, only: i).out[i] == got.out[i], "sequence \(i) alone")
        }
        #expect(try !run(true, steps: [[(0, 63)], [(1, 40), (0, 63)]]).names.contains("linear_int8_int4_half"))
    }

    /// While every group fits the budget nothing is scored, and the bits are those of a choice of all of them.
    @Test func allGroupsFit() throws {
        let x = SharedRowsTests.randoms(120 * 64, 5)
        func run(budget: Int) throws -> ([[Float]], Set<String>) {
            let l = try Layer(budget: budget, rows: 120, positions: 300), c = [try l.cache(300)]
            var start = [0], out: [[Float]] = []
            for t in [120, 72, 64] { out.append(try l.step(Array(x[..<(t * 64)]), c, [(0, t)], &start)) }
            return (out, Set(l.ops.pipelineNames))
        }
        let (fits, names) = try run(budget: 256), (crosses, chosen) = try run(budget: 192)
        #expect(names.isDisjoint(with: ["qsa_index_keys", "qsa_index_pick", "qsa_tile_blocks_bits", "qsa_scores_mm"]) && names.contains("qsa_compress_bf16"))
        #expect(chosen.contains("qsa_index_pick"))
        #expect(fits[0] == crosses[0] && fits[1] == crosses[1] && fits[2] != crosses[2])
        // The last chunk again, choosing where there is nothing to leave out: 63 groups of a budget of 64, but not of 64.
        let same = try [true, false].map { all -> [Float] in
            let l = try Layer(budget: all ? 256 : 252, rows: 120, positions: 300), c = [try l.cache(300)]
            var start = [0]
            for t in [120, 72] { _ = try l.step(Array(x[..<(t * 64)]), c, [(0, t)], &start) }
            return try l.step(Array(x[..<(64 * 64)]), c, [(0, 64)], &start)
        }
        #expect(same[0][..<(63 * 64)] == same[1][..<(63 * 64)])
        #expect(same[0][(63 * 64)...] != same[1][(63 * 64)...], "the last token completes the one group too many")
    }
}
