import Foundation
import Metal
import Testing
@testable import MetalChicken

/// attention/split (split-key indexed attention) against attention/attention_ref.metal's
/// qsa_attention on random caches, queries and group selections.
@Suite struct FastIndexedAttentionTests {
    struct Shape {
        var heads, kvHeads, headDim: Int
        var ratio: Int?          // indexer group size; nil: no indexer
        var window: Int? = nil   // sliding window
        var sinks = false        // a softmax sink logit per head (gpt-oss)
        var sinkOffset: Float = 0  // added to every sink
    }

    /// Sink logits per head: around and above typical scores, so they matter.
    static func sinkValues(_ sh: Shape) -> [Float] {
        (0..<sh.heads).map { Float($0 % 5) - 1.5 + 0.37 * Float($0 % 3) + sh.sinkOffset }
    }

    /// Selection flag of complete group g for the token at position `pos`:
    /// a fixed pattern (independent of chunking) with whole runs of
    /// unselected groups, so some key blocks are entirely masked.
    static func selected(pos: Int, group g: Int) -> Bool {
        if (g / 8) % 3 == 1 { return false }             // runs of 8 groups masked for everyone
        return (pos * 31 + g * 17) % 5 != 0
    }

    /// Attention output for `positions` tokens, run in `chunks`.
    /// `matrixRows`: the smallest chunk computed on the matrix kernel
    /// (default 16; .max: split kernel only).
    /// `cache`: the caches' format; `.roundedF32` holds the BF16-rounded
    /// values in float32 (what a BF16 cache's loads give).
    enum CacheFormat { case f32, bf16, roundedF32 }

    static func run(_ sh: Shape, positions: Int, chunks: [Int], fast: Bool, splitTokens: Int? = nil,
                    simdgroups: Int? = nil, minThreadgroups: Int? = nil, matrixRows: Int? = nil,
                    cache: CacheFormat = .f32, whole: Int = 0, wholeTokens: Int? = nil, picked: Bool = false,
                    selected: (Int, Int) -> Bool = { selected(pos: $0, group: $1) }) throws -> [Float] {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        ops.decodeKernels = .fast    // StepAttentionTests has the others
        ops.matmulMinRows = matrixRows ?? 16   // whatever this chip's tuning says
        ops.attentionWholeFrom = whole
        ops.attentionPickedFrom = picked ? 1 : 0
        let spec = AttentionSpec(numHeads: sh.heads, numKVHeads: sh.kvHeads, headDim: sh.headDim,
                                        softmaxScale: 1 / Float(sh.headDim).squareRoot(), outputGate: false,
                                        slidingWindow: sh.window, sinks: sh.sinks, rope: nil, indexer: nil)
        let sinks = sh.sinks ? try ctx.floatBuffer(sinkValues(sh)) : nil
        let maxChunk = chunks.max()!
        let scratch = try AttentionScratch(context: ctx, spec: spec, maxTokens: maxChunk,
                                                  maxPositions: positions, splitTokens: splitTokens)
        scratch.kernels = fast ? .fast : .reference
        scratch.wholeTokens = wholeTokens
        if picked { scratch.picks = try ctx.floatBuffer(count: (maxChunk / 32 + 1) * Ops.wholePickWords(keys: positions + 64)) }
        if let simdgroups { scratch.splitSimdgroups = simdgroups }
        if let minThreadgroups { scratch.splitMinThreadgroups = minThreadgroups }
        let (kv, vv, qAll) = inputs(sh, positions: positions)
        let qRow = sh.heads * sh.headDim
        func buffer(_ a: [Float]) throws -> MTLBuffer {
            switch cache {
            case .f32: return try ctx.floatBuffer(a)
            case .roundedF32: return try ctx.floatBuffer(a.map { Float(bitPattern: UInt32(Self.bf16Round($0)) << 16) })
            case .bf16:
                let u = a.map(Self.bf16Round)
                return try #require(ctx.device.makeBuffer(bytes: u, length: u.count * 2, options: .storageModeShared))
            }
        }
        let keys = try buffer(kv), values = try buffer(vv)
        let q = try ctx.floatBuffer(count: maxChunk * qRow)
        let out = try ctx.floatBuffer(count: maxChunk * qRow)
        let maxGroups = max(positions / (sh.ratio ?? 1), 1)
        let sel = try #require(ctx.device.makeBuffer(length: maxChunk * maxGroups, options: .storageModeShared))
        var result: [Float] = []
        var start = 0
        for n in chunks {
            precondition(start + n <= positions)
            qAll[(start * qRow)..<((start + n) * qRow)].withUnsafeBytes {
                q.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count)
            }
            var groups = 0
            if let r = sh.ratio {
                groups = (start + n) / r
                let p = sel.contents().bindMemory(to: UInt8.self, capacity: maxChunk * maxGroups)
                for t in 0..<n { for g in 0..<groups { p[t * groups + g] = selected(start + t, g) ? 1 : 0 } }
            }
            if picked {     // what it leaves out must not be read
                memset(scratch.partO!.contents(), 0xff, scratch.partO!.length)
                memset(scratch.picks!.contents(), 0, scratch.picks!.length)
            }
            try ctx.run { enc in
                try ops.qsaAttention(enc, q: BufferSlice(q), keys: keys, values: values,
                                     selected: sh.ratio == nil ? nil : sel, out: out, tokens: n, start: start,
                                     spec: spec, ratio: sh.ratio ?? 1, groups: groups, scratch: scratch,
                                     sinks: sinks, bf16: cache == .bf16)
            }
            if picked { #expect(scratch.picks!.contents().load(as: UInt32.self) > 0, "the picking kernels did not run") }
            result += out.floats(count: n * qRow)
            start += n
        }
        return result
    }

    /// float32 to bfloat16 bits, rounded to nearest even (as bf16_round).
    static func bf16Round(_ x: Float) -> UInt16 {
        let u = x.bitPattern
        if x.isNaN { return UInt16(truncatingIfNeeded: (u >> 16) | 0x40) }
        return UInt16(truncatingIfNeeded: (u &+ 0x7FFF &+ ((u >> 16) & 1)) >> 16)
    }

    /// Every kernel (reference, decode / split, matrix) on a BF16 cache gives
    /// exactly its bits on a float32 cache of the rounded values, for decode,
    /// prefill and mixed chunks; and stays close to the float32 cache.
    @Test(arguments: shapes.indices)
    func bf16CacheReadsAsRoundedFloats(_ i: Int) throws {
        let sh = Self.shapes[i], n = 140
        for (chunks, fast, rows) in [([n], false, nil), ([n], true, Int.max), ([n], true, nil),
                                     ([70, 1, 1, 52, 16], true, nil)] as [([Int], Bool, Int?)] {
            let bf = try Self.run(sh, positions: n, chunks: chunks, fast: fast, matrixRows: rows, cache: .bf16)
            let rounded = try Self.run(sh, positions: n, chunks: chunks, fast: fast, matrixRows: rows, cache: .roundedF32)
            #expect(bf.map(\.bitPattern) == rounded.map(\.bitPattern), "shape \(i) chunks \(chunks) fast \(fast)")
            let f32 = try Self.run(sh, positions: n, chunks: chunks, fast: fast, matrixRows: rows)
            expectClose(bf, f32, atol: 3e-2, rtol: 3e-2, "shape \(i): BF16 rounding only")
            #expect(bf != f32, "the values were rounded")
        }
    }

    /// scatter_rows_bf16 (what fills a BF16 cache) rounds to nearest, ties
    /// to even, as bf16Round: halfway cases both ways, values just off
    /// halfway, signs, subnormals, infinities and NaN (kept a NaN).
    @Test func scatterRoundsToNearestEven() throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        var bits: [UInt32] = [0x3F80_8000, 0x3F81_8000, 0x3F80_8001, 0x3F80_7FFF, 0xBF80_8000, 0xBF81_8000,
                              0x0000_8000, 0x0001_8000, 0x7F7F_FFFF, 0x7F80_0000, 0xFF80_0000, 0x7FC0_0000,
                              0x7F80_0001, 0x0000_0000, 0x8000_0000, 0x3F7F_FFFF]
        var rng = SplitMix(seed: 5)
        while bits.count < 4 * 64 { bits.append(UInt32(truncatingIfNeeded: rng.next())) }
        let x = bits.map { Float(bitPattern: $0) }
        let src = try ctx.floatBuffer(x)
        let dst = try #require(ctx.device.makeBuffer(length: x.count * 2, options: .storageModeShared))
        try ctx.run { enc in
            try ops.scatterRows(enc, BufferSlice(src), width: 64, rows: 4,
                                targets: [(0, 1, BufferSlice(dst, offset: 3 * 128)), (1, 3, BufferSlice(dst))], bf16: true)
        }
        let got = Array(UnsafeBufferPointer(start: dst.contents().bindMemory(to: UInt16.self, capacity: x.count),
                                            count: x.count))
        let want = Array(x[64...].map(Self.bf16Round)) + x[..<64].map(Self.bf16Round)
        for i in 0..<x.count where got[i] != want[i] {
            let isNaN = Float(bitPattern: UInt32(got[i]) << 16).isNaN
            #expect(isNaN && Float(bitPattern: UInt32(want[i]) << 16).isNaN, "element \(i): \(got[i]) vs \(want[i])")
        }
        #expect(got[3 * 64 + 0] == 0x3F80 && got[3 * 64 + 1] == 0x3F82 && got[3 * 64 + 2] == 0x3F81
                && got[3 * 64 + 3] == 0x3F80, "ties to even, off-halfway to nearest")
    }

    /// Long contexts (tokens past 1024 positions: the merge sums blocks in
    /// several subsets) against the reference kernel, float and BF16
    /// caches, with a window and sinks; the merge's bits do not depend on
    /// how many tokens a step holds.
    @Test(arguments: [Shape(heads: 8, kvHeads: 2, headDim: 64, ratio: nil),
                      Shape(heads: 6, kvHeads: 2, headDim: 40, ratio: 3),
                      Shape(heads: 4, kvHeads: 2, headDim: 128, ratio: nil, window: 1100, sinks: true)])
    func longContextMatchesReference(_ sh: Shape) throws {
        let n = 1500, prompt = 1480
        let chunks = [prompt] + Array(repeating: 1, count: n - prompt)
        for cache in [CacheFormat.f32, .bf16] {
            let ref = try Self.run(sh, positions: n, chunks: [n], fast: false, cache: cache)
            let fast = try Self.run(sh, positions: n, chunks: chunks, fast: true, cache: cache)
            let tail = (prompt * sh.heads * sh.headDim)...
            expectClose(Array(fast[tail]), Array(ref[tail]), atol: 2e-5, rtol: 1e-4, "\(cache)")
            let together = try Self.run(sh, positions: n, chunks: [prompt, n - prompt], fast: true, matrixRows: .max,
                                        cache: cache)
            #expect(Array(together[tail]) == Array(fast[tail]), "\(cache): tokens per step")
        }
    }

    /// Random caches (padded to whole key blocks with random rows: the
    /// matrix kernel reads, then masks, them) and queries.
    static func inputs(_ sh: Shape, positions: Int) -> (keys: [Float], values: [Float], q: [Float]) {
        var rng = SplitMix(seed: 11)
        let row = sh.kvHeads * sh.headDim, qRow = sh.heads * sh.headDim
        let padded = AttentionCache.paddedPositions(positions)
        let keys = (0..<(padded * row)).map { _ in 2 * Float(rng.normal()) }
        let values = (0..<(padded * row)).map { _ in Float(rng.normal()) }
        let q = (0..<(positions * qRow)).map { _ in Float(rng.normal()) }
        return (keys, values, q)
    }

    /// Plain attention in double precision (no indexer): each token sees
    /// positions p - window < j <= p, as transformers' sliding mask; a
    /// sink adds exp(sink) to the softmax denominator only.
    static func oracle(_ sh: Shape, positions: Int) -> [Float] {
        let (k, v, q) = inputs(sh, positions: positions)
        let sinks = sinkValues(sh)
        let hd = sh.headDim, row = sh.kvHeads * hd, per = sh.heads / sh.kvHeads
        let scale = Double(1 / Float(hd).squareRoot())
        var out = [Float](repeating: 0, count: positions * sh.heads * hd)
        for p in 0..<positions {
            let lo = sh.window.map { max(0, p - $0 + 1) } ?? 0
            for h in 0..<sh.heads {
                let kvh = h / per
                let qh = (p * sh.heads + h) * hd
                let s = (lo...p).map { j -> Double in
                    (0..<hd).reduce(0.0) { $0 + Double(q[qh + $1]) * Double(k[j * row + kvh * hd + $1]) } * scale
                }
                let m = max(s.max()!, sh.sinks ? Double(sinks[h]) : -.infinity)
                let e = s.map { exp($0 - m) }
                let z = e.reduce(0, +) + (sh.sinks ? exp(Double(sinks[h]) - m) : 0)
                for d in 0..<hd {
                    var acc = 0.0
                    for (i, j) in (lo...p).enumerated() { acc += e[i] * Double(v[j * row + kvh * hd + d]) }
                    out[qh + d] = Float(acc / z)
                }
            }
        }
        return out
    }

    /// Sliding windows on every kernel: reference, split (decode-sized
    /// chunks), matrix (prefill chunks) against the double-precision
    /// oracle; a window covering every position changes nothing.
    @Test(arguments: [Shape(heads: 4, kvHeads: 2, headDim: 64, ratio: nil, window: 70),
                      Shape(heads: 6, kvHeads: 2, headDim: 40, ratio: nil, window: 5),
                      Shape(heads: 8, kvHeads: 1, headDim: 32, ratio: nil, window: 64)])
    func slidingWindowMatchesOracle(_ sh: Shape) throws {
        let n = 200
        let want = Self.oracle(sh, positions: n)
        let ref = try Self.run(sh, positions: n, chunks: [n], fast: false)
        expectClose(ref, want, atol: 2e-5, rtol: 1e-4, "reference, window \(sh.window!)")
        let split = try Self.run(sh, positions: n, chunks: [n], fast: true, matrixRows: .max)
        expectClose(split, want, atol: 2e-5, rtol: 1e-4, "split, window \(sh.window!)")
        let matrix = try Self.run(sh, positions: n, chunks: [n], fast: true)
        expectClose(matrix, want, atol: 2e-5, rtol: 1e-4, "matrix, window \(sh.window!)")
        // Chunkings and pass sizes do not change a bit.
        #expect(try Self.run(sh, positions: n, chunks: [65, 1, 63, 71], fast: true, splitTokens: 3,
                             matrixRows: .max) == split)
        #expect(try Self.run(sh, positions: n, chunks: Array(repeating: 1, count: n), fast: true) == split)
        #expect(try Self.run(sh, positions: n, chunks: [65, 16, 48, 71], fast: true, splitTokens: 5) == matrix)
        var wide = sh
        wide.window = n
        var none = sh
        none.window = nil
        #expect(try Self.run(wide, positions: n, chunks: [n], fast: true) == Self.run(none, positions: n, chunks: [n], fast: true))
        #expect(try Self.run(wide, positions: n, chunks: [n], fast: false) == Self.run(none, positions: n, chunks: [n], fast: false))
    }

    /// Sinks on every kernel (with and without a window) against the
    /// oracle; chunkings and pass sizes still change no bit.
    @Test(arguments: [Shape(heads: 8, kvHeads: 2, headDim: 64, ratio: nil, window: nil, sinks: true),
                      Shape(heads: 8, kvHeads: 2, headDim: 64, ratio: nil, window: 70, sinks: true),
                      Shape(heads: 6, kvHeads: 2, headDim: 40, ratio: nil, window: 5, sinks: true),
                      // Sinks of ~100 dominate: outputs ~0, never NaN or inf. (Leaving the
                      // sink out of the merge's maximum is not detectable: it overflows only
                      // when the true output is below float precision.)
                      Shape(heads: 8, kvHeads: 2, headDim: 64, ratio: nil, window: 70, sinks: true, sinkOffset: 100)])
    func sinksMatchOracle(_ sh: Shape) throws {
        let n = 150
        let want = Self.oracle(sh, positions: n)
        var plain = sh
        plain.sinks = false
        let without = Self.oracle(plain, positions: n)
        #expect(zip(want, without).map { abs($0 - $1) }.max()! > 1e-2, "sinks should change the result")
        let ref = try Self.run(sh, positions: n, chunks: [n], fast: false)
        expectClose(ref, want, atol: 2e-5, rtol: 1e-4, "reference, sinks")
        let split = try Self.run(sh, positions: n, chunks: [n], fast: true, matrixRows: .max)
        expectClose(split, want, atol: 2e-5, rtol: 1e-4, "split, sinks")
        let matrix = try Self.run(sh, positions: n, chunks: [n], fast: true)
        expectClose(matrix, want, atol: 2e-5, rtol: 1e-4, "matrix, sinks")
        #expect(try Self.run(sh, positions: n, chunks: [65, 1, 63, 21], fast: true, splitTokens: 3,
                             matrixRows: .max) == split)
        #expect(try Self.run(sh, positions: n, chunks: [65, 16, 48, 21], fast: true, splitTokens: 5) == matrix)
    }

    static let shapes: [Shape] = [
        Shape(heads: 16, kvHeads: 2, headDim: 256, ratio: 4),    // Qwen4
        Shape(heads: 6, kvHeads: 2, headDim: 40, ratio: 3),      // dims not a multiple of 32
        Shape(heads: 4, kvHeads: 4, headDim: 64, ratio: nil),    // no indexer, MHA
        Shape(heads: 32, kvHeads: 1, headDim: 72, ratio: 2),     // 32 query heads per KV head
    ]

    /// Fast matches the reference, for prefill, decode and mixed chunks,
    /// over several key blocks with masked runs.
    @Test(arguments: shapes.indices)
    func matchesReference(_ i: Int) throws {
        let sh = Self.shapes[i], n = 300
        let ref = try Self.run(sh, positions: n, chunks: [n], fast: false)
        for chunks in [[n], [130, 1, 1, 64, 104], [200] + Array(repeating: 1, count: 100)] {
            let fast = try Self.run(sh, positions: n, chunks: chunks, fast: true)
            #expect(ref.contains { $0 != 0 })
            expectClose(fast, ref, atol: 2e-5, rtol: 1e-4, "shape \(i) chunks \(chunks.prefix(3))")
        }
    }

    /// Fast matches the reference on the split kernel alone too (prefill
    /// chunks computed as decode would).
    @Test(arguments: shapes.indices)
    func splitMatchesReference(_ i: Int) throws {
        let sh = Self.shapes[i], n = 300
        let ref = try Self.run(sh, positions: n, chunks: [n], fast: false)
        let fast = try Self.run(sh, positions: n, chunks: [n], fast: true, matrixRows: .max)
        expectClose(fast, ref, atol: 2e-5, rtol: 1e-4, "shape \(i)")
    }

    /// Each token's result does not depend on the chunking, on how many
    /// tokens share a pass of the partials scratch, or on the threadgroup
    /// size, for each kernel: the split kernel (every chunk size) and the
    /// prefill matrix kernel (chunks of at least matmulMinRows).
    @Test(arguments: shapes.indices)
    func chunkingIsBitIdentical(_ i: Int) throws {
        let sh = Self.shapes[i], n = 200
        let split = try Self.run(sh, positions: n, chunks: [n], fast: true, matrixRows: .max)
        #expect(try Self.run(sh, positions: n, chunks: [n], fast: true, splitTokens: 7, matrixRows: .max) == split)
        #expect(try Self.run(sh, positions: n, chunks: [65, 1, 63, 71], fast: true, splitTokens: 3,
                             matrixRows: .max) == split)
        #expect(try Self.run(sh, positions: n, chunks: Array(repeating: 1, count: n), fast: true) == split)
        // Any number of simdgroups, and of threadgroups per KV head (head groups:
        // none, every query head its own, a range of heads each).
        #expect(try Self.run(sh, positions: n, chunks: [n], fast: true, minThreadgroups: 1, matrixRows: .max) == split)
        #expect(try Self.run(sh, positions: n, chunks: [n], fast: true, minThreadgroups: 1 << 20, matrixRows: .max) == split)
        #expect(try Self.run(sh, positions: n, chunks: [1, 1, 198], fast: true, simdgroups: 5, minThreadgroups: 3 * sh.kvHeads,
                             matrixRows: .max) == split)
        #expect(try Self.run(sh, positions: n, chunks: [n], fast: true, simdgroups: 1, matrixRows: .max) == split)
        #expect(try Self.run(sh, positions: n, chunks: [n], fast: true, simdgroups: 3, matrixRows: .max) == split)
        #expect(try Self.run(sh, positions: n, chunks: [n], fast: true, simdgroups: 32, matrixRows: .max) == split)

        let matrix = try Self.run(sh, positions: n, chunks: [n], fast: true)
        #expect(matrix != split)   // the matrix kernel really ran
        #expect(try Self.run(sh, positions: n, chunks: [n], fast: true, splitTokens: 5) == matrix)
        #expect(try Self.run(sh, positions: n, chunks: [65, 16, 48, 71], fast: true, splitTokens: 3) == matrix)
        #expect(try Self.run(sh, positions: n, chunks: [17, 183], fast: true) == matrix)
    }
}
