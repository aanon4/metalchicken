import Foundation
import Metal
import Testing
@testable import MetalChicken

/// `sample_tokens` against a CPU reference (double precision, sorting):
/// same cut-offs as transformers' warpers, same Gumbel-max draw from the
/// same counter-based generator; token frequencies follow the filtered
/// softmax; the threadgroup size never changes a token.
@Suite struct SamplingTests {
    static func mix(_ x: UInt64) -> UInt64 {
        var z = x &+ 0x9e37_79b9_7f4a_7c15
        z = (z ^ (z >> 30)) &* 0xbf58_476d_1ce4_e5b9
        z = (z ^ (z >> 27)) &* 0x94d0_49bb_1331_11eb
        return z ^ (z >> 31)
    }

    /// Normal-ish logits from a fixed generator, with some ties and NaNs.
    static func logits(_ n: Int, seed: UInt64, scale: Float = 3) -> [Float] {
        var s = seed
        var v = (0..<n).map { _ -> Float in
            s = mix(s)
            let a = Double(s >> 11) / Double(1 << 53)
            s = mix(s)
            let b = Double(s >> 11) / Double(1 << 53)
            return Float(sqrt(-2 * log(max(a, 1e-300))) * cos(2 * .pi * b)) * scale
        }
        if n > 20 {
            v[3] = v[5]          // ties
            v[n - 1] = v[5]
            v[7] = .nan          // a NaN never becomes a token
        }
        return v
    }

    /// The kept tokens: temperature, then top-k, then top-p, ties at each
    /// cut-off kept.
    static func kept(_ l: [Float], _ p: SamplingParams, topP: Double? = nil) -> [Int] {
        var keep = l.indices.filter { !l[$0].isNaN }
        let m = Double(keep.map { l[$0] }.max()!)
        if p.topK > 0 && p.topK < keep.count {
            let kth = keep.map { l[$0] }.sorted(by: >)[p.topK - 1]
            keep = keep.filter { l[$0] >= kth }
        }
        let share = topP ?? Double(p.topP)
        if share < 1 {
            let w = { (i: Int) in exp((Double(l[i]) - m) / Double(p.temperature)) }
            let total = keep.reduce(0) { $0 + w($1) }
            var mass = 0.0, cut = -Float.infinity
            for i in keep.sorted(by: { l[$0] > l[$1] }) {
                mass += w(i)
                cut = l[i]
                if mass >= share * total { break }
            }
            keep = keep.filter { l[$0] >= cut }
        }
        return keep
    }

    /// The reference draw over `keep`, and the gap between its two best
    /// scores (a float GPU may pick differently only when tiny).
    static func draw(_ l: [Float], _ keep: [Int], _ p: SamplingParams, position: Int) -> (token: Int, gap: Double) {
        let m = Double(l.filter { !$0.isNaN }.max()!)
        let invT = Double(1 / p.temperature)
        let row = mix(mix(p.seed) ^ UInt64(position))
        var scored = keep.map { i -> (Double, Int) in
            let u = (Double(mix(row ^ UInt64(i)) >> 40) + 0.5) / 16_777_216
            return ((Double(l[i]) - m) * invT - log(-log(u)), i)
        }
        scored.sort { $0.0 > $1.0 || ($0.0 == $1.0 && $0.1 < $1.1) }
        return (scored[0].1, scored.count > 1 ? scored[0].0 - scored[1].0 : .infinity)
    }

    /// Samples each (logits row, params, position) on the GPU in one dispatch.
    static func gpu(_ rows: [[Float]], _ draws: [(row: Int, params: SamplingParams, position: Int)],
                    threads: Int? = nil) throws -> [Int] {
        let ctx = try MetalContext.accurate()
        let ops = Ops(context: ctx)
        let l = try ctx.floatBuffer(rows.flatMap { $0 })
        let next = try ctx.int32Buffer([Int32](repeating: -1, count: draws.count))
        let gen = try ctx.int32Buffer([Int32](repeating: -1, count: draws.count))
        try ctx.run { enc in
            try ops.sample(enc, logits: BufferSlice(l), vocab: rows[0].count, rows: draws.enumerated().map { k, d in
                SampleRow(logitsRow: d.row, params: d.params, position: d.position,
                          nextID: BufferSlice(next, offset: k * 4), generated: BufferSlice(gen), outIndex: k)
            }, threads: threads)
        }
        let n = (0..<draws.count).map { Int(next.contents().load(fromByteOffset: $0 * 4, as: Int32.self)) }
        let g = (0..<draws.count).map { Int(gen.contents().load(fromByteOffset: $0 * 4, as: Int32.self)) }
        #expect(n == g)
        return n
    }

    static let settings: [SamplingParams] = [
        .init(temperature: 1, seed: 1),
        .init(temperature: 0.7, topK: 50, seed: 2),
        .init(temperature: 1.3, topP: 0.9, seed: 3),
        .init(temperature: 0.8, topK: 40, topP: 0.95, seed: 4),
        .init(temperature: 0.6, topP: 0.5, seed: 5),
        .init(temperature: 2, topK: 1, seed: 6),
        .init(temperature: 1, topK: 3, seed: 0xdead_beef_cafe_f00d),
    ]

    @Test(arguments: [1000, 151_936])
    func matchesReference(vocab: Int) throws {
        let rows = (0..<2).map { Self.logits(vocab, seed: UInt64(vocab + $0)) }
        let positions = vocab > 10_000 ? 24 : 150
        var draws: [(row: Int, params: SamplingParams, position: Int)] = []
        for p in Self.settings { for pos in 0..<positions { draws.append((pos % 2, p, pos * 37 + 5)) } }
        let got = try Self.gpu(rows, draws)
        var close = 0
        for (d, tok) in zip(draws, got) {
            let l = rows[d.row]
            let keep = Self.kept(l, d.params)
            // Skip a top-p cut-off within rounding of a token's mass.
            if d.params.topP < 1 {
                let lo = Self.kept(l, d.params, topP: Double(d.params.topP) * (1 - 1e-5))
                let hi = Self.kept(l, d.params, topP: min(1, Double(d.params.topP) * (1 + 1e-5)))
                guard lo == hi else { continue }
            }
            #expect(Set(keep).contains(tok), "\(d.params) position \(d.position): \(tok) not kept")
            let (want, gap) = Self.draw(l, keep, d.params, position: d.position)
            if gap < 1e-4 { close += 1; continue }
            #expect(tok == want, "\(d.params) position \(d.position): gap \(gap)")
            if d.params.topK == 1 { #expect(tok == argmax(l)) }
        }
        #expect(close <= draws.count / 100)
    }

    /// A row's token does not depend on the other rows of its dispatch.
    @Test func otherRowsDoNotMatter() throws {
        let rows = [Self.logits(5000, seed: 9), Self.logits(5000, seed: 10)]
        let draws = Self.settings.flatMap { p in (0..<10).map { (row: $0 % 2, params: p, position: $0) } }
        let together = try Self.gpu(rows, draws)
        let alone = try draws.map { try Self.gpu(rows, [$0])[0] }
        #expect(together == alone)
        #expect(try Self.gpu(rows, draws.reversed()) == together.reversed())
    }

    @Test func threadgroupSizeDoesNotMatter() throws {
        let rows = [Self.logits(5000, seed: 9)]
        let draws = Self.settings.flatMap { p in (0..<10).map { (row: 0, params: p, position: $0) } }
        let base = try Self.gpu(rows, draws)
        for t in [32, 64, 128, 256, 512] { #expect(try Self.gpu(rows, draws, threads: t) == base, "threads \(t)") }
    }

    /// Token frequencies over many positions follow the kept tokens' softmax.
    @Test func frequenciesFollowTheDistribution() throws {
        let l: [Float] = [2, 1, 0.5, 0, -1, -3, 1, -0.0]
        for p in [SamplingParams(temperature: 1, seed: 11), .init(temperature: 0.5, topK: 3, seed: 12),
                  .init(temperature: 1.5, topP: 0.8, seed: 13)] {
            let n = 40_000
            let got = try Self.gpu([l], (0..<n).map { (0, p, $0) })
            let keep = Self.kept(l, p)
            let m = Double(l.max()!)
            let w = l.map { exp((Double($0) - m) / Double(p.temperature)) }
            let total = keep.reduce(0) { $0 + w[$1] }
            var counts = [Int](repeating: 0, count: l.count)
            for t in got { counts[t] += 1 }
            for i in l.indices {
                let want = keep.contains(i) ? w[i] / total : 0
                let seen = Double(counts[i]) / Double(n)
                // ~5 standard deviations of a binomial share.
                #expect(abs(seen - want) <= 5 * sqrt(max(want * (1 - want), 1e-9) / Double(n)) + 1e-9,
                        "\(p) token \(i): \(seen) vs \(want)")
            }
        }
    }

    @Test func seedsAndPositionsChangeDraws() throws {
        let rows = [Self.logits(1000, seed: 21, scale: 0.5)]
        let a = try Self.gpu(rows, (0..<64).map { (0, SamplingParams(seed: 1), $0) })
        let b = try Self.gpu(rows, (0..<64).map { (0, SamplingParams(seed: 2), $0) })
        let again = try Self.gpu(rows, (0..<64).map { (0, SamplingParams(seed: 1), $0) })
        #expect(a == again)
        #expect(zip(a, b).filter { $0 != $1 }.count > 50)
        #expect(Set(a).count > 40)
    }

    /// On real models: sampled generation does not depend on how many steps
    /// are queued ahead, differs by seed, and top-k 1 is greedy.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func generationIsReproducible(_ m: ReferenceHarnessTests.Model) throws {
        let model = try SchedulerTests.model(m)
        let prompt = SchedulerTests.prompt(try ReferenceFixture(m.name).inputIDs, 0, 11)
        func run(_ p: SamplingParams?, window: Int) throws -> [Int] {
            let s = try model.makeSession(maxContext: 64, maxWindow: 3)
            return try s.generate(prompt: prompt, maxNewTokens: 24, sampling: p, stopAtEOS: false, window: window)
        }
        let p = SamplingParams(temperature: 1.1, topP: 0.95, seed: 2024)
        let base = try run(p, window: 1)
        for w in [2, 3] { #expect(try run(p, window: w) == base, "window \(w)") }
        var q = p
        q.seed = 2025
        #expect(try run(q, window: 2) != base)
        #expect(try run(.init(temperature: 3, topK: 1, seed: 5), window: 2) == (try run(nil, window: 2)))
    }

    /// Rows spread over the GPU's cores (`performance.sampleSplitFrom`) give
    /// exactly the one-threadgroup sampler's tokens: every setting alone and
    /// together in one dispatch, masks, a padded row stride, rows of NaNs.
    @Test(arguments: [40, 1000, 1025, 151_936]) func splitGivesTheSameTokens(vocab: Int) throws {
        let stride = vocab + 24
        let rows = (0..<3).map { Self.logits(vocab, seed: UInt64(vocab + $0)) } + [[Float](repeating: .nan, count: vocab)]
        let flat = rows.flatMap { $0 + [Float](repeating: 1e9, count: stride - vocab) }
        let mask = MaskedSamplingTests.mask(vocab) { $0 % 3 == 1 }
        var draws: [(row: Int, params: SamplingParams, position: Int, masked: Bool)] = []
        for (k, p) in (Self.settings + [.init(temperature: 1, topK: vocab, topP: 0.7, seed: 8)]).enumerated() {
            for pos in 0..<8 { draws.append(((pos + k) % 4, p, pos * 11, pos % 3 == 0)) }
        }
        func run(_ from: Int, _ groups: [[Int]]) throws -> [Int32] {
            var t = KernelTuning.defaults
            t.performance.sampleSplitFrom = from
            let ctx = try MetalContext(tuning: t), ops = Ops(context: ctx)
            let l = try ctx.floatBuffer(flat), m = try ctx.int32Buffer(mask.map { Int32(bitPattern: $0) })
            let next = try ctx.int32Buffer([Int32](repeating: -1, count: draws.count))
            let gen = try ctx.int32Buffer([Int32](repeating: -1, count: draws.count))
            try ctx.run { enc in
                for g in groups {
                    try ops.sample(enc, logits: BufferSlice(l), vocab: vocab, stride: stride, rows: g.map { k in
                        let d = draws[k]
                        return SampleRow(logitsRow: d.row, params: d.params, position: d.position,
                                         nextID: BufferSlice(next, offset: k * 4), generated: BufferSlice(gen), outIndex: k,
                                         mask: d.masked ? BufferSlice(m) : nil)
                    })
                }
            }
            func ints(_ b: any MTLBuffer) -> [Int32] { (0..<draws.count).map { b.contents().load(fromByteOffset: $0 * 4, as: Int32.self) } }
            #expect(ints(next) == ints(gen))
            return ints(gen)
        }
        let all = [Array(draws.indices)], alone = draws.indices.map { [$0] }
        let expected = try run(0, all)
        #expect(Set(expected).count > 5)
        #expect(try run(1, all) == expected)
        #expect(try run(1, alone) == expected)
        #expect(try run(vocab + 1, all) == expected)
    }
}
