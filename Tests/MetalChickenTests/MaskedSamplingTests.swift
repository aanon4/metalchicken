import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Token masks in the samplers: a masked row gives exactly the token of
/// the same row with its masked logits set to NaN (which the samplers'
/// reference tests cover), only allowed ids come out, and rows without a
/// mask are unchanged.
@Suite struct MaskedSamplingTests {
    /// A mask allowing ids where `allow` is true.
    static func mask(_ n: Int, _ allow: (Int) -> Bool) -> [UInt32] {
        var m = [UInt32](repeating: 0, count: (n + 31) / 32)
        for i in 0..<n where allow(i) { m[i >> 5] |= 1 << UInt32(i & 31) }
        return m
    }

    static func nanned(_ l: [Float], _ m: [UInt32]) -> [Float] {
        l.indices.map { GrammarMatcher.allows(m, $0) ? l[$0] : .nan }
    }

    /// Samples rows (sampled or greedy) on the GPU, each with an optional mask.
    static func gpu(_ rows: [[Float]], params: [SamplingParams?], masks: [[UInt32]?], positions: [Int],
                    threads: Int? = nil) throws -> [Int] {
        let ctx = try MetalContext.accurate()
        let ops = Ops(context: ctx)
        let v = rows[0].count, words = (v + 31) / 32
        let l = try ctx.floatBuffer(rows.flatMap { $0 })
        let n = rows.count
        let next = try ctx.int32Buffer([Int32](repeating: -1, count: n))
        let gen = try ctx.int32Buffer([Int32](repeating: -1, count: n))
        let mb = try ctx.int32Buffer(masks.flatMap { m in (m ?? [UInt32](repeating: 0, count: words)).map { Int32(bitPattern: $0) } })
        try ctx.run { enc in
            var sampled: [SampleRow] = []
            for k in 0..<n {
                let mask = masks[k].map { _ in BufferSlice(mb, offset: k * words * 4) }
                if let p = params[k] {
                    sampled.append(SampleRow(logitsRow: k, params: p, position: positions[k],
                                             nextID: BufferSlice(next, offset: k * 4), generated: BufferSlice(gen),
                                             outIndex: k, mask: mask))
                } else {
                    try ops.argmaxSample(enc, logits: BufferSlice(l, offset: k * v * 4), vocab: v,
                                         nextID: BufferSlice(next, offset: k * 4), generated: BufferSlice(gen),
                                         outIndex: k, mask: mask)
                }
            }
            try ops.sample(enc, logits: BufferSlice(l), vocab: v, rows: sampled, threads: threads)
        }
        let a = (0..<n).map { Int(next.contents().load(fromByteOffset: $0 * 4, as: Int32.self)) }
        let g = (0..<n).map { Int(gen.contents().load(fromByteOffset: $0 * 4, as: Int32.self)) }
        #expect(a == g)
        return a
    }

    static let kinds: [(String, @Sendable (Int, UInt64) -> Bool)] = [
        ("every third", { i, _ in i % 3 == 0 }),
        ("sparse", { i, s in SamplingTests.mix(s ^ UInt64(i)) % 97 == 0 }),
        ("one id", { i, s in i == Int(s % 900) + 50 }),
        ("one word", { i, _ in i >= 64 && i < 96 }),
        ("all", { _, _ in true }),
    ]

    @Test(arguments: [1000, 151_936])
    func masksEqualNaNs(vocab: Int) throws {
        var params: [SamplingParams?] = [nil]
        params += SamplingTests.settings.map { Optional($0) }
        var rows: [[Float]] = [], nanRows: [[Float]] = [], ps: [SamplingParams?] = [], masks: [[UInt32]?] = []
        var positions: [Int] = []
        for (k, kind) in Self.kinds.enumerated() {
            for (j, p) in params.enumerated() {
                let seed = UInt64(vocab + 100 * k + j)
                var l = SamplingTests.logits(vocab, seed: seed)
                let m = Self.mask(vocab) { kind.1($0, seed) }
                // Masked tokens far likelier than every allowed one (a
                // grammar forcing what the model would not say): their
                // weights must not swamp the allowed ones'.
                if k == 1 { for i in l.indices where !GrammarMatcher.allows(m, i) { l[i] += 150 } }
                rows.append(l)
                nanRows.append(Self.nanned(l, m))
                ps.append(p)
                masks.append(m)
                positions.append(k * 31 + j)
            }
        }
        let got = try Self.gpu(rows, params: ps, masks: masks, positions: positions)
        let want = try Self.gpu(nanRows, params: ps, masks: masks.map { _ in nil }, positions: positions)
        #expect(got == want)
        for (k, t) in got.enumerated() {
            #expect(GrammarMatcher.allows(masks[k]!, t), "row \(k): \(t) is masked")
        }
        // Greedy: the best allowed id.
        for (k, p) in ps.enumerated() where p == nil {
            let allowed = rows[k].indices.filter { GrammarMatcher.allows(masks[k]!, $0) && !rows[k][$0].isNaN }
            let best = allowed.max { rows[k][$0] < rows[k][$1] || (rows[k][$0] == rows[k][$1] && $0 > $1) }!
            #expect(got[k] == best)
        }
        // Without masks: the same tokens as before masks existed.
        let plain = try Self.gpu(rows, params: ps, masks: masks.map { _ in nil }, positions: positions)
        let draws = ps.indices.compactMap { k in ps[k].map { (row: k, params: $0, position: positions[k]) } }
        let before = try SamplingTests.gpu(rows, draws)
        #expect(draws.map { plain[$0.row] } == before)
        for (k, p) in ps.enumerated() where p == nil { #expect(plain[k] == argmax(rows[k])) }
    }

    @Test func threadgroupSizeDoesNotMatter() throws {
        let v = 5000
        let rows = (0..<8).map { SamplingTests.logits(v, seed: UInt64(70 + $0)) }
        let masks: [[UInt32]?] = rows.indices.map { k in Self.mask(v) { $0 % (k + 2) == 1 } }
        let ps: [SamplingParams?] = rows.indices.map { SamplingTests.settings[$0 % SamplingTests.settings.count] }
        let ref = try Self.gpu(rows, params: ps, masks: masks, positions: Array(rows.indices))
        for t in [32, 64, 256] {
            #expect(try Self.gpu(rows, params: ps, masks: masks, positions: Array(rows.indices), threads: t) == ref)
        }
    }
}
