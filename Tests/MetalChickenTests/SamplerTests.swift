import Foundation
import Metal
import Testing
@testable import MetalChicken

@Suite struct SamplerTests {
    static func gpuArgmax(_ v: [Float]) throws -> Int {
        let ctx = try MetalContext.accurate()
        let ops = Ops(context: ctx)
        let l = try ctx.floatBuffer(v), next = try ctx.int32Buffer([-1]), gen = try ctx.int32Buffer([-1, -1, -1])
        try ctx.run { enc in
            try ops.argmaxSample(enc, logits: BufferSlice(l), vocab: v.count, nextID: BufferSlice(next),
                                 generated: BufferSlice(gen), outIndex: 2)
        }
        let n = Int(next.contents().load(as: Int32.self))
        let g = Int(gen.contents().load(fromByteOffset: 8, as: Int32.self))
        #expect(n == g)
        #expect(gen.contents().load(as: Int32.self) == -1)   // other slots untouched
        return n
    }

    @Test(arguments: [1, 31, 1000, 1024, 1025, 163_840])
    func matchesCPUOnRandomLogits(vocab: Int) throws {
        var rng = SystemRandomNumberGenerator()
        let v = (0..<vocab).map { _ in Float.random(in: -20...20, using: &rng) }
        #expect(try Self.gpuArgmax(v) == argmax(v))
    }

    @Test func tiesGoToLowestIndex() throws {
        var v = [Float](repeating: 0, count: 163_840)
        for i in [163_000, 99_999, 40_001, 70_000] { v[i] = 5 }
        #expect(try Self.gpuArgmax(v) == 40_001)
        #expect(try Self.gpuArgmax([Float](repeating: 1, count: 4096)) == 0)
    }

    @Test func nanNeverWins() throws {
        var v = [Float](repeating: -3, count: 5000)
        v[10] = .nan; v[4000] = -1
        #expect(try Self.gpuArgmax(v) == 4000)
        #expect(argmax(v) == 4000)
        #expect(try Self.gpuArgmax([Float](repeating: .nan, count: 64)) == 0)
    }

    /// All rows in one launch over the GPU's cores (core/argmax_split) choose
    /// what one core chooses for each: ties, NaNs, infinities, masks, padded
    /// rows, more rows than one launch takes, best ids at the edges of a run.
    @Test(arguments: [1, 3, 33, 1000, 1025, 4097, 151_936]) func splitGivesTheSameTokens(vocab: Int) throws {
        let stride = vocab + 7, count = vocab > 100_000 ? 24 : 150
        var rng = SystemRandomNumberGenerator()
        let run = (vocab + 1023) / 1024 * 32
        let rows: [[Float]] = (0..<count).map { k in
            var v = (0..<vocab).map { _ in Float(Int.random(in: -40...(k % 3 == 0 ? 3 : 40_000), using: &rng)) }
            switch k % 8 {
            case 0: v = [Float](repeating: .nan, count: vocab); if k > 0 { v[vocab / 2] = -.infinity }
            case 1: v = [Float](repeating: -.infinity, count: vocab)
            case 2: for i in Swift.stride(from: 0, to: vocab, by: 3) { v[i] = .nan }
            case 3: v[min(vocab - 1, k * run)] = 1e6; v[vocab - 1] = 1e6
            case 4: v[vocab - 1] = 1e6
            case 5: v[min(vocab - 1, max(k * run - 1, 0))] = .infinity
            case 6: v = v.map { $0 > 0 ? 0 : -0.0 }
            default: break
            }
            return v
        }
        let masks: [[UInt32]?] = (0..<count).map { k in
            k % 5 < 2 ? nil : k % 5 == 4 ? [UInt32](repeating: 0, count: (vocab + 31) / 32)
                : MaskedSamplingTests.mask(vocab) { ($0 + k) % (k % 5 == 2 ? 3 : 97) == 0 }
        }
        let words = (vocab + 31) / 32
        func tokens(_ from: Int) throws -> [Int32] {
            var t = KernelTuning.defaults
            t.performance.sampleSplitFrom = from
            let ctx = try MetalContext(tuning: t), ops = Ops(context: ctx)
            let l = try ctx.floatBuffer(rows.flatMap { $0 + [Float](repeating: 1e9, count: stride - vocab) })
            let m = try ctx.int32Buffer(masks.flatMap { ($0 ?? [UInt32](repeating: 0, count: words)).map { Int32(bitPattern: $0) } })
            let next = try ctx.int32Buffer([Int32](repeating: -1, count: count)), gen = try ctx.int32Buffer([Int32](repeating: -1, count: count + 1))
            try ctx.run { enc in
                try ops.argmax(enc, logits: BufferSlice(l), vocab: vocab, stride: stride, rows: (0..<count).map { k in
                    ArgmaxRow(logitsRow: (k * 7) % count, nextID: BufferSlice(next, offset: k * 4), generated: BufferSlice(gen), outIndex: k + 1,
                              mask: masks[k].map { _ in BufferSlice(m, offset: k * words * 4) })
                })
            }
            func ints(_ b: any MTLBuffer, _ n: Int) -> [Int32] { (0..<n).map { b.contents().load(fromByteOffset: $0 * 4, as: Int32.self) } }
            #expect(ints(gen, count + 1) == [-1] + ints(next, count))
            return ints(next, count)
        }
        let one = try tokens(0)
        #expect(try tokens(1) == one)
        for k in 0..<count {      // and the CPU's choice
            let row = rows[(k * 7) % count]
            let allowed = row.indices.filter { i in !row[i].isNaN && (masks[k].map { $0[i / 32] >> UInt32(i % 32) & 1 == 1 } ?? true) }
            #expect(Int(one[k]) == (allowed.max { row[$0] < row[$1] || (row[$0] == row[$1] && $0 > $1) } ?? 0))
        }
    }
}
