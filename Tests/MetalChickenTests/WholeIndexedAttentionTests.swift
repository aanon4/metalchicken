import Foundation
import Metal
import Testing
@testable import MetalChicken

/// attention/whole (general prefill attention over all keys at once)
/// against the reference kernel and the double-precision oracle.
@Suite struct WholeIndexedAttentionTests {
    typealias Fast = FastIndexedAttentionTests
    typealias Shape = Fast.Shape

    static let plain: [Shape] = [
        Shape(heads: 16, kvHeads: 8, headDim: 128, ratio: nil),                 // Qwen3-1.7B
        Shape(heads: 3, kvHeads: 1, headDim: 8, ratio: nil),                    // narrower than a tile
        Shape(heads: 4, kvHeads: 2, headDim: 64, ratio: nil, window: 70),
        Shape(heads: 6, kvHeads: 2, headDim: 40, ratio: nil, window: 5),
        Shape(heads: 8, kvHeads: 1, headDim: 32, ratio: nil, window: 64),
        Shape(heads: 8, kvHeads: 2, headDim: 64, ratio: nil, sinks: true),
        Shape(heads: 6, kvHeads: 2, headDim: 40, ratio: nil, window: 5, sinks: true),
        Shape(heads: 8, kvHeads: 2, headDim: 64, ratio: nil, window: 70, sinks: true, sinkOffset: 100),
    ]

    /// Windows and sinks against the oracle, in one chunk and in ragged ones
    /// (windows past the first aligned key block too).
    @Test(arguments: plain.indices)
    func matchesOracle(_ i: Int) throws {
        let sh = Self.plain[i], n = 300
        let want = Fast.oracle(sh, positions: n)
        let whole = try Fast.run(sh, positions: n, chunks: [n], fast: true, whole: 16)
        expectClose(whole, want, atol: 2e-5, rtol: 1e-4, "shape \(i)")
        if sh.sinkOffset == 0 {   // (else every output is ~0)
            let blocks = try Fast.run(sh, positions: n, chunks: [n], fast: true)
            #expect(blocks != whole, "the whole-key kernels did not run")
        }
        try Self.checkBits(sh, positions: n, whole)
    }

    /// Key selection against the reference kernel.
    @Test(arguments: Fast.shapes.indices)
    func matchesReference(_ i: Int) throws {
        let sh = Fast.shapes[i], n = 300
        let ref = try Fast.run(sh, positions: n, chunks: [n], fast: false)
        let whole = try Fast.run(sh, positions: n, chunks: [n], fast: true, whole: 16)
        expectClose(whole, ref, atol: 2e-5, rtol: 1e-4, "shape \(i)")
        try Self.checkBits(sh, positions: n, whole)
    }

    /// Chunks (of 16 tokens and more) and passes change no bit, and a BF16
    /// cache reads as the floats it holds.
    static func checkBits(_ sh: Shape, positions n: Int, _ whole: [Float]) throws {
        for (chunks, per) in [([65, 16, 48, 171], nil), ([17, 200, 83], 16), ([n], 16), ([n], 57)] as [([Int], Int?)] {
            let other = try Fast.run(sh, positions: n, chunks: chunks, fast: true, whole: 16, wholeTokens: per)
            #expect(other.map(\.bitPattern) == whole.map(\.bitPattern), "chunks \(chunks), \(per ?? 0) tokens per pass")
        }
        let bf = try Fast.run(sh, positions: n, chunks: [n], fast: true, cache: .bf16, whole: 16)
        let rounded = try Fast.run(sh, positions: n, chunks: [n], fast: true, cache: .roundedF32, whole: 16)
        #expect(bf.map(\.bitPattern) == rounded.map(\.bitPattern), "BF16 cache")
        #expect(bf != whole || sh.sinkOffset != 0, "the values were rounded")
    }

    /// Chunks with 1 to 7 tokens past a multiple of a tile's 32 rows: the last
    /// tile moves back over rows of the one before, and both write them. With a
    /// window it once left out those rows' first keys, so a row was right or
    /// wrong by which tile ended last: hence many chunks.
    @Test(arguments: [5, 131, 515, 1026], [32, 64, 256]) func lastTileMovedBack(_ window: Int, _ headDim: Int) throws {
        let sh = Shape(heads: 16, kvHeads: 4, headDim: headDim, ratio: nil, window: window)
        let chunks = (0..<56).map { 33 + $0 % 7 }, n = chunks.reduce(0, +)
        let want = try Fast.run(sh, positions: n, chunks: Array(repeating: 32, count: n / 32), fast: true, whole: 16)
        let got = try Fast.run(sh, positions: n, chunks: chunks, fast: true, whole: 16)
        let row = sh.heads * sh.headDim
        let wrong = (0..<n).filter { t in (t * row..<(t + 1) * row).contains { got[$0].bitPattern != want[$0].bitPattern } }
        #expect(wrong.isEmpty, "window \(window), head \(headDim): \(wrong.count) of \(n) tokens differ, first \(wrong.prefix(5))")
    }

    /// A small partials buffer at long context still holds the smallest pass.
    @Test func longContext() throws {
        for sh in [Shape(heads: 8, kvHeads: 2, headDim: 64, ratio: nil),
                   Shape(heads: 4, kvHeads: 2, headDim: 32, ratio: nil, window: 1100, sinks: true)] {
            let n = 1500
            let ref = try Fast.run(sh, positions: n, chunks: [n], fast: false)
            let whole = try Fast.run(sh, positions: n, chunks: [1400, 100], fast: true, splitTokens: 1, whole: 16)
            expectClose(whole, ref, atol: 2e-5, rtol: 1e-4, "window \(sh.window ?? 0)")
        }
    }

    /// Passes cover the chunk in order, fit, and never get too small.
    @Test func passes() {
        for room in [8, 16, 17, 113] { for t in 8...1200 {
            let p = Ops.wholePasses(t, room: room)
            #expect(p.first!.lowerBound == 0 && p.last!.upperBound == t)
            #expect(zip(p, p.dropFirst()).allSatisfy { $0.upperBound == $1.lowerBound })
            let sizes = p.map(\.count)
            #expect(sizes.max()! <= room && sizes.min()! >= min(t, room / 2, Ops.wholeMinTokens))
        } }
    }
}
