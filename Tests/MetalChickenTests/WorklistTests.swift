import Foundation
import Metal
import Testing
@testable import MetalChicken

/// The batched experts' slot lists and tiles (moe/worklist.metal) against a plain loop.
@Suite struct WorklistTests {
    struct Shape: Sendable { let tokens, topK, experts, tileRows: Int; var shared = false }

    @Test(arguments: [Shape(tokens: 1, topK: 1, experts: 4, tileRows: 32), .init(tokens: 1, topK: 2, experts: 4, tileRows: 32, shared: true),
                      .init(tokens: 31, topK: 2, experts: 8, tileRows: 16), .init(tokens: 33, topK: 3, experts: 8, tileRows: 32, shared: true),
                      .init(tokens: 32, topK: 8, experts: 8, tileRows: 32), .init(tokens: 70, topK: 1, experts: 1, tileRows: 32, shared: true),
                      .init(tokens: 333, topK: 6, experts: 64, tileRows: 32), .init(tokens: 512, topK: 8, experts: 256, tileRows: 32, shared: true),
                      .init(tokens: 520, topK: 8, experts: 1024, tileRows: 16, shared: true), .init(tokens: 1100, topK: 8, experts: 384, tileRows: 64),
                      .init(tokens: 2080, topK: 8, experts: 256, tileRows: 32, shared: true)])
    func listsEverySlotOnce(_ s: Shape) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx), all = s.topK + (s.shared ? 1 : 0), slots = s.tokens * all
        var rng = SplitMix(seed: UInt64(s.tokens + s.experts))
        for uneven in [false, true] {   // uneven: a few experts take most slots, many none
            var picks: [Int32] = []
            for _ in 0..<s.tokens {
                var mine = Set<Int32>()
                while mine.count < s.topK {
                    let e = Int(rng.next() % UInt64(s.experts))
                    mine.insert(Int32(uneven && rng.next() % 4 != 0 ? e % max(1, s.experts / 16) : e))
                }
                picks += mine.sorted()
            }
            func made(_ n: Int) throws -> MTLBuffer { try ctx.int32Buffer([Int32](repeating: -1, count: n + 1)) }
            let listed = s.experts + (s.shared ? 1 : 0), most = (slots + s.tileRows - 1) / s.tileRows + listed
            let indices = try ctx.int32Buffer(picks), bits = try made(s.experts * ((s.tokens + 31) / 32)), ranges = try made(2 * listed)
            let list = try made(slots), rows = try made(slots), tiles = try made(4 * most), args = try made(6)
            let p = WorklistParams(tokens: UInt32(s.tokens), topK: UInt32(s.topK), experts: UInt32(s.experts), shared: s.shared ? 1 : 0,
                                   gateUpTilesX: 7, downTilesX: 9, tileRows: UInt32(s.tileRows))
            try ctx.run { enc in
                for (name, buffers, size) in [("moe_worklist_bits", [indices, bits], p.bits), ("moe_worklist_tiles", [bits, ranges, tiles, args], p.tiles),
                                              ("moe_worklist_slots", [bits, ranges, indices, list, rows], p.slots)] {
                    enc.setComputePipelineState(try ops.pipeline(name))
                    for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
                    ops.set(enc, p, index: buffers.count)
                    enc.dispatchThreadgroups(MTLSize(width: size.0, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: size.1, height: 1, depth: 1))
                }
            }
            var wantList: [Int32] = [], wantTiles: [Int32] = [], wantRanges: [Int32] = [], wantRows = [Int32](repeating: -1, count: slots)
            for e in 0..<listed {
                let mine = (0..<slots).filter { $0 % all == s.topK ? e == s.experts : Int(picks[$0 / all * s.topK + $0 % all]) == e }, start = wantList.count
                for r in stride(from: 0, to: mine.count, by: s.tileRows) { wantTiles += [Int32(e), Int32(start + r), Int32(min(s.tileRows, mine.count - r)), 0] }
                for (i, slot) in mine.enumerated() { wantRows[slot] = Int32(start + i) }
                wantRanges += [Int32(start), Int32(mine.count)]
                wantList += mine.map(Int32.init)
            }
            let n = wantTiles.count / 4
            func ints(_ b: MTLBuffer) -> [Int32] { Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Int32.self), count: b.length / 4)) }
            #expect(ints(list) == wantList + [-1], "slots")
            #expect(ints(rows) == wantRows + [-1], "rows of slots")
            #expect(ints(ranges) == wantRanges + [-1], "ranges")
            #expect(Array(ints(tiles)[0..<(4 * n)]) == wantTiles, "tiles")
            #expect(ints(tiles)[(4 * n)...].allSatisfy { $0 == -1 }, "wrote past the tiles")
            #expect(ints(args) == [7, Int32(n), 1, 9, Int32(n), 1, -1])
        }
    }
}
