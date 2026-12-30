import Foundation
import Metal
import Testing
@testable import MetalChicken

/// The batched experts' slot lists and tiles (moe/worklist.metal) against a plain loop.
@Suite struct WorklistTests {
    struct Params { var slots, experts, gateUpTilesX, downTilesX, tileRows: UInt32; var topK: UInt32 = 0 }

    @Test(arguments: [(1, 4, 32), (3, 4, 32), (31, 8, 16), (129, 8, 32), (32, 8, 32), (70, 1, 32), (333, 64, 32), (4096, 256, 32), (4096, 1024, 16), (12288, 384, 64)])
    func listsEverySlotOnce(slots: Int, experts: Int, tileRows: Int) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: UInt64(slots + experts))
        for uneven in [false, true] {   // uneven: a few experts take most slots, many none
            let picks = (0..<slots).map { _ -> Int32 in
                let e = Int(rng.next() % UInt64(experts))
                return Int32(uneven && rng.next() % 4 != 0 ? e % max(1, experts / 16) : e)
            }
            let indices = try ctx.int32Buffer(picks), list = try ctx.int32Buffer([Int32](repeating: -1, count: slots + 1))
            let ranges = try ctx.int32Buffer([Int32](repeating: -1, count: 2 * experts)), rows = try ctx.int32Buffer([Int32](repeating: -1, count: slots + 1))
            let most = (slots + tileRows - 1) / tileRows + experts
            let tiles = try ctx.int32Buffer([Int32](repeating: -1, count: 4 * (most + 1))), args = try ctx.int32Buffer([Int32](repeating: -1, count: 6))
            var p = Params(slots: UInt32(slots), experts: UInt32(experts), gateUpTilesX: 7, downTilesX: 9, tileRows: UInt32(tileRows))
            try ctx.run { enc in
                enc.setComputePipelineState(try ops.pipeline("moe_worklist_slots"))
                for (i, b) in [indices, list, ranges].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
                enc.setBytes(&p, length: MemoryLayout<Params>.stride, index: 3)
                enc.setBuffer(rows, offset: 0, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: experts, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                enc.setComputePipelineState(try ops.pipeline("moe_worklist_tiles"))
                for (i, b) in [ranges, tiles, args].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
                enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            var expectedList: [Int32] = [], expectedTiles: [Int32] = []
            for e in 0..<experts {
                let mine = picks.indices.filter { picks[$0] == e }.map(Int32.init), start = expectedList.count
                for r in stride(from: 0, to: mine.count, by: tileRows) {
                    expectedTiles += [Int32(e), Int32(start + r), Int32(min(tileRows, mine.count - r)), 0]
                }
                expectedList += mine
            }
            let n = expectedTiles.count / 4
            func ints(_ b: MTLBuffer) -> [Int32] { Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Int32.self), count: b.length / 4)) }
            #expect(ints(list) == expectedList + [-1], "slots")
            var expectedRows = [Int32](repeating: -1, count: slots + 1)
            for (row, slot) in expectedList.enumerated() { expectedRows[Int(slot)] = Int32(row) }
            #expect(ints(rows) == expectedRows, "rows of slots")
            #expect(Array(ints(tiles)[0..<(4 * n)]) == expectedTiles, "tiles")
            #expect(ints(tiles)[(4 * n)...].allSatisfy { $0 == -1 }, "wrote past the tiles")
            #expect(ints(args) == [7, Int32(n), 1, 9, Int32(n), 1])
        }
    }

    /// With `topK`, every token has one more slot, for the last expert.
    @Test(arguments: [(1, 2, 4), (33, 3, 8), (512, 8, 256)])
    func lastExpertTakesEveryToken(tokens: Int, topK: Int, experts: Int) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        var rng = SplitMix(seed: 3)
        let picks = (0..<(tokens * topK)).map { _ in Int32(rng.next() % UInt64(experts)) }, all = tokens * (topK + 1)
        let indices = try ctx.int32Buffer(picks), list = try ctx.int32Buffer([Int32](repeating: -1, count: all + 1))
        let ranges = try ctx.int32Buffer([Int32](repeating: -1, count: 2 * experts + 2)), rows = try ctx.int32Buffer([Int32](repeating: -1, count: all + 1))
        try ctx.run { enc in
            enc.setComputePipelineState(try ops.pipeline("moe_worklist_slots"))
            for (i, b) in [indices, list, ranges].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
            ops.set(enc, Params(slots: UInt32(tokens * topK), experts: UInt32(experts + 1), gateUpTilesX: 1, downTilesX: 1, tileRows: 32,
                                topK: UInt32(topK)), index: 3)
            enc.setBuffer(rows, offset: 0, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: experts + 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        var expected: [Int32] = [], expectedRanges: [Int32] = []
        for e in 0...experts {
            let mine = (0..<all).filter { $0 % (topK + 1) == topK ? e == experts : picks[$0 / (topK + 1) * topK + $0 % (topK + 1)] == e }
            expectedRanges += [Int32(expected.count), Int32(mine.count)]
            expected += mine.map(Int32.init)
        }
        func ints(_ b: MTLBuffer) -> [Int32] { Array(UnsafeBufferPointer(start: b.contents().assumingMemoryBound(to: Int32.self), count: b.length / 4)) }
        #expect(ints(list) == expected + [-1])
        #expect(ints(ranges) == expectedRanges)
        #expect(expected.enumerated().allSatisfy { ints(rows)[Int($0.element)] == Int32($0.offset) } && ints(rows)[all] == -1)
    }
}
