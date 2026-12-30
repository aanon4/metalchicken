import Foundation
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
}
