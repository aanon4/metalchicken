import Foundation
import Metal
import Testing
@testable import MetalChicken

/// The blocks of a step take turns with one set of scratch buffers (`ScratchPool`).
@Suite struct ScratchPoolTests {
    /// Junk of 64 KB: NaNs, or large finite values.
    static func junk(_ c: MetalContext, _ bits: UInt32) throws -> MTLBuffer {
        try c.floatBuffer([Float](repeating: Float(bitPattern: bits), count: 16384))
    }
    enum Scratch: CaseIterable { case own, shared, nans, large }
    static func prepare(_ b: Batch, _ s: Scratch) throws {
        switch s {
        case .own, .shared: break
        case .nans: b.scratchJunk = try junk(b.model.context, 0x7FC1_2345)
        case .large: b.scratchJunk = try junk(b.model.context, 0x7149_F2CA)   // 1e30
        }
    }

    /// Prompt chunks and decode steps of several sessions: the same logits with scratch of each block's own, shared,
    /// and with junk in all of it before every piece of work.
    @Test(arguments: ReferenceHarnessTests.endToEndModels, [false, true])
    func sameBits(_ m: ReferenceHarnessTests.Model, tensor: Bool) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try LastLayerTests.load(m, tensor: tensor)
        func logits(_ scratch: Scratch) throws -> [[UInt32]] {
            let batch = try Batch(model: model, maxRows: 80, maxContext: 128, maxWindow: 1, collective: LocalCollective(), sharesScratch: scratch != .own)
            try Self.prepare(batch, scratch)
            let s = try (0..<4).map { try model.makeSession(maxContext: 128, requestID: $0, maxWindow: 1, speculative: false, batch: batch) }
            var out: [[UInt32]] = []
            func step(_ entries: [(Int, Int, StepManifest.Entry.Logits)]) throws {
                let rows = entries.map { e -> StepManifest.Entry in
                    let at = s[e.0].position
                    return .init(requestID: e.0, tokens: (0..<e.1).map { (at + $0) * 17 % 190 + e.0 + 2 }, startPosition: at, logits: e.2)
                }
                out += try batch.run(.init(step: out.count, entries: rows), sessions: entries.map { s[$0.0] }).map { $0.map(\.bitPattern) }
            }
            try step([(0, 40, .none)])
            try step([(0, 20, .last), (1, 3, .all), (2, 1, .last)])
            try step([(2, 2, .all), (0, 1, .last), (1, 25, .none), (3, 24, .last)])
            try step([(0, 1, .last), (1, 1, .last), (2, 1, .last), (3, 1, .last)])
            try step([(3, 33, .all), (1, 6, .last)])
            return out
        }
        let own = try logits(.own)
        #expect(own.filter { !$0.isEmpty }.count >= 11 && own.contains { $0.contains { Float(bitPattern: $0) != 0 } })
        for s in Scratch.allCases where s != .own { #expect(try logits(s) == own, "\(m.name) \(s)") }
    }

    /// Served requests, with drafts (a head's or copied ones), partly kept ones, and pauses.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func servedTheSame(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try LastLayerTests.load(m, tensor: true)
        func texts(_ scratch: Scratch) throws -> [[Int]] {
            let log = SchedulerTests.Log()
            var c = Scheduler.Config(maxContext: 160, chunkTokens: 24, maxSessions: 3)
            c.decodeStepCosts = (0...40).map { 1 + 0.01 * Double($0) }
            let s = try Scheduler(model: model, config: c) { log.record($0) }
            try Self.prepare(s.runner.batch, scratch)
            let base = (0..<30).map { $0 * 7 % 180 + 3 }
            let ids = try [base + base, Array(base[5...]) + base, Array(base[..<9])].map { try s.submit(prompt: $0, maxNewTokens: 40, stopAtEOS: false) }
            try s.runUntilIdle()
            return ids.map { log.tokens[$0]! }
        }
        let plain = try texts(.shared)
        #expect(plain.allSatisfy { $0.count == 40 })
        #expect(try texts(.nans) == plain, "\(m.name)")
    }

    /// Any mix of requests: a block's buffers are distinct and long enough, and the pool is as large as it must be.
    @Test func planned() throws {
        let c = try MetalContext()
        var g = SplitMix(seed: 3)
        for _ in 0..<50 {
            let blocks = (0..<Int(g.next() % 5 + 1)).map { _ in (0..<Int(g.next() % 9 + 1)).map { _ in Int(g.next() % 5000) } }
            let pool = try ScratchPool(c)
            func ask(_ b: [Int]) -> (BufferSource) throws -> [MTLBuffer] { { s in try b.map { try s.floatBuffer(count: $0) } } }
            for b in blocks { try pool.plan(ask(b)) }
            for b in blocks {
                let got = try pool.make(ask(b))
                #expect(Set(got.map { ObjectIdentifier($0) }).count == b.count)
                #expect(zip(got, b).allSatisfy { $0.length >= $1 * 4 })
                #expect(got.allSatisfy { x in pool.buffers.contains { $0 === x } })
            }
            let most = (0..<9).map { k in blocks.map { b in k < b.count ? max(b.sorted(by: >)[k], 1) * 4 : 0 }.max()! }.filter { $0 > 0 }
            #expect(pool.buffers.map(\.length) == most)
        }
        let own = try ScratchPool(c, shares: false)
        try own.plan { try $0.floatBuffer(count: 10) }
        let one = try own.make { try $0.floatBuffer(count: 10) }, two = try own.make { try $0.floatBuffer(count: 10) }
        #expect(one !== two)
    }
}
