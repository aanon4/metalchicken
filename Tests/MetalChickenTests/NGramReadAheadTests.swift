import Foundation
import Testing
@testable import MetalChicken

/// Reading a prompt's next chunk of n-gram rows ahead: exactly the rows the
/// later chunks look up, and no token changes.
@Suite struct NGramReadAheadTests {
    /// Large lookups run on threads of their own: every item once, all of them before it returns.
    @Test(arguments: [0, 1, 31, 100, 2047, 2048, 2049, 32768]) func lanesTakeEveryItemOnce(n: Int) {
        for _ in 0..<5 {
            let counts = UnsafeMutablePointer<Int32>.allocate(capacity: n + 1)
            counts.initialize(repeating: 0, count: n + 1)
            defer { counts.deallocate() }
            nonisolated(unsafe) let c = counts
            NGramTable.inLanes(n) { for k in $0 { c[k] += 1 } }
            #expect((0..<n).allSatisfy { counts[$0] == 1 } && counts[n] == 0)
        }
    }

    static func model() throws -> MetalChicken.Model {
        try MetalChicken.Model(directory: TestPaths.fixtures.appendingPathComponent("models/synthetic-qwen4-int4"),
                               context: MetalContext.accurate())
    }
    /// A prompt with reset tokens in it, also right at chunk boundaries.
    static func prompt(_ n: Int, _ seed: Int, reset: Int, chunk: Int) -> [Int] {
        (0..<n).map { i in i % chunk == chunk - 1 && (i / chunk) % 2 == 0 || i % 11 == 5 ? reset : 2 + (i * 7 + seed * 13) % 90 }
    }
    static func rows(_ t: NGramTable, _ p: [Int], from: Int) -> [Int] {
        p.map(Int32.init).withUnsafeBufferPointer { h in (from..<p.count).flatMap { t.rows(history: h.baseAddress!, pos: $0) } }
    }

    /// Every range of a sequence, short ones and its start included.
    @Test func rangesGiveTheirRows() throws {
        let m = try Self.model(), t = try #require(m.ngram).table
        let p = Self.prompt(24, 1, reset: t.spec.resetTokenID, chunk: 6)
        var none = [Float](repeating: 0, count: t.spec.embedDim)
        let one: [Int32] = [3]
        for a in 0..<p.count {
            for b in a...p.count {
                t.aheadLog = []
                t.readAhead(p, range: a..<b)
                #expect(t.aheadLog == [], "read before the lookup")
                none.withUnsafeMutableBufferPointer { o in one.withUnsafeBufferPointer {
                    t.embed(history: $0.baseAddress!, positions: 0..<1, out: o.baseAddress!)
                } }
                t.finishReadsAhead()
                #expect(t.aheadLog?.flatMap { $0 } == Self.rows(t, Array(p[..<b]), from: a), "\(a)..<\(b)")
            }
        }
    }

    /// The scheduler reads every chunk but the first ahead, once each: the
    /// rest of a prompt, then the next prompt in line. Same tokens as without.
    @Test func schedulerReadsEachNextChunk() throws {
        let m = try Self.model(), t = try #require(m.ngram).table
        let chunk = 8
        let prompts = [30, 17].enumerated().map { Self.prompt($1, $0, reset: t.spec.resetTokenID, chunk: chunk) }
        func run() throws -> [Int: [Int]] {
            let log = SchedulerTests.Log()
            let s = try Scheduler(model: m, config: .init(maxContext: 64, chunkTokens: chunk, stepTokens: 12, maxSessions: 2),
                                  onEvent: log.record)
            for p in prompts { _ = try s.submit(prompt: p, maxNewTokens: 6) }
            try s.runUntilIdle()
            return log.tokens
        }
        t.aheadLog = []
        let on = try run()
        t.finishReadsAhead()
        #expect(t.aheadLog?.flatMap { $0 } == Self.rows(t, prompts[0], from: chunk) + Self.rows(t, prompts[1], from: 0))
        m.nGramReadAhead = false
        t.aheadLog = []
        #expect(try run() == on && on.count == 2)
        t.finishReadsAhead()
        #expect(t.aheadLog == [])
    }

    /// Solo generation, plain and speculative, likewise.
    @Test func soloReadsEachNextChunk() throws {
        let m = try Self.model(), t = try #require(m.ngram).table
        let p = Self.prompt(30, 3, reset: t.spec.resetTokenID, chunk: 8)
        for speculative in [false, true] {
            var out: [[Int]] = []
            for ahead in [true, false] {
                m.nGramReadAhead = ahead
                t.aheadLog = []
                let s = try m.makeSession(maxContext: 64, maxChunk: 8)
                out.append(speculative ? try s.generateSpeculative(prompt: p, maxNewTokens: 6)
                                       : try s.generateGreedy(prompt: p, maxNewTokens: 6))
                t.finishReadsAhead()
                #expect(t.aheadLog?.flatMap { $0 } == (ahead ? Self.rows(t, p, from: 8) : []))
            }
            #expect(out[0] == out[1])
        }
    }

    /// A read ahead keeps the files mapped after its model is gone.
    @Test func readsOutliveTheModel() throws {
        for _ in 0..<20 {
            var m: MetalChicken.Model? = try Self.model()
            let p = Self.prompt(600, 2, reset: m!.ngram!.spec.resetTokenID, chunk: 50)
            _ = try m!.makeSession(maxContext: 700, maxChunk: 300).generateGreedy(prompt: p, maxNewTokens: 1)
            m = nil
        }
    }
}
