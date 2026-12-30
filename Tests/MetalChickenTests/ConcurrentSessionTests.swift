import Foundation
import Testing
@testable import MetalChicken

/// Several sessions of one model are independent sequences: generating on
/// two of them at once, from two threads, gives each the tokens it gets
/// alone (no shared mutable state between sessions).
@Suite struct ConcurrentSessionTests {
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func twoSessionsGenerateConcurrently(_ m: ReferenceHarnessTests.Model) throws {
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
        let ids = try ReferenceFixture(m.name).inputIDs
        // Two unrelated prompts: the fixture's, and a reversed copy.
        let prompts = [ids, Array(ids.reversed())]
        let speculative = model.isHybrid
        @Sendable func generate(_ i: Int) throws -> [Int] {
            let s = try model.makeSession(maxContext: 96)
            let greedy = try s.generateGreedy(prompt: prompts[i], maxNewTokens: 24, stopAtEOS: false)
            guard speculative else { return greedy }
            // Then a second request on a fresh session, speculative with a
            // guesser that is right two times in three (accepts and rollbacks).
            let t = try model.makeSession(maxContext: 96)
            let spec = try t.generateSpeculative(prompt: prompts[i], maxNewTokens: 24, stopAtEOS: false, draft: { out in
                let truth = out.count < greedy.count ? greedy[out.count] : 0
                return out.count % 3 == 0 ? (truth + 1) % model.arch.vocabSize : truth
            })
            return greedy + spec
        }
        let alone = try (0..<2).map(generate)
        if speculative { for a in alone { #expect(Array(a[..<24]) == Array(a[24...])) } }
        for round in 0..<3 {
            let lock = NSLock()                              // guards both
            nonisolated(unsafe) var together: [[Int]?] = [nil, nil]
            nonisolated(unsafe) var errors: [Error] = []
            DispatchQueue.concurrentPerform(iterations: 2) { i in
                do {
                    let r = try generate(i)
                    lock.lock(); together[i] = r; lock.unlock()
                } catch {
                    lock.lock(); errors.append(error); lock.unlock()
                }
            }
            #expect(errors.isEmpty, "\(m.name) round \(round): \(errors)")
            #expect(together[0] == alone[0] && together[1] == alone[1], "\(m.name) round \(round)")
        }
    }

    /// Sessions sharing one batch keep separate sequences: taking turns on
    /// it (prompt and tokens on A, then B, then each continues) gives the
    /// tokens of sessions with batches of their own.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func sessionsShareABatch(_ m: ReferenceHarnessTests.Model) throws {
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
        let ids = try ReferenceFixture(m.name).inputIDs
        let prompts = [ids, Array(ids.reversed())]
        func turns(_ sessions: [Session]) throws -> [[Int]] {
            var out: [[Int]] = [[], []]
            for i in 0..<2 { out[i] = try sessions[i].generateGreedy(prompt: prompts[i], maxNewTokens: 10, stopAtEOS: false) }
            for i in 0..<2 { out[i] += try sessions[i].generateGreedy(prompt: [out[i].last!], maxNewTokens: 10, stopAtEOS: false) }
            return out
        }
        let own = try turns((0..<2).map { _ in try model.makeSession(maxContext: 96) })
        let batch = try model.makeBatch(maxContext: 96)
        let shared = try turns((0..<2).map { _ in try model.makeSession(maxContext: 96, batch: batch) })
        #expect(shared == own, "\(m.name)")
        #expect(own[0] != own[1])
    }
}
