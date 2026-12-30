import Foundation
import Testing
@testable import MetalChicken

@Suite struct PartitionPlanTests {
    static let configs = ["tinydeepseekv3-3m", "moonlight-16b-a3b", "kimi-k2.6", "kimi-k2-instruct"]
    static let worldSizes = [1, 2, 3, 4, 8]

    /// Each unit of work is owned by exactly one rank; experts stay whole.
    @Test(arguments: configs, worldSizes)
    func everyUnitOwnedExactlyOnce(config: String, worldSize: Int) throws {
        let a = try ModelArchitecture.load(contentsOf: TestPaths.config(config))
        guard let m = a.mla else { return }
        let plans = PartitionPlan.group(worldSize: worldSize)
        func checkPartition(_ n: Int, _ ranges: [Range<Int>], _ what: String) {
            var count = [Int](repeating: 0, count: n)
            for r in ranges { for i in r { count[i] += 1 } }
            #expect(count.allSatisfy { $0 == 1 }, "\(config) world \(worldSize) \(what)")
        }
        checkPartition(m.numHeads, plans.map { $0.heads(m.numHeads) }, "heads")
        for case .dense(let inter) in a.layers.map(\.ffn) {
            checkPartition(inter, plans.map { $0.intermediate(inter) }, "dense intermediate")
            break
        }
        if case .moe(let e) = a.layers.last!.ffn {
            checkPartition(e.sharedIntermediateSize, plans.map { $0.intermediate(e.sharedIntermediateSize) }, "shared")
            checkPartition(e.numRoutedExperts, plans.map { $0.experts(e.numRoutedExperts) }, "routed experts")
        }
    }

    @Test func singleOwnsEverything() {
        let p = PartitionPlan.single
        #expect(p.heads(64) == 0..<64 && p.intermediate(18432) == 0..<18432 && p.experts(384) == 0..<384)
    }

    @Test func fourNodesOnK2Shapes() {
        let plans = PartitionPlan.group(worldSize: 4)
        #expect(plans.map { $0.heads(64) } == [0..<16, 16..<32, 32..<48, 48..<64])
        #expect(plans.map { $0.experts(384) } == [0..<96, 96..<192, 192..<288, 288..<384])
        #expect(plans.map { $0.intermediate(18432) } == [0..<4608, 4608..<9216, 9216..<13824, 13824..<18432])
    }
}

/// Partitioned execution across simulated nodes (threads in one process).
/// Serialized: each case already runs one thread per rank.
@Suite(.serialized) struct PartitionedExecutionTests {
    typealias Model = ReferenceHarnessTests.Model

    /// Runs `body` once per rank, concurrently, each with its own model view
    /// and session joined by an in-process collective. Returns per-rank results.
    static func runRanks<T: Sendable>(_ m: Model, worldSize: Int, maxContext: Int,
                                      _ body: @escaping @Sendable (Session) throws -> T) throws -> [T] {
        let plans = PartitionPlan.group(worldSize: worldSize)
        let group = InProcessGroup(worldSize: plans.count)
        let sessions = try plans.map { plan in
            try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate(), plan: plan)
                .makeSession(maxContext: maxContext, collective: group.collective(rank: plan.rank))
        }
        // One dedicated thread per rank: ranks block on each other in the
        // collective, so they must all be running at once.
        let results = Results<T>(count: plans.count)
        let done = DispatchGroup()
        for r in plans.indices {
            done.enter()
            let session = sessions[r]
            let t = Thread {
                results.set(r, Result { try body(session) })
                done.leave()
            }
            t.stackSize = 8 << 20
            t.start()
        }
        done.wait()
        return try results.values.map { try $0!.get() }
    }

    final class Results<T>: @unchecked Sendable {
        private let lock = NSLock()
        private(set) var values: [Result<T, Error>?]
        init(count: Int) { values = Array(repeating: nil, count: count) }
        func set(_ i: Int, _ v: Result<T, Error>) { lock.lock(); values[i] = v; lock.unlock() }
    }

    struct Case: Sendable, CustomTestStringConvertible {
        let model: Model, worldSize: Int
        var testDescription: String { "\(model.name) x\(worldSize)" }
    }
    /// World 8 leaves some ranks with no heads (synthetic has 4) or no routed
    /// experts (tiny has 4), exercising the empty-share paths.
    static var allCases: [Case] {
        ReferenceHarnessTests.models.flatMap { m in [2, 3, 4, 8].map { Case(model: m, worldSize: $0) } }
    }

    @Test(arguments: allCases)
    func logitsMatchSingleNode(_ c: Case) throws {
        try #require(c.model.available, "model weights not downloaded")
        let ids = try ReferenceFixture(c.model.name).inputIDs
        let single = try MetalChicken.Model(directory: c.model.weights, context: MetalContext.accurate())
            .makeSession(maxContext: 64).forward(ids, logits: .all)
        let perRank = try Self.runRanks(c.model, worldSize: c.worldSize, maxContext: 64) { s in
            try s.forward(ids, logits: .all)
        }
        // After each all-reduce every rank holds identical bits, so every rank's
        // replicated tail (norm, head) agrees exactly.
        #expect(perRank.allSatisfy { $0 == perRank[0] }, "ranks disagree")
        // Partial sums are combined in a different order than one node's sums.
        let cmp = Comparison(perRank[0], single, atol: 2e-5, rtol: 1e-4)
        #expect(cmp.passed, "\(c.testDescription): \(cmp)")
    }

    @Test(arguments: allCases.filter { $0.worldSize == 4 })
    func greedyMatchesReference(_ c: Case) throws {
        try #require(c.model.available, "model weights not downloaded")
        let g = try GreedyReference.load(c.model.name)
        let out = try Self.runRanks(c.model, worldSize: c.worldSize, maxContext: g.prompt_ids.count + g.generated.count) { s in
            try s.generateGreedy(prompt: g.prompt_ids, maxNewTokens: g.generated.count, stopAtEOS: false)
        }
        #expect(out.allSatisfy { $0 == g.generated }, "\(c.testDescription)")
    }
}

@Suite struct InProcessGroupTests {
    @Test func missingRankTimesOutInsteadOfHanging() throws {
        let group = InProcessGroup(worldSize: 2, timeout: 0.3)
        let buf = try MetalContext.accurate().floatBuffer([1, 2, 3])
        #expect(throws: CollectiveError.self) {
            try group.collective(rank: 0).allReduceSum(BufferSlice(buf), count: 3)
        }
        // The group is now broken: later calls fail immediately too.
        #expect(throws: CollectiveError.self) {
            try group.collective(rank: 1).allReduceSum(BufferSlice(buf), count: 3)
        }
    }
}
