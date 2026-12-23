import Foundation
import Testing
@testable import MetalChicken

@Suite struct ManifestTests {
    static func session(maxContext: Int = 32) throws -> Session {
        try MetalChicken.Model(directory: TestPaths.syntheticModel, context: MetalContext())
            .makeSession(maxContext: maxContext, requestID: 7)
    }

    @Test func runMatchesForward() throws {
        let ids = try ReferenceFixture("synthetic-mla").inputIDs
        let a = try Self.session().forward(ids, logits: .all)
        let s = try Self.session()
        let b = try s.run(StepManifest(step: 0, entries: [.init(requestID: 7, tokens: ids, startPosition: 0, logits: .all)]))
        #expect(a == b)
        #expect(s.position == ids.count && s.stepCount == 1)
    }

    @Test func rejectsManifestsThatDisagreeWithState() throws {
        let s = try Self.session()
        _ = try s.forward([3, 4, 5])
        #expect(throws: ManifestError.positionMismatch(requestID: 7, cached: 3, manifest: 0)) {
            try s.run(StepManifest(step: 1, entries: [.init(requestID: 7, tokens: [6], startPosition: 0)]))
        }
        #expect(throws: ManifestError.wrongRequest(expected: 7, got: 8)) {
            try s.run(StepManifest(step: 1, entries: [.init(requestID: 8, tokens: [6], startPosition: 3)]))
        }
        #expect(throws: ManifestError.empty) { try s.run(StepManifest(step: 1, entries: [])) }
        #expect(throws: ManifestError.empty) {
            try s.run(StepManifest(step: 1, entries: [.init(requestID: 7, tokens: [], startPosition: 3)]))
        }
        #expect(throws: ManifestError.self) {
            try s.run(StepManifest(step: 1, entries: [.init(requestID: 7, tokens: [6], startPosition: 3),
                                                      .init(requestID: 9, tokens: [6], startPosition: 0)]))
        }
        #expect(s.position == 3)   // rejected manifests change nothing
    }

    @Test func noLogitsStillAdvances() throws {
        let s = try Self.session()
        let out = try s.run(StepManifest(step: 0, entries: [.init(requestID: 7, tokens: [3, 4], startPosition: 0, logits: .none)]))
        #expect(out.isEmpty && s.position == 2)
    }

    @Test func codableRoundTrip() throws {
        let m = StepManifest(step: 42, entries: [.init(requestID: 1, tokens: [5, 6, 7], startPosition: 10, logits: .all)])
        #expect(try JSONDecoder().decode(StepManifest.self, from: JSONEncoder().encode(m)) == m)
        #expect(m.tokenCount == 3 && m.entries[0].positions == 10..<13)
    }
}

@Suite(.serialized) struct GatedExecutionTests {
    @Test func singleNodeIsOneCommandBuffer() throws {
        let s = try ManifestTests.session()
        _ = try s.forward([3, 4, 5])
        #expect(s.lastStats == .init(segments: 7, commandBuffers: 1, syncs: 0))   // 3 layers
    }

    /// Multi-node: one command buffer per segment, two syncs per layer.
    @Test func multiNodeChainShape() throws {
        let m = ReferenceHarnessTests.models[0]
        let stats = try PartitionedExecutionTests.runRanks(m, worldSize: 2, maxContext: 32) { s -> Session.ExecutionStats in
            _ = try s.forward([3, 4, 5])
            _ = try s.forward([6])
            return s.lastStats
        }
        #expect(stats.allSatisfy { $0 == .init(segments: 7, commandBuffers: 7, syncs: 6) })
    }

    /// A rank whose peer never shows up: the collective times out, the GPU
    /// chain is released, and the step throws instead of hanging.
    @Test func collectiveFailureFailsTheStepWithoutHanging() throws {
        let group = InProcessGroup(worldSize: 2, timeout: 0.5)
        let model = try MetalChicken.Model(directory: TestPaths.syntheticModel, context: MetalContext(),
                                           plan: PartitionPlan(rank: 0, worldSize: 2))
        let s = try model.makeSession(maxContext: 16, collective: group.collective(rank: 0))
        let start = Date()
        #expect(throws: CollectiveError.self) { try s.forward([3, 4, 5]) }
        #expect(Date().timeIntervalSince(start) < 10)
    }
}
