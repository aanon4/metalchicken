import Foundation
import Testing
@testable import MetalChicken

@Suite struct ProfilerTests {
    /// The profiler runs on every test model and its blocks account for the
    /// measured step (loosely: tiny models are dominated by launch gaps).
    @Test(arguments: ReferenceHarnessTests.models)
    func profilesADecodeStep(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
        let p = try model.profileDecode(context: 8, reps: 3, prefill: 16)
        #expect(p.stepSeconds > 0 && p.wallSeconds >= p.stepSeconds * 0.5)
        #expect(p.entries.contains { $0.name.hasPrefix("attention") } && p.entries.contains { $0.name.contains("lm_head") })
        #expect(p.entries.contains { $0.name.hasPrefix("MoE routed") })
        #expect(p.description.contains("decode step at context 8"))
    }

    /// Hybrid models are profiled from the step's own labelled work items:
    /// every layer's blocks are counted, and the profiled step leaves the
    /// model's results unchanged (a fresh session still matches its reference).
    @Test(arguments: ["synthetic-qwen4", "synthetic-qwen4-int4"])
    func profilesAHybridStep(_ name: String) throws {
        let model = try MetalChicken.Model(directory: TestPaths.fixtures.appendingPathComponent("models/\(name)"),
                                           context: MetalContext.accurate())
        let p = try model.profileDecode(context: 8, reps: 3, prefill: 16)
        let count = Dictionary(uniqueKeysWithValues: p.entries.map { ($0.name, $0.count) })
        let delta = model.layers.filter { if case .gatedDeltaNet = $0.mixer { true } else { false } }.count
        #expect(count["DeltaNet"] == delta && count["attention"] == model.layers.count - delta)
        #expect(count["MoE"] == model.layers.count && count["hyper read"] == 2 * model.layers.count)
        #expect(count["n-gram inject"] == 1 && count["n-gram lookup (CPU)"] == 1 && count["head"] == 1)
        #expect(p.prefillEntries.count == p.entries.count && p.stepSeconds > 0)
        let ref = try ReferenceFixture(name)
        let logits = try model.makeSession(maxContext: 64).forward(ref.inputIDs, logits: .all)
        expectClose(logits, try ref.activation("logits").values, atol: 1e-4, rtol: 1e-3, "\(name) after profiling")
    }

    /// Blocks are timed as a step runs them: every pass runs each block's
    /// layers once, in order, and the blocks take turns (a layer repeated
    /// back to back would find its weights in the cache), or run in the
    /// step's order when given. Long chunks give the same order over
    /// several command buffers.
    @Test func passesRunEachLayerOnceInTurn() throws {
        let model = try MetalChicken.Model(directory: TestPaths.syntheticModel, context: MetalContext.accurate())
        var ran: [String] = []
        func block(_ name: String, _ layers: Int) -> MetalChicken.Model.TimedBlock {
            .init(name: name, bytes: 10 * layers, runs: (0..<layers).map { i in { _ in ran.append("\(name)\(i)") } })
        }
        let once = ["a0", "a1", "a2", "b0"]
        let budget = model.context.tuning.performance.commandBufferTokenLayers
        for tokens in [1, budget] {
            ran = []
            let e = try model.passTimes([block("a", 3), block("b", 1)], tokens: tokens, passes: 2)
            #expect(ran == once + once + once)   // a warm-up pass, then 2
            #expect(e.map(\.name) == ["a", "b"] && e.map(\.count) == [3, 1] && e.map(\.bytes) == [10, 10])
            ran = []
            let o = try model.passTimes([block("a", 3), block("b", 1)], order: [0, 1, 0, 0], tokens: tokens, passes: 1)
            #expect(ran == ["a0", "b0", "a1", "a2", "a0", "b0", "a1", "a2"] && o.map(\.count) == [3, 1])
        }
    }

    /// Steps shared by several sessions: every count is timed, with the
    /// blocks of a one-session step, in both kinds of model.
    @Test(arguments: ["synthetic-qwen4-int4", "synthetic-int4", "synthetic-llama"])
    func profilesSharedSteps(_ name: String) throws {
        let dir = TestPaths.fixtures.appendingPathComponent("models/\(name)")
        let model = try MetalChicken.Model(directory: dir, context: MetalContext.accurate())
        let p = try model.profileSessions([1, 3], context: 9, reps: 2)
        #expect(p.steps.map(\.sessions) == [1, 3] && p.context == 9)
        #expect(p.steps[0].entries.map(\.name) == p.steps[1].entries.map(\.name))
        #expect(p.steps[0].entries.map(\.count) == p.steps[1].entries.map(\.count))
        #expect(p.steps.allSatisfy { $0.gpuSeconds > 0 && $0.wallSeconds > $0.gpuSeconds * 0.5 && $0.entries.contains { $0.total > 0 } })
        let s = try model.makeSession(maxContext: 16)
        _ = try s.forward([Int](repeating: 3, count: 9))
        let names = Set(s.buildSegments(tokens: 1, slot: 0, startPosition: 9, headRows: 1, sample: nil).flatMap { $0.work.map(\.label) })
        #expect(names.isSubset(of: p.steps[1].entries.map(\.name)))
        #expect(p.description.contains("tokens per second"))
    }
}
