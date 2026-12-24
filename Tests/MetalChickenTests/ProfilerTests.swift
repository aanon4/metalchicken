import Foundation
import Testing
@testable import MetalChicken

@Suite struct ProfilerTests {
    /// The profiler runs on every test model and its blocks account for the
    /// measured step (loosely: tiny models are dominated by launch gaps).
    @Test(arguments: ReferenceHarnessTests.models)
    func profilesADecodeStep(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext())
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
                                           context: MetalContext())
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
}
