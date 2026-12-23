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
}
