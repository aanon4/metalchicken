import Foundation
import Testing
@testable import MetalChicken

/// Moonlight-16B-A3B (int4 experts) end to end against transformers
/// (tools/reference/moonlight_reference.py). Minutes with the reference
/// kernels, so opt-in: METALCHICKEN_SLOW_TESTS=1, plus the downloaded model
/// and generated reference.
@Suite(.serialized) struct MoonlightTests {
    static var enabled: Bool {
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1"
            && TestPaths.hasMoonlightInt4
            && FileManager.default.fileExists(atPath: TestPaths.moonlightReference.appendingPathComponent("greedy.json").path)
    }

    static func load() throws -> MetalChicken.Model {
        try MetalChicken.Model(directory: TestPaths.moonlightInt4, context: MetalContext())
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh moonlight + moonlight_reference.py"))
    func promptMatchesReference() throws {
        let ref = try ReferenceFixture(name: "moonlight", directory: TestPaths.moonlightReference)
        let model = try Self.load()
        let ids = ref.inputIDs
        let s = try model.makeSession(maxContext: 64)
        let logits = try s.forward(ids)
        let expected = try ref.activation("logits").values
        // Measured max abs error 2.5e-4 (2026-12-22, M1 Pro).
        let c = Comparison(logits, expected, atol: 1e-3, rtol: 0)
        #expect(c.passed, "Moonlight last-token logits: \(c)")
        #expect(argmax(logits) == argmax(expected))
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh moonlight + moonlight_reference.py"))
    func greedyMatchesReference() throws {
        let g = try JSONDecoder().decode(GreedyReference.self,
            from: Data(contentsOf: TestPaths.moonlightReference.appendingPathComponent("greedy.json")))
        let model = try Self.load()
        let s = try model.makeSession(maxContext: g.prompt_ids.count + g.generated.count)
        let out = try s.generateGreedy(prompt: g.prompt_ids, maxNewTokens: g.generated.count, stopAtEOS: false)
        #expect(out == g.generated)
    }
}
