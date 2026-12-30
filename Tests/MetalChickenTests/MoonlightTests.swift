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
        try MetalChicken.Model(directory: TestPaths.moonlightInt4, context: MetalContext.accurate())
    }

    @Test(.enabled(if: enabled, "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh moonlight + moonlight_reference.py"))
    func promptMatchesReference() throws {
        let ref = try ReferenceFixture(name: "moonlight", directory: TestPaths.moonlightReference)
        let model = try Self.load()
        let ids = ref.inputIDs
        let s = try model.makeSession(maxContext: 64)
        let logits = try s.forward(ids)
        let expected = try ref.activation("logits").values
        // Measured max abs error 2.8e-4 (2026-12-29, fitted scales, M5 Max).
        let c = Comparison(logits, expected, atol: 1e-3, rtol: 0)
        print("LOGITS Moonlight int4: \(c)")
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

    /// A 218-token prompt in one chunk (prefill kernels: tiled linears,
    /// experts batched by expert, batched MLA products, multi-token
    /// attention groups) against token-by-token decode kernels, every position.
    /// Measured max abs 1e-4, all top-1 equal (2026-12-23, M1 Pro). Needs only the model.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1" && TestPaths.hasMoonlightInt4,
                   "set METALCHICKEN_SLOW_TESTS=1; needs fetch_models.sh moonlight"))
    func longPromptPrefillMatchesStepwise() throws {
        let model = try Self.load()
        let ids = try loadTokenizer(directory: TestPaths.moonlightInt4).encode(Self.longText)
        let v = model.arch.vocabSize
        let chunked = try model.makeSession(maxContext: ids.count, maxChunk: 512).forward(ids, logits: .all)
        let stepwise = try model.makeSession(maxContext: ids.count, maxChunk: 1).forward(ids, logits: .all)
        let c = Comparison(chunked, stepwise, atol: 1e-3, rtol: 0)
        #expect(c.passed, "Moonlight \(ids.count)-token prefill vs stepwise: \(c)")
        for t in 0..<ids.count {
            #expect(argmax(Array(chunked[(t * v)..<((t + 1) * v)])) == argmax(Array(stepwise[(t * v)..<((t + 1) * v)])),
                    "top-1 at position \(t)")
        }
    }

    static let longText = """
    The history of the printing press begins in the fifteenth century, when Johannes Gutenberg, a goldsmith from \
    Mainz, combined several existing technologies into a single practical system. Movable type had been used in \
    East Asia for centuries, but the large number of characters in Chinese writing made it laborious. In Europe, \
    the alphabet's small set of letters suited the method well. Gutenberg developed a hand mould for casting \
    metal type quickly and accurately, an oil-based ink that adhered to metal, and a press adapted from those \
    used for making wine and olive oil. His Bible, completed around 1455, demonstrated that printed books could \
    match the beauty of manuscripts. Within fifty years, presses were operating in more than two hundred cities, \
    and millions of books had been produced. The consequences were profound: knowledge spread faster, scholars \
    could compare identical copies of texts, vernacular languages gained prestige, and the Reformation used \
    pamphlets to reach ordinary people. Historians still debate how quickly literacy rose, but few doubt that the \
    press changed the way ideas travelled. In the centuries that followed,
    """
}
