import Foundation
import Testing
@testable import MetalChicken

/// Longrope (Phi-3.5, Phi-4-mini): a session whose context passes the
/// switch (original_max_position_embeddings) takes the long factors at every
/// position, else the short ones. `synthetic-phi3-longrope` switches at 16:
/// its reference (every model-level test, contexts of 64 and more) is
/// transformers with the long set forced, and `short.json` the prompt's last
/// logits with the short set.
struct LongRopeTests {
    struct Short: Decodable { let prompt_ids: [Int]; let last_logits: [Float] }
    static let name = "synthetic-phi3-longrope"

    static func load() throws -> (Model, Short) {
        let dir = TestPaths.fixtures.appendingPathComponent("models/\(name)")
        let url = TestPaths.fixtures.appendingPathComponent("reference/\(name)/short.json")
        let short = try JSONDecoder().decode(Short.self, from: Data(contentsOf: url))
        return (try Model(directory: dir, context: MetalContext.accurate()), short)
    }

    /// Contexts up to the switch take the short factors; past it, the long.
    @Test func contextChoosesTheSet() throws {
        let (model, short) = try Self.load()
        #expect(model.arch.rope.longFrom == 16)
        let within = try model.makeSession(maxContext: 16).forward(short.prompt_ids)
        let cmp = Comparison(within, short.last_logits, atol: 1e-4, rtol: 0)
        #expect(cmp.passed, "context 16: \(cmp)")
        let past = try model.makeSession(maxContext: 17).forward(short.prompt_ids)
        #expect(!Comparison(past, short.last_logits, atol: 1e-2, rtol: 0).passed)
    }

    /// Sessions of both kinds in one step (prompt rows, then decode rows):
    /// each gets its solo bits, so the rope runs split by factor set.
    @Test func mixedSessionsKeepTheirSets() throws {
        let (model, short) = try Self.load()
        let contexts = [16, 64, 64, 16, 64]
        let prompts = contexts.indices.map { Array(short.prompt_ids[$0..<($0 + 5)]) }
        let batch = try model.makeBatch(maxContext: 64)
        let shared = try contexts.enumerated().map {
            try model.makeSession(maxContext: $0.element, requestID: $0.offset, maxWindow: 1, speculative: false,
                                  batch: batch)
        }
        let solo = try contexts.enumerated().map {
            try model.makeSession(maxContext: $0.element, requestID: $0.offset)
        }
        var tokens = prompts
        for step in 0..<3 {
            let manifest = StepManifest(step: step, entries: contexts.indices.map {
                .init(requestID: $0, tokens: tokens[$0], startPosition: shared[$0].position, logits: .last)
            })
            let together = try batch.run(manifest, sessions: shared)
            for i in contexts.indices {
                let alone = try solo[i].forward(tokens[i])
                #expect(together[i] == alone, "step \(step) session \(i) (context \(contexts[i]))")
                tokens[i] = [argmax(alone)]
            }
        }
    }
}
