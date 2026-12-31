import Foundation
import Testing
@testable import MetalChicken

struct GreedyReference: Decodable {
    let prompt_ids: [Int]
    let generated: [Int]
    let margins: [Float]

    static func load(_ name: String) throws -> GreedyReference {
        try JSONDecoder().decode(GreedyReference.self,
                                 from: Data(contentsOf: TestPaths.reference(name).appendingPathComponent("greedy.json")))
    }
}

/// The whole model, end to end, against transformers.
@Suite struct ModelTests {
    typealias Model = ReferenceHarnessTests.Model

    static func load(_ m: Model) throws -> MetalChicken.Model {
        try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
    }

    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func forwardMatchesReferenceLogits(_ m: Model) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try Self.load(m)
        let ref = try ReferenceFixture(m.name)
        let session = try model.makeSession(maxContext: 64)
        let logits = try session.forward(ref.inputIDs, logits: .all)
        let expected = try ref.activation("logits").values
        let c = Comparison(logits, expected, atol: 1e-4, rtol: 1e-3)
        #expect(c.passed, "\(m.name) logits: \(c)")
        // Same next-token choice at every position.
        let v = model.arch.vocabSize
        for t in 0..<ref.inputIDs.count {
            #expect(argmax(Array(logits[(t * v)..<((t + 1) * v)])) == argmax(Array(expected[(t * v)..<((t + 1) * v)])),
                    "\(m.name) argmax at token \(t)")
        }
    }

    /// The same with the unfused and the reference kernels: every kernel
    /// setting is checked against transformers, not only against itself.
    @Test(arguments: ReferenceHarnessTests.endToEndModels, [BatchTests.Kernels.unfused, .reference])
    func otherKernelsMatchReferenceLogits(_ m: Model, _ k: BatchTests.Kernels) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try BatchTests.load(m, k)
        let ref = try ReferenceFixture(m.name)
        let logits = try model.makeSession(maxContext: 64).forward(ref.inputIDs, logits: .all)
        let c = Comparison(logits, try ref.activation("logits").values, atol: 1e-4, rtol: 1e-3)
        #expect(c.passed, "\(m.name) \(k) logits: \(c)")
    }

    /// Chunkings above the matrix-kernel threshold round differently but agree
    /// within tolerance (decision 2026-12-23), and the same chunking repeats
    /// bit for bit.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func longPromptChunkingsAgree(_ m: Model) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try Self.load(m)
        let v = model.arch.vocabSize
        let ids = (0..<40).map { 2 + ($0 * 37) % (v - 2) }
        let whole = try model.makeSession(maxContext: 64).forward(ids, logits: .all)
        let again = try model.makeSession(maxContext: 64).forward(ids, logits: .all)
        let chunked = try model.makeSession(maxContext: 64, maxChunk: 7).forward(ids, logits: .all)
        let s = try model.makeSession(maxContext: 64)
        var stepwise: [Float] = []
        for id in ids { stepwise += try s.forward([id], logits: .all) }
        #expect(whole == again)
        for (name, other) in [("chunked", chunked), ("stepwise", stepwise)] {
            let c = Comparison(other, whole, atol: 1e-4, rtol: 1e-3)
            #expect(c.passed, "\(m.name) \(name): \(c)")
        }
    }

    /// Below the matrix-kernel threshold, chunking does not change a bit.
    @Test(arguments: GPUOpsTests.models)
    func chunkingIsBitExact(_ m: Model) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try Self.load(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let whole = try model.makeSession(maxContext: 64).forward(ids, logits: .all)
        let chunked = try model.makeSession(maxContext: 64, maxChunk: 3).forward(ids, logits: .all)
        let s = try model.makeSession(maxContext: 64)
        var stepwise: [Float] = []
        for id in ids { stepwise += try s.forward([id], logits: .all) }
        #expect(whole == chunked)
        #expect(whole == stepwise)
    }

    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func greedyMatchesReference(_ m: Model) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try Self.load(m)
        let g = try GreedyReference.load(m.name)
        let session = try model.makeSession(maxContext: g.prompt_ids.count + g.generated.count)
        let out = try session.generateGreedy(prompt: g.prompt_ids, maxNewTokens: g.generated.count, stopAtEOS: false)
        #expect(out == g.generated)
        if let i = zip(out, g.generated).enumerated().first(where: { $0.element.0 != $0.element.1 })?.offset {
            Issue.record("\(m.name): first divergence at step \(i), reference margin \(g.margins[i])")
        }
    }

    @Test func tinyModelTellsTheReferenceStory() throws {
        let m = GPUOpsTests.models[1]
        try #require(m.available, "model weights not downloaded")
        let model = try Self.load(m)
        let tok = try loadTokenizer(directory: m.weights)
        let prompt = try tok.encode("Once upon a time", addBOS: true)
        let g = try GreedyReference.load(m.name)
        #expect(prompt == g.prompt_ids)
        let out = try model.makeSession(maxContext: 128).generateGreedy(prompt: prompt, maxNewTokens: 20)
        #expect(tok.decode(out).hasPrefix(", there was a little girl named Lily."))
    }

    @Test func sessionRejectsOverflowAndResets() throws {
        let model = try Self.load(GPUOpsTests.models[0])
        let s = try model.makeSession(maxContext: 4)
        _ = try s.forward([2, 3, 4])
        #expect(throws: EngineError.self) { try s.forward([5, 6]) }
        #expect(s.position == 3)
        s.reset()
        _ = try s.forward([2, 3, 4, 5])
        #expect(s.position == 4)
    }
}
