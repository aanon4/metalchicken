import Foundation
import Testing
@testable import MetalChicken

/// Pre-queued decode steps with GPU-side sampling.
@Suite(.serialized) struct DecodeWindowTests {
    static let models = ReferenceHarnessTests.models

    /// Every window size reproduces the transformers greedy text, keeps the
    /// requested number of steps in flight, and leaves the session where a
    /// step-by-step loop would.
    @Test(arguments: ReferenceHarnessTests.endToEndModels, [1, 2, 3])
    func windowMatchesReference(_ m: ReferenceHarnessTests.Model, window: Int) throws {
        try #require(m.available, "model weights not downloaded")
        let g = try GreedyReference.load(m.name)
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
        let s = try model.makeSession(maxContext: g.prompt_ids.count + g.generated.count + 4)
        var streamed: [Int] = []
        let out = try s.generateGreedy(prompt: g.prompt_ids, maxNewTokens: g.generated.count, stopAtEOS: false,
                                       window: window) { streamed.append($0) }
        #expect(out == g.generated && streamed == out)
        #expect(s.lastMaxInFlight == window)
        #expect(s.position == g.prompt_ids.count + g.generated.count - 1)
        // The cache is consistent: feeding the last token continues the text
        // exactly as a fresh step-by-step session would.
        let next = try s.forward([out.last!])
        let ref = try model.makeSession(maxContext: g.prompt_ids.count + g.generated.count + 4)
        _ = try ref.forward(g.prompt_ids)
        for t in out.dropLast() { _ = try ref.forward([t]) }
        #expect(next == (try ref.forward([out.last!])))
    }

    /// Stopping mid-window: queued steps past the stop are discarded, the
    /// stop token is the last one delivered, and the position excludes the
    /// discarded steps.
    @Test(arguments: [1, 3])
    func stopDiscardsQueuedSteps(window: Int) throws {
        let m = Self.models[0]
        let g = try GreedyReference.load(m.name)
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
        let stopAt = 5
        let s = try model.makeSession(maxContext: 64)
        let out = try s.generateGreedy(prompt: g.prompt_ids, maxNewTokens: 20, stopAtEOS: false,
                                       stopTokens: [g.generated[stopAt]], window: window)
        let first = g.generated.firstIndex(of: g.generated[stopAt])!
        #expect(out == Array(g.generated[...first]))
        #expect(s.position == g.prompt_ids.count + out.count - 1)
    }

    /// Recurrent state (Qwen4): steps queued past a stop have already run,
    /// but they wrote other state slots, so continuing after the stop gives
    /// exactly what a fresh step-by-step session gives.
    @Test(arguments: [1, 2, 3])
    func stopKeepsRecurrentStateConsistent(window: Int) throws {
        let m = ReferenceHarnessTests.endToEndModels.first { $0.name == Qwen4ReferenceTests.name }!
        let g = try GreedyReference.load(m.name)
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
        #expect(model.isHybrid)
        let stopAt = 4
        let s = try model.makeSession(maxContext: 64)
        let out = try s.generateGreedy(prompt: g.prompt_ids, maxNewTokens: 20, stopAtEOS: false,
                                       stopTokens: [g.generated[stopAt]], window: window)
        let first = g.generated.firstIndex(of: g.generated[stopAt])!
        #expect(out == Array(g.generated[...first]))
        let cont = try s.generateGreedy(prompt: [out.last!], maxNewTokens: 6, stopAtEOS: false, window: window)
        let ref = try model.makeSession(maxContext: 64)
        _ = try ref.forward(g.prompt_ids)
        var tokens = Array(out.dropLast())
        for t in tokens { _ = try ref.forward([t]) }
        var next = out.last!
        var refCont: [Int] = []
        for _ in 0..<6 { let l = try ref.forward([next]); next = argmax(l); refCont.append(next); tokens.append(next) }
        #expect(cont == refCont)
        #expect(Array(cont.prefix(g.generated.count - first - 1)) == Array(g.generated[(first + 1)...].prefix(6)))
    }

    @Test func singleTokenAndLongPrompt() throws {
        let m = Self.models[0]
        let g = try GreedyReference.load(m.name)
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate())
        let one = try model.makeSession(maxContext: 64).generateGreedy(prompt: g.prompt_ids, maxNewTokens: 1,
                                                                        stopAtEOS: false)
        #expect(one == [g.generated[0]])
        // Prefill split into chunks of 3 still samples from the last chunk.
        let s = try model.makeSession(maxContext: 64, maxChunk: 3)
        let out = try s.generateGreedy(prompt: g.prompt_ids, maxNewTokens: 8, stopAtEOS: false, window: 3)
        #expect(out == Array(g.generated.prefix(8)))
    }

    /// Multi-node: pre-queued steps chain across step boundaries through the
    /// shared event; every rank produces the reference text.
    @Test(arguments: [2, 4])
    func multiNodeWindow(worldSize: Int) throws {
        for m in Self.models where m.available {
            let g = try GreedyReference.load(m.name)
            let out = try PartitionedExecutionTests.runRanks(m, worldSize: worldSize,
                                                             maxContext: g.prompt_ids.count + g.generated.count) { s in
                let t = try s.generateGreedy(prompt: g.prompt_ids, maxNewTokens: g.generated.count,
                                             stopAtEOS: false, window: 3)
                return (t, s.lastMaxInFlight)
            }
            #expect(out.allSatisfy { $0.0 == g.generated && $0.1 == 3 }, "\(m.name) x\(worldSize)")
        }
    }
}
