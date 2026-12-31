import Foundation
import Testing
@testable import MetalChicken

/// Steps the runner encodes while the one before them runs (`StepRunner.
/// stepsAhead`): used only where everything their encoding depends on came
/// true, so tokens, log-probabilities and the head's drafts keep their bits.
@Suite struct StepsAheadTests {
    struct Outcome: Equatable {
        var tokens: [Int: [Int]] = [:]
        var logprobs: [Int: [TokenLogprobs]] = [:]
        var drafts: [Int: [Int: DraftRecord]] = [:]
        var more: [Int: [Int: [DraftRecord]]] = [:]
    }

    /// Requests arriving over time, greedy and sampled, one with log-
    /// probabilities; drafts right, wrong and half right in turn.
    static func run(_ model: MetalChicken.Model, _ ids: [Int], ahead: Int, truth: [Int: [Int]]? = nil, lengths: [Int] = [7, 20, 3, 11], drafts: Int = 2, pieces: Int = 0) throws
        -> (Outcome, steps: Int, hits: Int) {
        let v = model.arch.vocabSize
        var out = Outcome()
        var config = Scheduler.Config(maxContext: 96, chunkTokens: 16, stepTokens: 40, maxSessions: 3,
                                      speculativeMaxDecoding: 100, secondDraftMaxDecoding: 100, decodeStepCosts: [], headDrafts: drafts, thirdDraftMaxDecoding: 100)
        config.copiedDrafts = false              // CopiedDraftsTests: with them
        let sched = try Scheduler(model: model, config: config, onEvent: { e in
            if case .token(let r, let t, let lp) = e {
                out.tokens[r, default: []].append(t)
                if let lp { out.logprobs[r, default: []].append(lp) }
            }
        })
        sched.runner.stepsAhead = ahead
        sched.runner.batch.startLayers = pieces
        sched.runner.leastLikely = 0
        sched.runner.encodesAheadAlways = true
        sched.recordDrafts = true
        if let truth {
            sched.draftOverride = { id, o in
                guard let t = truth[id], o.count < t.count else { return 0 }
                return o.count % 5 == 3 ? (t[o.count] + 1) % v : t[o.count]
            }
        }
        for (i, n) in lengths.enumerated() {
            _ = try sched.submit(prompt: SchedulerTests.prompt(ids, i, n), maxNewTokens: 24 - 3 * i,
                                 sampling: i % 2 == 1 ? SamplingParams(temperature: 0.8, topP: 0.95, seed: 7) : nil,
                                 stopAtEOS: false, logprobs: i == 2 ? 3 : nil)
            for _ in 0..<4 { _ = try sched.step() }
        }
        try sched.runUntilIdle()
        out.drafts = sched.draftLog
        out.more = sched.moreDraftsLog
        return (out, sched.runner.aheadStats.steps, sched.runner.aheadStats.hits)
    }

    /// Steps sent to the GPU in pieces while the rest is encoded (`performance.startLayers`), decode steps and
    /// prompt chunks: the same bits.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func piecesKeepTheBits(_ m: ReferenceHarnessTests.Model) throws {
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext.accurate()), ids = try ReferenceFixture(m.name).inputIDs
        let whole = try Self.run(model, ids, ahead: 0).0, truth = model.mtp == nil ? nil : whole.tokens
        let plain = truth == nil ? whole : try Self.run(model, ids, ahead: 0, truth: truth).0
        for (pieces, ahead) in [(1, 0), (2, 3)] {
            #expect(try Self.run(model, ids, ahead: ahead, truth: truth, pieces: pieces).0 == plain, "\(m.name) \(pieces)")
        }
        // The pieces: one layer, four, the rest.
        let batch = try model.makeBatch(maxContext: 64, maxWindow: 1), s = try model.makeSession(maxContext: 64, maxWindow: 1, batch: batch)
        for (startLayers, pieces) in [(0, 1), (1, model.layers.count > 5 ? 3 : model.layers.count > 1 ? 2 : 1)] {
            batch.startLayers = startLayers
            s.writeInputs(slot: 0, tokens: [ids[0]], startPosition: s.position)
            let running = try batch.startStep([s.stepEntry(row: 0, tokens: 1, headRows: 1, logitRow: 0, sample: nil)], slot: 0)
            try batch.finish(running)
            #expect(running.buffers.count >= pieces && (startLayers > 0 || running.buffers.count <= 2), "\(m.name): \(running.buffers.count)")
        }
    }

    @Test(arguments: ["synthetic-qwen4", "synthetic-qwen4-linears-int4", "synthetic-mla", "synthetic-gpt-oss",
                      "synthetic-granite-moe", "synthetic-llama"])
    func sameBits(_ name: String) throws {
        let model = try SchedulerSpeculativeTests.load(name), ids = try ReferenceFixture(name).inputIDs
        let truth = model.mtp == nil ? nil : try Self.run(model, ids, ahead: 0).0.tokens
        let (plain, _, none) = try Self.run(model, ids, ahead: 0, truth: truth)
        #expect(none == 0)
        for ahead in [2, 1000] {
            let (o, steps, hits) = try Self.run(model, ids, ahead: ahead, truth: truth)
            #expect(o == plain, "\(name), \(ahead) ahead")
            // Without drafts one step is possible: only requests coming and
            // going change it. (1000 asks for more than the queue has.)
            if model.mtp == nil { #expect(hits > steps * 3 / 4, "\(name): \(hits) of \(steps)") }
            #expect(hits > (ahead == 2 ? 0 : steps / 3) && hits <= steps, "\(name): \(hits) of \(steps)")
        }
        if model.mtp != nil {   // four drafts: more outcomes than are encoded
            let plain = try Self.run(model, ids, ahead: 0, truth: truth, drafts: 4).0
            let (o, _, hits) = try Self.run(model, ids, ahead: 1000, truth: truth, drafts: 4)
            #expect(o == plain && hits > 0, "\(name): \(hits) of four drafts")
        }
        // One request: every outcome fits. Not guessed: the first step that
        // needs a larger logits buffer, the last (it makes no draft).
        for n in [7, 20] {
            let alone = try Self.run(model, ids, ahead: 0, truth: truth, lengths: [n]).0
            let (o, steps, hits) = try Self.run(model, ids, ahead: 1000, truth: truth, lengths: [n])
            #expect(o == alone && hits >= steps - 2 && steps > 6, "\(name): \(hits) of \(steps)")
        }
    }

    /// A constrained request's masks are copied as a step is encoded, so its
    /// steps are not encoded ahead.
    @Test func masksAreNotGuessed() throws {
        let model = try SchedulerSpeculativeTests.load("synthetic-llama"), words = (model.arch.vocabSize + 31) / 32
        let r = try StepRunner(model: model, config: .init(maxContext: 32, maxRows: 16, maxSessions: 1))
        #expect(try r.reserve())
        var last = 5
        for k in 0..<4 {
            var mask = [UInt32](repeating: 0, count: words)
            mask[0] = 1 << UInt32(k + 1)
            let e = StepManifest.Entry(requestID: 1, tokens: [last], startPosition: k, logits: .last, sample: .init(masks: [mask]))
            last = try r.run(StepManifest(step: k, entries: [e], starts: k == 0 ? [.init(requestID: 1)] : []))[0].tokens[0]
            #expect(last == k + 1)
        }
        #expect(r.aheadStats.encoded == 0)
    }
}
