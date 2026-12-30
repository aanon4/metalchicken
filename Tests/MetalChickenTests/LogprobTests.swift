import Foundation
import Testing
@testable import MetalChicken

/// `token_logprobs` against a double-precision CPU log softmax: the chosen
/// token's log-probability, the top alternatives in order (larger logit
/// first, ties to the lower id, NaNs never listed), and no dependence on
/// the threadgroup size.
@Suite struct LogprobTests {
    static func gpu(_ rows: [[Float]], chosen: [Int], top: [Int], threads: Int? = nil) throws -> [TokenLogprobs] {
        let ctx = try MetalContext.accurate()
        let ops = Ops(context: ctx)
        let l = try ctx.floatBuffer(rows.flatMap { $0 })
        let c = try ctx.int32Buffer(chosen.map(Int32.init))
        let results = try ctx.floatBuffer(count: chosen.count * TokenLogprobs.words)
        try ctx.run { enc in
            try ops.tokenLogprobs(enc, logits: BufferSlice(l), vocab: rows[0].count, rows: chosen.indices.map {
                LogprobRow(logitsRow: $0 % rows.count, chosen: BufferSlice(c, offset: $0 * 4), top: top[$0], out: $0)
            }, results: results, threads: threads)
        }
        return chosen.indices.map { TokenLogprobs(results: results, row: $0, top: top[$0]) }
    }

    static func reference(_ l: [Float], chosen: Int, top: Int) -> (Double, [(Int, Double)]) {
        let ok = l.indices.filter { !l[$0].isNaN }
        let m = Double(ok.map { l[$0] }.max()!)
        let lse = m + log(ok.reduce(0.0) { $0 + exp(Double(l[$1]) - m) })
        let order = ok.sorted { l[$0] > l[$1] || (l[$0] == l[$1] && $0 < $1) }
        return (Double(l[chosen]) - lse, order.prefix(top).map { ($0, Double(l[$0]) - lse) })
    }

    @Test(arguments: [300, 151_936])
    func matchesReference(vocab: Int) throws {
        let rows = (0..<3).map { SamplingTests.logits(vocab, seed: UInt64(vocab * 3 + $0)) }
        let chosen = [0, 5, vocab - 1, 11, 3, 42]
        let top = [0, 1, 5, 20, 20, 3]
        let got = try Self.gpu(rows, chosen: chosen, top: top)
        for (k, g) in got.enumerated() {
            let (lp, alts) = Self.reference(rows[k % 3], chosen: chosen[k], top: top[k])
            #expect(abs(Double(g.logprob) - lp) < 1e-4, "row \(k): \(g.logprob) vs \(lp)")
            #expect(g.top.map(\.token) == alts.map(\.0), "row \(k)")
            for (a, b) in zip(g.top, alts) { #expect(abs(Double(a.logprob) - b.1) < 1e-4) }
        }
        // Ties (ids 3, 5, vocab - 1 share a value) listed by id; NaN (id 7) never.
        #expect(!got[3].top.contains { $0.token == 7 })
    }

    @Test func threadCountDoesNotMatter() throws {
        let rows = [SamplingTests.logits(50_000, seed: 9)]
        let chosen = [1, 2, 3, 4], top = [20, 7, 0, 20]
        let a = try Self.gpu(rows, chosen: chosen, top: top)
        for t in [32, 64, 96, 256, 1024] {
            let b = try Self.gpu(rows, chosen: chosen, top: top, threads: t)
            #expect(a == b, "threads \(t)")
        }
    }

    @Test func fewerTokensThanAlternatives() throws {
        var l = [Float](repeating: .nan, count: 40)
        l[9] = 1; l[2] = 1; l[30] = 0.5
        let g = try Self.gpu([l], chosen: [30], top: [20])[0]
        #expect(g.top.map(\.token) == [2, 9, 30])
        let lse = log(2 * exp(1.0) + exp(0.5))
        #expect(abs(Double(g.logprob) - (0.5 - lse)) < 1e-5)
    }
}

/// Scheduler logprobs: each token's report is the raw log softmax of the
/// logits its solo run gives at that position (replayed one token at a time:
/// the same per-row kernels, so the same bits), for greedy and sampled
/// requests, with batch mates, and for both tokens of accepted verify steps.
@Suite struct SchedulerLogprobTests {
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func matchesSoloLogits(_ m: ReferenceHarnessTests.Model) throws {
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let lengths = [25, 6, 13], maxNew = [7, 9, 6], tops = [0, 5, 20]
        let prompts = lengths.indices.map { SchedulerTests.prompt(ids, $0, lengths[$0]) }
        let sampling = [nil, SamplingParams(temperature: 0.9, topK: 30, seed: 3), nil]
        let truth = try prompts.indices.map {
            try SchedulerTests.solo(model, prompts[$0], maxNew[$0], sampling: sampling[$0], stopAtEOS: false)
        }
        let log = SchedulerTests.Log()
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: SchedulerTests.context, chunkTokens: SchedulerTests.chunk,
                                                maxSessions: 3, speculativeMaxDecoding: 3, secondDraftMaxDecoding: 3, decodeStepCosts: []),
                                  onEvent: { log.record($0) })
        // Right drafts (where the model speculates): verify steps keep both tokens.
        sched.draftOverride = { id, out in out.count < truth[id].count ? truth[id][out.count] : 0 }
        for i in prompts.indices {
            _ = try sched.submit(prompt: prompts[i], maxNewTokens: maxNew[i], sampling: sampling[i], stopAtEOS: false,
                                 logprobs: tops[i])
        }
        try sched.runUntilIdle()
        sched.speculative ? #expect(sched.speculativeStats.accepted > sched.speculativeStats.cycles) : ()
        let v = model.arch.vocabSize
        for i in prompts.indices {
            #expect(log.tokens[i] == truth[i])
            let got = log.logprobs[i] ?? []
            #expect(got.count == truth[i].count)
            let want = try Self.reference(model, prompts[i], truth[i], top: tops[i])
            for (k, g) in got.enumerated() {
                #expect(abs(Double(g.logprob) - want[k].0) < 1e-4, "\(m.name) request \(i) token \(k)")
                #expect(g.top.map(\.token) == want[k].1.map(\.0), "\(m.name) request \(i) token \(k)")
                for (a, b) in zip(g.top, want[k].1) { #expect(abs(Double(a.logprob) - b.1) < 1e-4) }
            }
        }
        _ = v
    }

    /// The reference log-probabilities of `tokens` generated after `prompt`
    /// (solo, one token at a time after the prompt's chunks).
    static func reference(_ model: MetalChicken.Model, _ prompt: [Int], _ tokens: [Int], top: Int) throws
        -> [(Double, [(Int, Double)])] {
        let s = try model.makeSession(maxContext: SchedulerTests.context, maxChunk: SchedulerTests.chunk)
        var l = try s.forward(prompt, logits: .last)
        var out: [(Double, [(Int, Double)])] = []
        for (k, t) in tokens.enumerated() {
            out.append(LogprobTests.reference(l, chosen: t, top: top))
            if k + 1 < tokens.count { l = try s.forward([t], logits: .last) }
        }
        return out
    }
}
