import Foundation
import Testing
@testable import MetalChicken

/// Speculative decoding in the scheduler (models with an MTP head: the
/// synthetic Qwen4 fixtures carry a random one). Every request gets its
/// solo tokens whatever is speculated; the batched head drafts exactly what
/// `Session.generateSpeculative` drafts alone.
@Suite struct SchedulerSpeculativeTests {
    static let models = ["synthetic-qwen4", "synthetic-qwen4-int4", "synthetic-qwen4-linears-int4"]
    static let chunk = SchedulerTests.chunk, context = SchedulerTests.context

    static func load(_ name: String) throws -> MetalChicken.Model {
        try MetalChicken.Model(directory: TestPaths.fixtures.appendingPathComponent("models/\(name)"), context: MetalContext())
    }

    /// Runs `prompts` (request i submitted before step arrivals[i]) to the end.
    static func run(_ sched: Scheduler, _ prompts: [[Int]], maxNew: [Int], arrivals: [Int],
                    sampling: (Int) -> SamplingParams? = { _ in nil }, stopAtEOS: Bool = true,
                    check: (Scheduler) -> Void = { _ in }) throws -> (log: SchedulerTests.Log, index: [Int: Int]) {
        let log = SchedulerTests.Log()
        var index: [Int: Int] = [:]
        var step = 0
        repeat {
            for i in prompts.indices where arrivals[i] == step {
                index[try sched.submit(prompt: prompts[i], maxNewTokens: maxNew[i], sampling: sampling(i),
                                       stopAtEOS: stopAtEOS)] = i
            }
            if try sched.step() { check(sched) }
            step += 1
        } while sched.counts != (0, 0) || step <= arrivals.max()!
        return (log, index)
    }

    /// Solo generateSpeculative (greedy, the head's drafts) on a fresh
    /// session with the scheduler's chunks: tokens, stats and drafts.
    static func soloSpeculative(_ model: MetalChicken.Model, _ prompt: [Int], _ maxNew: Int)
        throws -> (tokens: [Int], stats: SpeculativeStats, drafts: [Int: DraftRecord]) {
        let s = try model.makeSession(maxContext: context, maxChunk: chunk)
        s.recordDrafts = true
        let t = try s.generateSpeculative(prompt: prompt, maxNewTokens: maxNew, stopAtEOS: false)
        return (t, s.lastSpeculativeStats, s.lastSpeculativeDrafts)
    }

    /// Every draft the scheduler's head made for a request (token and the
    /// bits of its logits row) equals solo's for the same token; returns how
    /// many were compared.
    static func compareDrafts(_ sched: Scheduler, _ id: Int, _ solo: [Int: DraftRecord], _ what: String) -> Int {
        var n = 0
        for (j, d) in sched.draftLog[id] ?? [:] {
            guard let o = solo[j] else { continue }
            #expect(d == o, "\(what) token \(j)")
            n += 1
        }
        return n
    }

    /// Five requests, always speculating with the head: each gets its solo
    /// greedy tokens, its verify steps and accepted drafts are solo's, and
    /// its drafts (with their logits bits) are those of generateSpeculative
    /// alone, though its head rows shared steps with the others' (verify
    /// rows, last chunks of 16+ tokens, fills).
    @Test(arguments: models)
    func headDraftsMatchSolo(_ name: String) throws {
        let model = try Self.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let lengths = [37, 7, 18, 12, 5], maxNew = [9, 14, 6, 11, 10]
        let prompts = lengths.indices.map { SchedulerTests.prompt(ids, $0, lengths[$0]) }
        var log = SchedulerTests.Log()
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 40,
                                                maxSessions: 4, speculativeMaxDecoding: 100),
                                  onEvent: { log.record($0) })
        sched.recordDrafts = true
        #expect(sched.speculative)
        let (_, index) = try Self.run(sched, prompts, maxNew: maxNew, arrivals: [0, 0, 0, 0, 0], stopAtEOS: false)
        var total = SpeculativeStats()
        for (id, i) in index {
            let alone = try Self.soloSpeculative(model, prompts[i], maxNew[i])
            #expect(alone.tokens == (try SchedulerTests.solo(model, prompts[i], maxNew[i], stopAtEOS: false)))
            #expect(log.tokens[id] == alone.tokens, "\(name) request \(i)")
            // Solo also drafts after its last verify step; the scheduler does not.
            let n = Self.compareDrafts(sched, id, alone.drafts, "\(name) request \(i)")
            #expect(n == sched.draftLog[id]?.count && n >= alone.drafts.count - 1, "\(name) request \(i)")
            total.cycles += alone.stats.cycles
            total.accepted += alone.stats.accepted
        }
        #expect(sched.speculativeStats == total && total.cycles > 0, "\(sched.speculativeStats) vs \(total)")
    }

    /// Speculation turning on and off (at most 2 decoding), requests
    /// arriving over time: a draft depends only on its token's position
    /// (the head's row there sees the main model's streams and the head's
    /// cache, both the same whatever was speculated), so every draft a
    /// verify step uses equals solo generateSpeculative's for that token.
    @Test(arguments: models)
    func headDraftsMatchSoloByPosition(_ name: String) throws {
        let model = try Self.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let lengths = [45, 7, 30, 12, 21, 3], maxNew = [9, 14, 6, 11, 12, 16]
        let prompts = lengths.indices.map { SchedulerTests.prompt(ids, $0, lengths[$0]) }
        var log = SchedulerTests.Log()
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 24,
                                                maxSessions: 3, speculativeMaxDecoding: 2),
                                  onEvent: { log.record($0) })
        sched.recordDrafts = true
        let (_, index) = try Self.run(sched, prompts, maxNew: maxNew, arrivals: [0, 0, 2, 2, 5, 9], stopAtEOS: false)
        var compared = 0
        for (id, i) in index {
            let alone = try Self.soloSpeculative(model, prompts[i], maxNew[i])
            #expect(log.tokens[id] == alone.tokens, "\(name) request \(i)")
            compared += Self.compareDrafts(sched, id, alone.drafts, "\(name) request \(i)")
        }
        #expect(compared >= 10 && sched.speculativeStats.cycles > compared / 2, "\(compared) \(sched.speculativeStats)")
    }

    enum Guesser: String, CaseIterable, Sendable { case right, wrong, mixed }

    /// Drafts replaced by a guesser (right, wrong or mixed, so verify steps
    /// accept, roll back or both), greedy and sampled requests arriving over
    /// time, more requests than sessions (reused after rollbacks), and
    /// speculation only while at most 2 are decoding (it starts and stops,
    /// the head filling its cache meanwhile): each gets its solo tokens and
    /// finish reason; steps stay within their rows. The head's drafts (made
    /// for both outcomes, then replaced) of greedy requests are solo's.
    @Test(arguments: models, Guesser.allCases)
    func guessesMatchSolo(_ name: String, guesser: Guesser) throws {
        let model = try Self.load(name)
        for sampled in [false, true] { try guessesMatchSolo(model, name, guesser, sampled) }
    }

    func guessesMatchSolo(_ model: MetalChicken.Model, _ name: String, _ guesser: Guesser, _ sampled: Bool) throws {
        let ids = try ReferenceFixture(name).inputIDs
        let lengths = [45, 7, 30, 12, 21, 3], maxNew = [6, 13, 4, 10, 8, 12]
        let arrivals = [0, 0, 2, 2, 5, 9]
        let prompts = lengths.indices.map { SchedulerTests.prompt(ids, $0, lengths[$0]) }
        let truth = try prompts.indices.map {
            try SchedulerTests.solo(model, prompts[$0], maxNew[$0], sampling: SchedulerTests.sampling($0, sampled))
        }
        let v = model.arch.vocabSize
        var log = SchedulerTests.Log()
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 24,
                                                maxSessions: 3, speculativeMaxDecoding: 2),
                                  onEvent: { log.record($0) })
        var index: [Int: Int] = [:]
        sched.draftOverride = { id, out in
            let t = truth[index[id]!], right = out.count < t.count ? t[out.count] : 0
            switch guesser {
            case .right: return right
            case .wrong: return (right + 1) % v
            case .mixed: return out.count % 3 == 0 ? (right + 1) % v : right
            }
        }
        sched.recordDrafts = true
        var maxRows = 0
        // Ids are given in submission order, from 0.
        for i in prompts.indices { index[i] = i }
        let (_, got) = try Self.run(sched, prompts, maxNew: maxNew, arrivals: arrivals,
                                    sampling: { SchedulerTests.sampling($0, sampled) },
                                    check: { s in maxRows = max(maxRows, s.lastStep.reduce(0) { $0 + $1.tokens }) })
        #expect(got == index)
        #expect(maxRows <= 24)
        for i in prompts.indices {
            #expect(log.tokens[i] == truth[i], "\(name) \(guesser) sampled \(sampled) request \(i)")
            let stopped = truth[i].count < maxNew[i] || Set(model.arch.eosTokenIDs).contains(truth[i].last!)
            #expect(log.finished[i] == (stopped ? .stop : .length))
        }
        var compared = 0
        for i in prompts.indices where SchedulerTests.sampling(i, sampled) == nil {
            let alone = try Self.soloSpeculative(model, prompts[i], maxNew[i])
            compared += Self.compareDrafts(sched, i, alone.drafts, "\(name) \(guesser) request \(i)")
        }
        #expect(compared >= 8, "\(compared)")
        let st = sched.speculativeStats
        #expect(st.cycles > 0, "\(st)")
        switch guesser {
        case .right: #expect(st.accepted == st.cycles, "\(st)")
        case .wrong: #expect(st.accepted == 0, "\(st)")
        case .mixed: #expect(st.accepted > 0 && st.accepted < st.cycles, "\(st)")
        }
    }

    /// A right draft that is a stop token: not verified (the runner keeps
    /// a matching draft, which must not end the request), so the request
    /// takes a plain step and stops there with the same tokens, for greedy
    /// and sampled requests.
    @Test(arguments: models)
    func stopOnAVerifiedDraft(_ name: String) throws {
        let model = try Self.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        for sampled in [false, true] {
            let prompt = SchedulerTests.prompt(ids, 4, 9), params = SchedulerTests.sampling(0, sampled)
            let free = try SchedulerTests.solo(model, prompt, 16, sampling: params, stopAtEOS: false)
            // Right drafts: tokens 1-2, 3-4, ... come from verify steps; stop
            // at an odd index (a verify's first token) seen there first.
            guard let f = stride(from: 3, to: free.count - 1, by: 2).first(where: { !free[..<$0].contains(free[$0]) })
            else { Issue.record("no stop candidate"); continue }
            var log = SchedulerTests.Log()
            let sched = try Scheduler(model: model,
                                      config: .init(maxContext: Self.context, chunkTokens: Self.chunk, maxSessions: 1,
                                                    speculativeMaxDecoding: 1),
                                      onEvent: { log.record($0) })
            sched.draftOverride = { _, out in out.count < free.count ? free[out.count] : 0 }
            let id = try sched.submit(prompt: prompt, maxNewTokens: 16, sampling: params, stopAtEOS: false,
                                      stopTokens: [free[f]])
            try sched.runUntilIdle()
            #expect(log.tokens[id] == Array(free[...f]), "\(name) sampled \(sampled)")
            #expect(log.finished[id] == .stop)
            // The stop token itself is never verified as a draft (a kept draft
            // must not end a request): that step is a plain one.
            #expect(sched.speculativeStats.cycles == (f + 1) / 2 - 1 && sched.speculativeStats.accepted == sched.speculativeStats.cycles)
        }
    }

    /// Without speculation (Config.speculative false, or a limit of 0) no
    /// verify steps run and the tokens are the same.
    @Test(arguments: [false, true])
    func offGivesTheSameTokens(_ limitZero: Bool) throws {
        let name = "synthetic-qwen4"
        let model = try Self.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let prompts = [SchedulerTests.prompt(ids, 0, 25), SchedulerTests.prompt(ids, 1, 9)], maxNew = [8, 8]
        var log = SchedulerTests.Log()
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, maxSessions: 2,
                                                speculative: limitZero, speculativeMaxDecoding: limitZero ? 0 : nil),
                                  onEvent: { log.record($0) })
        #expect(sched.speculative == limitZero)
        _ = try Self.run(sched, prompts, maxNew: maxNew, arrivals: [0, 0], stopAtEOS: false)
        #expect(sched.speculativeStats.cycles == 0)
        for i in prompts.indices {
            #expect(log.tokens[i] == (try SchedulerTests.solo(model, prompts[i], maxNew[i], stopAtEOS: false)))
        }
    }
}
