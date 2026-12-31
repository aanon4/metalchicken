import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Speculative decoding in the scheduler (models with an MTP head: the
/// synthetic Qwen4 fixtures carry a random one). Every request gets its
/// solo tokens whatever is speculated; the batched head drafts exactly what
/// `Session.generateSpeculative` drafts alone.
@Suite struct SchedulerSpeculativeTests {
    static let models = ["synthetic-qwen4", "synthetic-qwen4-wide", "synthetic-qwen4-int4", "synthetic-qwen4-linears-int4"]
    static let chunk = SchedulerTests.chunk, context = SchedulerTests.context

    static func load(_ name: String) throws -> MetalChicken.Model {
        try MetalChicken.Model(directory: TestPaths.fixtures.appendingPathComponent("models/\(name)"), context: MetalContext.accurate())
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
        let log = SchedulerTests.Log()
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 40,
                                                maxSessions: 4, speculativeMaxDecoding: 100, secondDraftMaxDecoding: 0, decodeStepCosts: []),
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
            total.drafted += alone.stats.drafted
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
        let log = SchedulerTests.Log()
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 24,
                                                maxSessions: 3, speculativeMaxDecoding: 2, secondDraftMaxDecoding: 0, decodeStepCosts: []),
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
        for most in [1, 2, 4] {
            var kept = Set<Int>()
            for sampled in [false, true] { kept.formUnion(try guessesMatchSolo(model, name, guesser, sampled, most: most)) }
            #expect(kept == (guesser == .right ? [most] : guesser == .wrong ? [0] : Set(most == 1 ? 0...1 : 0...most)), "\(name) \(guesser) \(most): \(kept)")
        }
    }

    /// `most`: drafts per step. Returns how many the steps that checked that many kept.
    func guessesMatchSolo(_ model: MetalChicken.Model, _ name: String, _ guesser: Guesser, _ sampled: Bool,
                          most: Int) throws -> Set<Int> {
        let ids = try ReferenceFixture(name).inputIDs
        let lengths = [45, 7, 30, 12, 21, 3], maxNew = most > 2 ? [16, 40, 9, 30, 25, 40] : [6, 13, 4, 10, 8, 12]
        let arrivals = [0, 0, 2, 2, 5, 9]
        let prompts = lengths.indices.map { SchedulerTests.prompt(ids, $0, lengths[$0]) }
        let truth = try prompts.indices.map {
            try SchedulerTests.solo(model, prompts[$0], maxNew[$0], sampling: SchedulerTests.sampling($0, sampled))
        }
        let v = model.arch.vocabSize, stepTokens = Self.chunk + (most > 2 ? 10 : 4)
        let log = SchedulerTests.Log()
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: stepTokens,
                                                maxSessions: 3, speculativeMaxDecoding: 2, secondDraftMaxDecoding: most > 1 ? 2 : 0,
                                                decodeStepCosts: [], headDrafts: max(2, most), thirdDraftMaxDecoding: 2),
                                  onEvent: { log.record($0) })
        var index: [Int: Int] = [:], turn = 0
        sched.draftOverride = { id, out in
            let t = truth[index[id]!], right = out.count < t.count ? t[out.count] : 0
            switch guesser {
            case .right: return right
            case .wrong: return (right + 1) % v
            case .mixed:
                guard most > 1 else { return out.count % 3 == 0 ? (right + 1) % v : right }
                // Steps in turn keep none, one, ... all of their drafts.
                let depth = out.count - log.tokens[id]!.count
                if depth == 0 { turn += 1 }
                return turn % (most + 1) == depth ? (right + 1) % v : right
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
        #expect(maxRows <= stepTokens)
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
        case .right: #expect(st.accepted == st.drafted && st.drafted >= st.cycles, "\(st)")
        case .wrong:
            #expect(st.accepted == 0, "\(st)")
            // None is made that could not be checked before the request ends.
            for i in prompts.indices {
                for (k, more) in sched.moreDraftsLog[i] ?? [:] { #expect(more.count <= max(0, min(most - 1, maxNew[i] - k - 2)), "\(i) at \(k)") }
            }
        case .mixed: #expect(st.accepted > 0 && st.accepted < st.drafted, "\(st)")
        }
        #expect(sched.verifyLog.reduce(0) { $0 + $1.drafts } == st.drafted && sched.verifyLog.count == st.cycles)
        return Set(sched.verifyLog.filter { $0.drafts == most }.map(\.kept))
    }

    /// The head's drafts after the first (token and logits bits), made in steps shared
    /// with other requests, are those of the head run alone, one token at a
    /// time: on the main model's streams, then on its own output and draft, again and again.
    @Test(arguments: models)
    func furtherDraftsMatchTheHeadAlone(_ name: String) throws {
        let model = try Self.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let lengths = [25, 7, 12], maxNew = [34, 40, 36]
        let prompts = lengths.indices.map { SchedulerTests.prompt(ids, $0, lengths[$0]) }
        let truth = try prompts.indices.map { try SchedulerTests.solo(model, prompts[$0], maxNew[$0], stopAtEOS: false) }
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 40, maxSessions: 3,
                                                speculativeMaxDecoding: 3, secondDraftMaxDecoding: 3, decodeStepCosts: [], headDrafts: 4, thirdDraftMaxDecoding: 3),
                                  onEvent: { _ in })
        sched.recordDrafts = true
        // Rejects and accepts: every row's output is drafted from.
        sched.draftOverride = { id, out in
            let right = out.count < truth[id].count ? truth[id][out.count] : 0
            return (out.count + id) % 7 == 0 ? (right + 1) % model.arch.vocabSize : right
        }
        _ = try Self.run(sched, prompts, maxNew: maxNew, arrivals: [0, 0, 1], stopAtEOS: false)
        let kept = Set(sched.verifyLog.filter { $0.drafts == 4 }.map(\.kept))
        #expect(kept.isSuperset(of: [1, 4]), "\(kept)")
        let v = min(Session.defaultDraftVocabulary!, model.arch.vocabSize)
        for (i, p) in prompts.enumerated() {
            let s = try model.makeSession(maxContext: Self.context, maxChunk: Self.chunk), seq = p + truth[i]
            var sure = 0.0      // of the last head's draft, by the CPU
            func head(_ next: [Int], _ hidden: MTLBuffer, start: Int) throws -> DraftRecord {
                s.writeInputs(slot: 1, tokens: next, startPosition: start)
                let seg = try s.buildMTPWork(tokens: next.count, hidden: BufferSlice(hidden), slot: 1, start: start, headRows: 1,
                                             vocabulary: v)
                try model.context.run { enc in for w in seg.work { try w.body(enc) } }
                let q = s.logits.contents().bindMemory(to: Float.self, capacity: v)
                let top = (0..<v).map { Double(q[$0]) }.max()!
                sure = 1 / (0..<v).reduce(0.0) { $0 + exp(Double(q[$1]) - top) }
                return DraftRecord(token: (0..<v).max { (q[$0], -$0) < (q[$1], -$1) }!, logits: s.batch.logitsHash(row: 0, count: v))
            }
            var at = 0, compared = 0
            while at < seq.count - 1 {
                let n = at < p.count ? min(Self.chunk, p.count - at) : 1
                _ = try s.forward(Array(seq[at..<(at + n)]))
                let first = try head(Array(seq[(at + 1)..<(at + n + 1)]), s.hybrid!.streams, start: at)
                at += n
                guard at >= p.count else { continue }
                // The head's row at - 1 drafted token at + 1 of the sequence, out index at + 1 - p.count.
                let k = at + 1 - p.count
                if let d = sched.draftLog[i]?[k] { #expect(d == first, "\(name) request \(i) draft \(k)") }
                if let c = sched.confidenceLog[i]?[k] { #expect(abs(c - sure) < 1e-5 * sure) }
                guard let more = sched.moreDraftsLog[i]?[k], !more.isEmpty else { continue }
                // Its output is the last of the n rows.
                let row = model.arch.residual.streams * model.arch.hiddenSize * 4
                let b = s.hybrid!.mtp!.b.contents()
                if n > 1 { b.copyMemory(from: b + (n - 1) * row, byteCount: row) }
                let confidence = try #require(sched.moreConfidenceLog[i]?[k])
                #expect(more.count <= 3 && confidence.count == more.count)
                var last = first
                for (j, d) in more.enumerated() {
                    last = try head([last.token], s.hybrid!.mtp!.b, start: at + j)
                    #expect(last == d, "\(name) request \(i) draft \(k) + \(j + 1)")
                    #expect(abs(confidence[j] - sure) < 1e-5 * sure)
                }
                compared += more.count
            }
            #expect(compared >= 9, "\(name) request \(i): \(compared)")
        }
    }

    /// While a few requests have a better priority than the rest, only they
    /// draft (with second drafts), however many are decoding (three or more). Otherwise the
    /// limits on the number decoding hold. Same tokens; steps stay within
    /// their rows, also with little room beside a chunk.
    @Test(arguments: models, [24, 25, 40])
    func priorityGetsTheDrafts(_ name: String, stepTokens: Int) throws {
        let model = try Self.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let prompts = (0..<4).map { SchedulerTests.prompt(ids, $0, 7 + $0) }
        let truth = try prompts.map { try SchedulerTests.solo(model, $0, 14, stopAtEOS: false) }
        func run(_ priorities: [Int], upTo: Int = 2, seconds: Int = 1, favour: Int = 2) throws -> [(request: Int, drafts: Int, kept: Int)] {
            let log = SchedulerTests.Log()
            let sched = try Scheduler(model: model,
                                      config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: stepTokens,
                                                    maxSessions: 4, speculativeMaxDecoding: upTo,
                                                    secondDraftMaxDecoding: seconds, decodeStepCosts: [],
                                                    favouredMaxDecoding: favour, headDrafts: 2),
                                      onEvent: { log.record($0) })
            sched.recordDrafts = true
            sched.draftOverride = { id, out in out.count < truth[id].count ? truth[id][out.count] : 0 }
            for (i, priority) in priorities.enumerated() {
                _ = try sched.submit(prompt: prompts[i], maxNewTokens: 14, stopAtEOS: false, priority: priority)
            }
            var steps: [(request: Int, drafts: Int, kept: Int)] = []
            var seen = 0
            while try sched.step() {
                #expect(sched.lastStep.reduce(0) { $0 + $1.tokens } <= stepTokens)
                // Steps in which all were decoding (prompts have 7+ tokens).
                if sched.lastStep.count == priorities.count, sched.lastStep.allSatisfy({ $0.tokens <= 3 }) { steps += sched.verifyLog[seen...] }
                seen = sched.verifyLog.count
            }
            for i in priorities.indices { #expect(log.tokens[i] == truth[i], "\(name) request \(i)") }
            return steps
        }
        let room = stepTokens - Self.chunk
        let favoured = try run([1, 0, 1, 1])
        #expect(favoured.allSatisfy { $0.request == 1 } && favoured.isEmpty == (room < 5))
        if room >= 6 { #expect(favoured.contains { $0.drafts == 2 }) }
        #expect(try run([0, 0, 0, 0]).isEmpty)
        #expect(try run([1, 0, 1, 1], upTo: 0).isEmpty, "0: never")
        #expect(try run([1, 0, 1, 1], favour: 0).isEmpty)
        if room >= 8 {
            let once = try run([1, 0, 1, 1], seconds: 0)
            #expect(!once.isEmpty && once.allSatisfy { $0.request == 1 && $0.drafts == 1 })
            #expect(Set(try run([1, 0, 0, 2]).map(\.request)) == [1, 2])
            // Three share the best priority: nobody is favoured.
            #expect(try run([0, 0, 0, 1]).isEmpty)
            #expect(Set(try run([0, 0, 0, 1], upTo: 4).map(\.request)) == [0, 1, 2, 3])
            // Favoured: the others do not draft though all four could.
            #expect(Set(try run([1, 0, 1, 1], upTo: 4).map(\.request)) == [1])
            // Three decoding are enough to favour one, two are not.
            #expect(Set(try run([1, 0, 1]).map(\.request)) == [1])
            #expect(Set(try run([1, 0]).map(\.request)) == [0, 1])
        }
    }

    @Test func pendingDrafts() {
        var p = PendingDrafts(), got: [String] = []
        func score(_ out: [Int]) -> [String] {
            got = []
            p.score(out) { got.append("\($0) \($1) \($2 + 1)") }
            return got
        }
        p.made([5, 6], confidence: [0.9, 0.4], after: 1)
        #expect(score([1]).isEmpty)                                 // not there yet
        #expect(score([1, 5]) == ["0.9 true 1"])
        #expect(score([1, 5, 7]) == ["0.4 false 2"])
        p.made([8, 9], confidence: [0.3, 0.2], after: 3)
        #expect(score([1, 5, 7, 0, 9]) == ["0.3 false 1"])          // a second after a wrong first does not count
        #expect(score([1, 5, 7, 0, 9]).isEmpty)                     // once
        p.made([1, 2, 3], confidence: [0.7, 0.6, 0.5], after: 5)
        #expect(score([1, 5, 7, 0, 9, 1, 2, 3]) == ["0.7 true 1", "0.6 true 2", "0.5 true 3"])
        p.made([1, 2, 3], confidence: [0.7, 0.6, 0.5], after: 5)
        #expect(score([1, 5, 7, 0, 9, 4, 2, 3]) == ["0.7 false 1"])  // nor a third after a wrong first and a right second
    }

    @Test func draftConfidence() {
        var c = DraftConfidence()
        #expect(c.chance(0.6, depth: 0, sampled: false) == 0.6)      // the head's word
        #expect(c.secondFrom(sampled: false) == 0.8)
        for i in 0..<100 { c.add(0.85, right: i % 2 == 0, depth: 0, sampled: false) }
        #expect(abs(c.chance(0.85, depth: 0, sampled: false) - 0.5) < 0.02)
        #expect(c.chance(0.85, depth: 1, sampled: false) == 0.85 && c.chance(0.85, depth: 2, sampled: false) == 0.85 && c.chance(0.85, depth: 0, sampled: true) == 0.85
                && c.chance(0.92, depth: 0, sampled: false) == 0.92)  // only its like
        #expect(c.secondFrom(sampled: false) == 0.9 && c.secondFrom(sampled: true) == 0.8)
        for _ in 0..<1000 { c.add(0.85, right: true, depth: 0, sampled: false) }
        #expect(c.chance(0.85, depth: 0, sampled: false) > 0.95)      // recent ones count
        for _ in 0..<1000 { c.add(1, right: true, depth: 1, sampled: false); c.add(1, right: false, depth: 3, sampled: false) }
        #expect(c.chance(1, depth: 1, sampled: false) == 0.99)
        #expect(c.chance(1, depth: 2, sampled: false) < 0.05)                // third ones and later
    }

    /// Drafts judged by the head's probability: solo tokens, greedy and
    /// sampled, whatever is checked; a draft it is sure of is checked, one it
    /// is not is made and scored only.
    @Test(arguments: models, [false, true])
    func byConfidenceMatchesSolo(_ name: String, sampled: Bool) throws {
        let model = try Self.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let prompts = (0..<3).map { SchedulerTests.prompt(ids, $0, 7 + $0) }
        let sampling = (0..<3).map { SchedulerTests.sampling($0, sampled) }
        let truth = try (0..<3).map { try SchedulerTests.solo(model, prompts[$0], 30, sampling: sampling[$0], stopAtEOS: false) }
        // Extra rows almost free, so that some of the random head's drafts are worth it; then dear.
        for costs in [[1, 1.001, 1.002, 1.003, 1.004, 1.005, 1.006, 1.007, 1.008], [1, 9, 17, 25, 33, 41, 49, 57, 65]] {
            let log = SchedulerTests.Log()
            let s = try Scheduler(model: model, config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 40, maxSessions: 3,
                                                              speculativeMaxDecoding: 3, secondDraftMaxDecoding: 3,
                                                              decodeStepCosts: costs, headDrafts: 4, thirdDraftMaxDecoding: 3),
                                  onEvent: { log.record($0) })
            s.recordDrafts = true
            for i in 0..<3 {
                _ = try s.submit(prompt: prompts[i], maxNewTokens: 30, sampling: sampling[i], stopAtEOS: false)
            }
            try s.runUntilIdle()
            for i in 0..<3 { #expect(log.tokens[i] == truth[i], "\(name) request \(i)") }
            #expect((s.confidenceLog[0]?.count ?? 0) > 10)
            #expect(s.verifyLog.isEmpty == (costs[1] == 9))
        }
    }

    /// The limits on second and on further drafts by how many are decoding;
    /// a favoured request has all of them.
    @Test func draftsByRequestsDecoding() throws {
        let name = Self.models[0], model = try Self.load(name), ids = try ReferenceFixture(name).inputIDs
        let prompts = (0..<4).map { SchedulerTests.prompt(ids, $0, 5 + $0) }
        let truth = try prompts.map { try SchedulerTests.solo(model, $0, 24, stopAtEOS: false) }
        func most(_ n: Int, favoured: Bool = false) throws -> Int {
            let log = SchedulerTests.Log()
            let s = try Scheduler(model: model, config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: Self.chunk + 24,
                                                              maxSessions: 4, speculativeMaxDecoding: 3, secondDraftMaxDecoding: 2,
                                                              decodeStepCosts: [], favouredMaxDecoding: 1, headDrafts: 4,
                                                              thirdDraftMaxDecoding: 1), onEvent: { log.record($0) })
            s.recordDrafts = true
            s.draftOverride = { id, out in out.count < truth[id].count ? truth[id][out.count] : 0 }
            for i in 0..<n { _ = try s.submit(prompt: prompts[i], maxNewTokens: 24, stopAtEOS: false, priority: favoured && i > 0 ? 1 : 0) }
            var seen = 0, most = 0
            while try s.step() {
                if s.lastStep.count == n { most = max(most, s.verifyLog[seen...].map(\.drafts).max() ?? 0) }
                seen = s.verifyLog.count
            }
            for i in 0..<n { #expect(log.tokens[i] == truth[i], "request \(i) of \(n)") }
            return most
        }
        #expect(try [most(1), most(2), most(3), most(4)] == [4, 2, 1, 0])
        #expect(try most(4, favoured: true) == 4)
    }

    /// Every request's next token is drafted, also where all the drafts they
    /// may have are more than a step has room to check.
    @Test func everyRequestDrafts() throws {
        let name = Self.models[0], model = try Self.load(name), ids = try ReferenceFixture(name).inputIDs
        let prompts = (0..<9).map { SchedulerTests.prompt(ids, $0, 5 + $0 % 3) }
        let truth = try prompts.map { try SchedulerTests.solo(model, $0, 16, stopAtEOS: false) }
        // Without step times: all are checked, in steps of more rows than the
        // kernels' inputs are kept for (`Batch.keptRows`).
        for costs in [[1, 1.0001], [1, 50], []] {
            let stepTokens = Self.chunk + (costs.isEmpty ? 32 : 20)
            let log = SchedulerTests.Log()
            let s = try Scheduler(model: model, config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: stepTokens,
                                                              maxSessions: 9, speculativeMaxDecoding: 9, secondDraftMaxDecoding: 9,
                                                              decodeStepCosts: costs, headDrafts: 4, thirdDraftMaxDecoding: 9), onEvent: { log.record($0) })
            s.recordDrafts = true
            for p in prompts { _ = try s.submit(prompt: p, maxNewTokens: 16, stopAtEOS: false) }
            var most = 0
            while try s.step() { most = max(most, s.lastStep.reduce(0) { $0 + $1.tokens }) }
            #expect(most <= stepTokens && (!costs.isEmpty || most > s.runner.batch.keptRows))
            for i in prompts.indices {
                #expect(log.tokens[i] == truth[i], "request \(i)")
                // One per step but the last two; steps that keep a draft make fewer.
                let kept = s.verifyLog.filter { $0.request == i }.reduce(0) { $0 + $1.kept }
                #expect((s.confidenceLog[i]?.count ?? 0) + kept >= 13, "request \(i): \(s.confidenceLog[i]?.count ?? 0) + \(kept)")
            }
        }
    }

    @Test func draftPlanner() {
        // Rows in blocks of 4: 1 more row costs little up to 4 and much after.
        let costs: [Double] = [10, 12, 14, 16, 22, 24, 26, 28]
        func k(_ gains: [Double], _ rows: Int, _ requests: Int? = nil) -> Int {
            DraftPlanner.count(gains.sorted(by: >), rows: rows, requests: requests ?? rows, costs: costs)
        }
        func g(_ first: Double, _ second: Double) -> [Double] { DraftPlanner.gains([first, second]) }
        func one(_ p: Double) -> Double { g(p, 0)[0] }
        #expect(k(g(0.9, 0.8), 1) == 2 && k(g(0.9, 0.1), 1) == 1 && k(g(0.1, 0.5), 1) == 0)
        #expect(k([one(0.8), one(0.8), one(0.8)], 3) == 1)        // fills the block
        #expect(k(Array(repeating: one(0.8), count: 4), 4) == 4 && k(Array(repeating: one(0.4), count: 4), 4) == 0)
        #expect(k([one(0.9)], 4) == 0)                            // not worth a new block
        #expect(k([one(0.9)], 4, 1) == 1)                         // unless only its request counts
        #expect(k([one(0.9), one(0.9)], 8) == 0 && k([], 2) == 0) // past the table
        #expect(DraftPlanner.count([0.1, 0.1], rows: 3, requests: 3, costs: []) == 2)
        // Room for two: code's second draft is likelier right than prose's
        // first (0.85 to 0.68), yet both keep one.
        let code = g(0.94, 0.9), prose = g(0.68, 0.54)
        #expect(0.94 * 0.9 > 0.68 && prose[0] > code[1])
        #expect(k(code + prose, 2) == 2)
    }

    @Test func stepCosts() {
        func near(_ a: [Double], _ b: [Double]) -> Bool { zip(a, b).allSatisfy { abs($0 - $1) < 1e-9 } }
        var c = StepCosts([10, 20, 40])
        #expect(c.values == [10, 20, 40])
        c.observe(rows: 2, time: 30)                 // 1.5 times as long: a tenth of the way
        #expect(near(c.values, [10.5, 21, 42]))      // the others follow
        c.observe(rows: 2, time: 1000)               // a stall
        c.observe(rows: 4, time: 40); c.observe(rows: 0, time: 40)
        #expect(near(c.values, [10.5, 21, 42]))
        for _ in 0..<200 { c.observe(rows: 1, time: 20); c.observe(rows: 2, time: 20) }
        #expect(abs(c.values[0] - 20) < 0.1 && abs(c.values[1] - 20) < 0.1)   // each its own
    }

    /// Step times are measured here, before the first request, in a session
    /// that requests then use; tokens are the solo ones.
    @Test(arguments: models)
    func stepTimesAreMeasured(_ name: String) throws {
        var t = try MetalContext.accurate().tuning
        t.performance.measuresStepTimes = true
        let model = try MetalChicken.Model(directory: TestPaths.fixtures.appendingPathComponent("models/\(name)"),
                                           context: MetalContext(tuning: t))
        let ids = try ReferenceFixture(name).inputIDs
        let prompts = (0..<3).map { SchedulerTests.prompt(ids, $0, 9 + $0) }
        let truth = try prompts.map { try SchedulerTests.solo(model, $0, 20, stopAtEOS: false) }
        let log = SchedulerTests.Log()
        let s = try Scheduler(model: model, config: .init(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 40, maxSessions: 3,
                                                          speculativeMaxDecoding: 3, secondDraftMaxDecoding: 3),
                              onEvent: { log.record($0) })
        #expect(s.stepTimes.isEmpty)
        try s.prepare()
        let times = s.stepTimes
        #expect(times.count == min(model.maxVerifyTokens, 40 - Self.chunk) && times.allSatisfy { $0 > 0 && $0.isFinite })
        try s.prepare()
        #expect(s.stepTimes == times)                    // once
        for p in prompts { _ = try s.submit(prompt: p, maxNewTokens: 20, stopAtEOS: false) }
        try s.runUntilIdle()
        for i in prompts.indices { #expect(log.tokens[i] == truth[i], "\(name) request \(i)") }
        #expect(s.stepTimes != times)                    // corrected by the steps
    }

    /// Measured step times are kept for the next load of the same model and
    /// options, read back exactly, measured again when the file is damaged,
    /// and dropped once real steps show they were far too slow.
    @Test func stepTimesAreRemembered() throws {
        var t = try MetalContext.accurate().tuning
        t.performance.measuresStepTimes = true
        t.performance.mostCopiedDrafts = 7               // so that the head's drafts decide the step sizes
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("step-times-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        func files() -> [URL] { (try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)) ?? [] }
        let ids = try ReferenceFixture(Self.models[0]).inputIDs
        func load(_ name: String, drafting: Int = 3, run: Int = 0) throws -> Scheduler {
            let model = try MetalChicken.Model(directory: TestPaths.fixtures.appendingPathComponent("models/\(name)"),
                                               context: MetalContext(tuning: t))
            var c = Scheduler.Config(maxContext: Self.context, chunkTokens: Self.chunk, stepTokens: 40, maxSessions: 3,
                                     speculativeMaxDecoding: drafting)
            c.stepTimesDirectory = dir
            let s = try Scheduler(model: model, config: c) { _ in }
            try s.prepare()
            for _ in 0..<run {
                _ = try s.submit(prompt: SchedulerTests.prompt(ids, 0, 9), maxNewTokens: 40, stopAtEOS: false)
                try s.runUntilIdle()
            }
            return s
        }
        let name = Self.models[0], first = try load(name)
        #expect(!first.stepTimesRemembered && files().count == 1)
        let again = try load(name)
        #expect(again.stepTimesRemembered && again.stepTimes == first.stepTimes)
        #expect(try !load(name, drafting: 5).stepTimesRemembered && files().count == 2)   // other step sizes
        t.performance.linearFastOuts = t.performance.linearFastOuts == 4 ? 2 : 4
        #expect(try !load(name).stepTimesRemembered && files().count == 3)                // another tuning
        for f in files() { try Data("[1, 2]".utf8).write(to: f) }
        #expect(try !load(name).stepTimesRemembered)
        // Times taken on a busy machine: used, then forgotten.
        for f in files() { try JSONEncoder().encode(first.stepTimes.map { $0 * 50 }).write(to: f) }
        let slow = try load(name, run: 4)
        #expect(slow.stepTimesRemembered && files().count == 2)
        #expect(try !load(name).stepTimesRemembered)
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
            let log = SchedulerTests.Log()
            let sched = try Scheduler(model: model,
                                      config: .init(maxContext: Self.context, chunkTokens: Self.chunk, maxSessions: 1,
                                                    speculativeMaxDecoding: 1, secondDraftMaxDecoding: 0, decodeStepCosts: []),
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
        let log = SchedulerTests.Log()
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
