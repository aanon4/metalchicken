import Foundation
import Testing
@testable import MetalChicken

/// Drafts copied from a request's own tokens (models without a head): what
/// is copied, and that requests get their solo tokens whatever is checked.
@Suite struct CopiedDraftsTests {
    /// The longest match among the latest places, by looking at all of them.
    @Test func findsTheLongestMatch() {
        var rng = SplitMix(seed: 5)
        for alphabet in [2, 3, 6, 40] {
            var s: [Int] = [], c = CopiedDrafts(), kept = 0
            for _ in 0..<600 {
                // Sometimes a stretch is repeated.
                let run = s.count > 30 && rng.next() % 12 == 0 ? Array(s[(s.count - 25)..<(s.count - 5)])
                    : [Int(rng.next() % UInt64(alphabet))]
                for t in run {
                    let goesOn = c.next == t && c.length >= 8, was = (c.source, c.length)
                    s.append(t)
                    c.add(t)
                    #expect(c.tokens == s)
                    if goesOn {
                        #expect(c.source == was.0! + 1 && c.length == was.1 + 1)
                        kept += 1
                        continue
                    }
                    let n = s.count
                    var best = (length: 0, place: 0), places = 0
                    for p in stride(from: n - 1, to: 1, by: -1) where n >= 2 && s[p - 1] == s[n - 1] && s[p - 2] == s[n - 2] {
                        guard places < CopiedDrafts.places else { break }
                        places += 1
                        var l = 2
                        while l < CopiedDrafts.longest, p > l, s[p - l - 1] == s[n - l - 1] { l += 1 }
                        if l > best.length { best = (l, p) }
                    }
                    #expect(c.length == best.length && c.source == (best.length > 0 ? best.place : nil))
                    #expect(c.drafts(3) == (best.length > 0 ? Array(s[best.place..<min(best.place + 3, n)]) : []))
                }
            }
            #expect(kept > 0)
        }
    }

    struct SplitMix {
        var x: UInt64
        init(seed: UInt64) { x = seed }
        mutating func next() -> UInt64 {
            x &+= 0x9E37_79B9_7F4A_7C15
            var z = x
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }
    }

    @Test func confidenceFollowsTheMatches() {
        var c = CopyConfidence()
        #expect(c.chance(2) < c.chance(4) && c.chance(4) < c.chance(50))
        let far = c.chance(50)
        for _ in 0..<300 { c.add(2, right: true); c.add(5, right: false) }
        #expect(c.chance(2) > 0.95 && c.chance(4) < 0.05 && c.chance(50) == far)
    }

    static let models = ReferenceHarnessTests.endToEndModels

    /// Guesses all right, all wrong or wrong from some draft on, greedy and
    /// sampled requests with log-probabilities arriving over time in reused
    /// sessions: each gets its solo tokens, and steps keep any number of
    /// drafts the model allows.
    @Test(arguments: models)
    func guessesMatchSolo(_ m: ReferenceHarnessTests.Model) throws {
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let lengths = [45, 7, 30, 12, 21], maxNew = [19, 40, 30, 42, 40], v = model.arch.vocabSize
        let prompts = lengths.indices.map { SchedulerTests.prompt(ids, $0, lengths[$0]) }
        let truth = try prompts.indices.map {
            try SchedulerTests.solo(model, prompts[$0], maxNew[$0], sampling: SchedulerTests.sampling($0, true), stopAtEOS: false)
        }
        let most = model.maxVerifyTokens - 1
        let headed = model.mtp != nil         // copies beside a head's drafts
        #expect(most == model.context.tuning.performance.mostCopiedDrafts)
        for ahead in [0, 4] {
            var hits = 0
            for wrongFrom in [0, 1, 2, 5, 7, 8, 15, 16, 23, 30, most] where wrongFrom <= most {     // most: none wrong
                let log = SchedulerTests.Log()
                let sched = try Scheduler(model: model, config: .init(maxContext: SchedulerTests.context, chunkTokens: SchedulerTests.chunk,
                                                                      stepTokens: 90, maxSessions: 3, speculativeMaxDecoding: 9,
                                                                      decodeStepCosts: headed ? Array(repeating: 1, count: 64) : [])) { log.record($0) }
                #expect(sched.copiesDrafts && sched.speculative == headed)
                sched.copyOverride = true
                sched.runner.stepsAhead = ahead
                sched.runner.encodesAheadAlways = true
                sched.recordDrafts = true
                var guess = 0
                sched.draftOverride = { id, out in
                    guess = out.count == (log.tokens[id]?.count ?? 0) ? 0 : guess + 1
                    let right = out.count < truth[id].count ? truth[id][out.count] : 0
                    return guess >= wrongFrom ? (right + 1) % v : right
                }
                for i in prompts.indices {
                    _ = try sched.submit(prompt: prompts[i], maxNewTokens: maxNew[i], sampling: SchedulerTests.sampling(i, true),
                                         stopAtEOS: false, logprobs: 0)
                    if i % 2 == 1 { _ = try sched.step() }
                }
                try sched.runUntilIdle()
                for i in prompts.indices {
                    #expect(log.tokens[i] == truth[i], "\(m.name) wrong from \(wrongFrom), ahead \(ahead), request \(i)")
                    #expect(log.logprobs[i]?.count == truth[i].count)
                }
                hits += sched.runner.aheadStats.hits
                #expect(sched.verifyLog.contains { $0.drafts == most && $0.kept == wrongFrom }, "\(m.name) \(wrongFrom)")
                #expect(sched.verifyLog.allSatisfy { $0.kept == min($0.drafts, wrongFrom) })
            }
            #expect(ahead == 0 ? hits == 0 : hits > 0, "\(m.name): \(hits) steps guessed")
        }
    }

    /// Paused right after a step kept only some of its drafts, its state
    /// saved, the session scrubbed for another request: solo tokens still.
    @Test(arguments: ["synthetic-llama", "synthetic-qwen3_5", "synthetic-dory2", "synthetic-granite", "synthetic-qwen4"])
    func pausesAfterPartlyRightSteps(_ name: String) throws {
        let model = try SchedulerSpeculativeTests.load(name)
        let ids = try ReferenceFixture(name).inputIDs, v = model.arch.vocabSize
        let long = SchedulerTests.prompt(ids, 0, 9), short = SchedulerTests.prompt(ids, 3, 6)
        let new = model.maxVerifyTokens + 12
        let truth = try SchedulerTests.solo(model, long, new, stopAtEOS: false), other = try SchedulerTests.solo(model, short, 3, stopAtEOS: false)
        for right in [0, 1, 2, 5, 12, 25] {
            let log = SchedulerTests.Log()
            let s = try Scheduler(model: model, config: .init(
                maxContext: SchedulerTests.context, chunkTokens: SchedulerTests.chunk, maxSessions: 1,
                preemption: .init(timeSlice: nil, store: .init(memoryBytes: 1 << 30, directory: nil)),
                decodeStepCosts: Array(repeating: 1, count: 64)), onEvent: { log.record($0) }).scrubbing()
            s.copyOverride = true
            s.recordDrafts = true
            var asked = 0
            s.draftOverride = { id, out in
                asked = out.count == (log.tokens[id]?.count ?? 0) ? 0 : asked + 1
                let t = id == 0 && out.count < truth.count ? truth[out.count] : 0
                return asked < right ? t : (t + 1) % v
            }
            _ = try s.submit(prompt: long, maxNewTokens: new, stopAtEOS: false, priority: 5)
            while !s.verifyLog.contains(where: { $0.drafts == model.maxVerifyTokens - 1 }) { try s.step() }
            #expect(s.verifyLog.last?.kept == right)
            _ = try s.submit(prompt: short, maxNewTokens: 3, stopAtEOS: false, priority: 0)
            try s.runUntilIdle()
            #expect(s.pauses == 1 && log.tokens[0] == truth && log.tokens[1] == other, "\(name) \(right)")
        }
    }

    /// A step that checks up to 31 drafts gives every row the bits of a step
    /// of its own, alone or beside a prompt chunk (which keeps its kernels),
    /// and so do the tokens after it when only some are kept.
    @Test(arguments: models, [false, true])
    func longChecksKeepTheBits(_ m: ReferenceHarnessTests.Model, m5: Bool) throws {
        let device = try MetalContext().info
        if m5 && !device.supports("apple10") { return }
        var t = m5 ? KernelTuning.builtIn(for: device) : .defaults
        t.performance.mostCopiedDrafts = 31
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext(tuning: t))
        #expect(model.maxVerifyTokens == 32)
        model.ops.decodeRowsFrom.outputs = 0        // the fixtures' products are too small to have their rows prepared
        let ids = try ReferenceFixture(m.name).inputIDs, context = 72, v = model.arch.vocabSize
        let tokens = (0..<44).map { ids[($0 * 5 + 2) % ids.count] }, chunk = (0..<33).map { ids[($0 * 3 + 1) % ids.count] }
        func same(_ a: ArraySlice<Float>, _ b: [Float]) -> Bool { a.elementsEqual(b) { $0.bitPattern == $1.bitPattern } }
        let plain = try model.makeSession(maxContext: context)
        _ = try plain.forward(Array(tokens[..<5]))
        let single = try tokens[5...].map { try plain.forward([$0]) }
        let whole = try model.makeSession(maxContext: context).forward(chunk)
        let batch = try model.makeBatch(maxRows: 80, maxContext: context, maxWindow: 1)
        if model.keepsRecurrentState { try batch.keepInputs() }
        for (n, keep) in [(4, 1), (8, 5), (9, 8), (15, 1), (16, 9), (17, 16), (24, 12), (25, 24), (32, 17), (32, 31), (32, 32)] {
            for beside in [false, true] {
                let s = try model.makeSession(maxContext: context, batch: batch), o = try model.makeSession(maxContext: context, requestID: 1, batch: batch)
                _ = try s.forward(Array(tokens[..<5]))
                try batch.ensureLogitRows(n + 1)
                s.writeInputs(slot: 0, row: 0, tokens: Array(tokens[5..<(5 + n)]), startPosition: 5)
                let e = s.stepEntry(tokens: n, headRows: n, sample: nil, rollback: true)
                var es = [e]
                if beside {
                    o.writeInputs(slot: 0, row: n, tokens: chunk, startPosition: 0)
                    es.append(o.stepEntry(row: n, tokens: chunk.count, headRows: 1, logitRow: n, sample: nil))
                }
                try batch.finish(batch.encodeStep(es, slot: 0))
                let got = batch.logits.floats(count: es.count == 2 ? (n + 1) * v : n * v)
                let wrong = (0..<n).filter { !same(got[($0 * v)..<(($0 + 1) * v)], single[$0]) }
                #expect(wrong.isEmpty, "\(m.name) \(n) tokens, beside \(beside): rows \(wrong)")
                if beside { #expect(same(got[(n * v)...], whole), "\(m.name): the chunk beside \(n)") }
                if keep < n {
                    s.rollBack(from: e.from, to: e.to, mid: keep == 1 || e.redo ? e.mid : e.mid2, tokens: n, keep: keep, redo: e.redo)
                    if e.redo { try batch.redo([(e, keep)]) }
                }
                #expect(try same(s.forward([tokens[5 + keep]])[...], single[keep]), "\(m.name) after \(keep) of \(n)")
            }
        }
        if m5 && m.name == "synthetic-qwen4-wide" { #expect(model.ops.pipelineNames.contains("linear_decode_rows")) }
    }

    /// Copies as found, with step times: same tokens; checked where longer
    /// steps are cheap, never where they cost too much, nor when turned off.
    @Test(arguments: ["synthetic-llama", "synthetic-mla", "synthetic-qwen3_5", "synthetic-qwen4"])
    func copiesMatchSolo(_ name: String) throws {
        let model = try SchedulerSpeculativeTests.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let prompts = (0..<3).map { SchedulerTests.prompt(ids, $0, 10 + 5 * $0) }
        let truth = try prompts.map { try SchedulerTests.solo(model, $0, 36, stopAtEOS: false) }
        for (costs, on) in [([1, 1.01, 1.02, 1.03], true), ([1, 9, 18, 27], true), ([1, 1.01, 1.02, 1.03], false)] {
            let log = SchedulerTests.Log()
            var c = Scheduler.Config(maxContext: 64, chunkTokens: SchedulerTests.chunk, stepTokens: 60, maxSessions: 1,
                                     decodeStepCosts: costs)
            c.copiedDrafts = on
            let sched = try Scheduler(model: model, config: c) { log.record($0) }
            sched.recordDrafts = true
            for p in prompts { _ = try sched.submit(prompt: p, maxNewTokens: 36, stopAtEOS: false) }
            try sched.runUntilIdle()
            for i in prompts.indices { #expect(log.tokens[i] == truth[i], "\(name) request \(i)") }
            // The random llama falls into loops: copies are found and right.
            #expect(sched.copiesDrafts == on)
            if sched.speculative {                       // the head's drafts go on without copies
                #expect(on || sched.copiedStats.drafted == 0)
                #expect((costs[1] < 2) == !sched.verifyLog.isEmpty)
                continue
            }
            #expect(on && costs[1] < 2 ? sched.speculativeStats.accepted >= (name == "synthetic-llama" ? 10 : 0) && !sched.verifyLog.isEmpty : sched.verifyLog.isEmpty,
                    "\(name) \(costs) \(sched.speculativeStats)")
        }
    }

    /// Stop tokens among right drafts, and requests that may only use some
    /// tokens (one draft at a time): as without drafts.
    @Test func stopsAndConstraints() throws {
        final class Even: TokenConstraint, @unchecked Sendable {
            let words: Int
            init(_ v: Int) { words = (v + 31) / 32 }
            func mask() -> [UInt32] { Array(repeating: 0x5555_5555, count: words) }
            func mask(after token: Int) -> [UInt32]? { allows(token) ? mask() : nil }
            func allows(_ token: Int) -> Bool { token % 2 == 0 }
            func accept(_ token: Int) -> Bool { allows(token) }
        }
        let model = try SchedulerSpeculativeTests.load("synthetic-llama")
        let prompt = SchedulerTests.prompt(try ReferenceFixture("synthetic-llama").inputIDs, 0, 12)
        let free = try SchedulerTests.solo(model, prompt, 30, sampling: .init(temperature: 1, seed: 3), stopAtEOS: false)
        var runs: [[[Int]]] = [], checked: [[Int]] = []
        var truth: [[Int]] = []
        for on in [false, true] {
            let log = SchedulerTests.Log()
            var c = Scheduler.Config(maxContext: 64, chunkTokens: SchedulerTests.chunk, stepTokens: 60, maxSessions: 2,
                                     decodeStepCosts: [])
            c.copiedDrafts = on
            let sched = try Scheduler(model: model, config: c) { log.record($0) }
            sched.recordDrafts = true
            if on { sched.draftOverride = { id, out in out.count < truth[id].count ? truth[id][out.count] : 1 } }
            _ = try sched.submit(prompt: prompt, maxNewTokens: 30, sampling: .init(temperature: 1, seed: 3), stopAtEOS: false,
                                 stopTokens: [free[17]])
            _ = try sched.submit(prompt: prompt, maxNewTokens: 30, sampling: .init(temperature: 1, seed: 4), stopAtEOS: false,
                                 constraint: Even(model.arch.vocabSize))
            try sched.runUntilIdle()
            truth = [log.tokens[0]!, log.tokens[1]!]
            runs.append(truth)
            checked.append((0..<2).map { id in sched.verifyLog.filter { $0.request == id }.map(\.drafts).max() ?? 0 })
        }
        #expect(runs[0] == runs[1] && runs[0][0] == Array(free[...free.firstIndex(of: free[17])!]))
        #expect(runs[0][1].count == 30 && runs[0][1].allSatisfy { $0 % 2 == 0 })
        #expect(checked[0] == [0, 0] && checked[1][0] > 1 && checked[1][1] == 1, "\(checked)")
    }
}
