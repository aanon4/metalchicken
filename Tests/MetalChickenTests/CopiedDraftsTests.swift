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

    static let models = ReferenceHarnessTests.endToEndModels.filter { !$0.name.contains("qwen4") }

    /// Guesses all right, all wrong or wrong from some draft on, greedy and
    /// sampled requests with log-probabilities arriving over time in reused
    /// sessions: each gets its solo tokens, and steps keep any number of
    /// drafts the model allows.
    @Test(arguments: models)
    func guessesMatchSolo(_ m: ReferenceHarnessTests.Model) throws {
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let lengths = [45, 7, 30, 12, 21], maxNew = [14, 22, 9, 16, 12], v = model.arch.vocabSize
        let prompts = lengths.indices.map { SchedulerTests.prompt(ids, $0, lengths[$0]) }
        let truth = try prompts.indices.map {
            try SchedulerTests.solo(model, prompts[$0], maxNew[$0], sampling: SchedulerTests.sampling($0, true), stopAtEOS: false)
        }
        let most = model.maxVerifyTokens - 1
        #expect(most == (model.keepsRecurrentState ? (model.arch.layers.contains { $0.mixers.contains {
            if case .mamba2 = $0.mixer { true } else { false } } } ? 1 : 2) : 7))
        for ahead in [0, 4] {
            var hits = 0
            for wrongFrom in 0...most {                       // most: none wrong
                let log = SchedulerTests.Log()
                let sched = try Scheduler(model: model, config: .init(maxContext: SchedulerTests.context, chunkTokens: SchedulerTests.chunk,
                                                                      stepTokens: 60, maxSessions: 3, speculativeMaxDecoding: 9,
                                                                      decodeStepCosts: [])) { log.record($0) }
                #expect(sched.copiesDrafts && !sched.speculative)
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

    /// Copies as found, with step times: same tokens; checked where longer
    /// steps are cheap, never where they cost too much, nor when turned off.
    @Test(arguments: ["synthetic-llama", "synthetic-mla", "synthetic-qwen3_5"])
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
