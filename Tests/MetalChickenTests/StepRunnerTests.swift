import Foundation
import Testing
@testable import MetalChicken

/// The engine side of the scheduler, driven by hand with manifests:
/// requests run as their solo selves, verify entries keep or roll back,
/// and manifests that disagree with the runner's state are refused before
/// anything changes.
@Suite struct StepRunnerTests {
    static let context = SchedulerTests.context, chunk = SchedulerTests.chunk

    static func runner(_ model: MetalChicken.Model, sessions: Int = 3, speculative: Bool = true) throws -> StepRunner {
        try StepRunner(model: model, config: .init(maxContext: context, maxRows: chunk + 8, maxSessions: sessions,
                                                   speculative: speculative))
    }

    /// Two requests by hand: prompt chunks (with `next` for the head), then
    /// one decode row each per step; tokens equal solo generation.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func manualRequestsMatchSolo(_ m: ReferenceHarnessTests.Model) throws {
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let prompts = [SchedulerTests.prompt(ids, 0, 27), SchedulerTests.prompt(ids, 1, 6)]
        let sampling: [SamplingParams?] = [nil, SamplingParams(temperature: 0.9, topK: 20, seed: 8)]
        let maxNew = 7
        let truth = try prompts.indices.map {
            try SchedulerTests.solo(model, prompts[$0], maxNew, sampling: sampling[$0], stopAtEOS: false)
        }
        let r = try Self.runner(model)
        #expect(try r.reserve() && r.reserve())
        var out: [[Int]] = [[], []], fed = [0, 0], step = 0
        var starts: [StepManifest.Start] = [10, 11]
        while out.contains(where: { $0.count < maxNew }) {
            var entries: [StepManifest.Entry] = []
            for k in 0..<2 where out[k].count < maxNew {
                let p = prompts[k]
                if fed[k] < p.count {
                    let n = min(Self.chunk - fed[k] % Self.chunk, p.count - fed[k])
                    let last = fed[k] + n == p.count
                    entries.append(.init(requestID: 10 + k, tokens: Array(p[fed[k]..<(fed[k] + n)]), startPosition: fed[k],
                                         logits: last ? .last : .none,
                                         sample: last ? .init(params: sampling[k]) : nil,
                                         next: last ? nil : p[fed[k] + n]))
                    fed[k] += n
                } else {
                    entries.append(.init(requestID: 10 + k, tokens: [out[k].last!], startPosition: p.count + out[k].count - 1,
                                         sample: .init(params: sampling[k])))
                }
            }
            let res = try r.run(StepManifest(step: step, entries: entries, starts: starts))
            starts = []
            step += 1
            for (e, x) in zip(entries, res) { out[e.requestID - 10] += x.tokens }
        }
        #expect(out == truth, "\(m.name)")
        #expect(r.running == 2)
        _ = try r.run(StepManifest(step: step, entries: [], releases: [10, 11]))
        #expect(r.running == 0)
    }

    /// Verify entries on the speculative fixtures: a right draft keeps two
    /// tokens, a wrong one keeps one and rolls back (the next manifest's
    /// position proves it), and the tokens are solo greedy decoding's.
    @Test(arguments: ["synthetic-qwen4", "synthetic-qwen4-int4"])
    func verifyKeepsOrRollsBack(_ name: String) throws {
        let model = try SchedulerSpeculativeTests.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let prompt = SchedulerTests.prompt(ids, 2, 9)
        let truth = try SchedulerTests.solo(model, prompt, 12, stopAtEOS: false)
        let r = try Self.runner(model)
        let reserved = try r.reserve()
        #expect(r.speculative && reserved)
        var res = try r.run(StepManifest(step: 0, entries: [.init(requestID: 5, tokens: prompt, startPosition: 0,
                                                                  sample: .init(), draft: true)], starts: [5]))
        var out = res[0].tokens
        #expect(res[0].draft != nil)
        var step = 1, accepted = 0, rejected = 0
        while out.count < 11 {
            // Alternate right and wrong drafts.
            let right = truth[out.count]
            let draft = step % 2 == 0 ? right : (right + 1) % model.arch.vocabSize
            res = try r.run(StepManifest(step: step, entries: [
                .init(requestID: 5, tokens: [out.last!, draft], startPosition: prompt.count + out.count - 1,
                      sample: .init(), verify: true)]))
            let x = res[0]
            #expect(x.accepted == (draft == right ? 1 : 0))
            #expect(x.tokens.count == (draft == right ? 2 : 1) && x.draft != nil)
            if x.accepted! > 0 { accepted += 1 } else { rejected += 1 }
            out += x.tokens
            step += 1
        }
        #expect(Array(out.prefix(11)) == Array(truth.prefix(11)), "\(name)")
        for (tokens, draft, fragment) in [([1, 2, 3, 4], false, "verify"), ([1], true, "need a first")] {
            #expect { _ = try r.run(StepManifest(step: step, entries: [
                .init(requestID: 5, tokens: tokens, startPosition: prompt.count + out.count - 1, sample: .init(),
                      verify: !draft, moreDrafts: draft ? 1 : 0)])) } throws: { "\($0)".contains(fragment) }
        }
        #expect(accepted > 0 && rejected > 0)
    }

    @Test func refusesWithoutChangingState() throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try SchedulerTests.model(m)
        let r = try Self.runner(model, sessions: 1, speculative: false)
        func refused(_ manifest: StepManifest, _ fragment: String) {
            do {
                _ = try r.run(manifest)
                Issue.record("accepted: \(manifest)")
            } catch {
                #expect("\(error)".contains(fragment), "\(error)")
            }
        }
        let e = StepManifest.Entry(requestID: 1, tokens: [3, 4], startPosition: 0, sample: .init())
        refused(StepManifest(step: 0, entries: [e], starts: [1]), "reserved")
        #expect(try r.reserve())
        #expect(try !r.reserve(), "one session at most")
        refused(StepManifest(step: 0, entries: [e]), "not running")
        refused(StepManifest(step: 0, entries: [], starts: [1, 1]), "twice")
        refused(StepManifest(step: 0, entries: [], releases: [9]), "not running")
        // A bad entry refuses the whole manifest: the start does not happen.
        refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3], startPosition: 2, sample: .init())],
                             starts: [1]), "position")
        #expect(r.running == 0)
        refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3], startPosition: 0)], starts: [1]),
                "does not return logits")
        refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3, 4], startPosition: 0, sample: .init(),
                                                      verify: true)], starts: [1]), "verify")
        refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3], startPosition: 0, sample: .init(),
                                                      draft: true)], starts: [1]), "drafts")
        refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3], startPosition: 0,
                                                      sample: .init(masks: [[1]]))], starts: [1]), "words")
        refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3], startPosition: 0,
                                                      sample: .init(masks: [nil, nil]))], starts: [1]), "one mask")
        refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: Array(repeating: 3, count: Self.context + 1),
                                                      startPosition: 0, sample: .init())], starts: [1]), "tokens in a step")
        #expect(r.running == 0)
        // Accepted, and the state moved on.
        let res = try r.run(StepManifest(step: 0, entries: [e], starts: [1]))
        #expect(res.count == 1 && res[0].tokens.count == 1 && r.running == 1)
        refused(StepManifest(step: 1, entries: [.init(requestID: 1, tokens: [5], startPosition: 0, sample: .init())]),
                "position")
    }

    /// The head goes on drafting while it is sure enough of all its drafts
    /// together, up to the number asked for and the end of the context.
    @Test func furtherDraftsStop() throws {
        let name = "synthetic-qwen4", model = try SchedulerSpeculativeTests.load(name)
        let prompt = SchedulerTests.prompt(try ReferenceFixture(name).inputIDs, 2, 9)
        func run(more: Int = 3, from: Double = 0, goOn: Double = 0.8, context: Int = 64, sampling: SamplingParams? = nil) throws -> StepRunner.EntryResult {
            var c = StepRunner.Config(maxContext: context, maxRows: 32, maxSessions: 1)
            c.headDrafts = 4
            let r = try StepRunner(model: model, config: c)
            #expect(r.maxVerifyTokens == 5)
            r.draftConfidence = true
            r.goOnFrom = goOn
            #expect(try r.reserve())
            return try r.run(StepManifest(step: 0, entries: [.init(requestID: 5, tokens: prompt, startPosition: 0,
                                                                   sample: .init(params: sampling), draft: true, moreDrafts: more, moreDraftsFrom: from)], starts: [5]))[0]
        }
        let all = try run()                                  // from 0: whatever the head thinks of them
        let first = try #require(all.confidence), sure = all.moreConfidence
        #expect(all.moreDrafts.count == 3 && sure.count == 3 && sure.allSatisfy { $0 < 0.99 })
        func check(_ n: Int, _ r: StepRunner.EntryResult, _ what: Comment) {
            #expect(r.draft == all.draft && r.moreDrafts == Array(all.moreDrafts.prefix(n)) && r.moreConfidence == Array(sure.prefix(n)), what)
        }
        check(0, try run(from: first.nextUp), "not sure of the first")
        check(1, try run(from: first, goOn: (first * sure[0]).nextUp), "nor of two")
        check(2, try run(from: first, goOn: first * sure[0]), "nor of three")
        check(3, try run(from: first, goOn: first * sure[0] * sure[1]), "sure")
        check(2, try run(more: 2), "two asked for")
        check(2, try run(context: prompt.count + 2), "the context's end")
        check(0, try run(context: prompt.count), "full")
        // Sampled requests: drawn as the request draws. After the same tokens
        // the second and third drafts differ from seed to seed.
        var after: [[Int]: Set<Int>] = [:]
        for seed in 0..<32 {
            let r = try run(more: 2, sampling: SamplingParams(temperature: 1, topK: 2, seed: UInt64(seed)))
            let all = r.tokens + [r.draft!] + r.moreDrafts
            for n in 2...3 { after[Array(all.prefix(n)), default: []].insert(all[n]) }
        }
        for n in 2...3 { #expect(after.contains { $0.key.count == n && $0.value.count == 2 }, "draft \(n)") }
    }

    @Test func extendedManifestRoundTrips() throws {
        let m = StepManifest(step: 3, entries: [
            .init(requestID: 1, tokens: [5, 6], startPosition: 10, logits: .last,
                  sample: .init(params: SamplingParams(temperature: 0.7, topK: 5, topP: 0.9, seed: 99), logprobs: 3,
                                masks: [[1, 2], nil]), verify: true, draft: false, moreDrafts: 3, moreDraftsFrom: 0.5),
            .init(requestID: 2, tokens: [7, 8, 9], startPosition: 0, logits: .none, next: 11),
        ], starts: [2], releases: [4])
        let back = try JSONDecoder().decode(StepManifest.self, from: JSONEncoder().encode(m))
        #expect(back == m)
        // Older manifests (no new fields) still decode.
        let old = #"{"step": 1, "entries": [{"requestID": 1, "tokens": [2], "startPosition": 0, "logits": "last"}]}"#
        let o = try JSONDecoder().decode(StepManifest.self, from: Data(old.utf8))
        #expect(o.entries[0].sample == nil && !o.entries[0].verify && o.entries[0].moreDrafts == 0 && o.entries[0].moreDraftsFrom == 0 && o.starts.isEmpty)
    }
}
