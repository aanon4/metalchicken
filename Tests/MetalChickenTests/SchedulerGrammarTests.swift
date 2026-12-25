import Foundation
import Testing
@testable import MetalChicken

/// Constrained decoding in the scheduler: every token is allowed by the
/// request's grammar; greedy tokens are the best allowed token of the
/// model's (solo) logits; stop tokens come only once the grammar is
/// complete; requests without a grammar keep their solo tokens; and
/// speculation (right, wrong and refused drafts) changes nothing.
@Suite struct SchedulerGrammarTests {
    /// A tokenizer over the model's ids: single bytes, then 2-4 byte
    /// pieces of JSON-ish text (so tokens cross grammar boundaries); stop
    /// tokens are specials (no bytes).
    final class TestTokenizer: Tokenizer {
        let pieces: [[UInt8]]
        let stops: Set<Int>
        init(size: Int, stops: Set<Int>) {
            self.stops = stops
            let alphabet = Array("{}[]\":, 0123456789-yesnoabtrufl".utf8)
            var s: UInt64 = 7
            pieces = (0..<size).map { id in
                if stops.contains(id) { return [] }
                if id < 256 { return [UInt8(id)] }
                s = SamplingTests.mix(s)
                return (0..<(2 + Int(s % 3))).map { k in alphabet[Int(SamplingTests.mix(s ^ UInt64(k)) % UInt64(alphabet.count))] }
            }
        }
        var bosTokenID: Int? { nil }
        var eosTokenID: Int? { stops.min() }
        var vocabSize: Int { pieces.count }
        func encode(_ text: String, addBOS: Bool, allowSpecial: Bool) throws -> [Int] { Array(text.utf8).map(Int.init) }
        func decode(_ ids: [Int], skipSpecialTokens: Bool) -> String {
            String(decoding: ids.flatMap { pieces[$0] }, as: UTF8.self)
        }
        func isSpecial(_ id: Int) -> Bool { stops.contains(id) }
        func tokenBytes(_ id: Int) -> [UInt8] { pieces[id] }
    }

    /// A constraint that records any call made while another is running
    /// (the scheduler must never use one concurrently with itself).
    final class Exclusive: TokenConstraint, @unchecked Sendable {
        let inner: GrammarMatcher
        let busy = NSLock()
        init(_ inner: GrammarMatcher) { self.inner = inner }
        func guarded<T>(_ f: () -> T) -> T {
            guard busy.try() else {
                Issue.record("constraint used concurrently")
                return f()
            }
            defer { busy.unlock() }
            Thread.sleep(forTimeInterval: 0.0005)   // widen the window
            return f()
        }
        func mask() -> [UInt32] { guarded { inner.mask() } }
        func mask(after token: Int) -> [UInt32]? { guarded { inner.mask(after: token) } }
        func allows(_ token: Int) -> Bool { guarded { inner.allows(token) } }
        func accept(_ token: Int) -> Bool { guarded { inner.accept(token) } }
    }

    static func vocabulary(_ model: MetalChicken.Model) -> TokenVocabulary {
        TokenVocabulary(tokenizer: TestTokenizer(size: model.arch.vocabSize, stops: Set(model.arch.eosTokenIDs)),
                        size: model.arch.vocabSize)
    }

    static func schema(_ json: String) throws -> Grammar { try JSONGrammar.schema(try JinjaObject.parse(Data(json.utf8))) }

    static let grammars = [
        "{\"enum\": [\"yes\", \"no\", \"maybe\"]}",
        "{\"type\": \"object\", \"properties\": {\"a\": {\"type\": \"integer\"}, \"b\": {\"enum\": [true, \"no\"]}}, \"required\": [\"a\"]}",
        "{\"type\": \"array\", \"items\": {\"type\": \"string\", \"maxLength\": 3}, \"maxItems\": 4}",
    ]

    struct Run {
        var tokens: [Int: [Int]] = [:]
        var finished: [Int: Scheduler.FinishReason] = [:]
    }

    /// Runs requests (prompt, maxNew, sampling, grammar index or nil) in
    /// one scheduler.
    static func run(_ model: MetalChicken.Model, _ requests: [(prompt: [Int], maxNew: Int, sampling: SamplingParams?, grammar: Int?)],
                    speculative: Bool = true, draftOverride: ((Int, [Int]) -> Int)? = nil) throws -> Run {
        var log = SchedulerTests.Log()
        let sched = try Scheduler(model: model,
                                  config: .init(maxContext: SchedulerTests.context, chunkTokens: SchedulerTests.chunk,
                                                maxSessions: requests.count, speculative: speculative,
                                                speculativeMaxDecoding: requests.count),
                                  onEvent: { log.record($0) })
        let v = vocabulary(model)
        sched.draftOverride = draftOverride
        for r in requests {
            let constraint = try r.grammar.map {
                Exclusive(GrammarMatcher(grammar: try schema(grammars[$0]), vocabulary: v,
                                         stopTokens: Set(model.arch.eosTokenIDs)))
            }
            _ = try sched.submit(GenerationRequest(prompt: r.prompt, maxNewTokens: r.maxNew, sampling: r.sampling,
                                                   constraint: constraint))
        }
        try sched.runUntilIdle()
        return Run(tokens: log.tokens, finished: log.finished)
    }

    /// Replays `tokens` through the grammar: each allowed, stops only when
    /// complete; returns the masks before each token.
    @discardableResult
    static func replay(_ g: Grammar, _ v: TokenVocabulary, stops: Set<Int>, _ tokens: [Int],
                       _ where_: String) -> [[UInt32]] {
        let m = GrammarMatcher(grammar: g, vocabulary: v, stopTokens: stops)
        var states: [[UInt32]] = []
        for (k, t) in tokens.enumerated() {
            states.append(m.mask())
            if stops.contains(t) {
                #expect(m.isComplete, "\(where_): stop token \(k) before the grammar is complete")
                #expect(k == tokens.count - 1)
            } else {
                #expect(m.accept(t), "\(where_): token \(k) (\(t)) not allowed")
            }
        }
        return states
    }

    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func greedyIsBestAllowed(_ m: ReferenceHarnessTests.Model) throws {
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let v = Self.vocabulary(model)
        let stops = Set(model.arch.eosTokenIDs)
        let reqs: [(prompt: [Int], maxNew: Int, sampling: SamplingParams?, grammar: Int?)] = [
            (SchedulerTests.prompt(ids, 0, 23), 12, nil, 0),
            (SchedulerTests.prompt(ids, 1, 9), 30, nil, 1),
            (SchedulerTests.prompt(ids, 2, 14), 20, nil, nil),
            (SchedulerTests.prompt(ids, 3, 5), 28, nil, 2),
        ]
        let got = try Self.run(model, reqs)
        // The unconstrained request: its solo tokens.
        #expect(got.tokens[2] == (try SchedulerTests.solo(model, reqs[2].prompt, reqs[2].maxNew)))
        var completed = 0
        for (i, r) in reqs.enumerated() {
            guard let gi = r.grammar else { continue }
            let toks = got.tokens[i] ?? []
            let g = try Self.schema(Self.grammars[gi])
            let masks = Self.replay(g, v, stops: stops, toks, "\(m.name) request \(i)")
            // Teacher-forced solo logits: each token is the best allowed one.
            let s = try model.makeSession(maxContext: SchedulerTests.context, maxChunk: SchedulerTests.chunk)
            var l = try s.forward(r.prompt, logits: .last)
            for (k, t) in toks.enumerated() {
                let mask = masks[k]
                let allowed = l.indices.filter { GrammarMatcher.allows(mask, $0) && !l[$0].isNaN }
                guard let best = allowed.max(by: { l[$0] < l[$1] || (l[$0] == l[$1] && $0 > $1) }) else {
                    Issue.record("\(m.name) request \(i) token \(k) (\(t)): nothing allowed; stops \(stops), vocab \(l.count), mask words \(mask.count), set \(mask.filter { $0 != 0 }.count), tokens \(toks)")
                    break
                }
                let second = allowed.filter { $0 != best }.map { l[$0] }.max() ?? -.infinity
                if l[best] - second > 1e-5 { #expect(t == best, "\(m.name) request \(i) token \(k)") }
                if k + 1 < toks.count { l = try s.forward([t], logits: .last) }
            }
            if gi == 0 {
                // The enum completes in a few tokens: then only a stop token is allowed.
                #expect(got.finished[i] == .stop && stops.contains(toks.last ?? -1), "\(m.name): \(toks)")
                let text = String(decoding: toks.dropLast().flatMap { v.bytes[$0] }, as: UTF8.self)
                #expect(["\"yes\"", "\"no\"", "\"maybe\""].contains(text.trimmingCharacters(in: .whitespacesAndNewlines)),
                        "\(text.debugDescription)")
            }
            if got.finished[i] == .stop { completed += 1 }
        }
        #expect(completed >= 1)
    }

    /// Without stop tokens a request ends (.stop) when its grammar allows
    /// nothing more: the enum's text and nothing after it.
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func endsWhenNothingIsAllowed(_ m: ReferenceHarnessTests.Model) throws {
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let v = Self.vocabulary(model)
        var log = SchedulerTests.Log()
        let sched = try Scheduler(model: model, config: .init(maxContext: SchedulerTests.context,
                                                              chunkTokens: SchedulerTests.chunk, maxSessions: 2),
                                  onEvent: { log.record($0) })
        for (i, sampling) in [nil, SamplingParams(temperature: 1, seed: 2)].enumerated() {
            _ = try sched.submit(prompt: SchedulerTests.prompt(ids, i, 10), maxNewTokens: 40, sampling: sampling,
                                 stopAtEOS: false,
                                 constraint: GrammarMatcher(grammar: try Self.schema(Self.grammars[0]), vocabulary: v,
                                                            stopTokens: []))
        }
        try sched.runUntilIdle()
        for i in 0..<2 {
            #expect(log.finished[i] == .stop)
            let text = String(decoding: (log.tokens[i] ?? []).flatMap { v.bytes[$0] }, as: UTF8.self)
            #expect(["\"yes\"", "\"no\"", "\"maybe\""].contains(text), "\(m.name): \(text.debugDescription)")
        }
    }

    /// Sampled constrained requests: allowed tokens only, and the same
    /// tokens alone as alongside others (with and without speculation).
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func sampledIsAllowedAndIndependent(_ m: ReferenceHarnessTests.Model) throws {
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let v = Self.vocabulary(model)
        let stops = Set(model.arch.eosTokenIDs)
        let reqs: [(prompt: [Int], maxNew: Int, sampling: SamplingParams?, grammar: Int?)] = [
            (SchedulerTests.prompt(ids, 0, 21), 30, SamplingParams(temperature: 1.2, topP: 0.95, seed: 4), 1),
            (SchedulerTests.prompt(ids, 1, 8), 24, SamplingParams(temperature: 0.8, topK: 20, seed: 9), 2),
            (SchedulerTests.prompt(ids, 2, 12), 16, SamplingParams(temperature: 1, seed: 1), nil),
        ]
        let together = try Self.run(model, reqs)
        for (i, r) in reqs.enumerated() {
            let alone = try Self.run(model, [r])
            #expect(alone.tokens[0] == together.tokens[i], "\(m.name) request \(i)")
            #expect(try Self.run(model, [r], speculative: false).tokens[0] == together.tokens[i])
            if let gi = r.grammar {
                Self.replay(try Self.schema(Self.grammars[gi]), v, stops: stops, together.tokens[i] ?? [],
                                "\(m.name) request \(i)")
            }
        }
    }

    /// Speculation with drafts that are right, wrong, or refused by the
    /// grammar: the tokens of the non-speculative run.
    @Test(arguments: ReferenceHarnessTests.endToEndModels.filter { $0.name.contains("qwen4") })
    func draftsChangeNothing(_ m: ReferenceHarnessTests.Model) throws {
        let model = try SchedulerTests.model(m)
        #expect(model.mtp != nil)
        let ids = try ReferenceFixture(m.name).inputIDs
        let stops = Set(model.arch.eosTokenIDs)
        for sampling in [nil, SamplingParams(temperature: 0.9, topK: 40, seed: 5)] {
            let reqs: [(prompt: [Int], maxNew: Int, sampling: SamplingParams?, grammar: Int?)] = [
                (SchedulerTests.prompt(ids, 0, 17), 26, sampling, 1),
                (SchedulerTests.prompt(ids, 1, 6), 26, sampling, 2),
            ]
            let truth = try Self.run(model, reqs, speculative: false)
            let refused = Int(UInt8(ascii: "Z"))   // never allowed by these grammars
            for (name, o): (String, (Int, [Int]) -> Int) in [
                ("right", { id, out in out.count < (truth.tokens[id]?.count ?? 0) ? truth.tokens[id]![out.count] : 0 }),
                ("wrong", { id, out in (out.count < (truth.tokens[id]?.count ?? 0) ? truth.tokens[id]![out.count] : 0) ^ 1 }),
                ("refused", { _, out in out.count % 2 == 0 ? refused : stops.min()! }),
            ] {
                let got = try Self.run(model, reqs, draftOverride: o)
                #expect(got.tokens == truth.tokens, "\(m.name) \(name) drafts, sampling \(sampling != nil)")
                #expect(got.finished == truth.finished)
            }
        }
    }
}
