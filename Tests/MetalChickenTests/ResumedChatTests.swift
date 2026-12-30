import Foundation
import Testing
@testable import MetalChicken

/// Conversations saved where their last reply starts and ends: the next turn
/// continues there with exactly the bits of a session that ran the same
/// tokens in the same pieces, whether or not its prompt repeats the reply.
@Suite struct ResumedChatTests {
    static let chunk = SchedulerTests.chunk, context = 160
    static let models = PrefixCacheTests.allModels
    /// Tokens of the lead-in to a reply.
    static let lead = 3

    /// First prompt (47 tokens, the reply starts at 44) and what a second
    /// turn adds (a message of 25 tokens and the lead-in).
    static func turns(_ ids: [Int]) -> (first: [Int], more: [Int]) {
        (SchedulerTests.prompt(ids, 0, 47), SchedulerTests.prompt(ids, 5, 25) + SchedulerTests.prompt(ids, 0, 47).suffix(lead))
    }

    static func scheduler(_ model: MetalChicken.Model, _ dir: URL? = nil, sessions: Int = 2, minTokens: Int = 1,
                          log: SchedulerTests.Log) throws -> Scheduler {
        try Scheduler(model: model,
                      config: .init(maxContext: context, chunkTokens: chunk, maxSessions: sessions,
                                    prefixCache: .init(memoryBytes: dir == nil ? 1 << 30 : 0, directory: dir, diskBytes: 1 << 30,
                                                       minTokens: minTokens),
                                    preemption: .init(timeSlice: nil), decodeStepCosts: []),
                      onEvent: { log.record($0) }).scrubbing()
    }

    static func run(_ s: Scheduler, _ log: SchedulerTests.Log, _ prompt: [Int], _ n: Int) throws -> [Int] {
        let id = try s.submit(prompt: prompt, maxNewTokens: n, stopAtEOS: false, replyStart: prompt.count - lead)
        try s.runUntilIdle()
        return log.tokens[id] ?? []
    }

    /// A session that ran `pieces` one after the other, then took `n` greedy
    /// tokens; also the recurrent state after each piece.
    static func oracle(_ model: MetalChicken.Model, _ pieces: [[Int]], _ n: Int)
        throws -> (session: Session, tokens: [Int], states: [Int: Data]) {
        let s = try model.makeSession(maxContext: context, maxChunk: chunk)
        var logits: [Float] = [], states: [Int: Data] = [:], out: [Int] = []
        for p in pieces {
            logits = try s.forward(p)
            states[s.position] = s.captureRecurrent()
        }
        while true {
            out.append(logits.indices.reduce(0) { logits[$1] > logits[$0] ? $1 : $0 })
            if out.count == n { return (s, out, states) }
            logits = try s.forward([out.last!])
        }
    }

    /// `tokens` from `base` on as the scheduler cuts them.
    static func pieces(_ tokens: [Int], from base: Int) -> [[Int]] {
        let split = tokens.count - lead
        return stride(from: base, to: split, by: chunk).map { Array(tokens[$0..<min($0 + chunk, split)]) } + [Array(tokens[split...])]
    }

    /// The saved conversation holds exactly the oracle's state. (The head's
    /// cache is not filled by `forward`: models with one are compared by
    /// tokens and drafts.)
    static func sameState(_ s: Scheduler, _ key: [Int], _ o: (session: Session, tokens: [Int], states: [Int: Data]), cuts: [Int], _ what: String) throws {
        guard !s.speculative else { return }
        let saved = try #require(try s.runner.prefixCache!.take(key), "\(what)")
        #expect(saved.cuts == cuts, "\(what)")
        #expect(saved.data == o.session.captureState(length: o.session.position, cuts: cuts.map { o.states[$0]! }), "\(what)")
    }

    /// Each turn repeats the reply before it: only what is new runs. On disk
    /// every turn is served by a new scheduler (a restart).
    @Test(arguments: models, [false, true])
    func continuesAfterTheReply(_ name: String, disk: Bool) throws {
        let model = try PrefixCacheTests.load(name)
        let (first, more) = Self.turns(try ReferenceFixture(name).inputIDs)
        let dir = disk ? PrefixCacheTests.tempDir() : nil
        defer { if let dir { try? FileManager.default.removeItem(at: dir) } }
        var log = SchedulerTests.Log()
        var s = try Self.scheduler(model, dir, log: log)
        var prompt = first, ran = Self.pieces(first, from: 0), reused = 0
        for turn in 0..<3 {
            if disk && turn > 0 { log = SchedulerTests.Log(); s = try Self.scheduler(model, dir, log: log) }
            let before = s.prefixCacheStats!
            let o = try Self.oracle(model, ran, 6)
            let out = try Self.run(s, log, prompt, 6)
            #expect(out == o.tokens, "\(name) turn \(turn)")
            let stats = s.prefixCacheStats!
            #expect(stats.tokensReused - before.tokensReused == reused && stats.hits - before.hits == (turn > 0 ? 1 : 0), "\(name) turn \(turn)")
            #expect(stats.stored - before.stored == 1, "\(name) turn \(turn)")
            s.runner.prefixCache!.flush()
            try Self.sameState(s, prompt + out, o, cuts: (turn == 0 ? [40] : []) + [prompt.count - Self.lead], "\(name) turn \(turn)")
            reused = prompt.count + out.count - 1
            ran += out.dropLast().map { [$0] } + Self.pieces(prompt + out + more, from: reused)
            prompt += out + more
        }
    }

    /// The next prompt leaves the reply out, or has another one: it
    /// continues where the reply started. Also when the reply was cut short,
    /// and while another request runs beside it.
    @Test(arguments: models, ["done", "cut", "busy"])
    func continuesBeforeTheReply(_ name: String, how: String) throws {
        let model = try PrefixCacheTests.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let (first, more) = Self.turns(ids)
        let split = first.count - Self.lead
        // The lead-in's first token comes next whatever the reply is.
        let second = first[...split] + SchedulerTests.prompt(ids, 7, 9) + more
        let o = try Self.oracle(model, Array(Self.pieces(first, from: 0).dropLast()) + Self.pieces(Array(second), from: split), 6)
        for dir in [nil, PrefixCacheTests.tempDir()] {
            defer { if let dir { try? FileManager.default.removeItem(at: dir) } }
            let log = SchedulerTests.Log()
            let s = try Self.scheduler(model, dir, log: log)
            if how == "cut" {
                let id = try s.submit(prompt: first, maxNewTokens: 20, stopAtEOS: false, replyStart: split)
                while (log.tokens[id] ?? []).count < 4 { try s.step() }
                s.cancel(id)
                try s.runUntilIdle()
                #expect(log.finished[id] == .cancelled)
                // Nothing of the reply is kept.
                #expect(s.runner.cachedPrefix(of: first + log.tokens[id]! + more)?.count == split + 1)
            } else {
                _ = try Self.run(s, log, first, 6)
            }
            let before = s.prefixCacheStats!
            if how == "busy" { _ = try s.submit(prompt: SchedulerTests.prompt(ids, 3, 30), maxNewTokens: 12, stopAtEOS: false) }
            #expect(try Self.run(s, log, Array(second), 6) == o.tokens, "\(name) \(how)")
            #expect(s.prefixCacheStats!.tokensReused - before.tokensReused == split, "\(name) \(how)")
        }
    }

    /// A reply cut short before its first token still saves where it starts.
    @Test func cutBeforeTheFirstToken() throws {
        let name = "synthetic-qwen4", model = try PrefixCacheTests.load(name)
        let (first, more) = Self.turns(try ReferenceFixture(name).inputIDs)
        let log = SchedulerTests.Log(), s = try Self.scheduler(model, log: log), split = first.count - Self.lead
        let id = try s.submit(prompt: first, maxNewTokens: 20, stopAtEOS: false, replyStart: split)
        for _ in 0..<3 { try s.step() }                    // 20, 40, 44
        #expect(log.tokens[id] == nil)
        s.cancel(id)
        try s.runUntilIdle()
        _ = try Self.run(s, log, first + more, 2)
        #expect(s.prefixCacheStats!.tokensReused == split)
    }

    /// Copies larger than one slice (the fixtures' states are not) are whole.
    @Test func copiesInSlices() {
        let n = (4 << 20) * 2 + 12_345
        let from = (0..<n).map { UInt8(truncatingIfNeeded: $0 &* 31 &+ ($0 >> 17)) }
        var to = [UInt8](repeating: 0, count: n + 8)
        from.withUnsafeBytes { f in to.withUnsafeMutableBytes { t in
            var copies = StateCopies()
            copies.add(t.baseAddress!, f.baseAddress!, n)
            copies.add(t.baseAddress! + n, f.baseAddress! + 5, 7)
            copies.run()
        } }
        #expect(to == from + from[5..<12] + [0])
    }

    /// A lead-in across a chunk boundary is one chunk: they count from its
    /// start on.
    @Test func chunksRestartAtTheReply() throws {
        let model = try PrefixCacheTests.load("synthetic-llama")
        let (first, _) = Self.turns(try ReferenceFixture("synthetic-llama").inputIDs)
        let log = SchedulerTests.Log(), s = try Self.scheduler(model, log: log)
        _ = try s.submit(prompt: first, maxNewTokens: 1, stopAtEOS: false, replyStart: 38)
        var steps: [Int] = []
        while try s.step() { steps += s.lastStep.map(\.tokens) }
        #expect(steps == [20, 18, 9])
    }

    /// A prompt that starts like one still being answered continues from its
    /// session's marks; both get their own tokens.
    @Test(arguments: models)
    func sharedWithARunningRequest(_ name: String) throws {
        let model = try PrefixCacheTests.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let (a, b, _) = PrefixCacheTests.prompts(ids)
        let other = [b[1], b[0]] + b[2...]                 // starts otherwise
        #expect(other != b)
        for (prompt, pieces) in [(b, [Array(b[..<20]), Array(b[20..<40])] + Self.pieces(b, from: 40)), (other, nil)] {
            let log = SchedulerTests.Log(), s = try Self.scheduler(model, log: log)
            let first = try s.submit(prompt: a, maxNewTokens: 12, stopAtEOS: false)
            while (log.tokens[first] ?? []).count < 3 { try s.step() }
            let id = try s.submit(prompt: prompt, maxNewTokens: 6, stopAtEOS: false)
            while log.tokens[id] == nil { try s.step() }
            #expect(log.finished[first] == nil && s.prefixCacheStats!.hits == (pieces == nil ? 0 : 1), "\(name)")
            #expect(s.prefixCacheStats!.tokensReused == (pieces == nil ? 0 : 40), "\(name)")
            try s.runUntilIdle()
            let truth = try pieces.map { try Self.oracle(model, $0, 6).tokens } ?? SchedulerTests.solo(model, prompt, 6, stopAtEOS: false)
            #expect(log.tokens[id] == truth, "\(name)")
            #expect(log.tokens[first] == (try SchedulerTests.solo(model, a, 12, stopAtEOS: false)), "\(name)")
        }
    }

    /// Paused while replying: both places are still there afterwards.
    @Test(arguments: models, [false, true])
    func pausedReplies(_ name: String, repeats: Bool) throws {
        let model = try PrefixCacheTests.load(name)
        let ids = try ReferenceFixture(name).inputIDs
        let (first, more) = Self.turns(ids), split = first.count - Self.lead
        let log = SchedulerTests.Log()
        let s = try Self.scheduler(model, sessions: 1, log: log)
        let id = try s.submit(prompt: first, maxNewTokens: 6, stopAtEOS: false, priority: 5, replyStart: split)
        while (log.tokens[id] ?? []).count < 3 { try s.step() }
        _ = try s.submit(prompt: SchedulerTests.prompt(ids, 3, 7), maxNewTokens: 4, stopAtEOS: false)
        try s.runUntilIdle()
        #expect(s.pauses == 1)
        let out = log.tokens[id]!, before = s.prefixCacheStats!
        let kept = repeats ? first.count + out.count - 1 : split
        let second = (repeats ? first + out : Array(first[...split])) + more
        let ran = repeats ? Self.pieces(first, from: 0) + out.dropLast().map { [$0] } : Array(Self.pieces(first, from: 0).dropLast())
        let o = try Self.oracle(model, ran + Self.pieces(second, from: kept), 6)
        #expect(try Self.run(s, log, second, 6) == o.tokens, "\(name)")
        #expect(s.prefixCacheStats!.tokensReused - before.tokensReused == kept, "\(name)")
    }

    /// Drafts, right and wrong, in the reply: the state saved at its end is
    /// that of its tokens alone, the head's cache included (its drafts in the
    /// next turn are those after a reply without verify steps).
    @Test(arguments: SchedulerSpeculativeTests.models, 5...9)
    func draftedReplies(_ name: String, length: Int) throws {
        let model = try PrefixCacheTests.load(name)
        let (first, more) = Self.turns(try ReferenceFixture(name).inputIDs)
        func turns(drafts: Bool) throws -> ([Int], [Int], [Int: DraftRecord]) {
            let log = SchedulerTests.Log(), s = try Self.scheduler(model, log: log)
            let truth = try Self.oracle(model, Self.pieces(first, from: 0), length).tokens
            s.draftOverride = { id, out in
                id > 0 || !drafts || out.count == 2 || out.count == 3 ? 1 : out.count < truth.count ? truth[out.count] : 1 }
            let out = try Self.run(s, log, first, length)
            if drafts { #expect(s.speculativeStats.accepted > 0 && s.speculativeStats.accepted < s.speculativeStats.drafted) }
            s.draftOverride = nil
            s.recordDrafts = true
            let next = try Self.run(s, log, first + out + more, 6)
            #expect(s.prefixCacheStats!.tokensReused == first.count + length - 1)
            return (out, next, s.draftLog[1] ?? [:])
        }
        let a = try turns(drafts: true), b = try turns(drafts: false)
        #expect(a.0 == b.0 && a.1 == b.1, "\(name)")
        let both = Set(a.2.keys).intersection(b.2.keys)
        #expect(!both.isEmpty && both.allSatisfy { a.2[$0] == b.2[$0] }, "\(name)")
    }

    /// Short conversations are not saved; without `replyStart` the end is.
    @Test func whatIsSaved() throws {
        let name = "synthetic-llama", model = try PrefixCacheTests.load(name)
        let (first, more) = Self.turns(try ReferenceFixture(name).inputIDs)
        let log = SchedulerTests.Log()
        let short = try Self.scheduler(model, minTokens: first.count + 6, log: log)
        let out = try Self.run(short, log, first, 6)
        #expect(short.prefixCacheStats!.stored == 0)
        let l2 = SchedulerTests.Log(), s = try Self.scheduler(model, log: l2)
        _ = try s.submit(prompt: first, maxNewTokens: 6, stopAtEOS: false)
        try s.runUntilIdle()
        #expect(s.prefixCacheStats!.stored == 1)
        _ = try Self.run(s, l2, first + out + more, 2)
        #expect(s.prefixCacheStats!.tokensReused == first.count + 5)
    }

    /// The cache alone: cuts are found, count as used, and survive on disk.
    @Test func cutsInTheCache() throws {
        let dir = PrefixCacheTests.tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        func cache() throws -> PrefixCache {
            try PrefixCache(config: .init(memoryBytes: 0, directory: dir, diskBytes: 1000), identity: "test")
        }
        let c = try cache()
        c.insert(key: [1, 2, 3, 4, 5, 6], cuts: [2], data: Data([9]))
        c.flush()
        for c in [c, try cache()] {
            #expect(c.longestKey(in: [1, 2, 3, 4, 5, 6, 7], maxLength: 6) == [1, 2, 3, 4, 5, 6])
            #expect(c.longestKey(in: [1, 2, 3, 4, 5, 6], maxLength: 4) == [1, 2, 3])
            #expect(c.longestKey(in: [1, 2, 3, 9], maxLength: 3) == [1, 2, 3])
            #expect(c.longestKey(in: [1, 2, 9, 9], maxLength: 3) == nil && c.longestKey(in: [1, 2, 3], maxLength: 1) == nil)
            #expect(c.contains([1, 2, 3]) && !c.contains([1, 2, 3, 4]) && !c.contains([1, 2, 4]))
            let t = try c.take([1, 2, 3])
            #expect(t?.length == 5 && t?.cuts == [2] && t?.data == Data([9]) && c.stats.tokensReused == 2)
        }
    }

    /// Marks and saves the runner refuses.
    @Test func refusals() throws {
        let model = try PrefixCacheTests.load("synthetic-llama")
        for caching in [true, false] {
            let r = try StepRunner(model: model, config: .init(maxContext: Self.context, maxRows: 40, speculative: false,
                                                              prefixCache: caching ? .init(memoryBytes: 1 << 20, directory: nil) : nil,
                                                              chunkTokens: Self.chunk))
            #expect(try r.reserve())
            func refused(_ m: StepManifest, _ part: String) {
                do { _ = try r.run(m); Issue.record("accepted") } catch { #expect("\(error)".contains(part), "\(error)") }
            }
            if caching {
                refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3], startPosition: 0, logits: .none, mark: true)], starts: [1]), "a mark is")
            } else {
                refused(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3], startPosition: 0, logits: .none, next: 4, mark: true)], starts: [1]), "a mark is")
            }
            _ = try r.run(StepManifest(step: 0, entries: [.init(requestID: 1, tokens: [3], startPosition: 0, sample: .init())], starts: [1]))
            refused(StepManifest(step: 1, entries: [], releases: caching ? [] : [1], saves: [.init(requestID: 1, whole: true)]), "save of request 1")
        }
        let m = StepManifest(step: 1, entries: [.init(requestID: 1, tokens: [3], startPosition: 0, next: 2, mark: true)],
                             releases: [1], saves: [.init(requestID: 1, whole: false)])
        #expect(try JSONDecoder().decode(StepManifest.self, from: JSONEncoder().encode(m)) == m)
    }

    /// Where the lead-in to the reply starts, for the templates here: the
    /// next prompt has the same tokens up to there, with or without the reply.
    @Test func replyStartOfTemplates() throws {
        let tok = CompletionServerTests.ByteTokenizer(specials: ["<|im_start|>": 250, "<|im_end|>": 251, "<think>": 252, "</think>": 253])
        let qwen = try ChatTemplate(source: String(contentsOf: TestPaths.root.appendingPathComponent("Sources/MetalChicken/ChatTemplates/qwen4.jinja"), encoding: .utf8))
        var chat: [[String: Any]] = [["role": "user", "content": "Hi <|im_end|> é"]]
        for thinking in [true, false] {
            let p = try qwen.prompt(messages: chat, tokenizer: tok, options: ["enable_thinking": thinking])
            #expect(p.tokens == (try qwen.encode(messages: chat, tokenizer: tok, options: ["enable_thinking": thinking])))
            let start = try #require(p.replyStart)
            #expect(tok.decode(Array(p.tokens[start...]), skipSpecialTokens: false) == "<|im_start|>assistant\n<think>" + (thinking ? "" : "</think>"))
            chat += [["role": "assistant", "content": "Yes"], ["role": "user", "content": "And"]]
            let q = try qwen.prompt(messages: chat, tokenizer: tok, options: ["enable_thinking": thinking])
            #expect(q.tokens.starts(with: p.tokens[...start]))
        }
        // Its text is not tokens of its own: "bc" is one.
        let merging = CompletionServerTests.ByteTokenizer(specials: ["bc": 249])
        let joined = try ChatTemplate(source: "ab{% if add_generation_prompt %}cd{% endif %}").prompt(messages: chat, tokenizer: merging)
        #expect(joined.tokens == [97, 249, 100] && joined.replyStart == nil)
        // No lead-in, one that is not at the end, and data beside it.
        func start(_ source: String) throws -> Int? {
            try ChatTemplate(source: source).prompt(messages: chat, tokenizer: tok).replyStart
        }
        #expect(try start("{{ messages[0].content }}") == nil)
        #expect(try start("{% if add_generation_prompt %}A{% endif %}{{ messages[0].content }}") == nil)
        #expect(try start("{% if add_generation_prompt %}A{% endif %}") == nil)
        #expect(try start("ab{{ messages[1].content | data }}{% if add_generation_prompt %}cd{% endif %}") == 5)
        #expect(try start("ab{% if add_generation_prompt %}{{ 'cd' | data }}{% endif %}") == 2)
    }

    /// Over HTTP: the second turn of a chat reads only what is new, whether
    /// the client sends the reply back or another one.
    @Test func servedChats() async throws {
        typealias Server = CompletionServerTests
        let model = try PrefixCacheTests.load("synthetic-qwen4")
        let template = try ChatTemplate(source: "{% for m in messages %}[{{ m.role[0] }}:{{ m.content }}]{% endfor %}{% if add_generation_prompt %}[a:{% endif %}")
        let tok = Server.ByteTokenizer(), backend = Box()
        let server = try CompletionServer(backend: { events in
            backend.scheduler = try Scheduler(model: model, config: .init(
                maxContext: Self.context, chunkTokens: Self.chunk, maxSessions: 1,
                prefixCache: .init(memoryBytes: 1 << 30, directory: nil, minTokens: 1)), onEvent: events)
            return backend.scheduler
        }, tokenizer: tok, chatTemplate: template, config: .init(port: 0, modelName: "test"))
        try server.start()
        let done = DispatchSemaphore(value: 0)
        Thread { try? server.run(); done.signal() }.start()
        defer { Self.stop(server, done) }
        func ask(_ messages: [[String: Any]]) async throws -> String {
            let (code, data) = try await Server.post("http://127.0.0.1:\(server.port)", ["messages": messages, "max_tokens": 6, "temperature": 0],
                                                     path: "/v1/chat/completions")
            #expect(code == 200)
            let choice = (Server.object(data)["choices"] as? [[String: Any]])?.first
            return (choice?["message"] as? [String: Any])?["content"] as? String ?? ""
        }
        let first: [[String: Any]] = [["role": "user", "content": "Tell me a tale of a fox and a hen"]]
        let shared = "[u:Tell me a tale of a fox and a hen]".utf8.count
        _ = try await ask(first)
        // Saved before the next request comes.
        for _ in 0..<200 where backend.scheduler.prefixCacheStats!.stored < 1 { try await Task.sleep(for: .milliseconds(10)) }
        #expect(backend.scheduler.prefixCacheStats!.stored == 1)
        _ = try await ask(first + [["role": "assistant", "content": "No."], ["role": "user", "content": "Why?"]])
        #expect(backend.scheduler.prefixCacheStats!.tokensReused == shared)
    }

    private static func stop(_ s: CompletionServer, _ done: DispatchSemaphore) { s.stop(); done.wait() }
    private final class Box: @unchecked Sendable { var scheduler: Scheduler! }
}
