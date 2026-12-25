import Foundation
import Testing
@testable import MetalChicken

/// Log-probabilities over HTTP: completions (legacy form) and chat
/// (`logprobs.content`), whole and streamed (the chunks' entries join to
/// the whole body's), for the response's own tokens (not a final stop
/// token, nor past a stop string, nor reasoning), with the raw model's
/// values (replayed solo logits).
@Suite struct ServerLogprobTests {
    typealias Server = CompletionServerTests

    /// Where token k's text ends (scalars, no trailing partial character).
    static func textEnds(_ tok: any Tokenizer, _ tokens: [Int]) -> [Int] {
        tokens.indices.map { k in
            var t = Array(tok.decode(Array(tokens[...k]), skipSpecialTokens: true).unicodeScalars)
            while t.last == "\u{FFFD}" { t.removeLast() }
            return t.count
        }
    }

    static func text(_ tok: any Tokenizer, _ t: Int) -> String { String(decoding: tok.tokenBytes(t), as: UTF8.self) }

    @Test func completions() async throws {
        let m = ReferenceHarnessTests.endToEndModels.first { $0.name == "synthetic-qwen4" }!
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let tok = Server.ByteTokenizer()
        let running = try Server.Running(model, context: SchedulerTests.context, chunk: SchedulerTests.chunk, sessions: 3)
        defer { running.stop() }
        struct Case { let prompt: [Int]; let maxNew: Int; let top: Int; let stream: Bool; var sampling: SamplingParams?
                      var stopAfter: Int? = nil }
        let cases = [
            Case(prompt: SchedulerTests.prompt(ids, 1, 20), maxNew: 9, top: 3, stream: false),
            Case(prompt: SchedulerTests.prompt(ids, 1, 20), maxNew: 9, top: 3, stream: true),
            Case(prompt: SchedulerTests.prompt(ids, 2, 7), maxNew: 8, top: 0, stream: true,
                 sampling: .init(temperature: 0.9, topP: 0.9, seed: 5)),
            Case(prompt: SchedulerTests.prompt(ids, 3, 11), maxNew: 10, top: 20, stream: false,
                 sampling: .init(temperature: 1.1, topK: 12, seed: 6)),
            // A stop string ending inside token 5's text.
            Case(prompt: SchedulerTests.prompt(ids, 4, 9), maxNew: 10, top: 2, stream: true, stopAfter: 5),
            Case(prompt: SchedulerTests.prompt(ids, 4, 9), maxNew: 10, top: 2, stream: false, stopAfter: 5),
        ]
        let eos = Set(model.arch.eosTokenIDs)
        for (i, c) in cases.enumerated() {
            var solo = try SchedulerTests.solo(model, c.prompt, c.maxNew, sampling: c.sampling)
            var body: [String: Any] = ["prompt": c.prompt, "max_tokens": c.maxNew, "stream": c.stream, "logprobs": c.top]
            if let p = c.sampling {
                body["temperature"] = Double(p.temperature)
                if p.topK > 0 { body["top_k"] = p.topK }
                if p.topP < 1 { body["top_p"] = Double(p.topP) }
                body["seed"] = Int64(bitPattern: p.seed)
            } else {
                body["temperature"] = 0
            }
            var cut: Int? = nil
            if let k = c.stopAfter {
                // A stop string of the scalars around token k's text end, found there first.
                let full = Array(tok.decode(solo, skipSpecialTokens: true).unicodeScalars)
                let ends = Self.textEnds(tok, solo)
                guard ends[k] >= 2, ends[k] < full.count else { Issue.record("case \(i): no stop string"); continue }
                var stop = String.UnicodeScalarView()
                stop.append(contentsOf: full[(ends[k] - 2)..<ends[k]])
                let s = String(stop)
                body["stop"] = s
                let text = String(String.UnicodeScalarView(full))
                cut = text.range(of: s).map { text.unicodeScalars.distance(from: text.unicodeScalars.startIndex, to: $0.lowerBound) }
            }
            let (status, data) = try await Server.post(running.base, body)
            #expect(status == 200, "case \(i): \(String(decoding: data, as: UTF8.self))")
            var parts: [[String: Any]] = []
            if c.stream {
                parts = ChatServerTests.events(data).compactMap { Server.choice($0)["logprobs"] as? [String: Any] }
            } else if let lp = Server.choice(Server.object(data))["logprobs"] as? [String: Any] {
                parts = [lp]
            }
            func join<T>(_ key: String, _: T.Type) -> [T] { parts.flatMap { $0[key] as? [T] ?? [] } }
            let tokens = join("tokens", String.self), values = join("token_logprobs", Double.self)
            let tops = join("top_logprobs", [String: Double].self), offsets = join("text_offset", Int.self)
            // Expected tokens: up to a stop string's start, else all but a final stop token.
            let ends = Self.textEnds(tok, solo)
            if let cut {
                var n = 0
                while n < solo.count && (n == 0 ? 0 : ends[n - 1]) < cut { n += 1 }
                solo = Array(solo[..<n])
            } else if eos.contains(solo.last!) {
                solo.removeLast()
            }
            #expect(tokens == solo.map { Self.text(tok, $0) }, "case \(i)")
            // Streams send each token's logprobs with its text, not all at the end.
            if c.stream && solo.count >= 4 { #expect(parts.count >= 3, "case \(i): \(parts.count) chunks with logprobs") }
            #expect(offsets == solo.indices.map { $0 == 0 ? 0 : ends[$0 - 1] }, "case \(i)")
            #expect(tops.count == solo.count && tops.allSatisfy { $0.count <= c.top }, "case \(i)")
            let want = try SchedulerLogprobTests.reference(model, c.prompt, solo, top: c.top)
            #expect(values.count == solo.count)
            for (k, v) in values.enumerated() where k < want.count {
                #expect(abs(v - want[k].0) < 1e-4, "case \(i) token \(k)")
                // Alternatives by text (ids are bytes here, distinct texts unless invalid UTF-8).
                let w = Dictionary(want[k].1.map { (Self.text(tok, $0.0), $0.1) }, uniquingKeysWith: { a, _ in a })
                #expect(Set(tops[k].keys) == Set(w.keys), "case \(i) token \(k)")
            }
        }
    }

    @Test func chat() async throws {
        let m = ReferenceHarnessTests.endToEndModels.first { $0.name == "synthetic-qwen4" }!
        let model = try SchedulerTests.model(m)
        let template = try ChatTemplate(source: ChatServerTests.source)
        let messages: [[String: Any]] = [["role": "user", "content": "A <think> tale"]]
        let maxNew = 10
        let plain = try template.encode(messages: messages, tokenizer: Server.ByteTokenizer())
        let first = try SchedulerTests.solo(model, plain, maxNew)
        let close = try #require(first.dropFirst(3).first { $0 != first[0] })
        let markers = ReasoningMarkers(open: first[0], close: close)
        let tok = Server.ByteTokenizer(specials: ["<think>": markers.open, "</think>": markers.close])
        let thinking = try template.encode(messages: messages, tokenizer: tok, options: ["think": true])
        let running = try Server.Running(model, context: SchedulerTests.context, chunk: SchedulerTests.chunk,
                                         sessions: 2, tokenizer: tok, chatTemplate: template)
        defer { running.stop() }
        let eos = Set(model.arch.eosTokenIDs)
        for think in [false, true] {
            for stream in [false, true] {
                let prompt = think ? thinking : plain
                let body: [String: Any] = ["messages": messages, "max_completion_tokens": maxNew, "stream": stream,
                                           "temperature": 0, "logprobs": true, "top_logprobs": 4,
                                           "chat_template_kwargs": ["think": think]]
                let (status, data) = try await Server.post(running.base, body, path: "/v1/chat/completions")
                #expect(status == 200, "\(String(decoding: data, as: UTF8.self))")
                let solo = try SchedulerTests.solo(model, prompt, maxNew)
                var (_, content) = ChatServerTests.split(solo, markers, startsInReasoning: think)
                if let last = content.last, eos.contains(last) { content.removeLast() }
                let entries: [[String: Any]]
                if stream {
                    entries = ChatServerTests.events(data).flatMap {
                        ((Server.choice($0)["logprobs"] as? [String: Any])?["content"] as? [[String: Any]]) ?? []
                    }
                } else {
                    let lp = Server.choice(Server.object(data))["logprobs"] as? [String: Any]
                    #expect(lp?["refusal"] is NSNull)
                    entries = lp?["content"] as? [[String: Any]] ?? []
                }
                let label = "think \(think) stream \(stream)"
                #expect(entries.map { ($0["bytes"] as? [Int]) ?? [] } == content.map { tok.tokenBytes($0).map(Int.init) }, "\(label)")
                // Content tokens' values: positions after the reasoning in the solo run.
                let all = try SchedulerLogprobTests.reference(model, prompt, solo, top: 4)
                let offset = solo.count - content.count - (eos.contains(solo.last!) ? 1 : 0)
                for (k, e) in entries.enumerated() {
                    let w = all[offset + k]
                    #expect(abs((e["logprob"] as? Double ?? 0) - w.0) < 1e-4, "\(label) token \(k)")
                    let alts = e["top_logprobs"] as? [[String: Any]] ?? []
                    #expect(alts.map { ($0["bytes"] as? [Int]) ?? [] } == w.1.map { tok.tokenBytes($0.0).map(Int.init) },
                            "\(label) token \(k)")
                }
            }
        }
    }

    /// A response that ends with the stop token (special: no text) lists
    /// every token but that one.
    @Test func stopTokenNotListed() async throws {
        let m = ReferenceHarnessTests.endToEndModels.first { $0.name == "synthetic-qwen4" }!
        let model = try SchedulerTests.model(m)
        let ids = try ReferenceFixture(m.name).inputIDs
        let eos = try #require(model.arch.eosTokenIDs.first)
        let tok = Server.ByteTokenizer(specials: ["<eos>": eos])
        let maxNew = 40
        // Sampled hot (the random model's greedy runs never stop).
        var found: ([Int], [Int], SamplingParams)? = nil
        for i in 0..<200 {
            let prompt = SchedulerTests.prompt(ids, i % 7, 9), p = SamplingParams(temperature: 1.5, seed: UInt64(i))
            let solo = try SchedulerTests.solo(model, prompt, maxNew, sampling: p)
            if solo.last == eos && solo.count >= 3 { found = (prompt, solo, p); break }
        }
        let (prompt, solo, p) = try #require(found, "no sampled run that stops")
        let running = try Server.Running(model, context: SchedulerTests.context, chunk: SchedulerTests.chunk,
                                         sessions: 1, tokenizer: tok)
        defer { running.stop() }
        for stream in [false, true] {
            let (status, data) = try await Server.post(running.base, ["prompt": prompt, "max_tokens": maxNew, "stream": stream,
                                                                     "temperature": 1.5, "seed": Int(p.seed), "logprobs": 1])
            #expect(status == 200)
            let parts: [[String: Any]] = stream
                ? ChatServerTests.events(data).compactMap { Server.choice($0)["logprobs"] as? [String: Any] }
                : [Server.choice(Server.object(data))["logprobs"] as? [String: Any] ?? [:]]
            let n = parts.reduce(0) { $0 + (($1["tokens"] as? [String])?.count ?? 0) }
            #expect(n == solo.count - 1, "stream \(stream)")
        }
    }

    @Test func refusals() async throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let running = try Server.Running(try SchedulerTests.model(m), context: 32, chunk: 8, sessions: 1)
        defer { running.stop() }
        for bad: Any in [21, -1, "3", true] {
            let (status, data) = try await Server.post(running.base, ["prompt": "hi", "logprobs": bad])
            #expect(status == 400, "\(bad)")
            #expect(String(decoding: data, as: UTF8.self).contains("logprobs"))
        }
    }
}
