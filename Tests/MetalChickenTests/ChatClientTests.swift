import Foundation
import Testing
@testable import MetalChicken

/// The chat window's client (`ChatClient`, `ChatTurn`) against the server,
/// and the thinking modes instances declare against their own templates.
@Suite struct ChatClientTests {
    typealias Script = HarmonyTests.RunningScript
    static let reply = "<|channel|>analysis<|message|>Say hi.<|end|><|start|>assistant<|channel|>final<|message|>Hello, wörld!"

    static func collect(_ r: Script, _ turns: [ChatTurn], _ set: [String: ModelOption.Value] = [:]) async throws -> ChatTurn {
        var t = try #require(turns.last)
        for try await e in ChatClient(endpoint: URL(string: r.base + "/v1")!).reply(to: ChatTurn.messages(turns), template: set) { t.add(e) }
        return t
    }

    @Test func streamsReplies() async throws {
        let r = try Script(Self.reply + "<|return|>")
        defer { r.stop() }
        let first = try await Self.collect(r, [ChatTurn(user: "hi")])
        #expect(first.reasoning == "Say hi." && first.answer == "Hello, wörld!" && first.state == .done)
        // The next question brings the first exchange; a turn without an answer is left out.
        var failed = ChatTurn(user: "lost")
        failed.end(.failed("x"))
        _ = try await Self.collect(r, [first, failed, ChatTurn(user: "again")])
        let prompt = String(decoding: r.server.prompt(r.backend, 1), as: UTF8.self)
        #expect(prompt.contains("<|message|>hi<|end|>") && prompt.contains("Hello, wörld!") && prompt.contains("again<|end|><|start|>assistant"))
        #expect(!prompt.contains("lost"))
        // Without a final stop token the script ends as a full context does.
        let cut = try Script(Self.reply)
        defer { cut.stop() }
        #expect(try await Self.collect(cut, [ChatTurn(user: "hi")]).state == .full)
    }

    /// The thinking's tokens are counted as they come, markup and answer left
    /// out (the byte tokenizer: one token per byte).
    @Test func countsThinkingTokens() async throws {
        let r = try Script(Self.reply + "<|return|>")
        defer { r.stop() }
        var counts: [Int] = [], thinking = ""
        for try await e in ChatClient(endpoint: URL(string: r.base + "/v1")!).reply(to: ChatTurn.messages([ChatTurn(user: "hi")])) {
            if case .thinkingTokens(let n) = e { counts.append(n) }
            if case .reasoning(let s) = e { thinking += s; #expect(counts.last == thinking.utf8.count) }
        }
        #expect(counts.first == 1 && counts.last == "Say hi.".utf8.count && counts == counts.sorted())
        #expect(try await Self.collect(r, [ChatTurn(user: "hi")]).thinkingTokens == 7)
    }

    /// `usage` is in every chunk when asked for, and in none otherwise.
    @Test func streamedUsageIsOptIn() async throws {
        let r = try Script(Self.reply + "<|return|>")
        defer { r.stop() }
        func post(_ options: Any?) async throws -> (Int, [[String: Any]]) {
            var body: [String: Any] = ["messages": [["role": "user", "content": "hi"]], "stream": true]
            if let options { body["stream_options"] = options }
            let (status, data) = try await CompletionServerTests.post(r.base, body, path: "/v1/chat/completions")
            return (status, status == 200 ? ChatServerTests.events(data) : [])
        }
        for o in [nil, [:], ["continuous_usage_stats": false]] as [[String: Any]?] {
            let (_, events) = try await post(o)
            #expect(!events.isEmpty && events.allSatisfy { $0["usage"] == nil })
        }
        let (_, events) = try await post(["continuous_usage_stats": true])
        let usage = events.compactMap { $0["usage"] as? [String: Any] }
        #expect(!events.isEmpty && usage.count == events.count)
        let last = try #require(usage.last), script = try HarmonyTests.tok.encode(Self.reply + "<|return|>", addBOS: false, allowSpecial: true)
        let prompt = r.server.prompt(r.backend, 0).count
        #expect(last["completion_tokens"] as? Int == script.count)
        #expect(last["total_tokens"] as? Int == (last["prompt_tokens"] as? Int ?? 0) + script.count && prompt > 0)
        #expect((last["completion_tokens_details"] as? [String: Any])?["reasoning_tokens"] as? Int == 7)
        #expect(try await post(["continuous_usage_stats": 1]).0 == 400)
        #expect(try await post("yes").0 == 400)
    }

    @Test func templateVariablesReachTheTemplate() async throws {
        let template = try ChatTemplate(source: "{% if less %}[less]{% endif %}{% if effort %}[{{ effort }}]{% endif %}{% if off is defined and not off %}[on]{% endif %}<|start|>assistant")
        let r = try Script(Self.reply + "<|return|>", template: template)
        defer { r.stop() }
        _ = try await Self.collect(r, [ChatTurn(user: "hi")])
        _ = try await Self.collect(r, [ChatTurn(user: "hi")], ["less": .bool(true), "effort": .text("low"), "off": .bool(false)])
        #expect(String(decoding: r.server.prompt(r.backend, 0), as: UTF8.self) == "<|start|>assistant")
        #expect(String(decoding: r.server.prompt(r.backend, 1), as: UTF8.self) == "[less][low][on]<|start|>assistant")
    }

    @Test func failuresSayWhy() async throws {
        let template = try ChatTemplate(source: "{{ raise_exception('no such effort') }}")
        let r = try Script(Self.reply, template: template)
        await #expect { _ = try await Self.collect(r, [ChatTurn(user: "hi")]) } throws: {
            ($0 as? ChatClient.Failure)?.message.contains("no such effort") == true
        }
        r.stop()
        await #expect(throws: (any Error).self) { _ = try await Self.collect(r, [ChatTurn(user: "hi")]) }    // nobody there
        #expect(ChatClient.error(in: Data(#"{"error": {"message": "gone", "type": "server_error"}}"#.utf8)) == "gone")
    }

    /// Leaving the reply early closes the connection: the request is cancelled.
    @Test func leavingCancels() async throws {
        let r = try Script("<|channel|>final<|message|>" + String(repeating: "word ", count: 200_000))
        defer { r.stop() }
        r.backend.pace = 0.005     // 20 s for the whole reply: it cannot just run out
        for try await e in ChatClient(endpoint: URL(string: r.base + "/v1")!).reply(to: ChatTurn.messages([ChatTurn(user: "hi")])) {
            if case .content = e { break }
        }
        for _ in 0..<500 where r.backend.counts.running > 0 { try await Task.sleep(for: .milliseconds(10)) }
        #expect(r.backend.counts.running == 0 && r.backend.cancelled == [1])
    }

    @Test func waitsAreMeasuredToTheAnswer() {
        let t0 = Date(timeIntervalSince1970: 1000)
        var t = ChatTurn(user: "q", at: t0)
        t.add(.reasoning("a"), at: t0 + 2)
        #expect(t.wait(until: t0 + 3) == 3)
        t.add(.content("b"), at: t0 + 5)
        t.add(.content("c"), at: t0 + 6)
        t.add(.finished("stop"), at: t0 + 9)
        #expect(t.wait(until: t0 + 20) == 5 && t.answer == "bc" && t.state == .done)
        var s = ChatTurn(user: "q", at: t0)
        s.end(.stopped, at: t0 + 4)
        #expect(s.wait(until: t0 + 20) == 4 && s.state == .stopped)
    }

    /// Each declared mode renders, and differently from the others, with the
    /// model's own template (for the models here).
    @Test func declaredModesChangeThePrompt() throws {
        let entries = ModelCatalog(gpuBudget: .max).entries.filter { !$0.thinking.isEmpty }
        #expect(entries.count >= 4)
        for e in entries {
            #expect(e.thinking.filter(\.set.isEmpty).count == 1)
            guard let c = e.copies.first, let template = try ChatTemplate.load(directory: c.directory) else { continue }
            let tok = try loadTokenizer(directory: c.directory)
            let prompts = try e.thinking.map {
                try template.encode(messages: [["role": "user", "content": "Hi"]], tokenizer: tok, options: $0.set.mapValues(\.json))
            }
            #expect(Set(prompts).count == prompts.count, "\(e.id)")
        }
    }
}
