import Foundation
import Testing
@testable import MetalChicken

/// /v1/chat/completions on the fixture models: the prompt is the template's
/// rendering, the tokens the scheduler's (= solo), split into reasoning and
/// content at the tokenizer's <think> / </think> ids, as one body or
/// streamed deltas; bad chats are refused.
@Suite struct ChatServerTests {
    typealias Server = CompletionServerTests

    /// Roles as text, content as data; `<think>` ends the generation prompt
    /// when the template is asked to think.
    static let source = """
        {%- for m in messages -%}<{{ m.role }}>{{ m.content | data }}
        {% endfor -%}
        {%- if add_generation_prompt -%}<bot>{%- if think %}<think>{% endif -%}{%- endif -%}
        """

    /// The split the server makes: reasoning from a leading <think> (or the
    /// start, if the prompt ended in one) to the first </think>.
    static func split(_ tokens: [Int], _ m: ReasoningMarkers, startsInReasoning: Bool) -> (reasoning: [Int]?, content: [Int]) {
        var reasoning: [Int]? = startsInReasoning ? [] : nil
        var content: [Int] = []
        var inside = startsInReasoning, ended = false
        for t in tokens {
            if inside {
                if t == m.close { inside = false; ended = true } else { reasoning!.append(t) }
            } else if t == m.open && !ended && content.isEmpty {
                inside = true
                reasoning = reasoning ?? []
            } else {
                content.append(t)
            }
        }
        return (reasoning, content)
    }

    static func events(_ data: Data) -> [[String: Any]] {
        let events = String(decoding: data, as: UTF8.self).components(separatedBy: "\n\n").filter { !$0.isEmpty }
        #expect(events.last == "data: [DONE]")
        return events.dropLast().map { Server.object(Data($0.dropFirst("data: ".count).utf8)) }
    }

    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func chatMatchesSolo(_ m: ReferenceHarnessTests.Model) async throws {
        let model = try SchedulerTests.model(m)
        let template = try ChatTemplate(source: Self.source)
        let messages: [[String: Any]] = [["role": "system", "content": "Be brief."],
                                         ["role": "user", "content": "A <think> tale"]]
        let maxNew = 10
        // Markers from what the model generates for the plain prompt: its
        // first token opens reasoning, a later one closes it.
        let plain = try template.encode(messages: messages, tokenizer: Server.ByteTokenizer())
        let first = try SchedulerTests.solo(model, plain, maxNew)
        let close = try #require(first.dropFirst(3).first { $0 != first[0] })
        let markers = ReasoningMarkers(open: first[0], close: close)
        let tok = Server.ByteTokenizer(specials: ["<think>": markers.open, "</think>": markers.close])
        #expect(ReasoningMarkers(tokenizer: tok) == markers)
        #expect(try template.encode(messages: messages, tokenizer: tok) == plain, "data stays bytes")
        let thinking = try template.encode(messages: messages, tokenizer: tok, options: ["think": true])
        #expect(thinking.last == markers.open)

        let running = try Server.Running(model, context: SchedulerTests.context, chunk: SchedulerTests.chunk,
                                         sessions: 2, tokenizer: tok, chatTemplate: template)
        defer { running.stop() }
        struct Case { let think: Bool; let stream: Bool; var sampling: SamplingParams? }
        let cases = [Case(think: false, stream: false), Case(think: false, stream: true),
                     Case(think: true, stream: false), Case(think: true, stream: true),
                     Case(think: true, stream: true, sampling: .init(temperature: 0.8, topK: 20, seed: 11))]
        let base = running.base
        let results = try await withThrowingTaskGroup(of: (Int, Int, Data).self) { group in
            for (i, c) in cases.enumerated() {
                var body: [String: Any] = ["messages": messages, "max_completion_tokens": maxNew, "stream": c.stream,
                                           "chat_template_kwargs": ["think": c.think]]
                if let p = c.sampling {
                    body["temperature"] = Double(p.temperature)
                    body["top_k"] = p.topK
                    body["seed"] = Int64(bitPattern: p.seed)
                } else {
                    body["temperature"] = 0
                }
                let request = try JSONSerialization.data(withJSONObject: body)
                group.addTask {
                    let (s, d) = try await Server.post(base, json: request, path: "/v1/chat/completions")
                    return (i, s, d)
                }
            }
            var out: [Int: (Int, Data)] = [:]
            for try await (i, s, d) in group { out[i] = (s, d) }
            return out
        }
        let stops = Set(model.arch.eosTokenIDs)
        for (i, c) in cases.enumerated() {
            let prompt = c.think ? thinking : plain
            let solo = try SchedulerTests.solo(model, prompt, maxNew, sampling: c.sampling)
            let (reasoning, content) = Self.split(solo, markers, startsInReasoning: c.think)
            let wantContent = tok.decode(content, skipSpecialTokens: true)
            let wantReasoning = reasoning.map { tok.decode($0, skipSpecialTokens: true) }
            let reason = stops.contains(solo.last!) ? "stop" : "length"
            let (status, data) = results[i]!
            #expect(status == 200, "case \(i): \(String(decoding: data, as: UTF8.self))")
            if c.stream {
                let chunks = Self.events(data)
                #expect(chunks.allSatisfy { $0["object"] as? String == "chat.completion.chunk" && $0["model"] as? String == "test-model" })
                #expect(chunks.allSatisfy { ($0["id"] as? String)?.hasPrefix("chatcmpl-") == true })
                let deltas = chunks.map { Server.choice($0)["delta"] as? [String: Any] ?? [:] }
                #expect(deltas.first?["role"] as? String == "assistant", "case \(i)")
                #expect(deltas.dropFirst().allSatisfy { $0["role"] == nil }, "case \(i)")
                #expect(deltas.compactMap { $0["content"] as? String }.joined() == wantContent, "case \(i)")
                let r = deltas.compactMap { $0["reasoning_content"] as? String }
                #expect(r.joined() == wantReasoning ?? "", "case \(i)")
                #expect(r.allSatisfy { !$0.isEmpty } && deltas.allSatisfy { ($0["content"] as? String) != "" || $0["role"] != nil },
                        "case \(i): no empty deltas")
                // Reasoning deltas all come before content ones.
                let kinds = deltas.compactMap { $0["reasoning_content"] != nil ? 0 : $0["content"] != nil ? 1 : nil }
                #expect(kinds == kinds.sorted(), "case \(i)")
                #expect(chunks.dropLast().allSatisfy { Server.choice($0)["finish_reason"] is NSNull }, "case \(i)")
                #expect(Server.choice(chunks.last ?? [:])["finish_reason"] as? String == reason, "case \(i)")
                #expect((chunks.last?["seed"] as? NSNumber)?.uint64Value == c.sampling?.seed, "case \(i)")
            } else {
                let o = Server.object(data)
                #expect(o["object"] as? String == "chat.completion")
                let message = Server.choice(o)["message"] as? [String: Any] ?? [:]
                #expect(message["role"] as? String == "assistant")
                #expect(message["content"] as? String == wantContent, "case \(i)")
                if let wantReasoning {
                    #expect(message["reasoning_content"] as? String == wantReasoning, "case \(i)")
                } else {
                    #expect(message["reasoning_content"] is NSNull, "case \(i)")
                }
                #expect(Server.choice(o)["finish_reason"] as? String == reason, "case \(i)")
                #expect(o["usage"] as? [String: Int] == ["prompt_tokens": prompt.count, "completion_tokens": solo.count,
                                                         "total_tokens": prompt.count + solo.count], "case \(i)")
            }
        }
        // The plain prompt's first token opened reasoning: the test covers
        // both ways in.
        #expect(Self.split(first, markers, startsInReasoning: false).reasoning != nil)
        #expect(running.server.scheduler.counts == (0, 0))
    }

    /// Tool names in front, each call as name:arguments (arguments as the
    /// template gets them: objects).
    static let toolSource = """
        {%- if tools %}[{{ tools | map(attribute='function') | map(attribute='name') | join(',') }}]{% endif -%}
        {%- for m in messages -%}<{{ m.role }}>{{ m.content | data }}
        {%- for tc in (m.tool_calls or []) %}<function={{ tc.function.name }}:{{ tc.function.arguments | tojson }}>{% endfor %}
        {% endfor -%}<bot>
        """

    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func toolRequests(_ m: ReferenceHarnessTests.Model) async throws {
        let model = try SchedulerTests.model(m)
        let template = try ChatTemplate(source: Self.toolSource)
        let tools: [[String: Any]] = [["type": "function", "function": ["name": "now"]],
                                      ["type": "function", "function": ["name": "add", "parameters": ["type": "object"]]]]
        let messages: [[String: Any]] = [["role": "user", "content": "1+2?"]]
        let plainTok = Server.ByteTokenizer()
        let prompt = try template.encode(messages: messages, tools: tools, tokenizer: plainTok)
        #expect(String(decoding: prompt.map(UInt8.init), as: UTF8.self) == "[now,add]<user>1+2?<bot>", "trim_blocks takes the newline")
        let maxNew = 8
        let solo = try SchedulerTests.solo(model, prompt, maxNew)
        // The model's first token opens a call that never closes.
        let close = try #require((0..<256).first { !solo.contains($0) && !prompt.contains($0) })
        let tok = Server.ByteTokenizer(specials: ["<tool_call>": solo[0], "</tool_call>": close])
        #expect(ToolCallFormat(tokenizer: tok, template: template) == ToolCallFormat(open: solo[0], close: close))
        let running = try Server.Running(model, context: SchedulerTests.context, chunk: SchedulerTests.chunk,
                                         sessions: 2, tokenizer: tok, chatTemplate: template)
        defer { running.stop() }
        let base = running.base
        let stop = Set(model.arch.eosTokenIDs).contains(solo.last!)
        let raw = tok.decode(stop ? Array(solo.dropLast()) : solo, skipSpecialTokens: false)
        for stream in [false, true] {
            let (status, data) = try await Server.post(
                base, ["messages": messages, "tools": tools, "max_tokens": maxNew, "temperature": 0, "stream": stream],
                path: "/v1/chat/completions")
            #expect(status == 200)
            if stream {
                let deltas = Self.events(data).map { Server.choice($0)["delta"] as? [String: Any] ?? [:] }
                #expect(deltas.compactMap { $0["content"] as? String }.joined() == raw)
                #expect(deltas.allSatisfy { $0["tool_calls"] == nil })
            } else {
                let o = Server.object(data)
                let message = Server.choice(o)["message"] as? [String: Any] ?? [:]
                #expect(message["content"] as? String == raw, "unterminated call: the text as it came")
                #expect(message["tool_calls"] == nil)
                #expect(Server.choice(o)["finish_reason"] as? String == (stop ? "stop" : "length"))
                #expect((o["usage"] as? [String: Int])?["prompt_tokens"] == prompt.count)
            }
        }
        // Without tools (or with tool_choice none) the call token is just a
        // special token: skipped in the content.
        let plain = try template.encode(messages: messages, tokenizer: plainTok)
        let plainSolo = try SchedulerTests.solo(model, plain, maxNew)
        for extra: [String: Any] in [[:], ["tools": tools, "tool_choice": "none"]] {
            var body: [String: Any] = ["messages": messages, "max_tokens": maxNew, "temperature": 0]
            body.merge(extra) { a, _ in a }
            let (_, data) = try await Server.post(base, body, path: "/v1/chat/completions")
            let o = Server.object(data)
            #expect(Server.choice(o)["message"].flatMap { ($0 as? [String: Any])?["content"] as? String }
                == tok.decode(plainSolo, skipSpecialTokens: true))
            #expect((o["usage"] as? [String: Int])?["prompt_tokens"] == plain.count)
        }
        // History: arguments as JSON text reach the template as objects.
        let history: [[String: Any]] = messages + [
            ["role": "assistant", "content": NSNull(), "tool_calls": [
                ["id": "c1", "type": "function", "function": ["name": "add", "arguments": #"{"b": 2, "a": 1}"#]],
                ["id": "c2", "type": "function", "function": ["name": "now", "arguments": ""]]]],
            ["role": "tool", "tool_call_id": "c1", "content": "3"]]
        let objects: [[String: Any]] = messages + [
            ["role": "assistant", "content": NSNull(), "tool_calls": [
                ["id": "c1", "type": "function", "function": ["name": "add", "arguments": JinjaObject([("b", 2), ("a", 1)])]],
                ["id": "c2", "type": "function", "function": ["name": "now", "arguments": ""]]]],
            ["role": "tool", "tool_call_id": "c1", "content": "3"]]
        let want = try template.encode(messages: objects, tools: tools, tokenizer: plainTok)
        #expect(String(decoding: want.map(UInt8.init), as: UTF8.self).contains(#"<function=add:{"b": 2, "a": 1}><function=now:"">"#))
        let roomy = try Server.Running(model, context: 256, chunk: 32, sessions: 1, tokenizer: tok, chatTemplate: template)
        defer { roomy.stop() }
        let (status, data) = try await Server.post(roomy.base, ["messages": history, "tools": tools, "max_tokens": 1],
                                                   path: "/v1/chat/completions")
        #expect(status == 200, "\(String(decoding: data, as: UTF8.self))")
        #expect((Server.object(data)["usage"] as? [String: Int])?["prompt_tokens"] == want.count)
        #expect(running.server.scheduler.counts == (0, 0))
    }

    @Test func refusesBadChats() async throws {
        let m = ReferenceHarnessTests.endToEndModels[0]
        let model = try SchedulerTests.model(m)
        let template = try ChatTemplate(source: """
            {%- for m in messages %}{{ m.content }}{% endfor -%}
            {%- if reasoning_effort is defined and reasoning_effort == 'bad' %}{{ raise_exception('effort is bad') }}{% endif -%}
            """)
        let running = try Server.Running(model, context: 32, chunk: 8, sessions: 1, chatTemplate: template)
        defer { running.stop() }
        let base = running.base
        let user: [String: Any] = ["role": "user", "content": "hi"]
        func refused(_ body: [String: Any], _ fragment: String) async throws {
            let (status, data) = try await Server.post(base, body, path: "/v1/chat/completions")
            #expect(status == 400, "\(body)")
            let message = (Server.object(data)["error"] as? [String: Any])?["message"] as? String ?? ""
            #expect(message.contains(fragment), "\(body): \(message)")
        }
        try await refused(["messages": []], "messages")
        try await refused(["messages": [["content": "x"]]], "role")
        // This template writes no calls: no tools.
        try await refused(["messages": [user], "tools": [["type": "function", "function": ["name": "f"]]]], "does not take tools")
        try await refused(["messages": [user, ["role": "tool", "content": "42"]]], "does not take tools")
        try await refused(["messages": [["role": "assistant", "tool_calls": [["id": "1"]]]]], "does not take tools")
        try await refused(["messages": [user], "functions": [["name": "f"]]], "use tools")
        try await refused(["messages": [["role": "function", "content": "x"]]], "use tools")
        try await refused(["messages": [["role": "user", "content": [["type": "image_url", "image_url": "x"]]]]], "text")
        try await refused(["messages": [["role": "user", "content": 5]]], "content")
        try await refused(["messages": [user], "reasoning_effort": "bad"], "effort is bad")
        try await refused(["messages": [user], "enable_thinking": "yes"], "enable_thinking")
        try await refused(["messages": [user], "max_completion_tokens": 0], "max_completion_tokens")
        try await refused(["messages": [user], "logprobs": 1], "logprobs must be a boolean")
        try await refused(["messages": [user], "top_logprobs": 2], "needs logprobs")
        try await refused(["messages": [user], "logprobs": true, "top_logprobs": 21], "top_logprobs")
        try await refused(["messages": [user], "response_format": ["type": "json_object"]], "response_format")
        try await refused(["messages": [["role": "user", "content": String(repeating: "a", count: 40)]]], "context")
        try await refused(["messages": [user], "max_tokens": 40], "exceeds")
        // Accepted: text parts, empty tools; the default length.
        let (ok, data) = try await Server.post(base, ["messages": [["role": "user", "content": [["type": "text", "text": "hi"]]]],
                                                      "tools": [], "temperature": 0, "stop": "\u{1}"],
                                               path: "/v1/chat/completions")
        #expect(ok == 200, "\(String(decoding: data, as: UTF8.self))")
        let usage = Server.object(data)["usage"] as? [String: Int] ?? [:]
        // This template prints the parts as Python does; the default length
        // is what the context has left (32 - 32 + 1).
        let repr = "[{'type': 'text', 'text': 'hi'}]"
        #expect(usage == ["prompt_tokens": repr.utf8.count, "completion_tokens": 1, "total_tokens": repr.utf8.count + 1])
        #expect(Server.choice(Server.object(data))["finish_reason"] as? String == "length")

        // With a template that takes tools.
        let tok = Server.ByteTokenizer(specials: ["<tool_call>": 300, "</tool_call>": 301])
        let tooled = try Server.Running(model, context: 64, chunk: 8, sessions: 1, tokenizer: tok,
                                        chatTemplate: try ChatTemplate(source: Self.toolSource))
        defer { tooled.stop() }
        func refusedTools(_ body: [String: Any], _ fragment: String) async throws {
            let (status, data) = try await Server.post(tooled.base, body, path: "/v1/chat/completions")
            #expect(status == 400, "\(body)")
            let message = (Server.object(data)["error"] as? [String: Any])?["message"] as? String ?? ""
            #expect(message.contains(fragment), "\(body): \(message)")
        }
        let f: [String: Any] = ["type": "function", "function": ["name": "f"]]
        try await refusedTools(["messages": [user], "tools": [["type": "function"]]], "tools[0]")
        try await refusedTools(["messages": [user], "tools": [["type": "retrieval", "function": ["name": "f"]]]], "tools[0]")
        try await refusedTools(["messages": [user], "tools": f], "tools must be an array")
        try await refusedTools(["messages": [user], "tools": [f], "tool_choice": "required"], "tool_choice")
        try await refusedTools(["messages": [user], "tools": [f], "tool_choice": ["type": "function", "function": ["name": "f"]]],
                               "tool_choice")
        try await refusedTools(["messages": [["role": "assistant", "tool_calls": [["id": "1"]]]]], "tool_calls[0]")
        try await refusedTools(["messages": [["role": "assistant", "tool_calls": ["x"]]]], "tool_calls[0]")
        try await refusedTools(["messages": [["role": "assistant", "tool_calls": [["function": ["name": "f", "arguments": "{bad"]]]]]],
                               "arguments must be a JSON object")
        try await refusedTools(["messages": [["role": "assistant", "tool_calls": [["function": ["name": "f", "arguments": "[1]"]]]]]],
                               "arguments must be a JSON object")
        try await refusedTools(["messages": [["role": "assistant", "tool_calls": "x"]]], "must be an array")
        let (auto, _) = try await Server.post(tooled.base, ["messages": [user], "tools": [f], "tool_choice": "auto", "max_tokens": 1],
                                              path: "/v1/chat/completions")
        #expect(auto == 200)

        // A server without a template has no chat endpoint.
        let plain = try Server.Running(model, context: 32, chunk: 8, sessions: 1)
        defer { plain.stop() }
        let (status, _) = try await Server.post(plain.base, ["messages": [user]], path: "/v1/chat/completions")
        #expect(status == 404)
        #expect(running.server.scheduler.counts == (0, 0))
    }
}
