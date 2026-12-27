import Foundation
import Testing
@testable import MetalChicken

/// Hermes-style tool calls (Qwen2.5, Qwen3, Hermes 2 Pro): a JSON object
/// {"name", "arguments"} between <tool_call> and </tool_call>.
struct HermesToolCallTests {
    typealias Server = CompletionServerTests
    typealias Call = ToolCallFormat.Call

    @Test func parsesCallObjects() {
        #expect(ToolCallFormat.parseHermes("\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"São Paulo\", \"days\": [1, 2.5]}}\n")
            == Call(name: "get_weather", arguments: #"{"city": "São Paulo", "days": [1, 2.5]}"#))
        // Either key order (Hermes 2 Pro writes arguments first), no whitespace, empty arguments.
        #expect(ToolCallFormat.parseHermes(#"{"arguments":{"b":true,"a":null},"name":"f"}"#)
            == Call(name: "f", arguments: #"{"b": true, "a": null}"#))
        #expect(ToolCallFormat.parseHermes(#" {"name": "now", "arguments": {}} "#) == Call(name: "now", arguments: "{}"))
        for bad in [#"{"name": "f"}"#, #"{"name": "f", "arguments": "{\"a\": 1}"}"#, #"{"name": 3, "arguments": {}}"#,
                    #"{"name": "f", "arguments": {}, "id": 1}"#, #"{"name": "f", "arguments": {}"#, "[]", "call f"] {
            #expect(ToolCallFormat.parseHermes(bad) == nil, "\(bad)")
        }
    }

    static let specials = ["<tool_call>": 300, "</tool_call>": 301, "<|im_end|>": 304, "<think>": 306, "</think>": 307]
    static let tok = Server.ByteTokenizer(specials: specials)
    static func ids(_ s: String) -> [Int] { try! tok.encode(s, addBOS: false, allowSpecial: true) }
    static let format = ToolCallFormat(open: 300, close: 301, style: .hermes)

    @Test func splitsByTokens() {
        let one = "<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": 1}}\n</tool_call>"
        let two = "<tool_call>\n{\"name\": \"b\", \"arguments\": {}}\n</tool_call>"
        #expect(Self.format.parse(Self.ids(one + "\n" + two), tokenizer: Self.tok)
            == [Call(name: "a", arguments: #"{"x": 1}"#), Call(name: "b", arguments: "{}")])
        #expect(Self.format.parse(Self.ids(one + "\n" + two.dropLast(12)), tokenizer: Self.tok) == nil)
        // The same body read as Qwen4's XML is not a call.
        #expect(ToolCallFormat(open: 300, close: 301).parse(Self.ids(one), tokenizer: Self.tok) == nil)
    }

    /// The grammar of forced calls: an optional opened reasoning block,
    /// then calls written as the template writes them ("\n" between them).
    @Test func grammarShapes() throws {
        let tool = try JSONObject.parse(JSONSerialization.data(withJSONObject: HarmonyTests.weatherTool))
        func grammar(_ choice: ChatGrammar.Choice, parallel: Bool, open: Bool) throws -> GrammarStacks {
            GrammarStacks(grammar: try #require(try ChatGrammar.grammar(
                format: nil, tools: [tool], choice: choice, parallel: parallel,
                output: .tagged(reasoning: ReasoningMarkers(open: 306, close: 307), tools: Self.format),
                reasoningClose: nil, reasoningOpen: open ? ReasoningMarkers(open: 306, close: 307) : nil)))
        }
        func run(_ st: GrammarStacks, _ text: String) -> Bool {
            var s = st.initial()
            for t in Self.ids(text) {
                s = t >= 256 ? st.step(s, special: t) : st.step(s, UInt8(t))
                if s.isEmpty { return false }
            }
            return GrammarStacks.isComplete(s)
        }
        let paris = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Paris\"}}\n</tool_call>"
        let rome = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Rome\"}}\n</tool_call>"
        let required = try grammar(.required, parallel: true, open: true)
        #expect(run(required, paris))
        #expect(run(required, paris + "\n" + rome))
        #expect(run(required, "<think>\nThink.\n</think>\n\n" + paris))
        #expect(!run(required, "Sure." + paris), "a call first")
        #expect(!run(required, paris + rome), "calls are separated by a newline")
        #expect(!run(required, "<tool_call>\n{\"name\": \"other\", \"arguments\": {}}\n</tool_call>"))
        #expect(!run(required, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {}}\n</tool_call>"), "city is required")
        #expect(!run(try grammar(.required, parallel: false, open: true), paris + "\n" + rome), "one call unless parallel")
        #expect(!run(try grammar(.required, parallel: true, open: false), "<think>x</think>" + paris),
                "no reasoning block when the prompt closed it")
    }

    /// A Qwen3-style template (Hermes calls, plain-text turn markers).
    static let template = try! ChatTemplate(source: """
        {%- if tools %}[tools]{% endif -%}
        {%- for m in messages -%}
        {{ m.role }}: {{ m.content or "" }}
        {%- for c in m.tool_calls or [] -%}
        <tool_call>
        {"name": "{{ c.function.name }}", "arguments": {{ c.function.arguments | tojson }}}
        </tool_call>
        {%- endfor %}<|im_end|>
        {%- endfor %}assistant:
        {%- if enable_thinking is defined and not enable_thinking %}<think>

        </think>

        {% endif -%}
        """)

    @Test func serverReturnsCalls() async throws {
        let script = "<think>\nCall it twice.\n</think>\n\n"
            + "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>\n"
            + "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}\n</tool_call><|im_end|>"
        let r = try HarmonyTests.RunningScript(script, tokenizer: Self.tok, template: Self.template)
        defer { r.stop() }
        #expect(r.server.output == .tagged(reasoning: ReasoningMarkers(open: 306, close: 307), tools: Self.format))
        let messages: [[String: Any]] = [["role": "user", "content": "Weather in Paris and Rome?"]]
        for (stream, choice) in [(false, "auto"), (true, "auto"), (false, "required")] {
            let (status, data) = try await Server.post(
                r.base, ["messages": messages, "tools": [HarmonyTests.weatherTool], "tool_choice": choice, "stream": stream],
                path: "/v1/chat/completions")
            #expect(status == 200)
            var calls: [[String: Any]] = [], reasoning = "", finish: String?
            if stream {
                for e in ChatServerTests.events(data) {
                    let d = Server.choice(e)["delta"] as? [String: Any] ?? [:]
                    calls += d["tool_calls"] as? [[String: Any]] ?? []
                    reasoning += d["reasoning_content"] as? String ?? ""
                    finish = finish ?? (Server.choice(e)["finish_reason"] as? String)
                }
            } else {
                let c = Server.choice(Server.object(data)), m = c["message"] as? [String: Any] ?? [:]
                calls = m["tool_calls"] as? [[String: Any]] ?? []
                reasoning = m["reasoning_content"] as? String ?? ""
                finish = c["finish_reason"] as? String
            }
            let args = calls.compactMap { ($0["function"] as? [String: Any])?["arguments"] as? String }
            #expect(args == [#"{"city": "Paris"}"#, #"{"city": "Rome"}"#], "stream \(stream) \(choice)")
            #expect(reasoning.contains("Call it twice.") && finish == "tool_calls", "stream \(stream) \(choice)")
        }
        #expect(r.backend.rejected.isEmpty, "the grammar refused scripted tokens: \(r.backend.rejected)")
        // Thinking off: the prompt closes the reasoning, so a forced call may not open it again.
        let (offStatus, _) = try await Server.post(
            r.base, ["messages": messages, "tools": [HarmonyTests.weatherTool], "tool_choice": "required",
                     "chat_template_kwargs": ["enable_thinking": false]], path: "/v1/chat/completions")
        #expect(offStatus == 200)
        #expect(r.backend.rejected == Self.ids("<think>\nCall it twice.\n</think>\n\n"), "the reasoning block is refused, the calls taken")
        // History: the calls go back to the template as objects.
        let history: [[String: Any]] = messages + [
            ["role": "assistant", "content": "", "tool_calls": [
                ["id": "c1", "type": "function", "function": ["name": "get_weather", "arguments": #"{"city": "Paris"}"#]]]],
            ["role": "tool", "tool_call_id": "c1", "content": "sunny"]]
        let (status, _) = try await Server.post(r.base, ["messages": history, "tools": [HarmonyTests.weatherTool], "max_tokens": 1],
                                                path: "/v1/chat/completions")
        #expect(status == 200)
        let rendered = String(decoding: r.server.prompt(r.backend, r.backend.prompts.count - 1), as: UTF8.self)
        #expect(rendered.contains("<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"),
                "\(rendered)")
    }

    // ---- Qwen3's own template and tokenizer ----------------------------------------

    static var qwen3: URL? { DenseModelTests.directory }

    /// Qwen3 writes <tool_call> and <think> as plain (not special) added
    /// tokens: the format is found, its calls parse back, and the grammar
    /// takes them only with those ids as whole tokens.
    @Test(.enabled(if: qwen3 != nil))
    func roundTripsQwen3sCalls() throws {
        let dir = try #require(Self.qwen3)
        let tok = try loadTokenizer(directory: dir)
        let template = try #require(try ChatTemplate.load(directory: dir))
        let output = ChatOutputFormat(tokenizer: tok, template: template)
        guard case .tagged(let markers?, let format?) = output else { Issue.record("format: \(output)"); return }
        #expect(format.style == .hermes && !tok.isSpecial(format.open) && !tok.isSpecial(markers.open))
        let tools: [Any] = [try JSONObject.parse(JSONSerialization.data(withJSONObject: HarmonyTests.weatherTool))]
        let calls: [Any] = ["Zürich", "Rome"].map { city in
            ["id": city, "type": "function", "function": ["name": "get_weather", "arguments": JinjaObject([("city", city)])]]
        }
        let messages: [Any] = [["role": "user", "content": "Weather?"],
                               ["role": "assistant", "content": "", "reasoning_content": "Two cities.", "tool_calls": calls]]
        let ids = try template.encode(messages: messages, tools: tools, tokenizer: tok, addGenerationPrompt: false)
        // From the assistant's turn on, as a response would come, up to <|im_end|>.
        let head = try tok.encode("<|im_start|>assistant\n", addBOS: false, allowSpecial: true)
        let from = try #require((0...(ids.count - head.count)).last { Array(ids[$0..<($0 + head.count)]) == head }) + head.count
        let imEnd = try #require(tok.specialID("<|im_end|>"))
        let response = Array(ids[from...].prefix { $0 != imEnd })
        let p = ChatOutputParser(format: output, tokenizer: tok, tools: true)
        var reasoning: [Int] = [], toolTokens: [Int] = []
        for t in response {
            switch p.feed(t).part {
            case .reasoning: reasoning.append(t)
            case .tool: toolTokens.append(t)
            case .content, .hidden: break
            }
        }
        #expect(tok.decode(reasoning, skipSpecialTokens: false).trimmingCharacters(in: .whitespacesAndNewlines) == "Two cities.")
        #expect(p.finish(toolTokens: toolTokens, endsWithStop: false).calls
            == [Call(name: "get_weather", arguments: #"{"city": "Zürich"}"#), Call(name: "get_weather", arguments: #"{"city": "Rome"}"#)])
        // The forced-call grammar takes the response token by token, then <|im_end|>.
        let grammar = try #require(try ChatGrammar.grammar(format: nil, tools: tools, choice: .required, parallel: true,
                                                           output: output, reasoningClose: nil, reasoningOpen: markers))
        let size = tok.vocabSize
        let vocab = TokenVocabulary(tokenizer: tok, size: size, controls: output.controlTokens)
        let m = GrammarMatcher(grammar: grammar, vocabulary: vocab, stopTokens: [imEnd])
        for t in response { #expect(m.accept(t), "refused \(t) \(tok.decode([t], skipSpecialTokens: false))"); }
        #expect(m.isComplete && m.allows(imEnd))
        // Without the control ids the call token is only its bytes: refused.
        let plain = GrammarMatcher(grammar: grammar, vocabulary: TokenVocabulary(tokenizer: tok, size: size), stopTokens: [imEnd])
        #expect(!plain.allows(format.open))
    }
}
