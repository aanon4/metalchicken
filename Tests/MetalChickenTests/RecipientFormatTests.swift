import Foundation
import Testing
@testable import MetalChicken

/// Muse Glimmer's responses: messages to=self are reasoning, to=commentary /
/// to=user content, to=NAME an atem tool call; checked on byte tokens, on
/// Glimmer's own template and tokenizer (when present), and through the
/// server with HarmonyTests' scripted backend (its stop id 304 is <|eot|>).
@Suite struct RecipientFormatTests {
    typealias Server = CompletionServerTests
    typealias Call = ToolCallFormat.Call
    static let specials = ["<|start|>": 300, "<|message|>": 301, "<|eom|>": 302, "<|eot|>": 304]
    static let format = RecipientFormat(start: 300, message: 301, eom: 302, eot: 304)
    static let tok = Server.ByteTokenizer(specials: specials)
    static func ids(_ s: String) -> [Int] { try! tok.encode(s, addBOS: false, allowSpecial: true) }

    struct Split: Equatable {
        var reasoning = "", content = "", hidden = ""
        var tools: [Int] = []
        var ends = 0
    }
    static func split(_ text: String, tools: Bool = true) -> (Split, ChatOutputParser) {
        let p = ChatOutputParser(format: .recipients(format), tokenizer: tok, tools: tools)
        var s = Split()
        var r: [Int] = [], c: [Int] = [], h: [Int] = []
        for t in ids(text) {
            let (part, ended) = p.feed(t)
            if ended { s.ends += 1 }
            switch part {
            case .reasoning: r.append(t)
            case .content: c.append(t)
            case .hidden: h.append(t)
            case .tool: s.tools.append(t)
            }
        }
        (s.reasoning, s.content, s.hidden) = (tok.decode(r, skipSpecialTokens: false), tok.decode(c, skipSpecialTokens: false),
                                              tok.decode(h, skipSpecialTokens: false))
        return (s, p)
    }

    @Test func splitsMessages() {
        // Reasoning, then the answer (the prompt ended with <|start|>assistant).
        let (a, pa) = Self.split(" to=self<|message|>Think 🐔.<|eom|><|start|>assistant to=user<|message|>Hi!<|eot|>")
        #expect(a.reasoning == "Think 🐔." && a.content == "Hi!" && a.tools.isEmpty && a.ends == 1)
        #expect(a.hidden == " to=self<|message|><|eom|><|start|>assistant to=user<|message|><|eot|>")
        #expect(pa.enteredReasoning && !pa.inReasoning)
        #expect(pa.finish(toolTokens: [], endsWithStop: true) == (nil, ""))
        // Commentary is content too; a header without a recipient is the answer.
        let (b, _) = Self.split(" to=commentary<|message|>One moment.<|eom|><|start|>assistant<|message|>Done")
        #expect(b.reasoning == "" && b.content == "One moment.Done" && b.ends == 0)
        // Cut off inside the reasoning; a message left unended by a new <|start|>.
        let (c, pc) = Self.split(" to=self<|message|>Hmm")
        #expect(c.reasoning == "Hmm" && pc.inReasoning)
        let (d, _) = Self.split(" to=self<|message|>Hmm<|start|>assistant to=user<|message|>Yes")
        #expect(d.reasoning == "Hmm" && d.content == "Yes" && d.ends == 1)
    }

    static let weatherCall = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">São Paulo</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n</atem:function_calls>"

    @Test func parsesCalls() {
        // Reasoning, a preamble, then two calls as consecutive messages.
        let model = " to=self<|message|>Need weather.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>"
            + "<|start|>assistant to=get_weather<|message|>\(Self.weatherCall)<|eom|>"
            + "<|start|>assistant to=a&b<|message|><atem:function_calls>\n<atem:invoke name=\"a&amp;b\">\n"
            + "<atem:parameter name=\"note\"> two\nlines </atem:parameter>\n<atem:parameter name=\"o\">{\"k\": [1, true, null]}</atem:parameter>\n"
            + "<atem:parameter name=\"f\">false</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>"
        let (a, pa) = Self.split(model)
        #expect(a.reasoning == "Need weather." && a.content == "Checking." && a.ends == 1)
        #expect(pa.finish(toolTokens: a.tools, endsWithStop: true) == ([
            Call(name: "get_weather", arguments: #"{"city": "São Paulo", "days": 3}"#),
            Call(name: "a&b", arguments: #"{"note": " two\nlines ", "o": {"k": [1, true, null]}, "f": false}"#)], ""))
        // A body that is not one atem call, or no tools in the request: the calls as text.
        let bad = " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\nstray text\n</atem:invoke>\n</atem:function_calls><|eot|>"
        let (b, pb) = Self.split(bad)
        #expect(pb.finish(toolTokens: b.tools, endsWithStop: true)
            == (nil, " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\nstray text\n</atem:invoke>\n</atem:function_calls>"))
        let (c, pc) = Self.split(model, tools: false)
        #expect(pc.finish(toolTokens: c.tools, endsWithStop: true).calls == nil)
        #expect(pc.finish(toolTokens: c.tools, endsWithStop: true).text.hasPrefix("<|start|>assistant to=get_weather<|message|><atem:function_calls>"))
        // Unterminated.
        #expect(RecipientFormat.parseCall("<atem:function_calls>\n<atem:invoke name=\"f\">\n") == nil)
        #expect(RecipientFormat.parseCall("<atem:function_calls><atem:invoke name=\"f\"></atem:invoke></atem:function_calls>")
            == Call(name: "f", arguments: "{}"))
        #expect(RecipientFormat.recipient("<|start|>assistant to=ns.tool") == "ns.tool")
        #expect(RecipientFormat.recipient("<|start|>assistant") == nil)
    }

    /// Calls Glimmer's own template writes parse back; the format is found
    /// from its tokenizer and template.
    @Test(.enabled(if: FileManager.default.fileExists(atPath: glimmer.appendingPathComponent("tokenizer.json").path)))
    func roundTripsTheTemplatesCalls() throws {
        let tok = try loadTokenizer(directory: Self.glimmer)
        let template = try #require(try ChatTemplate.load(directory: Self.glimmer))
        let format = ChatOutputFormat(tokenizer: tok, template: template)
        guard case .recipients(let f) = format else { Issue.record("not the recipient format: \(format)"); return }
        #expect(format.takesTools && format.hasReasoning)
        let tools: [Any] = [["type": "function", "function": [
            "name": "get_weather", "description": "Current weather.",
            "parameters": ["type": "object", "properties": ["city": ["type": "string"], "days": ["type": "integer"]]]]]]
        func call(_ city: String, _ days: Int) -> Any {
            ["id": city, "type": "function",
             "function": ["name": "get_weather", "arguments": JinjaObject([("city", city), ("days", days)])]]
        }
        let messages: [Any] = [["role": "user", "content": "Weather?"],
                               ["role": "assistant", "reasoning_content": "Use the tool twice.", "content": "Let me look.",
                                "tool_calls": [call("Zürich", 2), call("a \"quoted\" city", 1)]]]
        let ids = try template.encode(messages: messages, tools: tools, tokenizer: tok, addGenerationPrompt: false)
        // From the assistant's first message on, as a response would come.
        let first = try tok.encode("<|start|>assistant to=self", addBOS: false, allowSpecial: true)
        let from = try #require((0...(ids.count - first.count)).last { Array(ids[$0..<($0 + first.count)]) == first })
        let p = ChatOutputParser(format: format, tokenizer: tok, tools: true)
        var reasoning: [Int] = [], content: [Int] = [], toolTokens: [Int] = []
        for t in ids[from...] {
            switch p.feed(t).part {
            case .reasoning: reasoning.append(t)
            case .content: content.append(t)
            case .tool: toolTokens.append(t)
            case .hidden: break
            }
        }
        #expect(ids.last == f.eot)
        #expect(tok.decode(reasoning, skipSpecialTokens: false) == "Use the tool twice.")
        #expect(tok.decode(content, skipSpecialTokens: false) == "Let me look.")
        #expect(p.finish(toolTokens: toolTokens, endsWithStop: true) == ([
            Call(name: "get_weather", arguments: #"{"city": "Zürich", "days": 2}"#),
            Call(name: "get_weather", arguments: #"{"city": "a \"quoted\" city", "days": 1}"#)], ""))
    }
    static var glimmer: URL { TestPaths.models.appendingPathComponent("muse-glimmer-1.5-30b/int4") }

    // ---- through the server --------------------------------------------------------------

    /// A small template in Glimmer's shape: reasoning, content, atem calls.
    static let template = try! ChatTemplate(source: """
        {%- for m in messages -%}
        {%- if m.role == "assistant" -%}
        {%- if m.reasoning_content %}<|start|>assistant to=self<|message|>{{ m.reasoning_content }}<|eom|>{% endif -%}
        {%- if m.tool_calls -%}
        {%- for tc in m.tool_calls %}<|start|>assistant to={{ tc.function.name }}<|message|><atem:function_calls>
        <atem:invoke name="{{ tc.function.name }}">
        {% for k, v in tc.function.arguments.items() %}<atem:parameter name="{{ k }}">{{ v }}</atem:parameter>
        {% endfor %}</atem:invoke>
        </atem:function_calls>{{ '<|eot|>' if loop.last else '<|eom|>' }}{% endfor -%}
        {%- else %}<|start|>assistant to=user<|message|>{{ m.content }}<|eot|>{% endif -%}
        {%- else %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{% endif -%}
        {%- endfor -%}
        {%- if tools %}[tools]{% endif -%}
        <|start|>assistant
        """)

    /// Bodies with sorted keys: the tool's properties (city, days) reach
    /// the server in the order the scripted calls write them.
    static func post(_ base: String, _ body: [String: Any], path: String) async throws -> (Int, Data) {
        try await Server.post(base, json: try JSONSerialization.data(withJSONObject: body, options: .sortedKeys), path: path)
    }

    typealias Running = HarmonyTests.RunningScript
    static func running(_ script: String) throws -> Running { try Running(script, tokenizer: tok, template: template) }
    /// JSON text, not a Swift dictionary: the grammar takes parameters in
    /// schema order, and a dictionary's order changes from run to run.
    static let weatherToolJSON = #"{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}"#
    nonisolated(unsafe) static let weatherTool: Any = try! JSONSerialization.jsonObject(with: Data(weatherToolJSON.utf8))

    @Test func serverSplitsReasoningAndAnswer() async throws {
        let r = try Self.running(" to=self<|message|>Say hi.<|eom|><|start|>assistant to=user<|message|>Hello there!<|eot|>")
        defer { r.stop() }
        let messages: [[String: Any]] = [["role": "user", "content": "hi"]]
        let (status, data) = try await Self.post(r.base, ["messages": messages, "max_tokens": 100], path: "/v1/chat/completions")
        #expect(status == 200)
        let c = Server.choice(Server.object(data)), m = c["message"] as? [String: Any] ?? [:]
        #expect(m["content"] as? String == "Hello there!" && m["reasoning_content"] as? String == "Say hi.")
        #expect(m["tool_calls"] == nil && c["finish_reason"] as? String == "stop")
        let (_, events) = try await Self.post(r.base, ["messages": messages, "max_tokens": 100, "stream": true],
                                                path: "/v1/chat/completions")
        let deltas = ChatServerTests.events(events).map { Server.choice($0)["delta"] as? [String: Any] ?? [:] }
        #expect(deltas.compactMap { $0["reasoning_content"] as? String }.joined() == "Say hi.")
        #expect(deltas.compactMap { $0["content"] as? String }.joined() == "Hello there!")
        let firstContent = try #require(deltas.firstIndex { ($0["content"] as? String)?.isEmpty == false })
        #expect(deltas[firstContent...].allSatisfy { $0["reasoning_content"] == nil })
        #expect(String(decoding: r.server.prompt(r.backend, 0), as: UTF8.self) == "<|start|>user<|message|>hi<|eot|><|start|>assistant")
    }

    @Test func serverReturnsCalls() async throws {
        let second = Self.weatherCall.replacingOccurrences(of: "São Paulo", with: "Lima").replacingOccurrences(of: ">3<", with: ">1<")
        let script = " to=self<|message|>Two cities.<|eom|><|start|>assistant to=get_weather<|message|>\(Self.weatherCall)<|eom|>"
            + "<|start|>assistant to=get_weather<|message|>\(second)<|eot|>"
        let r = try Self.running(script)
        defer { r.stop() }
        let messages: [[String: Any]] = [["role": "user", "content": "Weather in São Paulo and Lima?"]]
        for stream in [false, true] {
            let (status, data) = try await Self.post(r.base, ["messages": messages, "tools": [Self.weatherTool], "stream": stream],
                                                       path: "/v1/chat/completions")
            #expect(status == 200)
            var calls: [[String: Any]] = [], content = "", reasoning = "", finish: String?
            if stream {
                for e in ChatServerTests.events(data) {
                    let d = Server.choice(e)["delta"] as? [String: Any] ?? [:]
                    calls += d["tool_calls"] as? [[String: Any]] ?? []
                    content += d["content"] as? String ?? ""
                    reasoning += d["reasoning_content"] as? String ?? ""
                    finish = finish ?? (Server.choice(e)["finish_reason"] as? String)
                }
            } else {
                let c = Server.choice(Server.object(data)), m = c["message"] as? [String: Any] ?? [:]
                calls = m["tool_calls"] as? [[String: Any]] ?? []
                content = m["content"] as? String ?? ""
                reasoning = m["reasoning_content"] as? String ?? ""
                finish = c["finish_reason"] as? String
            }
            let args = calls.map { (($0["function"] as? [String: Any])?["arguments"] as? String) ?? "" }
            #expect(args == [#"{"city": "São Paulo", "days": 3}"#, #"{"city": "Lima", "days": 1}"#], "stream \(stream)")
            #expect(content == "" && reasoning == "Two cities." && finish == "tool_calls", "stream \(stream)")
        }
        // Forced: required (parallel) takes both calls; a named function takes the first.
        let (s1, d1) = try await Self.post(r.base, ["messages": messages, "tools": [Self.weatherTool], "tool_choice": "required"],
                                             path: "/v1/chat/completions")
        #expect(s1 == 200)
        #expect(((Server.choice(Server.object(d1))["message"] as? [String: Any])?["tool_calls"] as? [Any])?.count == 2)
        #expect(r.backend.rejected.isEmpty, "the grammar refused scripted tokens: \(r.backend.rejected)")
        // History: reasoning and calls (arguments as objects) go to the template.
        let history: [[String: Any]] = messages + [
            ["role": "assistant", "content": NSNull(), "reasoning_content": "Two cities.", "tool_calls": [
                ["id": "c1", "type": "function", "function": ["name": "get_weather", "arguments": #"{"city": "Lima"}"#]]]],
            ["role": "tool", "tool_call_id": "c1", "content": "sunny"]]
        let (status, _) = try await Self.post(r.base, ["messages": history, "tools": [Self.weatherTool], "max_tokens": 1],
                                                path: "/v1/chat/completions")
        #expect(status == 200)
        let rendered = String(decoding: r.server.prompt(r.backend, r.backend.prompts.count - 1), as: UTF8.self)
        #expect(rendered.contains("<|start|>assistant to=self<|message|>Two cities.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Lima</atem:parameter>"),
                "\(rendered)")
    }

    @Test func serverForcesANamedCall() async throws {
        let r = try Self.running(" to=get_weather<|message|>\(Self.weatherCall)<|eot|>")
        defer { r.stop() }
        let (status, data) = try await Self.post(r.base, [
            "messages": [["role": "user", "content": "?"]], "tools": [Self.weatherTool],
            "tool_choice": ["type": "function", "function": ["name": "get_weather"]]], path: "/v1/chat/completions")
        #expect(status == 200)
        #expect(((Server.choice(Server.object(data))["message"] as? [String: Any])?["tool_calls"] as? [Any])?.count == 1)
        #expect(r.backend.rejected.isEmpty, "\(r.backend.rejected)")
    }

    @Test func serverConstrainsJSONAnswers() async throws {
        let r = try Self.running(" to=self<|message|>JSON it is.<|eom|><|start|>assistant to=user<|message|>{\"ok\":true}<|eot|>")
        defer { r.stop() }
        let format: [String: Any] = ["type": "json_schema", "json_schema": ["name": "r", "schema": [
            "type": "object", "properties": ["ok": ["type": "boolean"]], "required": ["ok"], "additionalProperties": false]]]
        let (status, data) = try await Self.post(r.base, ["messages": [["role": "user", "content": "ok?"]], "response_format": format],
                                                   path: "/v1/chat/completions")
        #expect(status == 200)
        let m = Server.choice(Server.object(data))["message"] as? [String: Any] ?? [:]
        #expect(m["content"] as? String == #"{"ok":true}"# && m["reasoning_content"] as? String == "JSON it is.")
        #expect(r.backend.rejected.isEmpty, "\(r.backend.rejected)")
    }

    /// The grammar on its own: what it takes and refuses.
    @Test func grammarShapes() throws {
        let tool = try JSONObject.parse(Data(Self.weatherToolJSON.utf8))
        func runner(_ choice: ChatGrammar.Choice, parallel: Bool = true, format: ChatGrammar.ResponseFormat? = nil) throws -> (String) -> Bool {
            let g = try #require(try ChatGrammar.grammar(format: format, tools: [tool], choice: choice, parallel: parallel,
                                                         output: .recipients(Self.format), reasoningClose: nil))
            let st = GrammarStacks(grammar: g)
            return { text in
                var s = st.initial()
                for t in Self.ids(text) {
                    if Self.specials.values.contains(t) { s = st.step(s, special: t) } else { s = st.step(s, UInt8(t)) }
                    if s.isEmpty { return false }
                }
                return GrammarStacks.isComplete(s)
            }
        }
        let call = " to=get_weather<|message|>\(Self.weatherCall)"
        let next = "<|eom|><|start|>assistant"
        let required = try runner(.required)
        #expect(required(call))
        #expect(required(" to=self<|message|>free text <atem:x>{}" + next + " to=self<|message|>more" + next + call))
        #expect(required(call + next + call), "parallel calls")
        #expect(!required(" to=user<|message|>hi"), "a call is required")
        #expect(!required(" to=other<|message|>\(Self.weatherCall)"))
        #expect(!required(call.replacingOccurrences(of: "<atem:parameter name=\"city\">São Paulo</atem:parameter>\n", with: "")),
                "city is required")
        #expect(!required(call.replacingOccurrences(of: ">3<", with: ">x<")), "days is an integer")
        #expect(try runner(.required)(call.replacingOccurrences(of: "<atem:parameter name=\"days\">3</atem:parameter>\n", with: "")),
                "days is optional")
        #expect(!(try runner(.required, parallel: false))(call + next + call), "one call unless parallel")
        #expect(!(try runner(.function("get_weather")))(call + next + call), "a named function: one call")
        let json = try runner(.auto, format: .jsonObject)
        #expect(json(" to=user<|message|>{\"a\":1}") && json(call) && !json(" to=user<|message|>hi"))
        #expect(try ChatGrammar.grammar(format: nil, tools: [tool], choice: .auto, parallel: true,
                                        output: .recipients(Self.format), reasoningClose: nil) == nil, "auto without a format: no grammar")
    }
}
