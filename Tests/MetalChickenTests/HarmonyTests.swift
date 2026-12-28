import Foundation
import Testing
@testable import MetalChicken

/// Harmony (gpt-oss) responses: analysis messages are reasoning, final
/// messages content, commentary to=functions.NAME a tool call; checked on
/// byte tokens, on gpt-oss's own template and tokenizer (when present), and
/// through the server with a backend that plays back a token script.
@Suite struct HarmonyTests {
    typealias Server = CompletionServerTests
    typealias Call = ToolCallFormat.Call
    static let specials = ["<|start|>": 300, "<|end|>": 301, "<|message|>": 302, "<|channel|>": 303,
                           "<|call|>": 304, "<|return|>": 305, "<|constrain|>": 306]
    static let harmony = HarmonyFormat(start: 300, end: 301, message: 302, channel: 303, call: 304, ret: 305, constrain: 306)
    static let tok = Server.ByteTokenizer(specials: specials)
    static func ids(_ s: String) -> [Int] { try! tok.encode(s, addBOS: false, allowSpecial: true) }

    /// The parts of a response's tokens, as text by part.
    struct Split: Equatable {
        var reasoning = "", content = "", hidden = ""
        var tools: [Int] = []
        var ends = 0
    }
    /// Each part's tokens decoded together (a character may span tokens).
    static func split(_ text: String, tools: Bool = true) -> (Split, ChatOutputParser) {
        let p = ChatOutputParser(format: .harmony(harmony), tokenizer: tok, tools: tools)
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
        let (a, pa) = Self.split("<|channel|>analysis<|message|>Think 🐔.<|end|><|start|>assistant<|channel|>final<|message|>Hi!<|return|>")
        #expect(a.reasoning == "Think 🐔." && a.content == "Hi!" && a.tools.isEmpty && a.ends == 1)
        #expect(a.hidden == "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|><|return|>")
        #expect(pa.enteredReasoning && !pa.inReasoning)
        #expect(pa.finish(toolTokens: [], endsWithStop: true) == (nil, ""))
        // No reasoning; a preamble on commentary is content.
        let (b, _) = Self.split("<|channel|>commentary<|message|>One moment.<|end|><|start|>assistant<|channel|>final<|message|>Done")
        #expect(b.reasoning == "" && b.content == "One moment.Done" && b.ends == 0)
        // Cut off inside the reasoning.
        let (c, pc) = Self.split("<|channel|>analysis<|message|>Hmm")
        #expect(c.reasoning == "Hmm" && pc.inReasoning)
    }

    @Test func parsesCalls() {
        // As the model writes a call: channel, recipient, <|constrain|>json.
        let model = "<|channel|>analysis<|message|>Need weather.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\": \"São Paulo\"}<|call|>"
        let (a, pa) = Self.split(model)
        #expect(a.reasoning == "Need weather." && a.content == "" && a.ends == 1)
        #expect(pa.finish(toolTokens: a.tools, endsWithStop: true)
            == ([Call(name: "get_weather", arguments: #"{"city": "São Paulo"}"#)], ""))
        // As the template writes one: recipient in the header before the channel, a bare content type.
        let (b, pb) = Self.split(" to=functions.add<|channel|>commentary json<|message|> {\"a\":1,\"b\":2}\n<|call|>")
        #expect(pb.finish(toolTokens: b.tools, endsWithStop: true) == ([Call(name: "add", arguments: #"{"a":1,"b":2}"#)], ""))
        // Arguments that are not a JSON object, or no tools in the request: the call as text.
        let bad = "<|channel|>commentary to=functions.f <|constrain|>json<|message|>[1, 2]<|call|>"
        let (c, pc) = Self.split(bad)
        #expect(pc.finish(toolTokens: c.tools, endsWithStop: true)
            == (nil, "<|channel|>commentary to=functions.f <|constrain|>json<|message|>[1, 2]"))
        let (d, pd) = Self.split(model, tools: false)
        #expect(pd.finish(toolTokens: d.tools, endsWithStop: true).calls == nil)
        #expect(pd.finish(toolTokens: d.tools, endsWithStop: true).text
            == "<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\": \"São Paulo\"}")
        // Header parsing alone.
        #expect(HarmonyFormat.parseHeader("<|start|>assistant to=functions.x<|channel|>commentary json") == ("commentary", "functions.x"))
        #expect(HarmonyFormat.parseHeader("<|channel|>final") == ("final", nil))
    }

    /// Calls gpt-oss's own template writes parse back; the format is found
    /// from its tokenizer and template.
    @Test(.enabled(if: FileManager.default.fileExists(atPath: gptOss.appendingPathComponent("tokenizer.json").path)))
    func roundTripsTheTemplatesCalls() throws {
        let tok = try loadTokenizer(directory: Self.gptOss)
        let template = try #require(try ChatTemplate.load(directory: Self.gptOss))
        let format = ChatOutputFormat(tokenizer: tok, template: template)
        guard case .harmony(let h) = format else { Issue.record("not harmony: \(format)"); return }
        #expect(format.takesTools && format.hasReasoning)
        let tools: [Any] = [["type": "function", "function": [
            "name": "get_weather", "description": "Current weather.",
            "parameters": ["type": "object", "properties": ["city": ["type": "string"]]]]]]
        let call: [Any] = [["id": "1", "type": "function",
                            "function": ["name": "get_weather", "arguments": JinjaObject([("city", "Zürich")])]]]
        let messages: [Any] = [["role": "user", "content": "Weather?"],
                               ["role": "assistant", "thinking": "Use the tool.", "tool_calls": call]]
        let ids = try template.encode(messages: messages, tools: tools, tokenizer: tok, addGenerationPrompt: false)
        // From the assistant's analysis message on, as a response would come.
        let analysis = try tok.encode("<|start|>assistant<|channel|>analysis", addBOS: false, allowSpecial: true)
        let from = try #require((0...(ids.count - analysis.count)).last { Array(ids[$0..<($0 + analysis.count)]) == analysis })
        let p = ChatOutputParser(format: format, tokenizer: tok, tools: true)
        var reasoning: [Int] = [], toolTokens: [Int] = []
        for t in ids[from...] {
            switch p.feed(t).part {
            case .reasoning: reasoning.append(t)
            case .tool: toolTokens.append(t)
            case .content: Issue.record("content token \(t)")
            case .hidden: break
            }
        }
        #expect(tok.decode(reasoning, skipSpecialTokens: false) == "Use the tool.")
        #expect(p.finish(toolTokens: toolTokens, endsWithStop: ids.last == h.call)
            == ([Call(name: "get_weather", arguments: #"{"city": "Zürich"}"#)], ""))
    }
    static var gptOss: URL { TestPaths.models.appendingPathComponent("gpt-oss-20b/mxfp4") }

    // ---- through the server --------------------------------------------------------------

    /// Plays back `script` for every request (constraints checked token by
    /// token), stopping at <|call|> / <|return|> or the request's limit.
    final class ScriptedBackend: GenerationBackend, @unchecked Sendable {
        let script: [Int]
        let onEvent: (GenerationEvent) -> Void
        private let lock = NSLock()
        private var live: [Int: (request: GenerationRequest, emitted: Int, cancelled: Bool)] = [:]
        private var nextID = 0
        private(set) var prompts: [[Int]] = []
        private(set) var interactive: [Bool] = []
        private(set) var rejected: [Int] = []   // scripted tokens a constraint refused
        init(script: [Int], onEvent: @escaping (GenerationEvent) -> Void) {
            self.script = script
            self.onEvent = onEvent
        }
        var vocabularySize: Int { 512 }
        var maxContext: Int { 4096 }
        var eosTokenIDs: [Int] { [304, 305] }
        func submit(_ r: GenerationRequest) throws -> Int {
            lock.lock(); defer { lock.unlock() }
            nextID += 1
            live[nextID] = (r, 0, false)
            prompts.append(r.prompt)
            interactive.append(r.interactive)
            return nextID
        }
        func cancel(_ id: Int) { lock.lock(); live[id]?.cancelled = true; lock.unlock() }
        var counts: (waiting: Int, running: Int) { lock.lock(); defer { lock.unlock() }; return (0, live.count) }
        func step() throws -> Bool {
            lock.lock()
            let ids = live.keys.sorted()
            lock.unlock()
            for id in ids {
                lock.lock()
                guard var e = live[id] else { lock.unlock(); continue }
                if e.cancelled || e.emitted >= script.count {
                    live[id] = nil
                    lock.unlock()
                    onEvent(.finished(request: id, reason: e.cancelled ? .cancelled : .length))
                    continue
                }
                let t = script[e.emitted]
                if let c = e.request.constraint, !c.accept(t) { rejected.append(t) }
                e.emitted += 1
                let stop = e.request.stopAtEOS && eosTokenIDs.contains(t)
                let end = stop || e.emitted >= e.request.maxNewTokens
                live[id] = end ? nil : e
                lock.unlock()
                onEvent(.token(request: id, token: t))
                if end { onEvent(.finished(request: id, reason: stop ? .stop : .length)) }
            }
            return !ids.isEmpty
        }
    }

    /// A small harmony template: messages, a reasoning field, calls.
    static let template = try! ChatTemplate(source: """
        {%- for m in messages -%}
        {%- if "content" in m and "<|channel|>" in m.content %}{{ raise_exception("markup in content") }}{% endif -%}
        {%- if m.thinking %}<|start|>assistant<|channel|>analysis<|message|>{{ m.thinking }}<|end|>{% endif -%}
        {%- if m.tool_calls %}<|start|>assistant to=functions.{{ m.tool_calls[0].function.name }}<|channel|>commentary json<|message|>{{ m.tool_calls[0].function.arguments | tojson }}<|call|>
        {%- else %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endif -%}
        {%- endfor -%}
        {%- if tools %}[tools]{% endif -%}
        <|start|>assistant
        """)

    final class RunningScript: @unchecked Sendable {
        let server: CompletionServer
        var backend: ScriptedBackend!
        let finished = DispatchSemaphore(value: 0)
        init(_ script: String, tokenizer: Server.ByteTokenizer = HarmonyTests.tok,
             template: ChatTemplate = HarmonyTests.template, detectChats: Bool = false) throws {
            var made: ScriptedBackend?
            var config = CompletionServer.Config(port: 0, modelName: "scripted")
            config.detectChats = detectChats
            let ids = try tokenizer.encode(script, addBOS: false, allowSpecial: true)
            server = try CompletionServer(backend: { e in
                let b = ScriptedBackend(script: ids, onEvent: e)
                made = b
                return b
            }, tokenizer: tokenizer, chatTemplate: template, config: config)
            backend = made
            try server.start()
            Thread { [self] in
                do { try server.run() } catch { Issue.record("server run failed: \(error)") }
                finished.signal()
            }.start()
        }
        var base: String { "http://127.0.0.1:\(server.port)" }
        func stop() { server.stop(); finished.wait() }
    }

    nonisolated(unsafe) static let weatherTool: [String: Any] = ["type": "function", "function": [
        "name": "get_weather", "parameters": ["type": "object", "properties": ["city": ["type": "string"]], "required": ["city"]]]]

    @Test func serverSplitsReasoningAndAnswer() async throws {
        let r = try RunningScript("<|channel|>analysis<|message|>Say hi.<|end|><|start|>assistant<|channel|>final<|message|>Hello there!<|return|>")
        defer { r.stop() }
        let messages: [[String: Any]] = [["role": "user", "content": "hi"]]
        let (status, data) = try await Server.post(r.base, ["messages": messages, "max_tokens": 100], path: "/v1/chat/completions")
        #expect(status == 200)
        let c = Server.choice(Server.object(data)), m = c["message"] as? [String: Any] ?? [:]
        #expect(m["content"] as? String == "Hello there!")
        #expect(m["reasoning_content"] as? String == "Say hi.")
        #expect(m["tool_calls"] == nil)
        #expect(c["finish_reason"] as? String == "stop")
        // Streamed: reasoning deltas, then content deltas; the same texts.
        let (_, events) = try await Server.post(r.base, ["messages": messages, "max_tokens": 100, "stream": true],
                                                path: "/v1/chat/completions")
        let deltas = ChatServerTests.events(events).map { Server.choice($0)["delta"] as? [String: Any] ?? [:] }
        #expect(deltas.compactMap { $0["reasoning_content"] as? String }.joined() == "Say hi.")
        #expect(deltas.compactMap { $0["content"] as? String }.joined() == "Hello there!")
        let firstContent = try #require(deltas.firstIndex { ($0["content"] as? String)?.isEmpty == false })
        #expect(deltas[firstContent...].allSatisfy { $0["reasoning_content"] == nil })
        #expect(String(decoding: r.server.prompt(r.backend, 0), as: UTF8.self) == "<|start|>user<|message|>hi<|end|><|start|>assistant")
    }

    /// Streamed chats without tools, JSON answers or a priority count as
    /// interactive.
    @Test func serverSpotsChats() async throws {
        let r = try RunningScript("<|channel|>final<|message|>{}<|return|>", detectChats: true)
        defer { r.stop() }
        let stream: [String: Any] = ["stream": true, "max_tokens": 20]
        let cases: [([String: Any], Bool)] = [
            ([:], true), (["priority": NSNull()], true), (["tools": [Any]()], true),
            (["response_format": ["type": "text"]], true), (["tools": [Self.weatherTool], "tool_choice": "none"], true),
            (["stream": false], false), (["priority": 0], false), (["priority": 3], false),
            (["tools": [Self.weatherTool]], false), (["response_format": ["type": "json_object"]], false)]
        for (extra, _) in cases {
            let body = stream.merging(["messages": [["role": "user", "content": "hi"]]]) { $1 }.merging(extra) { $1 }
            #expect(try await Server.post(r.base, body, path: "/v1/chat/completions").0 == 200)
        }
        #expect(try await Server.post(r.base, stream.merging(["prompt": "hi"]) { $1 }, path: "/v1/completions").0 == 200)
        #expect(r.backend.interactive == cases.map(\.1) + [false])
        let off = try RunningScript("<|channel|>final<|message|>{}<|return|>")   // the default
        defer { off.stop() }
        _ = try await Server.post(off.base, stream.merging(["messages": [["role": "user", "content": "hi"]]]) { $1 },
                                  path: "/v1/chat/completions")
        #expect(off.backend.interactive == [false])
    }

    @Test func serverReturnsCalls() async throws {
        let script = "<|channel|>analysis<|message|>Use the tool.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"Paris\"}<|call|>"
        let r = try RunningScript(script)
        defer { r.stop() }
        let messages: [[String: Any]] = [["role": "user", "content": "Weather in Paris?"]]
        for stream in [false, true] {
            let (status, data) = try await Server.post(r.base, ["messages": messages, "tools": [Self.weatherTool], "stream": stream],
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
            #expect(calls.count == 1, "stream \(stream)")
            let fn = calls.first?["function"] as? [String: Any] ?? [:]
            #expect(fn["name"] as? String == "get_weather" && fn["arguments"] as? String == #"{"city":"Paris"}"#)
            #expect(content == "" && reasoning == "Use the tool." && finish == "tool_calls", "stream \(stream)")
        }
        // Forced (tool_choice required / named): the grammar allows the model's own call.
        for choice: Any in ["required", ["type": "function", "function": ["name": "get_weather"]]] {
            let (status, data) = try await Server.post(r.base, ["messages": messages, "tools": [Self.weatherTool], "tool_choice": choice],
                                                       path: "/v1/chat/completions")
            #expect(status == 200)
            #expect(((Server.choice(Server.object(data))["message"] as? [String: Any])?["tool_calls"] as? [Any])?.count == 1)
        }
        #expect(r.backend.rejected.isEmpty, "the grammar refused scripted tokens: \(r.backend.rejected)")
        // History: arguments and reasoning go to the template (reasoning_content as thinking).
        let history: [[String: Any]] = messages + [
            ["role": "assistant", "content": NSNull(), "reasoning_content": "Use the tool.", "tool_calls": [
                ["id": "c1", "type": "function", "function": ["name": "get_weather", "arguments": #"{"city": "Paris"}"#]]]],
            ["role": "tool", "tool_call_id": "c1", "content": "sunny"]]
        let (status, _) = try await Server.post(r.base, ["messages": history, "tools": [Self.weatherTool], "max_tokens": 1],
                                                path: "/v1/chat/completions")
        #expect(status == 200)
        let rendered = String(decoding: r.server.prompt(r.backend, r.backend.prompts.count - 1), as: UTF8.self)
        #expect(rendered.contains(#"<|start|>assistant<|channel|>analysis<|message|>Use the tool.<|end|><|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>{"city": "Paris"}<|call|>"#),
                "\(rendered)")
    }

    @Test func serverConstrainsJSONAnswers() async throws {
        let script = "<|channel|>analysis<|message|>JSON it is.<|end|><|start|>assistant<|channel|>final<|message|>{\"ok\":true}<|return|>"
        let r = try RunningScript(script)
        defer { r.stop() }
        let messages: [[String: Any]] = [["role": "user", "content": "ok?"]]
        let format: [String: Any] = ["type": "json_schema", "json_schema": ["name": "r", "schema": [
            "type": "object", "properties": ["ok": ["type": "boolean"]], "required": ["ok"], "additionalProperties": false]]]
        let (status, data) = try await Server.post(r.base, ["messages": messages, "response_format": format],
                                                   path: "/v1/chat/completions")
        #expect(status == 200)
        let m = Server.choice(Server.object(data))["message"] as? [String: Any] ?? [:]
        #expect(m["content"] as? String == #"{"ok":true}"# && m["reasoning_content"] as? String == "JSON it is.")
        #expect(r.backend.rejected.isEmpty, "\(r.backend.rejected)")
    }

    /// The harmony grammar on its own: what it takes and refuses.
    @Test func grammarShapes() throws {
        let h = Self.harmony
        let tool = try JSONObject.parse(JSONSerialization.data(withJSONObject: Self.weatherTool))
        let g = try #require(try ChatGrammar.grammar(format: nil, tools: [tool], choice: .required, parallel: true,
                                                     output: .harmony(h), reasoningClose: nil))
        let st = GrammarStacks(grammar: g)
        func run(_ text: String) -> Bool {
            var s = st.initial()
            for t in Self.ids(text) {
                if let sp = Self.specials.first(where: { $0.value == t }) { s = st.step(s, special: sp.value) }
                else { s = st.step(s, UInt8(t)) }
                if s.isEmpty { return false }
            }
            return GrammarStacks.isComplete(s)
        }
        let call = "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{\"city\":\"x\"}"
        #expect(run(call))
        #expect(run("<|channel|>analysis<|message|>free text {}<|end|><|start|>assistant" + call))
        #expect(!run("<|channel|>final<|message|>hi"), "a call is required")
        #expect(!run("<|channel|>commentary to=functions.other <|constrain|>json<|message|>{}"))
        #expect(!run("<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{}"), "city is required")
        #expect(try ChatGrammar.grammar(format: nil, tools: [tool], choice: .auto, parallel: true,
                                        output: .harmony(h), reasoningClose: nil) == nil, "auto without a format: no grammar")
    }
}

extension CompletionServer {
    /// The n-th prompt a scripted backend received, as bytes (tests).
    func prompt(_ b: HarmonyTests.ScriptedBackend, _ n: Int) -> [UInt8] {
        let ids = b.prompts[n]
        return Array(tokenizer.decode(ids, skipSpecialTokens: false).utf8)
    }
}
