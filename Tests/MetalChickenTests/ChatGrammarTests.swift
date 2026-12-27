import Foundation
import Testing
@testable import MetalChicken

/// Chat grammars: text up to a terminator, forced tool calls in Qwen4's
/// format (random walks parse with `ToolCallFormat` to calls whose
/// arguments match the schemas) and the server's response_format /
/// tool_choice on the fixture models.
@Suite struct ChatGrammarTests {
    typealias Server = CompletionServerTests

    @Test func textUntilTerminator() throws {
        for term in ["\n</parameter>", "aab", "x", "abab"] {
            let b = GrammarBuilder()
            let r = b.rule(b.textUntil(term))
            let g = try b.build(root: r)
            for (text, ok) in [("", false), (term, true), ("hello" + term, true), ("é🐔" + term, true),
                               (term + term, false), ("a" + term + "b" + term, false), ("ab", false),
                               (String(term.dropLast()) + term, true)] {
                #expect(GrammarTests.matches(g, text) == ok, "\(term.debugDescription): \(text.debugDescription)")
            }
            // Random texts: matched exactly when the terminator first occurs at the end.
            var rng = SplitMix(seed: 3)
            let alphabet = Array(Set(term + "ab\n<é"))
            for _ in 0..<300 {
                let n = Int(rng.next() % 12)
                var text = String((0..<n).map { _ in alphabet[Int(rng.next() % UInt64(alphabet.count))] })
                if rng.next() % 2 == 0 { text += term }
                let first = text.range(of: term)
                let want = first != nil && first!.upperBound == text.endIndex
                #expect(GrammarTests.matches(g, text) == want, "\(term.debugDescription): \(text.debugDescription)")
            }
        }
    }

    nonisolated(unsafe) static let tools: [Any] = try! JinjaObject.parse(Data("""
        [{"type": "function", "function": {"name": "now"}},
         {"type": "function", "function": {"name": "add", "parameters": {"type": "object",
           "properties": {"a": {"type": "integer"}, "b": {"type": "number"}, "note": {"type": "string"}},
           "required": ["a", "b"]}}},
         {"type": "function", "function": {"name": "find", "parameters": {"type": "object",
           "properties": {"query": {"type": "string", "description": "words"}, "tags": {"type": "array",
             "items": {"enum": ["x", "y"]}}, "code": {"type": "string", "maxLength": 2}}, "required": ["query"]}}}]
        """.utf8)) as! [Any]

    static func parameters(_ name: String) -> Any? {
        for t in tools {
            let fn = (t as! JinjaObject)["function"] as! JinjaObject
            if fn["name"] as? String == name { return fn["parameters"] ?? JinjaObject([]) }
        }
        return nil
    }

    /// Random walks over bytes and special tokens of `g` (complete ones).
    static func walks(_ g: Grammar, count: Int, seed: UInt64) -> [[Int]] {
        let st = GrammarStacks(grammar: g)
        var rng = SplitMix(seed: seed)
        var out: [[Int]] = []
        // Raw strings end only at "\n</parameter>": often follow it.
        let hint = Array("\n</parameter>\n".utf8)
        for _ in 0..<count {
            var s = st.initial(), seq: [Int] = [], h = 0
            while seq.count < 600 {
                let set = st.allowedBytes(s)
                let bytes = (0...255).filter { set.contains(UInt8($0)) }
                let specials = st.specials(s)
                if GrammarStacks.isComplete(s) && (rng.next() % 3 == 0 || bytes.isEmpty && specials.isEmpty) {
                    out.append(seq)
                    break
                }
                let options = bytes.map { -1 - $0 } + specials   // bytes as negatives
                guard !options.isEmpty else { break }
                // Prefer ASCII letters, digits and closers so walks end.
                let nice = options.filter { $0 >= 0 || "<>/\n\"]}0123456789abcxy".utf8.contains(UInt8(-1 - $0)) }
                let pool = !nice.isEmpty && rng.next() % 4 != 0 ? nice : options
                var o = pool[Int(rng.next() % UInt64(pool.count))]
                if set.contains(hint[h]) && rng.next() % 8 != 0 {
                    o = -1 - Int(hint[h])
                    h = (h + 1) % hint.count
                } else {
                    h = 0
                }
                if o >= 0 { s = st.step(s, special: o) } else { s = st.step(s, UInt8(-1 - o)) }
                seq.append(o)
            }
        }
        return out
    }

    /// Byte walks as tokens of a ByteTokenizer whose specials are `open` / `close`.
    static func tokens(_ walk: [Int]) -> [Int] { walk.map { $0 >= 0 ? $0 : -1 - $0 } }

    @Test(arguments: [ChatGrammar.Choice.required, .function("find")], [true, false])
    func callWalksParse(_ choice: ChatGrammar.Choice, _ parallel: Bool) throws {
        let open = 300, close = 301
        let format = ToolCallFormat(open: open, close: close)
        let tok = Server.ByteTokenizer(specials: ["<tool_call>": open, "</tool_call>": close])
        let g = try #require(try ChatGrammar.grammar(format: nil, tools: Self.tools, choice: choice, parallel: parallel,
                                                     output: .tagged(reasoning: nil, tools: format), reasoningClose: nil))
        let walks = Self.walks(g, count: 120, seed: parallel ? 1 : 2)
        #expect(walks.count > 40)
        var counts: Set<Int> = []
        for w in walks {
            let toks = Self.tokens(w)
            guard let calls = format.parse(toks, tokenizer: tok) else {
                Issue.record("does not parse: \(tok.decode(toks, skipSpecialTokens: false).debugDescription)")
                continue
            }
            counts.insert(calls.count)
            #expect(toks.first == open && toks.last == close)
            #expect(parallel && choice == .required ? calls.count >= 1 : calls.count == 1)
            for c in calls {
                if case .function(let only) = choice { #expect(c.name == only) }
                let schema = try #require(Self.parameters(c.name), "unknown function \(c.name)")
                guard let args = try? JinjaObject.parse(Data(c.arguments.utf8)) as? JinjaObject else {
                    Issue.record("arguments not an object: \(c.arguments)")
                    continue
                }
                // Plain strings may read back as other JSON (as the template writes them): checked as any value.
                var relaxed = schema as! JinjaObject
                if var props = relaxed["properties"] as? JinjaObject {
                    for (k, v) in props.pairs where ChatGrammar.isPlainString(v) { props = props.setting(k, true) }
                    relaxed = relaxed.setting("properties", props)
                }
                #expect(GrammarTests.valid(args, relaxed, root: relaxed), "\(c.name): \(c.arguments)")
            }
        }
        if parallel && choice == .required { #expect(counts.contains { $0 > 1 }) }
    }

    /// Calls as the template writes them (raw plain strings, JSON
    /// otherwise, schema order, required parameters present).
    @Test func callTexts() throws {
        let open = 300, close = 301
        let g = try #require(try ChatGrammar.grammar(format: nil, tools: Self.tools, choice: .required, parallel: true,
                                                     output: .tagged(reasoning: nil, tools: ToolCallFormat(open: open, close: close)),
                                                     reasoningClose: nil))
        let st = GrammarStacks(grammar: g)
        func matches(_ calls: [String]) -> Bool {
            var s = st.initial()
            for c in calls {
                s = st.step(s, special: open)
                for b in c.utf8 { if s.isEmpty { return false }; s = st.step(s, b) }
                if s.isEmpty { return false }
                s = st.step(s, special: close)
            }
            return GrammarStacks.isComplete(s)
        }
        func p(_ k: String, _ v: String) -> String { "<parameter=\(k)>\n\(v)\n</parameter>\n" }
        func call(_ name: String, _ ps: [String]) -> String { "\n<function=\(name)>\n" + ps.joined() + "</function>\n" }
        #expect(matches([call("now", [])]))
        #expect(matches([call("add", [p("a", "1"), p("b", "2.5")])]))
        #expect(matches([call("add", [p("a", "-3"), p("b", "0"), p("note", "multi\nline <b>text</b>")])]))
        #expect(matches([call("find", [p("query", "hi there"), p("tags", "[\"x\", \"y\"]"), p("code", "\"ab\"")]),
                         call("now", [])]), "parallel")
        #expect(matches([call("find", [p("query", "")])]), "empty raw string")
        #expect(!matches([]), "required: at least one call")
        #expect(!matches([call("add", [p("a", "1")])]), "required parameter")
        #expect(!matches([call("add", [p("b", "2"), p("a", "1")])]), "schema order")
        #expect(!matches([call("add", [p("a", "1.5"), p("b", "2")])]), "integer")
        #expect(!matches([call("find", [p("query", "x"), p("code", "abc")])]), "limited strings are JSON")
        #expect(!matches([call("find", [p("query", "x"), p("code", "\"abc\"")])]), "maxLength")
        #expect(!matches([call("find", [p("query", "x\n</parameter>")])]), "terminator inside a raw string")
        #expect(!matches([call("nope", [])]), "unknown function")
        #expect(!matches([call("find", [p("query", "x"), p("extra", "1")])]), "unknown parameter")
    }

    @Test func reasoningComesFirst() throws {
        let close = 302
        let g = try #require(try ChatGrammar.grammar(format: .jsonObject, tools: nil, choice: .auto, parallel: true,
                                                     output: .tagged(reasoning: nil, tools: nil), reasoningClose: close))
        let st = GrammarStacks(grammar: g)
        func run(_ parts: [Any]) -> Bool {
            var s = st.initial()
            for p in parts {
                if let id = p as? Int { s = st.step(s, special: id) } else {
                    for b in (p as! String).utf8 { s = st.step(s, b) }
                }
                if s.isEmpty { return false }
            }
            return GrammarStacks.isComplete(s)
        }
        #expect(run(["Let me think: {not json} 🐔", close, "\n\n{\"a\": 1}"]))
        #expect(run([close, "{}"]))
        #expect(!run(["{}"]), "reasoning must be closed first")
        #expect(!run(["x", close, "\n\nhello"]))
        #expect(try ChatGrammar.grammar(format: nil, tools: nil, choice: .auto, parallel: true, output: .tagged(reasoning: nil, tools: nil),
                                        reasoningClose: close) == nil)
    }

    // MARK: server

    /// A template that takes tools and can end its prompt in <think>.
    static let source = ChatServerTests.toolSource + "{%- if think %}<think>{% endif -%}"

    struct Setup {
        let running: Server.Running
        let tok: Server.ByteTokenizer
        let markers: ReasoningMarkers
        let format: ToolCallFormat
    }

    static func setup(_ m: ReferenceHarnessTests.Model) throws -> Setup {
        let model = try SchedulerTests.model(m)
        // Specials on control bytes (the fixture vocabularies have 256 ids).
        let ids = (2..<32).filter { !model.arch.eosTokenIDs.contains($0) }.prefix(4).map { $0 }
        var specials = ["<tool_call>": ids[0], "</tool_call>": ids[1], "<think>": ids[2], "</think>": ids[3]]
        for (k, e) in model.arch.eosTokenIDs.enumerated() { specials["<eos\(k)>"] = e }
        let tok = Server.ByteTokenizer(specials: specials)
        let running = try Server.Running(model, context: 256, chunk: 32, sessions: 3, tokenizer: tok,
                                         chatTemplate: try ChatTemplate(source: source))
        return Setup(running: running, tok: tok, markers: ReasoningMarkers(open: ids[2], close: ids[3]),
                     format: ToolCallFormat(open: ids[0], close: ids[1]))
    }

    static let schema = """
        {"type": "object", "properties": {"name": {"type": "string", "maxLength": 6}, "n": {"type": "integer"},
         "ok": {"type": "boolean"}}, "required": ["name", "ok"]}
        """

    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func responseFormat(_ m: ReferenceHarnessTests.Model) async throws {
        let s = try Self.setup(m)
        defer { s.running.stop() }
        let user: [String: Any] = ["role": "user", "content": "json?"]
        let schema = try JSONSerialization.jsonObject(with: Data(Self.schema.utf8))
        let ordered = try JinjaObject.parse(Data(Self.schema.utf8))
        var stopped = 0
        let answer: [String: Any] = ["type": "json_schema",
                                     "json_schema": ["name": "a", "schema": ["enum": ["yes", "no", 3]]]]
        for (format, think, sampled) in [(answer, false, false), (answer, false, true),(["type": "json_object"] as [String: Any], false, false),
                                         (["type": "json_schema", "json_schema": ["name": "x", "schema": schema]], false, false),
                                         (["type": "json_schema", "json_schema": ["name": "x", "schema": schema]], true, true),
                                         (["type": "json_object"], true, false)] {
            for stream in [false, true] {
                var body: [String: Any] = ["messages": [user], "response_format": format, "max_tokens": 220,
                                           "stream": stream, "chat_template_kwargs": ["think": think]]
                body["temperature"] = sampled ? 0.9 : 0
                if sampled { body["seed"] = 5 }
                let (status, data) = try await Server.post(s.running.base, body, path: "/v1/chat/completions")
                #expect(status == 200, "\(String(decoding: data, as: UTF8.self))")
                var content = "", finish = ""
                if stream {
                    let events = ChatServerTests.events(data)
                    content = events.compactMap { (Server.choice($0)["delta"] as? [String: Any])?["content"] as? String }.joined()
                    finish = events.compactMap { Server.choice($0)["finish_reason"] as? String }.last ?? ""
                } else {
                    let c = Server.choice(Server.object(data))
                    content = (c["message"] as? [String: Any])?["content"] as? String ?? ""
                    finish = c["finish_reason"] as? String ?? ""
                }
                let isSchema = format["type"] as? String == "json_schema"
                let isAnswer = ((format["json_schema"] as? [String: Any])?["name"] as? String) == "a"
                let g = isAnswer ? try JSONGrammar.schema(try JinjaObject.parse(Data(#"{"enum": ["yes", "no", 3]}"#.utf8)))
                    : isSchema ? try JSONGrammar.schema(ordered) : try JSONGrammar.object()
                let trimmed = content.trimmingCharacters(in: .whitespacesAndNewlines)
                if finish == "stop" {
                    stopped += 1
                    #expect(GrammarTests.matches(g, trimmed), "\(m.name): \(content.debugDescription)")
                    if isSchema && !isAnswer, let v = try? JinjaObject.parse(Data(trimmed.utf8)) {
                        #expect(GrammarTests.valid(v, ordered, root: ordered))
                    }
                } else {
                    #expect(finish == "length")
                    // A prefix of a document.
                    let st = GrammarStacks(grammar: g)
                    var state = st.initial()
                    for b in trimmed.utf8 { state = st.step(state, b) }
                    #expect(!state.isEmpty || think, "\(m.name): \(content.debugDescription)")
                }
            }
        }
        #expect(stopped >= 4, "\(m.name): documents finished (the enum ones at least)")
        #expect(s.running.server.backend.counts == (0, 0))
    }

    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func forcedToolCalls(_ m: ReferenceHarnessTests.Model) async throws {
        let s = try Self.setup(m)
        defer { s.running.stop() }
        let toolJSON = try JSONSerialization.jsonObject(with: Data("""
            [{"type": "function", "function": {"name": "now"}},
             {"type": "function", "function": {"name": "add", "parameters": {"type": "object",
               "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]}}}]
            """.utf8))
        let user: [String: Any] = ["role": "user", "content": "1+2?"]
        var called = 0
        for (choice, parallel) in [("required" as Any, true), ("required", false),
                                   (["type": "function", "function": ["name": "add"]], true)] {
            // Greedy, plus seeded samples: a random model may never close
            // an integer argument greedily (digits until the budget).
            for (stream, seed) in [(false, nil), (true, nil), (false, 1), (false, 2)] as [(Bool, Int?)] {
                var body: [String: Any] = ["messages": [user], "tools": toolJSON, "tool_choice": choice,
                                           "parallel_tool_calls": parallel, "max_tokens": 200,
                                           "temperature": seed == nil ? 0 : 1, "stream": stream]
                if let seed { body["seed"] = seed }
                let (status, data) = try await Server.post(s.running.base, body, path: "/v1/chat/completions")
                #expect(status == 200, "\(String(decoding: data, as: UTF8.self))")
                var calls: [[String: Any]] = [], finish = ""
                if stream {
                    let events = ChatServerTests.events(data)
                    for e in events {
                        calls += ((Server.choice(e)["delta"] as? [String: Any])?["tool_calls"] as? [[String: Any]]) ?? []
                    }
                    finish = events.compactMap { Server.choice($0)["finish_reason"] as? String }.last ?? ""
                } else {
                    let c = Server.choice(Server.object(data))
                    calls = ((c["message"] as? [String: Any])?["tool_calls"] as? [[String: Any]]) ?? []
                    finish = c["finish_reason"] as? String ?? ""
                }
                guard finish == "tool_calls" else {
                    #expect(finish == "length", "\(m.name): \(String(decoding: data, as: UTF8.self))")
                    continue
                }
                called += 1
                #expect(!calls.isEmpty)
                if !parallel || choice is [String: Any] { #expect(calls.count == 1) }
                for c in calls {
                    let fn = c["function"] as? [String: Any] ?? [:]
                    let name = fn["name"] as? String ?? ""
                    if choice is [String: Any] { #expect(name == "add") } else { #expect(["now", "add"].contains(name)) }
                    let args = (fn["arguments"] as? String).flatMap { try? JSONSerialization.jsonObject(with: Data($0.utf8)) }
                    let o = try #require(args as? [String: Any], "\(fn)")
                    // Integers past Int64 come back from JSONSerialization as whole doubles.
                    func integral(_ v: Any?) -> Bool {
                        if v is Int { return true }
                        if let d = v as? Double { return d == d.rounded() }
                        return false
                    }
                    if name == "add" { #expect(integral(o["a"]) && integral(o["b"]) && o.count == 2, "\(o)") } else { #expect(o.isEmpty) }
                }
            }
        }
        #expect(called >= 1, "\(m.name): calls finished")
    }

    @Test func refusals() async throws {
        let s = try Self.setup(ReferenceHarnessTests.endToEndModels[0])
        defer { s.running.stop() }
        let user: [String: Any] = ["role": "user", "content": "hi"]
        let f: [String: Any] = ["type": "function", "function": ["name": "f"]]
        func refused(_ body: [String: Any], _ fragment: String) async throws {
            let (status, data) = try await Server.post(s.running.base, body, path: "/v1/chat/completions")
            #expect(status == 400, "\(body)")
            let message = (Server.object(data)["error"] as? [String: Any])?["message"] as? String ?? ""
            #expect(message.contains(fragment), "\(body): \(message)")
        }
        try await refused(["messages": [user], "response_format": ["type": "xml"]], "response_format type")
        try await refused(["messages": [user], "response_format": "json"], "response_format must be")
        try await refused(["messages": [user], "response_format": ["type": "json_schema"]], "json_schema.schema")
        try await refused(["messages": [user], "response_format": ["type": "json_schema",
                                                                   "json_schema": ["schema": ["type": "string", "pattern": "a"]]]],
                          "pattern")
        try await refused(["messages": [user], "tool_choice": "required"], "needs tools")
        try await refused(["messages": [user], "tools": [f], "tool_choice": "sometimes"], "tool_choice must be")
        try await refused(["messages": [user], "tools": [f], "tool_choice": ["type": "function", "function": ["name": "g"]]],
                          "not in tools")
        try await refused(["messages": [user], "tools": [f], "parallel_tool_calls": 1], "parallel_tool_calls")
        try await refused(["messages": [user], "tools": [["type": "function", "function": ["name": "f", "parameters": ["type": "array"]]]],
                           "tool_choice": "required"], "not an object")
    }
}
