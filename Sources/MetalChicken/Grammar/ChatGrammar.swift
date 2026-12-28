import Foundation

extension GrammarBuilder {
    /// Any UTF-8 character of more than one byte (valid sequences only).
    static let utf8Multibyte: GrammarExpr = {
        let cont = GrammarExpr.bytes(ByteSet(0x80...0xBF))
        return .alt([
            .seq([.bytes(ByteSet(0xC2...0xDF)), cont]),
            .seq([.bytes(ByteSet(0xE0...0xE0)), .bytes(ByteSet(0xA0...0xBF)), cont]),
            .seq([.bytes(ByteSet(0xE1...0xEC, 0xEE...0xEF)), cont, cont]),
            .seq([.bytes(ByteSet(0xED...0xED)), .bytes(ByteSet(0x80...0x9F)), cont]),
            .seq([.bytes(ByteSet(0xF0...0xF0)), .bytes(ByteSet(0x90...0xBF)), cont, cont]),
            .seq([.bytes(ByteSet(0xF1...0xF3)), cont, cont, cont]),
            .seq([.bytes(ByteSet(0xF4...0xF4)), .bytes(ByteSet(0x80...0x8F)), cont, cont]),
        ])
    }()

    /// Any text (UTF-8, no NUL), then `terminator` (ASCII) at its first
    /// occurrence: the text cannot contain it. A KMP automaton, one rule
    /// per matched prefix of the terminator (tail references: the parse
    /// stacks do not grow with the text).
    func textUntil(_ terminator: String) -> GrammarExpr {
        let p = Array(terminator.utf8)
        precondition(!p.isEmpty && p.allSatisfy { $0 < 0x80 && $0 != 0 }, "terminator must be non-empty ASCII")
        // KMP failure function.
        var fail = [Int](repeating: 0, count: p.count)
        var k = 0
        for i in 1..<max(1, p.count) where p.count > 1 {
            while k > 0 && p[i] != p[k] { k = fail[k - 1] }
            if p[i] == p[k] { k += 1 }
            fail[i] = k
        }
        func delta(_ state: Int, _ c: UInt8) -> Int {
            var s = state
            while s > 0 && p[s] != c { s = fail[s - 1] }
            return p[s] == c ? s + 1 : 0
        }
        let states = (0..<p.count).map { _ in rule() }
        for s in 0..<p.count {
            var byTarget: [Int: ByteSet] = [:]
            for c in UInt8(1)...UInt8(0x7F) { byTarget[delta(s, c), default: ByteSet()].insert(c) }
            var alts: [GrammarExpr] = []
            for (t, set) in byTarget.sorted(by: { $0.key < $1.key }) {
                alts.append(t == p.count ? .bytes(set) : .seq([.bytes(set), .ref(states[t])]))
            }
            alts.append(.seq([Self.utf8Multibyte, .ref(states[0])]))
            define(states[s], .alt(alts))
        }
        return .ref(states[0])
    }
}

/// Grammars for chat responses: `response_format` JSON and forced tool
/// calls (Qwen4's format, `ToolCallFormat`, after the reasoning if the
/// prompt starts it; or harmony messages after an optional analysis one).
public enum ChatGrammar {
    public enum Choice: Equatable, Sendable {
        /// The model may answer or call tools (no constraint on calls).
        case auto
        /// At least one call (one if not parallel).
        case required
        /// One call of this function.
        case function(String)
    }

    public enum ResponseFormat {
        case jsonObject
        /// A JSON schema (ordered: `JSONObject.parse`).
        case jsonSchema(Any)
    }

    /// The grammar of a chat response, or nil for none: calls when
    /// `choice` forces them, else the response format's JSON (or, with
    /// tools and `.auto`, that JSON or calls). `reasoning`: the response
    /// starts inside reasoning, ended by this special token (free text,
    /// then whitespace). `reasoningOpen`: the response may start with a
    /// reasoning block (open token, free text, close token, whitespace),
    /// as Qwen3 writes when thinking is on (`reasoningClose` nil then).
    public static func grammar(format: ResponseFormat?, tools: [Any]?, choice: Choice, parallel: Bool,
                               output: ChatOutputFormat, reasoningClose: Int?,
                               reasoningOpen: ReasoningMarkers? = nil) throws -> Grammar? {
        if case .harmony(let h) = output {
            return try harmony(h, format: format, tools: tools, choice: choice)
        }
        if case .recipients(let f) = output {
            return try recipients(f, format: format, tools: tools, choice: choice, parallel: parallel)
        }
        guard case .tagged(_, let toolFormat) = output else { return nil }
        let b = GrammarBuilder()
        var body: GrammarExpr
        func calls() throws -> GrammarExpr {
            guard let toolFormat, let tools, !tools.isEmpty else { throw GrammarError.invalid("tool calls need tools") }
            var alts: [GrammarExpr] = []
            for t in tools {
                guard let fn = (t as? JSONObject)?["function"] as? JSONObject, let name = fn["name"] as? String else {
                    throw GrammarError.invalid("a tool needs a function with a name")
                }
                if case .function(let only) = choice, only != name { continue }
                alts.append(try call(b, name: name, parameters: fn["parameters"], format: toolFormat))
            }
            if case .function(let only) = choice {
                guard let one = alts.first else { throw GrammarError.invalid("tool_choice names \(only), which is not in tools") }
                return one
            }
            guard parallel && choice == .required else { return .alt(alts) }
            // Hermes templates write "\n" between calls.
            if toolFormat.style == .hermes { return .seq([.alt(alts), .star(.seq([.text("\n"), .alt(alts)]))]) }
            return .plus(.alt(alts))
        }
        func json() throws -> GrammarExpr? {
            switch format {
            case nil: return nil
            case .jsonObject: return .ref(JSONGrammar.Compiler(root: true, builder: b).anyObject())
            case .jsonSchema(let s): return try JSONGrammar.Compiler(root: s, builder: b).compile(s)
            }
        }
        switch choice {
        case .required, .function: body = try calls()
        case .auto:
            guard let j = try json() else { return nil }
            body = j
            if let tools, !tools.isEmpty, toolFormat != nil {
                let one = try calls()
                let many: GrammarExpr = toolFormat?.style == .hermes ? .seq([one, .star(.seq([.text("\n"), one]))]) : .plus(one)
                body = .alt([j, parallel ? many : one])
            }
        }
        let any = GrammarExpr.alt([.bytes(ByteSet(0x01...0x7F)), GrammarBuilder.utf8Multibyte])
        let ws = GrammarExpr.rep(.bytes(ByteSet(bytes: Array(" \t\n\r".utf8))), min: 0, max: JSONGrammar.maxWhitespace)
        if let close = reasoningClose {
            body = .seq([.star(any), .special(close), ws, body])
        } else if let m = reasoningOpen {
            body = .seq([.opt(.seq([.special(m.open), .star(any), .special(m.close), ws])), body])
        }
        return try b.build(root: b.rule(body))
    }

    /// Harmony: an optional analysis message (free text), then a final
    /// message holding the JSON, or one call (commentary to=functions.NAME,
    /// <|constrain|>json, its arguments as JSON). A response holds one call
    /// (<|call|> ends it), so `required` means one.
    static func harmony(_ h: HarmonyFormat, format: ResponseFormat?, tools: [Any]?, choice: Choice) throws -> Grammar? {
        let b = GrammarBuilder()
        func calls() throws -> GrammarExpr {
            guard let tools, !tools.isEmpty else { throw GrammarError.invalid("tool calls need tools") }
            var alts: [GrammarExpr] = []
            for t in tools {
                guard let fn = (t as? JSONObject)?["function"] as? JSONObject, let name = fn["name"] as? String else {
                    throw GrammarError.invalid("a tool needs a function with a name")
                }
                if case .function(let only) = choice, only != name { continue }
                let args: GrammarExpr
                if let p = fn["parameters"], !(p is NSNull) {
                    guard let schema = p as? JSONObject else { throw GrammarError.invalid("parameters of \(name) must be a schema object") }
                    if let t = schema["type"], (t as? String) != "object" {
                        throw GrammarError.unsupported("parameters of \(name) that are not an object")
                    }
                    args = try JSONGrammar.Compiler(root: schema, builder: b).compile(schema)
                } else {
                    args = .ref(JSONGrammar.Compiler(root: true, builder: b).anyObject())
                }
                alts.append(.seq([.special(h.channel), .text("commentary to=functions.\(name) "),
                                  h.constrain.map { .special($0) } ?? .empty, .text("json"), .special(h.message), args]))
            }
            if case .function(let only) = choice, alts.isEmpty {
                throw GrammarError.invalid("tool_choice names \(only), which is not in tools")
            }
            return .alt(alts)
        }
        func final(_ j: GrammarExpr) -> GrammarExpr { .seq([.special(h.channel), .text("final"), .special(h.message), j]) }
        var answer: GrammarExpr
        switch choice {
        case .required, .function: answer = try calls()
        case .auto:
            switch format {
            case nil: return nil
            case .jsonObject: answer = final(.ref(JSONGrammar.Compiler(root: true, builder: b).anyObject()))
            case .jsonSchema(let s): answer = final(try JSONGrammar.Compiler(root: s, builder: b).compile(s))
            }
            if let tools, !tools.isEmpty { answer = .alt([answer, try calls()]) }
        }
        let any = GrammarExpr.alt([.bytes(ByteSet(0x01...0x7F)), GrammarBuilder.utf8Multibyte])
        let analysis = GrammarExpr.seq([.special(h.channel), .text("analysis"), .special(h.message), .star(any),
                                        .special(h.end), .special(h.start), .text("assistant")])
        return try b.build(root: b.rule(.seq([.opt(analysis), answer])))
    }

    /// Muse Glimmer's messages: any number of reasoning messages (to=self,
    /// free text, <|eom|>), then the answer to=user holding the JSON, or a
    /// call (to=NAME, one atem block); with parallel required calls, more
    /// call messages after <|eom|>. <|eot|> (a stop token) ends the turn.
    static func recipients(_ f: RecipientFormat, format: ResponseFormat?, tools: [Any]?, choice: Choice,
                           parallel: Bool) throws -> Grammar? {
        let b = GrammarBuilder()
        let next = GrammarExpr.seq([.special(f.eom), .special(f.start), .text("assistant")])
        func calls() throws -> GrammarExpr {
            guard let tools, !tools.isEmpty else { throw GrammarError.invalid("tool calls need tools") }
            var alts: [GrammarExpr] = []
            for t in tools {
                guard let fn = (t as? JSONObject)?["function"] as? JSONObject, let name = fn["name"] as? String else {
                    throw GrammarError.invalid("a tool needs a function with a name")
                }
                if case .function(let only) = choice, only != name { continue }
                let members = try parameters(b, name: name, parameters: fn["parameters"],
                                             open: { "<atem:parameter name=\"\(RecipientFormat.escapeAttribute($0))\">" },
                                             terminator: "</atem:parameter>", trailing: "\n")
                let header = name.replacingOccurrences(of: "<|", with: "< |").replacingOccurrences(of: "\r", with: " ")
                    .replacingOccurrences(of: "\n", with: " ")
                alts.append(.seq([.text(" to=\(header)"), .special(f.message),
                                  .text("<atem:function_calls>\n<atem:invoke name=\"\(RecipientFormat.escapeAttribute(name))\">\n")]
                                 + members + [.text("</atem:invoke>\n</atem:function_calls>")]))
            }
            if case .function(let only) = choice {
                guard let one = alts.first else { throw GrammarError.invalid("tool_choice names \(only), which is not in tools") }
                return one
            }
            return .alt(alts)
        }
        func many(_ one: GrammarExpr) -> GrammarExpr { parallel ? .seq([one, .star(.seq([next, one]))]) : one }
        func user(_ j: GrammarExpr) -> GrammarExpr { .seq([.text(" to=user"), .special(f.message), j]) }
        var answer: GrammarExpr
        switch choice {
        case .function: answer = try calls()
        case .required: answer = many(try calls())
        case .auto:
            switch format {
            case nil: return nil
            case .jsonObject: answer = user(.ref(JSONGrammar.Compiler(root: true, builder: b).anyObject()))
            case .jsonSchema(let s): answer = user(try JSONGrammar.Compiler(root: s, builder: b).compile(s))
            }
            if let tools, !tools.isEmpty { answer = .alt([answer, many(try calls())]) }
        }
        let any = GrammarExpr.alt([.bytes(ByteSet(0x01...0x7F)), GrammarBuilder.utf8Multibyte])
        let reasoning = GrammarExpr.seq([.text(" to=self"), .special(f.message), .star(any), next])
        return try b.build(root: b.rule(.seq([.star(reasoning), answer])))
    }

    /// A call's parameters in schema order (required ones always): `open`
    /// of the key, then a plain string as raw text up to `terminator` (it
    /// cannot contain it) or any other value as JSON, then `terminator` and
    /// `trailing`.
    static func parameters(_ b: GrammarBuilder, name: String, parameters: Any?, open: (String) -> String,
                           terminator: String, trailing: String) throws -> [GrammarExpr] {
        var members: [GrammarExpr] = []
        guard let p = parameters, !(p is NSNull) else { return members }
        guard let schema = p as? JSONObject else { throw GrammarError.invalid("parameters of \(name) must be a schema object") }
        let c = JSONGrammar.Compiler(root: schema, builder: b)
        if let t = schema["type"], (t as? String) != "object" {
            throw GrammarError.unsupported("parameters of \(name) that are not an object")
        }
        let props = schema["properties"] as? JSONObject ?? JSONObject([])
        let required = Set((schema["required"] as? [Any] ?? []).compactMap { $0 as? String })
        for name in required where props[name] == nil {
            throw GrammarError.invalid("required names a property that is not defined")
        }
        for (key, s) in props.pairs {
            let value: GrammarExpr = isPlainString(s)
                ? .seq([b.textUntil(terminator), .text(trailing)])
                : .seq([try c.compile(s), .text(terminator + trailing)])
            let m = GrammarExpr.seq([.text(open(key)), value])
            members.append(required.contains(key) ? m : .opt(m))
        }
        return members
    }

    /// One call: open, "\n<function=NAME>\n", its parameters in schema
    /// order ("<parameter=K>\nVALUE\n</parameter>\n", required ones
    /// always), "</function>\n", close. Plain strings are raw text (as the
    /// template writes them; they cannot contain "\n</parameter>"); other
    /// values, and strings with limits, are JSON.
    static func call(_ b: GrammarBuilder, name: String, parameters: Any?, format: ToolCallFormat) throws -> GrammarExpr {
        if format.style == .hermes { return try hermesCall(b, name: name, parameters: parameters, format: format) }
        let members = try Self.parameters(b, name: name, parameters: parameters, open: { "<parameter=\($0)>\n" },
                                          terminator: "\n</parameter>", trailing: "\n")
        return .seq([.special(format.open), .text("\n<function=\(name)>\n")] + members
                    + [.text("</function>\n"), .special(format.close)])
    }

    /// One Hermes call: open, "\n{"name": "NAME", "arguments": ", the
    /// arguments as JSON (the parameters schema, an object; any object
    /// without one), "}\n", close: as Qwen2.5 / Qwen3 templates write it.
    static func hermesCall(_ b: GrammarBuilder, name: String, parameters: Any?, format: ToolCallFormat) throws -> GrammarExpr {
        let args: GrammarExpr
        if let p = parameters, !(p is NSNull) {
            guard let schema = p as? JSONObject else { throw GrammarError.invalid("parameters of \(name) must be a schema object") }
            if let t = schema["type"], (t as? String) != "object" {
                throw GrammarError.unsupported("parameters of \(name) that are not an object")
            }
            args = try JSONGrammar.Compiler(root: schema, builder: b).compile(schema)
        } else {
            args = .ref(JSONGrammar.Compiler(root: true, builder: b).anyObject())
        }
        return .seq([.special(format.open), .text("\n{\"name\": \(JSONText.quoted(name, ascii: false)), \"arguments\": "), args,
                     .text("}\n"), .special(format.close)])
    }

    /// A string schema with nothing to enforce but the type.
    static func isPlainString(_ s: Any) -> Bool {
        guard let o = s as? JSONObject, o["type"] as? String == "string" else { return false }
        let annotations: Set<String> = ["type", "description", "title", "format", "default", "examples", "$comment"]
        return o.pairs.allSatisfy { annotations.contains($0.0) }
    }
}
