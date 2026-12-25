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
/// calls (Qwen4's format, `ToolCallFormat`), after the reasoning if the
/// prompt starts it.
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
        /// A JSON schema (ordered: `JinjaObject.parse`).
        case jsonSchema(Any)
    }

    /// The grammar of a chat response, or nil for none: calls when
    /// `choice` forces them, else the response format's JSON (or, with
    /// tools and `.auto`, that JSON or calls). `reasoning`: the response
    /// starts inside reasoning, ended by this special token (free text,
    /// then whitespace).
    public static func grammar(format: ResponseFormat?, tools: [Any]?, choice: Choice, parallel: Bool,
                               toolFormat: ToolCallFormat?, reasoningClose: Int?) throws -> Grammar? {
        let b = GrammarBuilder()
        var body: GrammarExpr
        func calls() throws -> GrammarExpr {
            guard let toolFormat, let tools, !tools.isEmpty else { throw GrammarError.invalid("tool calls need tools") }
            var alts: [GrammarExpr] = []
            for t in tools {
                guard let fn = (t as? JinjaObject)?["function"] as? JinjaObject, let name = fn["name"] as? String else {
                    throw GrammarError.invalid("a tool needs a function with a name")
                }
                if case .function(let only) = choice, only != name { continue }
                alts.append(try call(b, name: name, parameters: fn["parameters"], format: toolFormat))
            }
            if case .function(let only) = choice {
                guard let one = alts.first else { throw GrammarError.invalid("tool_choice names \(only), which is not in tools") }
                return one
            }
            return parallel && choice == .required ? .plus(.alt(alts)) : .alt(alts)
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
                body = .alt([j, parallel ? .plus(try calls()) : try calls()])
            }
        }
        if let close = reasoningClose {
            let any = GrammarExpr.alt([.bytes(ByteSet(0x01...0x7F)), GrammarBuilder.utf8Multibyte])
            let ws = GrammarExpr.rep(.bytes(ByteSet(bytes: Array(" \t\n\r".utf8))), min: 0, max: JSONGrammar.maxWhitespace)
            body = .seq([.star(any), .special(close), ws, body])
        }
        return try b.build(root: b.rule(body))
    }

    /// One call: open, "\n<function=NAME>\n", its parameters in schema
    /// order ("<parameter=K>\nVALUE\n</parameter>\n", required ones
    /// always), "</function>\n", close. Plain strings are raw text (as the
    /// template writes them; they cannot contain "\n</parameter>"); other
    /// values, and strings with limits, are JSON.
    static func call(_ b: GrammarBuilder, name: String, parameters: Any?, format: ToolCallFormat) throws -> GrammarExpr {
        var members: [GrammarExpr] = []
        if let p = parameters, !(p is NSNull) {
            guard let schema = p as? JinjaObject else { throw GrammarError.invalid("parameters of \(name) must be a schema object") }
            let c = JSONGrammar.Compiler(root: schema, builder: b)
            if let t = schema["type"], (t as? String) != "object" {
                throw GrammarError.unsupported("parameters of \(name) that are not an object")
            }
            let props = schema["properties"] as? JinjaObject ?? JinjaObject([])
            let required = Set((schema["required"] as? [Any] ?? []).compactMap { $0 as? String })
            for name in required where props[name] == nil {
                throw GrammarError.invalid("required names a property that is not defined")
            }
            for (key, s) in props.pairs {
                let value: GrammarExpr
                if isPlainString(s) {
                    value = .seq([b.textUntil("\n</parameter>"), .text("\n")])
                } else {
                    value = .seq([try c.compile(s), .text("\n</parameter>\n")])
                }
                let m = GrammarExpr.seq([.text("<parameter=\(key)>\n"), value])
                members.append(required.contains(key) ? m : .opt(m))
            }
        }
        return .seq([.special(format.open), .text("\n<function=\(name)>\n")] + members
                    + [.text("</function>\n"), .special(format.close)])
    }

    /// A string schema with nothing to enforce but the type.
    static func isPlainString(_ s: Any) -> Bool {
        guard let o = s as? JinjaObject, o["type"] as? String == "string" else { return false }
        let annotations: Set<String> = ["type", "description", "title", "format", "default", "examples", "$comment"]
        return o.pairs.allSatisfy { annotations.contains($0.0) }
    }
}
