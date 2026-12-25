import Foundation

/// Grammars for JSON text (RFC 8259) and for the JSON values a schema
/// allows. Choices where JSON allows many: no whitespace before or after
/// the value (as llama.cpp's schema grammars: a complete document allows
/// only a stop token next), whitespace runs between tokens of at most
/// `maxWhitespace` bytes (so a model cannot loop on whitespace), strings are valid UTF-8 (escapes for
/// control characters; \u escapes pair surrogates), object properties come
/// in the schema's order (optional ones may be left out), and an object
/// schema with `properties` allows no other keys.
///
/// Schemas: `type` (one or a list), `enum`, `const`, `properties` /
/// `required` / `additionalProperties` (false or absent; an object schema
/// without properties takes any keys), `items`, `minItems` / `maxItems`,
/// `minLength` / `maxLength`, `anyOf`, `allOf` with one schema, `$ref` to
/// `#`, `#/$defs/...` or `#/definitions/...` (recursion allowed), `true`.
/// Annotations (`format` included, as JSON Schema 2020-12) are ignored;
/// validation keywords it cannot enforce (`pattern`, `minimum`, `oneOf`,
/// ...) are refused rather than ignored.
public struct JSONGrammar {
    public static let maxWhitespace = 32

    /// A JSON object (response_format json_object).
    public static func object() throws -> Grammar {
        let c = Compiler(root: true)
        return try c.b.build(root: c.anyObject())
    }

    /// Any JSON value.
    public static func value() throws -> Grammar {
        let c = Compiler(root: true)
        return try c.b.build(root: c.anyValue())
    }

    /// The JSON values `schema` allows (an ordered JSON value:
    /// `JinjaObject.parse`).
    public static func schema(_ schema: Any) throws -> Grammar {
        let c = Compiler(root: schema)
        let r = c.b.rule(try c.compile(schema))
        return try c.b.build(root: r)
    }

    /// The expression for values of `schema` in a grammar being built
    /// (for grammars that embed JSON, e.g. tool-call arguments).
    final class Compiler {
        let b: GrammarBuilder
        let rootSchema: Any
        lazy var ws: Int = b.rule(.rep(.bytes(ByteSet(bytes: Array(" \t\n\r".utf8))), min: 0, max: JSONGrammar.maxWhitespace))
        private var any: Int?, anyObj: Int?, str: Int?, chr: Int?, num: Int?, int: Int?
        private var refs: [String: Int] = [:]

        init(root: Any, builder: GrammarBuilder = GrammarBuilder()) {
            b = builder
            rootSchema = root
        }

        // MARK: basic values

        func character() -> Int {
            if let chr { return chr }
            let cont = ByteSet(0x80...0xBF)
            let hex = ByteSet(UInt8(ascii: "0")...UInt8(ascii: "9"), UInt8(ascii: "a")...UInt8(ascii: "f"),
                              UInt8(ascii: "A")...UInt8(ascii: "F"))
            func cls(_ s: String) -> ByteSet { ByteSet(bytes: Array(s.utf8)) }
            let plain = GrammarExpr.alt([
                .bytes(ByteSet(0x20...0x21, 0x23...0x5B, 0x5D...0x7F)),
                .seq([.bytes(ByteSet(0xC2...0xDF)), .bytes(cont)]),
                .seq([.bytes(ByteSet(0xE0...0xE0)), .bytes(ByteSet(0xA0...0xBF)), .bytes(cont)]),
                .seq([.bytes(ByteSet(0xE1...0xEC, 0xEE...0xEF)), .bytes(cont), .bytes(cont)]),
                .seq([.bytes(ByteSet(0xED...0xED)), .bytes(ByteSet(0x80...0x9F)), .bytes(cont)]),
                .seq([.bytes(ByteSet(0xF0...0xF0)), .bytes(ByteSet(0x90...0xBF)), .bytes(cont), .bytes(cont)]),
                .seq([.bytes(ByteSet(0xF1...0xF3)), .bytes(cont), .bytes(cont), .bytes(cont)]),
                .seq([.bytes(ByteSet(0xF4...0xF4)), .bytes(ByteSet(0x80...0x8F)), .bytes(cont), .bytes(cont)]),
            ])
            let h = GrammarExpr.bytes(hex)
            let escape = GrammarExpr.seq([.text("\\"), .alt([
                .bytes(cls("\"\\/bfnrt")),
                // \u: not a surrogate, or a high surrogate then a low one.
                .seq([.text("u"), .alt([
                    .seq([.bytes(cls("0123456789ABCabc")), h, h, h]),
                    .seq([.bytes(cls("Dd")), .bytes(cls("01234567")), h, h]),
                    .seq([.bytes(cls("EFef")), h, h, h]),
                    .seq([.bytes(cls("Dd")), .bytes(cls("89ABab")), h, h,
                          .text("\\u"), .bytes(cls("Dd")), .bytes(cls("CDEFcdef")), h, h]),
                ])]),
            ])])
            chr = b.rule(.alt([plain, escape]))
            return chr!
        }

        func string(minLength: Int = 0, maxLength: Int? = nil) -> Int {
            if minLength == 0 && maxLength == nil, let str { return str }
            let r = b.rule(.seq([.text("\""), .rep(.ref(character()), min: minLength, max: maxLength), .text("\"")]))
            if minLength == 0 && maxLength == nil { str = r }
            return r
        }

        func integer() -> Int {
            if let int { return int }
            let digit = GrammarExpr.bytes(ByteSet(UInt8(ascii: "0")...UInt8(ascii: "9")))
            int = b.rule(.seq([.opt(.text("-")), .alt([.text("0"),
                                                         .seq([.bytes(ByteSet(UInt8(ascii: "1")...UInt8(ascii: "9"))),
                                                               .star(digit)])])]))
            return int!
        }

        func number() -> Int {
            if let num { return num }
            let digit = GrammarExpr.bytes(ByteSet(UInt8(ascii: "0")...UInt8(ascii: "9")))
            num = b.rule(.seq([.ref(integer()), .opt(.seq([.text("."), .plus(digit)])),
                               .opt(.seq([.bytes(ByteSet(bytes: Array("eE".utf8))), .opt(.bytes(ByteSet(bytes: Array("+-".utf8)))),
                                          .plus(digit)]))]))
            return num!
        }

        /// "[" ws (item (ws "," ws item){min-1, max-1} ws)? "]".
        func array(_ item: GrammarExpr, minItems: Int = 0, maxItems: Int? = nil) -> GrammarExpr {
            let w = GrammarExpr.ref(ws)
            if maxItems == 0 { return .seq([.text("["), w, .text("]")]) }
            let more = GrammarExpr.seq([w, .text(","), w, item])
            let inner = GrammarExpr.seq([item, .rep(more, min: max(0, minItems - 1), max: maxItems.map { $0 - 1 }), w])
            return .seq([.text("["), w, minItems == 0 ? .opt(inner) : inner, .text("]")])
        }

        func anyValue() -> Int {
            if let any { return any }
            let r = b.rule()
            any = r
            b.define(r, .alt([.ref(anyObject()), array(.ref(r)), .ref(string()), .ref(number()),
                              .text("true"), .text("false"), .text("null")]))
            return r
        }

        func anyObject() -> Int {
            if let anyObj { return anyObj }
            let w = GrammarExpr.ref(ws)
            let member = GrammarExpr.seq([.ref(string()), w, .text(":"), w, .ref(anyValue())])
            anyObj = b.rule(.seq([.text("{"), w, .opt(.seq([member, .star(.seq([w, .text(","), w, member])), w])),
                                  .text("}")]))
            return anyObj!
        }

        // MARK: schemas

        static let refused = ["pattern", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
                              "uniqueItems", "contains", "minContains", "maxContains", "minProperties", "maxProperties",
                              "patternProperties", "propertyNames", "dependentRequired", "dependentSchemas",
                              "dependencies", "if", "then", "else", "not", "oneOf", "prefixItems",
                              "unevaluatedProperties", "unevaluatedItems", "contentEncoding", "contentMediaType"]

        func compile(_ schema: Any) throws -> GrammarExpr {
            if let flag = schema as? Bool {
                guard flag else { throw GrammarError.unsupported("the schema false (no value matches)") }
                return .ref(anyValue())
            }
            guard let s = schema as? JinjaObject else { throw GrammarError.invalid("a schema must be an object or a boolean") }
            for k in Self.refused where s[k] != nil { throw GrammarError.unsupported("JSON schema keyword \(k)") }
            if let ref = s["$ref"] {
                guard let path = ref as? String else { throw GrammarError.invalid("$ref must be a string") }
                guard s.pairs.allSatisfy({ ["$ref", "$defs", "definitions", "$schema", "$id", "title", "description", "$comment", "default", "examples"].contains($0.0) })
                else { throw GrammarError.unsupported("$ref with other keywords") }
                return .ref(try reference(path))
            }
            if let c = s["const"] { return .text(try Self.literal(c)) }
            if let e = s["enum"] {
                guard let values = e as? [Any], !values.isEmpty else { throw GrammarError.invalid("enum must be a non-empty array") }
                return .alt(try values.map { .text(try Self.literal($0)) })
            }
            if let all = s["allOf"] {
                guard let xs = all as? [Any], xs.count == 1 else { throw GrammarError.unsupported("allOf with other than one schema") }
                return try compile(xs[0])
            }
            if let anyOf = s["anyOf"] {
                guard let xs = anyOf as? [Any], !xs.isEmpty else { throw GrammarError.invalid("anyOf must be a non-empty array") }
                return .alt(try xs.map(compile))
            }
            var types: [String]
            switch s["type"] {
            case nil:
                if s["properties"] != nil || s["required"] != nil { types = ["object"] }
                else if s["items"] != nil { types = ["array"] }
                else { return .ref(anyValue()) }
            case let t as String: types = [t]
            case let ts as [Any]:
                types = try ts.map { guard let t = $0 as? String else { throw GrammarError.invalid("type must be strings") }; return t }
            default: throw GrammarError.invalid("type must be a string or an array of strings")
            }
            return .alt(try types.map { try typed($0, s) })
        }

        private func int(_ s: JinjaObject, _ key: String) throws -> Int? {
            guard let v = s[key] else { return nil }
            guard let n = v as? Int, n >= 0 else { throw GrammarError.invalid("\(key) must be a non-negative integer") }
            return n
        }

        private func typed(_ type: String, _ s: JinjaObject) throws -> GrammarExpr {
            switch type {
            case "string":
                let lo = try int(s, "minLength") ?? 0, hi = try int(s, "maxLength")
                if let hi, hi < lo { throw GrammarError.invalid("maxLength below minLength") }
                return .ref(string(minLength: lo, maxLength: hi))
            case "integer": return .ref(integer())
            case "number": return .ref(number())
            case "boolean": return .alt([.text("true"), .text("false")])
            case "null": return .text("null")
            case "array":
                let item = try s["items"].map(compile) ?? .ref(anyValue())
                let lo = try int(s, "minItems") ?? 0, hi = try int(s, "maxItems")
                if let hi, hi < lo { throw GrammarError.invalid("maxItems below minItems") }
                return array(item, minItems: lo, maxItems: hi)
            case "object": return try object(s)
            default: throw GrammarError.invalid("unknown type \(type)")
            }
        }

        private func object(_ s: JinjaObject) throws -> GrammarExpr {
            let extra = s["additionalProperties"]
            guard let propsAny = s["properties"] else {
                if s["required"] != nil { throw GrammarError.unsupported("required without properties") }
                if let x = extra, !(x is Bool) { throw GrammarError.unsupported("additionalProperties as a schema") }
                if extra as? Bool == false { return .text("{}").withWhitespace(ws) }
                return .ref(anyObject())
            }
            guard let props = propsAny as? JinjaObject else { throw GrammarError.invalid("properties must be an object") }
            if let x = extra, (x as? Bool) != false {
                throw GrammarError.unsupported("additionalProperties other than false with properties")
            }
            var required = Set<String>()
            if let r = s["required"] {
                guard let names = r as? [Any] else { throw GrammarError.invalid("required must be an array") }
                for n in names {
                    guard let name = n as? String, props[name] != nil else {
                        throw GrammarError.invalid("required names a property that is not defined")
                    }
                    required.insert(name)
                }
            }
            let w = GrammarExpr.ref(ws)
            let members = try props.pairs.map { name, schema in
                (GrammarExpr.seq([.text(try Self.literal(name)), w, .text(":"), w, try compile(schema)]), required.contains(name))
            }
            // body(i, after) = the members from i on; `after`: one was written (a comma comes first).
            var memo: [Int: Int] = [:]
            func body(_ i: Int, _ after: Bool) -> GrammarExpr {
                if i == members.count { return .empty }
                let key = i * 2 + (after ? 1 : 0)
                if let r = memo[key] { return .ref(r) }
                let r = b.rule()
                memo[key] = r
                let (m, req) = members[i]
                let with = GrammarExpr.seq([after ? .seq([w, .text(","), w]) : .empty, m, body(i + 1, true)])
                b.define(r, req ? with : .alt([with, body(i + 1, after)]))
                return .ref(r)
            }
            return .seq([.text("{"), w, body(0, false), w, .text("}")])
        }

        private func reference(_ path: String) throws -> Int {
            if let r = refs[path] { return r }
            var target: Any = rootSchema
            if path != "#" {
                var parts = path.split(separator: "/", omittingEmptySubsequences: false).map(String.init)
                guard parts.first == "#", parts.count == 3, ["$defs", "definitions"].contains(parts[1]) else {
                    throw GrammarError.unsupported("$ref \(path) (only #, #/$defs/NAME and #/definitions/NAME)")
                }
                parts[2] = parts[2].replacingOccurrences(of: "~1", with: "/").replacingOccurrences(of: "~0", with: "~")
                guard let defs = (rootSchema as? JinjaObject)?[parts[1]] as? JinjaObject, let t = defs[parts[2]] else {
                    throw GrammarError.invalid("$ref \(path) not found")
                }
                target = t
            }
            let r = b.rule()
            refs[path] = r
            b.define(r, try compile(target))
            return r
        }

        /// Compact JSON text of a (parsed) value: enum / const / keys.
        static func literal(_ v: Any) throws -> String {
            switch v {
            case is NSNull: return "null"
            case let x as Bool: return x ? "true" : "false"
            case let x as Int: return String(x)
            case let x as Double:
                guard x.isFinite else { throw GrammarError.invalid("non-finite number") }
                return x == x.rounded() && abs(x) < 1e15 ? String(Int(x)) : "\(x)"
            case let x as String: return JRenderer.jsonString(x, ascii: false)
            case let xs as [Any]: return "[" + (try xs.map(literal)).joined(separator: ",") + "]"
            case let o as JinjaObject:
                return "{" + (try o.pairs.map { try literal($0.0) + ":" + literal($0.1) }).joined(separator: ",") + "}"
            default: throw GrammarError.invalid("unsupported JSON value")
            }
        }
    }
}

extension GrammarExpr {
    /// "{" ws "}"-style: the text's first byte, whitespace, the rest.
    func withWhitespace(_ ws: Int) -> GrammarExpr {
        guard case .text(let t) = self, t.count == 2 else { return self }
        return .seq([.text(String(t.prefix(1))), .ref(ws), .text(String(t.suffix(1)))])
    }
}
