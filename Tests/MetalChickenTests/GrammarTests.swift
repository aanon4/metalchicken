import Foundation
import Testing
@testable import MetalChicken

/// The grammar engine on the CPU: JSON and JSON-schema grammars accept
/// what they should (checked with JSONSerialization and a small schema
/// validator), random walks through them give valid documents, and token
/// masks from the trie walk equal a token-by-token check.
@Suite struct GrammarTests {
    /// Whether `grammar` matches all of `text`.
    static func matches(_ g: Grammar, _ text: String) -> Bool {
        let st = GrammarStacks(grammar: g)
        var s = st.initial()
        for b in text.utf8 {
            s = st.step(s, b)
            if s.isEmpty { return false }
        }
        return GrammarStacks.isComplete(s)
    }

    /// Strict RFC 8259 syntax (JSONSerialization refuses numbers that
    /// overflow a double, which are valid JSON).
    static func parses(_ text: String, fragments: Bool) -> Bool {
        let b = Array(text.utf8)
        var i = 0
        func ws() { while i < b.count, " \t\n\r".utf8.contains(b[i]) { i += 1 } }
        func lit(_ s: String) -> Bool {
            let u = Array(s.utf8)
            guard i + u.count <= b.count, Array(b[i..<i + u.count]) == u else { return false }
            i += u.count
            return true
        }
        func digits() -> Bool {
            let s = i
            while i < b.count, (48...57).contains(b[i]) { i += 1 }
            return i > s
        }
        func number() -> Bool {
            if i < b.count, b[i] == 45 { i += 1 }
            if i < b.count, b[i] == 48 { i += 1 } else if !digits() { return false }
            if i < b.count, b[i] == 46 { i += 1; if !digits() { return false } }
            if i < b.count, b[i] == 101 || b[i] == 69 {
                i += 1
                if i < b.count, b[i] == 43 || b[i] == 45 { i += 1 }
                if !digits() { return false }
            }
            return true
        }
        func string() -> Bool {
            guard lit("\"") else { return false }
            func hex4() -> UInt16? {
                guard i + 4 <= b.count, let v = UInt16(String(decoding: b[i..<i + 4], as: UTF8.self), radix: 16) else { return nil }
                i += 4
                return v
            }
            var raw: [UInt8] = []
            while i < b.count {
                let c = b[i]
                if c == 34 { i += 1; return String(validating: raw, as: UTF8.self) != nil }
                if c < 0x20 { return false }
                if c == 92 {
                    i += 1
                    guard i < b.count else { return false }
                    let e = b[i]
                    i += 1
                    if "\"\\/bfnrt".utf8.contains(e) { continue }
                    guard e == 117, let u = hex4() else { return false }
                    if (0xDC00...0xDFFF).contains(u) { return false }
                    if (0xD800...0xDBFF).contains(u) {
                        guard lit("\\u"), let l = hex4(), (0xDC00...0xDFFF).contains(l) else { return false }
                    }
                    continue
                }
                raw.append(c)
                i += 1
            }
            return false
        }
        func value() -> Bool {
            guard i < b.count else { return false }
            switch b[i] {
            case 123:
                i += 1; ws()
                if lit("}") { return true }
                repeat {
                    ws()
                    guard string() else { return false }
                    ws()
                    guard lit(":") else { return false }
                    ws()
                    guard value() else { return false }
                    ws()
                } while lit(",")
                return lit("}")
            case 91:
                i += 1; ws()
                if lit("]") { return true }
                repeat {
                    ws()
                    guard value() else { return false }
                    ws()
                } while lit(",")
                return lit("]")
            case 34: return string()
            case 116: return lit("true")
            case 102: return lit("false")
            case 110: return lit("null")
            default: return number()
            }
        }
        ws()
        if !fragments, i < b.count, b[i] != 123 && b[i] != 91 { return false }
        guard value() else { return false }
        ws()
        return i == b.count
    }

    static let valid = [
        "{}", "{ }", "[]", "[1, 2.5, -3e+2, 0.0, -0, 1E5]", "{\"a\": {\"b\": [true, false, null]}}",
        "\"x\\n\\u00e9\\\"\\\\\"", "\"Grüße 🐔\"", "\"\\ud83d\\udc14\"", "{\"k\" :\n\t\"v\" }", "12", "-0.5e-3",
        "[[[[[]]]]]", "{\"\": \"\"}",
    ]
    static let invalid = [
        "{", "[1,]", "{\"a\" 1}", "01", "1.", "-", "\"\\x\"", "\"a", "[1 2]", "{a: 1}", "tru", "nul", ".5", "1e",
        "\"\u{1}\"", "\"\\ud800\"", "{\"a\":1,}", "[1]]", "\"\\u12\"",
        " 1", "1 ", "{} ",
    ]

    @Test func jsonValues() throws {
        let g = try JSONGrammar.value()
        for t in Self.valid {
            #expect(Self.parses(t, fragments: true), "test data: \(t)")
            #expect(Self.matches(g, t), "should match: \(t)")
        }
        for t in Self.invalid { #expect(!Self.matches(g, t), "should not match: \(t)") }
        // Invalid UTF-8 inside a string.
        let st = GrammarStacks(grammar: g)
        var s = st.initial()
        for b in Array("\"a".utf8) + [0xC3, 0x28] { s = st.step(s, b) }
        #expect(s.isEmpty)
        // Whitespace runs are bounded.
        #expect(Self.matches(g, "[" + String(repeating: " ", count: JSONGrammar.maxWhitespace) + "1]"))
        #expect(!Self.matches(g, "[" + String(repeating: " ", count: JSONGrammar.maxWhitespace + 1) + "1]"))
    }

    @Test func jsonObjectOnly() throws {
        let g = try JSONGrammar.object()
        #expect(Self.matches(g, "{\"a\": [1]}"))
        #expect(!Self.matches(g, "[1]") && !Self.matches(g, "1") && !Self.matches(g, "\"s\""))
    }

    /// Random walks over allowed bytes (stopping where complete, at
    /// random): every finished walk is a valid document.
    static func walks(_ g: Grammar, count: Int, seed: UInt64, maxBytes: Int = 400) -> [String] {
        let st = GrammarStacks(grammar: g)
        var rng = SplitMix(seed: seed)
        var out: [String] = []
        for _ in 0..<count {
            var s = st.initial(), bytes: [UInt8] = []
            while bytes.count < maxBytes {
                let set = st.allowedBytes(s)
                if GrammarStacks.isComplete(s) && (rng.next() % 4 == 0 || set.isEmpty) {
                    out.append(String(decoding: bytes, as: UTF8.self))
                    break
                }
                let allowed = (0...255).map(UInt8.init).filter { set.contains($0) }
                guard !allowed.isEmpty else { break }
                // Prefer closing brackets and ASCII so walks end.
                let pick: UInt8
                let closers = allowed.filter { "]}\"0123456789el".utf8.contains($0) }
                if !closers.isEmpty && rng.next() % 3 != 0 { pick = closers[Int(rng.next() % UInt64(closers.count))] }
                else { pick = allowed[Int(rng.next() % UInt64(allowed.count))] }
                s = st.step(s, pick)
                bytes.append(pick)
            }
        }
        return out
    }

    @Test func randomJSONIsValid() throws {
        let docs = Self.walks(try JSONGrammar.value(), count: 300, seed: 1)
        #expect(docs.count > 100)
        for d in docs { #expect(Self.parses(d, fragments: true), "\(d)") }
    }

    // MARK: schemas

    static func schema(_ json: String) throws -> Any { try JinjaObject.parse(Data(json.utf8)) }

    /// A validator for the supported subset (`v` from JinjaObject.parse,
    /// so object key order is checked against the schema's).
    static func valid(_ v: Any, _ schema: Any, root: Any) -> Bool {
        if let b = schema as? Bool { return b }
        guard let s = schema as? JinjaObject else { return false }
        if let ref = s["$ref"] as? String {
            if ref == "#" { return valid(v, root, root: root) }
            let parts = ref.split(separator: "/").map(String.init)
            guard let t = ((root as? JinjaObject)?[parts[1]] as? JinjaObject)?[parts[2]] else { return false }
            return valid(v, t, root: root)
        }
        if let c = s["const"] { return (try? JSONGrammar.Compiler.literal(c)) == (try? JSONGrammar.Compiler.literal(v)) }
        if let e = s["enum"] as? [Any] {
            return e.contains { (try? JSONGrammar.Compiler.literal($0)) == (try? JSONGrammar.Compiler.literal(v)) }
        }
        if let xs = s["anyOf"] as? [Any] { return xs.contains { valid(v, $0, root: root) } }
        if let xs = s["allOf"] as? [Any] { return xs.allSatisfy { valid(v, $0, root: root) } }
        let types: [String]
        if let t = s["type"] as? String { types = [t] } else if let t = s["type"] as? [Any] { types = t.compactMap { $0 as? String } }
        else if s["properties"] != nil { types = ["object"] } else if s["items"] != nil { types = ["array"] } else { return true }
        return types.contains { t in
            switch (t, v) {
            case ("null", is NSNull): return true
            case ("boolean", is Bool): return true
            case ("integer", is Int): return true
            case ("integer", let x as Double): return x == x.rounded()   // past Int
            case ("number", is Int), ("number", is Double): return !(v is Bool)
            case ("string", let x as String):
                let n = x.unicodeScalars.count
                return n >= (s["minLength"] as? Int ?? 0) && n <= (s["maxLength"] as? Int ?? Int.max)
            case ("array", let xs as [Any]):
                return xs.count >= (s["minItems"] as? Int ?? 0) && xs.count <= (s["maxItems"] as? Int ?? Int.max)
                    && xs.allSatisfy { valid($0, s["items"] ?? true, root: root) }
            case ("object", let o as JinjaObject):
                guard let props = s["properties"] as? JinjaObject else { return true }
                let names = props.pairs.map(\.0)
                let req = (s["required"] as? [Any])?.compactMap { $0 as? String } ?? []
                let keys = o.pairs.map(\.0)
                // Only known keys, in schema order, required ones present.
                guard keys.allSatisfy(names.contains), keys == names.filter(keys.contains),
                      req.allSatisfy(keys.contains) else { return false }
                return o.pairs.allSatisfy { valid($0.1, props[$0.0]!, root: root) }
            default: return false
            }
        }
    }

    static let schemas = [
        """
        {"type": "object", "properties": {"name": {"type": "string", "minLength": 1, "maxLength": 8},
         "age": {"type": "integer"}, "tags": {"type": "array", "items": {"enum": ["a", "b", 3, null]}, "maxItems": 3},
         "ok": {"type": "boolean"}}, "required": ["name", "ok"], "additionalProperties": false}
        """,
        """
        {"$defs": {"node": {"type": "object", "properties": {"v": {"type": "number"},
          "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}, "maxItems": 2}}, "required": ["v"]}},
         "$ref": "#/$defs/node"}
        """,
        """
        {"anyOf": [{"type": "string", "maxLength": 3}, {"type": ["integer", "null"]},
                   {"const": {"k": [1, "x"]}}, {"type": "array", "minItems": 2, "maxItems": 2}]}
        """,
        """
        {"type": "object", "properties": {"a": {"type": "string"}, "b": {"type": "string"}, "c": {"type": "string"}}}
        """,
    ]

    @Test(arguments: schemas.indices)
    func schemaWalksValidate(_ i: Int) throws {
        let s = try Self.schema(Self.schemas[i])
        let docs = Self.walks(try JSONGrammar.schema(s), count: 200, seed: UInt64(i + 10))
        #expect(docs.count > 50, "\(docs.count)")
        for d in docs {
            guard Self.parses(d, fragments: true), let v = try? JinjaObject.parse(Data(d.utf8)) else {
                Issue.record("schema \(i): not JSON: \(d)")
                continue
            }
            #expect(Self.valid(v, s, root: s), "schema \(i): \(d.debugDescription)")
        }
    }

    @Test func schemaAcceptsAndRejects() throws {
        let g = try JSONGrammar.schema(try Self.schema(Self.schemas[0]))
        #expect(Self.matches(g, "{\"name\": \"x\", \"ok\": true}"))
        #expect(Self.matches(g, "{\"name\": \"x\", \"age\": -4, \"tags\": [\"a\", 3, null], \"ok\": false}"))
        #expect(!Self.matches(g, "{\"ok\": true, \"name\": \"x\"}"), "order")
        #expect(!Self.matches(g, "{\"name\": \"x\"}"), "required")
        #expect(!Self.matches(g, "{\"name\": \"\", \"ok\": true}"), "minLength")
        #expect(!Self.matches(g, "{\"name\": \"123456789\", \"ok\": true}"), "maxLength")
        #expect(!Self.matches(g, "{\"name\": \"x\", \"age\": 1.5, \"ok\": true}"), "integer")
        #expect(!Self.matches(g, "{\"name\": \"x\", \"tags\": [\"c\"], \"ok\": true}"), "enum")
        #expect(!Self.matches(g, "{\"name\": \"x\", \"ok\": true, \"z\": 1}"), "additional")
        let free = try JSONGrammar.schema(try Self.schema("{\"type\": \"object\"}"))
        #expect(Self.matches(free, "{\"anything\": [1, {}]}"))
    }

    @Test func refusesWhatItCannotEnforce() throws {
        for (json, fragment) in [("{\"type\": \"string\", \"pattern\": \"a+\"}", "pattern"),
                                 ("{\"type\": \"integer\", \"minimum\": 3}", "minimum"),
                                 ("{\"oneOf\": [{\"type\": \"string\"}]}", "oneOf"),
                                 ("{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": true}", "additionalProperties"),
                                 ("{\"$ref\": \"http://x/y\"}", "$ref"),
                                 ("false", "false"),
                                 ("{\"type\": \"wat\"}", "unknown type")] {
            #expect(throws: GrammarError.self, "\(json)") { try JSONGrammar.schema(try Self.schema(json)) }
            do { _ = try JSONGrammar.schema(try Self.schema(json)) } catch {
                #expect("\(error)".contains(fragment), "\(error)")
            }
        }
        // Annotations are fine.
        _ = try JSONGrammar.schema(try Self.schema("{\"type\": \"string\", \"format\": \"date-time\", \"description\": \"d\"}"))
    }

    @Test func leftRecursionIsRefused() {
        let b = GrammarBuilder()
        let r = b.rule()
        b.define(r, .alt([.seq([.ref(r), .text("a")]), .text("b")]))
        #expect(throws: GrammarError.leftRecursive(r)) { try b.build(root: r) }
    }

    // MARK: masks

    /// A vocabulary of byte strings (JSON-ish pieces, multi-byte ones) and
    /// two specials.
    final class PieceTokenizer: Tokenizer {
        let pieces: [[UInt8]]
        let specialIDs: Set<Int>
        init(pieces: [[UInt8]], specials: Set<Int>) { self.pieces = pieces; specialIDs = specials }
        var bosTokenID: Int? { nil }
        var eosTokenID: Int? { nil }
        var vocabSize: Int { pieces.count }
        func encode(_ text: String, addBOS: Bool, allowSpecial: Bool) throws -> [Int] { [] }
        func decode(_ ids: [Int], skipSpecialTokens: Bool) -> String {
            String(decoding: ids.flatMap { pieces[$0] }, as: UTF8.self)
        }
        func isSpecial(_ id: Int) -> Bool { specialIDs.contains(id) }
        func tokenBytes(_ id: Int) -> [UInt8] { pieces[id] }
    }

    static func pieceVocabulary(seed: UInt64) -> PieceTokenizer {
        var rng = SplitMix(seed: seed)
        let alphabet = Array("{}[]\":, \n0123456789.-eEtrufalsn\\abcxyz".utf8) + [0xC3, 0xA9, 0xF0, 0x9F, 0x90, 0x94]
        // Every printable ASCII byte and whitespace (no state is a dead end).
        var pieces: [[UInt8]] = (Array(0x20...0x7E) + [0x09, 0x0A, 0x0D]).map { [UInt8($0)] }
        pieces += ["true", "false", "null", "\"name\"", "\": \"", "\"ok\"", "é", "🐔", " [", "],", "\\u00e9"].map { Array($0.utf8) }
        for _ in 0..<700 {
            let n = 1 + Int(rng.next() % 5)
            pieces.append((0..<n).map { _ in alphabet[Int(rng.next() % UInt64(alphabet.count))] })
        }
        pieces += [[], []]   // specials
        return PieceTokenizer(pieces: pieces, specials: [pieces.count - 2, pieces.count - 1])
    }

    /// Along random token walks, the trie mask equals checking every token.
    /// (2: a grammar naming a special token: "<" (special | "ab" | value)* ">";
    /// 3: the same with that special also a stop token, so allowed only
    /// once complete.)
    @Test(arguments: [0, 1, 2, 3])
    func masksMatchTokenByToken(_ which: Int) throws {
        let tok = Self.pieceVocabulary(seed: 5)
        let stop = tok.vocabSize - 1, special = tok.vocabSize - 2
        let g: Grammar
        switch which {
        case 0: g = try JSONGrammar.value()
        case 1: g = try JSONGrammar.schema(try Self.schema(Self.schemas[0]))
        default:
            let c = JSONGrammar.Compiler(root: true)
            let root = c.b.rule(.seq([.text("<"), .star(.alt([.special(special), .text("ab"), .ref(c.anyValue())])), .text(">")]))
            g = try c.b.build(root: root)
        }
        var specialSeen = false
        let vocab = TokenVocabulary(tokenizer: tok, size: tok.vocabSize + 3)
        let stops: Set<Int> = which == 3 ? [stop, special] : [stop]
        var m = GrammarMatcher(grammar: g, vocabulary: vocab, stopTokens: stops)
        var rng = SplitMix(seed: 9)
        var checked = 0, completeSeen = false, walks = 1
        for _ in 0..<80 {
            let mask = m.mask()
            var allowed: [Int] = []
            for id in 0..<vocab.size {
                let ok = m.next(m.state, id) != nil
                #expect(GrammarMatcher.allows(mask, id) == ok, "token \(id) at step \(checked)")
                if ok { allowed.append(id) }
            }
            checked += 1
            if GrammarMatcher.allows(mask, special) { specialSeen = true }
            if m.isComplete { completeSeen = true; #expect(GrammarMatcher.allows(mask, stop)) }
            else { #expect(!GrammarMatcher.allows(mask, stop)) }
            if which == 3 { #expect(GrammarMatcher.allows(mask, special) == m.isComplete) }
            let choices = allowed.filter { !stops.contains($0) }
            if choices.isEmpty && !m.isComplete { Issue.record("dead end after \(m.state)") }
            if choices.isEmpty || (m.isComplete && rng.next() % 3 == 0) {
                // A finished document: start another (new state ids too).
                m = GrammarMatcher(grammar: g, vocabulary: vocab, stopTokens: stops)
                walks += 1
                continue
            }
            // Now and then a token that completes the grammar, so walks end.
            let finishing = choices.filter { m.next(m.state, $0).map(GrammarStacks.isComplete) ?? false }
            let pool = !finishing.isEmpty && rng.next() % 4 == 0 ? finishing : choices
            #expect(m.accept(pool[Int(rng.next() % UInt64(pool.count))]))
        }
        #expect(checked == 80 && completeSeen && walks > 1, "\(checked) \(walks)")
        if which >= 2 { #expect(specialSeen) } else { #expect(!m.accept(special), "a special the grammar does not name") }
    }

    /// The real Qwen4 vocabulary: masks equal the token-by-token check at a
    /// few states, and how long a mask takes (uncached / cached).
    @Test(.enabled(if: TiktokenFixtures.available, "run tools/fetch_models.sh tokenizers"))
    func qwen4VocabularyMasks() throws {
        let tok = try #require(TiktokenFixtures.tokenizers["qwen4-35b-a3b"])
        let vocab = TokenVocabulary(tokenizer: tok, size: tok.vocabSize)
        let g = try JSONGrammar.schema(try Self.schema(Self.schemas[0]))
        let m = GrammarMatcher(grammar: g, vocabulary: vocab, stopTokens: [tok.eosTokenID ?? 0])
        let text = "{\"name\": \"Grü\", \"age\": 41, \"tags\": [\"a\", null], \"ok\": true}"
        var times: [Double] = []
        var prefixes = 0
        for id in try tok.encode(text) {
            let t0 = Date()
            let mask = m.mask()
            times.append(Date().timeIntervalSince(t0))
            if prefixes < 6 {
                for v in 0..<vocab.size where GrammarMatcher.allows(mask, v) != (m.next(m.state, v) != nil) {
                    Issue.record("token \(v) at prefix \(prefixes)")
                    break
                }
            }
            prefixes += 1
            #expect(GrammarMatcher.allows(mask, id), "token \(id) of the text")
            #expect(m.accept(id))
        }
        #expect(m.isComplete)
        let t0 = Date()
        _ = m.mask()
        let cached = Date().timeIntervalSince(t0)
        print(String(format: "qwen4 masks: %d tokens, max %.1f ms, mean %.1f ms, cached %.3f ms, %d stack nodes",
                     times.count, 1000 * times.max()!, 1000 * times.reduce(0, +) / Double(times.count), 1000 * cached,
                     m.stacks.nodeCount))
    }
}
