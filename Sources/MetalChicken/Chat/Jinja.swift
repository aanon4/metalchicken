import Foundation

/// A Jinja interpreter for chat templates: the subset Hugging Face chat
/// templates use, rendering as transformers does (jinja2's sandboxed
/// environment with `trim_blocks` and `lstrip_blocks`, the loop-control and
/// `generation` extensions, its `tojson`, `raise_exception`, `strftime_now`,
/// `namespace` and `dict`). Values are immutable, as in the sandbox.
///
/// Output is a list of segments. Everything renders as text whose special
/// tokens are recognized, as transformers tokenizes a rendered template,
/// except values passed through the `data` filter (this engine's only
/// extension): those become separate segments to tokenize with special
/// tokens off, so text a user wrote cannot inject control tokens.
public struct JinjaTemplate: Sendable {
    public struct Segment: Sendable, Equatable {
        public var text: String
        /// Tokenize with special tokens recognized (template text); false
        /// for `| data` values.
        public var allowSpecial: Bool

        public init(_ text: String, allowSpecial: Bool) {
            self.text = text
            self.allowSpecial = allowSpecial
        }
    }

    let nodes: [JNode]

    public init(_ source: String) throws {
        var parser = JParser(tokens: try JLexer(source).tokens())
        nodes = try parser.parseTemplate()
    }

    /// Renders with `context` (JSON-like values: String, Bool, numbers,
    /// arrays, dictionaries, NSNull). Adjacent template text merges into
    /// one segment; empty segments are dropped.
    /// `now`: strftime_now's time (nil: the clock's; fixed in tests).
    public func render(_ context: [String: Any], now: Date? = nil) throws -> [Segment] {
        let r = JRenderer()
        r.now = now?.timeIntervalSince1970
        var scope = JScope()
        for (k, v) in context { scope.set(k, JValue(any: v)) }
        try r.render(nodes, &scope)
        return r.out.segments
    }

    /// The rendered text, all segments joined.
    public func renderString(_ context: [String: Any]) throws -> String {
        try render(context).map(\.text).joined()
    }
}

public enum JinjaError: Error, CustomStringConvertible, Equatable {
    case syntax(String, line: Int)
    case render(String)
    /// raise_exception(message) in a template.
    case raised(String)

    public var description: String {
        switch self {
        case .syntax(let m, let line): "template syntax error (line \(line)): \(m)"
        case .render(let m): "template error: \(m)"
        case .raised(let m): m
        }
    }
}

// MARK: - Lexer

enum JTok: Equatable {
    case text(String)
    case varStart, varEnd, blockStart, blockEnd
    case name(String), string(String), int(Int), float(Double), op(String)
}

struct JLexed { let tok: JTok; let line: Int }

/// Splits a template into text and tag tokens, applying whitespace control
/// (`-` / `+` modifiers, trim_blocks, lstrip_blocks) as jinja2 does.
struct JLexer {
    let s: [Character]
    init(_ source: String) {
        // jinja2 normalizes newlines and keeps a trailing one.
        s = Array(source.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n"))
    }

    func at(_ i: Int, _ str: String) -> Bool {
        var j = i
        for c in str {
            guard j < s.count, s[j] == c else { return false }
            j += 1
        }
        return true
    }

    func line(_ i: Int) -> Int { s[0..<min(i, s.count)].filter { $0 == "\n" }.count + 1 }

    func tokens() throws -> [JLexed] {
        var out: [JLexed] = []
        var text = ""
        var i = 0
        // jinja2's line_starting: at the template start, or after a tag end
        // that consumed a newline (lstrip_blocks needs a line start).
        var lineStarting = true

        func flushText(leftStrip: Bool, lstripLine: Bool) {
            var t = text
            if leftStrip {
                while let last = t.last, last.isWhitespace { t.removeLast() }
            } else if lstripLine {
                // lstrip_blocks: drop spaces / tabs back to the line start.
                var k = t.endIndex
                while k > t.startIndex, t[t.index(before: k)] == " " || t[t.index(before: k)] == "\t" {
                    k = t.index(before: k)
                }
                let atLine = k == t.startIndex ? lineStarting : t[t.index(before: k)] == "\n"
                if atLine { t = String(t[..<k]) }
            }
            if !t.isEmpty { out.append(JLexed(tok: .text(t), line: 0)) }
            text = ""
        }

        /// After a tag end: "-" strips all whitespace, else trim_blocks
        /// drops one newline after a block or comment.
        func afterTag(_ k: Int, dash: Bool, block: Bool) -> Int {
            var k = k
            lineStarting = false
            if dash {
                while k < s.count, s[k].isWhitespace { lineStarting = s[k] == "\n"; k += 1 }
            } else if block, k < s.count, s[k] == "\n" {
                k += 1
                lineStarting = true
            }
            return k
        }

        while i < s.count {
            guard at(i, "{{") || at(i, "{%") || at(i, "{#") else {
                text.append(s[i])
                i += 1
                continue
            }
            let kind = s[i + 1]
            var j = i + 2
            var leftStrip = false, noLstrip = false
            if j < s.count, s[j] == "-" { leftStrip = true; j += 1 }
            else if j < s.count, s[j] == "+" { noLstrip = true; j += 1 }
            flushText(leftStrip: leftStrip, lstripLine: kind != "{" && !noLstrip)
            let startLine = line(i)
            if kind == "#" {
                var k = j
                while k < s.count, !at(k, "#}") { k += 1 }
                guard k < s.count else { throw JinjaError.syntax("unclosed comment", line: startLine) }
                let dash = k > j && s[k - 1] == "-"
                let plus = k > j && s[k - 1] == "+"
                i = afterTag(k + 2, dash: dash, block: !plus)
                continue
            }
            out.append(JLexed(tok: kind == "{" ? .varStart : .blockStart, line: startLine))
            var k = j
            let endChar: Character = kind == "{" ? "}" : "%"
            var depth = 0
            var exprToks: [JLexed] = []
            var end: (dash: Bool, plus: Bool)? = nil
            while k < s.count {
                let c = s[k]
                if c == " " || c == "\t" || c == "\n" { k += 1; continue }
                if depth == 0 {
                    if c == "-", at(k + 1, "\(endChar)}") { end = (true, false); k += 3; break }
                    if c == "+", endChar == "%", at(k + 1, "%}") { end = (false, true); k += 3; break }
                    if at(k, "\(endChar)}") { end = (false, false); k += 2; break }
                }
                let (t, next) = try lexExprToken(k, line: line(k))
                if case .op(let o) = t {
                    if o == "(" || o == "[" || o == "{" { depth += 1 }
                    if o == ")" || o == "]" || o == "}" { depth -= 1 }
                }
                exprToks.append(JLexed(tok: t, line: line(k)))
                k = next
            }
            guard let end else { throw JinjaError.syntax("unclosed tag", line: startLine) }
            i = afterTag(k, dash: end.dash, block: kind == "%" && !end.plus)
            // {% raw %}: text up to {% endraw %}, verbatim.
            if kind == "%", exprToks.count == 1, exprToks[0].tok == .name("raw") {
                out.removeLast()
                var m = i
                var raw = ""
                var closed = false
                while m < s.count {
                    if at(m, "{%") {
                        var n = m + 2
                        let rawLeft = n < s.count && s[n] == "-"
                        if n < s.count, s[n] == "-" || s[n] == "+" { n += 1 }
                        while n < s.count, s[n] == " " { n += 1 }
                        if at(n, "endraw") {
                            var e = n + 6
                            while e < s.count, s[e] == " " { e += 1 }
                            var dash = false
                            if e < s.count, s[e] == "-" { dash = true; e += 1 }
                            guard at(e, "%}") else { break }
                            if rawLeft { while let l = raw.last, l.isWhitespace { raw.removeLast() } }
                            if !raw.isEmpty { out.append(JLexed(tok: .text(raw), line: 0)) }
                            i = afterTag(e + 2, dash: dash, block: true)
                            closed = true
                            break
                        }
                    }
                    raw.append(s[m])
                    m += 1
                }
                guard closed else { throw JinjaError.syntax("unclosed raw block", line: startLine) }
                continue
            }
            out.append(contentsOf: exprToks)
            out.append(JLexed(tok: kind == "{" ? .varEnd : .blockEnd, line: startLine))
        }
        flushText(leftStrip: false, lstripLine: false)
        return out
    }

    func lexExprToken(_ k: Int, line: Int) throws -> (JTok, Int) {
        let c = s[k]
        if c.isLetter || c == "_" {
            var e = k
            while e < s.count, s[e].isLetter || s[e].isNumber || s[e] == "_" { e += 1 }
            return (.name(String(s[k..<e])), e)
        }
        if c.isNumber {
            var e = k
            while e < s.count, s[e].isNumber || s[e] == "_" { e += 1 }
            var isFloat = false
            if e + 1 < s.count, s[e] == ".", s[e + 1].isNumber {
                isFloat = true
                e += 1
                while e < s.count, s[e].isNumber { e += 1 }
            }
            if e < s.count, s[e] == "e" || s[e] == "E" {
                var f = e + 1
                if f < s.count, s[f] == "+" || s[f] == "-" { f += 1 }
                if f < s.count, s[f].isNumber {
                    isFloat = true
                    e = f
                    while e < s.count, s[e].isNumber { e += 1 }
                }
            }
            let text = String(s[k..<e]).replacingOccurrences(of: "_", with: "")
            if isFloat { return (.float(Double(text)!), e) }
            guard let n = Int(text) else { throw JinjaError.syntax("bad number \(text)", line: line) }
            return (.int(n), e)
        }
        if c == "'" || c == "\"" {
            var e = k + 1
            var v = ""
            while e < s.count, s[e] != c {
                if s[e] == "\\", e + 1 < s.count {
                    let n = s[e + 1]
                    switch n {
                    case "n": v.append("\n"); e += 2
                    case "t": v.append("\t"); e += 2
                    case "r": v.append("\r"); e += 2
                    case "0": v.append("\u{0}"); e += 2
                    case "\\", "'", "\"": v.append(n); e += 2
                    case "\n": e += 2
                    case "x", "u", "U":
                        let len = n == "x" ? 2 : n == "u" ? 4 : 8
                        let hex = String(s[(e + 2)..<min(s.count, e + 2 + len)])
                        guard hex.count == len, let code = UInt32(hex, radix: 16), let u = Unicode.Scalar(code) else {
                            throw JinjaError.syntax("bad escape", line: line)
                        }
                        v.unicodeScalars.append(u)
                        e += 2 + len
                    default: v.append("\\"); v.append(n); e += 2
                    }
                } else {
                    v.append(s[e])
                    e += 1
                }
            }
            guard e < s.count else { throw JinjaError.syntax("unclosed string", line: line) }
            return (.string(v), e + 1)
        }
        for o in ["==", "!=", "<=", ">=", "//", "**"] where at(k, o) { return (.op(o), k + 2) }
        if "+-*/%~<>=()[]{},:.|".contains(c) { return (.op(String(c)), k + 1) }
        throw JinjaError.syntax("unexpected character \(c)", line: line)
    }
}

// MARK: - AST

indirect enum JExpr: Sendable {
    case literal(JLiteral)
    case name(String)
    case list([JExpr])
    case tuple([JExpr])
    case dict([(JExpr, JExpr)])
    case attr(JExpr, String)
    case item(JExpr, JExpr)
    case slice(JExpr, JExpr?, JExpr?, JExpr?)
    case call(JExpr, [JExpr], [(String, JExpr)])
    case filter(JExpr, String, [JExpr], [(String, JExpr)])
    case test(JExpr, String, [JExpr], negated: Bool)
    case unary(String, JExpr)
    case binary(String, JExpr, JExpr)
    case and(JExpr, JExpr)
    case or(JExpr, JExpr)
    case not(JExpr)
    case compare(JExpr, [(String, JExpr)])
    case condition(JExpr, JExpr, JExpr?)   // then if cond else otherwise
}

enum JLiteral: Sendable { case none, bool(Bool), int(Int), float(Double), string(String) }

indirect enum JNode: Sendable {
    case text(String)
    case output(JExpr)
    case ifs([(JExpr, [JNode])], [JNode])
    case forLoop(targets: [String], iter: JExpr, filter: JExpr?, body: [JNode], otherwise: [JNode])
    case set(targets: [JExpr], JExpr)
    case setBlock(String, [JNode])
    case macro(String, [(String, JExpr?)], [JNode])
    case breakLoop, continueLoop
}

// MARK: - Parser

struct JParser {
    let tokens: [JLexed]
    var i = 0

    init(tokens: [JLexed]) { self.tokens = tokens }

    var peek: JTok? { i < tokens.count ? tokens[i].tok : nil }
    var line: Int { i < tokens.count ? tokens[i].line : (tokens.last?.line ?? 0) }

    func fail(_ m: String) -> JinjaError { .syntax(m, line: line) }

    mutating func next() -> JTok? {
        defer { i += 1 }
        return peek
    }

    mutating func expect(_ t: JTok) throws {
        guard peek == t else { throw fail("expected \(t), found \(peek.map { "\($0)" } ?? "end")") }
        i += 1
    }

    mutating func accept(_ t: JTok) -> Bool {
        if peek == t { i += 1; return true }
        return false
    }

    mutating func parseTemplate() throws -> [JNode] {
        let (nodes, end) = try parseBody(until: [])
        if let end { throw fail("unexpected {% \(end) %}") }
        return nodes
    }

    /// Parses nodes until a block tag whose keyword is in `until` (consumed
    /// up to the keyword; returned) or the end.
    mutating func parseBody(until: Set<String>) throws -> ([JNode], String?) {
        var nodes: [JNode] = []
        while let t = peek {
            switch t {
            case .text(let s):
                i += 1
                nodes.append(.text(s))
            case .varStart:
                i += 1
                let e = try parseExpression()
                try expect(.varEnd)
                nodes.append(.output(e))
            case .blockStart:
                i += 1
                guard case .name(let kw) = peek else { throw fail("expected a statement") }
                if until.contains(kw) {
                    i += 1
                    return (nodes, kw)
                }
                i += 1
                nodes.append(contentsOf: try parseStatement(kw))
            default:
                throw fail("unexpected \(t)")
            }
        }
        if !until.isEmpty { throw fail("missing {% \(until.sorted().joined(separator: " / ")) %}") }
        return (nodes, nil)
    }

    mutating func parseStatement(_ kw: String) throws -> [JNode] {
        switch kw {
        case "if":
            var branches: [(JExpr, [JNode])] = []
            var cond = try parseExpression()
            try expect(.blockEnd)
            var otherwise: [JNode] = []
            while true {
                let (body, end) = try parseBody(until: ["elif", "else", "endif"])
                branches.append((cond, body))
                if end == "elif" {
                    cond = try parseExpression()
                    try expect(.blockEnd)
                    continue
                }
                if end == "else" {
                    try expect(.blockEnd)
                    let (b, _) = try parseBody(until: ["endif"])
                    otherwise = b
                }
                try expect(.blockEnd)
                break
            }
            return [.ifs(branches, otherwise)]
        case "for":
            var targets: [String] = []
            repeat {
                guard case .name(let n) = next() else { throw fail("expected a loop variable") }
                targets.append(n)
            } while accept(.op(","))
            try expect(.name("in"))
            let iter = try parseCondition(noIf: true)
            var filter: JExpr? = nil
            if accept(.name("if")) { filter = try parseCondition(noIf: true) }
            _ = accept(.name("recursive"))
            try expect(.blockEnd)
            let (body, end) = try parseBody(until: ["else", "endfor"])
            var otherwise: [JNode] = []
            if end == "else" {
                try expect(.blockEnd)
                otherwise = try parseBody(until: ["endfor"]).0
            }
            try expect(.blockEnd)
            return [.forLoop(targets: targets, iter: iter, filter: filter, body: body, otherwise: otherwise)]
        case "set":
            var targets: [JExpr] = []
            repeat {
                guard case .name(let n) = next() else { throw fail("expected a name to set") }
                var t = JExpr.name(n)
                while accept(.op(".")) {
                    guard case .name(let a) = next() else { throw fail("expected an attribute") }
                    t = .attr(t, a)
                }
                targets.append(t)
            } while accept(.op(","))
            if accept(.blockEnd) {
                guard targets.count == 1, case .name(let n) = targets[0] else { throw fail("bad block set") }
                let (body, _) = try parseBody(until: ["endset"])
                try expect(.blockEnd)
                return [.setBlock(n, body)]
            }
            try expect(.op("="))
            var value = try parseExpression()
            if targets.count > 1, case .tuple = value {} else if targets.count > 1 {
                // a, b = x (x a sequence)
                value = .tuple([value])
            }
            try expect(.blockEnd)
            return [.set(targets: targets, value)]
        case "macro":
            guard case .name(let name) = next() else { throw fail("expected a macro name") }
            try expect(.op("("))
            var params: [(String, JExpr?)] = []
            if !accept(.op(")")) {
                repeat {
                    guard case .name(let p) = next() else { throw fail("expected a parameter") }
                    params.append((p, accept(.op("=")) ? try parseExpression() : nil))
                } while accept(.op(","))
                try expect(.op(")"))
            }
            try expect(.blockEnd)
            let (body, _) = try parseBody(until: ["endmacro"])
            if case .name = peek { i += 1 }
            try expect(.blockEnd)
            return [.macro(name, params, body)]
        case "generation":
            try expect(.blockEnd)
            let (body, _) = try parseBody(until: ["endgeneration"])
            try expect(.blockEnd)
            return body
        case "break":
            try expect(.blockEnd)
            return [.breakLoop]
        case "continue":
            try expect(.blockEnd)
            return [.continueLoop]
        default:
            throw fail("unsupported statement \(kw)")
        }
    }

    // Expressions, lowest precedence first (jinja2's parser).
    mutating func parseExpression() throws -> JExpr {
        let first = try parseCondition(noIf: false)
        if peek == .op(","), isTupleContext {
            var items = [first]
            while accept(.op(",")) {
                if peek == .blockEnd || peek == .varEnd { break }
                items.append(try parseCondition(noIf: false))
            }
            return .tuple(items)
        }
        return first
    }

    /// A bare tuple is allowed in {% set a, b = x, y %} and {{ a, b }}.
    var isTupleContext: Bool { true }

    mutating func parseCondition(noIf: Bool) throws -> JExpr {
        let e = try parseOr()
        if !noIf, accept(.name("if")) {
            let cond = try parseOr()
            let otherwise = accept(.name("else")) ? try parseCondition(noIf: false) : nil
            return .condition(e, cond, otherwise)
        }
        return e
    }

    mutating func parseOr() throws -> JExpr {
        var e = try parseAnd()
        while accept(.name("or")) { e = .or(e, try parseAnd()) }
        return e
    }

    mutating func parseAnd() throws -> JExpr {
        var e = try parseNot()
        while accept(.name("and")) { e = .and(e, try parseNot()) }
        return e
    }

    mutating func parseNot() throws -> JExpr {
        if accept(.name("not")) { return .not(try parseNot()) }
        return try parseCompare()
    }

    mutating func parseCompare() throws -> JExpr {
        let e = try parseMath1()
        var ops: [(String, JExpr)] = []
        while true {
            if case .op(let o) = peek, ["==", "!=", "<", "<=", ">", ">="].contains(o) {
                i += 1
                ops.append((o, try parseMath1()))
            } else if accept(.name("in")) {
                ops.append(("in", try parseMath1()))
            } else if peek == .name("not"), i + 1 < tokens.count, tokens[i + 1].tok == .name("in") {
                i += 2
                ops.append(("notin", try parseMath1()))
            } else {
                break
            }
        }
        return ops.isEmpty ? e : .compare(e, ops)
    }

    mutating func parseMath1() throws -> JExpr {
        var e = try parseConcat()
        while case .op(let o) = peek, o == "+" || o == "-" {
            i += 1
            e = .binary(o, e, try parseConcat())
        }
        return e
    }

    mutating func parseConcat() throws -> JExpr {
        var e = try parseMath2()
        while accept(.op("~")) { e = .binary("~", e, try parseMath2()) }
        return e
    }

    mutating func parseMath2() throws -> JExpr {
        var e = try parsePow()
        while case .op(let o) = peek, ["*", "/", "//", "%"].contains(o) {
            i += 1
            e = .binary(o, e, try parsePow())
        }
        return e
    }

    mutating func parsePow() throws -> JExpr {
        var e = try parseUnary()
        while accept(.op("**")) { e = .binary("**", e, try parseUnary()) }
        return e
    }

    mutating func parseUnary() throws -> JExpr {
        if case .op(let o) = peek, o == "-" || o == "+" {
            i += 1
            return try parseFilters(.unary(o, try parseUnary(noFilter: true)))
        }
        return try parseUnary(noFilter: false)
    }

    mutating func parseUnary(noFilter: Bool) throws -> JExpr {
        let e = try parsePostfix(try parsePrimary())
        return noFilter ? e : try parseFilters(e)
    }

    mutating func parseFilters(_ start: JExpr) throws -> JExpr {
        var e = start
        while true {
            if accept(.op("|")) {
                guard case .name(var name) = next() else { throw fail("expected a filter name") }
                while accept(.op(".")) {
                    guard case .name(let n) = next() else { throw fail("expected a filter name") }
                    name += "." + n
                }
                var args: [JExpr] = [], kwargs: [(String, JExpr)] = []
                if peek == .op("(") { (args, kwargs) = try parseArgs() }
                e = .filter(e, name, args, kwargs)
            } else if accept(.name("is")) {
                let negated = accept(.name("not"))
                guard case .name(let name) = next() else { throw fail("expected a test name") }
                var args: [JExpr] = []
                if peek == .op("(") {
                    args = try parseArgs().0
                } else if let t = peek, startsArgument(t) {
                    args = [try parsePostfix(try parsePrimary())]
                }
                e = .test(e, name, args, negated: negated)
            } else {
                return e
            }
        }
    }

    func startsArgument(_ t: JTok) -> Bool {
        switch t {
        case .string, .int, .float: return true
        case .name(let n): return !["and", "or", "else", "if", "in", "not", "is"].contains(n)
        default: return false
        }
    }

    mutating func parseArgs() throws -> ([JExpr], [(String, JExpr)]) {
        try expect(.op("("))
        var args: [JExpr] = [], kwargs: [(String, JExpr)] = []
        if accept(.op(")")) { return (args, kwargs) }
        repeat {
            if peek == .op(")") { break }
            if case .name(let n) = peek, i + 1 < tokens.count, tokens[i + 1].tok == .op("=") {
                i += 2
                kwargs.append((n, try parseCondition(noIf: false)))
            } else {
                args.append(try parseCondition(noIf: false))
            }
        } while accept(.op(","))
        try expect(.op(")"))
        return (args, kwargs)
    }

    mutating func parsePrimary() throws -> JExpr {
        guard let t = next() else { throw fail("unexpected end of expression") }
        switch t {
        case .string(var s):
            while case .string(let more) = peek { s += more; i += 1 }
            return .literal(.string(s))
        case .int(let n): return .literal(.int(n))
        case .float(let d): return .literal(.float(d))
        case .name(let n):
            switch n {
            case "true", "True": return .literal(.bool(true))
            case "false", "False": return .literal(.bool(false))
            case "none", "None": return .literal(.none)
            default: return .name(n)
            }
        case .op("("):
            if accept(.op(")")) { return .tuple([]) }
            let first = try parseCondition(noIf: false)
            if accept(.op(")")) { return first }
            var items = [first]
            while accept(.op(",")) {
                if peek == .op(")") { break }
                items.append(try parseCondition(noIf: false))
            }
            try expect(.op(")"))
            return .tuple(items)
        case .op("["):
            var items: [JExpr] = []
            if !accept(.op("]")) {
                repeat {
                    if peek == .op("]") { break }
                    items.append(try parseCondition(noIf: false))
                } while accept(.op(","))
                try expect(.op("]"))
            }
            return .list(items)
        case .op("{"):
            var items: [(JExpr, JExpr)] = []
            if !accept(.op("}")) {
                repeat {
                    if peek == .op("}") { break }
                    let k = try parseCondition(noIf: false)
                    try expect(.op(":"))
                    items.append((k, try parseCondition(noIf: false)))
                } while accept(.op(","))
                try expect(.op("}"))
            }
            return .dict(items)
        default:
            throw fail("unexpected \(t)")
        }
    }

    mutating func parsePostfix(_ start: JExpr) throws -> JExpr {
        var e = start
        while true {
            if accept(.op(".")) {
                switch next() {
                case .name(let a): e = .attr(e, a)
                case .int(let n): e = .item(e, .literal(.int(n)))
                default: throw fail("expected an attribute")
                }
            } else if accept(.op("[")) {
                var parts: [JExpr?] = [nil]
                var isSlice = false
                while peek != .op("]") {
                    if accept(.op(":")) {
                        isSlice = true
                        parts.append(nil)
                        continue
                    }
                    parts[parts.count - 1] = try parseCondition(noIf: false)
                }
                try expect(.op("]"))
                if isSlice {
                    while parts.count < 3 { parts.append(nil) }
                    e = .slice(e, parts[0], parts[1], parts[2])
                } else {
                    guard let index = parts[0] else { throw fail("empty subscript") }
                    e = .item(e, index)
                }
            } else if peek == .op("(") {
                let (args, kwargs) = try parseArgs()
                e = .call(e, args, kwargs)
            } else {
                return e
            }
        }
    }
}
