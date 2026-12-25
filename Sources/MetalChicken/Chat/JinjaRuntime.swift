import Foundation

// MARK: - Values

/// A template value, with Python semantics where templates rely on them
/// (truthiness, str(), ==, slicing, dict order).
indirect enum JValue {
    case undefined(String)
    case none
    case bool(Bool)
    case int(Int)
    case float(Double)
    case string(String)
    /// A string from the `data` filter: output as its own segment.
    case data(String)
    case list([JValue])
    /// A Python tuple: a list except in repr (items() pairs, (a, b)).
    case tuple([JValue])
    case dict(JDict)
    case namespace(JNamespace)
    case loop(JLoop)
    case macro(JMacro)
    case builtin(String)
    case method(JValue, String)

    /// From JSON-like Swift values (JSONSerialization output, literals).
    init(any v: Any) {
        switch v {
        case let j as JValue: self = j
        case is NSNull: self = .none
        case let b as Bool where !(v is NSNumber) || CFGetTypeID(v as CFTypeRef) == CFBooleanGetTypeID():
            self = .bool(b)
        case let n as NSNumber:
            if CFNumberIsFloatType(n) { self = .float(n.doubleValue) } else { self = .int(n.intValue) }
        case let i as Int: self = .int(i)
        case let d as Double: self = .float(d)
        case let f as Float: self = .float(Double(f))
        case let s as String: self = .string(s)
        case let a as [Any]: self = .list(a.map { JValue(any: $0) })
        case let o as JinjaObject: self = .dict(JDict(o.pairs.map { (.string($0.0), JValue(any: $0.1)) }))
        case let d as [String: Any]:
            self = .dict(JDict(d.keys.sorted().map { (.string($0), JValue(any: d[$0]!)) }))
        default: self = .string("\(v)")
        }
    }

    var sequence: [JValue]? {
        switch self {
        case .list(let l), .tuple(let l): l
        default: nil
        }
    }

    var isUndefined: Bool { if case .undefined = self { return true }; return false }

    var truthy: Bool {
        switch self {
        case .undefined, .none: false
        case .bool(let b): b
        case .int(let i): i != 0
        case .float(let d): d != 0
        case .string(let s), .data(let s): !s.isEmpty
        case .list(let l), .tuple(let l): !l.isEmpty
        case .dict(let d): !d.pairs.isEmpty
        default: true
        }
    }

    /// The text of a string value, if it is one.
    var text: String? {
        switch self {
        case .string(let s), .data(let s): s
        default: nil
        }
    }

    var number: Double? {
        switch self {
        case .int(let i): Double(i)
        case .float(let d): d
        case .bool(let b): b ? 1 : 0
        default: nil
        }
    }

    /// Python str().
    var str: String {
        switch self {
        case .undefined: ""
        case .string(let s), .data(let s): s
        default: repr
        }
    }

    /// Python repr() (str() for containers).
    var repr: String {
        switch self {
        case .undefined: ""
        case .none: "None"
        case .bool(let b): b ? "True" : "False"
        case .int(let i): String(i)
        case .float(let d): JValue.pythonFloat(d)
        case .string(let s), .data(let s): JValue.pythonRepr(s)
        case .list(let l): "[" + l.map(\.repr).joined(separator: ", ") + "]"
        case .tuple(let l): "(" + l.map(\.repr).joined(separator: ", ") + (l.count == 1 ? ",)" : ")")
        case .dict(let d): "{" + d.pairs.map { "\($0.0.repr): \($0.1.repr)" }.joined(separator: ", ") + "}"
        case .namespace: "<Namespace>"
        case .loop: "<LoopContext>"
        case .macro(let m): "<Macro '\(m.name)'>"
        case .builtin(let n): "<built-in function \(n)>"
        case .method(_, let n): "<built-in method \(n)>"
        }
    }

    static func pythonFloat(_ d: Double) -> String {
        if d.isNaN { return "nan" }
        if d.isInfinite { return d > 0 ? "inf" : "-inf" }
        if d == d.rounded(), abs(d) < 1e16 { return String(format: "%.1f", d) }
        var s = "\(d)"
        // Swift writes 1e-05 as Python does; it writes 1e+16 too.
        if s.hasSuffix(".0") { s.removeLast(2) }
        return s
    }

    static func pythonRepr(_ s: String) -> String {
        let quote: Character = s.contains("'") && !s.contains("\"") ? "\"" : "'"
        var out = String(quote)
        for u in s.unicodeScalars {
            switch u {
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            default:
                if Character(u) == quote { out += "\\\(quote)" }
                else if u.value < 0x20 || u.value == 0x7F { out += String(format: "\\x%02x", u.value) }
                else { out.unicodeScalars.append(u) }
            }
        }
        out.append(quote)
        return out
    }

    /// The items of an iterable value (dicts: keys; strings: characters).
    func items() throws -> [JValue] {
        switch self {
        case .list(let l), .tuple(let l): return l
        case .dict(let d): return d.pairs.map(\.0)
        case .string(let s), .data(let s): return s.map { .string(String($0)) }
        case .undefined: return []
        default: throw JinjaError.render("\(repr) is not iterable")
        }
    }
}

/// Insertion-ordered dictionary (Python dict order).
struct JDict {
    var pairs: [(JValue, JValue)]
    init(_ pairs: [(JValue, JValue)]) { self.pairs = pairs }

    subscript(key: JValue) -> JValue? {
        pairs.first { jEqual($0.0, key) }?.1
    }

    mutating func set(_ key: JValue, _ value: JValue) {
        if let i = pairs.firstIndex(where: { jEqual($0.0, key) }) { pairs[i].1 = value } else { pairs.append((key, value)) }
    }
}

/// An ordered JSON object for template contexts (Swift dictionaries have no
/// order; `tojson` and `items()` follow this one's).
public struct JinjaObject: @unchecked Sendable {
    public var pairs: [(String, Any)]
    public init(_ pairs: [(String, Any)]) { self.pairs = pairs }

    /// The value for `key` (the last, if repeated: parse keeps one).
    public subscript(_ key: String) -> Any? { pairs.last { $0.0 == key }?.1 }

    /// A copy with `key` set (in place if present, else appended).
    public func setting(_ key: String, _ value: Any) -> JinjaObject {
        var o = self
        if let i = o.pairs.firstIndex(where: { $0.0 == key }) { o.pairs[i].1 = value } else { o.pairs.append((key, value)) }
        return o
    }

    /// Parses JSON keeping object key order.
    public static func parse(_ data: Data) throws -> Any {
        var p = OrderedJSON(Array(data))
        let v = try p.value()
        p.skipSpace()
        guard p.i == p.b.count else { throw JinjaError.render("trailing characters in JSON") }
        return v
    }
}

final class JNamespace {
    var attrs: JDict
    init(_ attrs: JDict) { self.attrs = attrs }
}

final class JLoop {
    let index0: Int, length: Int
    let previous: JValue?, nextItem: JValue?
    init(index0: Int, length: Int, previous: JValue?, next: JValue?) {
        self.index0 = index0
        self.length = length
        self.previous = previous
        self.nextItem = next
    }
}

final class JMacro {
    let name: String
    let params: [(String, JExpr?)]
    let body: [JNode]
    init(name: String, params: [(String, JExpr?)], body: [JNode]) {
        self.name = name
        self.params = params
        self.body = body
    }
}

func jEqual(_ a: JValue, _ b: JValue) -> Bool {
    switch (a, b) {
    case (.none, .none), (.undefined, .undefined): return true
    case (.list(let x), .list(let y)), (.tuple(let x), .tuple(let y)): return x.count == y.count && zip(x, y).allSatisfy { jEqual($0, $1) }
    case (.dict(let x), .dict(let y)):
        return x.pairs.count == y.pairs.count && x.pairs.allSatisfy { p in y[p.0].map { jEqual($0, p.1) } ?? false }
    default:
        if let s = a.text, let t = b.text { return s == t }
        if let x = a.number, let y = b.number { return x == y }
        return false
    }
}

// MARK: - Scopes and output

struct JScope {
    var frames: [[String: JValue]] = [[:]]

    func get(_ name: String) -> JValue {
        for f in frames.reversed() { if let v = f[name] { return v } }
        switch name {
        case "raise_exception", "strftime_now", "namespace", "dict", "range": return .builtin(name)
        default: return .undefined(name)
        }
    }

    mutating func set(_ name: String, _ v: JValue) { frames[frames.count - 1][name] = v }
}

struct JOutput {
    var segments: [JinjaTemplate.Segment] = []

    mutating func append(_ text: String, special: Bool) {
        guard !text.isEmpty else { return }
        if special, let last = segments.last, last.allowSpecial {
            segments[segments.count - 1].text += text
        } else {
            segments.append(.init(text, allowSpecial: special))
        }
    }
}

enum JFlow { case normal, breakLoop, continueLoop }

// MARK: - Renderer

final class JRenderer {
    var out = JOutput()

    @discardableResult
    func render(_ nodes: [JNode], _ scope: inout JScope) throws -> JFlow {
        for n in nodes {
            switch n {
            case .text(let t):
                out.append(t, special: true)
            case .output(let e):
                let v = try eval(e, &scope)
                if case .data(let d) = v { out.append(d, special: false) } else { out.append(v.str, special: true) }
            case .ifs(let branches, let otherwise):
                var taken = false
                for (cond, body) in branches where try eval(cond, &scope).truthy {
                    taken = true
                    let f = try render(body, &scope)
                    if f != .normal { return f }
                    break
                }
                if !taken {
                    let f = try render(otherwise, &scope)
                    if f != .normal { return f }
                }
            case .forLoop(let targets, let iterExpr, let filter, let body, let otherwise):
                var items = try eval(iterExpr, &scope).items()
                if let filter {
                    items = try items.filter { item in
                        scope.frames.append([:])
                        defer { scope.frames.removeLast() }
                        try bind(targets, item, &scope)
                        return try eval(filter, &scope).truthy
                    }
                }
                if items.isEmpty {
                    let f = try render(otherwise, &scope)
                    if f != .normal { return f }
                    continue
                }
                for (k, item) in items.enumerated() {
                    scope.frames.append([:])
                    try bind(targets, item, &scope)
                    scope.set("loop", .loop(JLoop(index0: k, length: items.count, previous: k > 0 ? items[k - 1] : nil,
                                                  next: k + 1 < items.count ? items[k + 1] : nil)))
                    let f = try render(body, &scope)
                    scope.frames.removeLast()
                    if f == .breakLoop { break }
                }
            case .set(let targets, let valueExpr):
                let v = try eval(valueExpr, &scope)
                if targets.count == 1 {
                    try assign(targets[0], v, &scope)
                } else {
                    var values = try v.items()
                    if values.count == 1, let inner = values[0].sequence { values = inner }
                    guard values.count == targets.count else {
                        throw JinjaError.render("cannot unpack \(values.count) values into \(targets.count)")
                    }
                    for (t, x) in zip(targets, values) { try assign(t, x, &scope) }
                }
            case .setBlock(let name, let body):
                scope.set(name, .string(try capture(body, &scope)))
            case .macro(let name, let params, let body):
                scope.set(name, .macro(JMacro(name: name, params: params, body: body)))
            case .breakLoop: return .breakLoop
            case .continueLoop: return .continueLoop
            }
        }
        return .normal
    }

    /// Renders nodes to a plain string (data segments lose their mark).
    func capture(_ nodes: [JNode], _ scope: inout JScope) throws -> String {
        let saved = out
        out = JOutput()
        defer { out = saved }
        try render(nodes, &scope)
        return out.segments.map(\.text).joined()
    }

    func bind(_ targets: [String], _ item: JValue, _ scope: inout JScope) throws {
        if targets.count == 1 { scope.set(targets[0], item); return }
        let parts = try item.items()
        guard parts.count == targets.count else {
            throw JinjaError.render("cannot unpack \(parts.count) values into \(targets.count)")
        }
        for (t, p) in zip(targets, parts) { scope.set(t, p) }
    }

    func assign(_ target: JExpr, _ v: JValue, _ scope: inout JScope) throws {
        switch target {
        case .name(let n): scope.set(n, v)
        case .attr(let base, let a):
            guard case .namespace(let ns) = try eval(base, &scope) else {
                throw JinjaError.render("can only set attributes of a namespace")
            }
            guard !a.hasPrefix("_") else { throw JinjaError.render("namespace attributes cannot start with _") }
            ns.attrs.set(.string(a), v)
        default: throw JinjaError.render("bad assignment target")
        }
    }

    // MARK: Expressions

    func eval(_ e: JExpr, _ scope: inout JScope) throws -> JValue {
        switch e {
        case .literal(let l):
            switch l {
            case .none: return .none
            case .bool(let b): return .bool(b)
            case .int(let i): return .int(i)
            case .float(let d): return .float(d)
            case .string(let s): return .string(s)
            }
        case .name(let n): return scope.get(n)
        case .list(let items): return .list(try items.map { try eval($0, &scope) })
        case .tuple(let items): return .tuple(try items.map { try eval($0, &scope) })
        case .dict(let items):
            return .dict(JDict(try items.map { (try eval($0.0, &scope), try eval($0.1, &scope)) }))
        case .attr(let base, let name): return try attribute(try eval(base, &scope), name)
        case .item(let base, let index): return try subscriptValue(try eval(base, &scope), try eval(index, &scope))
        case .slice(let base, let a, let b, let c):
            return try slice(try eval(base, &scope), try a.map { try eval($0, &scope) },
                             try b.map { try eval($0, &scope) }, try c.map { try eval($0, &scope) })
        case .call(let fn, let args, let kwargs):
            let f = try eval(fn, &scope)
            let a = try args.map { try eval($0, &scope) }
            let k = try kwargs.map { ($0.0, try eval($0.1, &scope)) }
            return try call(f, a, k, &scope)
        case .filter(let base, let name, let args, let kwargs):
            let v = try eval(base, &scope)
            let a = try args.map { try eval($0, &scope) }
            let k = try kwargs.map { ($0.0, try eval($0.1, &scope)) }
            return try filter(name, v, a, k, &scope)
        case .test(let base, let name, let args, let negated):
            let r = try test(name, try eval(base, &scope), try args.map { try eval($0, &scope) })
            return .bool(r != negated)
        case .unary(let op, let x):
            let v = try eval(x, &scope)
            switch (op, v) {
            case ("-", .int(let i)): return .int(-i)
            case ("-", .float(let d)): return .float(-d)
            case ("+", .int), ("+", .float): return v
            default: throw JinjaError.render("bad operand for unary \(op): \(v.repr)")
            }
        case .binary(let op, let x, let y): return try binary(op, try eval(x, &scope), try eval(y, &scope))
        case .and(let x, let y):
            let a = try eval(x, &scope)
            return a.truthy ? try eval(y, &scope) : a
        case .or(let x, let y):
            let a = try eval(x, &scope)
            return a.truthy ? a : try eval(y, &scope)
        case .not(let x): return .bool(!(try eval(x, &scope).truthy))
        case .compare(let first, let ops):
            var left = try eval(first, &scope)
            for (op, rhs) in ops {
                let right = try eval(rhs, &scope)
                guard try compare(op, left, right) else { return .bool(false) }
                left = right
            }
            return .bool(true)
        case .condition(let then, let cond, let otherwise):
            if try eval(cond, &scope).truthy { return try eval(then, &scope) }
            return try otherwise.map { try eval($0, &scope) } ?? .undefined("")
        }
    }

    func compare(_ op: String, _ a: JValue, _ b: JValue) throws -> Bool {
        switch op {
        case "==": return jEqual(a, b)
        case "!=": return !jEqual(a, b)
        case "in": return try contains(b, a)
        case "notin": return !(try contains(b, a))
        default:
            let ordered: Int
            if let x = a.number, let y = b.number { ordered = x < y ? -1 : x > y ? 1 : 0 }
            else if let s = a.text, let t = b.text {
                ordered = s.unicodeScalars.lexicographicallyPrecedes(t.unicodeScalars) ? -1 : s == t ? 0 : 1
            } else { throw JinjaError.render("cannot compare \(a.repr) and \(b.repr)") }
            switch op {
            case "<": return ordered < 0
            case "<=": return ordered <= 0
            case ">": return ordered > 0
            default: return ordered >= 0
            }
        }
    }

    func contains(_ container: JValue, _ item: JValue) throws -> Bool {
        switch container {
        case .string(let s), .data(let s):
            guard let t = item.text else { throw JinjaError.render("'in <string>' requires a string") }
            return t.isEmpty || s.contains(t)
        case .list(let l), .tuple(let l): return l.contains { jEqual($0, item) }
        case .dict(let d): return d[item] != nil
        case .undefined: return false
        default: throw JinjaError.render("argument of type \(container.repr) is not iterable")
        }
    }

    func binary(_ op: String, _ a: JValue, _ b: JValue) throws -> JValue {
        if op == "~" { return .string(a.str + b.str) }
        switch (op, a, b) {
        case ("+", .list(let x), .list(let y)): return .list(x + y)
        case ("+", .tuple(let x), .tuple(let y)): return .tuple(x + y)
        case ("*", _, .int(let n)) where a.text != nil: return .string(String(repeating: a.text!, count: max(0, n)))
        case ("*", .list(let l), .int(let n)): return .list(Array(repeating: l, count: max(0, n)).flatMap { $0 })
        default: break
        }
        if op == "+", let s = a.text, let t = b.text { return .string(s + t) }
        if case .int(let x) = a.asIntIfBool, case .int(let y) = b.asIntIfBool {
            switch op {
            case "+": return .int(x + y)
            case "-": return .int(x - y)
            case "*": return .int(x * y)
            case "/": guard y != 0 else { throw JinjaError.render("division by zero") }; return .float(Double(x) / Double(y))
            case "//":
                guard y != 0 else { throw JinjaError.render("division by zero") }
                return .int(Int((Double(x) / Double(y)).rounded(.down)))
            case "%":
                guard y != 0 else { throw JinjaError.render("modulo by zero") }
                return .int(((x % y) + y) % y)
            case "**": return y >= 0 ? .int(Int(pow(Double(x), Double(y)))) : .float(pow(Double(x), Double(y)))
            default: break
            }
        }
        if let x = a.number, let y = b.number {
            switch op {
            case "+": return .float(x + y)
            case "-": return .float(x - y)
            case "*": return .float(x * y)
            case "/": guard y != 0 else { throw JinjaError.render("division by zero") }; return .float(x / y)
            case "//": guard y != 0 else { throw JinjaError.render("division by zero") }; return .float((x / y).rounded(.down))
            case "%": guard y != 0 else { throw JinjaError.render("modulo by zero") }; return .float(x - y * (x / y).rounded(.down))
            case "**": return .float(pow(x, y))
            default: break
            }
        }
        throw JinjaError.render("unsupported operand for \(op): \(a.repr) and \(b.repr)")
    }

    func attribute(_ v: JValue, _ name: String) throws -> JValue {
        switch v {
        case .undefined(let n): throw JinjaError.render("'\(n)' is undefined")
        case .dict(let d):
            if ["items", "keys", "values", "get"].contains(name) { return .method(v, name) }
            return d[.string(name)] ?? .undefined(name)
        case .string, .data:
            return Self.stringMethods.contains(name) ? .method(v, name) : .undefined(name)
        case .namespace(let ns): return ns.attrs[.string(name)] ?? .undefined(name)
        case .loop(let l):
            switch name {
            case "index": return .int(l.index0 + 1)
            case "index0": return .int(l.index0)
            case "revindex": return .int(l.length - l.index0)
            case "revindex0": return .int(l.length - l.index0 - 1)
            case "first": return .bool(l.index0 == 0)
            case "last": return .bool(l.index0 == l.length - 1)
            case "length": return .int(l.length)
            case "previtem": return l.previous ?? .undefined(name)
            case "nextitem": return l.nextItem ?? .undefined(name)
            case "cycle": return .method(v, name)
            default: return .undefined(name)
            }
        default: return .undefined(name)
        }
    }

    static let stringMethods: Set<String> = [
        "strip", "lstrip", "rstrip", "startswith", "endswith", "split", "rsplit", "upper", "lower", "title",
        "capitalize", "replace", "find", "rfind", "count", "join", "splitlines", "isdigit", "isalpha", "isspace",
        "removeprefix", "removesuffix",
    ]

    func subscriptValue(_ v: JValue, _ index: JValue) throws -> JValue {
        switch v {
        case .undefined(let n): throw JinjaError.render("'\(n)' is undefined")
        case .list(let l), .tuple(let l):
            guard case .int(var i) = index.asIntIfBool else { return .undefined("") }
            if i < 0 { i += l.count }
            return i >= 0 && i < l.count ? l[i] : .undefined("")
        case .string(let s), .data(let s):
            guard case .int(var i) = index.asIntIfBool else { return .undefined("") }
            let u = Array(s.unicodeScalars)
            if i < 0 { i += u.count }
            return i >= 0 && i < u.count ? .string(String(u[i])) : .undefined("")
        case .dict(let d):
            if let x = d[index] { return x }
            if let n = index.text { return try attribute(v, n) }
            return .undefined("")
        case .namespace, .loop:
            if let n = index.text { return try attribute(v, n) }
            return .undefined("")
        default: return .undefined("")
        }
    }

    func slice(_ v: JValue, _ a: JValue?, _ b: JValue?, _ c: JValue?) throws -> JValue {
        func int(_ x: JValue?) throws -> Int? {
            guard let x, !(x.isUndefined), !(jEqual(x, .none)) else { return nil }
            guard case .int(let i) = x.asIntIfBool else { throw JinjaError.render("slice indices must be integers") }
            return i
        }
        let step = try int(c) ?? 1
        guard step != 0 else { throw JinjaError.render("slice step cannot be zero") }
        func indices(_ n: Int) throws -> [Int] {
            func clamp(_ x: Int?, _ def: Int) -> Int {
                guard var x else { return def }
                if x < 0 { x += n }
                return step > 0 ? min(max(x, 0), n) : min(max(x, -1), n - 1)
            }
            let start = clamp(try int(a), step > 0 ? 0 : n - 1)
            let stop = clamp(try int(b), step > 0 ? n : -1)
            return Array(stride(from: start, to: stop, by: step))
        }
        switch v {
        case .list(let l): return .list(try indices(l.count).map { l[$0] })
        case .tuple(let l): return .tuple(try indices(l.count).map { l[$0] })
        case .string(let s), .data(let s):
            let u = Array(s.unicodeScalars)
            var r = String.UnicodeScalarView()
            for i in try indices(u.count) { r.append(u[i]) }
            return .string(String(r))
        case .undefined(let n): throw JinjaError.render("'\(n)' is undefined")
        default: throw JinjaError.render("\(v.repr) cannot be sliced")
        }
    }

    // MARK: Calls

    func kw(_ k: [(String, JValue)], _ name: String) -> JValue? { k.first { $0.0 == name }?.1 }

    func call(_ f: JValue, _ a: [JValue], _ k: [(String, JValue)], _ scope: inout JScope) throws -> JValue {
        switch f {
        case .builtin(let name):
            switch name {
            case "raise_exception": throw JinjaError.raised(a.first?.str ?? "")
            case "strftime_now":
                guard let fmt = a.first?.text else { throw JinjaError.render("strftime_now needs a format") }
                var t = time(nil)
                var tm = tm()
                localtime_r(&t, &tm)
                var buf = [Int8](repeating: 0, count: 256)
                let n = strftime(&buf, buf.count, fmt, &tm)
                return .string(String(decoding: buf[0..<n].map { UInt8(bitPattern: $0) }, as: UTF8.self))
            case "namespace", "dict":
                var d = JDict([])
                if let first = a.first {
                    guard case .dict(let base) = first else { throw JinjaError.render("\(name)() takes a mapping") }
                    d = base
                }
                for (key, v) in k { d.set(.string(key), v) }
                if name == "namespace" {
                    for (key, _) in d.pairs where key.text?.hasPrefix("_") ?? false {
                        throw JinjaError.render("namespace attributes cannot start with _")
                    }
                    return .namespace(JNamespace(d))
                }
                return .dict(d)
            case "range":
                let n = try a.map { v -> Int in
                    guard case .int(let i) = v.asIntIfBool else { throw JinjaError.render("range() takes integers") }
                    return i
                }
                let (start, stop, step) = n.count == 1 ? (0, n[0], 1) : (n[0], n[1], n.count > 2 ? n[2] : 1)
                guard step != 0 else { throw JinjaError.render("range() step cannot be zero") }
                return .list(stride(from: start, to: stop, by: step).map { .int($0) })
            default: throw JinjaError.render("unknown function \(name)")
            }
        case .macro(let m):
            var s = JScope(frames: [scope.frames[0], [:]])
            for (i, (p, def)) in m.params.enumerated() {
                if i < a.count { s.set(p, a[i]) }
                else if let v = kw(k, p) { s.set(p, v) }
                else if let def { s.set(p, try eval(def, &s)) }
                else { s.set(p, .undefined(p)) }
            }
            s.set(m.name, f)
            return .string(try capture(m.body, &s))
        case .method(let base, let name): return try method(base, name, a, k)
        case .undefined(let n): throw JinjaError.render("'\(n)' is undefined")
        default: throw JinjaError.render("\(f.repr) is not callable")
        }
    }

    static func isPythonSpace(_ u: Unicode.Scalar) -> Bool {
        u.properties.isWhitespace || (0x1C...0x1F).contains(u.value)
    }

    static func strip(_ s: String, _ chars: String?, left: Bool, right: Bool) -> String {
        let set = chars.map { Set($0.unicodeScalars) }
        let drop = { (u: Unicode.Scalar) in set.map { $0.contains(u) } ?? isPythonSpace(u) }
        var u = Array(s.unicodeScalars)[...]
        if left { while let f = u.first, drop(f) { u.removeFirst() } }
        if right { while let l = u.last, drop(l) { u.removeLast() } }
        var v = String.UnicodeScalarView()
        v.append(contentsOf: u)
        return String(v)
    }

    func method(_ base: JValue, _ name: String, _ a: [JValue], _ k: [(String, JValue)]) throws -> JValue {
        if case .loop(let l) = base, name == "cycle" {
            guard !a.isEmpty else { return .none }
            return a[l.index0 % a.count]
        }
        if case .dict(let d) = base {
            switch name {
            case "items": return .list(d.pairs.map { .tuple([$0.0, $0.1]) })
            case "keys": return .list(d.pairs.map(\.0))
            case "values": return .list(d.pairs.map(\.1))
            default:   // get
                guard let key = a.first else { throw JinjaError.render("get() needs a key") }
                return d[key] ?? (a.count > 1 ? a[1] : kw(k, "default") ?? .none)
            }
        }
        guard let s = base.text else { throw JinjaError.render("no method \(name)") }
        let arg = a.first?.text
        switch name {
        case "strip": return .string(Self.strip(s, arg, left: true, right: true))
        case "lstrip": return .string(Self.strip(s, arg, left: true, right: false))
        case "rstrip": return .string(Self.strip(s, arg, left: false, right: true))
        case "startswith", "endswith":
            let options: [String]
            if let l = a.first?.sequence { options = l.compactMap(\.text) } else { options = arg.map { [$0] } ?? [] }
            return .bool(options.contains { name == "startswith" ? s.unicodeScalars.starts(with: $0.unicodeScalars)
                                                                 : s.unicodeScalars.reversed().starts(with: $0.unicodeScalars.reversed()) })
        case "upper": return .string(s.uppercased())
        case "lower": return .string(s.lowercased())
        case "title": return .string(s.capitalized)
        case "capitalize": return .string(s.prefix(1).uppercased() + s.dropFirst().lowercased())
        case "removeprefix": return .string(arg.map { s.hasPrefix($0) ? String(s.dropFirst($0.count)) : s } ?? s)
        case "removesuffix": return .string(arg.map { s.hasSuffix($0) ? String(s.dropLast($0.count)) : s } ?? s)
        case "replace":
            guard a.count >= 2, let old = a[0].text, let new = a[1].text else { throw JinjaError.render("replace(old, new)") }
            if a.count > 2, case .int(let n) = a[2], n >= 0 {
                var r = s, done = 0, from = r.startIndex
                while done < n, let range = r.range(of: old, range: from..<r.endIndex) {
                    r.replaceSubrange(range, with: new)
                    from = r.index(range.lowerBound, offsetBy: new.count)
                    done += 1
                }
                return .string(r)
            }
            return .string(s.replacingOccurrences(of: old, with: new))
        case "split", "rsplit":
            let maxSplit: Int
            if a.count > 1, case .int(let n) = a[1] { maxSplit = n }
            else if case .int(let n)? = kw(k, "maxsplit") { maxSplit = n } else { maxSplit = -1 }
            let sep = arg ?? kw(k, "sep")?.text
            var parts: [String]
            if let sep {
                guard !sep.isEmpty else { throw JinjaError.render("empty separator") }
                parts = s.components(separatedBy: sep)
                if maxSplit >= 0, parts.count > maxSplit + 1 {
                    if name == "split" {
                        parts = Array(parts[..<maxSplit]) + [parts[maxSplit...].joined(separator: sep)]
                    } else {
                        let keep = parts.count - maxSplit
                        parts = [parts[..<keep].joined(separator: sep)] + Array(parts[keep...])
                    }
                }
            } else {
                parts = s.unicodeScalars.split(whereSeparator: Self.isPythonSpace).map { String(String.UnicodeScalarView($0)) }
                if maxSplit >= 0, parts.count > maxSplit + 1 {
                    throw JinjaError.render("split() with maxsplit and no separator is not supported")
                }
            }
            return .list(parts.map { .string($0) })
        case "splitlines": return .list(s.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map { .string(String($0)) })
        case "find", "rfind":
            guard let t = arg else { throw JinjaError.render("\(name)() needs a string") }
            let u = Array(s.unicodeScalars), v = Array(t.unicodeScalars)
            let starts = name == "find" ? Array(0...max(0, u.count - v.count)) : Array((0...max(0, u.count - v.count)).reversed())
            for i in starts where i + v.count <= u.count && Array(u[i..<(i + v.count)]) == v { return .int(i) }
            return .int(-1)
        case "count":
            guard let t = arg, !t.isEmpty else { throw JinjaError.render("count() needs a string") }
            return .int(s.components(separatedBy: t).count - 1)
        case "join":
            guard let items = try a.first?.items() else { throw JinjaError.render("join() needs a list") }
            return .string(items.map(\.str).joined(separator: s))
        case "isdigit": return .bool(!s.isEmpty && s.allSatisfy(\.isNumber))
        case "isalpha": return .bool(!s.isEmpty && s.allSatisfy(\.isLetter))
        case "isspace": return .bool(!s.isEmpty && s.unicodeScalars.allSatisfy(Self.isPythonSpace))
        default: throw JinjaError.render("no string method \(name)")
        }
    }

    // MARK: Filters and tests

    func filter(_ name: String, _ v: JValue, _ a: [JValue], _ k: [(String, JValue)],
                _ scope: inout JScope) throws -> JValue {
        func arg(_ i: Int, _ key: String) -> JValue? { i < a.count ? a[i] : kw(k, key) }
        switch name {
        case "data": return .data(v.str)
        case "safe", "string": return name == "safe" ? v : .string(v.str)
        case "default", "d":
            let boolean = arg(1, "boolean")?.truthy ?? false
            return v.isUndefined || (boolean && !v.truthy) ? (arg(0, "default_value") ?? .string("")) : v
        case "length", "count":
            switch v {
            case .string(let s), .data(let s): return .int(s.unicodeScalars.count)
            case .list(let l), .tuple(let l): return .int(l.count)
            case .dict(let d): return .int(d.pairs.count)
            case .undefined: return .int(0)
            default: throw JinjaError.render("object has no length")
            }
        case "lower": return .string(v.str.lowercased())
        case "upper": return .string(v.str.uppercased())
        case "title": return .string(v.str.capitalized)
        case "capitalize": return try method(.string(v.str), "capitalize", [], [])
        case "trim": return .string(Self.strip(v.str, arg(0, "chars")?.text, left: true, right: true))
        case "replace": return try method(.string(v.str), "replace", a, k)
        case "int":
            if case .int = v { return v }
            if let d = v.number { return .int(Int(d)) }
            return .int(Int(v.str.trimmingCharacters(in: .whitespaces)) ?? (arg(0, "default")?.number.map { Int($0) } ?? 0))
        case "float":
            if let d = v.number { return .float(d) }
            return .float(Double(v.str.trimmingCharacters(in: .whitespaces)) ?? arg(0, "default")?.number ?? 0)
        case "abs":
            if case .int(let i) = v { return .int(abs(i)) }
            guard let d = v.number else { throw JinjaError.render("abs() needs a number") }
            return .float(abs(d))
        case "join":
            var items = try v.items()
            if let attr = arg(1, "attribute")?.text { items = try items.map { try attribute($0, attr) } }
            return .string(items.map(\.str).joined(separator: arg(0, "d")?.str ?? ""))
        case "first": return try v.items().first ?? .undefined("first")
        case "last": return try v.items().last ?? .undefined("last")
        case "list": return .list(try v.items())
        case "reverse":
            if let s = v.text { return .string(String(s.reversed())) }
            return .list(try v.items().reversed())
        case "unique":
            var seen: [JValue] = []
            for x in try v.items() where !seen.contains(where: { jEqual($0, x) }) { seen.append(x) }
            return .list(seen)
        case "sort":
            let reverse = arg(0, "reverse")?.truthy ?? false
            let attr = arg(2, "attribute")?.text
            let items = try v.items()
            let keys = try items.map { x in try attr.map { a in try attribute(x, a) } ?? x }
            var order = Array(items.indices)
            var failure: Error? = nil
            // Stable, as Python's sorted: ties keep their order.
            order.sort { i, j in
                do {
                    if try compare(reverse ? ">" : "<", keys[i], keys[j]) { return true }
                    let after = try compare(reverse ? ">" : "<", keys[j], keys[i])
                    return !after && i < j
                } catch { failure = error; return false }
            }
            if let failure { throw failure }
            return .list(order.map { items[$0] })
        case "items":
            guard case .dict(let d) = v else { return .list([]) }
            return .list(d.pairs.map { .tuple([$0.0, $0.1]) })
        case "dictsort":
            guard case .dict(let d) = v else { throw JinjaError.render("dictsort needs a mapping") }
            return .list(d.pairs.sorted { $0.0.str < $1.0.str }.map { .tuple([$0.0, $0.1]) })
        case "map":
            let items = try v.items()
            if let attr = kw(k, "attribute")?.text {
                return .list(try items.map { x in
                    let r = try attribute(x, attr)
                    return r.isUndefined ? (kw(k, "default") ?? r) : r
                })
            }
            guard let f = a.first?.text else { throw JinjaError.render("map() needs a filter or attribute") }
            return .list(try items.map { try filter(f, $0, Array(a.dropFirst()), [], &scope) })
        case "select", "reject":
            let items = try v.items()
            return .list(try items.filter { x in
                let r = try a.first?.text.map { try test($0, x, Array(a.dropFirst())) } ?? x.truthy
                return r == (name == "select")
            })
        case "selectattr", "rejectattr":
            guard let attr = a.first?.text else { throw JinjaError.render("\(name) needs an attribute") }
            return .list(try v.items().filter { x in
                let value = try attribute(x, attr)
                let r = try a.count > 1 ? test(a[1].str, value, Array(a.dropFirst(2))) : value.truthy
                return r == (name == "selectattr")
            })
        case "tojson":
            let indent = arg(1, "indent").flatMap { v -> Int? in if case .int(let i) = v { return i }; return nil }
            var item = ", ", key = ": "
            if indent != nil { item = "," }
            if let seps = arg(2, "separators")?.sequence, seps.count == 2 { item = seps[0].str; key = seps[1].str }
            let sortKeys = arg(3, "sort_keys")?.truthy ?? false
            let ascii = arg(0, "ensure_ascii")?.truthy ?? false
            return .string(try Self.json(v, indent: indent, level: 0, item: item, key: key, sortKeys: sortKeys, ascii: ascii))
        case "indent":
            let width = arg(0, "width")
            let pad = width?.text ?? String(repeating: " ", count: width.flatMap { if case .int(let i) = $0 { return i }; return nil } ?? 4)
            let first = arg(1, "first")?.truthy ?? false, blank = arg(2, "blank")?.truthy ?? false
            let lines = v.str.components(separatedBy: "\n")
            return .string(lines.enumerated().map { i, l in
                (i == 0 && !first) || (l.isEmpty && !blank) ? l : pad + l
            }.joined(separator: "\n"))
        case "e", "escape":
            return .string(v.str.replacingOccurrences(of: "&", with: "&amp;").replacingOccurrences(of: "<", with: "&lt;")
                .replacingOccurrences(of: ">", with: "&gt;").replacingOccurrences(of: "\"", with: "&#34;")
                .replacingOccurrences(of: "'", with: "&#39;"))
        default: throw JinjaError.render("unknown filter \(name)")
        }
    }

    func test(_ name: String, _ v: JValue, _ a: [JValue]) throws -> Bool {
        switch name {
        case "defined": return !v.isUndefined
        case "undefined": return v.isUndefined
        case "none": if case .none = v { return true }; return false
        case "string": return v.text != nil
        case "number": if case .int = v { return true }; if case .float = v { return true }; return false
        case "integer": if case .int = v { return true }; return false
        case "float": if case .float = v { return true }; return false
        case "boolean": if case .bool = v { return true }; return false
        case "true": if case .bool(true) = v { return true }; return false
        case "false": if case .bool(false) = v { return true }; return false
        case "mapping": if case .dict = v { return true }; return false
        case "sequence", "iterable":
            switch v {
            case .list, .tuple, .string, .data, .dict: return true
            default: return false
            }
        case "callable":
            switch v {
            case .macro, .builtin, .method: return true
            default: return false
            }
        case "even", "odd":
            guard case .int(let i) = v else { throw JinjaError.render("\(name) needs an integer") }
            return (i % 2 == 0) == (name == "even")
        case "divisibleby":
            guard case .int(let i) = v, case .int(let n)? = a.first, n != 0 else { throw JinjaError.render("divisibleby") }
            return i % n == 0
        case "equalto", "eq", "==", "sameas": return a.first.map { jEqual(v, $0) } ?? false
        case "ne", "!=": return !(a.first.map { jEqual(v, $0) } ?? false)
        case "lt", "<", "le", "<=", "gt", ">", "ge", ">=":
            let op = ["lt": "<", "le": "<=", "gt": ">", "ge": ">="][name] ?? name
            guard let b = a.first else { throw JinjaError.render("\(name) needs an argument") }
            return try compare(op, v, b)
        case "in": return try a.first.map { try contains($0, v) } ?? false
        case "lower": return v.text.map { $0 == $0.lowercased() } ?? false
        case "upper": return v.text.map { $0 == $0.uppercased() } ?? false
        default: throw JinjaError.render("unknown test \(name)")
        }
    }

    /// Python json.dumps (ensure_ascii as given, separators, indent).
    static func json(_ v: JValue, indent: Int?, level: Int, item: String, key: String, sortKeys: Bool,
                     ascii: Bool) throws -> String {
        func nl(_ l: Int) -> String { indent.map { "\n" + String(repeating: " ", count: $0 * l) } ?? "" }
        switch v {
        case .none: return "null"
        case .bool(let b): return b ? "true" : "false"
        case .int(let i): return String(i)
        case .float(let d):
            if d.isNaN { return "NaN" }
            if d.isInfinite { return d > 0 ? "Infinity" : "-Infinity" }
            return pythonFloatJSON(d)
        case .string(let s), .data(let s): return jsonString(s, ascii: ascii)
        case .list(let l), .tuple(let l):
            if l.isEmpty { return "[]" }
            let parts = try l.map { try json($0, indent: indent, level: level + 1, item: item, key: key, sortKeys: sortKeys, ascii: ascii) }
            return "[" + nl(level + 1) + parts.joined(separator: item + nl(level + 1)) + nl(level) + "]"
        case .dict(let d):
            if d.pairs.isEmpty { return "{}" }
            var pairs = d.pairs
            if sortKeys { pairs.sort { $0.0.str < $1.0.str } }
            let parts = try pairs.map { p -> String in
                let k: String
                switch p.0 {
                case .string(let s), .data(let s): k = s
                case .int(let i): k = String(i)
                case .bool(let b): k = b ? "true" : "false"
                case .none: k = "null"
                case .float(let d): k = pythonFloatJSON(d)
                default: throw JinjaError.render("keys must be str, int, float, bool or None")
                }
                return jsonString(k, ascii: ascii) + key
                    + (try json(p.1, indent: indent, level: level + 1, item: item, key: key, sortKeys: sortKeys, ascii: ascii))
            }
            return "{" + nl(level + 1) + parts.joined(separator: item + nl(level + 1)) + nl(level) + "}"
        case .namespace(let ns):
            return try json(.dict(ns.attrs), indent: indent, level: level, item: item, key: key, sortKeys: sortKeys, ascii: ascii)
        default: throw JinjaError.render("Object of type \(v.repr) is not JSON serializable")
        }
    }

    static func pythonFloatJSON(_ d: Double) -> String { JValue.pythonFloat(d) }

    static func jsonString(_ s: String, ascii: Bool) -> String {
        var out = "\""
        for u in s.unicodeScalars {
            switch u {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            case "\u{08}": out += "\\b"
            case "\u{0C}": out += "\\f"
            default:
                if u.value < 0x20 || (ascii && u.value > 0x7E) {
                    if u.value > 0xFFFF {
                        let v = u.value - 0x10000
                        out += String(format: "\\u%04x\\u%04x", 0xD800 + (v >> 10), 0xDC00 + (v & 0x3FF))
                    } else {
                        out += String(format: "\\u%04x", u.value)
                    }
                } else {
                    out.unicodeScalars.append(u)
                }
            }
        }
        return out + "\""
    }
}

extension JValue {
    var asIntIfBool: JValue {
        if case .bool(let b) = self { return .int(b ? 1 : 0) }
        return self
    }
}

// MARK: - Order-keeping JSON

/// A small JSON parser that keeps object key order (as Python's json does),
/// producing JinjaObject for objects.
struct OrderedJSON {
    let b: [UInt8]
    var i = 0
    init(_ b: [UInt8]) { self.b = b }

    mutating func skipSpace() { while i < b.count, [0x20, 0x09, 0x0A, 0x0D].contains(b[i]) { i += 1 } }

    mutating func value() throws -> Any {
        skipSpace()
        guard i < b.count else { throw JinjaError.render("unexpected end of JSON") }
        switch b[i] {
        case UInt8(ascii: "{"):
            i += 1
            var pairs: [(String, Any)] = []
            skipSpace()
            if i < b.count, b[i] == UInt8(ascii: "}") { i += 1; return JinjaObject(pairs) }
            while true {
                skipSpace()
                guard case let k as String = try value() else { throw JinjaError.render("JSON object keys must be strings") }
                skipSpace()
                guard i < b.count, b[i] == UInt8(ascii: ":") else { throw JinjaError.render("expected : in JSON") }
                i += 1
                let v = try value()
                if let j = pairs.firstIndex(where: { $0.0 == k }) { pairs[j].1 = v } else { pairs.append((k, v)) }
                skipSpace()
                guard i < b.count else { throw JinjaError.render("unexpected end of JSON") }
                if b[i] == UInt8(ascii: ",") { i += 1; continue }
                guard b[i] == UInt8(ascii: "}") else { throw JinjaError.render("expected } in JSON") }
                i += 1
                return JinjaObject(pairs)
            }
        case UInt8(ascii: "["):
            i += 1
            var items: [Any] = []
            skipSpace()
            if i < b.count, b[i] == UInt8(ascii: "]") { i += 1; return items }
            while true {
                items.append(try value())
                skipSpace()
                guard i < b.count else { throw JinjaError.render("unexpected end of JSON") }
                if b[i] == UInt8(ascii: ",") { i += 1; continue }
                guard b[i] == UInt8(ascii: "]") else { throw JinjaError.render("expected ] in JSON") }
                i += 1
                return items
            }
        case UInt8(ascii: "\""):
            // Find the string's end, then let JSONSerialization unescape it.
            var j = i + 1
            while j < b.count, b[j] != UInt8(ascii: "\"") { j += b[j] == UInt8(ascii: "\\") ? 2 : 1 }
            guard j < b.count else { throw JinjaError.render("unterminated JSON string") }
            let raw = Data(b[i...j])
            i = j + 1
            guard let s = try JSONSerialization.jsonObject(with: raw, options: [.fragmentsAllowed]) as? String else {
                throw JinjaError.render("bad JSON string")
            }
            return s
        default:
            var j = i
            while j < b.count, !",]} \t\r\n".utf8.contains(b[j]) { j += 1 }
            let token = String(decoding: b[i..<j], as: UTF8.self)
            i = j
            switch token {
            case "true": return true
            case "false": return false
            case "null": return NSNull()
            default:
                if let n = Int(token) { return n }
                if let d = Double(token) { return d }
                throw JinjaError.render("bad JSON value \(token)")
            }
        }
    }
}
