import Foundation

// Evaluates a recipe (Recipe.swift) against one config.json. Expressions
// are JSON: an object with a "$op" key is an operation whose other keys
// are its named arguments; a string "$name" is a named value (the
// recipe's "let", a binding made by "$map", or "$modelType" /
// "$wrapperModelType"); "@key" is the config's value at a key or dotted
// path (null if absent; as {"$config": key}); "$$x" and "@@x" are the
// literal strings "$x" and "@x"; anything else is
// a template whose members and elements are evaluated in turn. Named
// values are evaluated when first used (and once), so a recipe that
// extends another can replace one and every use sees it.
//
// Operations (arguments in brackets are a list):
//   config    key | [keys] (first present; dotted paths reach into
//             objects), type: int | number | bool | string | list | object
//             (another type counts as absent), default, required (absent
//             and no default, or a null one: missingField)
//   has       key: present in the config, null included
//   first     [values]: the first that is not null
//   if        condition, then, else (default null)
//   switch    value, cases {string: value} (or "$name" of a let holding
//             them; only the chosen case is evaluated), default,
//             unsupported (message for a value without a case)
//   add mul   [numbers]; sub div mod pow [a, b]; neg sqrt floor; min max [numbers]
//   eq ne     [a, b]; lt le gt ge [a, b] (numbers)
//   and or    [conditions] (in order, stopping early); not condition
//   range     n | [start, end]; map: list, as, index, to; len; at [list, i]
//             (null for a null list or an index outside it);
//             contains [list, value]; chars string; repeat [value, n]
//   nullIf    [value, x]: null when value == x
//   get       [value, dotted path]
//   concat    [values]: a string
//   list      value: null -> [], a list as is, else [value]
//   float     number rounded to single precision
//   require   condition, field (badField when false), value (returned)
//   unsupported message; bad field; missing field (raise ConfigError)
//   rope      dim, interleaved, phi3, parameters, theta: transformers'
//             rope conventions (rope_parameters / rope_scaling: default,
//             linear, YaRN, llama3, longrope)
//   quantization  the config's quantization_config, interpreted
//   yarnMscale    [scale, mscale]: YaRN's mscale

/// A mistake in a recipe itself (not in the model's config).
public struct RecipeError: Error, CustomStringConvertible, Equatable {
    public let recipe: String
    public let message: String
    public var description: String { "recipe \(recipe): \(message)" }
}

final class RecipeEvaluator {
    let recipe: Recipe
    let root: [String: Any]
    let outer: [String: Any]?
    private var memo: [String: RValue] = [:]
    private var evaluating: Set<String> = []
    private var scopes: [[String: RValue]] = []
    /// Top-level config keys the recipe looked at.
    private(set) var reads: Set<String> = []
    let builtins: [String: RValue]

    init(recipe: Recipe, root: [String: Any], outer: [String: Any]?, wrapperModelType: String?) {
        self.recipe = recipe
        self.root = root
        self.outer = outer
        builtins = ["modelType": RValue(root["model_type"]), "wrapperModelType": RValue(wrapperModelType)]
    }

    func fail(_ m: String) -> RecipeError { RecipeError(recipe: recipe.name, message: m) }

    // MARK: config access

    private func raw(_ path: String) -> RValue {
        let parts = path.split(separator: ".").map(String.init)
        guard let first = parts.first else { return .null }
        reads.insert(first)
        var v = RValue(root[first] ?? outer?[first])
        for k in parts.dropFirst() { v = v.at(path: k) }
        return v
    }

    private func typed(_ v: RValue, _ type: String?) throws -> RValue {
        guard let type, !v.isNull else { return v }
        switch (type, v) {
        case ("int", _): return v.int != nil ? v : .null
        case ("number", .num), ("bool", .bool), ("string", .str), ("list", .list), ("object", .obj): return v
        case ("number", _), ("bool", _), ("string", _), ("list", _), ("object", _): return .null
        default: throw fail("unknown config type '\(type)'")
        }
    }

    // MARK: named values

    func value(named name: String) throws -> RValue {
        for s in scopes.reversed() { if let v = s[name] { return v } }
        if let v = memo[name] { return v }
        if let e = recipe.lets[name] {
            guard !evaluating.contains(name) else { throw fail("'\(name)' depends on itself") }
            evaluating.insert(name)
            defer { evaluating.remove(name) }
            let v = try eval(e)
            memo[name] = v
            return v
        }
        if let v = builtins[name] { return v }
        throw fail("unknown name '$\(name)'")
    }

    // MARK: evaluation

    func eval(_ e: RValue) throws -> RValue {
        switch e {
        case .str(let s):
            if s.hasPrefix("$$") || s.hasPrefix("@@") { return .str(String(s.dropFirst())) }
            if s.hasPrefix("$") { return try value(named: String(s.dropFirst())) }
            if s.hasPrefix("@") { return raw(String(s.dropFirst())) }
            return e
        case .list(let a): return .list(try a.map(eval))
        case .obj(let o):
            let ops = o.keys.filter { $0.hasPrefix("$") }
            if ops.isEmpty { return .obj(try o.mapValues(eval)) }
            guard ops.count == 1 else { throw fail("an expression has one operation, got \(ops.sorted())") }
            return try apply(String(ops[0].dropFirst()), o[ops[0]]!, o)
        default: return e
        }
    }

    private func num(_ e: RValue, _ op: String) throws -> Double {
        let v = try eval(e)
        guard let d = v.number else { throw fail("$\(op) needs numbers, got \(v)") }
        return d
    }
    private func cond(_ e: RValue, _ op: String) throws -> Bool {
        let v = try eval(e)
        guard let b = v.truthy else { throw fail("$\(op) needs a boolean, got \(v)") }
        return b
    }
    private func list(_ e: RValue, _ op: String, count: Int? = nil) throws -> [RValue] {
        guard let a = e.items, count == nil || a.count == count! else {
            throw fail("$\(op) takes a list\(count.map { " of \($0)" } ?? "")")
        }
        return a
    }

    private func apply(_ op: String, _ arg: RValue, _ o: [String: RValue]) throws -> RValue {
        let allowed: Set<String> = Self.arguments[op] ?? []
        if let extra = o.keys.first(where: { !$0.hasPrefix("$") && !allowed.contains($0) }) {
            throw fail("$\(op) has no argument '\(extra)'")
        }
        switch op {
        case "config":
            let keys: [String]
            switch try eval(arg) {
            case .str(let s): keys = [s]
            case .list(let a): keys = try a.map { guard let s = $0.string else { throw fail("$config keys are strings") }; return s }
            default: throw fail("$config takes a key or a list of keys")
            }
            let type = o["type"]?.string
            for k in keys {
                let v = try typed(raw(k), type)
                if !v.isNull { return v }
                if o["required"] == .bool(true), !raw(k).isNull { throw ConfigError.badField(k) }
            }
            let d = try o["default"].map(eval) ?? .null
            if d.isNull, o["required"] == .bool(true) { throw ConfigError.missingField(keys[0]) }
            return d
        case "has":
            guard let k = arg.string else { throw fail("$has takes a key") }
            let parts = k.split(separator: ".").map(String.init)
            reads.insert(parts[0])
            guard parts.count > 1 else { return .bool(root[k] != nil || outer?[k] != nil) }
            return .bool(raw(parts.dropLast().joined(separator: ".")).members?[parts.last!] != nil)
        case "first":
            for x in try list(arg, op) { let v = try eval(x); if !v.isNull { return v } }
            return .null
        case "if":
            return try cond(arg, op) ? eval(o["then"] ?? .null) : eval(o["else"] ?? .null)
        case "switch":
            let v = try eval(arg)
            let key: String = v.string ?? v.description
            // Cases are not evaluated in advance: a "$name" names a let whose
            // (unevaluated) object holds them.
            var cases = o["cases"]
            if let s = cases?.string, s.hasPrefix("$"), let l = recipe.lets[String(s.dropFirst())] { cases = l }
            if let c = cases?.members?[key] { return try eval(c) }
            if let d = o["default"] { return try eval(d) }
            if let m = o["unsupported"] { throw ConfigError.unsupported("\(try eval(m)) '\(key)'") }
            throw fail("$switch: no case for '\(key)'")
        case "add": return .num(try list(arg, op).reduce(0) { $0 + (try num($1, op)) })
        case "mul": return .num(try list(arg, op).reduce(1) { $0 * (try num($1, op)) })
        case "sub", "div", "mod", "pow":
            let a = try list(arg, op, count: 2)
            let x = try num(a[0], op), y = try num(a[1], op)
            switch op {
            case "sub": return .num(x - y)
            case "div": return .num(x / y)
            case "mod": return .num(x.truncatingRemainder(dividingBy: y))
            default: return .num(pow(x, y))
            }
        case "neg": return .num(-(try num(arg, op)))
        case "sqrt": return .num(try num(arg, op).squareRoot())
        case "floor": return .num(try num(arg, op).rounded(.towardZero))
        case "min", "max":
            let v = try list(arg, op).map { try num($0, op) }
            guard let r = op == "min" ? v.min() : v.max() else { throw fail("$\(op) of nothing") }
            return .num(r)
        case "eq", "ne":
            let a = try list(arg, op, count: 2)
            let same = try eval(a[0]) == eval(a[1])
            return .bool(op == "eq" ? same : !same)
        case "lt", "le", "gt", "ge":
            let a = try list(arg, op, count: 2)
            let x = try num(a[0], op), y = try num(a[1], op)
            return .bool(["lt": x < y, "le": x <= y, "gt": x > y, "ge": x >= y][op]!)
        case "and":
            for x in try list(arg, op) where !(try cond(x, op)) { return .bool(false) }
            return .bool(true)
        case "or":
            for x in try list(arg, op) where try cond(x, op) { return .bool(true) }
            return .bool(false)
        case "not": return .bool(!(try cond(arg, op)))
        case "range":
            let (lo, hi): (Double, Double)
            if case .list(let a) = arg, a.count == 2 { (lo, hi) = (try num(a[0], op), try num(a[1], op)) } else { (lo, hi) = (0, try num(arg, op)) }
            guard lo <= hi else { return .list([]) }
            return .list(stride(from: lo, to: hi, by: 1).map { .num($0) })
        case "map":
            let items = try eval(arg)
            guard let a = items.items else { throw fail("$map over \(items), not a list") }
            guard let name = o["as"]?.string, let to = o["to"] else { throw fail("$map needs 'as' and 'to'") }
            let index = o["index"]?.string
            return .list(try a.enumerated().map { i, x in
                var scope = [name: x]
                if let index { scope[index] = .num(Double(i)) }
                scopes.append(scope)
                defer { scopes.removeLast() }
                return try eval(to)
            })
        case "len":
            let v = try eval(arg)
            guard let n = v.items?.count ?? v.string?.count else { throw fail("$len of \(v)") }
            return .num(Double(n))
        case "at":
            let a = try list(arg, op, count: 2)
            let l = try eval(a[0])
            if l.isNull { return .null }
            guard let items = l.items, let i = try eval(a[1]).int else { throw fail("$at needs a list and an index") }
            return i >= 0 && i < items.count ? items[i] : .null
        case "contains":
            let a = try list(arg, op, count: 2)
            let l = try eval(a[0]), x = try eval(a[1])
            return .bool(l.items?.contains(x) ?? false)
        case "chars":
            guard let s = try eval(arg).string else { throw fail("$chars of a non-string") }
            return .list(s.map { .str(String($0)) })
        case "repeat":
            let a = try list(arg, op, count: 2)
            let x = try eval(a[0])
            guard let n = try eval(a[1]).int, n >= 0 else { throw fail("$repeat needs a count") }
            return .list(Array(repeating: x, count: n))
        case "nullIf":
            let a = try list(arg, op, count: 2)
            let x = try eval(a[0])
            return x == (try eval(a[1])) ? .null : x
        case "get":
            let a = try list(arg, op, count: 2)
            guard let path = a[1].string else { throw fail("$get needs a path") }
            return try eval(a[0]).at(path: path)
        case "list":
            switch try eval(arg) {
            case .null: return .list([])
            case .list(let a): return .list(a)
            case let v: return .list([v])
            }
        case "concat": return .str(try list(arg, op).map { try eval($0).description }.joined())
        case "float": return .num(Double(Float(try num(arg, op))))
        case "require":
            guard let field = o["field"]?.string else { throw fail("$require needs 'field'") }
            guard try cond(arg, op) else { throw ConfigError.badField(field) }
            return try o["value"].map(eval) ?? .null
        case "unsupported": throw ConfigError.unsupported(try eval(arg).description)
        case "bad": throw ConfigError.badField(try eval(arg).description)
        case "missing": throw ConfigError.missingField(try eval(arg).description)
        case "rope": return try rope(arg)
        case "quantization":
            reads.insert("quantization_config")
            guard let q = (root["quantization_config"] ?? outer?["quantization_config"]) as? [String: Any] else { return .null }
            return try Self.encode(WeightQuantization.parse(Fields(q)))
        case "yarnMscale":
            let a = try list(arg, op, count: 2)
            return .num(YarnSpec.getMscale(try num(a[0], op), try num(a[1], op)))
        default:
            throw fail("unknown operation '$\(op)'")
        }
    }

    /// Named arguments of each operation (besides its own key).
    static let arguments: [String: Set<String>] = [
        "config": ["type", "default", "required"], "if": ["then", "else"],
        "switch": ["cases", "default", "unsupported"], "map": ["as", "index", "to"],
        "require": ["field", "value"],
    ]

    private func rope(_ arg: RValue) throws -> RValue {
        guard let a = try eval(arg).members else { throw fail("$rope takes an object") }
        if let extra = a.keys.first(where: { !["dim", "interleaved", "phi3", "parameters", "theta"].contains($0) }) {
            throw fail("$rope has no argument '\(extra)'")
        }
        guard let dim = a["dim"]?.int else { throw fail("$rope needs an integer dim") }
        for k in ["rope_parameters", "rope_scaling", "rope_theta", "max_position_embeddings",
                  "original_max_position_embeddings"] { reads.insert(k) }
        let explicit: Fields?? = a.keys.contains("parameters")
            ? .some((a["parameters"]!.json as? [String: Any]).map { Fields($0) }) : .none
        let r = try ModelArchitecture.parseRope(Fields(root, outer: outer), dim: dim,
                                                interleaved: a["interleaved"]?.truthy ?? false,
                                                phi3: a["phi3"]?.truthy ?? false, parameters: explicit,
                                                thetaDefault: a["theta"]?.number ?? 10000)
        return try Self.encode(r)
    }

    static func encode<T: Encodable>(_ v: T) throws -> RValue {
        let data = try ArchitectureJSON.encoder().encode(v)
        return RValue(try JSONSerialization.jsonObject(with: data, options: .fragmentsAllowed))
    }
}
