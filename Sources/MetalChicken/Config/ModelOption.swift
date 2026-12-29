import Foundation

/// Something the user may choose about a model before it is loaded, declared
/// by its recipe ("options", see Recipe.swift): a config value and what it
/// may be. Front ends build their controls from this list alone; a choice
/// is merged over the config before the recipe reads it, as an instance's
/// `config` is.
public struct ModelOption: Sendable, Equatable, Codable, Identifiable {
    public enum Value: Sendable, Hashable, Codable, CustomStringConvertible {
        case bool(Bool), int(Int), text(String)

        /// As plain JSON: true, 2, "text".
        public init(from decoder: Decoder) throws {
            let c = try decoder.singleValueContainer()
            if let b = try? c.decode(Bool.self) { self = .bool(b) }
            else if let i = try? c.decode(Int.self) { self = .int(i) }
            else { self = .text(try c.decode(String.self)) }
        }

        public func encode(to encoder: Encoder) throws {
            var c = encoder.singleValueContainer()
            switch self {
            case .bool(let b): try c.encode(b)
            case .int(let i): try c.encode(i)
            case .text(let s): try c.encode(s)
            }
        }

        public var description: String {
            switch self {
            case .bool(let b): "\(b)"
            case .int(let i): "\(i)"
            case .text(let s): s
            }
        }

        var json: Any {
            switch self {
            case .bool(let b): b
            case .int(let i): i
            case .text(let s): s
            }
        }

        init?(_ v: RValue) {
            if let i = v.int { self = .int(i) }
            else if let s = v.string { self = .text(s) }
            else if case .bool(let b) = v { self = .bool(b) }
            else { return nil }
        }
    }

    public enum Kind: Sendable, Equatable, Codable {
        case bool
        case int(min: Int, max: Int)
        case choice([String])
    }

    /// The config key it sets.
    public let id: String
    public let title: String
    public let description: String?
    public let kind: Kind
    /// What the model runs with when nothing is chosen.
    public let defaultValue: Value

    public func accepts(_ v: Value) -> Bool {
        switch (kind, v) {
        case (.bool, .bool): true
        case (.int(let lo, let hi), .int(let i)): i >= lo && i <= hi
        case (.choice(let c), .text(let s)): c.contains(s)
        default: false
        }
    }
}

extension Recipe {
    /// The options this recipe declares for a model's config (as `evaluate`
    /// takes it), by config key.
    func options(root: [String: Any], outer: [String: Any]?, wrapperModelType: String?) throws -> [ModelOption] {
        let ev = RecipeEvaluator(recipe: self, root: root, outer: outer, wrapperModelType: wrapperModelType)
        return try options.keys.sorted().map { key in
            func bad(_ m: String) -> RecipeError { ev.fail("option '\(key)': \(m)") }
            guard let o = try ev.eval(options[key]!).members else { throw bad("an object") }
            let known: Set<String> = ["title", "description", "type", "min", "max", "values", "default"]
            if let extra = o.keys.sorted().first(where: { !known.contains($0) }) { throw bad("unknown key '\(extra)'") }
            guard let title = o["title"]?.string, !title.isEmpty else { throw bad("needs a title") }
            let kind: ModelOption.Kind
            switch o["type"]?.string {
            case "bool": kind = .bool
            case "int":
                guard let lo = o["min"]?.int, let hi = o["max"]?.int, lo <= hi else { throw bad("needs min and max") }
                kind = .int(min: lo, max: hi)
            case "choice":
                let values = o["values"]?.items?.compactMap(\.string) ?? []
                guard !values.isEmpty, values.count == o["values"]?.items?.count else { throw bad("needs values, a list of strings") }
                kind = .choice(values)
            default: throw bad("type: bool, int or choice")
            }
            guard let value = o["default"].flatMap({ ModelOption.Value($0) }) else { throw bad("needs a default") }
            let option = ModelOption(id: key, title: title, description: o["description"]?.string, kind: kind, defaultValue: value)
            guard option.accepts(value) else { throw bad("its default, \(value), is not one of its values") }
            return option
        }
    }
}
