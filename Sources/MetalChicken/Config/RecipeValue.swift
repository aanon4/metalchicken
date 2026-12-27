import Foundation

/// A JSON value as recipes compute with it. Numbers are Doubles (exact for
/// every integer a config holds); booleans are kept apart from numbers.
enum RValue: Equatable, Sendable, CustomStringConvertible {
    case null
    case bool(Bool)
    case num(Double)
    case str(String)
    case list([RValue])
    case obj([String: RValue])

    /// From JSONSerialization's objects. transformers' {"__float__": "Infinity"}
    /// form (non-finite floats) becomes a number.
    init(_ any: Any?) {
        switch any {
        case nil, is NSNull: self = .null
        case let n as NSNumber:
            self = CFGetTypeID(n) == CFBooleanGetTypeID() ? .bool(n.boolValue) : .num(n.doubleValue)
        case let s as String: self = .str(s)
        case let a as [Any]: self = .list(a.map { RValue($0) })
        case let d as [String: Any]:
            if d.count == 1, let f = d["__float__"] as? String,
               let v = ["Infinity": Double.infinity, "-Infinity": -.infinity, "NaN": .nan][f] {
                self = .num(v)
            } else {
                self = .obj(d.mapValues { RValue($0) })
            }
        default: self = .null
        }
    }

    /// For JSONSerialization: integral numbers as Int, null object members
    /// left out (an optional key at its default). Non-finite numbers as the
    /// strings ArchitectureJSON reads.
    var json: Any {
        switch self {
        case .null: return NSNull()
        case .bool(let b): return b
        case .num(let d):
            if d.isNaN { return "NaN" }
            if d.isInfinite { return d > 0 ? "Infinity" : "-Infinity" }
            if d == d.rounded(), abs(d) < 9.0e15 { return Int(d) }
            return d
        case .str(let s): return s
        case .list(let a): return a.map(\.json)
        case .obj(let o): return o.filter { $0.value != .null }.mapValues(\.json)
        }
    }

    var isNull: Bool { self == .null }

    /// Truthiness for conditions: only booleans (null is false).
    var truthy: Bool? {
        switch self {
        case .bool(let b): return b
        case .null: return false
        default: return nil
        }
    }

    var number: Double? { if case .num(let d) = self { d } else { nil } }
    var string: String? { if case .str(let s) = self { s } else { nil } }
    var items: [RValue]? { if case .list(let a) = self { a } else { nil } }
    var members: [String: RValue]? { if case .obj(let o) = self { o } else { nil } }
    /// An integral number.
    var int: Int? {
        guard let d = number, d == d.rounded(), abs(d) < 9.0e15 else { return nil }
        return Int(d)
    }

    /// The value at a dotted path of object keys (nil if any step is missing).
    func at(path: String) -> RValue {
        var v = self
        for k in path.split(separator: ".") {
            guard let o = v.members, let next = o[String(k)] else { return .null }
            v = next
        }
        return v
    }

    /// For messages: integers without ".0", as the adapters printed them.
    var description: String {
        switch self {
        case .null: return "null"
        case .bool(let b): return String(b)
        case .num: if let i = int { return String(i) } else { return String(number!) }
        case .str(let s): return s
        case .list(let a): return "[" + a.map(\.description).joined(separator: ", ") + "]"
        case .obj(let o): return "{" + o.keys.sorted().map { "\($0): \(o[$0]!)" }.joined(separator: ", ") + "}"
        }
    }
}
