import Foundation

extension JSONText {
    /// `value` (as `JSONObject.parse` gives it: JSONObject, arrays,
    /// strings, Int, Double, Bool, NSNull, or [String: Any] with sorted
    /// keys) written as Python's `json.dumps(value, indent=2)`: ASCII
    /// escapes, ", " / ": " separators, bare Infinity / NaN as Python
    /// writes them. Used for the config files the converter writes.
    public static func pretty(_ value: Any, indent: Int = 2) -> String {
        var out = ""
        write(value, indent: indent, level: 0, into: &out)
        return out
    }

    static func write(_ v: Any, indent: Int, level: Int, into out: inout String) {
        let pad = String(repeating: " ", count: indent * (level + 1))
        let end = String(repeating: " ", count: indent * level)
        switch v {
        case is NSNull: out += "null"
        case let s as String: out += quoted(s, ascii: true)
        case let o as JSONObject:
            writeObject(o.pairs, indent: indent, level: level, pad: pad, end: end, into: &out)
        case let d as [String: Any]:
            writeObject(d.keys.sorted().map { ($0, d[$0]!) }, indent: indent, level: level, pad: pad, end: end, into: &out)
        case let a as [Any]:
            if a.isEmpty { out += "[]"; return }
            out += "[\n"
            for (i, x) in a.enumerated() {
                out += pad
                write(x, indent: indent, level: level + 1, into: &out)
                out += i + 1 < a.count ? ",\n" : "\n"
            }
            out += end + "]"
        case let b as Bool: out += b ? "true" : "false"
        case let n as Int: out += String(n)
        case let d as Double: out += number(d)
        case let n as NSNumber:
            if CFGetTypeID(n) == CFBooleanGetTypeID() { out += n.boolValue ? "true" : "false" }
            else if CFNumberIsFloatType(n) { out += number(n.doubleValue) }
            else { out += n.stringValue }
        default: out += quoted("\(v)", ascii: true)
        }
    }

    static func writeObject(_ pairs: [(String, Any)], indent: Int, level: Int, pad: String, end: String, into out: inout String) {
        if pairs.isEmpty { out += "{}"; return }
        out += "{\n"
        for (i, (k, x)) in pairs.enumerated() {
            out += pad + quoted(k, ascii: true) + ": "
            write(x, indent: indent, level: level + 1, into: &out)
            out += i + 1 < pairs.count ? ",\n" : "\n"
        }
        out += end + "}"
    }

    /// Python's float repr: the shortest round-tripping digits, a ".0" on
    /// whole numbers, exponents from 1e16 and below 1e-4.
    static func number(_ d: Double) -> String {
        if d.isNaN { return "NaN" }
        if d.isInfinite { return d < 0 ? "-Infinity" : "Infinity" }
        let s = "\(d)"                       // Swift: shortest round trip
        if s.contains("e") {
            // Swift writes "1e-05" as Python does, but "1e+16" as "1e+16" too.
            return s
        }
        return s.contains(".") ? s : s + ".0"
    }
}
