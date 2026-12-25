import Foundation

// Order-keeping JSON shared by the chat templates, the server and the
// grammar engine (schemas and tools keep their key order).

/// A JSON object that keeps its key order (Swift dictionaries have none):
/// chat template contexts, schemas, tool definitions.
public struct JSONObject: @unchecked Sendable {
    public var pairs: [(String, Any)]
    public init(_ pairs: [(String, Any)]) { self.pairs = pairs }

    /// The value for `key` (the last, if repeated: parse keeps one).
    public subscript(_ key: String) -> Any? { pairs.last { $0.0 == key }?.1 }

    /// A copy with `key` set (in place if present, else appended).
    public func setting(_ key: String, _ value: Any) -> JSONObject {
        var o = self
        if let i = o.pairs.firstIndex(where: { $0.0 == key }) { o.pairs[i].1 = value } else { o.pairs.append((key, value)) }
        return o
    }

    /// Parses JSON keeping object key order.
    public static func parse(_ data: Data) throws -> Any {
        var p = OrderedJSON(Array(data))
        let v = try p.value()
        p.skipSpace()
        guard p.i == p.b.count else { throw JSONParseError("trailing characters in JSON") }
        return v
    }
}

public struct JSONParseError: Error, CustomStringConvertible {
    public let description: String
    init(_ d: String) { description = d }
}

public enum JSONText {
    /// `s` as a JSON string literal (as Python's json.dumps: ascii
    /// escapes everything past 0x7E).
    public static func quoted(_ s: String, ascii: Bool) -> String {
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

// MARK: - Order-keeping JSON

/// A small JSON parser that keeps object key order (as Python's json does),
/// producing JSONObject for objects.
struct OrderedJSON {
    let b: [UInt8]
    var i = 0
    init(_ b: [UInt8]) { self.b = b }

    mutating func skipSpace() { while i < b.count, [0x20, 0x09, 0x0A, 0x0D].contains(b[i]) { i += 1 } }

    mutating func value() throws -> Any {
        skipSpace()
        guard i < b.count else { throw JSONParseError("unexpected end of JSON") }
        switch b[i] {
        case UInt8(ascii: "{"):
            i += 1
            var pairs: [(String, Any)] = []
            skipSpace()
            if i < b.count, b[i] == UInt8(ascii: "}") { i += 1; return JSONObject(pairs) }
            while true {
                skipSpace()
                guard case let k as String = try value() else { throw JSONParseError("JSON object keys must be strings") }
                skipSpace()
                guard i < b.count, b[i] == UInt8(ascii: ":") else { throw JSONParseError("expected : in JSON") }
                i += 1
                let v = try value()
                if let j = pairs.firstIndex(where: { $0.0 == k }) { pairs[j].1 = v } else { pairs.append((k, v)) }
                skipSpace()
                guard i < b.count else { throw JSONParseError("unexpected end of JSON") }
                if b[i] == UInt8(ascii: ",") { i += 1; continue }
                guard b[i] == UInt8(ascii: "}") else { throw JSONParseError("expected } in JSON") }
                i += 1
                return JSONObject(pairs)
            }
        case UInt8(ascii: "["):
            i += 1
            var items: [Any] = []
            skipSpace()
            if i < b.count, b[i] == UInt8(ascii: "]") { i += 1; return items }
            while true {
                items.append(try value())
                skipSpace()
                guard i < b.count else { throw JSONParseError("unexpected end of JSON") }
                if b[i] == UInt8(ascii: ",") { i += 1; continue }
                guard b[i] == UInt8(ascii: "]") else { throw JSONParseError("expected ] in JSON") }
                i += 1
                return items
            }
        case UInt8(ascii: "\""):
            // Find the string's end, then let JSONSerialization unescape it.
            var j = i + 1
            while j < b.count, b[j] != UInt8(ascii: "\"") { j += b[j] == UInt8(ascii: "\\") ? 2 : 1 }
            guard j < b.count else { throw JSONParseError("unterminated JSON string") }
            let raw = Data(b[i...j])
            i = j + 1
            guard let s = try JSONSerialization.jsonObject(with: raw, options: [.fragmentsAllowed]) as? String else {
                throw JSONParseError("bad JSON string")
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
                throw JSONParseError("bad JSON value \(token)")
            }
        }
    }
}
