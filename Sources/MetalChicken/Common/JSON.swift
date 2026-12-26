import Foundation

// Order-keeping JSON shared by the chat templates, the server and the
// grammar engine (schemas and tools keep their key order).

/// A JSON object that keeps its key order (Swift dictionaries have none):
/// chat template contexts, schemas, tool definitions.
public struct JSONObject: @unchecked Sendable {
    public var pairs: [(String, Any)]
    public init(_ pairs: [(String, Any)]) { self.pairs = pairs }

    /// The value for `key` (the last, if repeated: parse keeps one; keys
    /// compared exactly, as Python's).
    public subscript(_ key: String) -> Any? { pairs.last { $0.0.utf8.elementsEqual(key.utf8) }?.1 }

    /// A copy with `key` set (in place if present, else appended).
    public func setting(_ key: String, _ value: Any) -> JSONObject {
        var o = self
        if let i = o.pairs.firstIndex(where: { $0.0.utf8.elementsEqual(key.utf8) }) { o.pairs[i].1 = value } else { o.pairs.append((key, value)) }
        return o
    }

    /// Parses JSON keeping object key order.
    public static func parse(_ data: Data) throws -> Any {
        var p = OrderedJSON(Array(data), ordered: true)
        let v = try p.value()
        p.skipSpace()
        guard p.i == p.b.count else { throw JSONParseError("trailing characters in JSON") }
        return v
    }

    /// Parses JSON with objects as `[String: Any]` (the last of repeated
    /// keys wins, as JSONSerialization and Python). Unlike JSONSerialization
    /// it keeps a string's leading U+FEFF (Foundation drops it: Gemma's
    /// vocabulary has "\u{FEFF}" tokens) and is fast on large files
    /// (tokenizer.json).
    public static func parseDictionaries(_ data: Data) throws -> Any {
        var p = OrderedJSON(Array(data), ordered: false)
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
/// producing JSONObject for objects (or, not `ordered`, dictionaries).
struct OrderedJSON {
    let b: [UInt8]
    let ordered: Bool
    var i = 0
    init(_ b: [UInt8], ordered: Bool) { self.b = b; self.ordered = ordered }

    /// The 4 hex digits at b[at...], if they are.
    func hex4(_ at: Int) -> UInt32? {
        guard at + 4 <= b.count else { return nil }
        var v: UInt32 = 0
        for k in at..<(at + 4) {
            let c = b[k]
            let d: UInt8
            switch c {
            case 0x30...0x39: d = c - 0x30
            case 0x61...0x66: d = c - 0x61 + 10
            case 0x41...0x46: d = c - 0x41 + 10
            default: return nil
            }
            v = v << 4 | UInt32(d)
        }
        return v
    }

    /// The string starting at b[i] ("), unescaped; i moves past it. Lone
    /// surrogates (which a Swift string cannot hold) become U+FFFD.
    mutating func string() throws -> String {
        var j = i + 1
        var plain = true
        while j < b.count, b[j] != 0x22 {
            if b[j] == 0x5C { plain = false; j += 2 } else { j += 1 }
        }
        guard j < b.count else { throw JSONParseError("unterminated JSON string") }
        defer { i = j + 1 }
        if plain { return String(decoding: b[(i + 1)..<j], as: UTF8.self) }
        var out: [UInt8] = []
        out.reserveCapacity(j - i)
        var k = i + 1
        func scalar(_ v: UInt32) {
            let u = Unicode.Scalar(v) ?? "\u{FFFD}"
            out.append(contentsOf: Array(String(Character(u)).utf8))
        }
        while k < j {
            let c = b[k]
            guard c == 0x5C else { out.append(c); k += 1; continue }
            guard k + 1 < j else { throw JSONParseError("bad JSON string escape") }
            let e = b[k + 1]
            k += 2
            switch e {
            case 0x22, 0x5C, 0x2F: out.append(e)
            case 0x62: out.append(0x08)
            case 0x66: out.append(0x0C)
            case 0x6E: out.append(0x0A)
            case 0x72: out.append(0x0D)
            case 0x74: out.append(0x09)
            case 0x75:
                guard let hi = hex4(k) else { throw JSONParseError("bad JSON \\u escape") }
                k += 4
                if (0xD800..<0xDC00).contains(hi), k + 6 <= j, b[k] == 0x5C, b[k + 1] == 0x75,
                   let lo = hex4(k + 2), (0xDC00..<0xE000).contains(lo) {
                    k += 6
                    scalar(0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00))
                } else {
                    scalar(hi)   // a lone surrogate is not a scalar: U+FFFD
                }
            default: throw JSONParseError("bad JSON string escape")
            }
        }
        return String(decoding: out, as: UTF8.self)
    }

    mutating func skipSpace() { while i < b.count, [0x20, 0x09, 0x0A, 0x0D].contains(b[i]) { i += 1 } }

    mutating func value() throws -> Any {
        skipSpace()
        guard i < b.count else { throw JSONParseError("unexpected end of JSON") }
        switch b[i] {
        case UInt8(ascii: "{") where !ordered:
            i += 1
            // Keys are compared exactly (ExactString); an object whose keys
            // collide as Swift Strings (canonically equal: Gemma's vocab)
            // cannot be a [String: Any] without losing entries, so it
            // comes back as a JSONObject (exact pairs, in order).
            var dict: [String: Any] = [:]
            var pairs: [(String, Any)] = []
            var index: [ExactString: Int] = [:]
            var collides = false
            skipSpace()
            if i < b.count, b[i] == UInt8(ascii: "}") { i += 1; return dict }
            while true {
                skipSpace()
                guard i < b.count, b[i] == 0x22 else { throw JSONParseError("JSON object keys must be strings") }
                let k = try string()
                skipSpace()
                guard i < b.count, b[i] == UInt8(ascii: ":") else { throw JSONParseError("expected : in JSON") }
                i += 1
                let v = try value()
                let ek = ExactString(k)
                if let j = index[ek] {
                    pairs[j].1 = v
                } else {
                    if dict[k] != nil { collides = true }
                    index[ek] = pairs.count
                    pairs.append((k, v))
                }
                if !collides { dict[k] = v }
                skipSpace()
                guard i < b.count else { throw JSONParseError("unexpected end of JSON") }
                if b[i] == UInt8(ascii: ",") { i += 1; continue }
                guard b[i] == UInt8(ascii: "}") else { throw JSONParseError("expected } in JSON") }
                i += 1
                return collides ? JSONObject(pairs) : dict
            }
        case UInt8(ascii: "{"):
            i += 1
            var pairs: [(String, Any)] = []
            var index: [ExactString: Int] = [:]   // repeated keys: exact, as Python
            skipSpace()
            if i < b.count, b[i] == UInt8(ascii: "}") { i += 1; return JSONObject(pairs) }
            while true {
                skipSpace()
                guard case let k as String = try value() else { throw JSONParseError("JSON object keys must be strings") }
                skipSpace()
                guard i < b.count, b[i] == UInt8(ascii: ":") else { throw JSONParseError("expected : in JSON") }
                i += 1
                let v = try value()
                if let j = index[ExactString(k)] { pairs[j].1 = v } else { index[ExactString(k)] = pairs.count; pairs.append((k, v)) }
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
            return try string()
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
