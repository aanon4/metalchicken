import Foundation

/// A string key compared by its Unicode scalars, as Python's str and the
/// tokenizers library compare. Swift's String equality is canonical
/// equivalence: "e\u{301}" == "\u{E9}" and U+212B == U+00C5, so a
/// [String: Int] vocabulary merges distinct tokens (Gemma 3 has 434 such
/// pairs) and finds a merge's result under the wrong token.
public struct ExactString: Hashable, Sendable, CustomStringConvertible {
    public let string: String
    public init(_ s: String) { string = s }

    public static func == (a: ExactString, b: ExactString) -> Bool { a.string.utf8.elementsEqual(b.string.utf8) }

    public func hash(into h: inout Hasher) {
        var s = string
        s.withUTF8 { h.combine(bytes: UnsafeRawBufferPointer($0)) }
    }

    public var description: String { string }
}
