import Foundation

/// A set of bytes (256 bits).
public struct ByteSet: Hashable, Sendable {
    var w: (UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0)

    public init() {}
    public init(_ ranges: ClosedRange<UInt8>...) {
        for r in ranges { insert(r) }
    }
    public init<S: Sequence>(bytes: S) where S.Element == UInt8 {
        for b in bytes { insert(b) }
    }

    public mutating func insert(_ b: UInt8) {
        let bit = UInt64(1) << UInt64(b & 63)
        switch b >> 6 {
        case 0: w.0 |= bit
        case 1: w.1 |= bit
        case 2: w.2 |= bit
        default: w.3 |= bit
        }
    }
    public mutating func insert(_ r: ClosedRange<UInt8>) { for b in r { insert(b) } }

    public func contains(_ b: UInt8) -> Bool {
        let bit = UInt64(1) << UInt64(b & 63)
        switch b >> 6 {
        case 0: return w.0 & bit != 0
        case 1: return w.1 & bit != 0
        case 2: return w.2 & bit != 0
        default: return w.3 & bit != 0
        }
    }

    /// The bytes not in the set.
    public var inverted: ByteSet {
        var s = ByteSet()
        s.w = (~w.0, ~w.1, ~w.2, ~w.3)
        return s
    }

    public var isEmpty: Bool { w.0 == 0 && w.1 == 0 && w.2 == 0 && w.3 == 0 }

    public static func == (a: ByteSet, b: ByteSet) -> Bool {
        a.w.0 == b.w.0 && a.w.1 == b.w.1 && a.w.2 == b.w.2 && a.w.3 == b.w.3
    }
    public func hash(into h: inout Hasher) {
        h.combine(w.0); h.combine(w.1); h.combine(w.2); h.combine(w.3)
    }
}

/// A grammar expression over bytes and special tokens (whole tokens, not
/// their text). `GrammarBuilder` lowers it to rules.
public indirect enum GrammarExpr: Sendable {
    case bytes(ByteSet)
    /// The UTF-8 bytes of the text, in order.
    case text(String)
    /// One special token, by id.
    case special(Int)
    /// A rule (from `GrammarBuilder.rule()`), possibly defined later.
    case ref(Int)
    case seq([GrammarExpr])
    case alt([GrammarExpr])
    case star(GrammarExpr)
    case plus(GrammarExpr)
    case opt(GrammarExpr)
    /// min...max repetitions (max nil: unbounded).
    case rep(GrammarExpr, min: Int, max: Int?)

    public static let empty = GrammarExpr.seq([])
}

public enum GrammarError: Error, Equatable, CustomStringConvertible {
    case undefinedRule(Int)
    case leftRecursive(Int)
    case unsupported(String)
    case invalid(String)

    public var description: String {
        switch self {
        case .undefinedRule(let r): return "grammar rule \(r) is not defined"
        case .leftRecursive(let r): return "grammar rule \(r) is left-recursive"
        case .unsupported(let s): return "unsupported: \(s)"
        case .invalid(let s): return s
        }
    }
}

/// A context-free grammar over bytes and special tokens, flattened for
/// `GrammarMatcher`: each rule is a list of alternatives, each a sequence
/// of elements ending in `.end`.
public final class Grammar: @unchecked Sendable {
    enum Element: Equatable {
        case bytes(Int)      // index into classes
        case special(Int)    // token id
        case ref(Int)        // rule
        case end
    }
    let elements: [Element]
    let classes: [ByteSet]
    /// Rule -> start positions of its alternatives.
    let alternatives: [[Int]]
    let root: Int
    /// Special token ids the grammar names.
    let specials: Set<Int>

    init(elements: [Element], classes: [ByteSet], alternatives: [[Int]], root: Int) throws {
        self.elements = elements
        self.classes = classes
        self.alternatives = alternatives
        self.root = root
        var sp = Set<Int>()
        for e in elements { if case .special(let id) = e { sp.insert(id) } }
        specials = sp
        for e in elements { if case .ref(let r) = e, alternatives[r].isEmpty { throw GrammarError.undefinedRule(r) } }
        try checkLeftRecursion()
    }

    /// A rule that can start with itself without consuming input would
    /// expand forever.
    private func checkLeftRecursion() throws {
        // nullable[r]: r can match the empty string.
        var nullable = [Bool](repeating: false, count: alternatives.count)
        var changed = true
        func seqNullable(from p: Int) -> Bool {
            var i = p
            while true {
                switch elements[i] {
                case .end: return true
                case .ref(let r): if !nullable[r] { return false }
                default: return false
                }
                i += 1
            }
        }
        while changed {
            changed = false
            for r in alternatives.indices where !nullable[r] && alternatives[r].contains(where: seqNullable) {
                nullable[r] = true
                changed = true
            }
        }
        // Rules each rule can start with (through nullable prefixes).
        var first = [Set<Int>](repeating: [], count: alternatives.count)
        for r in alternatives.indices {
            for start in alternatives[r] {
                var i = start
                loop: while true {
                    switch elements[i] {
                    case .ref(let q):
                        first[r].insert(q)
                        if !nullable[q] { break loop }
                    default: break loop
                    }
                    i += 1
                }
            }
        }
        for r in alternatives.indices {
            var seen = Set<Int>(), todo = Array(first[r])
            while let q = todo.popLast() {
                if q == r { throw GrammarError.leftRecursive(r) }
                if seen.insert(q).inserted { todo += first[q] }
            }
        }
    }
}

/// Builds a `Grammar` from expressions: rules may refer to each other
/// (and to themselves, not on the left).
public final class GrammarBuilder {
    private var elements: [Grammar.Element] = []
    private var classes: [ByteSet] = []
    private var classIndex: [ByteSet: Int] = [:]
    private var alternatives: [[Int]] = []
    private var pending: [(rule: Int, alts: [[Grammar.Element]])] = []

    public init() {}

    /// A new rule, to be defined with `define`.
    public func rule() -> Int {
        alternatives.append([])
        return alternatives.count - 1
    }

    public func define(_ r: Int, _ e: GrammarExpr) {
        precondition(alternatives[r].isEmpty && !pending.contains { $0.rule == r }, "rule \(r) defined twice")
        pending.append((r, lowerAlternatives(e)))
    }

    /// A new rule defined as `e`.
    public func rule(_ e: GrammarExpr) -> Int {
        let r = rule()
        define(r, e)
        return r
    }

    public func build(root: Int) throws -> Grammar {
        for (r, alts) in pending {
            alternatives[r] = alts.map { seq in
                let start = elements.count
                elements += seq
                elements.append(.end)
                return start
            }
        }
        pending = []
        return try Grammar(elements: elements, classes: classes, alternatives: alternatives, root: root)
    }

    private func cls(_ s: ByteSet) -> Grammar.Element {
        if let i = classIndex[s] { return .bytes(i) }
        classes.append(s)
        classIndex[s] = classes.count - 1
        return .bytes(classes.count - 1)
    }

    private func lowerAlternatives(_ e: GrammarExpr) -> [[Grammar.Element]] {
        if case .alt(let xs) = e { return xs.flatMap(lowerAlternatives) }
        return [lowerSequence(e)]
    }

    private func lowerSequence(_ e: GrammarExpr) -> [Grammar.Element] {
        switch e {
        case .bytes(let s): return [cls(s)]
        case .text(let t): return t.utf8.map { cls(ByteSet(bytes: [$0])) }
        case .special(let id): return [.special(id)]
        case .ref(let r): return [.ref(r)]
        case .seq(let xs): return xs.flatMap(lowerSequence)
        case .alt: return [.ref(rule(e))]
        case .star(let x):
            let r = rule()
            pending.append((r, [lowerSequence(x) + [.ref(r)], []]))
            return [.ref(r)]
        case .plus(let x): return lowerSequence(.seq([x, .star(x)]))
        case .opt(let x):
            let r = rule()
            pending.append((r, [lowerSequence(x), []]))
            return [.ref(r)]
        case .rep(let x, let lo, let hi):
            var out: [Grammar.Element] = []
            for _ in 0..<lo { out += lowerSequence(x) }
            guard let hi else { return out + lowerSequence(.star(x)) }
            // Up to hi - lo more: O_k = x O_(k-1) | empty.
            var tail: Grammar.Element? = nil
            for _ in 0..<max(0, hi - lo) {
                let r = rule()
                pending.append((r, [lowerSequence(x) + (tail.map { [$0] } ?? []), []]))
                tail = .ref(r)
            }
            if let tail { out.append(tail) }
            return out
        }
    }
}
