import Foundation

/// Parse state over a `Grammar`: the set of stacks that can continue the
/// input so far (as llama.cpp's grammar sampler, with shared stacks).
///
/// A stack is a node (position of the next element to match, parent
/// node): the parent is where to continue when the current sequence ends
/// (-1: the whole grammar has matched). Nodes are hash-consed, so equal
/// stacks have equal ids and a state (sorted ids, -1 for "complete") can
/// key caches. Expansion (through rule references and sequence ends, to
/// stacks whose top is a terminal) and byte steps are memoized per node.
///
/// Not thread-safe: one thread at a time (the scheduler's).
public final class GrammarStacks {
    public let grammar: Grammar
    /// Accepting stack: the grammar has matched.
    static let complete: Int32 = -1

    private var pos: [Int32] = []
    private var parent: [Int32] = []
    private var index: [UInt64: Int32] = [:]
    private var expanded: [Int32: [Int32]] = [:]
    private var stepped: [UInt64: [Int32]] = [:]
    private var expanding = Set<Int32>()

    public init(grammar: Grammar) {
        self.grammar = grammar
    }

    /// Nodes made so far (diagnostics).
    public var nodeCount: Int { pos.count }

    func node(_ p: Int, _ up: Int32) -> Int32 {
        let key = UInt64(UInt32(p)) << 32 | UInt64(UInt32(bitPattern: up))
        if let n = index[key] { return n }
        let n = Int32(pos.count)
        pos.append(Int32(p))
        parent.append(up)
        index[key] = n
        return n
    }

    /// The start state.
    public func initial() -> [Int32] {
        normalize(grammar.alternatives[grammar.root].flatMap { expand(node($0, Self.complete)) })
    }

    /// Stacks whose top is a terminal (or `complete`) that `n` stands for.
    func expand(_ n: Int32) -> [Int32] {
        if n == Self.complete { return [n] }
        if let e = expanded[n] { return e }
        precondition(expanding.insert(n).inserted, "left recursion in grammar")
        defer { expanding.remove(n) }
        let p = Int(pos[Int(n)]), up = parent[Int(n)]
        let out: [Int32]
        switch grammar.elements[p] {
        case .bytes, .special: out = [n]
        case .end: out = expand(up)
        case .ref(let r):
            let cont = grammar.elements[p + 1] == .end ? up : node(p + 1, up)
            out = normalize(grammar.alternatives[r].flatMap { expand(node($0, cont)) })
        }
        expanded[n] = out
        return out
    }

    /// The stacks after byte `b` on top of `n` (empty: `b` is not allowed there).
    func step(_ n: Int32, _ b: UInt8) -> [Int32] {
        guard n != Self.complete else { return [] }
        let key = UInt64(UInt32(bitPattern: n)) << 8 | UInt64(b)
        if let s = stepped[key] { return s }
        let p = Int(pos[Int(n)])
        var out: [Int32] = []
        if case .bytes(let c) = grammar.elements[p], grammar.classes[c].contains(b) {
            out = expand(node(p + 1, parent[Int(n)]))
        }
        stepped[key] = out
        return out
    }

    /// The state after byte `b`.
    public func step(_ state: [Int32], _ b: UInt8) -> [Int32] {
        if state.count == 1 { return step(state[0], b) }
        var out: [Int32] = []
        for n in state { out += step(n, b) }
        return normalize(out)
    }

    /// The state after special token `id` (empty: not allowed).
    public func step(_ state: [Int32], special id: Int) -> [Int32] {
        var out: [Int32] = []
        for n in state where n != Self.complete {
            let p = Int(pos[Int(n)])
            if case .special(let s) = grammar.elements[p], s == id { out += expand(node(p + 1, parent[Int(n)])) }
        }
        return normalize(out)
    }

    /// Special token ids allowed in `state`.
    public func specials(_ state: [Int32]) -> [Int] {
        var out: [Int] = []
        for n in state where n != Self.complete {
            if case .special(let s) = grammar.elements[Int(pos[Int(n)])] { out.append(s) }
        }
        return out
    }

    /// Whether the grammar has matched (the input may end here).
    public static func isComplete(_ state: [Int32]) -> Bool { state.first == complete }

    /// Bytes allowed next in `state` (diagnostics, tests).
    public func allowedBytes(_ state: [Int32]) -> ByteSet {
        var s = ByteSet()
        for n in state where n != Self.complete {
            if case .bytes(let c) = grammar.elements[Int(pos[Int(n)])] {
                for b in 0...255 where grammar.classes[c].contains(UInt8(b)) { s.insert(UInt8(b)) }
            }
        }
        return s
    }

    private func normalize(_ s: [Int32]) -> [Int32] {
        if s.count <= 1 { return s }
        var a = s.sorted()
        var w = 1
        for i in 1..<a.count where a[i] != a[w - 1] {
            a[w] = a[i]
            w += 1
        }
        a.removeLast(a.count - w)
        return a
    }
}

/// The tokens of a vocabulary as a byte trie, for token masks: special
/// tokens apart (a grammar names them as whole tokens).
public final class TokenVocabulary: @unchecked Sendable {
    /// Rows of the model's logits (masks cover them all; ids past the
    /// tokenizer's are never allowed).
    public let size: Int
    let specials: [Int]
    /// Trie, flattened: node n's children are edges childStart[n] ..<
    /// childStart[n + 1] (edgeByte, edgeChild; sorted by byte), the tokens
    /// ending at node n are endIDs[endStart[n] ..< endStart[n + 1]].
    let childStart: [Int32]
    let edgeByte: [UInt8]
    let edgeChild: [Int32]
    let endStart: [Int32]
    let endIDs: [Int32]
    /// Each token's bytes (empty for specials and unused ids).
    let bytes: [[UInt8]]

    /// `controls`: ids that are whole tokens to a grammar as special tokens
    /// are, whether or not the tokenizer marks them special (Qwen3's
    /// `<tool_call>` and `<think>` are plain added tokens): never bytes.
    public init(tokenizer: any Tokenizer, size: Int, controls: Set<Int> = []) {
        self.size = size
        var children: [[UInt8: Int32]] = [[:]]
        var ends: [[Int32]] = [[]]
        var specials: [Int] = []
        var bytes = [[UInt8]](repeating: [], count: size)
        for id in 0..<min(size, tokenizer.vocabSize) {
            if tokenizer.isSpecial(id) || controls.contains(id) { specials.append(id); continue }
            let b = tokenizer.tokenBytes(id)
            guard !b.isEmpty else { continue }
            bytes[id] = b
            var n = 0
            for x in b {
                if let c = children[n][x] { n = Int(c); continue }
                children.append([:])
                ends.append([])
                children[n][x] = Int32(children.count - 1)
                n = children.count - 1
            }
            ends[n].append(Int32(id))
        }
        var cs: [Int32] = [0], eb: [UInt8] = [], ec: [Int32] = [], es: [Int32] = [0], ei: [Int32] = []
        for n in children.indices {
            for (b, c) in children[n].sorted(by: { $0.key < $1.key }) {
                eb.append(b)
                ec.append(c)
            }
            cs.append(Int32(eb.count))
            ei += ends[n]
            es.append(Int32(ei.count))
        }
        childStart = cs
        edgeByte = eb
        edgeChild = ec
        endStart = es
        endIDs = ei
        self.specials = specials
        self.bytes = bytes
    }

    /// Words of a mask (one bit per token id).
    public var maskWords: Int { (size + 31) / 32 }
}

/// A request's grammar state over a vocabulary: which tokens may come
/// next (`mask`), and the state after each token (`accept`).
public final class GrammarMatcher {
    public let stacks: GrammarStacks
    public let vocabulary: TokenVocabulary
    /// Tokens allowed once the grammar is complete (and only then).
    public let stopTokens: Set<Int>
    public private(set) var state: [Int32]
    private var masks: [Int32: [UInt32]] = [:]
    /// Masks kept, at most (each is vocabulary.maskWords words).
    public var maskCacheLimit = 256

    public init(grammar: Grammar, vocabulary: TokenVocabulary, stopTokens: Set<Int>) {
        stacks = GrammarStacks(grammar: grammar)
        self.vocabulary = vocabulary
        self.stopTokens = stopTokens
        state = stacks.initial()
    }

    public var isComplete: Bool { GrammarStacks.isComplete(state) }

    /// The state after `token` from `state` (nil: not allowed). A stop
    /// token is allowed only when complete, and leaves the state as it is.
    public func next(_ state: [Int32], _ token: Int) -> [Int32]? {
        if stopTokens.contains(token) { return GrammarStacks.isComplete(state) ? state : nil }
        guard token >= 0 && token < vocabulary.size else { return nil }
        let b = vocabulary.bytes[token]
        var s: [Int32]
        if b.isEmpty {
            guard stacks.grammar.specials.contains(token) else { return nil }
            s = stacks.step(state, special: token)
        } else {
            s = state
            for x in b {
                s = stacks.step(s, x)
                if s.isEmpty { return nil }
            }
        }
        return s.isEmpty ? nil : s
    }

    /// Advances by `token`; false (state unchanged) if it is not allowed.
    @discardableResult
    public func accept(_ token: Int) -> Bool {
        guard let s = next(state, token) else { return false }
        state = s
        return true
    }

    /// Allowed tokens now, one bit per id.
    public func mask() -> [UInt32] { mask(in: state) }

    /// Allowed tokens in `state`, one bit per id. States are this
    /// matcher's own (from `state` or `next`): their ids mean nothing to
    /// another matcher.
    public func mask(in st: [Int32]) -> [UInt32] {
        let start = intern(st)
        if let m = masks[start] { return m }
        var m = [UInt32](repeating: 0, count: vocabulary.maskWords)
        func set(_ id: Int) { m[id >> 5] |= 1 << UInt32(id & 31) }
        for id in stacks.specials(st) where id < vocabulary.size { set(id) }
        if GrammarStacks.isComplete(st) { for id in stopTokens where id < vocabulary.size { set(id) } }
        // Depth-first over the trie with the (interned) state after each prefix.
        var todo: [(Int32, Int32)] = [(0, start)]
        let v = vocabulary
        v.childStart.withUnsafeBufferPointer { cs in
        v.edgeByte.withUnsafeBufferPointer { eb in
        v.edgeChild.withUnsafeBufferPointer { ec in
        v.endStart.withUnsafeBufferPointer { es in
        v.endIDs.withUnsafeBufferPointer { ei in
            while let (n, s) = todo.popLast() {
                for e in Int(cs[Int(n)])..<Int(cs[Int(n) + 1]) {
                    var t = transitions[Int(s) * 256 + Int(eb[e])]
                    if t == -2 { t = transition(s, eb[e]) }
                    if t < 0 { continue }
                    let c = Int(ec[e])
                    for k in Int(es[c])..<Int(es[c + 1]) { set(Int(ei[k])) }
                    if cs[c + 1] > cs[c] { todo.append((Int32(c), t)) }
                }
            }
        }}}}}
        // A stop token ends the request: never before the grammar is complete.
        if !GrammarStacks.isComplete(st) {
            for id in stopTokens where id < vocabulary.size { m[id >> 5] &= ~(1 << UInt32(id & 31)) }
        }
        if masks.count >= maskCacheLimit { masks.removeAll(keepingCapacity: true) }
        masks[start] = m
        return m
    }

    // Interned states and their byte transitions (a DFA built as needed).
    private var stateIDs: [[Int32]: Int32] = [:]
    private var states: [[Int32]] = []
    private var transitions: [Int32] = []   // state * 256 + byte: -2 unknown, -1 dead

    private func intern(_ s: [Int32]) -> Int32 {
        if let i = stateIDs[s] { return i }
        let i = Int32(states.count)
        states.append(s)
        transitions += [Int32](repeating: -2, count: 256)
        stateIDs[s] = i
        return i
    }

    private func transition(_ s: Int32, _ b: UInt8) -> Int32 {
        let t = transitions[Int(s) * 256 + Int(b)]
        if t != -2 { return t }
        let next = stacks.step(states[Int(s)], b)
        let r = next.isEmpty ? -1 : intern(next)
        transitions[Int(s) * 256 + Int(b)] = r
        return r
    }

    /// Whether the mask allows `token` (tests).
    public static func allows(_ m: [UInt32], _ token: Int) -> Bool { m[token >> 5] & (1 << UInt32(token & 31)) != 0 }
}

extension GrammarMatcher: TokenConstraint {
    public func mask(after token: Int) -> [UInt32]? { next(state, token).map { mask(in: $0) } }
    public func allows(_ token: Int) -> Bool { next(state, token) != nil }
}
