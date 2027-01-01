import Foundation

// The search behind `metalchicken import`: run candidate descriptions of the
// probe's tiny model on this engine and compare their logits with
// transformers' (ImportProbe), layer prefix by layer prefix.
//
// 1. Base: the recipe that claims the model type, else every recipe that
//    reads the tiny config, the closest kept.
// 2. While some prefix of K layers disagrees (the first such K): try the
//    switches of the description at layer K (each layer switch for every
//    layer of that kind, then for layer K alone; global switches; scalars
//    from config keys the recipe did not read), one at a time, then pairs
//    of the most promising; keep one that makes layers 1 ... K agree.
// 3. Consolidate (ImportChange): what changed everywhere, for every layer of
//    a kind, or by a per-layer pattern a config list gives.
//
// Switches are the description's choices between things the engine runs.
// An operation it lacks cannot be found: the report names the first layer
// that still disagrees.

/// How a config value becomes a scalar of the description.
public enum ImportTransform: String, Sendable, CaseIterable {
    case identity, reciprocal, sqrt, reciprocalSqrt

    func apply(_ x: Double) -> Double {
        switch self {
        case .identity: x
        case .reciprocal: 1 / x
        case .sqrt: x.squareRoot()
        case .reciprocalSqrt: 1 / x.squareRoot()
        }
    }

    /// The recipe expression applying it to `e`.
    func expression(_ e: RValue) -> RValue {
        switch self {
        case .identity: e
        case .reciprocal: .obj(["$div": .list([.num(1), e])])
        case .sqrt: .obj(["$sqrt": e])
        case .reciprocalSqrt: .obj(["$div": .list([.num(1), .obj(["$sqrt": e])])])
        }
    }
}

/// One difference between the base description and the drafted one.
enum ImportChange: Sendable, CustomStringConvertible {
    /// A model-wide field (path from the top).
    case global(path: [String], value: RValue)
    /// Every rope's half-split / interleaved choice.
    case ropeInterleaved(Bool)
    /// A layer field (path within a layer) on every layer that has it.
    case uniform(path: [String], value: RValue)
    /// A layer field on the layers where config[key][i] == match.
    case pattern(path: [String], value: RValue, key: String, match: RValue)
    /// A scalar from a config value (layer: on every layer that has it).
    case scalar(path: [String], layer: Bool, key: String, transform: ImportTransform)
    /// Layer fields no rule explains (the tiny model's layers, as found).
    case literal(path: [String], layers: [Int: RValue])

    var description: String {
        func p(_ path: [String]) -> String { path.joined(separator: ".") }
        switch self {
        case .global(let path, let v): return "\(p(path)) = \(v.canonical)"
        case .ropeInterleaved(let b): return "rope.interleaved = \(b) (every rope)"
        case .uniform(let path, let v): return "layers[*].\(p(path)) = \(v.canonical)"
        case .pattern(let path, let v, let k, let m):
            return "layers[i].\(p(path)) = \(v.canonical) where \(k)[i] == \(m.canonical)"
        case .scalar(let path, let layer, let k, let t):
            return "\(layer ? "layers[*]." : "")\(p(path)) = \(t.rawValue)(\(k))"
        case .literal(let path, let l):
            return "layers[\(l.keys.sorted())].\(p(path)) = \(l.sorted { $0.key < $1.key }.map(\.value.canonical)) (no rule found)"
        }
    }
}

struct ImportSwitch {
    let path: [String]
    let domain: [RValue]
    /// The value when the key is absent (nil: the switch applies only
    /// where the key is present).
    let absent: RValue?

    static func strings<T: RawRepresentable & CaseIterable>(_ t: T.Type) -> [RValue] where T.RawValue == String {
        T.allCases.map { .str($0.rawValue) }
    }
    static let bools: [RValue] = [.bool(false), .bool(true)]

    static let global: [ImportSwitch] = [
        .init(path: ["norm", "weightOffset"], domain: [.num(0), .num(1)], absent: .num(0)),
        .init(path: ["norm", "kind"], domain: strings(NormSpec.Kind.self), absent: .str("rms")),
        .init(path: ["norm", "placement"], domain: strings(NormSpec.Placement.self), absent: .str("pre")),
        .init(path: ["norm", "bias"], domain: bools, absent: .bool(true)),
        .init(path: ["activation"], domain: strings(Activation.self), absent: .str("silu")),
        .init(path: ["gatedFFN"], domain: bools, absent: .bool(true)),
        .init(path: ["mlpBias"], domain: bools, absent: .bool(false)),
        .init(path: ["parallelBlocks"], domain: bools, absent: .bool(false)),
        .init(path: ["tieWordEmbeddings"], domain: bools, absent: .bool(false)),
        .init(path: ["embeddingNorm"], domain: bools, absent: .bool(false)),
        .init(path: ["norm", "finalWeightOffset"], domain: [.num(0), .num(1)], absent: nil),
    ]

    static let layer: [ImportSwitch] = [
        .init(path: ["mixer", "attention", "outputGate"], domain: bools, absent: .bool(false)),
        .init(path: ["mixer", "attention", "qkNorm"], domain: bools, absent: .bool(false)),
        .init(path: ["mixer", "attention", "qkNormWhole"], domain: bools, absent: .bool(false)),
        .init(path: ["mixer", "attention", "qkNormWeight"], domain: bools, absent: .bool(true)),
        .init(path: ["mixer", "attention", "gateProjection"], domain: bools, absent: .bool(false)),
        .init(path: ["mixer", "attention", "qkvBias"], domain: bools, absent: .bool(false)),
        .init(path: ["mixer", "attention", "outputBias"], domain: bools, absent: .bool(false)),
        .init(path: ["mixer", "attention", "sinks"], domain: bools, absent: .bool(false)),
        .init(path: ["mixer", "attention", "rope"], domain: [.null], absent: nil),
        .init(path: ["mixer", "attention", "slidingWindow"], domain: [.null], absent: nil),
        .init(path: ["mixer", "gatedDeltaNet", "outputGate"],
              domain: GatedDeltaNetSpec.Gate.names.map { .str($0.1) }, absent: .str("sigmoid")),
        .init(path: ["mixer", "mamba2", "outputNorm"],
              domain: Mamba2Spec.OutputNorm.names.map { .str($0.1) }, absent: .str("gateThenNorm")),
        .init(path: ["ffn", "moe", "router", "normalizeTopK"], domain: bools, absent: nil),
        .init(path: ["ffn", "moe", "router", "scoring"], domain: strings(RouterSpec.Scoring.self), absent: nil),
        .init(path: ["ffn", "moe", "sharedExpertGate"], domain: bools, absent: .bool(false)),
    ]

    /// Scalars a config value may set: model-wide, then per layer.
    static let globalScalars: [[String]] = [["embeddingScale"], ["logitScale"], ["residualScale"],
                                            ["finalLogitSoftcap"]]
    static let layerScalars: [[String]] = [["mixer", "attention", "softmaxScale"]]

    /// Whether a layer has this switch's block (the path's first two keys).
    static func applies(_ path: [String], to layer: RValue) -> Bool {
        !layer.at(Array(path.prefix(2))).isNull
    }
}

public final class Importer {
    public let probe: ImportProbe
    /// Log every base's search, not only the chosen one's.
    public var verbose = false
    let book: RecipeBook
    let context: MetalContext
    let log: (String) -> Void
    private var cache: [String: (worst: Double, rms: Double)?] = [:]
    private var lastRunError: String?
    public static let atol: Float = 1e-4, rtol: Float = 1e-3

    /// `hide`: recipes left out of the book (to check that a family is found
    /// again from its neighbours).
    public init(probe: ImportProbe, recipes: RecipeBook, hide: Set<String> = [], context: MetalContext,
                log: @escaping (String) -> Void = { _ in }) throws {
        self.probe = probe
        book = hide.isEmpty ? recipes : try RecipeBook(files: recipes.files.filter { !hide.contains($0.key) })
        self.context = context
        self.log = log
    }

    // MARK: running candidates

    /// Worst |error| / tolerance of the first k layers' logits (<= 1:
    /// agrees), nil when the description does not run.
    func score(_ arch: RValue, k: Int) -> Double? { errors(arch, k: k)?.worst }

    /// Root mean square of the scaled errors: the climb's measure, where
    /// several things are wrong at once and the worst value moves little.
    func rms(_ arch: RValue, k: Int) -> Double? { errors(arch, k: k)?.rms }

    func errors(_ arch: RValue, k: Int) -> (worst: Double, rms: Double)? {
        let key = "\(k)|" + arch.canonical
        if let s = cache[key] { return s }
        var s: (Double, Double)? = nil
        do { s = try run(arch, k: k) } catch { lastRunError = "\(error)" }
        cache[key] = s
        return s
    }

    private func run(_ arch: RValue, k: Int) throws -> (Double, Double) {
        let layers = arch.layerList
        let cut = try ModelArchitecture.from(arch.settingLayers(Array(layers.prefix(k))))
        let model = try Model(arch: cut, store: WeightStore(directory: probe.tiny), context: context)
        let logits = try model.makeSession(maxContext: probe.tokens.count + 1).forward(probe.tokens, logits: .all)
        let want = probe.reference[k - 1]
        guard logits.count == want.count else { throw ImportError("logits of \(logits.count) values, want \(want.count)") }
        var worst = 0.0, sum = 0.0
        for (a, e) in zip(logits, want) {
            guard a.isFinite else { return (.infinity, .infinity) }
            let d = Double(abs(a - e) / (Self.atol + Self.rtol * abs(e)))
            worst = max(worst, d)
            sum += d * d
        }
        return (worst, (sum / Double(max(want.count, 1))).squareRoot())
    }

    func passes(_ arch: RValue, upTo k: Int) -> Bool {
        (1...k).allSatisfy { (score(arch, k: $0) ?? .infinity) <= 1 }
    }

    /// How far a description gets: layer prefixes that agree, then the
    /// error of the next (more prefixes first, then less error).
    struct Closeness: Comparable {
        let agree: Int
        let next: Double
        static func < (a: Self, b: Self) -> Bool { a.agree != b.agree ? a.agree > b.agree : a.next < b.next }
    }

    func closeness(_ arch: RValue) -> Closeness? {
        guard score(arch, k: 1) != nil else { return nil }
        let k = firstFailing(arch)
        return Closeness(agree: (k ?? probe.layers + 1) - 1, next: k.map { score(arch, k: $0) ?? .infinity } ?? 0)
    }

    func firstFailing(_ arch: RValue) -> Int? {
        (1...probe.layers).first { (score(arch, k: $0) ?? .infinity) > 1 }
    }

    // MARK: the base

    public struct Base {
        /// The recipe extended (a piece when `supplied` is not empty).
        public let recipe: String
        public let claimsType: Bool
        /// Lets supplied from `blocks` (a piece leaves them to its leaves).
        let supplied: [String: RValue]
        let architecture: RValue
        let reads: Set<String>
    }

    func evaluate(_ recipe: Recipe, config: [String: RValue]) throws -> (RValue, Set<String>) {
        let root = config.mapValues(\.json)
        let (a, reads) = try recipe.evaluateReading(root: root, outer: nil, wrapperModelType: nil)
        return (try a.jsonValue, reads)
    }

    /// Every recipe that reads the tiny config and runs it: the one that
    /// claims the model type first, then by how far each gets.
    func bases() throws -> [Base] {
        var found: [(Base, Closeness)] = []
        func consider(_ r: Recipe, supplied: [String: RValue], claims: Bool) {
            let a: RValue, reads: Set<String>
            do {
                let recipe = supplied.isEmpty ? r : try Self.extending(r.name, lets: supplied, book: book)
                (a, reads) = try evaluate(recipe, config: probe.tinyConfig)
            } catch {
                log("  candidate \(r.name): does not read the config (\(error))")
                return
            }
            guard let c = closeness(a) else {
                log("  candidate \(r.name): does not run (\(lastRunError ?? "?"))")
                return
            }
            let what = supplied.isEmpty ? "" : " + " + supplied.keys.sorted().joined(separator: ", ")
            log(String(format: "  candidate %@%@: %d layer prefixes agree, then %.3g", r.name, what, c.agree, c.next))
            found.append((Base(recipe: r.name, claimsType: claims, supplied: supplied, architecture: a, reads: reads), c))
        }
        let claimed = book.recipe(modelType: probe.modelType)
        for r in book.recipes where !r.modelTypes.isEmpty { consider(r, supplied: [:], claims: r.name == claimed?.name) }
        // Pieces with the lets their leaves would give, from `blocks`.
        for r in book.recipes where r.modelTypes.isEmpty {
            var supplied: [String: RValue] = [:]
            for _ in 0..<4 {
                do {
                    _ = try evaluate(try Self.extending(r.name, lets: supplied, book: book), config: probe.tinyConfig)
                    break
                } catch let e as RecipeError {
                    guard let name = Self.unknownName(e), let block = Self.blocks[name], supplied[name] == nil else { break }
                    supplied[name] = block
                } catch { break }
            }
            consider(r, supplied: supplied, claims: false)
        }
        guard !found.isEmpty else { throw ImportError("no recipe reads this config and runs the tiny model") }
        return found.sorted { $0.0.claimsType != $1.0.claimsType ? $0.0.claimsType : $0.1 < $1.1 }.map(\.0)
    }

    /// Lets a piece may leave to the recipes that extend it.
    static let blocks: [String: RValue] = [
        // A gated MLP on every layer (as decoder's ffns).
        "ffn": .obj(["dense": .obj(["intermediateSize": .str("$intermediate")])]),
    ]

    static func unknownName(_ e: RecipeError) -> String? {
        guard let r = e.message.range(of: "unknown name '$") else { return nil }
        return String(e.message[r.upperBound...].prefix { $0 != "'" })
    }

    /// A recipe extending `name` with `lets` (and `modelTypes`, `family`).
    static func extending(_ name: String, lets: [String: RValue], modelTypes: [String] = [], family: String? = nil,
                          architecture: [String: RValue] = [:], book: RecipeBook,
                          as fileName: String = "import") throws -> Recipe {
        var o: [String: RValue] = ["recipe": .num(1), "extends": .str(name), "let": .obj(lets),
                                   "modelTypes": .list(modelTypes.map { .str($0) }), "architecture": .obj(architecture)]
        if let family { o["family"] = .str(family) }
        let file = try Recipe.File(name: fileName, json: JSONSerialization.data(withJSONObject: RValue.obj(o).json))
        var files = book.files
        files[fileName] = file
        return try Recipe(file, files: files)
    }

    // MARK: the search

    struct Candidate {
        let arch: RValue
        let note: String
        /// Uniform changes before single-layer ones, then fewer.
        let rank: Int
        var scalars: [Scalar] = []
    }
    typealias Scalar = (path: [String], layer: Bool, key: String, transform: ImportTransform)

    /// Config keys that might hold a scalar: numeric, not read by the
    /// recipe, not 0 or 1.
    func scalarKeys(reads: Set<String>) -> [(String, Double)] {
        let ignore: Set<String> = ["initializer_range", "attention_dropout", "hidden_dropout", "embedding_dropout",
                                   "residual_dropout", "mlp_dropout", "pretraining_tp", "vocab_size", "hidden_size",
                                   "num_hidden_layers", "max_position_embeddings", "bos_token_id", "eos_token_id",
                                   "pad_token_id", "intermediate_size"]
        return probe.tinyConfig.compactMap { k, v in
            guard !reads.contains(k), !ignore.contains(k), !k.hasSuffix("_id"), !k.contains("eps"), case .num(let x) = v,
                  x != 0, x != 1, x.isFinite, x > 0 else { return nil }
            return (k, x)
        }.sorted { $0.0 < $1.0 }
    }

    func candidates(_ arch: RValue, layer i: Int, reads: Set<String>) -> [Candidate] {
        var out: [Candidate] = []
        let layers = arch.layerList
        guard i < layers.count else { return out }
        for s in ImportSwitch.layer where ImportSwitch.applies(s.path, to: layers[i]) {
            let cur = layers[i].at(s.path)
            if cur.isNull && s.absent == nil { continue }
            let current = cur.isNull ? s.absent! : cur
            for v in s.domain where v != current {
                let set = { (l: RValue) in l.setting(s.path, v == s.absent ? .null : v) }
                let all = layers.map { ImportSwitch.applies(s.path, to: $0) ? set($0) : $0 }
                out.append(Candidate(arch: arch.settingLayers(all), note: "layers[*].\(s.path.joined(separator: ".")) = \(v.canonical)",
                                     rank: 0))
                var one = layers
                one[i] = set(layers[i])
                out.append(Candidate(arch: arch.settingLayers(one), note: "layers[\(i)].\(s.path.joined(separator: ".")) = \(v.canonical)",
                                     rank: 2))
            }
        }
        for s in ImportSwitch.global {
            let cur = arch.at(s.path)
            let current = cur.isNull ? (s.absent ?? .null) : cur
            for v in s.domain where v != current {
                out.append(Candidate(arch: arch.setting(s.path, v), note: "\(s.path.joined(separator: ".")) = \(v.canonical)",
                                     rank: 1))
            }
        }
        // Every rope's interleaving at once.
        let inter = arch.at(["rope", "interleaved"]) == .bool(true)
        let flip = RValue.bool(!inter)
        var ropes = arch
        if !arch.at(["rope"]).isNull { ropes = ropes.setting(["rope", "interleaved"], flip) }
        ropes = ropes.settingLayers(layers.map { l in
            l.at(["mixer", "attention", "rope"]).isNull ? l : l.setting(["mixer", "attention", "rope", "interleaved"], flip)
        })
        out.append(Candidate(arch: ropes, note: "rope.interleaved = \(!inter) (every rope)", rank: 1))
        for (key, x) in scalarKeys(reads: reads) {
            for t in ImportTransform.allCases {
                let v = RValue.num(t.apply(x))
                for p in ImportSwitch.globalScalars {
                    out.append(Candidate(arch: arch.setting(p, v), note: "\(p.joined(separator: ".")) = \(t.rawValue)(\(key))",
                                         rank: 1, scalars: [(p, false, key, t)]))
                }
                for p in ImportSwitch.layerScalars where ImportSwitch.applies(p, to: layers[i]) {
                    let all = layers.map { ImportSwitch.applies(p, to: $0) ? $0.setting(p, v) : $0 }
                    out.append(Candidate(arch: arch.settingLayers(all), note: "layers[*].\(p.joined(separator: ".")) = \(t.rawValue)(\(key))",
                                         rank: 1, scalars: [(p, true, key, t)]))
                }
            }
        }
        return out
    }

    public struct Result {
        public let base: Base
        /// The description found for the tiny model.
        let architecture: RValue
        let changes: [ImportChange]
        public var changeDescriptions: [String] { changes.map(\.description) }
        /// The first prefix of layers that still disagrees (nil: all agree).
        public let failingLayers: Int?
        /// Config keys of the tiny model no recipe read (worth a look).
        public let unread: [String]
        public let notes: [String]
    }

    /// A search from one base.
    struct Outcome {
        let base: Base
        let architecture: RValue
        let scalars: [String: Scalar]
        let failing: Int?
        let notes: [String]
        let changes: [ImportChange]
    }

    func search(from b: Base, verbose: Bool) -> Outcome {
        let say: (String) -> Void = verbose ? log : { _ in }
        var arch = b.architecture
        var notes: [String] = []
        var scalars: [String: Scalar] = [:]
        var failing = firstFailing(arch)
        var rounds = 0
        while let k = failing, rounds < 32 {
            rounds += 1
            let before = score(arch, k: k) ?? .infinity
            say(String(format: "layers 1...%d disagree (%.3g x tolerance); searching layer %d", k, before, k - 1))
            let cands = candidates(arch, layer: k - 1, reads: b.reads)
            let scored = cands.compactMap { c in score(c.arch, k: k).map { (c, $0) } }
            var chosen: Candidate? = nil
            let order = { (x: (Candidate, Double), y: (Candidate, Double)) in
                x.0.rank != y.0.rank ? x.0.rank < y.0.rank : x.1 < y.1
            }
            for (c, _) in scored.filter({ $0.1 <= 1 }).sorted(by: order) where passes(c.arch, upTo: k) {
                chosen = c
                break
            }
            if chosen == nil, let (a, found) = scalarDescent(arch, base: b.architecture, k: k, reads: b.reads),
               passes(a, upTo: k) {
                chosen = Candidate(arch: a, note: found.map { "\($0.path.joined(separator: ".")) = \($0.transform.rawValue)(\($0.key))" }
                                                .joined(separator: "; "), rank: 3, scalars: found)
            }
            if chosen == nil {
                // Two switches wrong at once: pairs of the ones that helped most.
                let top = scored.filter { $0.1 < before }.sorted { $0.1 < $1.1 }.prefix(8).map(\.0)
                pairs: for (x, a) in top.enumerated() {
                    for c2 in candidates(a.arch, layer: k - 1, reads: b.reads) where top.dropFirst(x + 1).contains(where: { $0.note == c2.note }) {
                        if (score(c2.arch, k: k) ?? .infinity) <= 1, passes(c2.arch, upTo: k) {
                            chosen = Candidate(arch: c2.arch, note: a.note + "; " + c2.note, rank: 3,
                                               scalars: a.scalars + c2.scalars)
                            break pairs
                        }
                    }
                }
            }
            if chosen == nil {
                // Several wrong at once: keep the change that most lowers the
                // RMS error (by 1% at least; earlier prefixes still
                // agreeing) and go on; a later round may set the same field
                // again, and the pruning below drops what is not needed.
                let now = rms(arch, k: k) ?? .infinity
                chosen = cands.compactMap { c in rms(c.arch, k: k).map { (c, $0) } }
                    .filter { $0.1 < now * 0.99 }.sorted { $0.1 < $1.1 }
                    .first { k == 1 || passes($0.0.arch, upTo: k - 1) }?.0
            }
            guard let c = chosen else {
                let best = scored.min { $0.1 < $1.1 }
                notes.append(String(format: "layers 1...%d still disagree: %.3g x tolerance (best single change: %@ at %.3g)",
                                    k, before, best?.0.note ?? "none", best?.1 ?? .infinity))
                break
            }
            say("  kept: \(c.note)")
            for s in c.scalars { scalars[s.path.joined(separator: ".")] = s }
            arch = c.arch
            failing = firstFailing(arch)
        }
        if failing == nil { arch = prune(base: b.architecture, found: arch, scalars: &scalars) }
        return Outcome(base: b, architecture: arch, scalars: scalars, failing: failing, notes: notes,
                       changes: consolidate(base: b.architecture, found: arch,
                                           scalars: scalars.values.sorted { $0.path.lexicographicallyPrecedes($1.path) }))
    }

    /// Scalars wrong together: coordinate descent over the scalar fields
    /// (each set from an unread key by a transform, or left as the base
    /// has it), one field at a time to the value with the least RMS error
    /// at prefix k, until a sweep changes nothing. Nil when nothing helps.
    func scalarDescent(_ start: RValue, base: RValue, k: Int, reads: Set<String>) -> (RValue, [Scalar])? {
        let keys = scalarKeys(reads: reads)
        guard !keys.isEmpty, let begin = rms(start, k: k) else { return nil }
        let layers = start.layerList
        typealias Slot = (path: [String], layer: Bool)
        let slots: [Slot] = ImportSwitch.globalScalars.map { ($0, false) }
            + ImportSwitch.layerScalars.filter { p in layers.contains { ImportSwitch.applies(p, to: $0) } }.map { ($0, true) }
        func set(_ a: RValue, _ slot: Slot, _ v: RValue) -> RValue {
            guard slot.layer else { return a.setting(slot.path, v) }
            let bl = base.layerList
            return a.settingLayers(a.layerList.enumerated().map { i, l in
                guard ImportSwitch.applies(slot.path, to: l) else { return l }
                return l.setting(slot.path, v.isNull && i < bl.count ? bl[i].at(slot.path) : v)
            })
        }
        var cur = start, best = begin
        var chosen: [String: Scalar] = [:]
        func options(_ slot: Slot) -> [(RValue, Scalar?)] {
            var out: [(RValue, Scalar?)] = [(slot.layer ? .null : base.at(slot.path), nil)]
            for (key, x) in keys {
                for t in ImportTransform.allCases { out.append((.num(t.apply(x)), (slot.path, slot.layer, key, t))) }
            }
            return out
        }
        func take(_ trial: RValue, _ e: Double, _ picks: [(Slot, Scalar?)]) {
            cur = trial; best = e
            for (slot, sc) in picks { chosen[slot.path.joined(separator: ".")] = sc }
            if verbose {
                log(String(format: "    descent: %@ (rms %.3g, worst %.3g)", picks.map { slot, sc in
                    slot.path.joined(separator: ".") + " = " + (sc.map { "\($0.transform.rawValue)(\($0.key))" } ?? "base")
                }.joined(separator: ", "), e, score(trial, k: k) ?? .infinity))
            }
        }
        for _ in 0..<4 {
            // One field at a time, each to its best value.
            for _ in 0..<6 {
                var moved = false
                for slot in slots {
                    var pick: (RValue, Double, Scalar?)? = nil
                    for (v, sc) in options(slot) {
                        let trial = set(cur, slot, v)
                        if let e = rms(trial, k: k), e < (pick?.1 ?? best * 0.999) { pick = (trial, e, sc) }
                    }
                    if let (t, e, sc) = pick { take(t, e, [(slot, sc)]); moved = true }
                }
                if !moved { break }
            }
            if (score(cur, k: k) ?? .infinity) <= 1 { break }
            // Two fields at once (norms make ratios, not values, matter).
            var pick: (RValue, Double, [(Slot, Scalar?)])? = nil
            for (x, s1) in slots.enumerated() {
                for s2 in slots.dropFirst(x + 1) {
                    for (v1, c1) in options(s1) {
                        let a1 = set(cur, s1, v1)
                        for (v2, c2) in options(s2) {
                            let trial = set(a1, s2, v2)
                            if let e = rms(trial, k: k), e < (pick?.1 ?? best * 0.999) { pick = (trial, e, [(s1, c1), (s2, c2)]) }
                        }
                    }
                }
            }
            guard let (t, e, picks) = pick else { break }
            take(t, e, picks)
        }
        return best < begin ? (cur, Array(chosen.values)) : nil
    }

    /// `found` with each difference from `base` undone where every layer
    /// prefix still agrees without it.
    func prune(base: RValue, found: RValue, scalars: inout [String: Scalar]) -> RValue {
        var cur = found
        func keep(_ trial: RValue) -> Bool {
            guard firstFailing(trial) == nil else { return false }
            cur = trial
            return true
        }
        for p in ImportSwitch.global.map(\.path) + ImportSwitch.globalScalars where cur.at(p) != base.at(p) {
            if keep(cur.setting(p, base.at(p))) { scalars[p.joined(separator: ".")] = nil }
        }
        let wasInterleaved = base.at(["rope", "interleaved"]) == .bool(true)
        if (cur.at(["rope", "interleaved"]) == .bool(true)) != wasInterleaved,
           let t = Self.apply(.ropeInterleaved(wasInterleaved), to: cur, config: [:], defaults: [:]) {
            _ = keep(t)
        }
        let bl = base.layerList
        for p in ImportSwitch.layer.map(\.path) + ImportSwitch.layerScalars {
            let diff = cur.layerList.indices.filter { $0 < bl.count && cur.layerList[$0].at(p) != bl[$0].at(p) }
            guard !diff.isEmpty else { continue }
            var all = cur.layerList
            for i in diff { all[i] = all[i].setting(p, bl[i].at(p)) }
            if keep(cur.settingLayers(all)) { scalars[p.joined(separator: ".")] = nil; continue }
            for i in diff {
                var one = cur.layerList
                one[i] = one[i].setting(p, bl[i].at(p))
                _ = keep(cur.settingLayers(one))
            }
        }
        return cur
    }

    public func run() throws -> Result {
        let all = try bases()
        var best: Outcome? = nil
        for b in all {
            let o = search(from: b, verbose: verbose)
            let what = b.supplied.isEmpty ? b.recipe : b.recipe + " + " + b.supplied.keys.sorted().joined(separator: ", ")
            log("from \(what): " + (o.failing == nil ? "agrees with \(o.changes.count) change(s)"
                                                    : "layers 1...\(o.failing!) still disagree"))
            func better(_ x: Outcome, _ y: Outcome) -> Bool {
                if (x.failing == nil) != (y.failing == nil) { return x.failing == nil }
                if x.failing == nil { return x.changes.count < y.changes.count }
                return x.failing! > y.failing!
            }
            if best == nil || better(o, best!) { best = o }
            if o.failing == nil, o.changes.isEmpty { break }
        }
        let o = search(from: best!.base, verbose: true)
        let unread = probe.tinyConfig.keys.filter { !o.base.reads.contains($0) }.sorted() + Self.unreadRope(probe)
        return Result(base: o.base, architecture: o.architecture, changes: o.changes, failingLayers: o.failing,
                      unread: unread, notes: o.notes)
    }

    /// Rope settings `parseRope` does not know: they may act only on
    /// positions past the probe's few tokens.
    static func unreadRope(_ p: ImportProbe) -> [String] {
        let known: Set<String> = ["rope_type", "type", "rope_theta", "factor", "beta_fast", "beta_slow", "mscale", "mscale_all_dim",
                                  "original_max_position_embeddings", "attention_factor", "truncate", "low_freq_factor",
                                  "high_freq_factor", "short_factor", "long_factor", "partial_rotary_factor", "mrope_interleaved",
                                  "mrope_section", "llama_4_scaling_beta"]
        return ["rope_parameters", "rope_scaling"].flatMap { k in
            (p.tinyConfig[k]?.members ?? [:]).filter { !known.contains($0.key) && $0.value.members == nil && !$0.value.isNull }
                .keys.sorted().map { "\(k).\($0)" }
        }
    }

    // MARK: consolidation

    func consolidate(base: RValue, found: RValue, scalars: [Scalar]) -> [ImportChange] {
        var out: [ImportChange] = []
        let scalarPaths = Set(scalars.map { $0.path.joined(separator: ".") })
        // Rope interleaving first: it touches the model's and every layer's rope.
        var b = base
        let ropeFound = found.at(["rope", "interleaved"]) == .bool(true)
        if ropeFound != (base.at(["rope", "interleaved"]) == .bool(true)) {
            out.append(.ropeInterleaved(ropeFound))
            b = Self.apply(.ropeInterleaved(ropeFound), to: b, config: [:], defaults: [:]) ?? b
        }
        for s in scalars { out.append(.scalar(path: s.path, layer: s.layer, key: s.key, transform: s.transform)) }
        for s in ImportSwitch.global where b.at(s.path) != found.at(s.path) && !scalarPaths.contains(s.path.joined(separator: ".")) {
            out.append(.global(path: s.path, value: found.at(s.path)))
        }
        let bl = b.layerList, fl = found.layerList
        for s in ImportSwitch.layer {
            let path = s.path
            if scalarPaths.contains(path.joined(separator: ".")) { continue }
            var changed: [Int: RValue] = [:]
            var having: [Int] = []
            for i in bl.indices where ImportSwitch.applies(path, to: bl[i]) {
                having.append(i)
                if bl[i].at(path) != fl[i].at(path) { changed[i] = fl[i].at(path) }
            }
            guard !changed.isEmpty else { continue }
            let values = Set(changed.values.map(\.canonical))
            if values.count == 1, changed.count == having.count {
                out.append(.uniform(path: path, value: changed.first!.value))
            } else if values.count == 1, let (key, match) = patternKey(changed: Set(changed.keys), having: having) {
                out.append(.pattern(path: path, value: changed.first!.value, key: key, match: match))
            } else {
                out.append(.literal(path: path, layers: changed))
            }
        }
        return out
    }

    /// A config list (of the tiny model) whose entry is one value exactly at
    /// the changed layers.
    func patternKey(changed: Set<Int>, having: [Int]) -> (String, RValue)? {
        for (k, v) in probe.tinyConfig.sorted(by: { $0.key < $1.key }) {
            guard let l = v.items, l.count == probe.layers else { continue }
            for m in Set(l.map(\.canonical)) {
                let match = l.first { $0.canonical == m }!
                if having.allSatisfy({ (l[$0] == match) == changed.contains($0) }) { return (k, match) }
            }
        }
        return nil
    }

    // MARK: applying changes

    /// `arch` with `change` made, reading scalars and patterns from `config`
    /// (nil: a value it needs is missing).
    static func apply(_ change: ImportChange, to arch: RValue, config: [String: RValue],
                      defaults: [String: RValue]) -> RValue? {
        let layers = arch.layerList
        switch change {
        case .global(let path, let v):
            return arch.setting(path, v)
        case .ropeInterleaved(let b):
            var a = arch
            if !a.at(["rope"]).isNull { a = a.setting(["rope", "interleaved"], b ? .bool(true) : .null) }
            return a.settingLayers(layers.map { l in
                l.at(["mixer", "attention", "rope"]).isNull ? l
                    : l.setting(["mixer", "attention", "rope", "interleaved"], b ? .bool(true) : .null)
            })
        case .uniform(let path, let v):
            return arch.settingLayers(layers.map { ImportSwitch.applies(path, to: $0) ? $0.setting(path, v) : $0 })
        case .pattern(let path, let v, let key, let match):
            guard let l = config[key]?.items, l.count == layers.count else { return nil }
            return arch.settingLayers(layers.indices.map { i in
                ImportSwitch.applies(path, to: layers[i]) && l[i] == match ? layers[i].setting(path, v) : layers[i]
            })
        case .scalar(let path, let layer, let key, let t):
            guard let x = (config[key] ?? defaults[key])?.number else { return nil }
            let v = RValue.num(t.apply(x))
            return layer ? arch.settingLayers(layers.map { ImportSwitch.applies(path, to: $0) ? $0.setting(path, v) : $0 })
                         : arch.setting(path, v)
        case .literal(let path, let changed):
            return arch.settingLayers(layers.indices.map { i in changed[i].map { layers[i].setting(path, $0) } ?? layers[i] })
        }
    }
}
