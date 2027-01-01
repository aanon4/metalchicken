import Foundation

// Drafting without running anything (`metalchicken import`): a checkpoint's
// config.json and the headers of its weight files say which recipe reads
// it, as the engine's own loader finds every tensor it wants, at the shape
// it wants, and no other. Nothing here can tell what the numbers and the
// order of operations should be: that takes transformers (`ImportProbe`).

/// What the weight files hold: their headers in sparse files of the full
/// size (zeros, no disk used), so that `Model` loads them as it would the
/// checkpoint.
enum WeightHeaders {
    /// Writes `header` (a safetensors file's first bytes: length and JSON)
    /// as a sparse file of `size` bytes or so. F16 is written as BF16, as the
    /// converter would make it (same shapes and sizes).
    static func write(_ header: Data, size: Int, to url: URL) throws {
        let length = header.prefix(8).enumerated().reduce(0) { $0 | Int($1.element) << (8 * $1.offset) }
        guard length > 0, header.count == 8 + length, size >= header.count,
              var text = String(data: header.dropFirst(8), encoding: .utf8) else {
            throw ImportError("\(url.lastPathComponent): not a safetensors header")
        }
        text = text.replacing(#/"dtype"\s*:\s*"F16"/#, with: "\"dtype\":\"BF16\"")
        var body = Data(text.utf8)
        while body.count % 8 != 0 { body.append(0x20) }
        var out = withUnsafeBytes(of: UInt64(body.count).littleEndian) { Data($0) }
        out.append(body)
        try out.write(to: url)
        let f = try FileHandle(forWritingTo: url)
        defer { try? f.close() }
        try f.truncate(atOffset: UInt64(8 + body.count + size - header.count))
        // Int4 matrices keep [out, in] as data, which the loader checks:
        // the packed values (8 to a word) say it too.
        let tensors = try JSONSerialization.jsonObject(with: body) as? [String: Any] ?? [:]
        for (name, t) in tensors where name.hasSuffix(".weight_shape") {
            guard let t = t as? [String: Any], let at = (t["data_offsets"] as? [Int])?.first, let type = t["dtype"] as? String,
                  let packed = tensors[name.dropLast("shape".count) + "packed"] as? [String: Any],
                  let shape = packed["shape"] as? [Int], shape.count == 2, t["shape"] as? [Int] == [2] else { continue }
            let values = [shape[0], shape[1] * 8]
            try f.seek(toOffset: UInt64(8 + body.count + at))
            if type == "I32" { try f.write(contentsOf: values.map { Int32($0) }.withUnsafeBytes { Data($0) }) }
            if type == "I64" { try f.write(contentsOf: values.map { Int64($0) }.withUnsafeBytes { Data($0) }) }
        }
    }

    /// The headers of `files` (safetensors) of a hub repo, in `directory`.
    static func fetch(_ files: [HubFile], repo: String, revision: String, hub: any HubHeaders, to directory: URL,
                      first: Int = 1 << 20) throws {
        final class Failure: @unchecked Sendable { let lock = NSLock(); var error: Error? }
        let failure = Failure(), lanes = min(8, files.count)
        DispatchQueue.concurrentPerform(iterations: lanes) { lane in
            for f in stride(from: lane, to: files.count, by: lanes).map({ files[$0] }) {
                do {
                    var data = try hub.bytes(repo: repo, revision: revision, path: f.path, offset: 0, count: min(Int(f.size), first))
                    let length = data.prefix(8).enumerated().reduce(0) { $0 | Int($1.element) << (8 * $1.offset) }
                    guard data.count >= 8, length > 0, length <= SafeTensorsFile.maxHeaderLength, 8 + length <= Int(f.size) else {
                        throw ImportError("\(f.path): not a safetensors file")
                    }
                    if data.count < 8 + length {
                        data += try hub.bytes(repo: repo, revision: revision, path: f.path, offset: data.count, count: 8 + length - data.count)
                    }
                    try write(data.prefix(8 + length), size: Int(f.size), to: directory.appendingPathComponent(f.path))
                } catch {
                    failure.lock.lock(); failure.error = failure.error ?? error; failure.lock.unlock()
                    return
                }
            }
        }
        if let e = failure.error { throw e }
    }
}

/// A checkpoint's tensors as a reader of its modelling code would list them:
/// the kinds of layer (layers holding the same tensors at the same shapes)
/// and everything outside the layers. Said when no recipe fits.
struct WeightContents {
    let lines: [String]

    init(_ store: WeightStore) {
        var layers: [String: [Int: [String]]] = [:]   // by the layers' root
        var outside: [String: Int] = [:]
        for n in store.tensorNames {
            let shape = (try? store.info(n).shape) ?? []
            guard let m = n.firstMatch(of: #/^((?:.*?\.)?layers\.)(\d+)\.(.+)$/#), let i = Int(m.output.2) else {
                outside["\(WeightFit.pattern(n)) \(shape)", default: 0] += 1
                continue
            }
            layers[String(m.output.1), default: [:]][i, default: []].append("\(WeightFit.pattern(String(m.output.3))) \(shape)")
        }
        var out: [String] = []
        for (root, byLayer) in layers.sorted(by: { $0.key < $1.key }) {
            var kinds: [(tensors: [String], layers: [Int])] = []
            for (i, tensors) in byLayer.sorted(by: { $0.key < $1.key }) {
                if let k = kinds.firstIndex(where: { $0.tensors == tensors }) { kinds[k].layers.append(i) }
                else { kinds.append((tensors, [i])) }
            }
            for k in kinds.prefix(8) {
                out.append("\(root)N for N = \(Self.ranges(k.layers)): \(Self.list(Self.counted(k.tensors)))")
            }
            if kinds.count > 8 { out.append("\(root)N: \(kinds.count - 8) more kinds of layer") }
        }
        if !outside.isEmpty { out.append("outside the layers: " + Self.list(outside)) }
        lines = out
    }

    private static func counted(_ t: [String]) -> [String: Int] { t.reduce(into: [:]) { $0[$1, default: 0] += 1 } }
    private static func list(_ d: [String: Int]) -> String {
        d.keys.sorted().prefix(40).map { d[$0]! > 1 ? "\($0) x \(d[$0]!)" : $0 }.joined(separator: ", ")
            + (d.count > 40 ? ", and \(d.count - 40) more" : "")
    }

    /// [0, 1, 2, 5] -> "0-2, 5".
    static func ranges(_ v: [Int]) -> String {
        var runs: [(Int, Int)] = []
        for i in v { if let l = runs.last, l.1 + 1 == i { runs[runs.count - 1].1 = i } else { runs.append((i, i)) } }
        return runs.map { $0.0 == $0.1 ? "\($0.0)" : "\($0.0)-\($0.1)" }.joined(separator: ", ")
    }
}

extension RecipeBook {
    /// Keys of `config` that no recipe names, but for those that say nothing
    /// about the forward pass.
    func unknownKeys(_ config: [String: RValue]) -> [String] {
        var named: Set<String> = []
        func walk(_ v: RValue) {
            if let s = v.string { named.formUnion(s.split { !($0.isLetter || $0.isNumber || $0 == "_") }.map(String.init)) }
            v.items?.forEach(walk)
            v.members?.values.forEach(walk)
        }
        for f in files.values { [f.lets, f.checks, f.architecture].forEach { $0.values.forEach(walk) } }
        return config.keys.filter { !named.contains($0) && !WeightImport.notTheForwardPass.contains($0) }.sorted()
    }
}

/// How a description fits a checkpoint's tensors.
struct WeightFit {
    /// Why the engine cannot load it (nil: it can).
    var error: String?
    /// Tensors of the decoder nothing reads, by pattern ("layers.N.x").
    var unused: [String: Int] = [:]
    /// Tensors outside the decoder (a vision tower, an MTP head, a stored
    /// copy of a tied head).
    var other: [String: Int] = [:]
    var fits: Bool { error == nil && unused.isEmpty }

    static func pattern(_ name: String) -> String { name.replacing(#/(^|\.)\d+(?=\.|$)/#) { "\($0.output.1)N" } }

    init(_ arch: RValue, store: WeightStore, context: MetalContext) {
        store.startRecording()
        let model: Model
        do { model = try Model(arch: .from(arch), store: store, context: context) } catch {
            self.error = "\(error)"
            return
        }
        withExtendedLifetime(model) {}
        let used = store.used
        // The decoder: what the layers' names start with.
        let roots = Set(used.compactMap { n in n.range(of: "layers.").map { String(n[..<$0.lowerBound]) } })
        for n in store.tensorNames where !used.contains(n) && !n.hasSuffix("rotary_emb.inv_freq") {
            let own = roots.contains { r in
                guard n.hasPrefix(r) else { return false }
                // With no root ("layers.0..."), only the layers are surely the decoder's.
                return !r.isEmpty && !Self.elsewhere(n.dropFirst(r.count)) || n.hasPrefix(r + "layers.")
            }
            if own { unused[Self.pattern(n), default: 0] += 1 } else { other[Self.pattern(n), default: 0] += 1 }
        }
    }

    /// Parts of a multimodal wrapper beside the decoder ("model.vision_tower...").
    private static func elsewhere(_ rest: Substring) -> Bool {
        ["vis", "audio", "image", "video", "multi_modal", "mm_", "patch", "projector", "mtp", "language_model", "embed_vision", "embed_audio"]
            .contains { rest.hasPrefix($0) }
    }
}

/// A recipe for a checkpoint from its config and headers alone.
struct WeightImport {
    let drafter: Importer
    let store: WeightStore
    let context: MetalContext
    let log: (String) -> Void

    struct Found {
        let result: Importer.Result
        let fit: WeightFit
        /// Other recipes that fit as well (their descriptions differ).
        let alternatives: [String]
    }

    private struct Trial {
        let base: Importer.Base
        var arch: RValue        // on the text config
        var changes: [ImportChange] = []
        var fit: WeightFit
        var unread: Int
        func better(than o: Trial) -> Bool {
            if (fit.error == nil) != (o.fit.error == nil) { return fit.error == nil }
            if fit.unused.count != o.fit.unused.count { return fit.unused.count < o.fit.unused.count }
            if base.claimsType != o.base.claimsType { return base.claimsType }
            if changes.count != o.changes.count { return changes.count < o.changes.count }
            return unread < o.unread
        }
    }

    /// The best-fitting recipe: the one that claims the model type if it
    /// fits, else whichever does, with at most four of the engine's switches
    /// changed. Nil: no recipe reads the config.
    func run() throws -> Found? {
        let probe = drafter.probe, book = drafter.book
        let claimed = book.recipe(modelType: probe.modelType)
        var trials: [Trial] = []
        func consider(_ r: Recipe) {
            do {
                let (text, reads) = try drafter.evaluate(r, config: probe.tinyConfig)
                let (real, _) = try drafter.evaluateReal(r, resolved: false)
                let base = Importer.Base(recipe: r.name, claimsType: r.name == claimed?.name, supplied: [:], architecture: text, reads: reads)
                let fit = WeightFit(real, store: store, context: context)
                trials.append(Trial(base: base, arch: text, fit: fit, unread: Self.unread(probe, reads).count))
                log("  \(r.name): " + (fit.error.map { "does not load (\($0))" }
                    ?? (fit.unused.isEmpty ? "every weight has its place" : "\(fit.unused.count) kind(s) of weights unused")))
            } catch { log("  \(r.name): does not read the config (\(error))") }
        }
        if let claimed {
            consider(claimed)
            if trials.first?.fit.fits != true { log("  (the recipe for \(probe.modelType) does not fit; trying the others)") }
        }
        if trials.first?.fit.fits != true {
            for r in book.recipes where !r.modelTypes.isEmpty && r.name != claimed?.name { consider(r) }
        }
        guard var best = trials.min(by: { $0.better(than: $1) }) else { return nil }
        if !best.fit.fits {
            // Switches that make more of the weights fit, from the closest few.
            for start in trials.sorted(by: { $0.better(than: $1) }).prefix(4) {
                var t = start
                for _ in 0..<4 where !t.fit.fits {
                    guard let next = Self.changes(t.arch).compactMap({ c -> Trial? in
                        guard let text = Importer.apply(c, to: t.arch, config: probe.tinyConfig, defaults: [:]) else { return nil }
                        var n = t
                        n.arch = text
                        n.changes.append(c)
                        n.fit = WeightFit(text, store: store, context: context)
                        return n.fit.error == nil && (t.fit.error != nil || n.fit.unused.count < t.fit.unused.count) ? n : nil
                    }).min(by: { $0.better(than: $1) }) else { break }
                    t = next
                }
                if t.better(than: best) { best = t }
                if best.fit.fits { break }
            }
        }
        let alternatives = best.fit.fits && best.changes.isEmpty && !best.base.claimsType
            ? trials.filter { $0.fit.fits && $0.base.recipe != best.base.recipe
                && $0.arch.setting(["family"], .null).canonical != best.arch.setting(["family"], .null).canonical }.map(\.base.recipe) : []
        return Found(result: .init(base: best.base, architecture: best.arch, changes: best.changes, failingLayers: nil,
                                   unread: Self.unread(probe, best.base.reads), notes: []),
                     fit: best.fit, alternatives: alternatives)
    }

    /// Keys that say nothing about the forward pass.
    static let notTheForwardPass: Set<String> = ["architectures", "initializer_range", "transformers_version", "torch_dtype", "dtype", "use_cache",
                                  "auto_map", "_name_or_path", "model_type", "attention_dropout", "pretraining_tp"]

    private static func unread(_ p: ImportProbe, _ reads: Set<String>) -> [String] {
        p.tinyConfig.keys.filter { !reads.contains($0) && !notTheForwardPass.contains($0) }.sorted()
    }

    /// Every switch, model-wide, away from what `arch` has.
    private static func changes(_ arch: RValue) -> [ImportChange] {
        var out: [ImportChange] = []
        for s in ImportSwitch.global {
            let cur = Importer.effective(arch.at(s.path), path: s.path, layer: false)
            out += s.domain.filter { $0 != cur }.map { .global(path: s.path, value: $0) }
        }
        for s in ImportSwitch.layer {
            let on = arch.layerList.filter { ImportSwitch.applies(s.path, to: $0) }
            guard !on.isEmpty, s.absent != nil || on.contains(where: { !$0.at(s.path).isNull }) else { continue }
            out += s.domain.filter { v in on.contains { Importer.effective($0.at(s.path), path: s.path, layer: true) != v } }
                .map { .uniform(path: s.path, value: $0) }
        }
        return out
    }
}
