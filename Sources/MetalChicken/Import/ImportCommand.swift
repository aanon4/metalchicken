import Foundation

/// Parts of files from the hub (`HubClient`), or a stand-in in tests.
protocol HubHeaders: Sendable {
    func files(repo: String, revision: String) throws -> [HubFile]
    func commit(repo: String, revision: String) throws -> String
    func bytes(repo: String, revision: String, path: String, offset: Int, count: Int) throws -> Data
}
extension HubClient: HubHeaders {}

/// `metalchicken import`: a recipe and an instance for a model, from the hub
/// (ORG/NAME[@REVISION]; its weights are not downloaded, only their
/// headers), a checkpoint folder, or a probe folder.
///
/// 1. The weights: which recipe gives every tensor a place (`WeightImport`).
/// 2. transformers, run by `ReferencePython`: a tiny random model of the same
///    class, which the search must reproduce exactly (`Importer`); the result
///    must fit the weights too. Where transformers does not know the model,
///    or with `check` false, the draft of step 1 is written, marked
///    unverified.
///
/// The instance also gets the thinking modes its chat template offers
/// (`ThinkingImport`); `thinking(log:)` finds only those.
public struct ImportCommand {
    public var source: String
    /// Where Recipes/, Instances/ and probe/ go (default import-NAME here; a
    /// probe folder: itself).
    public var output: URL?
    public var hide: Set<String> = []
    public var check = true
    public var verbose = false
    var hub: any HubHeaders = HubClient()
    /// Makes the probe (config folder, output folder, repo, revision); nil: `ReferencePython`.
    var probe: ((URL, URL, String?, String?) throws -> Void)?

    public init(source: String) { self.source = source }

    /// How a run ended.
    public enum Outcome: Equatable, Sendable {
        /// Agrees with transformers on the tiny model (and fits the weights).
        case checked
        /// Fits the weights; nothing else is known.
        case unverified
        /// Nothing written.
        case failed
    }

    /// A model's config and, where there are any, its weights' headers.
    struct Material {
        var config: [String: RValue]
        var configDirectory: URL
        var store: WeightStore?
        var repo: String?, revision: String?
        var name: String
        /// Why there is no store.
        var noStore: String?
    }

    static func parse(_ source: String) -> (repo: String, revision: String)? {
        var s = source
        for p in ["https://huggingface.co/", "huggingface.co/"] where s.hasPrefix(p) { s.removeFirst(p.count) }
        let parts = s.split(separator: "@", maxSplits: 1, omittingEmptySubsequences: false).map(String.init)
        let ok = #/[A-Za-z0-9][A-Za-z0-9._\-]*/#
        let names = parts[0].split(separator: "/", omittingEmptySubsequences: false)
        guard names.count == 2, names.allSatisfy({ $0.wholeMatch(of: ok) != nil }) else { return nil }
        let rev = parts.count > 1 ? parts[1] : "main"
        guard rev.wholeMatch(of: #/[A-Za-z0-9][A-Za-z0-9._\-\/]*/#) != nil, !rev.contains("..") else { return nil }
        return (parts[0], rev)
    }

    /// From the hub: config.json and the weight files' headers in `work`.
    func fetch(repo: String, revision: String, work: URL, log: (String) -> Void) throws -> Material {
        let commit = try hub.commit(repo: repo, revision: revision)
        let files = try hub.files(repo: repo, revision: commit)
        guard let config = files.first(where: { $0.path == "config.json" }), config.size < 64 << 20 else {
            throw ImportError("\(repo) has no config.json" + (files.contains { $0.path == "params.json" }
                ? ": it is published in Mistral's own format only (params.json), which metalchicken import does not read" : ""))
        }
        let data = try hub.bytes(repo: repo, revision: commit, path: "config.json", offset: 0, count: Int(config.size))
        try data.write(to: work.appendingPathComponent("config.json"))
        try fetchTemplate(files, repo: repo, revision: commit, to: work)
        var m = Material(config: try Self.config(data), configDirectory: work, repo: repo, revision: commit,
                         name: String(repo.split(separator: "/")[1]).lowercased())
        // The files at the top (another format may sit in a folder); beside
        // model-*.safetensors, consolidated ones are a second copy.
        var weights = files.filter { $0.path.hasSuffix(".safetensors") && !$0.path.contains("/") }
        if weights.contains(where: { $0.path.hasPrefix("model") }) { weights.removeAll { !$0.path.hasPrefix("model") } }
        guard !weights.isEmpty else { m.noStore = "no .safetensors files"; return m }
        log("reading the headers of \(weights.count) weight file(s) (\(weights.reduce(0) { $0 + $1.size } / 1_000_000_000) GB, not downloaded)")
        let dir = work.appendingPathComponent("weights")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try WeightHeaders.fetch(weights, repo: repo, revision: commit, hub: hub, to: dir)
        do { m.store = try WeightStore(directory: dir) } catch let e as SafeTensorsError { m.noStore = "\(e)" }
        return m
    }

    /// Where a chat template may be.
    static let templateFiles = ["chat_template.jinja", "tokenizer_config.json"]

    func fetchTemplate(_ files: [HubFile], repo: String, revision: String, to dir: URL) throws {
        for name in Self.templateFiles {
            guard let f = files.first(where: { $0.path == name }), f.size < 64 << 20 else { continue }
            try hub.bytes(repo: repo, revision: revision, path: name, offset: 0, count: Int(f.size)).write(to: dir.appendingPathComponent(name))
        }
    }

    /// The thinking modes of the folder's chat template (nil: it has none
    /// that can be read).
    static func thinking(_ dir: URL, log: (String) -> Void) -> ThinkingImport? {
        do {
            guard let t = try ChatTemplate.load(directory: dir) else { log("thinking       no chat template"); return nil }
            let d = try ThinkingImport(t)
            d.report(log)
            return d
        } catch { log("thinking       the chat template cannot be read: \(error)"); return nil }
    }

    /// Only the thinking modes: for an instance that is already here. Reads
    /// the chat template and nothing else.
    public func thinking(log: (String) -> Void) throws -> Outcome {
        let fm = FileManager.default, path = URL(fileURLWithPath: source)
        if fm.fileExists(atPath: path.path) { return Self.thinking(path, log: log) == nil ? .failed : .checked }
        guard let (repo, rev) = Self.parse(source) else {
            throw ImportError("\(source): neither a folder nor a Hugging Face model (ORG/NAME[@REVISION])")
        }
        let work = fm.temporaryDirectory.appendingPathComponent("chicken-import-\(UUID().uuidString)")
        try fm.createDirectory(at: work, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: work) }
        let commit = try hub.commit(repo: repo, revision: rev), files = try hub.files(repo: repo, revision: commit)
        try fetchTemplate(files, repo: repo, revision: commit, to: work)
        log("model          \(repo), revision \(commit)")
        return Self.thinking(work, log: log) == nil ? .failed : .checked
    }

    static func config(_ data: Data) throws -> [String: RValue] {
        guard let c = try ModelArchitecture.configObject(data).flatMap({ RValue($0).members }) else { throw ImportError("config.json: not an object") }
        return c
    }

    func local(_ dir: URL) throws -> Material {
        let data = try Data(contentsOf: dir.appendingPathComponent("config.json"))
        let source = ModelSource.of(directory: dir)
        var m = Material(config: try Self.config(data), configDirectory: dir, repo: source?.repo, revision: source?.revision,
                         name: (source?.repo.split(separator: "/").last.map(String.init) ?? dir.lastPathComponent).lowercased())
        do { m.store = try WeightStore(directory: dir) } catch { m.noStore = "\(error)" }
        return m
    }

    public func run(log: @escaping (String) -> Void) throws -> Outcome {
        let fm = FileManager.default
        // At float32 accuracy: this Mac's own settings may round what is compared with transformers.
        var tuning = try MetalContext().tuning
        tuning.numerics.tensorHalves = 2
        let context = try MetalContext(tuning: tuning), book = try RecipeBook.standard()
        let path = URL(fileURLWithPath: source)
        if fm.fileExists(atPath: path.appendingPathComponent("probe.json").path) {
            let d = try search(ImportProbe(directory: path), book: book, context: context, log: log)
            guard let d else { return .failed }
            try write(d, to: output ?? path, log: log)
            return .checked
        }
        let work = fm.temporaryDirectory.appendingPathComponent("chicken-import-\(UUID().uuidString)")
        try fm.createDirectory(at: work, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: work) }
        var m: Material
        if fm.fileExists(atPath: path.appendingPathComponent("config.json").path) { m = try local(path) }
        else if !fm.fileExists(atPath: path.path), let (repo, rev) = Self.parse(source) { m = try fetch(repo: repo, revision: rev, work: work, log: log) }
        else { throw ImportError("\(source): neither a folder with config.json nor a Hugging Face model (ORG/NAME[@REVISION])") }
        // Formats `metalchicken convert` rewrites: the tensors are not yet the ones the engine loads.
        let quantized = (m.config["text_config"]?.members?["quantization_config"] ?? m.config["quantization_config"])?.members?["quant_method"]?.string
        if let quantized, quantized != "compressed-tensors" {
            m.store = nil
            m.noStore = "stored as \(quantized), which `metalchicken convert` rewrites first"
        } else if m.store?.tensorNames.contains(where: Self.isFused) == true {
            m.store = nil
            m.noStore = "its experts are fused, which `metalchicken convert` splits first"
        }
        let out = output ?? URL(fileURLWithPath: "import-\(m.name)")

        // 1. The weights.
        let plain = try ImportProbe(config: m.config, repo: m.repo, revision: m.revision)
        log("model          \(plain.className), type \(plain.modelType), \(plain.layers) layers" + (m.revision.map { ", revision \($0)" } ?? ""))
        var found: WeightImport.Found?
        let drafter = try Importer(probe: plain, recipes: book, hide: hide, context: context, log: log)
        if let store = m.store {
            log("fitting the recipes to the weights' names and shapes")
            found = try WeightImport(drafter: drafter, store: store, context: context, log: log).run()
            if let f = found { Self.report(f.fit, "recipe \(f.result.base.recipe)", f.result.changeDescriptions, log) }
            else { log("weights        no recipe reads this config") }
        } else { log("weights        not compared: \(m.noStore ?? "none")") }

        // 2. transformers.
        var unchecked = "--no-check"
        if check {
            let make = probe ?? { try ReferencePython(log: log).probe(config: $0, out: $1, repo: $2, revision: $3) }
            let probeDir = out.appendingPathComponent("probe")
            log("checking against transformers")
            do {
                let clean = work.appendingPathComponent("config")
                try fm.createDirectory(at: clean, withIntermediateDirectories: true)
                try fm.copyItem(at: m.configDirectory.appendingPathComponent("config.json"), to: clean.appendingPathComponent("config.json"))
                try fm.createDirectory(at: probeDir, withIntermediateDirectories: true)
                try make(clean, probeDir, m.repo, m.revision)
                try Self.splitExperts(in: probeDir.appendingPathComponent("tiny"))
                guard let d = try search(ImportProbe(directory: probeDir), book: book, context: context, log: log) else { return .failed }
                if let store = m.store {
                    let fit = WeightFit(d.architecture, store: store, context: context)
                    Self.report(fit, "the checked recipe", [], log)
                    guard fit.fits else {
                        log("result         agrees with transformers but not with the weights: nothing written")
                        return .failed
                    }
                }
                try write(d, to: out, thinking: Self.thinking(m.configDirectory, log: log), log: log)
                log("CHECKED        matches transformers on a tiny random model; the real weights are still to be compared")
                return .checked
            } catch let e as ReferencePython.Unsupported {
                try? fm.removeItem(at: probeDir)
                unchecked = e.why
            }
        }
        guard let f = found, f.fit.fits else {
            log("result         nothing written (not checked: \(unchecked)); " + (m.store == nil
                ? "without weights to compare there is nothing to go by" : "the engine or its recipes lack something this model needs"))
            if let store = m.store {
                log("what it has, to compare with what the recipes describe:")
                WeightContents(store).lines.forEach { log("  " + $0) }
                let keys = drafter.book.unknownKeys(plain.tinyConfig)
                if !keys.isEmpty { log("  config keys no recipe knows: " + keys.joined(separator: ", ")) }
            }
            return .failed
        }
        try write(drafter.emit(f.result), to: out, thinking: Self.thinking(m.configDirectory, log: log), log: log)
        log("UNVERIFIED     not compared with transformers (\(unchecked))")
        log("               every weight has its place, but numbers and the order of operations may be wrong")
        if !f.alternatives.isEmpty { log("               these recipes fit as well: \(f.alternatives.joined(separator: ", "))") }
        if !f.result.unread.isEmpty { log("               config keys nothing reads: \(f.result.unread.joined(separator: ", "))") }
        return .unverified
    }

    /// transformers' fused experts, which the engine reads one by one.
    static func isFused(_ name: String) -> Bool { name.contains(".mlp.experts.gate_up_proj") }

    /// The tiny model as `metalchicken convert` would write it, where its class
    /// saves fused experts (gpt-oss).
    static func splitExperts(in tiny: URL) throws {
        guard try WeightStore(directory: tiny).tensorNames.contains(where: isFused) else { return }
        let fm = FileManager.default, to = tiny.deletingLastPathComponent().appendingPathComponent("tiny-split")
        if fm.fileExists(atPath: to.path) { try fm.removeItem(at: to) }
        let c = try Converter(config: Data(contentsOf: tiny.appendingPathComponent("config.json")), options: .init(experts: false))
        _ = try c.convertAll(source: tiny, into: to, info: .init(), chatTemplate: nil) { _, _, _ in }
        _ = try fm.replaceItemAt(tiny, withItemAt: to)
    }

    static func report(_ fit: WeightFit, _ who: String, _ changes: [String], _ log: (String) -> Void) {
        func list(_ d: [String: Int]) -> String {
            d.keys.sorted().prefix(12).map { "\($0) (\(d[$0]!))" }.joined(separator: ", ") + (d.count > 12 ? ", and \(d.count - 12) more" : "")
        }
        let what = changes.isEmpty ? who : "\(who) with " + changes.joined(separator: "; ")
        if let e = fit.error { log("weights        \(what) does not load them: \(e)") }
        else if fit.unused.isEmpty { log("weights        every decoder weight has its place in \(what)") }
        else { log("weights        \(what) leaves these unused: \(list(fit.unused))") }
        if !fit.other.isEmpty { log("outside        not part of the text decoder: \(list(fit.other))") }
    }

    /// The search against transformers' logits (nil: no description agrees).
    func search(_ probe: ImportProbe, book: RecipeBook, context: MetalContext, log: @escaping (String) -> Void) throws -> Importer.Proposal? {
        let drafter = try Importer(probe: probe, recipes: book, hide: hide, context: context, log: log)
        drafter.verbose = verbose
        let r = try drafter.run()
        log("base recipe    \(r.base.recipe)" + (r.base.claimsType ? " (claims \(probe.modelType))" : ""))
        log("changes        " + (r.changeDescriptions.isEmpty ? "none" : r.changeDescriptions.joined(separator: "\n               ")))
        log("result         " + (r.failingLayers.map { "layers 1...\($0) still disagree with transformers \(probe.transformersVersion): the engine lacks something this model needs; nothing written" }
            ?? "all \(probe.layers) layer prefixes agree with transformers \(probe.transformersVersion)"))
        for n in r.notes { log("note           \(n)") }
        log("unread keys    \(r.unread.joined(separator: ", "))")
        return r.failingLayers == nil ? try drafter.emit(r) : nil
    }

    func write(_ d: Importer.Proposal, to out: URL, thinking: ThinkingImport? = nil, log: (String) -> Void) throws {
        let fm = FileManager.default
        let recipes = out.appendingPathComponent("Recipes"), instances = out.appendingPathComponent("Instances")
        if let name = d.recipeName, let data = d.recipe {
            try fm.createDirectory(at: recipes, withIntermediateDirectories: true)
            try data.write(to: recipes.appendingPathComponent("\(name).json"))
            log("recipe         \(recipes.path)/\(name).json" + (d.recipeGeneral ? "" : " (not general: see the instance)"))
        }
        try fm.createDirectory(at: instances, withIntermediateDirectories: true)
        var instance = d.instance
        if let thinking, !thinking.modes.isEmpty, var o = try JSONSerialization.jsonObject(with: instance) as? [String: Any] {
            o["thinking"] = thinking.json
            instance = try JSONSerialization.data(withJSONObject: o, options: [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes])
            _ = try ModelInstance(name: d.instanceName, json: instance)     // reads back
        }
        try instance.write(to: instances.appendingPathComponent("\(d.instanceName).json"))
        log("instance       \(instances.path)/\(d.instanceName).json")
        for c in d.checks { log("check          \(c)") }
        for g in d.gaps { log("gap            \(g) (in the instance only)") }
        log("use            METALCHICKEN_RECIPES=\(recipes.path) METALCHICKEN_INSTANCES=\(instances.path) metalchicken ...")
    }
}
