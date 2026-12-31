import Foundation

/// The models a front end offers: one entry per instance (the library's
/// and the user's instance files), each with its copies on this Mac (in
/// the models folder, as `ModelFetcher` writes them or as older
/// conversions with metalchicken.json naming the source) and whether
/// each can run here, and if not, why. Folders that match no instance are
/// not listed; the Hugging Face cache is not read (the fetcher clones
/// from it).
///
/// Checks read only small files (config.json, generation_config.json,
/// safetensors indexes, file sizes): nothing is mapped or loaded.
public struct ModelCatalog: Sendable {
    public enum Support: Sendable, Equatable, Codable {
        case supported
        case unsupported(String)

        public var isSupported: Bool { self == .supported }
        public var reason: String? {
            if case .unsupported(let r) = self { return r }
            return nil
        }
    }

    /// One copy of an instance on this Mac.
    public struct Copy: Sendable, Equatable, Identifiable, Codable {
        /// "instance:format".
        public let id: String
        public let instance: String
        /// "bf16", "f32", "int4", "mxfp4".
        public let format: String
        public let directory: URL
        /// Weight files on disk.
        public let diskBytes: Int
        /// Weights that become GPU buffers (all but CPU-side tables).
        public let gpuBytes: Int
        public let support: Support
        /// The instance records a check of this format.
        public let verified: Bool
        /// What the user may choose about it before it is loaded.
        public let options: [ModelOption]
    }

    /// An instance's draft model: same answers, sooner.
    public struct Draft: Sendable, Equatable, Codable {
        public let repo: String
        /// Where it is on this Mac (nil: not here).
        public let directory: URL?
    }

    /// One instance.
    public struct Entry: Sendable, Equatable, Identifiable, Codable {
        /// The instance's name.
        public let id: String
        public let repo: String
        public let revision: String
        public let recipe: String
        public let description: String?
        public let license: String?
        public let gated: Bool
        /// Formats offered for download (verified ones), in order.
        public let formats: [String]
        /// What its chat template lets one choose about thinking (least first).
        /// The default sets nothing.
        public let thinking: [ThinkingMode]
        /// Copies here, in format order.
        public let copies: [Copy]
        /// The model that drafts for it, if its instance names one.
        public let draft: Draft?

        public func copy(format: String) -> Copy? { copies.first { $0.format == format } }
    }

    /// Hugging Face's hub cache: $HF_HUB_CACHE, else $HF_HOME/hub, else
    /// ~/.cache/huggingface/hub (as huggingface_hub resolves it).
    public static var defaultHuggingFaceCache: URL {
        let env = ProcessInfo.processInfo.environment
        if let c = env["HF_HUB_CACHE"], !c.isEmpty { return URL(fileURLWithPath: c, isDirectory: true) }
        if let h = env["HF_HOME"], !h.isEmpty {
            return URL(fileURLWithPath: h, isDirectory: true).appendingPathComponent("hub", isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(".cache/huggingface/hub", isDirectory: true)
    }

    /// Our converted models: ~/Library/Application Support/MetalChicken/Models.
    public static var defaultModelsDirectory: URL {
        (FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Application Support"))
            .appendingPathComponent("MetalChicken/Models", isDirectory: true)
    }

    /// What a converted model's folder may say about itself
    /// (`metalchicken.json`).
    public struct ConvertedInfo: Sendable, Codable, Equatable {
        /// Hub repo it was converted from ("org/name").
        public var source: String?
        public var revision: String?
        /// "bf16", "f32", "int4", "mxfp4".
        public var format: String?
        /// What int4 covers: "experts", "experts+linears+head", "experts-mxfp4".
        public var int4: String?
        /// The instance it was made for.
        public var instance: String?
        public init(source: String? = nil, revision: String? = nil, format: String? = nil, int4: String? = nil,
                    instance: String? = nil) {
            self.source = source
            self.revision = revision
            self.format = format
            self.int4 = int4
            self.instance = instance
        }
    }
    public static let convertedInfoFile = "metalchicken.json"

    /// GPU memory kept free beside the weights for at least one session.
    public static let sessionReserve = 1 << 30

    public let entries: [Entry]

    /// The instances (default: the library's and the user's) with their
    /// copies in `modelsDirectories`. `gpuBudget`: bytes the GPU may use.
    public init(instances: InstanceBook? = nil, modelsDirectories: [URL] = [ModelCatalog.defaultModelsDirectory],
                gpuBudget: Int) {
        let book = instances ?? (try? InstanceBook.standard()) ?? (try! InstanceBook(directories: []))
        var found: [String: [Copy]] = [:]
        for d in modelsDirectories {
            for (dir, info) in Self.scan(d) {
                guard let repo = info?.source, let inst = book.instance(repo: repo, revision: info?.revision) else { continue }
                let facts = Self.examine(dir, gpuBudget: gpuBudget)
                let format = inst.formatName(recorded: info?.format ?? facts.format, int4: info?.int4)
                let copy = Copy(id: "\(inst.name):\(format)", instance: inst.name, format: format, directory: dir,
                                diskBytes: facts.diskBytes, gpuBytes: facts.gpuBytes, support: facts.support,
                                verified: inst.isVerified(format: format),
                                options: (try? ModelArchitecture.options(directory: dir)) ?? [])
                // One copy per format: the fetcher's place (<instance>/<format>) first.
                let canonical = dir.standardizedFileURL.path.hasSuffix("/\(inst.name)/\(format)")
                if let i = found[inst.name]?.firstIndex(where: { $0.format == format }) {
                    if canonical { found[inst.name]![i] = copy }
                } else {
                    found[inst.name, default: []].append(copy)
                }
            }
        }
        entries = book.instances.map { i in
            let places = modelsDirectories.map { ModelFetcher.destination(of: i.name, format: BlockDraft.folder, in: $0) }
            let order = i.formats.keys.sorted()
            return Entry(id: i.name, repo: i.repo, revision: i.revision, recipe: i.recipe, description: i.description,
                         license: i.license, gated: i.gated, formats: i.offeredFormats, thinking: i.thinking,
                         copies: (found[i.name] ?? []).sorted { (order.firstIndex(of: $0.format) ?? 99) < (order.firstIndex(of: $1.format) ?? 99) },
                         draft: i.draft.map { d in Draft(repo: d.repo, directory: places.first { d.isSource(of: $0) }) })
        }.sorted { $0.id < $1.id }
    }

    /// An instance by name.
    public func entry(_ name: String) -> Entry? { entries.first { $0.id == name } }

    /// A copy by id: "instance:format", an instance's name (its first
    /// copy that can run here, in format order), or a copy's folder.
    public func resolve(_ name: String) -> Copy? {
        let all = entries.flatMap(\.copies)
        if let c = all.first(where: { $0.id == name }) { return c }
        if let e = entries.first(where: { $0.id == name }) {
            return e.copies.first { $0.support.isSupported } ?? e.copies.first
        }
        let path = URL(fileURLWithPath: name).standardizedFileURL.path
        return all.first { $0.directory.standardizedFileURL.path == path }
    }

    // MARK: scanning

    /// Model folders under `root` (up to two levels; not partial fetches),
    /// with what their metalchicken.json says.
    static func scan(_ root: URL) -> [(URL, ConvertedInfo?)] {
        let fm = FileManager.default
        var out: [(URL, ConvertedInfo?)] = []
        func visit(_ dir: URL, depth: Int) {
            if fm.fileExists(atPath: dir.appendingPathComponent("config.json").path) {
                let info = (try? Data(contentsOf: dir.appendingPathComponent(convertedInfoFile)))
                    .flatMap { try? JSONDecoder().decode(ConvertedInfo.self, from: $0) }
                out.append((dir, info))
                return
            }
            guard depth < 2, let subs = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isDirectoryKey],
                                                                     options: [.skipsHiddenFiles]) else { return }
            for s in subs.sorted(by: { $0.path < $1.path }) where !s.lastPathComponent.hasSuffix(".partial")
                && (try? s.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true {
                visit(s, depth: depth + 1)
            }
        }
        visit(root, depth: 0)
        return out
    }

    struct Facts {
        var format: String
        var modelType: String?
        var diskBytes: Int
        var gpuBytes: Int
        var support: Support
    }

    /// One model folder: format, sizes and support.
    static func examine(_ dir: URL, gpuBudget: Int) -> Facts {
        let fm = FileManager.default
        var modelType: String? = nil
        var format = "?"
        var reasons: [String] = []

        // Architecture and weight format, from config.json alone.
        if let data = try? Data(contentsOf: dir.appendingPathComponent("config.json")),
           let top = (try? ModelArchitecture.configObject(data)) ?? nil {
            let text = top["text_config"] as? [String: Any] ?? top
            modelType = text["model_type"] as? String ?? top["model_type"] as? String
            let dtype = (text["torch_dtype"] ?? text["dtype"] ?? top["torch_dtype"] ?? top["dtype"]) as? String
            format = ["bfloat16": "BF16", "float32": "F32", "float16": "F16"][dtype ?? ""] ?? dtype?.uppercased() ?? "?"
        }
        do {
            let arch = try ModelArchitecture.load(directory: dir)
            switch arch.quantization {
            case nil: break
            case .int4Grouped(_, _, _, let fp4): format = fp4 ? "mxfp4" : "int4"
            case .unsupported(let scheme):
                format = scheme
                reasons.append("weights are \(scheme), which this engine does not read")
            }
            if format == "F16" { reasons.append("F16 weights are not supported (BF16 or F32 are)") }
            // What the engine cannot run yet (quantization is reported above).
            let gaps = arch.unsupportedFeatures.filter { !$0.hasPrefix("quantization") }
            if !gaps.isEmpty { reasons.append("not supported yet: " + gaps.joined(separator: ", ")) }
        } catch let e as ConfigError {
            switch e {
            case .unsupported(let what) where what.hasPrefix("model_type"):
                reasons.append("model family \(modelType.map { "'\($0)'" } ?? "?") is not supported yet")
            default:
                reasons.append("config.json: \(e.description)")
            }
        } catch {
            reasons.append("config.json: \(error.localizedDescription)")
        }

        // Weight files: those an index names, else every *.safetensors.
        var files: [String] = []
        let index = dir.appendingPathComponent("model.safetensors.index.json")
        if let data = try? Data(contentsOf: index),
           let json = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
           let map = json["weight_map"] as? [String: String] {
            files = Array(Set(map.values)).sorted()
        } else {
            files = ((try? fm.contentsOfDirectory(atPath: dir.path)) ?? []).filter { $0.hasSuffix(".safetensors") }.sorted()
        }
        var disk = 0, gpu = 0, missing = 0
        for f in files {
            let url = dir.appendingPathComponent(f).resolvingSymlinksInPath()
            guard let size = (try? fm.attributesOfItem(atPath: url.path))?[.size] as? NSNumber else { missing += 1; continue }
            disk += size.intValue
            // Tables read on the CPU never become GPU buffers.
            if !f.hasPrefix("ngram-") { gpu += size.intValue }
        }
        if files.isEmpty { reasons.append("no weight files (.safetensors)") }
        else if missing > 0 { reasons.append("download incomplete: \(missing) of \(files.count) weight files missing") }

        if !fm.fileExists(atPath: dir.appendingPathComponent("tokenizer.json").path)
            && !fm.fileExists(atPath: dir.appendingPathComponent("tiktoken.model").path) {
            reasons.append("no tokenizer (tokenizer.json or tiktoken.model)")
        }
        if reasons.isEmpty, gpu + sessionReserve > gpuBudget {
            reasons.append("needs about \(gigabytes(gpu + sessionReserve)) of GPU memory; this Mac allows about \(gigabytes(gpuBudget))")
        }
        return Facts(format: format, modelType: modelType, diskBytes: disk, gpuBytes: gpu,
                     support: reasons.isEmpty ? .supported : .unsupported(reasons.joined(separator: "; ")))
    }

    /// "22.7 GB", "11 MB".
    public static func size(_ b: Int) -> String {
        b >= 1 << 30 ? String(format: "%.1f GB", Double(b) / Double(1 << 30)) : "\(max(1, (b + (1 << 19)) >> 20)) MB"
    }

    static func gigabytes(_ b: Int) -> String {
        let g = Double(b) / Double(1 << 30)
        return g >= 10 ? "\(Int(g.rounded())) GB" : String(format: "%.1f GB", g)
    }
}
