import Foundation

/// The models on this Mac that a front end can offer: Hugging Face hub
/// downloads (the cache its tools write, shared with them, never written
/// to) and models converted by our tools (a folder of our own), each with
/// whether this engine can run it here and, if not, why.
///
/// Checks read only small files (config.json, generation_config.json,
/// safetensors indexes, file sizes): nothing is mapped or loaded.
public struct ModelCatalog: Sendable {
    public enum Source: String, Sendable, Codable {
        case huggingFace
        case converted
    }

    public enum Support: Sendable, Equatable, Codable {
        case supported
        case unsupported(String)

        public var isSupported: Bool { self == .supported }
        public var reason: String? {
            if case .unsupported(let r) = self { return r }
            return nil
        }
    }

    public struct Entry: Sendable, Equatable, Identifiable, Codable {
        /// Unique: "org/name@revision" (hub) or the folder's path (converted).
        public let id: String
        /// "org/name" (hub, or the repo a converted model came from if
        /// known), else the folder's path under the models folder.
        public let name: String
        /// Hub commit (or the converted model's source revision, if known).
        public let revision: String?
        /// Hub: whether this snapshot is what `main` points at.
        public let isMain: Bool
        public let source: Source
        public let directory: URL
        /// "BF16", "F32", "int4", or the unsupported scheme's name.
        public let format: String
        /// config.json's model_type (nil if it could not be read).
        public let modelType: String?
        /// Weight files on disk.
        public let diskBytes: Int
        /// Weights that become GPU buffers (all but CPU-side tables).
        public let gpuBytes: Int
        public let support: Support
        /// The instance file it matches (by repo and revision), if any.
        public var instance: String? = nil
        /// Whether that instance records a check of this weight format.
        public var verified: Bool = false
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

    /// Scans the hub cache and our models folders. `gpuBudget`: bytes the
    /// GPU may use (default: the Metal device's recommended working set).
    public init(huggingFaceCache: URL? = ModelCatalog.defaultHuggingFaceCache,
                modelsDirectories: [URL] = [ModelCatalog.defaultModelsDirectory],
                gpuBudget: Int) {
        var found: [Entry] = []
        if let hub = huggingFaceCache { found += Self.scanHub(hub, gpuBudget: gpuBudget) }
        for d in modelsDirectories { found += Self.scanConverted(d, gpuBudget: gpuBudget) }
        entries = found.sorted { ($0.name.lowercased(), $0.source.rawValue, $0.id) < ($1.name.lowercased(), $1.source.rawValue, $1.id) }
    }

    /// The entry a name refers to: an entry id, "org/name" (its supported
    /// entry: converted before hub, `main` before other revisions), a
    /// converted folder's name, or nil.
    public func resolve(_ name: String) -> Entry? {
        if let e = entries.first(where: { $0.id == name }) { return e }
        let matching = entries.filter { $0.name == name || $0.directory.lastPathComponent == name
            || $0.directory.deletingLastPathComponent().lastPathComponent + "/" + $0.directory.lastPathComponent == name }
        return matching.sorted { a, b in
            (a.support.isSupported ? 0 : 1, a.source == .converted ? 0 : 1, a.isMain ? 0 : 1)
                < (b.support.isSupported ? 0 : 1, b.source == .converted ? 0 : 1, b.isMain ? 0 : 1)
        }.first
    }

    // MARK: scanning

    static func scanHub(_ hub: URL, gpuBudget: Int) -> [Entry] {
        let fm = FileManager.default
        guard let repos = try? fm.contentsOfDirectory(at: hub, includingPropertiesForKeys: nil) else { return [] }
        var out: [Entry] = []
        for repo in repos where repo.lastPathComponent.hasPrefix("models--") {
            // models--org--name (names may contain "--" only as separators).
            let parts = repo.lastPathComponent.dropFirst("models--".count).components(separatedBy: "--")
            let name = parts.joined(separator: "/")
            let main = (try? String(contentsOf: repo.appendingPathComponent("refs/main"), encoding: .utf8))?
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let snaps = (try? fm.contentsOfDirectory(at: repo.appendingPathComponent("snapshots"),
                                                     includingPropertiesForKeys: nil)) ?? []
            for snap in snaps {
                var isDir: ObjCBool = false
                guard fm.fileExists(atPath: snap.path, isDirectory: &isDir), isDir.boolValue else { continue }
                // Not a model (datasets live elsewhere; spaces and tokenizer-only repos lack config.json).
                guard fm.fileExists(atPath: snap.appendingPathComponent("config.json").path) else { continue }
                let rev = snap.lastPathComponent
                out.append(examine(snap, id: "\(name)@\(rev)", name: name, revision: rev, isMain: rev == main,
                                   source: .huggingFace, gpuBudget: gpuBudget))
            }
        }
        return out
    }

    static func scanConverted(_ root: URL, gpuBudget: Int) -> [Entry] {
        let fm = FileManager.default
        var out: [Entry] = []
        func visit(_ dir: URL, depth: Int) {
            if fm.fileExists(atPath: dir.appendingPathComponent("config.json").path) {
                let info = (try? Data(contentsOf: dir.appendingPathComponent(convertedInfoFile)))
                    .flatMap { try? JSONDecoder().decode(ConvertedInfo.self, from: $0) }
                let base = root.standardizedFileURL.path, path = dir.standardizedFileURL.path
                let relative = path.hasPrefix(base + "/") ? String(path.dropFirst(base.count + 1)) : dir.lastPathComponent
                out.append(examine(dir, id: path,
                                   name: info?.source ?? relative, revision: info?.revision, isMain: false,
                                   source: .converted, gpuBudget: gpuBudget))
                return
            }
            guard depth < 2, let subs = try? fm.contentsOfDirectory(at: dir, includingPropertiesForKeys: [.isDirectoryKey],
                                                                     options: [.skipsHiddenFiles]) else { return }
            for s in subs.sorted(by: { $0.path < $1.path }) where (try? s.resourceValues(forKeys: [.isDirectoryKey]))?.isDirectory == true {
                visit(s, depth: depth + 1)
            }
        }
        visit(root, depth: 0)
        return out
    }

    /// One model folder: format, sizes and support.
    static func examine(_ dir: URL, id: String, name: String, revision: String?, isMain: Bool, source: Source,
                        gpuBudget: Int) -> Entry {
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
        let instance = (try? InstanceBook.standard())?.instance(for: dir)
        return Entry(id: id, name: name, revision: revision, isMain: isMain, source: source, directory: dir,
                     format: format, modelType: modelType, diskBytes: disk, gpuBytes: gpu,
                     support: reasons.isEmpty ? .supported : .unsupported(reasons.joined(separator: "; ")),
                     instance: instance?.name, verified: instance?.isVerified(format: format) ?? false)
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
