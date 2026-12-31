import Foundation

/// Makes one format of an instance on this Mac (`metalchicken get`, the menu
/// app): the files the engine reads (config, tokenizer, chat template,
/// weights; never code) at the instance's revision, each checked by its
/// hash, converted shard by shard where the format asks (each source
/// shard deleted once converted), into <models>/<instance>/<format>. A
/// file already in the Hugging Face cache (blobs are named by their hash)
/// is cloned from there (APFS: no extra space; the cache is only read)
/// instead of downloaded. Work happens in <format>.partial beside the
/// destination and resumes from it; the destination appears complete or
/// not at all.
///
/// An instance's draft model is made the same way, into <models>/<instance>/draft (`init(draftOf:)`).
public final class ModelFetcher: @unchecked Sendable {
    public struct Progress: Sendable, Equatable, Codable {
        public enum Phase: String, Sendable, Codable { case listing, downloading, cloning, checking, converting, finishing, done }
        public var phase: Phase
        public var file: String
        /// Source bytes done / to do (weights and side files).
        public var done: Int64
        public var total: Int64
    }

    public enum FetchError: Error, CustomStringConvertible, Equatable {
        case unknownFormat(String, [String])
        case missingFile(String)
        case hashMismatch(String)
        case noDiskSpace(needed: Int64, free: Int64)

        public var description: String {
            switch self {
            case .unknownFormat(let f, let have): "no format '\(f)' (this instance offers \(have.joined(separator: ", ")))"
            case .missingFile(let f): "the repo has no \(f) at this revision"
            case .hashMismatch(let f): "\(f): its contents do not match the hash the hub lists"
            case .noDiskSpace(let n, let f): "needs about \(ModelCatalog.size(Int(n))) free on disk, \(ModelCatalog.size(Int(f))) free"
            }
        }
    }

    public let instance: ModelInstance
    /// Where its files come from: the instance's, or its draft model's.
    let repo: String
    let revision: String
    private let draft: DraftSource?
    public let format: String
    public let options: ConversionOptions
    public let destination: URL
    let hub: HubSource
    let hubCache: URL?
    let recipes: RecipeBook?
    /// Disk kept free beyond what a step needs.
    static let diskMargin: Int64 = 1 << 30

    public init(instance: ModelInstance, format: String, modelsDirectory: URL = ModelCatalog.defaultModelsDirectory,
                hub: HubSource = HubClient(), hubCache: URL? = ModelCatalog.defaultHuggingFaceCache,
                recipes: RecipeBook? = nil) throws {
        guard let o = instance.formats[format] else { throw FetchError.unknownFormat(format, instance.formats.keys.sorted()) }
        self.instance = instance
        (repo, revision, draft) = (instance.repo, instance.revision, nil)
        self.format = format
        options = o
        destination = Self.destination(of: instance.name, format: format, in: modelsDirectory)
        self.hub = hub
        self.hubCache = hubCache
        self.recipes = recipes
    }

    /// The draft model of an instance that has one.
    public init?(draftOf instance: ModelInstance, modelsDirectory: URL = ModelCatalog.defaultModelsDirectory,
                 hub: HubSource = HubClient(), hubCache: URL? = ModelCatalog.defaultHuggingFaceCache) {
        guard let d = instance.draft else { return nil }
        self.instance = instance
        (repo, revision, draft) = (d.repo, d.revision, d)
        format = BlockDraft.folder
        options = ConversionOptions(experts: false)
        destination = Self.destination(of: instance.name, format: format, in: modelsDirectory)
        self.hub = hub
        self.hubCache = hubCache
        recipes = nil
    }

    /// Whether the draft model of `instance` is there already.
    public static func hasDraft(_ instance: ModelInstance, in models: URL = ModelCatalog.defaultModelsDirectory) -> Bool {
        instance.draft?.isSource(of: destination(of: instance.name, format: BlockDraft.folder, in: models)) ?? false
    }

    public static func destination(of instance: String, format: String, in models: URL) -> URL {
        models.appendingPathComponent(instance, isDirectory: true).appendingPathComponent(format, isDirectory: true)
    }

    var staging: URL { destination.deletingLastPathComponent().appendingPathComponent(format + ".partial", isDirectory: true) }

    /// Whether the wanted files are only copied (published floats that
    /// need no rewriting) rather than converted.
    static func isPlain(options: ConversionOptions, config: Data) -> Bool {
        guard !options.experts && !options.linears && !options.head else { return false }
        let top = (try? ModelArchitecture.configObject(config)) ?? nil
        let text = top?["text_config"] as? [String: Any]
        let dtype = [text?["torch_dtype"], text?["dtype"], top?["torch_dtype"], top?["dtype"]].compactMap { $0 as? String }.first
        return dtype != "float16"
    }

    /// Fetches (and converts) everything; returns the destination.
    @discardableResult
    public func run(progress: @escaping @Sendable (Progress) -> Void = { _ in },
                    cancelled: @escaping @Sendable () -> Bool = { false }) throws -> URL {
        let fm = FileManager.default
        let source = staging.appendingPathComponent("source", isDirectory: true)
        let out = staging.appendingPathComponent("out", isDirectory: true)
        try fm.createDirectory(at: source, withIntermediateDirectories: true)
        try fm.createDirectory(at: out, withIntermediateDirectories: true)
        progress(Progress(phase: .listing, file: "", done: 0, total: 0))
        let listing = try hub.files(repo: repo, revision: revision)
        let byPath = Dictionary(listing.map { ($0.path, $0) }, uniquingKeysWith: { a, _ in a })

        // Small files first: config, index, tokenizer and template files.
        let small = (["config.json", "model.safetensors.index.json"] + Converter.sideFiles).compactMap { byPath[$0] }
        guard byPath["config.json"] != nil else { throw FetchError.missingFile("config.json") }
        var weights: [HubFile]
        var done: Int64 = 0
        var total = small.reduce(0) { $0 + $1.size }
        for f in small { try obtain(f, into: source, done: done, total: total, progress: progress, cancelled: cancelled); done += f.size }
        if fm.fileExists(atPath: source.appendingPathComponent("model.safetensors.index.json").path) {
            let names = try Converter.sourceFiles(source)
            weights = try names.map { n in try byPath[n].orThrow(FetchError.missingFile(n)) }
        } else {
            weights = listing.filter { !$0.path.contains("/") && $0.path.hasSuffix(".safetensors") }
                .sorted { $0.path.compare($1.path, options: .numeric) == .orderedAscending }
        }
        guard !weights.isEmpty else { throw FetchError.missingFile("*.safetensors") }
        total += weights.reduce(0) { $0 + $1.size }

        let config = try Data(contentsOf: source.appendingPathComponent("config.json"))
        let drafting = try draft.map { try BlockDraftConverter(source: $0) }
        let plain = drafting == nil && Self.isPlain(options: options, config: config)
        let converter = plain || drafting != nil ? nil : try Converter(config: config, options: options, instance: instance, recipes: recipes)
        let doneFile = staging.appendingPathComponent("done.json")
        var finished = Set((try? JSONDecoder().decode([String].self, from: Data(contentsOf: doneFile))) ?? [])
        for f in weights {
            defer { done += f.size }
            if finished.contains(f.path) { continue }
            let target = plain ? out : source
            try requireDisk(f.size + (plain ? 0 : f.size))
            try obtain(f, into: target, done: done, total: total, progress: progress, cancelled: cancelled)
            if !plain {
                progress(Progress(phase: .converting, file: f.path, done: done, total: total))
                _ = try converter?.convert(file: source.appendingPathComponent(f.path), into: out)
                try drafting?.convert(file: source.appendingPathComponent(f.path), into: out)
                try fm.removeItem(at: source.appendingPathComponent(f.path))
            }
            finished.insert(f.path)
            try JSONEncoder().encode(finished.sorted()).write(to: doneFile)
            if cancelled() { throw HubError.cancelled }
        }

        progress(Progress(phase: .finishing, file: "", done: total, total: total))
        let info = ModelCatalog.ConvertedInfo(source: repo, revision: revision, format: format,
                                              instance: instance.name)
        if let drafting {
            try drafting.finish(source: source, into: out, info: info)
        } else if let converter {
            try converter.finish(source: source, into: out, info: info, chatTemplate: instance.chatTemplate)
        } else {
            for f in small {
                let to = out.appendingPathComponent(f.path)
                if fm.fileExists(atPath: to.path) { try fm.removeItem(at: to) }
                try fm.moveItem(at: source.appendingPathComponent(f.path), to: to)
            }
            if let t = instance.chatTemplate, !Converter.hasChatTemplate(out),
               let url = Bundle.module.url(forResource: t, withExtension: "jinja", subdirectory: "ChatTemplates") {
                try fm.copyItem(at: url, to: out.appendingPathComponent("chat_template.jinja"))
            }
            let enc = JSONEncoder()
            enc.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
            try enc.encode(info).write(to: out.appendingPathComponent(ModelCatalog.convertedInfoFile))
        }
        if fm.fileExists(atPath: destination.path) { try fm.removeItem(at: destination) }
        try fm.createDirectory(at: destination.deletingLastPathComponent(), withIntermediateDirectories: true)
        try fm.moveItem(at: out, to: destination)
        try fm.removeItem(at: staging)
        progress(Progress(phase: .done, file: "", done: total, total: total))
        return destination
    }

    /// Removes a partial fetch.
    public func discardPartial() throws {
        if FileManager.default.fileExists(atPath: staging.path) { try FileManager.default.removeItem(at: staging) }
    }

    func requireDisk(_ bytes: Int64) throws {
        let dir = destination.deletingLastPathComponent().deletingLastPathComponent()
        let free = DiskSpace.free(at: dir) ?? Int64.max
        if free < bytes + Self.diskMargin { throw FetchError.noDiskSpace(needed: bytes + Self.diskMargin, free: free) }
    }

    /// The Hugging Face cache's copy of `file`, if it has one: blobs are
    /// named by SHA-256 (LFS) or git id.
    func cached(_ file: HubFile) -> URL? {
        guard let cache = hubCache, let id = file.sha256 ?? file.gitOID else { return nil }
        let blob = cache.appendingPathComponent("models--" + repo.replacingOccurrences(of: "/", with: "--"))
            .appendingPathComponent("blobs").appendingPathComponent(id).resolvingSymlinksInPath()   // may link elsewhere
        let size = (try? FileManager.default.attributesOfItem(atPath: blob.path)[.size] as? NSNumber)?.int64Value
        return size == file.size ? blob : nil
    }

    /// `file` into `dir`, checked: cloned from the cache, else downloaded
    /// (resuming a .part file).
    func obtain(_ file: HubFile, into dir: URL, done: Int64, total: Int64, progress: @escaping @Sendable (Progress) -> Void,
                cancelled: @escaping @Sendable () -> Bool) throws {
        let fm = FileManager.default
        let to = dir.appendingPathComponent(file.path)
        if fm.fileExists(atPath: to.path) {
            if try FileHash.matches(to, file) { return }
            try fm.removeItem(at: to)
        }
        try fm.createDirectory(at: to.deletingLastPathComponent(), withIntermediateDirectories: true)
        if let blob = cached(file) {
            progress(Progress(phase: .cloning, file: file.path, done: done, total: total))
            if clonefile(blob.path, to.path, 0) != 0 { try fm.copyItem(at: blob, to: to) }
            progress(Progress(phase: .checking, file: file.path, done: done, total: total))
            if try FileHash.matches(to, file) { return }
            try fm.removeItem(at: to)                              // a damaged cache entry: download instead
        }
        let part = to.appendingPathExtension("part")
        var offset = (try? fm.attributesOfItem(atPath: part.path)[.size] as? NSNumber)?.int64Value ?? 0
        if offset > file.size { try fm.removeItem(at: part); offset = 0 }
        if offset < file.size {
            progress(Progress(phase: .downloading, file: file.path, done: done + offset, total: total))
            try hub.download(repo: repo, revision: revision, file: file, to: part, from: offset, progress: { n in
                progress(Progress(phase: .downloading, file: file.path, done: done + n, total: total))
            }, cancelled: cancelled)
        }
        progress(Progress(phase: .checking, file: file.path, done: done + file.size, total: total))
        guard try FileHash.matches(part, file) else {
            try? fm.removeItem(at: part)
            throw FetchError.hashMismatch(file.path)
        }
        try fm.moveItem(at: part, to: to)
    }
}

extension Optional {
    func orThrow(_ e: @autoclosure () -> Error) throws -> Wrapped {
        guard let v = self else { throw e() }
        return v
    }
}
