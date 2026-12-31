import Foundation
import Metal

/// What the background helper runs: saved settings, the model catalog
/// (instances and their copies here), downloads, and one `ModelService`,
/// driven by a front end (the menu app over XPC) with copy ids
/// ("instance:format"). Loads and downloads run on queues of their own:
/// `select` and `download` return at once and `snapshot` shows progress.
public final class ModelHost: @unchecked Sendable {
    /// Saved as JSON (unknown keys ignored, missing ones defaulted).
    public struct Settings: Codable, Equatable, Sendable {
        /// 0: any free port.
        public var port: UInt16 = 8080
        /// At most this; less for a model that takes less.
        public var context: Int = Scheduler.Config.defaultContext
        /// Prompt chunk (tokens); nil: the chip's (`numerics.serveChunk`).
        public var chunk: Int?
        /// nil: as many as fit in memory.
        public var sessions: Int?
        public var lockWeights = true
        /// 0: never.
        public var idleUnlockMinutes: Double = 5
        public var speculative = true
        public var prefixCache = true
        public var preemption = true
        /// The copy to serve, "instance:format" (kept across restarts).
        public var model: String?
        /// Load `model` when the helper starts.
        public var loadAtStart = true
        /// The user's choices per instance (`ModelOption`), but for those at
        /// their defaults. Changed by `setOptions`.
        public var modelOptions: [String: [String: ModelOption.Value]] = [:]

        public init() {}

        public init(from decoder: Decoder) throws {
            let c = try decoder.container(keyedBy: CodingKeys.self)
            let d = Settings()
            port = try c.decodeIfPresent(UInt16.self, forKey: .port) ?? d.port
            context = try c.decodeIfPresent(Int.self, forKey: .context) ?? d.context
            chunk = try c.decodeIfPresent(Int.self, forKey: .chunk)
            sessions = try c.decodeIfPresent(Int.self, forKey: .sessions)
            lockWeights = try c.decodeIfPresent(Bool.self, forKey: .lockWeights) ?? d.lockWeights
            idleUnlockMinutes = try c.decodeIfPresent(Double.self, forKey: .idleUnlockMinutes) ?? d.idleUnlockMinutes
            speculative = try c.decodeIfPresent(Bool.self, forKey: .speculative) ?? d.speculative
            prefixCache = try c.decodeIfPresent(Bool.self, forKey: .prefixCache) ?? d.prefixCache
            preemption = try c.decodeIfPresent(Bool.self, forKey: .preemption) ?? d.preemption
            model = try c.decodeIfPresent(String.self, forKey: .model)
            loadAtStart = try c.decodeIfPresent(Bool.self, forKey: .loadAtStart) ?? d.loadAtStart
            modelOptions = try c.decodeIfPresent([String: [String: ModelOption.Value]].self, forKey: .modelOptions) ?? d.modelOptions
        }

        /// Problems that make these settings unusable (empty: fine).
        public var problems: [String] {
            var p: [String] = []
            if context < 16 { p.append("context must be at least 16 tokens") }
            if let chunk, chunk < 1 || chunk > context { p.append("chunk must be 1 to the context") }
            if let s = sessions, s < 1 { p.append("sessions must be at least 1") }
            if idleUnlockMinutes < 0 { p.append("idle unlock minutes must not be negative") }
            return p
        }

        /// Settings that need the model reloaded when they change.
        func servingKey() -> [String] {
            ["\(port)", "\(context)", "\(chunk ?? 0)", "\(sessions ?? 0)", "\(lockWeights)", "\(idleUnlockMinutes)",
             "\(speculative)", "\(prefixCache)", "\(preemption)"]
        }

        /// `stepTimes`: where measured step times are remembered (nil: not).
        public func serviceConfig(stepTimes: URL? = nil) -> ModelService.Config {
            let store = PrefixCache.Config(directory: PrefixCache.defaultDirectory)
            var scheduler = Scheduler.Config(maxContext: context, chunkTokens: chunk, maxSessions: sessions,
                                             speculative: speculative,
                                             prefixCache: prefixCache ? store : nil,
                                             preemption: preemption ? .init(store: store) : nil)
            scheduler.stepTimesDirectory = stepTimes
            return .init(host: "127.0.0.1", port: port, scheduler: scheduler,
                         lockWeights: lockWeights,
                         idleUnlockAfter: idleUnlockMinutes > 0 ? idleUnlockMinutes * 60 : nil)
        }
    }

    /// A download: queued, running, or stopped by an error (kept so the
    /// front end can show it; `download` again retries, resuming).
    public struct Download: Codable, Equatable, Sendable {
        public enum State: String, Codable, Sendable { case queued, running, failed }
        /// The copy it makes, "instance:format".
        public var id: String
        public var state: State
        public var progress: ModelFetcher.Progress?
        public var error: String?
    }

    public struct Snapshot: Codable, Equatable, Sendable {
        public var status: ModelService.Status
        public var settings: Settings
        /// Copy id being served or loaded.
        public var modelID: String?
        /// Downloads in their order.
        public var downloads: [Download]
        /// The OpenAI-style base URL while serving.
        public var endpoint: String?
        /// A load or unload is queued or running (before the service's own
        /// phase shows it).
        public var pending: Bool
        public var pid: Int32
        /// Changes whenever the catalog may have: a watched folder changed,
        /// a download finished, a copy was deleted (front ends fetch the
        /// catalog again when it differs from theirs).
        public var catalogVersion: Int = 0
    }

    public enum HostError: Error, CustomStringConvertible, Equatable {
        case unknownModel(String)
        case unsupported(String, String)
        case badSettings([String])
        case notOffered(String)
        case inUse(String)
        case alreadyHere(String)
        case badOption(String, String)

        public var description: String {
            switch self {
            case .notOffered(let id): "\(id) is not offered for download (an instance and one of its verified formats)"
            case .badOption(let id, let what): "\(id) has no option \(what)"
            case .inUse(let id): "\(id) is being served: unload it first"
            case .alreadyHere(let id): "\(id) is already on this Mac (delete it first to fetch it again)"
            case .unknownModel(let id): "no model '\(id)' in the catalog"
            case .unsupported(let id, let why): "\(id) cannot run here: \(why)"
            case .badSettings(let p): p.joined(separator: "; ")
            }
        }
    }

    public static var defaultSettingsFile: URL {
        ModelCatalog.defaultModelsDirectory.deletingLastPathComponent().appendingPathComponent("settings.json")
    }

    private let stepTimes: URL?
    public let settingsFile: URL
    /// Builds the catalog (default: the instances and the models folder, this GPU's budget).
    let makeCatalog: @Sendable () -> ModelCatalog
    /// Makes a fetcher for an instance's format (default: the hub, into the models folder).
    let makeFetcher: @Sendable (ModelInstance, String) throws -> ModelFetcher
    let instances: @Sendable () throws -> InstanceBook
    /// Instead of each model folder's tokenizer (tests).
    let tokenizerFor: (@Sendable (URL) -> (any Tokenizer)?)?
    public var log: (@Sendable (String) -> Void)?

    private let lock = NSLock()
    private var settings: Settings
    private(set) var service: ModelService
    private var modelID: String?
    private var pendingWork = 0
    private let loads = DispatchQueue(label: "chicken.host.loads")
    private let fetches = DispatchQueue(label: "chicken.host.downloads")
    private var downloads: [Download] = []
    private var catalogVersion = 0
    private var watcher: DirectoryWatcher?
    private var cancelled: Set<String> = []
    private var changeHandler: (@Sendable () -> Void)?

    /// Called (on any thread, possibly often: front ends coalesce) after
    /// anything `snapshot()` shows changes: the service's status (token
    /// counts alone excepted, as `ModelService.onChange`), the model
    /// selected, queued loads, settings, downloads and their progress, the
    /// catalog version.
    public var onChange: (@Sendable () -> Void)? {
        get { lock.withLock { changeHandler } }
        set { lock.withLock { changeHandler = newValue } }
    }

    private func changed() { lock.withLock { changeHandler }?() }

    private func attach(_ s: ModelService) { s.onChange = { [weak self] _ in self?.changed() } }

    public init(settingsFile: URL = ModelHost.defaultSettingsFile,
                stepTimes: URL? = Scheduler.Config.defaultStepTimesDirectory,
                catalog: (@Sendable () -> ModelCatalog)? = nil,
                tokenizer: (@Sendable (URL) -> (any Tokenizer)?)? = nil,
                instances: (@Sendable () throws -> InstanceBook)? = nil,
                fetcher: (@Sendable (ModelInstance, String) throws -> ModelFetcher)? = nil) {
        self.settingsFile = settingsFile
        self.stepTimes = stepTimes
        let budget = Int(MTLCreateSystemDefaultDevice()?.recommendedMaxWorkingSetSize ?? 0)
        makeCatalog = catalog ?? { ModelCatalog(gpuBudget: budget) }
        self.instances = instances ?? { try InstanceBook.standard() }
        makeFetcher = fetcher ?? { try $1 == BlockDraft.folder ? ModelFetcher(draftOf: $0).orThrow(HostError.notOffered("\($0.name):\($1)"))
            : ModelFetcher(instance: $0, format: $1) }
        tokenizerFor = tokenizer
        var s = Settings()
        if let data = try? Data(contentsOf: settingsFile), let saved = try? JSONDecoder().decode(Settings.self, from: data),
           saved.problems.isEmpty {
            s = saved
        }
        settings = s
        service = ModelService(config: s.serviceConfig(stepTimes: stepTimes))
        attach(service)
    }

    /// Loads the saved model if configured (in the background).
    public func start() {
        let s = lock.withLock { settings }
        guard s.loadAtStart, let id = s.model else { return }
        do { try select(id) } catch { log?("not loading \(id): \(error)") }
    }

    public func snapshot() -> Snapshot {
        lock.withLock {
            let st = service.status
            return Snapshot(status: st, settings: settings, modelID: modelID, downloads: downloads,
                            endpoint: st.port.map { "http://127.0.0.1:\($0)/v1" }, pending: pendingWork > 0,
                            pid: getpid(), catalogVersion: catalogVersion)
        }
    }

    public func catalog() -> ModelCatalog { makeCatalog() }

    /// The folders whose contents make the catalog: the models folder and
    /// the user's instances and recipes.
    public static var catalogDirectories: [URL] {
        [ModelCatalog.defaultModelsDirectory, InstanceBook.userDirectory, RecipeBook.userDirectory]
    }

    /// Watches `directories` and bumps `Snapshot.catalogVersion` when
    /// anything in them changes (not a download's partial work).
    public func watchCatalog(_ directories: [URL] = ModelHost.catalogDirectories) {
        let w = DirectoryWatcher(directories) { [weak self] in self?.catalogChanged() }
        lock.withLock { watcher = w }
        if w == nil { log?("cannot watch \(directories.map(\.path))") }
    }

    func catalogChanged() {
        lock.withLock { catalogVersion += 1 }
        changed()
    }

    /// Starts serving the copy `id` ("instance:format", or an instance's
    /// name: its first copy that runs here), replacing any model; returns
    /// once the load is queued. Throws if it is unknown or cannot run here.
    public func select(_ id: String) throws {
        guard let entry = makeCatalog().resolve(id) else { throw HostError.unknownModel(id) }
        if let why = entry.support.reason { throw HostError.unsupported(entry.id, why) }
        lock.withLock {
            modelID = entry.id
            settings.model = entry.id
        }
        save()
        queueLoad(entry)
        changed()
    }

    /// Stops serving; the model is not loaded at the next start.
    public func unload() {
        let s = lock.withLock {
            modelID = nil
            settings.model = nil
            return service
        }
        save()
        queue { [weak self] in
            s.unload()
            self?.log?("unloaded")
        }
        changed()
    }

    @discardableResult
    public func freeMemory() -> Bool {
        lock.withLock { service }.freeMemory()
    }

    /// Saves new settings; a change to a serving setting reloads the model.
    /// (`model` and `modelOptions` in the argument are ignored: use `select`,
    /// `unload` and `setOptions`.)
    public func update(_ new: Settings) throws {
        guard new.problems.isEmpty else { throw HostError.badSettings(new.problems) }
        let (reload, old) = lock.withLock { () -> (Bool, ModelService?) in
            var n = new
            n.model = settings.model
            n.modelOptions = settings.modelOptions
            let changed = n.servingKey() != settings.servingKey()
            settings = n
            guard changed else { return (false, nil) }
            let old = service
            service = ModelService(config: n.serviceConfig(stepTimes: stepTimes))
            return (modelID != nil, old)
        }
        if old != nil { attach(lock.withLock { service }) }
        save()
        defer { changed() }
        guard let old else { return }
        queue { old.unload() }
        if reload, let id = lock.withLock({ modelID }), let entry = makeCatalog().resolve(id) {
            queueLoad(entry)
        }
    }

    /// Sets the user's choices for a model (those not named go back to their
    /// defaults), saved for its instance; reloads it if it is the one served
    /// or loading. Refuses what `ModelCatalog.Copy.options` does not allow.
    public func setOptions(_ id: String, _ values: [String: ModelOption.Value]) throws {
        let catalog = makeCatalog()
        guard let copy = catalog.resolve(id) else { throw HostError.unknownModel(id) }
        var kept: [String: ModelOption.Value] = [:]
        for (k, v) in values.sorted(by: { $0.key < $1.key }) {
            guard let o = copy.options.first(where: { $0.id == k }), o.accepts(v) else { throw HostError.badOption(copy.id, "\(k) = \(v)") }
            if v != o.defaultValue { kept[k] = v }
        }
        let (same, serving) = lock.withLock { () -> (Bool, String?) in
            let same = settings.modelOptions[copy.instance] ?? [:] == kept
            settings.modelOptions[copy.instance] = kept.isEmpty ? nil : kept
            return (same, modelID)
        }
        guard !same else { return }
        save()
        log?("options of \(copy.instance): " + (kept.isEmpty ? "defaults" : kept.sorted { $0.key < $1.key }.map { "\($0.key) = \($0.value)" }.joined(separator: ", ")))
        if let serving, let entry = catalog.resolve(serving), entry.instance == copy.instance { queueLoad(entry) }
        changed()
    }

    // MARK: downloads

    /// Queues a download of `id` ("instance:format", a verified format of
    /// the instance); refused if the copy is here, nothing if it is queued
    /// or running; a failed one is retried (resuming its partial files).
    /// "instance:draft" is its draft model, which also follows by itself.
    public func download(_ id: String) throws {
        let parts = id.split(separator: ":", maxSplits: 1).map(String.init)
        guard parts.count == 2, let inst = try instances().instance(named: parts[0]),
              inst.offeredFormats.contains(parts[1]) || parts[1] == BlockDraft.folder && inst.draft != nil else { throw HostError.notOffered(id) }
        let format = parts[1]
        let catalog = makeCatalog()
        if catalog.resolve(id)?.id == id || format == BlockDraft.folder && catalog.entry(inst.name)?.draft?.directory != nil {
            throw HostError.alreadyHere(id)
        }
        let queued: Bool = lock.withLock {
            if let i = downloads.firstIndex(where: { $0.id == id }) {
                guard downloads[i].state == .failed else { return false }
                downloads[i] = Download(id: id, state: .queued)
            } else {
                downloads.append(Download(id: id, state: .queued))
            }
            cancelled.remove(id)
            return true
        }
        guard queued else { return }
        log?("download \(id) queued")
        changed()
        fetches.async { [weak self] in self?.runDownload(id, inst, format) }
    }

    private func runDownload(_ id: String, _ inst: ModelInstance, _ format: String) {
        @Sendable func set(_ f: (inout Download) -> Void) {
            lock.withLock { if let i = downloads.firstIndex(where: { $0.id == id }) { f(&downloads[i]) } }
            changed()
        }
        defer { changed() }
        if lock.withLock({ cancelled.contains(id) }) { return }
        set { $0.state = .running }
        do {
            let fetcher = try makeFetcher(inst, format)
            do {
                let dst = try fetcher.run(progress: { p in set { $0.progress = p } },
                                          cancelled: { [weak self] in self?.lock.withLock { self?.cancelled.contains(id) } ?? true })
                log?("downloaded \(id) to \(dst.path)")
                lock.withLock { downloads.removeAll { $0.id == id }; catalogVersion += 1 }
                if format != BlockDraft.folder, inst.draft != nil, makeCatalog().entry(inst.name)?.draft?.directory == nil {
                    try? download("\(inst.name):\(BlockDraft.folder)")
                }
            } catch HubError.cancelled {
                try? fetcher.discardPartial()
                log?("download \(id) cancelled")
                lock.withLock { downloads.removeAll { $0.id == id } }
            }
        } catch {
            log?("download \(id) failed: \(error)")
            set { $0.state = .failed; $0.error = "\(error)" }
        }
    }

    /// Stops a download (its partial files are removed) or forgets a failed one.
    public func cancelDownload(_ id: String) {
        lock.withLock {
            cancelled.insert(id)
            downloads.removeAll { $0.id == id && $0.state != .running }
        }
        changed()
    }

    /// Deletes a copy's folder (not while it is served or loading).
    public func delete(_ id: String) throws {
        guard let copy = makeCatalog().resolve(id), copy.id == id else { throw HostError.unknownModel(id) }
        if lock.withLock({ modelID == id }) { throw HostError.inUse(id) }
        try FileManager.default.removeItem(at: copy.directory)
        // Its draft model goes with the last copy.
        if let e = makeCatalog().entry(copy.instance), e.copies.isEmpty, let d = e.draft?.directory {
            try FileManager.default.removeItem(at: d)
        }
        let parent = copy.directory.deletingLastPathComponent()
        if (try? FileManager.default.contentsOfDirectory(atPath: parent.path))?.isEmpty == true {
            try? FileManager.default.removeItem(at: parent)
        }
        catalogChanged()
        log?("deleted \(id) (\(copy.directory.path))")
    }

    /// Blocks until queued downloads are done (tests).
    public func waitForDownloads() { fetches.sync {} }

    /// Blocks until queued loads and unloads are done (tests).
    public func waitForLoads() {
        loads.sync {}
    }

    // MARK: internals

    /// Runs `work` on the load queue, counted in `pending`.
    private func queue(_ work: @escaping @Sendable () -> Void) {
        lock.withLock { pendingWork += 1 }
        loads.async { [weak self] in
            work()
            if let self {
                self.lock.withLock { self.pendingWork -= 1 }
                self.changed()
            }
        }
    }

    private func queueLoad(_ entry: ModelCatalog.Copy) {
        queue { [weak self] in
            guard let self else { return }
            let (service, current, chosen) = self.lock.withLock {
                (self.service, self.modelID, self.settings.modelOptions[entry.instance] ?? [:])
            }
            // A later select or unload supersedes this one.
            guard current == entry.id else { return }
            // Saved choices the model no longer has fall back to its defaults.
            let options = chosen.filter { k, v in entry.options.contains { $0.id == k && $0.accepts(v) } }
            self.log?("loading \(entry.id)")
            service.log = self.log
            do {
                try service.load(directory: entry.directory, name: entry.instance, options: options,
                                 tokenizer: self.tokenizerFor?(entry.directory))
                self.log?("serving \(entry.instance) on port \(service.status.port ?? 0)")
            } catch {
                self.log?("loading \(entry.id) failed: \(error)")
            }
        }
    }

    private func save() {
        let s = lock.withLock { settings }
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        do {
            try FileManager.default.createDirectory(at: settingsFile.deletingLastPathComponent(),
                                                    withIntermediateDirectories: true)
            try enc.encode(s).write(to: settingsFile, options: .atomic)
        } catch {
            log?("saving settings failed: \(error)")
        }
    }
}
