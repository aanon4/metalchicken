import Foundation

/// One served model at a time, for long-running front ends (`metalchicken
/// serve`, the background helper): loads a model with its scheduler and
/// HTTP server, steps it on a thread of its own, switches or unloads it,
/// and releases the weights' memory lock after a time without requests
/// (locking them again, "warming", before the next request's first step).
///
/// Thread-safe: every method may be called from any thread. `onChange`
/// is called (on an internal thread) whenever `status` changes in a way
/// a front end shows: phase, model, counts and locked bytes; token counts
/// alone do not call it.
public final class ModelService: @unchecked Sendable {
    public struct Config: Sendable {
        public var host: String
        /// 0: any free port (see `status.port`).
        public var port: UInt16
        public var scheduler: Scheduler.Config
        /// Lock the weights in memory while serving (see
        /// `Model.lockWeights`).
        public var lockWeights: Bool
        /// Seconds without requests before the lock is released; nil: never.
        public var idleUnlockAfter: TimeInterval?
        /// Passes per token of a looped model (Dory2); nil: its description's.
        public var loops: Int?
        /// The draft model (only with `scheduler.speculative`).
        public var draft: DraftChoice = .installed

        public init(host: String = "127.0.0.1", port: UInt16 = 8080, scheduler: Scheduler.Config = .init(maxContext: Scheduler.Config.defaultContext),
                    lockWeights: Bool = true, idleUnlockAfter: TimeInterval? = 300, loops: Int? = nil, draft: DraftChoice = .installed) {
            self.draft = draft
            self.loops = loops
            self.host = host
            self.port = port
            self.scheduler = scheduler
            self.lockWeights = lockWeights
            self.idleUnlockAfter = idleUnlockAfter
        }
    }

    public enum Phase: String, Sendable, Codable {
        /// No model.
        case stopped
        case loading
        /// Loaded, no requests (weights locked if configured).
        case ready
        /// Serving requests.
        case busy
        /// Locking the weights again before a request's first step.
        case warming
        /// Loaded, no requests, weights unlocked (idle, or freed on request).
        case unlocked
        /// The last load or a step failed (`error`); no model.
        case failed
    }

    public struct Status: Sendable, Codable, Equatable {
        public var phase: Phase = .stopped
        /// Name the model is served under.
        public var model: String?
        public var directory: String?
        public var error: String?
        /// Listening port while a model is loaded.
        public var port: UInt16?
        public var running = 0
        public var waiting = 0
        /// Bytes locked in memory, and those the system's limit refused.
        public var lockedBytes = 0
        public var refusedBytes = 0
        /// Tokens generated since the model was loaded.
        public var tokensGenerated = 0
        /// Seconds since the last request finished (nil while busy or
        /// with no model).
        public var idleSeconds: Double?
    }

    public let config: Config
    /// The Mac's memory (tests replace it before `load`).
    var memory = SystemMemory.current
    /// Called with each changed status (see the type's description).
    public var onChange: (@Sendable (Status) -> Void)? {
        get { lock.withLock { changeHandler } }
        set { lock.withLock { changeHandler = newValue } }
    }
    /// Log lines from the server.
    public var log: (@Sendable (String) -> Void)?

    /// What is loaded (for front ends that describe it, e.g. the CLI's
    /// startup line). The scheduler is stepped on the service's thread:
    /// read only its fixed settings.
    public struct Loaded {
        public let model: Model
        public let scheduler: Scheduler
        public let server: CompletionServer
        public let chatTemplate: ChatTemplate?
    }
    public var loaded: Loaded? { lock.withLock { current?.loaded } }

    /// What changes is guarded by the service's `lock`.
    private final class Current: @unchecked Sendable {
        let loaded: Loaded
        let thread: Thread
        let finished: DispatchSemaphore
        var active = false
        var idleSince = Date()
        /// Bumped at each activity change: an idle timer acts only if the
        /// value it saw is still current.
        var generation = 0
        init(loaded: Loaded, thread: Thread, finished: DispatchSemaphore) {
            self.loaded = loaded
            self.thread = thread
            self.finished = finished
        }
    }

    /// Lets the stepping thread drop its server before it signals the end
    /// (a thread's closure lives until the thread exits).
    private final class ServerBox: @unchecked Sendable {
        var server: CompletionServer?
        var scheduler: Scheduler?
        init(_ s: CompletionServer, _ b: Scheduler) { (server, scheduler) = (s, b) }
    }

    private let lock = NSLock()
    /// Serialises load / unload (held across them, never by the stepping thread).
    private let switching = NSLock()
    private var current: Current?
    private var state = Status()
    private var changeHandler: (@Sendable (Status) -> Void)?
    private var tokenCount = 0
    private let timers = DispatchQueue(label: "chicken.service.timers")
    private let notify = DispatchQueue(label: "chicken.service.notify")

    public init(config: Config) {
        self.config = config
    }

    deinit {
        unload()
    }

    public var status: Status {
        lock.withLock { snapshot() }
    }

    /// Loads the model in `directory` (replacing any loaded one) and starts
    /// serving it. Returns once the server is listening; on failure the
    /// service is left with no model (phase failed) and the error thrown.
    /// `options`: the user's choices for this model. `tokenizer`: instead
    /// of the folder's (tests).
    public func load(directory: URL, name: String? = nil, options: [String: ModelOption.Value] = [:],
                     tokenizer: (any Tokenizer)? = nil) throws {
        switching.lock(); defer { switching.unlock() }
        stopCurrent(reason: "the model is being replaced")
        let name = name ?? directory.lastPathComponent
        update { s in
            s = Status(phase: .loading, model: name, directory: directory.path)
            tokenCount = 0
        }
        do {
            let model = try Model.load(directory: directory, draft: config.scheduler.speculative ? config.draft : .none, context: MetalContext(),
                                       loops: config.loops, options: options, memory: memory, log: { [log] in log?($0) })
            model.prepareKernels()
            if let d = model.blockDraft { log?("draft model: \(d.source?.repo ?? d.weights.store.directory.path)") }
            var locked = ModelWeights.LockResult()
            if config.lockWeights { locked = model.lockWeights() }
            if let why = locked.shortage {
                model.unlockWeights()
                throw MetalChickenError.outOfMemory(why)
            }
            let chat = try ChatTemplate.load(directory: directory)
            let tok = try tokenizer ?? loadTokenizer(directory: directory)
            var scheduler: Scheduler!
            var schedulerConfig = config.scheduler
            schedulerConfig.memory = memory
            // Positions past the model's own maximum are none it was trained on.
            let most = max(model.arch.maxPositionEmbeddings, 1)
            if schedulerConfig.maxContext > most {
                log?("context \(most): the longest \(name) takes")
                schedulerConfig.maxContext = most
                schedulerConfig.chunkTokens = schedulerConfig.chunkTokens.map { min($0, most) }
            }
            let server = try CompletionServer(
                backend: { [weak self, schedulerConfig] onEvent in
                    scheduler = try Scheduler(model: model, config: schedulerConfig, onEvent: { event in
                        self?.observe(event)
                        onEvent(event)
                    })
                    try scheduler.makeFirstSession()
                    return scheduler
                },
                tokenizer: tok, chatTemplate: chat,
                config: .init(host: config.host, port: config.port, modelName: name))
            server.log = log
            server.onActivity = { [weak self] active in self?.activity(active) ?? nil }
            try server.start()
            let loaded = Loaded(model: model, scheduler: scheduler, server: server, chatTemplate: chat)
            let finished = DispatchSemaphore(value: 0)
            let box = ServerBox(server, scheduler)
            let serviceLog = log
            let thread = Thread { [weak self] in
                var failure: Error?
                do {
                    try box.scheduler?.prepare()
                    if let t = box.scheduler?.stepTimes, !t.isEmpty {
                        let known = box.scheduler?.stepTimesRemembered == true ? "remembered " : ""
                        serviceLog?(known + "step times by rows, ms: " + t.map { String(format: "%.1f", $0) }.joined(separator: " "))
                    }
                    box.scheduler = nil
                    try box.server?.run()
                } catch { failure = error }
                box.scheduler = nil
                if let ended = box.server {
                    box.server = nil
                    self?.runEnded(server: ended, error: failure)
                }
                finished.signal()
            }
            thread.name = "chicken.service.step"
            thread.stackSize = 8 << 20
            let c = Current(loaded: loaded, thread: thread, finished: finished)
            update { s in
                current = c
                s.phase = .ready
                s.port = server.port
                s.lockedBytes = locked.locked
                s.refusedBytes = locked.refused
            }
            thread.start()
            scheduleIdleUnlock(c, generation: 0)
        } catch {
            update { s in
                s = Status(phase: .failed, model: name, directory: directory.path, error: "\(error)")
            }
            throw error
        }
    }

    /// Stops serving and frees the model. Open requests get an error.
    public func unload() {
        switching.lock(); defer { switching.unlock() }
        stopCurrent(reason: "the model was unloaded")
        update { s in
            if s.phase != .failed { s = Status() }
            tokenCount = 0
        }
    }

    /// Releases the weights' memory lock now (while no request is running);
    /// they are locked again before the next request. Returns whether the
    /// lock was released (false while busy, or with nothing locked).
    @discardableResult
    public func freeMemory() -> Bool {
        lock.lock()
        guard let c = current, !c.active, state.lockedBytes > 0 else {
            lock.unlock()
            return false
        }
        c.loaded.model.unlockWeights()
        state.phase = .unlocked
        state.lockedBytes = 0
        state.refusedBytes = 0
        lock.unlock()
        changed()
        return true
    }

    /// Blocks until the stepping thread ends (after `unload`, a failed
    /// step, or forever while serving): `metalchicken serve`'s main thread.
    public func wait() {
        guard let c = lock.withLock({ current }) else { return }
        c.finished.wait()
        c.finished.signal()
    }

    // MARK: internals

    private func snapshot() -> Status {
        var s = state
        s.tokensGenerated = tokenCount
        if let c = current {
            let counts = c.loaded.scheduler.counts
            s.running = counts.running
            s.waiting = counts.waiting
            s.idleSeconds = c.active ? nil : Date().timeIntervalSince(c.idleSince)
        }
        return s
    }

    /// Changes state under the lock, then notifies.
    private func update(_ body: (inout Status) -> Void) {
        lock.lock()
        body(&state)
        lock.unlock()
        changed()
    }

    private func changed() {
        let (handler, s) = lock.withLock { (changeHandler, snapshot()) }
        guard let handler else { return }
        notify.async { handler(s) }
    }

    private func observe(_ event: GenerationEvent) {
        var counts = false
        lock.lock()
        switch event {
        case .token: tokenCount += 1
        case .finished: counts = true
        }
        lock.unlock()
        if counts { changed() }
    }

    /// On the stepping thread. Returns why work cannot start: the weights
    /// were unlocked while idle and another program holds the memory now.
    private func activity(_ active: Bool) -> String? {
        lock.lock()
        guard let c = current else { lock.unlock(); return nil }
        c.active = active
        c.generation += 1
        let generation = c.generation
        if !active {
            c.idleSince = Date()
            state.phase = state.lockedBytes > 0 || !config.lockWeights ? .ready : .unlocked
            lock.unlock()
            changed()
            scheduleIdleUnlock(c, generation: generation)
            return nil
        }
        let relock = config.lockWeights && state.lockedBytes == 0
        state.phase = relock ? .warming : .busy
        lock.unlock()
        changed()
        guard relock else { return nil }
        // Steps wait for this: pages already in memory lock quickly, the
        // rest are read back from the files first.
        var r = c.loaded.model.lockWeights()
        if r.shortage != nil {
            c.loaded.model.unlockWeights()
            (r.locked, r.refused) = (0, 0)
        }
        lock.lock()
        if r.shortage != nil {
            c.active = false
            c.idleSince = Date()
        }
        if current === c {
            state.lockedBytes = r.locked
            state.refusedBytes = r.refused
            // Shown until a later request finds the memory free.
            state.error = r.shortage
            if r.shortage != nil { state.phase = .unlocked }
            if state.phase == .warming { state.phase = .busy }
        }
        lock.unlock()
        changed()
        return r.shortage
    }

    private func scheduleIdleUnlock(_ c: Current, generation: Int) {
        guard config.lockWeights, let after = config.idleUnlockAfter else { return }
        timers.asyncAfter(deadline: .now() + after) { [weak self, weak c] in
            guard let self, let c else { return }
            self.lock.lock()
            guard self.current === c, !c.active, c.generation == generation, self.state.lockedBytes > 0 else {
                self.lock.unlock()
                return
            }
            c.loaded.model.unlockWeights()
            self.state.phase = .unlocked
            self.state.lockedBytes = 0
            self.state.refusedBytes = 0
            self.lock.unlock()
            self.changed()
        }
    }

    /// Stops the stepping thread and drops the model (with `switching` held).
    private func stopCurrent(reason: String) {
        guard let c = lock.withLock({ current }) else { return }
        c.loaded.server.stop()
        c.finished.wait()
        c.finished.signal()
        c.loaded.server.failOpenRequests(reason)
        c.loaded.model.unlockWeights()
        lock.withLock { if current === c { current = nil } }
    }

    /// On the stepping thread, when `run()` returns.
    private func runEnded(server: CompletionServer, error: Error?) {
        lock.lock()
        let c = current
        lock.unlock()
        guard let c, c.loaded.server === server else { return }
        if let error {
            // A failed step: the server already failed its requests.
            c.loaded.model.unlockWeights()
            update { s in
                current = nil
                s = Status(phase: .failed, model: s.model, directory: s.directory, error: "\(error)")
            }
        }
    }
}
