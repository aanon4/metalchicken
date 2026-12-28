import Foundation

/// Serves generation requests (greedy or sampled) as they arrive, in shared batched
/// steps: each step it admits waiting requests while sessions are free,
/// then runs one token of every decoding request and as many prompt chunks
/// as fit in the step's rows.
///
/// The scheduler is policy only: it holds request ids and builds one
/// `StepManifest` per step (tokens, positions, sampling, masks, verify and
/// draft flags, starts and releases); a `StepRunner` owns the sessions and
/// runs it, and returns the tokens kept and the next drafts.
///
/// - Sessions come from a pool (lean: window 1, no speculative copies),
///   reset between requests; their number is `Config.maxSessions` or, if
///   nil, as many as fit in the GPU's recommended working set.
/// - Prompts are cut into chunks at fixed boundaries (multiples of
///   `chunkTokens` from the prompt's start, whatever the load), and batched
///   steps give each sequence its solo bits, so a request's tokens are
///   exactly `Session.generate`'s with `maxChunk: chunkTokens` (and the
///   same sampling parameters and seed), no matter what else runs.
/// - Decode rows go first, then prompt chunks in arrival order; a chunk
///   that does not fit waits for the next step. At most `stepTokens -
///   chunkTokens` requests run at once, so the oldest waiting chunk always
///   fits.
///
/// - Models with an MTP head decode speculatively (`Config.speculative`):
///   while at most `speculativeMaxDecoding` requests are decoding, each
///   one's row is a 2-token verify entry [next, draft] (1 or 2 tokens per
///   step), and the head runs over every speculative row of the step to
///   draft the next ones; a rejected draft rolls its session back. The
///   tokens are the same as without it (each row's logits and draws are
///   its solo ones). Sessions then hold the rollback copies and the head's
///   cache, so fewer fit.
///
/// - With `Config.preemption`, requests carry a priority (lower first).
///   Waiting requests are admitted best priority first, then longest
///   waiting. When some still wait, a running request is paused (its state
///   saved by the runner, its session freed) if a waiting one has a better
///   priority (the worst-priority running request, latest arrival among
///   ties), or, among equal priorities, once the waiting one has waited a
///   time slice and the running one has run one (the longest-running).
///   A paused request waits again and resumes exactly where it was (same
///   tokens). A request whose state cannot be held is not paused.
///
/// `submit` and `cancel` may be called from any thread; `step` (or
/// `runUntilIdle`) from one thread at a time, which also delivers events.
public final class Scheduler: @unchecked Sendable {
    public struct Config: Sendable {
        /// Longest sequence of a request: prompt plus generated tokens fed back.
        public var maxContext: Int
        /// Prompt chunk boundaries (tokens); nil: the chip's
        /// `numerics.serveChunk` (at most maxContext).
        public var chunkTokens: Int?
        /// Rows per step, at most; nil: chunkTokens + 32.
        public var stepTokens: Int?
        /// Sessions (requests running at once), at most; nil: as many as
        /// fit in the GPU's recommended working set.
        public var maxSessions: Int?
        /// Speculative decoding with the model's MTP head, if it has one.
        public var speculative: Bool
        /// Speculate while at most this many requests are decoding; nil:
        /// the device's `performance.speculativeMaxDecoding`.
        public var speculativeMaxDecoding: Int?
        /// The head drafts from the first this many token ids (nil or 0: all).
        public var draftVocabulary: Int?

        /// Prefix caching (nil: off): a request whose prompt starts with a
        /// saved prefix runs only the rest; each prompt's state at its last
        /// chunk boundary is saved (see `PrefixCache`). Same tokens.
        public var prefixCache: PrefixCache.Config?
        /// Pausing requests for others (nil: off; see the type).
        public var preemption: Preemption?

        public struct Preemption: Sendable {
            /// Equal-priority turns (seconds; nil: only better priorities pause).
            public var timeSlice: Double?
            /// Where paused states go when prefix caching is off (with it
            /// on, its store holds them).
            public var store: PrefixCache.Config
            public init(timeSlice: Double? = 2, store: PrefixCache.Config = .init()) {
                self.timeSlice = timeSlice
                self.store = store
            }
        }

        public init(maxContext: Int, chunkTokens: Int? = nil, stepTokens: Int? = nil, maxSessions: Int? = nil,
                    speculative: Bool = true, speculativeMaxDecoding: Int? = nil,
                    draftVocabulary: Int? = Session.defaultDraftVocabulary, prefixCache: PrefixCache.Config? = nil,
                    preemption: Preemption? = nil) {
            self.prefixCache = prefixCache
            self.preemption = preemption
            self.maxContext = maxContext
            self.chunkTokens = chunkTokens
            self.stepTokens = stepTokens
            self.maxSessions = maxSessions
            self.speculative = speculative
            self.speculativeMaxDecoding = speculativeMaxDecoding
            self.draftVocabulary = draftVocabulary
        }
    }

    public typealias FinishReason = MetalChicken.FinishReason
    public typealias Event = GenerationEvent

    /// One step's work, for diagnostics and tests: (request, tokens) in row order.
    private(set) var lastStep: [(request: Int, tokens: Int)] = []
    /// Verify steps and drafts accepted, over all requests so far.
    public private(set) var speculativeStats = SpeculativeStats()
    /// Whether requests decode speculatively (model with an MTP head and
    /// `Config.speculative`).
    public let speculative: Bool
    private let speculateUpTo: Int
    /// Tests: replaces the head's drafts (given the request id and its
    /// tokens so far, the guess for the next one; the head still runs).
    var draftOverride: ((Int, [Int]) -> Int)? = nil
    /// Tests: each request's drafts from the head (before `draftOverride`),
    /// by the index of the token drafted (as `Session.lastSpeculativeDrafts`).
    private(set) var draftLog: [Int: [Int: DraftRecord]] = [:]
    var recordDrafts = false

    public let config: Config
    /// Prompt chunk boundaries (`Config.chunkTokens`, resolved).
    public let chunkTokens: Int
    public let stepTokens: Int
    /// Requests running at once, at most (sessions also stop at the GPU's
    /// working set when `maxSessions` is nil).
    public let sessionLimit: Int

    /// The engine side: sessions, batch, sampling.
    public let runner: StepRunner
    private let onEvent: (Event) -> Void
    private let eos: [Int]
    private var releases: [Int] = []           // for the next manifest

    private struct Request {
        let id: Int
        let prompt: [Int]
        let maxNewTokens: Int
        let stops: Set<Int>
        let sampling: SamplingParams?
        let logprobs: Int?
        /// Constrained decoding: only tokens it allows (advanced with each
        /// token emitted).
        let constraint: (any TokenConstraint)?
        /// Lower runs first.
        let priority: Int
        /// When it started waiting (submitted or paused) or running.
        var since: Double
        /// Paused: its state is with the runner.
        var paused = false
        var fed = 0                    // prompt tokens run
        var out: [Int] = []
        /// The head's draft of the token after out.last (speculative only).
        var guess: Int? = nil
        /// Tokens in the request's session.
        var position: Int { fed < prompt.count ? fed : prompt.count + out.count - 1 }
    }
    private let lock = NSLock()
    private var nextID = 0
    private var waiting: [Request] = []        // guarded by lock
    private var cancelled = Set<Int>()         // guarded by lock
    private var running = 0                    // guarded by lock: active.count
    private var active: [Request] = []         // stepping thread only
    /// Tests: the clock for time slices (seconds).
    var now: () -> Double = { ProcessInfo.processInfo.systemUptime }
    /// Requests paused so far.
    public private(set) var pauses = 0
    private var steps = 0

    public init(model: Model, config: Config, onEvent: @escaping (Event) -> Void) throws {
        chunkTokens = config.chunkTokens ?? min(model.context.tuning.numerics.serveChunk, max(config.maxContext, 1))
        precondition(chunkTokens >= 1, "chunkTokens must be at least 1")
        precondition(config.maxContext >= 1, "maxContext must be at least 1")
        let rows = config.stepTokens ?? chunkTokens + 32
        precondition(rows > chunkTokens, "stepTokens must exceed chunkTokens")
        precondition((config.maxSessions ?? 1) >= 1, "maxSessions must be at least 1")
        self.config = config
        self.onEvent = onEvent
        stepTokens = rows
        sessionLimit = min(config.maxSessions ?? Int.max, rows - chunkTokens)
        runner = try StepRunner(model: model, config: .init(maxContext: config.maxContext, maxRows: rows,
                                                            maxSessions: config.maxSessions,
                                                            speculative: config.speculative,
                                                            draftVocabulary: config.draftVocabulary,
                                                            prefixCache: config.prefixCache, chunkTokens: chunkTokens,
                                                            pauseStore: config.preemption?.store))
        speculative = runner.speculative
        speculateUpTo = config.speculativeMaxDecoding ?? runner.defaultSpeculativeMaxDecoding
        eos = model.arch.eosTokenIDs
    }

    /// Queues a request; returns its id. Throws if it cannot fit in a
    /// session (prompt + maxNewTokens - 1 > maxContext). `sampling` nil:
    /// greedy. `logprobs`: report each token's log-probability under the
    /// raw model distribution and this many alternatives
    /// (0...TokenLogprobs.maxTop; nil: none). `constraint`: only tokens it
    /// allows (see `TokenConstraint`); the request ends (.stop) when it
    /// allows nothing. Its tokens are those of the unconstrained request
    /// where the model's own choice was allowed at every step.
    public func submit(prompt: [Int], maxNewTokens: Int, sampling: SamplingParams? = nil, stopAtEOS: Bool = true,
                       stopTokens: Set<Int> = [], logprobs: Int? = nil,
                       constraint: (any TokenConstraint)? = nil, priority: Int = 0) throws -> Int {
        precondition(!prompt.isEmpty, "empty prompt")
        precondition((0...TokenLogprobs.maxTop).contains(logprobs ?? 0), "logprobs out of range")
        precondition(maxNewTokens >= 1, "maxNewTokens must be at least 1")
        let need = prompt.count + maxNewTokens - 1
        guard need <= config.maxContext else { throw EngineError.contextFull(need, config.maxContext) }
        let stops = stopTokens.union(stopAtEOS ? Set(eos) : [])
        lock.lock(); defer { lock.unlock() }
        let id = nextID
        nextID += 1
        waiting.append(Request(id: id, prompt: prompt, maxNewTokens: maxNewTokens, stops: stops, sampling: sampling,
                               logprobs: logprobs, constraint: constraint, priority: priority, since: now()))
        return id
    }

    /// Queues a request (see the other `submit`).
    public func submit(_ r: GenerationRequest) throws -> Int {
        try submit(prompt: r.prompt, maxNewTokens: r.maxNewTokens, sampling: r.sampling, stopAtEOS: r.stopAtEOS,
                   stopTokens: r.stopTokens, logprobs: r.logprobs, constraint: r.constraint, priority: r.priority)
    }

    /// Cancels a request (waiting or running) at the next step boundary;
    /// it then finishes with `.cancelled`. Unknown or finished ids are ignored.
    public func cancel(_ id: Int) {
        lock.lock(); defer { lock.unlock() }
        cancelled.insert(id)
    }

    /// Requests waiting for a session, and running.
    public var counts: (waiting: Int, running: Int) {
        lock.lock(); defer { lock.unlock() }
        return (waiting.count, running)
    }

    /// Runs steps until no request is waiting or running.
    public func runUntilIdle() throws {
        while try step() {}
    }

    /// Admits waiting requests and runs one step. Returns false (and runs
    /// nothing) when there is no work. A thrown error leaves the running
    /// requests as they were before the step.
    @discardableResult
    public func step() throws -> Bool {
        let cancelling = takeCancellations()
        for i in active.indices.reversed() where cancelling.contains(active[i].id) {
            finish(i, .cancelled)
        }
        try admit()
        guard !active.isEmpty else { return false }

        // Decode rows first (every decoding request; verify rows of 2 while
        // speculating), then prompt chunks in arrival order while they fit;
        // each chunk ends at the next multiple of chunkTokens or the
        // prompt's end.
        let decoding = active.indices.filter { active[$0].fed == active[$0].prompt.count }
        let speculating = speculative && decoding.count <= speculateUpTo
            && 2 * decoding.count <= stepTokens - chunkTokens
        // A draft is verified only if keeping it cannot end the request
        // (the runner keeps a matching draft unconditionally): not a stop
        // token, two or more tokens to go, and its constraint still allows
        // something after it.
        func mayVerify(_ r: Request) -> Bool {
            guard speculating, let g = r.guess, !r.stops.contains(g), r.maxNewTokens - r.out.count >= 2 else { return false }
            return r.constraint?.allows(g) ?? true
        }
        // Masks of decoding constrained requests (and after their drafts):
        // requests concurrently, one request's in turn.
        var decodeMasks = computeMasks(decoding.filter { active[$0].constraint != nil }) { r, c in
            [c.mask()] + (mayVerify(r) ? [c.mask(after: r.guess!)] : [])
        }
        var take = [Int](repeating: 0, count: active.count)
        var rows = 0
        for i in decoding {
            var verify = mayVerify(active[i])
            if verify, let m = decodeMasks[i], m.count == 2, !(m[1]?.contains { $0 != 0 } ?? false) {
                verify = false                     // nothing allowed after the draft
                decodeMasks[i] = [m[0]]
            }
            take[i] = verify ? 2 : 1
            rows += take[i]
        }
        // Better priorities first, then arrival.
        let prompting = active.indices.filter { active[$0].fed < active[$0].prompt.count }
            .sorted { (active[$0].priority, $0) < (active[$1].priority, $1) }
        for i in prompting {
            let r = active[i]
            let n = min(chunkTokens - r.fed % chunkTokens, r.prompt.count - r.fed)
            guard rows + n <= stepTokens else { break }
            take[i] = n
            rows += n
        }
        let order = active.indices.filter { take[$0] > 0 }
        func isLast(_ i: Int) -> Bool { active[i].fed + take[i] >= active[i].prompt.count }
        func isVerify(_ i: Int) -> Bool { take[i] == 2 && active[i].fed == active[i].prompt.count }
        let promptMasks = computeMasks(order.filter { active[$0].constraint != nil && active[$0].fed < active[$0].prompt.count
                                                      && isLast($0) }) { _, c in [c.mask()] }

        var entries: [StepManifest.Entry] = []
        for i in order {
            let r = active[i]
            let prompting = r.fed < r.prompt.count
            let tokens = prompting ? Array(r.prompt[r.fed..<(r.fed + take[i])])
                : take[i] == 2 ? [r.out.last!, r.guess!] : [r.out.last!]
            let last = isLast(i), verify = isVerify(i)
            let sample = last ? StepManifest.Entry.Sample(params: r.sampling, logprobs: r.logprobs,
                                                         masks: (decodeMasks[i] ?? promptMasks[i]) ?? []) : nil
            // A draft for a verify row next step: 2 or more tokens to go after this one.
            let draft = speculative && !verify && speculating && last && r.maxNewTokens - r.out.count >= 3
            let next = prompting && !last ? r.prompt[r.fed + take[i]] : nil
            // Save the prompt's state at its last chunk boundary.
            let snapshot = prefixCaching && next != nil
                && r.fed + take[i] == (r.prompt.count - 1) / chunkTokens * chunkTokens
            entries.append(StepManifest.Entry(requestID: r.id, tokens: tokens, startPosition: r.position,
                                              logits: last ? .last : .none, sample: sample, verify: verify,
                                              draft: draft, next: next, snapshot: snapshot))
        }
        // The prompt chunk that comes after this step.
        if let i = prompting.first(where: { active[$0].fed + take[$0] < active[$0].prompt.count }) {
            let r = active[i], from = r.fed + take[i]
            runner.readAhead(prompt: r.prompt, range: from..<min(from + chunkTokens - from % chunkTokens, r.prompt.count))
        }
        runner.recordDraftLogits = recordDrafts
        let results = try runner.run(StepManifest(step: steps, entries: entries))
        steps += 1
        lastStep = entries.map { ($0.requestID, $0.tokens.count) }

        var ended: [(Int, FinishReason)] = []
        for (k, i) in order.enumerated() {
            if active[i].fed < active[i].prompt.count { active[i].fed += take[i] }
            let res = results[k]
            guard !res.tokens.isEmpty else { continue }
            let r = active[i]
            var reason: FinishReason? = nil
            for (j, tok) in res.tokens.enumerated() where reason == nil {
                active[i].out.append(tok)
                onEvent(.token(request: r.id, token: tok, logprobs: j < res.logprobs.count ? res.logprobs[j] : nil))
                if r.stops.contains(tok) { reason = .stop }
                else if active[i].out.count == r.maxNewTokens { reason = .length }
                else if let m = r.constraint {
                    // The sampler only gives allowed tokens (all-NaN logits aside);
                    // end when nothing more is allowed.
                    if !m.accept(tok) || !m.mask().contains(where: { $0 != 0 }) { reason = .stop }
                }
            }
            if let accepted = res.accepted {
                speculativeStats.cycles += 1
                if accepted { speculativeStats.accepted += 1 }
            }
            active[i].guess = reason == nil ? res.draft : nil
            if let t = res.draft, recordDrafts, let h = res.draftLogits {
                draftLog[r.id, default: [:]][active[i].out.count] = DraftRecord(token: t, logits: h)
            }
            if active[i].guess != nil, let o = draftOverride { active[i].guess = o(r.id, active[i].out) }
            if let reason { ended.append((i, reason)) }
        }
        for (i, reason) in ended.sorted(by: { $0.0 > $1.0 }) { finish(i, reason) }
        return true
    }

    /// Masks for requests `idx` (by active index): requests concurrently
    /// (constraints are independent), one request's masks in turn (a
    /// constraint is never used concurrently with itself).
    private func computeMasks(_ idx: [Int], _ f: (Request, any TokenConstraint) -> [[UInt32]?]) -> [Int: [[UInt32]?]] {
        var out = [[[UInt32]?]](repeating: [], count: idx.count)
        let rs = active
        withoutActuallyEscaping(f) { f in
            out.withUnsafeMutableBufferPointer { o in
                DispatchQueue.concurrentPerform(iterations: idx.count) { k in o[k] = f(rs[idx[k]], rs[idx[k]].constraint!) }
            }
        }
        var m: [Int: [[UInt32]?]] = [:]
        for (k, i) in idx.enumerated() { m[i] = out[k] }
        return m
    }

    private func takeCancellations() -> Set<Int> {
        lock.lock()
        let c = cancelled
        cancelled = []
        // Waiting requests finish at once; running ones in step().
        var gone: [Int] = []
        waiting.removeAll { r in
            guard c.contains(r.id) else { return false }
            gone.append(r.id)
            if r.paused { releases.append(r.id) }         // its saved state
            return true
        }
        lock.unlock()
        // Events go out without the lock held: a handler may call submit.
        for id in gone { onEvent(.finished(request: id, reason: .cancelled)) }
        return c
    }

    /// Ends active request i (its session is released by the next manifest).
    private func finish(_ i: Int, _ reason: FinishReason) {
        let r = active.remove(at: i)
        releases.append(r.id)
        lock.lock(); running = active.count; lock.unlock()
        onEvent(.finished(request: r.id, reason: reason))
    }

    /// Moves waiting requests to sessions, oldest first (started by the
    /// next manifest).
    private func admit() throws {
        if !releases.isEmpty {
            // Free finished requests' sessions first, so new ones can take them.
            _ = try runner.run(StepManifest(step: steps, entries: [], releases: releases))
            releases = []
        }
        try startWaiting()
        // Requests still waiting: pause running ones for them (see the type).
        guard config.preemption != nil else { return }
        let victims = chooseVictims()
        guard !victims.isEmpty else { return }
        _ = try runner.run(StepManifest(step: steps, entries: [], pauses: victims.map { active[$0].id }))
        let t = now()
        var back: [Request] = []
        for i in victims.sorted(by: >) {
            var r = active.remove(at: i)
            r.paused = true
            r.since = t
            back.append(r)
        }
        pauses += back.count
        lock.lock()
        waiting += back
        running = active.count
        lock.unlock()
        try startWaiting()
    }

    /// The waiting request to admit next: best priority, then waiting longest.
    private func nextWaiting() -> Int? {
        waiting.indices.min { (waiting[$0].priority, waiting[$0].since, waiting[$0].id)
            < (waiting[$1].priority, waiting[$1].since, waiting[$1].id) }
    }

    /// Moves waiting requests to sessions while they fit (resuming paused
    /// ones), in `nextWaiting` order.
    private func startWaiting() throws {
        var starts: [StepManifest.Start] = []
        var fresh: [Int] = []
        let t = now()
        while active.count < sessionLimit {
            lock.lock()
            guard let w = nextWaiting() else { lock.unlock(); break }
            lock.unlock()
            guard try runner.reserve() else { break }
            lock.lock()
            var r = waiting.remove(at: w)
            running = active.count + 1
            lock.unlock()
            if r.paused {
                starts.append(.init(requestID: r.id, resume: true))
                r.paused = false
            } else {
                starts.append(.init(requestID: r.id, prefix: runner.cachedPrefix(of: r.prompt) ?? []))
                fresh.append(r.id)
            }
            r.since = t
            active.append(r)
        }
        guard !starts.isEmpty else { return }
        _ = try runner.run(StepManifest(step: steps, entries: [], starts: starts))
        // Restored requests continue their prompt from the saved position
        // (a chunk boundary).
        for i in active.indices where fresh.contains(active[i].id) {
            active[i].fed = runner.position(of: active[i].id) ?? 0
        }
    }

    /// Running requests to pause for the waiting ones (active indices).
    private func chooseVictims() -> [Int] {
        lock.lock()
        let queue = waiting.sorted { ($0.priority, $0.since, $0.id) < ($1.priority, $1.since, $1.id) }
        lock.unlock()
        guard !queue.isEmpty, runner.canPauseRequests else { return [] }
        let t = now(), slice = config.preemption?.timeSlice
        var chosen: [Int] = []
        for w in queue {
            let free = active.indices.filter { !chosen.contains($0) && runner.canPause(active[$0].id) }
            // A better priority: the worst running one, latest arrival among ties.
            if let v = free.max(by: { (active[$0].priority, active[$0].id) < (active[$1].priority, active[$1].id) }),
               active[v].priority > w.priority {
                chosen.append(v)
                continue
            }
            // Equal priorities: turns once both waited and ran a slice.
            guard let slice, t - w.since >= slice else { continue }
            if let v = free.filter({ active[$0].priority == w.priority && t - active[$0].since >= slice })
                .min(by: { (active[$0].since, active[$0].id) < (active[$1].since, active[$1].id) }) {
                chosen.append(v)
            }
        }
        return chosen
    }

    /// Whether prompts are saved and looked up in the prefix cache.
    private var prefixCaching: Bool { runner.prefixCache != nil }

    /// The prefix cache's counts (nil: off).
    public var prefixCacheStats: PrefixCache.Stats? { runner.prefixCache?.stats }
}

extension Scheduler: GenerationBackend {
    public var vocabularySize: Int { runner.model.arch.vocabSize }
    public var maxContext: Int { config.maxContext }
    public var eosTokenIDs: [Int] { eos }
}
