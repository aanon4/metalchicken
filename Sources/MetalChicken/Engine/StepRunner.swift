import CryptoKit
import Foundation
import Metal

/// Runs `StepManifest`s for many requests in one batch: the engine side
/// of `Scheduler`. It owns a pool of sessions keyed by request id (started
/// and released by manifests), samples on the GPU as each entry asks
/// (sampling settings, logprobs, token masks), runs the MTP head for
/// speculative sessions, decides verify entries itself (keeps the draft
/// when the first sample equals it, else rolls the session back) and
/// returns what each entry produced. It never sees text, policies or
/// stop conditions: those are the scheduler's.
///
/// Entries are checked against the sessions (a request must be started,
/// at the manifest's position, within its context). One thread at a time.
public final class StepRunner {
    public struct Config: Sendable {
        /// Longest sequence of a request.
        public var maxContext: Int
        /// Rows per step, at most.
        public var maxRows: Int
        /// Sessions at most; nil: as many as fit in the GPU's recommended
        /// working set.
        public var maxSessions: Int?
        /// Speculative sessions (rollback copies and the MTP head's cache)
        /// if the model has a head.
        public var speculative: Bool
        /// Verify entries for a model without a head, whose drafts are the
        /// caller's (sessions with recurrent state then hold rollback copies).
        public var callerDrafts = false
        /// Drafts of the head an entry may check, at most (`callerDrafts`:
        /// `Model.maxVerifyTokens` limits both).
        public var headDrafts = 2
        /// The head drafts from the first this many token ids (nil or 0: all;
        /// the default means `BlockDraft.defaultVocabulary` for a draft model).
        public var draftVocabulary: Int?
        /// Prefix caching (nil: off). What is saved depends on `chunkTokens`,
        /// the caller's prompt chunks (see `PrefixCache`).
        public var prefixCache: PrefixCache.Config?
        public var chunkTokens: Int
        /// Where paused requests' states go when prefix caching is off
        /// (nil: then pausing is off; with prefix caching on, its store).
        public var pauseStore: PrefixCache.Config?

        /// The Mac's memory, asked before each session is made.
        public var memory = SystemMemory.current
        /// Sessions hold this many positions at first, or what their request
        /// needs, and grow by this many or a quarter when full. Same results
        /// for every value.
        public var growBy = 4096
        /// Tests: a session's size without its caches, not measured (and no
        /// other buffers counted), and per position.
        var sessionBytes: Int?
        var positionBytes: Int?

        public init(maxContext: Int, maxRows: Int, maxSessions: Int? = nil, speculative: Bool = true,
                    draftVocabulary: Int? = Session.defaultDraftVocabulary, prefixCache: PrefixCache.Config? = nil,
                    chunkTokens: Int = 0, pauseStore: PrefixCache.Config? = nil) {
            self.pauseStore = pauseStore
            self.maxContext = maxContext
            self.maxRows = maxRows
            self.maxSessions = maxSessions
            self.speculative = speculative
            self.draftVocabulary = draftVocabulary
            self.prefixCache = prefixCache
            self.chunkTokens = chunkTokens
        }
    }

    /// What one manifest entry produced.
    public struct EntryResult: Sendable, Equatable {
        public let requestID: Int
        /// Tokens kept, in order: none (no sample), one, or more (a verify
        /// entry: the drafts kept, then the sample after them).
        public var tokens: [Int] = []
        /// Their log-probabilities, if the entry asked.
        public var logprobs: [TokenLogprobs] = []
        /// Verify entries: how many of the drafts were kept.
        public var accepted: Int? = nil
        /// The head's draft of the token after the last kept (entries with
        /// `draft` or `verify`).
        public var draft: Int? = nil
        /// The head's drafts of the tokens after `draft` (entries with
        /// `moreDrafts`).
        public var moreDrafts: [Int] = []
        /// How sure the head is of each (`draftConfidence`), given those before.
        public var confidence: Double? = nil
        public var moreConfidence: [Double] = []
        /// Tests (`recordDraftLogits`): hashes of the drafts' logits rows.
        public var draftLogits: Int? = nil
        public var moreDraftLogits: [Int] = []
    }

    public let model: Model
    public let config: Config
    /// Whether sessions are speculative (model with an MTP head or a draft
    /// model, and `Config.speculative`).
    public let speculative: Bool
    /// ... with the model's own head, or a draft model (`Model.blockDraft`), which gives all its guesses at once.
    private let headed, blockDrafts: Bool
    /// Whether entries may be verify entries: with the head's drafts
    /// (`speculative`) or the caller's (`Config.callerDrafts`).
    public let verifies: Bool
    /// Tests: report `EntryResult.draftLogits`.
    public var recordDraftLogits = false
    /// Tests: fill released sessions with junk (`Session.scrub`).
    var scrubReleased = false
    /// Saved prefixes and paused states (`Config.prefixCache` or
    /// `pauseStore`).
    public let store: PrefixCache?
    /// The store, if prefix caching is on.
    public var prefixCache: PrefixCache? { config.prefixCache != nil ? store : nil }
    /// Whether requests can be paused.
    public var canPauseRequests: Bool { store != nil }

    let batch: Batch
    private let draftVocabulary: Int
    /// Longest verify entry (`Model.maxVerifyTokens`; with only the head's
    /// drafts at most `Config.headDrafts` of them).
    public let maxVerifyTokens: Int
    /// The head goes on drafting after the second while it gives all its
    /// drafts so far at least this probability together. Qwen4 on M5 Max, up to 4
    /// drafts: 0.8 and 0.6 alike on code, 0.6 1% slower on prose.
    var goOnFrom = 0.8
    private var pool: [Session] = []
    private var sessions: [Int: Session] = [:]
    /// Free sessions held for coming starts (`reserve`), in order.
    private var ready: [Session] = []
    private var allSessions: [Session] = []
    private var largestState = 0
    /// A session's bytes without its positional caches.
    private var baseBytes = 0
    /// See `shortage`: sessions that have run nothing, the size of the batch's
    /// buffers until they are used, and what was wired before both.
    private var untouched: Set<ObjectIdentifier> = []
    private var untouchedBatchBytes = 0
    private var wiredAtStart: Int? = nil
    private var wiredBeside: (bytes: Int, at: Date)? = nil
    /// When memory was last let go: macOS's count shows it later.
    private var freedAt = Date.distantPast
    private struct Track {
        var generated = 0
        /// The tokens in the session and the one after them (once known),
        /// for the keys of saved states.
        var tokens: [Int] = []
        var next: Int? = nil
        /// The recurrent states after the marked entries, in order.
        var marks: [(length: Int, state: Data)] = []
        /// The key of the state after `length` tokens.
        func key(_ length: Int) -> [Int]? {
            length < tokens.count ? Array(tokens[...length]) : length == tokens.count ? next.map { tokens + [$0] } : nil
        }
    }
    /// A paused request: its position and token history (the state is in
    /// the store under `pauseKey`).
    private struct Paused { let history: [Int]; let track: Track; var marks: [(length: Int, bytes: Int)] = [] }
    private var paused: [Int: Paused] = [:]
    private static func pauseKey(_ id: Int) -> [Int] { [-1, id] }
    private var tracks: [Int: Track] = [:]
    private var steps = 0

    public init(model: Model, config: Config) throws {
        precondition(config.maxContext >= 1 && config.maxRows >= 2, "bad runner config")
        self.model = model
        self.config = config
        headed = config.speculative && model.mtp != nil
        blockDrafts = config.speculative && model.blockDraft != nil
        speculative = headed || blockDrafts
        verifies = speculative || (config.callerDrafts && model.mtp == nil && model.maxVerifyTokens >= 2)
        let v = model.arch.vocabSize
        maxVerifyTokens = config.callerDrafts ? model.maxVerifyTokens : min(model.maxVerifyTokens, config.headDrafts + 1)
        let scored = config.draftVocabulary == Session.defaultDraftVocabulary && blockDrafts ? BlockDraft.defaultVocabulary : config.draftVocabulary
        draftVocabulary = min(scored.flatMap { $0 > 0 ? $0 : nil } ?? v, v)
        let allocated = model.context.device.currentAllocatedSize
        batch = try model.makeBatch(maxRows: config.maxRows, maxContext: config.maxContext, maxWindow: 1)
        if blockDrafts { try batch.useBlockDraft() }
        if verifies && model.keepsRecurrentState && maxVerifyTokens > model.midTokens { try batch.keepInputs() }
        if blockDrafts && batch.startLayers > 0 { stepsAhead = 0 }
        untouchedBatchBytes = config.sessionBytes != nil ? 0 : max(0, model.context.device.currentAllocatedSize - allocated)
        if let pc = config.prefixCache ?? config.pauseStore {
            precondition(config.chunkTokens >= 1, "the store needs the chunk size")
            // What a snapshot's bits depend on: the model's files and
            // numerics, the chunking, the context and the session layout.
            var h = SHA256()
            h.update(data: Data("prefix-cache v2".utf8))
            h.update(data: try model.fileIdentity)
            h.update(data: Data(try model.context.numericsFingerprint.utf8))
            h.update(data: Data("chunk \(config.chunkTokens) context \(config.maxContext) speculative \(speculative)".utf8))
            if let l = model.arch.loop { h.update(data: Data("loops \(l.count)".utf8)) }
            if blockDrafts { h.update(data: try model.blockDraft!.weights.fileIdentity) }
            // Their caches' format, which a setting outside the numerics can change.
            if let s = batch.hybrid?.attn { h.update(data: Data("caches \(model.attentionWeights.map { model.ops.cacheFormat($0.weights, scratch: s) })".utf8)) }
            for (k, v) in model.options.sorted(by: { $0.key < $1.key }) { h.update(data: Data("option \(k) \(v)".utf8)) }
            store = try PrefixCache(config: pc, identity: h.finalize().map { String(format: "%02x", $0) }.joined())
        } else {
            store = nil
        }
    }

    /// The longest saved prefix (a running request's marks among them: that
    /// state is then saved for it) that `prompt` starts with, leaving at least
    /// one token to run: a key for `StepManifest.Start` (the restored
    /// session holds key.count - 1 tokens), or nil.
    public func cachedPrefix(of prompt: [Int]) -> [Int]? {
        guard let pc = prefixCache else { return nil }
        let saved = pc.longestKey(in: prompt, maxLength: prompt.count - 1)
        var best: (id: Int, mark: (length: Int, state: Data), key: [Int])? = nil
        for (id, t) in tracks where sessions[id] != nil {
            for m in t.marks where m.length + 1 > max(saved?.count ?? 0, best?.key.count ?? 0) && m.length < prompt.count {
                if let k = t.key(m.length), prompt.starts(with: k) { best = (id, m, k) }
            }
        }
        guard let b = best else { return saved }
        pc.insert(key: b.key, data: captured(sessions[b.id]!, length: b.mark.length, recurrent: b.mark.state))
        return b.key
    }

    /// Tokens in a running request's session (after a start: those restored).
    public func position(of id: Int) -> Int? { sessions[id]?.position }

    /// A hint: the tokens at `range` of a request's `prompt` come in a step
    /// after the next `run` (data they need from disk is read meanwhile).
    public func readAhead(prompt: [Int], range: Range<Int>) { model.readAhead(prompt, range: range) }

    /// Whether a running request's state could be saved now (pausing it).
    public func canPause(_ id: Int) -> Bool {
        guard let st = store, sessions[id] != nil else { return false }
        return st.canPin(stateBytes(id))
    }

    /// What a running request's saved state would take.
    func stateBytes(_ id: Int) -> Int {
        guard let s = sessions[id] else { return 0 }
        return s.stateBytes(length: s.position) + (tracks[id]?.marks.reduce(0) { $0 + $1.state.count } ?? 0)
    }

    /// Requests paused (state saved, no session).
    public var pausedCount: Int { paused.count }

    /// The device's default for how many decoding requests may speculate.
    public var defaultSpeculativeMaxDecoding: Int { model.context.tuning.performance.speculativeMaxDecoding }

    /// The device's default for how many requests priority may favour.
    public var defaultFavouredMaxDecoding: Int { model.context.tuning.performance.favouredMaxDecoding }
    /// Whether to measure step times: the device's default, and always for a draft model, whose guesses are many.
    var defaultMeasuresStepTimes: Bool { model.context.tuning.performance.measuresStepTimes || blockDrafts }
    /// The head reports how sure it is of its drafts.
    var draftConfidence: Bool {
        get { batch.draftConfidence }
        set { batch.draftConfidence = newValue }
    }
    /// ... and from how many decoding.
    var favouredMinDecoding: Int { model.context.tuning.performance.favouredMinDecoding }

    /// The device's default for how many requests may get more drafts than one.
    public var defaultHeadDrafts: Int { model.context.tuning.performance.headDrafts }
    public var defaultSecondDraftMaxDecoding: Int { model.context.tuning.performance.secondDraftMaxDecoding }
    public var defaultThirdDraftMaxDecoding: Int { model.context.tuning.performance.thirdDraftMaxDecoding }

    /// Makes room for one more request of `positions` tokens so far and soon
    /// (a manifest's `starts` then binds it): false if it does not fit
    /// (`maxSessions`, or memory: the GPU's for this program and what the
    /// whole Mac has wired). Throws if not even an empty session fits.
    public func reserve(positions: Int = 0) throws -> Bool {
        if allSessions.isEmpty { try makeFirstSession() }
        let want = Session.wholeBlocks(max(positions, config.growBy), maxContext: config.maxContext)
        if let i = bestFit(want) {
            let s = pool[i]
            if s.capacity < want || s.capacity > 2 * want {
                pool.remove(at: i)
                let room = fits(cacheBytes(want) - cacheBytes(s.capacity))
                pool.append(s)
                guard room else { return false }
                try resize(s, to: want, keeping: 0)
                ready.append(pool.removeLast())
            } else {
                ready.append(pool.remove(at: i))
            }
            return true
        }
        if let max = config.maxSessions, allSessions.count >= max { return false }
        guard fits(baseBytes + cacheBytes(want)) else { return false }
        ready.append(try makeSession(want))
        return true
    }

    /// The free session (index in `pool`) for `want` positions: the smallest
    /// that holds them, else the largest.
    private func bestFit(_ want: Int) -> Int? {
        pool.indices.filter { pool[$0].capacity >= want }.min { pool[$0].capacity < pool[$1].capacity }
            ?? pool.indices.max { pool[$0].capacity < pool[$1].capacity }
    }

    /// Makes a running request's session hold `positions` tokens, with some
    /// to spare if they fit; false (nothing changed) if there is no memory.
    public func grow(_ id: Int, to positions: Int) throws -> Bool {
        guard let s = sessions[id] else { return false }
        return try grow(s, to: positions, keeping: min(s.position + 1, s.capacity))
    }

    private func grow(_ s: Session, to positions: Int, keeping rows: Int) throws -> Bool {
        let least = Session.wholeBlocks(positions, maxContext: config.maxContext)
        if s.capacity >= least { return true }
        let spare = Session.wholeBlocks(max(least, s.capacity + max(config.growBy, s.capacity / 4)), maxContext: config.maxContext)
        for n in spare > least ? [spare, least] : [least] where fits(cacheBytes(n) - cacheBytes(s.capacity)) {
            try resize(s, to: n, keeping: rows)
            grown += 1
            return true
        }
        return false
    }

    /// Sessions grown while they ran (diagnostics and tests).
    private(set) var grown = 0
    /// Positions each session holds (tests).
    var capacities: [Int] { allSessions.map(\.capacity) }

    private func resize(_ s: Session, to positions: Int, keeping rows: Int) throws {
        ahead = []                    // they use the old buffers
        if positions < s.capacity { freedAt = Date() }
        try s.resize(to: positions, keeping: rows)
    }

    /// Whether `bytes` more fit. If not, free sessions are made small, then
    /// let go (all but one session: sizes are read from it).
    private func fits(_ bytes: Int) -> Bool {
        guard bytes > 0 else { return true }
        store?.makeRoom(bytes)
        func room(waiting seconds: Double) -> Bool {
            let d = model.context.device
            if config.maxSessions == nil, d.currentAllocatedSize + bytes > Int(d.recommendedMaxWorkingSetSize) { return false }
            return shortage(adding: bytes, waiting: seconds) == nil
        }
        if room(waiting: 0) { return true }
        let small = Session.wholeBlocks(config.growBy, maxContext: config.maxContext)
        for s in pool where s.capacity > small { try? resize(s, to: small, keeping: 0) }
        if room(waiting: 0) { return true }
        while allSessions.count > 1, let s = pool.popLast() {
            ahead = []
            allSessions.removeAll { $0 === s }
            untouched.remove(ObjectIdentifier(s))
            freedAt = Date()
        }
        // Memory just let go shows late.
        return Date().timeIntervalSince(freedAt) < 2 && room(waiting: config.sessionBytes == nil ? 2 : 0)
    }

    private func cacheBytes(_ positions: Int) -> Int {
        let n = Session.wholeBlocks(positions, maxContext: config.maxContext)
        if config.sessionBytes != nil { return n * (config.positionBytes ?? 0) }
        return allSessions.first?.cacheBytes(n) ?? 0
    }

    private func bytes(_ ss: some Sequence<Session>) -> Int { ss.reduce(0) { $0 + baseBytes + cacheBytes($1.capacity) } }

    /// Why another `bytes` would leave the Mac too little memory. macOS's
    /// count of wired memory is up to a second or so late, and memory is wired
    /// only when the GPU first uses it (and may be let go when idle), so our
    /// sessions count in full beside the rest of what is wired.
    private func shortage(adding bytes: Int, waiting seconds: Double = 0) -> String? {
        var m = config.memory
        m.ignoreBelow = min(m.ignoreBelow, 10_000_000)   // many small ones add up
        noteWired()
        guard let now = m.wiredBytes() else { return nil }
        let rest = max(wiredAtStart ?? now, wiredBeside?.bytes ?? 0) + untouchedBatchBytes
        return m.shortage(adding: max(rest + self.bytes(allSessions), now) - now + bytes + savingBytes, waiting: seconds)
    }

    /// A session's state for the store; notes its size (`savingBytes`).
    private func captured(_ s: Session, length: Int? = nil, recurrent: Data? = nil, cuts: [Data] = []) -> Data {
        let d = s.captureState(length: length ?? s.position, recurrent: recurrent, cuts: cuts)
        largestState = max(largestState, d.count)
        return d
    }

    /// Keeps an ending request's state in the prefix cache (`StepManifest.Save`).
    private func save(_ s: Session, _ t: Track, whole: Bool) {
        guard let pc = prefixCache, t.tokens.count == s.position else { return }
        let length = whole ? s.position : t.marks.last?.length ?? 0
        guard length >= max(1, pc.config.minTokens), let key = t.key(length), !pc.contains(key) else { return }
        let cuts = t.marks.filter { $0.length < length }
        pc.insert(key: key, cuts: cuts.map(\.length),
                  data: captured(s, length: length, recurrent: whole ? nil : t.marks.last!.state, cuts: cuts.map(\.state)))
    }

    /// Memory for states on their way to and from the disk: one just copied,
    /// one being written and one being read. Not kept for a session alone,
    /// which has nobody to make room for.
    private var savingBytes: Int { allSessions.count > 1 ? 3 * largestState : 0 }

    /// What is wired beside our sessions: the most seen in the last minute.
    private func noteWired() {
        guard let now = config.memory.wiredBytes() else { return }
        if wiredAtStart == nil { wiredAtStart = now }
        let t = Date()
        guard t.timeIntervalSince(freedAt) > 2 else { return }
        let beside = now - bytes(allSessions.filter { !untouched.contains(ObjectIdentifier($0)) })
        if let w = wiredBeside, w.bytes > beside, t.timeIntervalSince(w.at) < 60 { return }
        wiredBeside = (beside, t)
    }

    /// Makes the first session, if there is none: throws if it does not fit,
    /// so that a model that cannot answer fails when it is loaded.
    func makeFirstSession() throws {
        guard allSessions.isEmpty else { return }
        pool.append(try makeSession(Session.wholeBlocks(config.growBy, maxContext: config.maxContext)))
        guard let why = shortage(adding: 0) else { return }
        pool = []; allSessions = []; untouched = []
        throw MetalChickenError.outOfMemory(why)
    }

    private func makeSession(_ positions: Int) throws -> Session {
        noteWired()
        let before = model.context.device.currentAllocatedSize
        let s = try model.makeSession(maxContext: config.maxContext, requestID: allSessions.count, maxWindow: 1,
                                      speculative: verifies, batch: batch, capacity: positions)
        if allSessions.isEmpty {
            baseBytes = config.sessionBytes
                ?? max(0, model.context.device.currentAllocatedSize - before - s.cacheBytes(s.capacity))
        }
        allSessions.append(s)
        untouched.insert(ObjectIdentifier(s))
        return s
    }

    /// The step sizes `measureStepTimes` measures.
    func measurableRows(upTo most: Int) -> Int {
        max(0, min(most, config.maxRows, config.maxContext))
    }

    /// What step times depend on: the model's files and options, the kernels,
    /// the GPU, the system and the tuning, and what a step computes.
    func stepTimesKey(rows: Int) throws -> String {
        var h = SHA256()
        h.update(data: Data("step-times v1".utf8))
        h.update(data: try model.fileIdentity)
        let c = model.context, enc = JSONEncoder()
        enc.outputFormatting = .sortedKeys
        h.update(data: Data(try c.numericsFingerprint.utf8))
        h.update(data: try enc.encode(c.tuning.performance))
        h.update(data: Data("\(c.device.name) rows \(rows) speculative \(speculative) drafts \(draftVocabulary)".utf8))
        if let l = model.arch.loop { h.update(data: Data("loops \(l.count)".utf8)) }
        if blockDrafts { h.update(data: try model.blockDraft!.weights.fileIdentity) }
        for (k, v) in model.options.sorted(by: { $0.key < $1.key }) { h.update(data: Data("option \(k) \(v)".utf8)) }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Milliseconds of decode steps of 1, 2, ... rows (up to `most`), with no
    /// request running: the best of
    /// two after a warm-up, in one session, which stays in the pool.
    func measureStepTimes(upTo most: Int) throws -> [Double] {
        precondition(sessions.isEmpty, "step times are measured before requests run")
        let most = measurableRows(upTo: most)
        guard most >= 1 else { return [] }
        batch.decodeKernels = true
        defer { batch.decodeKernels = false }
        let id = Int.min, v = model.arch.vocabSize
        let tokens = (0..<most).map { ($0 * 7919 + 1009) % v }
        func time(_ rows: Int) throws -> Double {
            guard try reserve() else { throw ManifestError.unsupported("no session to measure step times in") }
            let start = DispatchTime.now().uptimeNanoseconds
            _ = try run(StepManifest(step: 0, entries: [.init(requestID: id, tokens: Array(tokens.prefix(rows)), startPosition: 0,
                                                              logits: .last, sample: .init(), draft: speculative)],
                                     starts: [.init(requestID: id)]))
            let end = DispatchTime.now().uptimeNanoseconds
            _ = try run(StepManifest(step: 0, entries: [], releases: [id]))
            return Double(end - start) / 1e6
        }
        _ = try time(most)
        var best = [Double](repeating: .infinity, count: most)
        for _ in 0..<2 { for r in 1...most { best[r - 1] = min(best[r - 1], try time(r)) } }
        return best
    }

    /// Sessions made that have run something.
    var usedSessions: Int { allSessions.count - untouched.count }

    /// Requests holding a session.
    public var running: Int { sessions.count }

    /// Applies the manifest's releases and starts, then runs its entries
    /// (if any) as one batched step. Returns one result per entry, in order.
    /// A manifest that disagrees with the runner's state (or asks for
    /// something it cannot do) is refused before anything changes.
    public func run(_ m: StepManifest) throws -> [EntryResult] {
        // Check everything first: lifecycle, then entries against the
        // sessions as they will be.
        for id in m.releases where sessions[id] == nil && paused[id] == nil {
            throw ManifestError.unsupported("release of request \(id), which is not running")
        }
        let startIDs = m.starts.map(\.requestID)
        guard Set(m.releases).count == m.releases.count, Set(startIDs).count == startIDs.count,
              Set(m.pauses).count == m.pauses.count else {
            throw ManifestError.unsupported("a request started, released or paused twice")
        }
        for v in m.saves {
            guard prefixCache != nil, sessions[v.requestID] != nil, m.releases.contains(v.requestID) else {
                throw ManifestError.unsupported("save of request \(v.requestID), which does not end here (or prefix caching is off)")
            }
        }
        for id in m.pauses {
            guard sessions[id] != nil, !m.releases.contains(id), store != nil else {
                throw ManifestError.unsupported("pause of request \(id), which is not running (or pausing is off)")
            }
        }
        for st in m.starts {
            let running = sessions[st.requestID] != nil && !m.releases.contains(st.requestID)
                && !m.pauses.contains(st.requestID)
            let isPaused = paused[st.requestID] != nil && !m.releases.contains(st.requestID)
            guard !running, st.resume == isPaused, !(st.resume && !st.prefix.isEmpty) else {
                throw ManifestError.unsupported(st.resume ? "resume of request \(st.requestID), which is not paused"
                                                : "request \(st.requestID) started twice")
            }
        }
        guard m.starts.count <= ready.count + m.pauses.count else {
            throw ManifestError.unsupported("\(m.starts.count) starts with \(ready.count) sessions reserved")
        }
        for st in m.starts where !st.prefix.isEmpty || st.resume {
            guard st.resume || (prefixCache != nil && st.prefix.count >= 2) else {
                throw ManifestError.unsupported("bad prefix for request \(st.requestID)")
            }
            // Its position is known only once restored.
            guard !m.entries.contains(where: { $0.requestID == st.requestID }) else {
                throw ManifestError.unsupported("request \(st.requestID): entries of a restored request come in a later manifest")
            }
        }
        let released = Set(m.releases), started = Set(startIDs), pausing = Set(m.pauses)
        try check(m.entries) { id in
            started.contains(id) ? 0 : released.contains(id) || pausing.contains(id) ? nil : self.sessions[id]?.position
        }
        for e in m.entries {
            guard let s = sessions[e.requestID] else { continue }
            try hold(s, e.startPosition + e.tokens.count, keeping: s.position)
        }
        for id in m.releases {
            if paused.removeValue(forKey: id) != nil {
                store!.remove(Self.pauseKey(id))
                continue
            }
            if let v = m.saves.first(where: { $0.requestID == id }) { save(sessions[id]!, tracks[id]!, whole: v.whole) }
            if scrubReleased { sessions[id]!.scrub() }
            pool.append(sessions.removeValue(forKey: id)!)
            tracks[id] = nil
        }
        for id in m.pauses {
            // The state at the session's position, then the session is free
            // (a start in this manifest may take it).
            let s = sessions.removeValue(forKey: id)!
            store!.insert(key: Self.pauseKey(id), data: captured(s, cuts: tracks[id]!.marks.map(\.state)), pinned: true)
            let history = s.hybrid.map { r in (0..<s.position).map { Int(r.history[$0]) } }
                ?? Array(repeating: 0, count: s.position)
            var t = tracks.removeValue(forKey: id)!
            let marks = t.marks.map { ($0.length, $0.state.count) }
            t.marks = []                                   // their bytes are in the store
            paused[id] = Paused(history: history, track: t, marks: marks)
            if scrubReleased { s.scrub() }
            pool.append(s)
        }
        for st in m.starts {
            // The reserved ones in order, then those just paused.
            let tokens = Array(st.prefix.dropLast())
            let need = max(paused[st.requestID]?.history.count ?? tokens.count,
                           m.entries.first { $0.requestID == st.requestID }?.tokens.count ?? 0)
            let s = ready.isEmpty ? pool[bestFit(need)!] : ready[0]
            try hold(s, need, keeping: 0)
            if ready.isEmpty { pool.removeAll { $0 === s } } else { ready.removeFirst() }
            var t = Track()
            if st.resume {
                let p = paused.removeValue(forKey: st.requestID)!
                let key = Self.pauseKey(st.requestID)
                guard let d = try store!.take(key), s.restore(tokens: p.history, from: .init(
                    data: d.data, length: p.history.count, cuts: p.marks.map(\.length))) else {
                    throw ManifestError.unsupported("paused state of request \(st.requestID) lost")
                }
                store!.remove(key)
                t = p.track
                t.generated = 0
                var from = d.data.endIndex - p.marks.reduce(0) { $0 + $1.bytes }
                for m in p.marks {                         // copies: a slice would keep the whole state
                    t.marks.append((m.length, Data(d.data[from..<(from + m.bytes)])))
                    from += m.bytes
                }
            } else if !st.prefix.isEmpty, let d = try prefixCache!.take(st.prefix), s.restore(tokens: tokens, from: d) {
                t.tokens = tokens
            } else {
                s.reset()
            }
            sessions[st.requestID] = s
            tracks[st.requestID] = t
        }
        guard !m.entries.isEmpty else { return [] }
        let results = try step(m.entries)
        // The GPU has used, and so wired, these now.
        for e in m.entries { if let s = sessions[e.requestID] { untouched.remove(ObjectIdentifier(s)) } }
        untouchedBatchBytes = 0
        noteWired()
        return results
    }

    /// Makes `s` hold a step's `positions` and the one after (more drafts
    /// write it); callers that `reserve` and `grow` first never see it fail.
    private func hold(_ s: Session, _ positions: Int, keeping rows: Int) throws {
        guard try grow(s, to: positions + 1, keeping: rows) else {
            throw MetalChickenError.outOfMemory(shortage(adding: cacheBytes(positions + 1) - cacheBytes(s.capacity))
                ?? "not enough GPU memory for \(positions) tokens")
        }
    }

    /// Refuses entries this runner cannot run; `position(id)`: the
    /// request's cached length, nil if it is not running.
    private func check(_ es: [StepManifest.Entry], position: (Int) -> Int?) throws {
        guard es.reduce(0, { $0 + $1.tokens.count }) <= config.maxRows else {
            throw ManifestError.unsupported("\(es.reduce(0) { $0 + $1.tokens.count }) tokens in a step of at most \(config.maxRows) rows")
        }
        var seen = Set<Int>(), row = 0
        for e in es {
            row += e.tokens.count
            guard let p = position(e.requestID) else { throw ManifestError.unsupported("request \(e.requestID) is not running") }
            guard seen.insert(e.requestID).inserted else { throw ManifestError.unsupported("request \(e.requestID) twice in one step") }
            guard !e.tokens.isEmpty else { throw ManifestError.empty }
            guard e.startPosition == p else {
                throw ManifestError.positionMismatch(requestID: e.requestID, cached: p, manifest: e.startPosition)
            }
            guard p + e.tokens.count <= config.maxContext else {
                throw EngineError.contextFull(p + e.tokens.count, config.maxContext)
            }
            guard e.sample != nil || e.logits == .none else {
                throw ManifestError.unsupported("StepRunner samples; it does not return logits")
            }
            if e.verify {
                guard (2...max(2, maxVerifyTokens)).contains(e.tokens.count), e.sample != nil, verifies else {
                    throw ManifestError.unsupported("a verify entry is [last, draft, ...] of at most \(maxVerifyTokens) tokens, sampled, in a session that can roll back")
                }
            }
            if e.verify && e.tokens.count > model.midTokens && row > batch.keptRows {
                throw ManifestError.unsupported("a verify entry of \(e.tokens.count) tokens must be in the step's first \(batch.keptRows) rows")
            }
            if e.draft && (!speculative || e.sample == nil) {
                throw ManifestError.unsupported("drafts need a sampled entry in a speculative session")
            }
            if e.moreDraftsFrom > 0 && !draftConfidence {
                throw ManifestError.unsupported("moreDraftsFrom needs draftConfidence")
            }
            if e.moreDrafts != 0 && !(speculative && e.moreDrafts > 0 && (e.draft || e.verify)) {
                throw ManifestError.unsupported("more drafts need a first")
            }
            if let s = e.sample, !s.masks.isEmpty, s.masks.count != (e.verify ? e.tokens.count : 1) {
                throw ManifestError.unsupported("one mask (or nil) per sampled row")
            }
            let words = (model.arch.vocabSize + 31) / 32
            if let s = e.sample, s.masks.contains(where: { $0 != nil && $0!.count != words }) {
                throw ManifestError.unsupported("a mask must have \(words) words")
            }
            if let lp = e.sample?.logprobs, !(0...TokenLogprobs.maxTop).contains(lp) {
                throw ManifestError.unsupported("logprobs must be in 0...\(TokenLogprobs.maxTop)")
            }
            if headed && e.sample == nil && e.next == nil {
                throw ManifestError.unsupported("request \(e.requestID): an unsampled entry of a speculative session needs `next`")
            }
            if e.mark {
                guard prefixCache != nil, e.sample == nil, e.next != nil else {
                    throw ManifestError.unsupported("a mark is an unsampled entry with `next`, and needs prefix caching")
                }
            }
        }
    }

    /// What encoding a step depends on, per entry. Token ids and positions
    /// are not here: the GPU reads them from the step's input slot.
    private struct Row: Equatable {
        let session: Session
        let id: Int
        var tokens: Int
        var start: Int
        /// Tokens the session has generated (where its samples go).
        var generated: Int
        var sampled = true
        var sampling: SamplingParams? = nil
        var logprobs: Int? = nil
        var masks: [[UInt32]?] = []
        var verify = false
        var draft = false
        /// The model has a head that drafts.
        var headed = true

        /// Drafts the head makes: verify entries one for every outcome.
        var drafts: Int { !headed ? 0 : verify ? tokens : draft ? 1 : 0 }
        var sampleRows: Int { !sampled ? 0 : verify ? tokens : 1 }

        static func == (a: Row, b: Row) -> Bool {
            a.session === b.session && a.id == b.id && a.tokens == b.tokens && a.start == b.start
                && a.generated == b.generated && a.sampled == b.sampled && a.sampling == b.sampling
                && a.logprobs == b.logprobs && a.masks == b.masks && a.verify == b.verify && a.draft == b.draft
        }
    }

    /// A step's layout: the batch's entries and the MTP head's.
    private struct Layout {
        var entries: [Batch.Entry] = []
        var heads: [Batch.MTPEntry] = []
        /// By entry: its first row of the head's, and its first draft.
        var mtpRow: [Int: Int] = [:], draftIndex: [Int: Int] = [:]
        var logitRows = 0
        /// Recurrent state slots, by entry.
        var slots: [[Int?]] { entries.map { [$0.from, $0.to, $0.mid, $0.mid2] } }
    }

    /// Lays out a step number `number` (takes the sessions' state slots).
    private func layout(_ rows: [Row], number: Int) -> Layout {
        var l = Layout()
        // The MTP head's rows (speculative sessions: every entry): drafting
        // entries first, then the rest, which only fill its cache.
        let idx = Array(rows.indices)
        let order = headed ? idx.filter { rows[$0].drafts > 0 } + idx.filter { rows[$0].drafts == 0 } : []
        var mtpRows = 0, draftCount = 0
        for k in order {
            l.mtpRow[k] = mtpRows
            mtpRows += rows[k].tokens
            if rows[k].drafts > 0 { l.draftIndex[k] = draftCount; draftCount += rows[k].drafts }
        }
        var headByIndex: [Int: Batch.MTPEntry] = [:]
        var row = 0
        for (k, r) in rows.enumerated() {
            var target: Session.SampleTarget? = nil
            if r.sampled {
                target = Session.SampleTarget(nextSlot: (number + 1) % 2, outIndex: r.generated, nextRow: row,
                                              sampling: r.sampling, rows: r.sampleRows, logprobs: r.logprobs, masks: r.masks)
            }
            if let m = l.mtpRow[k] {
                target?.nextIDs = batch.mtpInput(row: m + r.tokens - r.sampleRows)
                headByIndex[k] = Batch.MTPEntry(session: r.session, row: row, tokens: r.tokens, start: r.start,
                                                headRows: r.drafts, decode: r.verify, draftIndex: l.draftIndex[k] ?? 0, sampling: r.sampling)
            }
            l.entries.append(r.session.stepEntry(row: row, tokens: r.tokens, headRows: r.sampleRows, logitRow: l.logitRows,
                                                 sample: target, rollback: r.verify))
            l.logitRows += r.sampleRows
            row += r.tokens
        }
        l.heads = order.map { headByIndex[$0]! }
        return l
    }

    // MARK: Steps encoded ahead

    /// While a step runs on the GPU, up to this many likely next ones are
    /// encoded (which drafts are kept, how many drafts the caller has checked
    /// next); if the next one is among them it only has to be committed.
    /// Results do not depend on it. 0: none, as with a draft model where steps go to the GPU in pieces: the
    /// next step then depends on how sure the guesses are, so few are right, and pieces wait as little.
    var stepsAhead = 4
    /// ... each at least this likely: with many requests few guesses are right.
    var leastLikely = 0.05
    /// The draft model's pass is sent behind a step before the step has ended. Tests: false. The guesses are the same.
    var draftsEarly = true
    /// Tests: go on when the running step has ended.
    var encodesAheadAlways = false
    /// Steps since the start that could have been encoded ahead (all their
    /// entries follow sampled ones), those that were, and all encoded ahead.
    private(set) var aheadStats = (steps: 0, hits: 0, encoded: 0)

    private struct Ahead {
        let rows: [Row]
        let slots: [[Int?]]
        let confidence: Bool
        let step: Batch.Prepared
    }
    private var ahead: [Ahead] = []
    /// Encoding a step takes about this long; the draft model's pass, from its commit on; when the one running should end.
    private var encodeSeconds = 5e-4, passSeconds = 1e-3, passEnd = 0.0

    /// What an entry's step was (tokens, most drafts to check after it), and
    /// what came of it: tokens dropped, then the next entry's tokens.
    private struct Kind: Hashable { let tokens: Int, most: Int }
    private struct Outcome: Hashable { let dropped: Int, next: Int }
    private var outcomes: [Kind: [Outcome: Double]] = [:]
    private var lastOutcome: [Int: (kind: Kind, dropped: Int)] = [:]

    /// Learns from what the caller asks for now, given the last step.
    private func learn(_ rows: [Row]) {
        for r in rows where r.sampled {
            guard let l = lastOutcome[r.id] else { continue }
            var seen = outcomes[l.kind] ?? [:]
            for k in seen.keys { seen[k]! *= 0.97 }
            seen[Outcome(dropped: l.dropped, next: r.tokens), default: 0] += 1
            outcomes[l.kind] = seen
        }
        if !rows.isEmpty, rows.allSatisfy({ lastOutcome[$0.id] != nil }) { aheadStats.steps += 1 }
        lastOutcome = [:]
    }

    /// Encodes the likeliest steps after step `number - 1` of `rows`, until
    /// `running` ends: that step, or with `dropped` (how many tokens of each
    /// entry were, once known) the draft model's pass after it.
    private func encodeAhead(_ rows: [Row], _ kinds: [Kind], _ l: Layout, number: Int, running: MTLCommandBuffer?, dropped known: [Int]? = nil) {
        if let known {      // those for another outcome are of no use now
            ahead.removeAll { a in zip(zip(a.rows, rows), known).contains { $0.0.start != $0.1.start + $0.1.tokens - $1 } }
        }
        guard stepsAhead > 0, rows.allSatisfy({ $0.sampled && $0.masks.isEmpty }) else { return }
        // Per entry: the next one and the state slot it reads (nil: as the
        // step left it). The likeliest combinations, best first.
        typealias Choice = (row: Row, override: Int?, weight: Double)
        var combined: [(choices: [Choice], weight: Double)] = [([], 1)]
        for (k, r) in rows.enumerated() {
            let seen = outcomes[kinds[k]] ?? [:], total = seen.values.reduce(0, +)
            var likely: [(dropped: Int, next: Int, weight: Double)] = []
            for dropped in known.map({ $0[k]...$0[k] }) ?? 0...(r.verify ? r.tokens - 1 : 0) {
                let kept = r.tokens - dropped
                for next in 1...(1 + kinds[k].most) where r.start + kept + next <= config.maxContext {
                    likely.append((dropped, next, ((seen[Outcome(dropped: dropped, next: next)] ?? 0) + 0.1) / (total + 1)))
                }
            }
            if known != nil {
                let sum = likely.reduce(0) { $0 + $1.weight }
                for i in likely.indices { likely[i].weight /= sum }
            }
            // Only the likeliest can be among the likeliest combinations.
            likely.sort { $0.weight > $1.weight }
            let choices: [Choice] = likely.prefix(stepsAhead).map { dropped, next, weight in
                let kept = r.tokens - dropped
                var n = r
                n.start += kept
                n.generated += r.verify ? kept : 1
                n.tokens = next
                n.verify = next > 1
                n.draft = next == 1 && r.drafts > 0
                let override = dropped == 0 || !model.keepsRecurrentState ? nil : kept == 1 || l.entries[k].redo ? l.entries[k].mid : l.entries[k].mid2
                return (n, override, weight)
            }
            combined = combined.flatMap { c in choices.map { (c.choices + [$0], c.weight * $0.weight) } }
                .sorted { $0.weight > $1.weight }
            combined = Array(combined.prefix(stepsAhead))
        }
        for c in combined where c.weight >= leastLikely {
            if known != nil, ahead.contains(where: { $0.rows == c.choices.map(\.row) }) { continue }
            guard encodesAheadAlways || running.map({ $0.status.rawValue < MTLCommandBufferStatus.completed.rawValue }) ?? false else { return }
            // The draft model's pass is short: what is begun must be done when it ends.
            let begun = ProcessInfo.processInfo.systemUptime
            if known != nil, !encodesAheadAlways, begun + encodeSeconds > passEnd { return }
            // A queue has 64 command buffers and waits for one without end:
            // the steps held here never take more than half.
            guard ahead.reduce(0, { $0 + $1.step.bufferCount }) < 32 else { return }
            let next = c.choices.map(\.row)
            // One that has to grow first is encoded then.
            guard next.allSatisfy({ min($0.start + $0.tokens + 1, config.maxContext) <= $0.session.capacity }) else { continue }
            guard next.allSatisfy({ $0.session.blockDraft?.holds($0.start + $0.tokens + draftRoom) ?? true }) else { continue }
            guard next.reduce(0, { $0 + $1.tokens }) <= config.maxRows,
                  batch.holdsLogitRows(next.reduce(0) { $0 + $1.sampleRows + $1.drafts }) else { continue }
            // The sessions as they will be then.
            let now = rows.map { ($0.session.position, $0.session.stateFromOverride) }
            for x in c.choices {
                x.row.session.position = x.row.start
                if let o = x.override { x.row.session.stateFromOverride = o }
            }
            defer { for (r, n) in zip(rows, now) { (r.session.position, r.session.stateFromOverride) = n } }
            let nl = layout(next, number: number)
            // See `generateSpeculative` about the pool. Should this fail, the
            // step is encoded when it is due, and reports its error then.
            guard let step = try? autoreleasepool(invoking: {
                try batch.prepareStep(nl.entries, slot: number % 2, mtp: nl.heads, draftVocabulary: config.draftVocabulary,
                                      idsKnown: true)
            }) else { return }
            ahead.append(Ahead(rows: next, slots: nl.slots, confidence: draftConfidence, step: step))
            aheadStats.encoded += 1
            encodeSeconds += 0.1 * (ProcessInfo.processInfo.systemUptime - begun - encodeSeconds)
        }
    }

    private func step(_ es: [StepManifest.Entry]) throws -> [EntryResult] {
        let ss = es.map { sessions[$0.requestID]! }
        for (e, s) in zip(es, ss) where s.blockDraft?.makeRoom(at: s.position, to: s.position + e.tokens.count + draftRoom) == true { ahead = [] }
        let rows = zip(es, ss).map { e, s in
            Row(session: s, id: e.requestID, tokens: e.tokens.count, start: s.position,
                generated: tracks[e.requestID]!.generated, sampled: e.sample != nil, sampling: e.sample?.params,
                logprobs: e.sample?.logprobs, masks: e.sample?.masks ?? [], verify: e.verify, draft: e.draft && headed, headed: headed)
        }
        let slot = steps % 2
        let l = layout(rows, number: steps)
        let entries = l.entries, mtpRow = l.mtpRow, draftIndex = l.draftIndex, logitRow = l.logitRows
        for (k, e) in es.enumerated() {
            let n = e.tokens.count
            ss[k].writeInputs(slot: slot, row: entries[k].row, tokens: e.tokens, startPosition: ss[k].position)
            if let m = mtpRow[k] {
                // The head's next tokens: the entry's own, then `next` where
                // known; the samplers write the rest.
                var known = Array(e.tokens.dropFirst().prefix(n - max(rows[k].sampleRows, 1)))
                if e.sample == nil { known.append(e.next!) }
                let p = (batch.mtp!.ids.contents() + m * 4).bindMemory(to: Int32.self, capacity: max(1, known.count))
                for (j, t) in known.enumerated() { p[j] = Int32(t) }
            }
        }
        learn(rows)
        let ready = ahead.first { $0.rows == rows && $0.slots == l.slots && $0.confidence == draftConfidence }
        ahead = []
        if ready != nil { aheadStats.hits += 1 }
        let running = try ready.map { batch.commit($0.step) }
            ?? batch.startStep(entries, slot: slot, mtp: l.heads, draftVocabulary: config.draftVocabulary)
        steps += 1
        let kinds = es.map { Kind(tokens: $0.verify ? $0.tokens.count : 1,
                                  most: !speculative || config.callerDrafts ? (verifies ? maxVerifyTokens - 1 : 0) : !($0.verify || $0.draft) ? 0 : min(1 + $0.moreDrafts, maxVerifyTokens - 1)) }
        // The draft model's pass goes right behind the step: the GPU finds where its blocks start. A request
        // that ends with this step has guessed for nothing.
        var guessing: Batch.Guessing? = nil, asked: [Int] = []
        defer { guessing?.buffer.waitUntilCompleted() }     // whatever happens: it uses the sessions
        if blockDrafts, draftsEarly {
            asked = es.indices.filter { (es[$0].draft || es[$0].verify) && es[$0].sample != nil }
            do { guessing = try batch.startGuesses(asked.map { .step(entries[$0], verify: es[$0].verify) }, slot: slot, vocabulary: draftVocabulary) }
            catch { try? batch.finish(running); throw error }
        }
        encodeAhead(rows, kinds, l, number: steps, running: running.buffers.last)
        do { try batch.finish(running) } catch { ahead = []; throw error }

        // Prompt tokens for the keys of saved states, and the marks.
        for (k, e) in es.enumerated() where e.sample == nil {
            tracks[e.requestID]!.tokens += e.tokens
            tracks[e.requestID]!.next = e.next
            if e.mark { tracks[e.requestID]!.marks.append((ss[k].position, ss[k].captureRecurrent())) }
        }

        var results: [EntryResult] = []
        var again: [(result: Int, head: Batch.MTPEntry, draft: Int)] = []
        var redo: [(entry: Batch.Entry, keep: Int)] = []
        for (k, e) in es.enumerated() {
            var r = EntryResult(requestID: e.requestID)
            guard let sm = e.sample else { results.append(r); continue }
            let s = ss[k], be = entries[k]
            var track = tracks[e.requestID]!
            func generated(_ j: Int) -> Int {
                Int(s.generated.contents().load(fromByteOffset: (track.generated + j) * 4, as: Int32.self))
            }
            func keep(_ j: Int) {
                r.tokens.append(generated(j))
                if let top = sm.logprobs { r.logprobs.append(batch.logprobs(row: be.logitRow + j, top: top)) }
            }
            func headDraft(_ d: Int) {
                r.draft = batch.draft(d)
                if draftConfidence { r.confidence = batch.confidence(d) }
                if recordDraftLogits { r.draftLogits = batch.logitsHash(row: logitRow + d, count: draftVocabulary) }
            }
            keep(0)
            if e.verify {
                let n = e.tokens.count
                var kept = 0
                while kept < n - 1, r.tokens[kept] == e.tokens[kept + 1] { kept += 1; keep(kept) }
                r.accepted = kept
                if kept < n - 1 {
                    s.rollBack(from: be.from, to: be.to, mid: kept == 0 || be.redo ? be.mid : be.mid2, tokens: n, keep: kept + 1,
                               redo: be.redo)
                    if be.redo { redo.append((be, kept + 1)) }
                }
                if headed { headDraft(draftIndex[k]! + kept) }
            } else if e.draft, headed {
                headDraft(draftIndex[k]!)
            }
            // The head's row of that draft, run once more on its own output
            // (its position, the next step's first, must be in the caches).
            if headed, e.moreDrafts > 0, maxVerifyTokens >= 3, s.position < config.maxContext, r.confidence ?? 1 >= e.moreDraftsFrom {
                let last = mtpRow[k]! + (e.verify ? r.accepted! : e.tokens.count - 1)
                again.append((results.count, Batch.MTPEntry(session: s, row: last, tokens: 1, start: s.position, headRows: 1,
                                                            draftIndex: again.count, sampling: sm.params), r.draft!))
            }
            lastOutcome[e.requestID] = (kinds[k], e.verify ? e.tokens.count - r.tokens.count : 0)
            track.generated += r.tokens.count
            track.tokens += e.verify ? e.tokens.prefix(r.tokens.count) : e.tokens[...]
            track.next = r.tokens.last
            tracks[e.requestID] = track
            results.append(r)
        }
        // The draft model does not need them: its pass goes first, they run while the CPU reads its guesses.
        if !blockDrafts { try batch.redo(redo) }
        try draftOn(again, es, &results)
        if blockDrafts {
            let dropped = zip(es, results).map { $0.verify ? $0.tokens.count - $1.tokens.count : 0 }
            let wanting = es.indices.filter { (es[$0].draft || es[$0].verify) && !results[$0].tokens.isEmpty && ss[$0].position < config.maxContext }
            if guessing == nil {
                asked = wanting
                guessing = try batch.startGuesses(wanting.map { .after(ss[$0], anchor: results[$0].tokens.last!) }, slot: slot, vocabulary: draftVocabulary)
            }
            let begun = ProcessInfo.processInfo.systemUptime
            try batch.redo(redo)
            guard let g = guessing else { return results }
            passEnd = begun + passSeconds
            encodeAhead(rows, kinds, l, number: steps, running: g.buffer, dropped: dropped)
            let found = try batch.guesses(g, asked.map { k in
                !wanting.contains(k) ? nil : .init(session: ss[k], anchor: results[k].tokens.last!, sampling: es[k].sample?.params, limit: 1 + es[k].moreDrafts)
            })
            passSeconds += 0.1 * (g.buffer.gpuEndTime - begun - passSeconds)
            note(asked, found, &results)
        }
        return results
    }

    /// Positions the draft model needs after a step's.
    private var draftRoom: Int { model.blockDraft?.spec.blockSize ?? 0 }

    /// The draft model's guesses, into the results of their entries.
    private func note(_ entries: [Int], _ found: [[BlockDraft.Guess]], _ results: inout [EntryResult]) {
        for (k, g) in zip(entries, found) {
            guard let first = g.first else { continue }
            results[k].draft = first.token
            results[k].moreDrafts = g.dropFirst().map(\.token)
            if recordDraftLogits {
                (results[k].draftLogits, results[k].moreDraftLogits) = (first.confidence.hashValue, g.dropFirst().map(\.confidence.hashValue))
            }
            guard draftConfidence else { continue }
            results[k].confidence = first.confidence
            results[k].moreConfidence = g.dropFirst().map(\.confidence)
        }
    }

    /// Drafts after the first (`Entry.moreDrafts`): the head runs on its own
    /// output, one draft further each time, for the entries that go on.
    private func draftOn(_ again: [(result: Int, head: Batch.MTPEntry, draft: Int)], _ es: [StepManifest.Entry],
                         _ results: inout [EntryResult]) throws {
        var live = again.map { (result: $0.result, head: $0.head, draft: $0.draft, sure: results[$0.result].confidence ?? 1) }
        while !live.isEmpty {
            try batch.draftAgain(live.map(\.head), drafts: live.map(\.draft), vocabulary: config.draftVocabulary)
            var next: [(result: Int, head: Batch.MTPEntry, draft: Int, sure: Double)] = []
            for (i, a) in live.enumerated() {
                let e = es[a.result], d = batch.draft(i), sure = draftConfidence ? batch.confidence(i) : 1
                results[a.result].moreDrafts.append(d)
                if draftConfidence { results[a.result].moreConfidence.append(sure) }
                if recordDraftLogits { results[a.result].moreDraftLogits.append(batch.logitsHash(row: i, count: draftVocabulary)) }
                let all = a.sure * sure, at = a.head.start + 1
                guard results[a.result].moreDrafts.count < e.moreDrafts, at < min(config.maxContext, a.head.session.capacity),
                      e.moreDraftsFrom == 0 || all >= goOnFrom else { continue }
                next.append((a.result, Batch.MTPEntry(session: a.head.session, row: i, tokens: 1, start: at, headRows: 1,
                                                      draftIndex: next.count, sampling: a.head.sampling), d, all))
            }
            live = next
        }
    }
}
