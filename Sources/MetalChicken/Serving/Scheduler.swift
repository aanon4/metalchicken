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
///   With the prefix cache a prompt may continue a saved conversation
///   instead: its chunks then count from there, and its reply may round
///   differently from one that read everything again (`PrefixCache`). With
///   `GenerationRequest.replyStart` a chunk also ends there, to save the
///   state. Neither depends on what else runs.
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
///   cache, so fewer fit. The head may draft further tokens, on its own
///   output (`Config.headDrafts`). Drafts are checked where the head's probability of them
///   (`DraftConfidence`) and the time of a longer step, as measured, make
///   the requests faster on balance (`DraftPlanner`); the others are only
///   scored. With three or more decoding, while at most
///   `favouredMaxDecoding` have a better priority than the rest, only those draft, however many are
///   decoding: they run faster, the others about as much slower, and the
///   total falls (Qwen4, M5 Max, 1 of 8: +51%, -27%, -17%).
///
/// - Models without a head check drafts copied from the request's own
///   tokens (`Config.copiedDrafts`, `CopiedDrafts`), chosen the same way, by
///   how long the match is (`CopyConfidence`): up to 7
///   (`StepRunner.maxVerifyTokens`), none where a match is short. With a head,
///   requests take whichever drafts promise more (`offer`).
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
        /// What front ends take when none is given (`ModelService`: at most
        /// the model's own). Sessions grow, so short chats do not pay for it.
        public static let defaultContext = 32768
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
        /// Drafts copied from the request's own tokens, for models without
        /// a head, where step times are known (`decodeStepCosts`): only they
        /// tell which are worth checking.
        public var copiedDrafts = true
        /// Speculate while at most this many requests are decoding; nil:
        /// the device's `performance.speculativeMaxDecoding`.
        public var speculativeMaxDecoding: Int?
        /// The head's drafts per request and step, at most; nil: the
        /// device's `performance.headDrafts`.
        public var headDrafts: Int?
        /// More than one while at most this many requests are decoding, and
        /// for favoured ones (0: never); nil: the device's
        /// `performance.secondDraftMaxDecoding`.
        public var secondDraftMaxDecoding: Int?
        /// Likewise more than two; nil: `performance.thirdDraftMaxDecoding`.
        public var thirdDraftMaxDecoding: Int?
        /// Only the requests with the best priority
        /// draft while at most this many have it and others are decoding
        /// (0: nobody is favoured); nil: the device's `performance.favouredMaxDecoding`.
        public var favouredMaxDecoding: Int?
        /// Step times by rows, to choose the drafts worth checking (empty:
        /// all are); nil: measured (`prepare`) where the device's
        /// `performance.measuresStepTimes` says so, or the model has a draft model.
        public var decodeStepCosts: [Double]?
        /// Where measured step times are remembered for the next load (nil:
        /// measured every time).
        public var stepTimesDirectory: URL?
        /// The Mac's memory, asked before each session is made.
        public var memory = SystemMemory.current
        /// See `StepRunner.Config.growBy`.
        public var growBy = 4096
        var sessionBytes: Int?, positionBytes: Int?      // tests
        /// The head drafts from the first this many token ids (nil or 0: all).
        public var draftVocabulary: Int?

        /// Prefix caching (nil: off): a request whose prompt starts with a
        /// saved prefix runs only the rest. A conversation is saved when it
        /// ends, to be continued where its last reply starts or ends, or at
        /// a new prompt's last chunk boundary (see `PrefixCache`).
        public var prefixCache: PrefixCache.Config?
        /// Pausing requests for others (nil: off; see the type).
        public var preemption: Preemption?

        public struct Preemption: Sendable {
            /// Equal-priority turns (seconds, longer for long conversations;
            /// nil: only better priorities pause).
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
                    preemption: Preemption? = nil, secondDraftMaxDecoding: Int? = nil, decodeStepCosts: [Double]? = nil,
                    favouredMaxDecoding: Int? = nil, headDrafts: Int? = nil, thirdDraftMaxDecoding: Int? = nil) {
            self.thirdDraftMaxDecoding = thirdDraftMaxDecoding
            self.headDrafts = headDrafts
            self.favouredMaxDecoding = favouredMaxDecoding
            self.secondDraftMaxDecoding = secondDraftMaxDecoding
            self.decodeStepCosts = decodeStepCosts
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
    /// Whether requests check drafts copied from their own tokens.
    public let copiesDrafts: Bool
    private(set) var copyConfidence = CopyConfidence()
    /// Copied drafts checked where the head had its own, and those right.
    private(set) var copiedStats = SpeculativeStats()
    private let speculateUpTo: Int
    private let secondDraftsUpTo: Int
    private let thirdDraftsUpTo: Int
    private let headDrafts: Int
    /// The drafts are a draft model's (`Model.blockDraft`).
    private let draftsBlocks: Bool
    /// Copied drafts of a request to check in a step, at most.
    private let mostCopied: Int
    /// Step times by rows (nil: check every draft).
    private var stepCosts: StepCosts?
    private var measuresStepTimes: Bool
    /// The step times in use, ms (empty: none).
    var stepTimes: [Double] { stepCosts?.values ?? [] }
    /// The file they are kept in for the next load, and whether they came from it.
    private var remembered: RememberedStepTimes?
    private(set) var stepTimesRemembered = false
    /// Drafts are judged by the head's probabilities (with step times).
    private let byConfidence: Bool
    private(set) var confidence = DraftConfidence()
    /// Tests: the head's probabilities of its first drafts, as `draftLog`.
    private(set) var confidenceLog: [Int: [Int: Double]] = [:]
    private let favouredUpTo: Int, favouredFrom: Int
    /// Tests: each verify step's request, drafts checked and drafts kept.
    private(set) var verifyLog: [(request: Int, drafts: Int, kept: Int)] = []
    /// Tests: replaces the head's drafts (given the request id and its
    /// tokens so far, the guess for the next one; the head still runs; asked
    /// again with that guess added where there are more), and copied ones.
    var draftOverride: ((Int, [Int]) -> Int)? = nil
    /// Tests: `draftOverride` gives copied drafts beside a head's too, and they are taken.
    var copyOverride = false
    /// Tests: each request's drafts from the head (before `draftOverride`),
    /// by the index of the token drafted (as `Session.lastSpeculativeDrafts`).
    private(set) var draftLog: [Int: [Int: DraftRecord]] = [:]
    /// Tests: likewise the drafts after them, by the index of the first
    /// draft's token, and the head's probabilities.
    private(set) var moreDraftsLog: [Int: [Int: [DraftRecord]]] = [:], moreConfidenceLog: [Int: [Int: [Double]]] = [:]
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
    private var saves: [StepManifest.Save] = []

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
        /// `GenerationRequest.replyStart`.
        let replyStart: Int?
        /// Prompt tokens restored from the prefix cache.
        var base = 0
        /// The prompt's chunks also end here (the reply's start, if saved).
        var split: Int? = nil
        /// Where the prompt chunk that starts at `from` ends: whole chunks
        /// from `base`, and from `split` on from there.
        func chunkEnd(_ from: Int, _ size: Int) -> Int {
            let start = split.map { from >= $0 ? $0 : base } ?? base
            let end = min(start + ((from - start) / size + 1) * size, prompt.count)
            return split.map { from < $0 ? min(end, $0) : end } ?? end
        }
        var out: [Int] = []
        /// The head's drafts of the tokens after out.last (speculative
        /// only): none, one or two.
        var guesses: [Int] = []
        /// The head's probabilities of them (`byConfidence`).
        var sure: [Double] = []
        var pending = PendingDrafts()
        /// Copied drafts of the tokens after out.last (`copiesDrafts`).
        var copied: [Int] = []
        /// Finds them (from the prompt's end on).
        var copy: CopiedDrafts? = nil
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
    /// How long an equal request runs before it gives way: `slice`, longer
    /// for a long conversation (half a GB or more): saving and reading its
    /// state back at 3 GB/s is at most 1/20 of its turn.
    static func turn(slice: Double, stateBytes: Int) -> Double { max(slice, 20 * 2 * Double(stateBytes) / 3e9) }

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
        let timed = config.decodeStepCosts != nil || model.context.tuning.performance.measuresStepTimes || config.speculative && model.blockDraft != nil
        var rc = StepRunner.Config(maxContext: config.maxContext, maxRows: rows, maxSessions: config.maxSessions,
                                   speculative: config.speculative, draftVocabulary: config.draftVocabulary,
                                   prefixCache: config.prefixCache, chunkTokens: chunkTokens,
                                   pauseStore: config.preemption?.store)
        // Beside a head's drafts only where step times choose between them.
        rc.callerDrafts = config.speculative && config.copiedDrafts && timed && (model.mtp == nil && model.blockDraft == nil || config.decodeStepCosts != [])
            && (config.speculativeMaxDecoding ?? model.context.tuning.performance.speculativeMaxDecoding) > 0
        // A draft model's guesses come all at once: how many are checked depends on their worth only.
        let block = config.speculative ? model.blockDraft?.spec.guesses : nil
        rc.headDrafts = config.headDrafts ?? block ?? model.context.tuning.performance.headDrafts
        rc.memory = config.memory
        rc.sessionBytes = config.sessionBytes
        rc.positionBytes = config.positionBytes
        rc.growBy = config.growBy
        runner = try StepRunner(model: model, config: rc)
        speculative = runner.speculative
        copiesDrafts = runner.verifies && rc.callerDrafts
        headDrafts = min(rc.headDrafts, runner.maxVerifyTokens - 1)
        draftsBlocks = block != nil
        mostCopied = min(model.context.tuning.performance.mostCopiedDrafts, runner.maxVerifyTokens - 1)
        secondDraftsUpTo = headDrafts < 2 ? 0
            : config.secondDraftMaxDecoding ?? block.map { _ in Int.max } ?? runner.defaultSecondDraftMaxDecoding
        thirdDraftsUpTo = config.thirdDraftMaxDecoding ?? block.map { _ in Int.max } ?? runner.defaultThirdDraftMaxDecoding
        stepCosts = config.decodeStepCosts.flatMap { $0.isEmpty ? nil : StepCosts($0) }
        measuresStepTimes = config.decodeStepCosts == nil && runner.defaultMeasuresStepTimes
        byConfidence = speculative && (stepCosts != nil || measuresStepTimes)
        favouredUpTo = config.favouredMaxDecoding ?? runner.defaultFavouredMaxDecoding
        favouredFrom = runner.favouredMinDecoding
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
                       constraint: (any TokenConstraint)? = nil, priority: Int = 0, replyStart: Int? = nil) throws -> Int {
        precondition(replyStart.map { (0...prompt.count).contains($0) } ?? true, "replyStart is not in the prompt")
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
                               logprobs: logprobs, constraint: constraint, priority: priority,
                               since: now(), replyStart: replyStart))
        return id
    }

    /// Queues a request (see the other `submit`).
    public func submit(_ r: GenerationRequest) throws -> Int {
        try submit(prompt: r.prompt, maxNewTokens: r.maxNewTokens, sampling: r.sampling, stopAtEOS: r.stopAtEOS,
                   stopTokens: r.stopTokens, logprobs: r.logprobs, constraint: r.constraint, priority: r.priority,
                   replyStart: r.replyStart)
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

    /// Makes the first session: throws if the Mac has too little memory for
    /// it. Otherwise the first request does.
    public func makeFirstSession() throws { try runner.makeFirstSession() }

    /// Measures the model's step times on this machine, if drafts depend on
    /// them (~2 s for Qwen4 on M5 Max). The first `step` does it otherwise.
    public func prepare() throws {
        guard measuresStepTimes, active.isEmpty else { return }
        measuresStepTimes = false
        guard runner.verifies, speculateUpTo > 0 else { return }
        let most = runner.measurableRows(upTo: min(max(24, runner.maxVerifyTokens), max(2 * speculateUpTo, runner.maxVerifyTokens),
                                                   min(sessionLimit, 24) * runner.maxVerifyTokens, stepTokens - chunkTokens))
        remembered = try config.stepTimesDirectory.map { RememberedStepTimes(directory: $0, key: try runner.stepTimesKey(rows: most)) }
        if let t = remembered?.load(count: most) {
            stepCosts = StepCosts(t)
            stepTimesRemembered = true
            return
        }
        let t = try runner.measureStepTimes(upTo: most)
        if !t.isEmpty {
            stepCosts = StepCosts(t)
            remembered?.save(t)
        }
    }

    /// Admits waiting requests and runs one step. Returns false (and runs
    /// nothing) when there is no work. A thrown error leaves the running
    /// requests as they were before the step.
    @discardableResult
    public func step() throws -> Bool {
        // The stepping thread has no pool of its own: Metal's and Foundation's
        // autoreleased objects (and the buffers they hold) would stay for good.
        try autoreleasepool { try runStep() }
    }

    private func runStep() throws -> Bool {
        try prepare()
        let cancelling = takeCancellations()
        for i in active.indices.reversed() where cancelling.contains(active[i].id) {
            finish(i, .cancelled)
        }
        try admit()
        let stalled = try growSessions()
        guard !active.isEmpty else { return !stalled.isEmpty }

        // Decode rows first (every decoding request; verify rows of 2 or 3
        // where it speculates), then prompt chunks in arrival order while they fit;
        // each chunk ends where `Request.chunkEnd` says.
        let decoding = active.indices.filter { active[$0].fed == active[$0].prompt.count && !stalled.contains(active[$0].id) }
        // A draft is verified only if keeping it cannot end the request
        // (the runner keeps a matching draft unconditionally): not a stop
        // token, two or more tokens to go (one more for each further draft), and its
        // constraint still allows something after it (constrained requests
        // take one draft).
        func verifiable(_ r: Request, _ drafts: [Int]) -> [Int] {
            let g = Array(drafts.prefix(max(0, r.maxNewTokens - r.out.count - 1)).prefix { !r.stops.contains($0) })
            guard let c = r.constraint else { return g }
            return Array(g.prefix(1).filter { c.allows($0) })
        }
        let most = mostDrafts(decoding.count, favoured: favours(decoding))
        var offers: [Int: Offer] = [:]
        for i in decoding {
            let r = active[i]
            offers[i] = offer(r, head: verifiable(r, Array(r.guesses.prefix(most))), copied: verifiable(r, r.copied))
        }
        let checks = draftPlan(decoding) { offers[$0]!.chances }
        // Masks of decoding constrained requests (and after their drafts):
        // requests concurrently, one request's in turn.
        var decodeMasks = computeMasks(decoding.filter { active[$0].constraint != nil }) { i, r, c in
            [c.mask()] + offers[i]!.drafts.prefix(checks[i] ?? 0).map { c.mask(after: $0) }
        }
        var take = [Int](repeating: 0, count: active.count)
        var rows = 0
        for i in decoding {
            var drafts = checks[i] ?? 0
            if drafts > 0, let m = decodeMasks[i], m.count == 2, !(m[1]?.contains { $0 != 0 } ?? false) {
                drafts = 0                         // nothing allowed after the draft
                decodeMasks[i] = [m[0]]
            }
            take[i] = 1 + drafts
            rows += take[i]
        }
        // Better priorities first, then arrival.
        let prompting = active.indices.filter { active[$0].fed < active[$0].prompt.count }
            .sorted { (active[$0].priority, $0) < (active[$1].priority, $1) }
        for i in prompting {
            let r = active[i]
            let n = r.chunkEnd(r.fed, chunkTokens) - r.fed
            guard rows + n <= stepTokens else { break }
            take[i] = n
            rows += n
        }
        // Long verify entries of models with recurrent state must come first.
        let running = Set(runner.model.midTokens < runner.maxVerifyTokens ? decoding : [])
        let order = active.indices.filter { take[$0] > 0 && running.contains($0) }
            + active.indices.filter { take[$0] > 0 && !running.contains($0) }
        func isLast(_ i: Int) -> Bool { active[i].fed + take[i] >= active[i].prompt.count }
        func isVerify(_ i: Int) -> Bool { take[i] > 1 && active[i].fed == active[i].prompt.count }
        let promptMasks = computeMasks(order.filter { active[$0].constraint != nil && active[$0].fed < active[$0].prompt.count
                                                      && isLast($0) }) { _, _, c in [c.mask()] }
        // Drafts to make for the next step: all it may check, as only making
        // one tells how good it is.
        let wanted = !speculative ? [:] : draftPlan(order.filter(isLast), all: true) { Array(repeating: 1, count: active[$0].constraint == nil ? headDrafts : 1) }

        var entries: [StepManifest.Entry] = []
        for i in order {
            let r = active[i]
            let prompting = r.fed < r.prompt.count
            let tokens = prompting ? Array(r.prompt[r.fed..<(r.fed + take[i])])
                : [r.out.last!] + offers[i]!.drafts.prefix(take[i] - 1)
            let last = isLast(i), verify = isVerify(i)
            let sample = last ? StepManifest.Entry.Sample(params: r.sampling, logprobs: r.logprobs,
                                                         masks: (decodeMasks[i] ?? promptMasks[i]) ?? []) : nil
            // A draft for a verify row next step: 2 or more tokens to go after this one.
            let make = wanted[i] ?? 0
            let draft = !verify && make >= 1 && r.maxNewTokens - r.out.count >= 3
            // Further ones: each needs one more to go after this step (a copy
            // being checked mostly goes on).
            let more = !(verify || draft) || (verify && offers[i]!.copied && !draftsBlocks) ? 0
                : max(0, min(make - 1, r.maxNewTokens - r.out.count - 3))
            let next = prompting && !last ? r.prompt[r.fed + take[i]] : nil
            // What can be continued from: where the reply starts (not known:
            // the last chunk boundary), for this conversation's next turn, and
            // a new prompt's last boundary, for others that start alike.
            let end = r.fed + take[i], boundary = r.base + ((r.split ?? r.prompt.count - 1) - r.base) / chunkTokens * chunkTokens
            let mark = prefixCaching && next != nil && (end == r.split ?? boundary || (r.base == 0 && end == boundary))
            entries.append(StepManifest.Entry(requestID: r.id, tokens: tokens, startPosition: r.position,
                                              logits: last ? .last : .none, sample: sample, verify: verify,
                                              draft: draft, next: next, moreDrafts: more,
                                              moreDraftsFrom: more > 0 && byConfidence && stepCosts != nil && !draftsBlocks
                                                  ? confidence.secondFrom(sampled: r.sampling != nil) : 0,
                                              mark: mark))
        }
        // The prompt chunk that comes after this step.
        if let i = prompting.first(where: { active[$0].fed + take[$0] < active[$0].prompt.count }) {
            let r = active[i], from = r.fed + take[i]
            runner.readAhead(prompt: r.prompt, range: from..<r.chunkEnd(from, chunkTokens))
        }
        runner.recordDraftLogits = recordDrafts
        runner.draftConfidence = byConfidence || recordDrafts
        let start = DispatchTime.now().uptimeNanoseconds
        let results = try runner.run(StepManifest(step: steps, entries: entries))
        if config.decodeStepCosts == nil, order.count == decoding.count {
            stepCosts?.observe(rows: rows, time: Double(DispatchTime.now().uptimeNanoseconds - start) / 1e6)
            if stepCosts?.measuredTooSlow == true { remembered?.forget(); remembered = nil }
        }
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
                if copiesDrafts {
                    if let c = active[i].copy {
                        if let n = c.next { copyConfidence.add(c.length, right: n == tok) }
                        active[i].copy!.add(tok)
                    } else {
                        active[i].copy = CopiedDrafts(r.prompt + [tok])
                    }
                }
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
                speculativeStats.drafted += take[i] - 1
                speculativeStats.accepted += accepted
                if offers[i]!.copied {
                    copiedStats.cycles += 1
                    copiedStats.drafted += take[i] - 1
                    copiedStats.accepted += accepted
                }
                if recordDrafts { verifyLog.append((r.id, take[i] - 1, accepted)) }
            }
            active[i].copied = reason != nil || !copiesDrafts ? [] : active[i].copy!.drafts(mostCopied)
            active[i].guesses = reason != nil ? [] : (res.draft.map { [$0] } ?? []) + res.moreDrafts
            active[i].sure = (res.confidence.map { [$0] } ?? []) + res.moreConfidence
            if recordDrafts {
                if let c = res.confidence { confidenceLog[r.id, default: [:]][active[i].out.count] = c }
                moreConfidenceLog[r.id, default: [:]][active[i].out.count] = res.moreConfidence
            }
            if let t = res.draft, recordDrafts, let h = res.draftLogits {
                draftLog[r.id, default: [:]][active[i].out.count] = DraftRecord(token: t, logits: h)
            }
            if recordDrafts {
                moreDraftsLog[r.id, default: [:]][active[i].out.count] = zip(res.moreDrafts, res.moreDraftLogits).map { DraftRecord(token: $0, logits: $1) }
            }
            if let o = draftOverride {
                func fill(_ g: inout [Int]) { for j in g.indices { g[j] = o(r.id, active[i].out + g[..<j]) } }
                var copied = copiesDrafts && reason == nil && (!speculative || copyOverride)
                    ? Array(repeating: 0, count: mostCopied) : []                   // found or not
                fill(&copied)
                active[i].copied = copied
                var guesses = active[i].guesses
                fill(&guesses)
                active[i].guesses = guesses
            }
            guard speculative else {
                if let reason { ended.append((i, reason)) }
                continue
            }
            active[i].pending.score(active[i].out) {
                confidence.add($0, right: $1, depth: $2, sampled: r.sampling != nil)
            }
            active[i].pending.made(active[i].guesses, confidence: active[i].sure, after: active[i].out.count)
            if let reason { ended.append((i, reason)) }
        }
        for (i, reason) in ended.sorted(by: { $0.0 > $1.0 }) { finish(i, reason) }
        // Without other work no step may follow until the next request: save
        // what ended now, not while that one waits.
        if active.isEmpty && !releases.isEmpty { try release() }
        return true
    }

    /// A request's drafts to check from one source, with the chance of each
    /// being right after right ones before it.
    private struct Offer {
        var drafts: [Int] = [], chances: [Double] = []
        var copied = false
        /// Tokens per step to expect of checking them all.
        var expected: Double { chances.reduce((1.0, 1.0)) { ($0.0 + $0.1 * $1, $0.1 * $1) }.0 }
    }

    /// The head's drafts or copied ones, whichever promise more. Where both
    /// have a first draft they are weighed together: alike, the surer of the
    /// two counts; else a copy is right at most as often as the head is wrong.
    private func offer(_ r: Request, head: [Int], copied: [Int]) -> Offer {
        // Without the head's word (all are checked) every chance is 1: first drafts before later ones.
        let h = Offer(drafts: head, chances: head.indices.map { j in
            guard byConfidence, j < r.sure.count else { return 1 }
            return confidence.chance(r.sure[j], depth: j, sampled: r.sampling != nil)
        })
        guard !copied.isEmpty, !speculative || copyOverride || (r.copy?.length ?? 0) >= CopiedDrafts.leastBesideHead else { return h }
        var c = Offer(drafts: copied, chances: copied.indices.map { copyConfidence.chance((r.copy?.length ?? 0) + $0) }, copied: true)
        if copyOverride { return c }
        if let p = h.chances.first {
            c.chances[0] = head[0] == copied[0] ? max(c.chances[0], p) : min(c.chances[0], 1 - p)
        }
        return c.expected > h.expected ? c : h
    }

    /// Whether only the requests of the best priority draft among these.
    private func favours(_ requests: [Int]) -> Bool {
        guard let best = requests.map({ active[$0].priority }).min() else { return false }
        let top = requests.filter { active[$0].priority == best }.count
        return requests.count >= favouredFrom && top < requests.count && top <= favouredUpTo
    }

    /// The head's drafts a request may have checked in a step, with `n` decoding.
    private func mostDrafts(_ n: Int, favoured: Bool) -> Int {
        guard secondDraftsUpTo > 0, favoured || n <= secondDraftsUpTo else { return 1 }
        return favoured || n <= thirdDraftsUpTo ? headDrafts : min(2, headDrafts)
    }

    /// How many drafts each of `requests` (active indices, all decoding)
    /// should have checked in one step, given the `chances` of those it has.
    /// Where priorities differ, at least
    /// `favouredFrom` are decoding and at most `favouredUpTo` have the best
    /// one, only those draft: the others' plain rows make shorter steps,
    /// which speeds the favoured ones up at the others' expense. Otherwise
    /// all may while they are few. The rows leave room for a whole prompt
    /// chunk. `all`: every draft the pool may have, whatever its worth.
    private func draftPlan(_ requests: [Int], all: Bool = false, chances: (Int) -> [Double]) -> [Int: Int] {
        guard runner.verifies, speculateUpTo > 0, !requests.isEmpty else { return [:] }
        let n = requests.count, room = stepTokens - chunkTokens
        let best = requests.map { active[$0].priority }.min()!
        let top = requests.filter { active[$0].priority == best }
        let favoured = favours(requests)
        let pool = favoured ? top : n <= speculateUpTo && (2 * n <= room || stepCosts != nil) ? requests : []
        if all {     // not cut to the step's room: which are checked is decided once they are made
            guard n < room else { return [:] }
            let most = mostDrafts(n, favoured: favoured)
            return Dictionary(uniqueKeysWithValues: pool.map { ($0, min(most, chances($0).count)) })
        }
        var gains: [(request: Int, gain: Double)] = []
        for i in pool {
            for g in DraftPlanner.gains(chances(i)) {
                gains.append((i, g))
            }
        }
        // Largest first; a further draft adds less than the one before, so it comes after it.
        gains = gains.enumerated().sorted { ($1.element.gain, $0.offset) < ($0.element.gain, $1.offset) }.map(\.element)
        gains = Array(gains.prefix(max(0, room - n)))
        let k = DraftPlanner.count(gains.map(\.gain), rows: n, requests: favoured ? top.count : n, costs: stepTimes)
        var plan = Dictionary(uniqueKeysWithValues: pool.map { ($0, 0) })
        for c in gains.prefix(k) { plan[c.request]! += 1 }
        // Longer steps of models with recurrent state only among the first rows.
        let short = runner.model.midTokens
        if short < runner.maxVerifyTokens, n + k > runner.batch.keptRows { plan = plan.mapValues { min($0, short - 1) } }
        return plan
    }

    /// Masks for requests `idx` (by active index): requests concurrently
    /// (constraints are independent), one request's masks in turn (a
    /// constraint is never used concurrently with itself).
    private func computeMasks(_ idx: [Int], _ f: (Int, Request, any TokenConstraint) -> [[UInt32]?]) -> [Int: [[UInt32]?]] {
        var out = [[[UInt32]?]](repeating: [], count: idx.count)
        let rs = active
        withoutActuallyEscaping(f) { f in
            out.withUnsafeMutableBufferPointer { o in
                // Each k writes its own element and uses its own request's constraint.
                nonisolated(unsafe) let o = o, f = f, rs = rs
                DispatchQueue.concurrentPerform(iterations: idx.count) { k in o[k] = f(idx[k], rs[idx[k]], rs[idx[k]].constraint!) }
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
        // A reply cut short (stopped, or at a stop string) is not what the
        // next prompt says: then only up to its start.
        if prefixCaching && reason != .outOfMemory { saves.append(.init(requestID: r.id, whole: reason != .cancelled)) }
        lock.lock(); running = active.count; lock.unlock()
        onEvent(.finished(request: r.id, reason: reason))
    }

    /// Moves waiting requests to sessions, oldest first (started by the
    /// next manifest).
    private func admit() throws {
        if !releases.isEmpty {
            // Free finished requests' sessions first, so new ones can take them.
            try release()
        }
        try startWaiting()
        // Requests still waiting: pause running ones for them (see the type).
        guard config.preemption != nil else { return }
        let victims = chooseVictims()
        guard !victims.isEmpty else { return }
        try pause(victims)
        try startWaiting()
    }

    private func release() throws {
        _ = try runner.run(StepManifest(step: steps, entries: [], releases: releases, saves: saves))
        releases = []
        saves = []
    }

    /// Pauses running requests (active indices): they wait again.
    private func pause(_ victims: [Int]) throws {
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
            let next = waiting[w]
            lock.unlock()
            guard try reserve(for: next, alone: active.isEmpty) else {
                guard active.isEmpty else { break }
                // Nothing is left to end or pause: it cannot run here.
                lock.lock()
                let r = waiting.remove(at: w)
                lock.unlock()
                if r.paused { releases.append(r.id) }
                onEvent(.finished(request: r.id, reason: .outOfMemory))
                continue
            }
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
        // Restored requests continue their prompt from the saved position.
        for i in active.indices where fresh.contains(active[i].id) {
            let base = runner.position(of: active[i].id) ?? 0
            active[i].fed = base
            active[i].base = base
            if let pc = runner.prefixCache, let s = active[i].replyStart, s > base, s < active[i].prompt.count, s >= pc.config.minTokens {
                active[i].split = s
            }
        }
    }

    /// Reserves a session for a waiting request: its tokens so far and room
    /// to go on; `alone`: if need be only the next step's.
    private func reserve(for r: Request, alone: Bool) throws -> Bool {
        let so = max(r.prompt.count, r.position) + runner.maxVerifyTokens + 1
        return try runner.reserve(positions: so + min(r.maxNewTokens - r.out.count, config.growBy))
            || (alone && runner.reserve(positions: so))
    }

    /// Makes room for the next step of every decoding request, best first:
    /// where memory is short, by pausing worse ones. Returns the requests
    /// that must wait for others to end; if nothing else can run, the worst
    /// of them ends (.outOfMemory) and frees its memory.
    private func growSessions() throws -> Set<Int> {
        var stalled = Set<Int>(), ended = false
        while true {
            stalled = []
            let ids = active.filter { $0.fed == $0.prompt.count }.sorted { ($0.priority, $0.id) < ($1.priority, $1.id) }.map(\.id)
            for id in ids {
                guard let r = active.first(where: { $0.id == id }) else { continue }    // paused below
                let need = r.position + runner.maxVerifyTokens + 1
                while try !runner.grow(id, to: need) {
                    guard config.preemption != nil,
                          let v = active.indices.filter({ (active[$0].priority, active[$0].id) > (r.priority, id) && runner.canPause(active[$0].id) })
                              .max(by: { (active[$0].priority, active[$0].id) < (active[$1].priority, active[$1].id) })
                    else { stalled.insert(id); break }
                    try pause([v])
                }
            }
            guard !stalled.isEmpty, active.allSatisfy({ stalled.contains($0.id) }) else { break }
            let worst = active.indices.max { (active[$0].priority, active[$0].id) < (active[$1].priority, active[$1].id) }!
            finish(worst, .outOfMemory)
            try release()
            ended = true
        }
        // Nothing left running, but others may be waiting: step again.
        return active.isEmpty && ended ? [-1] : stalled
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
            let done = free.filter { i in
                active[i].priority == w.priority
                    && t - active[i].since >= Self.turn(slice: slice, stateBytes: runner.stateBytes(active[i].id))
            }
            if let v = done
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
