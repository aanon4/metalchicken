import Foundation
import Metal

/// Serves generation requests (greedy or sampled) as they arrive, in shared batched
/// steps: each step it admits waiting requests while sessions are free,
/// then runs one token of every decoding request and as many prompt chunks
/// as fit in the step's rows.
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
/// `submit` and `cancel` may be called from any thread; `step` (or
/// `runUntilIdle`) from one thread at a time, which also delivers events.
public final class Scheduler: @unchecked Sendable {
    public struct Config: Sendable {
        /// Longest sequence of a request: prompt plus generated tokens fed back.
        public var maxContext: Int
        /// Prompt chunk boundaries (tokens).
        public var chunkTokens: Int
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

        public init(maxContext: Int, chunkTokens: Int = 512, stepTokens: Int? = nil, maxSessions: Int? = nil,
                    speculative: Bool = true, speculativeMaxDecoding: Int? = nil,
                    draftVocabulary: Int? = Session.defaultDraftVocabulary) {
            self.maxContext = maxContext
            self.chunkTokens = chunkTokens
            self.stepTokens = stepTokens
            self.maxSessions = maxSessions
            self.speculative = speculative
            self.speculativeMaxDecoding = speculativeMaxDecoding
            self.draftVocabulary = draftVocabulary
        }
    }

    public enum FinishReason: Sendable, Hashable {
        /// Generated a stop token (the last token delivered).
        case stop
        /// Generated maxNewTokens tokens.
        case length
        case cancelled
    }

    public enum Event: Sendable, Equatable {
        /// A generated token, with its log-probabilities if the request asked.
        case token(request: Int, token: Int, logprobs: TokenLogprobs? = nil)
        case finished(request: Int, reason: FinishReason)
    }

    /// One step's work, for diagnostics and tests: (request, tokens) in row order.
    public private(set) var lastStep: [(request: Int, tokens: Int)] = []
    /// Verify steps and drafts accepted, over all requests so far.
    public private(set) var speculativeStats = Session.SpeculativeStats()
    /// Whether requests decode speculatively (model with an MTP head and
    /// `Config.speculative`).
    public let speculative: Bool
    private let speculateUpTo: Int
    private let draftVocabulary: Int
    /// Tests: replaces the head's drafts (given the request id and its
    /// tokens so far, the guess for the next one; the head still runs).
    var draftOverride: ((Int, [Int]) -> Int)? = nil
    /// Tests: each request's drafts from the head (before `draftOverride`),
    /// by the index of the token drafted (as `Session.lastSpeculativeDrafts`).
    private(set) var draftLog: [Int: [Int: DraftRecord]] = [:]
    var recordDrafts = false

    public let model: Model
    public let config: Config
    public let stepTokens: Int
    /// Requests running at once, at most (sessions also stop at the GPU's
    /// working set when `maxSessions` is nil).
    public let sessionLimit: Int

    private let batch: Batch
    private let onEvent: (Event) -> Void
    private var pool: [Session] = []           // free sessions
    private var sessionCount = 0
    private var perSessionBytes: Int? = nil    // measured on the first session

    private struct Request {
        let id: Int
        let prompt: [Int]
        let maxNewTokens: Int
        let stops: Set<Int>
        let sampling: SamplingParams?
        let logprobs: Int?
        /// Constrained decoding: only tokens the grammar allows (its state
        /// advances with each token emitted).
        let grammar: GrammarMatcher?
        var session: Session? = nil
        var fed = 0                    // prompt tokens run
        var out: [Int] = []
        /// The head's draft of the token after out.last (speculative only).
        var guess: Int? = nil
        var verifies = 0
    }
    private let lock = NSLock()
    private var nextID = 0
    private var waiting: [Request] = []        // guarded by lock
    private var cancelled = Set<Int>()         // guarded by lock
    private var running = 0                    // guarded by lock: active.count
    private var active: [Request] = []         // stepping thread only
    private var steps = 0

    /// The model's tokens as bytes, for requests with a grammar (set once,
    /// before the first such request; its size must be the vocabulary's).
    public var tokenVocabulary: TokenVocabulary? {
        didSet { precondition(tokenVocabulary.map { $0.size == model.arch.vocabSize } ?? true, "vocabulary size") }
    }

    public init(model: Model, config: Config, onEvent: @escaping (Event) -> Void) throws {
        precondition(config.chunkTokens >= 1, "chunkTokens must be at least 1")
        precondition(config.maxContext >= 1, "maxContext must be at least 1")
        let rows = config.stepTokens ?? config.chunkTokens + 32
        precondition(rows > config.chunkTokens, "stepTokens must exceed chunkTokens")
        precondition((config.maxSessions ?? 1) >= 1, "maxSessions must be at least 1")
        self.model = model
        self.config = config
        self.onEvent = onEvent
        stepTokens = rows
        sessionLimit = min(config.maxSessions ?? Int.max, rows - config.chunkTokens)
        speculative = config.speculative && model.mtp != nil
        speculateUpTo = config.speculativeMaxDecoding ?? model.context.tuning.performance.speculativeMaxDecoding
        let v = model.arch.vocabSize
        draftVocabulary = min(config.draftVocabulary.flatMap { $0 > 0 ? $0 : nil } ?? v, v)
        batch = try model.makeBatch(maxRows: rows, maxContext: config.maxContext, maxWindow: 1)
    }

    /// Queues a request; returns its id. Throws if it cannot fit in a
    /// session (prompt + maxNewTokens - 1 > maxContext). `sampling` nil:
    /// greedy. `logprobs`: report each token's log-probability under the
    /// raw model distribution and this many alternatives
    /// (0...TokenLogprobs.maxTop; nil: none). `grammar`: only output the
    /// grammar allows (needs `tokenVocabulary`); stop tokens only once it
    /// is complete, and the request ends (.stop) when nothing more is
    /// allowed. Its tokens are those of the unconstrained request where
    /// the model's own choice was allowed at every step.
    public func submit(prompt: [Int], maxNewTokens: Int, sampling: SamplingParams? = nil, stopAtEOS: Bool = true,
                       stopTokens: Set<Int> = [], logprobs: Int? = nil, grammar: Grammar? = nil) throws -> Int {
        precondition(!prompt.isEmpty, "empty prompt")
        precondition((0...TokenLogprobs.maxTop).contains(logprobs ?? 0), "logprobs out of range")
        precondition(maxNewTokens >= 1, "maxNewTokens must be at least 1")
        let need = prompt.count + maxNewTokens - 1
        guard need <= config.maxContext else { throw EngineError.contextFull(need, config.maxContext) }
        let stops = stopTokens.union(stopAtEOS ? Set(model.arch.eosTokenIDs) : [])
        let matcher = grammar.map { g -> GrammarMatcher in
            guard let v = tokenVocabulary else { preconditionFailure("a grammar needs tokenVocabulary") }
            return GrammarMatcher(grammar: g, vocabulary: v, stopTokens: stops)
        }
        lock.lock(); defer { lock.unlock() }
        let id = nextID
        nextID += 1
        waiting.append(Request(id: id, prompt: prompt, maxNewTokens: maxNewTokens, stops: stops, sampling: sampling,
                               logprobs: logprobs, grammar: matcher))
        return id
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
        let decoding = active.filter { $0.fed == $0.prompt.count }.count
        let speculating = speculative && decoding <= speculateUpTo
            && 2 * decoding <= stepTokens - config.chunkTokens
        var take = [Int](repeating: 0, count: active.count)
        var rows = 0
        for (i, r) in active.enumerated() where r.fed == r.prompt.count {
            // A guess the grammar refuses cannot be the model's token: not verified.
            let allowed = r.guess.map { g in r.grammar.map { $0.next($0.state, g) != nil } ?? true } ?? false
            take[i] = speculating && allowed && r.maxNewTokens - r.out.count >= 2 ? 2 : 1
            rows += take[i]
        }
        for (i, r) in active.enumerated() where r.fed < r.prompt.count {
            let n = min(config.chunkTokens - r.fed % config.chunkTokens, r.prompt.count - r.fed)
            guard rows + n <= stepTokens else { break }
            take[i] = n
            rows += n
        }

        // The MTP head's rows (speculative sessions: every entry): drafting
        // entries first (verify rows, decode rows while speculating, a
        // prompt's last chunk), then the rest, which only fill its cache.
        let order = active.indices.filter { take[$0] > 0 }
        func isLast(_ i: Int) -> Bool { active[i].fed + take[i] >= active[i].prompt.count }
        func isVerify(_ i: Int) -> Bool { take[i] == 2 && active[i].fed == active[i].prompt.count }
        func drafts(_ i: Int) -> Int {
            guard speculative else { return 0 }
            if isVerify(i) { return 2 }
            // A draft for a verify row next step: 2 or more tokens to go after this one.
            return speculating && isLast(i) && active[i].maxNewTokens - active[i].out.count >= 3 ? 1 : 0
        }
        let mtpOrder = speculative ? order.filter { drafts($0) > 0 } + order.filter { drafts($0) == 0 } : []
        var mtpRow: [Int: Int] = [:], draftIndex: [Int: Int] = [:]
        var mtpRows = 0, draftCount = 0
        for i in mtpOrder {
            mtpRow[i] = mtpRows
            mtpRows += take[i]
            if drafts(i) > 0 { draftIndex[i] = draftCount; draftCount += drafts(i) }
        }

        // Masks of the sampled rows of requests with a grammar (computed
        // concurrently: matchers are independent).
        var maskJobs: [(i: Int, row: Int, state: [Int32])] = []
        for i in order where active[i].grammar != nil && isLast(i) {
            let m = active[i].grammar!
            maskJobs.append((i, 0, m.state))
            if isVerify(i) { maskJobs.append((i, 1, m.next(m.state, active[i].guess!)!)) }
        }
        var masks = [[UInt32]](repeating: [], count: maskJobs.count)
        masks.withUnsafeMutableBufferPointer { out in
            let jobs = maskJobs, rs = active
            DispatchQueue.concurrentPerform(iterations: jobs.count) { k in
                out[k] = rs[jobs[k].i].grammar!.mask(jobs[k].state)
            }
        }
        var rowMasks: [Int: [[UInt32]?]] = [:]
        for (k, j) in maskJobs.enumerated() { rowMasks[j.i, default: []].append(masks[k]) }

        let slot = steps % 2, nextSlot = (steps + 1) % 2
        var entries: [Batch.Entry] = []
        var heads: [Int: Batch.MTPEntry] = [:]
        var sampled: [(i: Int, entry: Batch.Entry)] = []
        var plan: [(request: Int, tokens: Int)] = []
        var row = 0, logitRow = 0
        var fed = active.map(\.fed)
        for i in order {
            let r = active[i], s = r.session!
            let prompting = r.fed < r.prompt.count
            let tokens = prompting ? Array(r.prompt[r.fed..<(r.fed + take[i])])
                : take[i] == 2 ? [r.out.last!, r.guess!] : [r.out.last!]
            let last = isLast(i), verify = isVerify(i)
            let sampleRows = verify ? 2 : 1
            s.writeInputs(slot: slot, row: row, tokens: tokens, startPosition: s.position)
            var target: Session.SampleTarget? = nil
            if last {
                target = Session.SampleTarget(nextSlot: nextSlot, outIndex: r.out.count, nextRow: row,
                                              sampling: r.sampling, rows: sampleRows, logprobs: r.logprobs,
                                              masks: rowMasks[i] ?? [])
            }
            if let m = mtpRow[i] {
                // Next tokens: the prompt's where known, else the samples.
                let known = prompting ? Array(r.prompt[(r.fed + 1)..<min(r.fed + take[i] + 1, r.prompt.count)]) : []
                let p = (batch.mtp!.ids.contents() + m * 4).bindMemory(to: Int32.self, capacity: known.count)
                for (j, t) in known.enumerated() { p[j] = Int32(t) }
                target?.nextIDs = batch.mtpInput(row: m + take[i] - sampleRows)
                heads[i] = Batch.MTPEntry(session: s, row: row, tokens: take[i], start: s.position,
                                          headRows: drafts(i), draftIndex: draftIndex[i] ?? 0, sampling: r.sampling)
            }
            let mid = verify ? s.hybrid!.midSlots[r.verifies % 2] : nil
            let e = s.stepEntry(row: row, tokens: tokens.count, headRows: last ? sampleRows : 0, logitRow: logitRow,
                                sample: target, mid: mid)
            logitRow += e.headRows
            entries.append(e)
            if last { sampled.append((i, e)) }
            if prompting { fed[i] += take[i] }
            plan.append((r.id, tokens.count))
            row += tokens.count
        }
        try batch.finish(try batch.encodeStep(entries, slot: slot, mtp: mtpOrder.map { heads[$0]! },
                                              draftVocabulary: config.draftVocabulary))
        steps += 1
        lastStep = plan
        for i in active.indices { active[i].fed = fed[i] }
        var ended: [(Int, FinishReason)] = []
        for (i, e) in sampled {
            let r = active[i], s = r.session!
            func generated(_ k: Int) -> Int {
                Int(s.generated.contents().load(fromByteOffset: (r.out.count + k) * 4, as: Int32.self))
            }
            var reason: FinishReason? = nil
            var k = 0   // sampled row of the entry
            func emit(_ tok: Int) {
                active[i].out.append(tok)
                let lp = r.logprobs.map { batch.logprobs(row: e.logitRow + e.headRows - (e.mid != nil ? 2 : 1) + k, top: $0) }
                k += 1
                onEvent(.token(request: r.id, token: tok, logprobs: lp))
                if r.stops.contains(tok) { reason = .stop }
                else if active[i].out.count == r.maxNewTokens { reason = .length }
                else if let m = r.grammar {
                    // The sampler only gives allowed tokens (all-NaN logits aside);
                    // end when nothing more is allowed.
                    if !m.accept(tok) || !m.mask().contains(where: { $0 != 0 }) { reason = .stop }
                }
            }
            func headDraft(_ d: Int) -> Int {
                let t = batch.draft(d)
                if recordDrafts {
                    draftLog[r.id, default: [:]][active[i].out.count] =
                        DraftRecord(token: t, logits: batch.logitsHash(row: logitRow + d, count: draftVocabulary))
                }
                return t
            }
            let g0 = generated(0)
            emit(g0)
            let drafted = draftIndex[i]
            if e.mid != nil {
                // Verify: keep the draft if it was the model's own token.
                speculativeStats.cycles += 1
                active[i].verifies += 1
                var keep = g0 == r.guess
                if keep {
                    speculativeStats.accepted += 1
                    if reason == nil { emit(generated(1)) } else { keep = false }
                }
                if !keep { s.rollBack(from: e.from, to: e.to, mid: e.mid!) }
                active[i].guess = reason == nil ? headDraft(drafted! + (keep ? 1 : 0)) : nil
            } else {
                active[i].guess = drafted.map { headDraft($0) }
            }
            if active[i].guess != nil, let o = draftOverride { active[i].guess = o(r.id, active[i].out) }
            if let reason { ended.append((i, reason)) }
        }
        for (i, reason) in ended.sorted(by: { $0.0 > $1.0 }) { finish(i, reason) }
        return true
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
            return true
        }
        lock.unlock()
        // Events go out without the lock held: a handler may call submit.
        for id in gone { onEvent(.finished(request: id, reason: .cancelled)) }
        return c
    }

    /// Ends active request i and returns its session to the pool.
    private func finish(_ i: Int, _ reason: FinishReason) {
        let r = active.remove(at: i)
        if let s = r.session { pool.append(s) }
        lock.lock(); running = active.count; lock.unlock()
        onEvent(.finished(request: r.id, reason: reason))
    }

    /// Moves waiting requests to sessions, oldest first.
    private func admit() throws {
        while active.count < sessionLimit {
            lock.lock()
            guard !waiting.isEmpty else { lock.unlock(); return }
            lock.unlock()
            guard let s = try freeSession() else { return }
            lock.lock()
            var r = waiting.removeFirst()
            running = active.count + 1
            lock.unlock()
            s.reset()
            r.session = s
            active.append(r)
        }
    }

    /// A free session, made if the pool is empty and another one fits.
    private func freeSession() throws -> Session? {
        if let s = pool.popLast() { return s }
        if let max = config.maxSessions {
            guard sessionCount < max else { return nil }
        } else if let per = perSessionBytes {
            let d = model.context.device
            guard d.currentAllocatedSize + per <= Int(d.recommendedMaxWorkingSetSize) else { return nil }
        }
        let before = model.context.device.currentAllocatedSize
        let s = try model.makeSession(maxContext: config.maxContext, requestID: sessionCount, maxWindow: 1,
                                      speculative: speculative, batch: batch)
        if perSessionBytes == nil { perSessionBytes = max(1, model.context.device.currentAllocatedSize - before) }
        sessionCount += 1
        return s
    }
}
