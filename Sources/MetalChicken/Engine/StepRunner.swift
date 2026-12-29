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
        /// The head drafts from the first this many token ids (nil or 0: all).
        public var draftVocabulary: Int?
        /// Prefix caching (nil: off), with snapshots at multiples of
        /// `chunkTokens` (the caller's prompt chunks: see `PrefixCache`).
        public var prefixCache: PrefixCache.Config?
        public var chunkTokens: Int
        /// Where paused requests' states go when prefix caching is off
        /// (nil: then pausing is off; with prefix caching on, its store).
        public var pauseStore: PrefixCache.Config?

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
        /// The head's draft of the token after `draft` (entries with
        /// `secondDraft`).
        public var secondDraft: Int? = nil
        /// How sure the head is of each (`draftConfidence`).
        public var confidence: Double? = nil
        public var secondConfidence: Double? = nil
        /// Tests (`recordDraftLogits`): hashes of the drafts' logits rows.
        public var draftLogits: Int? = nil
        public var secondDraftLogits: Int? = nil
    }

    public let model: Model
    public let config: Config
    /// Whether sessions are speculative (model with an MTP head and
    /// `Config.speculative`).
    public let speculative: Bool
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
    /// Longest verify entry (`Model.maxVerifyTokens`).
    public let maxVerifyTokens: Int
    private var pool: [Session] = []
    private var sessions: [Int: Session] = [:]
    private var reserved = 0
    private var sessionCount = 0
    private var perSessionBytes: Int? = nil
    private struct Track {
        var generated = 0
        /// The sequence's tokens while it is fed unsampled entries (the
        /// prompt), for snapshot keys.
        var tokens: [Int] = []
    }
    /// A paused request: its position and token history (the state is in
    /// the store under `pauseKey`).
    private struct Paused { let history: [Int]; let track: Track }
    private var paused: [Int: Paused] = [:]
    private static func pauseKey(_ id: Int) -> [Int] { [-1, id] }
    private var tracks: [Int: Track] = [:]
    private var steps = 0

    public init(model: Model, config: Config) throws {
        precondition(config.maxContext >= 1 && config.maxRows >= 2, "bad runner config")
        self.model = model
        self.config = config
        speculative = config.speculative && model.mtp != nil
        verifies = speculative || (config.callerDrafts && model.mtp == nil && model.maxVerifyTokens >= 2)
        let v = model.arch.vocabSize
        maxVerifyTokens = model.maxVerifyTokens
        draftVocabulary = min(config.draftVocabulary.flatMap { $0 > 0 ? $0 : nil } ?? v, v)
        batch = try model.makeBatch(maxRows: config.maxRows, maxContext: config.maxContext, maxWindow: 1)
        if let pc = config.prefixCache ?? config.pauseStore {
            precondition(config.chunkTokens >= 1, "the store needs the chunk size")
            // What a snapshot's bits depend on: the model's files and
            // numerics, the chunking, the context and the session layout.
            var h = SHA256()
            h.update(data: Data("prefix-cache v1".utf8))
            h.update(data: try model.fileIdentity)
            h.update(data: Data(try model.context.numericsFingerprint.utf8))
            h.update(data: Data("chunk \(config.chunkTokens) context \(config.maxContext) speculative \(speculative)".utf8))
            if let l = model.arch.loop { h.update(data: Data("loops \(l.count)".utf8)) }
            for (k, v) in model.options.sorted(by: { $0.key < $1.key }) { h.update(data: Data("option \(k) \(v)".utf8)) }
            store = try PrefixCache(config: pc, identity: h.finalize().map { String(format: "%02x", $0) }.joined())
        } else {
            store = nil
        }
    }

    /// The longest saved prefix that `prompt` starts with, leaving at least
    /// one token to run: a key for `StepManifest.Start` (the restored
    /// session holds key.count - 1 tokens), or nil.
    public func cachedPrefix(of prompt: [Int]) -> [Int]? {
        prefixCache?.longestKey(in: prompt, maxLength: prompt.count - 1)
    }

    /// Tokens in a running request's session (after a start: those restored).
    public func position(of id: Int) -> Int? { sessions[id]?.position }

    /// A hint: the tokens at `range` of a request's `prompt` come in a step
    /// after the next `run` (data they need from disk is read meanwhile).
    public func readAhead(prompt: [Int], range: Range<Int>) { model.readAhead(prompt, range: range) }

    /// Whether a running request's state could be saved now (pausing it).
    public func canPause(_ id: Int) -> Bool {
        guard let st = store, let s = sessions[id] else { return false }
        let bytes = s.prefixRegions(length: s.position, slot: 0).reduce(0) { $0 + $1.bytes }
        return st.canPin(bytes)
    }

    /// Requests paused (state saved, no session).
    public var pausedCount: Int { paused.count }

    /// The device's default for how many decoding requests may speculate.
    public var defaultSpeculativeMaxDecoding: Int { model.context.tuning.performance.speculativeMaxDecoding }

    /// The device's default for how many requests priority may favour.
    public var defaultFavouredMaxDecoding: Int { model.context.tuning.performance.favouredMaxDecoding }
    /// The device's default: whether to measure step times.
    var defaultMeasuresStepTimes: Bool { model.context.tuning.performance.measuresStepTimes }
    /// The head reports how sure it is of its drafts.
    var draftConfidence: Bool {
        get { batch.draftConfidence }
        set { batch.draftConfidence = newValue }
    }
    /// ... and from how many decoding.
    var favouredMinDecoding: Int { model.context.tuning.performance.favouredMinDecoding }

    /// The device's default for how many requests may get second drafts.
    public var defaultSecondDraftMaxDecoding: Int { model.context.tuning.performance.secondDraftMaxDecoding }

    /// Makes room for one more request (a manifest's `starts` then binds
    /// it): false if none fits (`maxSessions`, or GPU memory: measured on
    /// the first session).
    public func reserve() throws -> Bool {
        if pool.count > reserved { reserved += 1; return true }
        if let max = config.maxSessions {
            guard sessionCount < max else { return false }
        }
        store?.makeRoom(perSessionBytes ?? 0)
        if config.maxSessions == nil, let per = perSessionBytes {
            let d = model.context.device
            guard d.currentAllocatedSize + per <= Int(d.recommendedMaxWorkingSetSize) else { return false }
        }
        let before = model.context.device.currentAllocatedSize
        let s = try model.makeSession(maxContext: config.maxContext, requestID: sessionCount, maxWindow: 1,
                                      speculative: verifies, batch: batch)
        if perSessionBytes == nil { perSessionBytes = max(1, model.context.device.currentAllocatedSize - before) }
        sessionCount += 1
        pool.append(s)
        reserved += 1
        return true
    }

    /// The step sizes `measureStepTimes` measures.
    func measurableRows(upTo most: Int) -> Int {
        max(0, min(most, config.maxRows, config.maxContext, model.ops.matmulMinRows - 1,
                   model.context.tuning.numerics.batchedExpertMinTokens - 1))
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
        for (k, v) in model.options.sorted(by: { $0.key < $1.key }) { h.update(data: Data("option \(k) \(v)".utf8)) }
        return h.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Milliseconds of steps of 1, 2, ... rows (up to `most`, fewer where
    /// prompt kernels would take over), with no request running: the best of
    /// two after a warm-up, in one session, which stays in the pool.
    func measureStepTimes(upTo most: Int) throws -> [Double] {
        precondition(sessions.isEmpty, "step times are measured before requests run")
        let most = measurableRows(upTo: most)
        guard most >= 1 else { return [] }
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
        guard m.starts.count <= reserved + m.pauses.count else {
            throw ManifestError.unsupported("\(m.starts.count) starts with \(reserved) sessions reserved")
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
        let reservedBefore = reserved
        for id in m.releases {
            if paused.removeValue(forKey: id) != nil {
                store!.remove(Self.pauseKey(id))
                continue
            }
            if scrubReleased { sessions[id]!.scrub() }
            pool.append(sessions.removeValue(forKey: id)!)
            tracks[id] = nil
        }
        for id in m.pauses {
            // The state at the session's position, then the session is free
            // (a start in this manifest may take it).
            let s = sessions.removeValue(forKey: id)!
            store!.insert(key: Self.pauseKey(id), data: s.capturePrefix(), pinned: true)
            let history = s.hybrid.map { r in (0..<s.position).map { Int(r.history[$0]) } }
                ?? Array(repeating: 0, count: s.position)
            paused[id] = Paused(history: history, track: tracks.removeValue(forKey: id)!)
            if scrubReleased { s.scrub() }
            pool.append(s)
        }
        for st in m.starts {
            // Free sessions are the reserved ones and those just paused: take the newest.
            let s = pool.removeLast()
            var t = Track()
            let tokens = Array(st.prefix.dropLast())
            if st.resume {
                let p = paused.removeValue(forKey: st.requestID)!
                let key = Self.pauseKey(st.requestID)
                guard let d = try store!.take(key), s.restorePrefix(tokens: p.history, data: d) else {
                    throw ManifestError.unsupported("paused state of request \(st.requestID) lost")
                }
                store!.remove(key)
                t = p.track
                t.generated = 0
            } else if !st.prefix.isEmpty, let d = try prefixCache!.take(st.prefix), s.restorePrefix(tokens: tokens, data: d) {
                t.tokens = tokens
            } else {
                s.reset()
            }
            sessions[st.requestID] = s
            tracks[st.requestID] = t
        }
        // Starts take the sessions paused here first, then reserved ones;
        // paused sessions not taken are free.
        reserved = reservedBefore - max(0, m.starts.count - m.pauses.count)
        guard !m.entries.isEmpty else { return [] }
        return try step(m.entries)
    }

    /// Refuses entries this runner cannot run; `position(id)`: the
    /// request's cached length, nil if it is not running.
    private func check(_ es: [StepManifest.Entry], position: (Int) -> Int?) throws {
        guard es.reduce(0, { $0 + $1.tokens.count }) <= config.maxRows else {
            throw ManifestError.unsupported("\(es.reduce(0) { $0 + $1.tokens.count }) tokens in a step of at most \(config.maxRows) rows")
        }
        var seen = Set<Int>()
        for e in es {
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
            if e.draft && (!speculative || e.sample == nil) {
                throw ManifestError.unsupported("drafts need a sampled entry in a speculative session")
            }
            if e.secondDraftFrom > 0 && !draftConfidence {
                throw ManifestError.unsupported("secondDraftFrom needs draftConfidence")
            }
            if e.secondDraft && !(e.draft || e.verify) {
                throw ManifestError.unsupported("a second draft needs a first")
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
            if speculative && e.sample == nil && e.next == nil {
                throw ManifestError.unsupported("request \(e.requestID): an unsampled entry of a speculative session needs `next`")
            }
            if e.snapshot {
                guard prefixCache != nil, e.sample == nil, e.next != nil, (p + e.tokens.count) % config.chunkTokens == 0 else {
                    throw ManifestError.unsupported("a snapshot is an unsampled entry ending at a chunk boundary, with `next`")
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
        let order = speculative ? idx.filter { rows[$0].drafts > 0 } + idx.filter { rows[$0].drafts == 0 } : []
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
                                                headRows: r.drafts, draftIndex: l.draftIndex[k] ?? 0, sampling: r.sampling)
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
    /// Results do not depend on it. 0: none.
    var stepsAhead = 4
    /// ... each at least this likely: with many requests few guesses are right.
    var leastLikely = 0.05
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

    /// Encodes the likeliest steps after the running step `number - 1` of
    /// `rows`, until it ends.
    private func encodeAhead(_ rows: [Row], _ kinds: [Kind], _ l: Layout, number: Int, running: Session.InFlight) {
        guard stepsAhead > 0, rows.allSatisfy({ $0.sampled && $0.masks.isEmpty }) else { return }
        // Per entry: the next one and the state slot it reads (nil: as the
        // step left it). The likeliest combinations, best first.
        typealias Choice = (row: Row, override: Int?, weight: Double)
        var combined: [(choices: [Choice], weight: Double)] = [([], 1)]
        for (k, r) in rows.enumerated() {
            let seen = outcomes[kinds[k]] ?? [:], total = seen.values.reduce(0, +)
            var choices: [Choice] = []
            for dropped in 0..<(r.verify ? r.tokens : 1) {
                let kept = r.tokens - dropped
                for next in 1...(1 + kinds[k].most) where r.start + kept + next <= config.maxContext {
                    var n = r
                    n.start += kept
                    n.generated += r.verify ? kept : 1
                    n.tokens = next
                    n.verify = next > 1
                    n.draft = next == 1 && r.drafts > 0
                    let override = dropped == 0 || !model.keepsRecurrentState ? nil : kept == 1 ? l.entries[k].mid : l.entries[k].mid2
                    choices.append((n, override, ((seen[Outcome(dropped: dropped, next: next)] ?? 0) + 0.1) / (total + 1)))
                }
            }
            combined = combined.flatMap { c in choices.map { (c.choices + [$0], c.weight * $0.weight) } }
                .sorted { $0.weight > $1.weight }
            combined = Array(combined.prefix(stepsAhead))
        }
        for c in combined where c.weight >= leastLikely {
            guard encodesAheadAlways || running.buffers.last!.status.rawValue < MTLCommandBufferStatus.completed.rawValue else { return }
            // A queue has 64 command buffers and waits for one without end:
            // the steps held here never take more than half.
            guard ahead.reduce(0, { $0 + $1.step.bufferCount }) < 32 else { return }
            let next = c.choices.map(\.row)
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
        }
    }

    private func step(_ es: [StepManifest.Entry]) throws -> [EntryResult] {
        let ss = es.map { sessions[$0.requestID]! }
        let rows = zip(es, ss).map { e, s in
            Row(session: s, id: e.requestID, tokens: e.tokens.count, start: s.position,
                generated: tracks[e.requestID]!.generated, sampled: e.sample != nil, sampling: e.sample?.params,
                logprobs: e.sample?.logprobs, masks: e.sample?.masks ?? [], verify: e.verify, draft: e.draft, headed: speculative)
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
        let running = batch.commit(try ready?.step ?? batch.prepareStep(entries, slot: slot, mtp: l.heads,
                                                                        draftVocabulary: config.draftVocabulary, idsKnown: true))
        steps += 1
        let kinds = es.map { Kind(tokens: $0.verify ? $0.tokens.count : 1,
                                  most: !speculative ? (verifies ? maxVerifyTokens - 1 : 0) : !($0.verify || $0.draft) ? 0 : $0.secondDraft && maxVerifyTokens >= 3 ? 2 : 1) }
        encodeAhead(rows, kinds, l, number: steps, running: running)
        do { try batch.finish(running) } catch { ahead = []; throw error }

        // Prompt tokens for snapshot keys, and the snapshots.
        for (k, e) in es.enumerated() where e.sample == nil {
            tracks[e.requestID]!.tokens += e.tokens
            guard e.snapshot, let pc = prefixCache, tracks[e.requestID]!.tokens.count == ss[k].position else { continue }
            let key = tracks[e.requestID]!.tokens + [e.next!]
            if !pc.contains(key) { pc.insert(key: key, data: ss[k].capturePrefix()) }
        }

        var results: [EntryResult] = []
        var again: [(result: Int, head: Batch.MTPEntry, draft: Int)] = []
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
                    s.rollBack(from: be.from, to: be.to, mid: kept == 0 ? be.mid : be.mid2, tokens: n, keep: kept + 1)
                }
                if speculative { headDraft(draftIndex[k]! + kept) }
            } else if e.draft {
                headDraft(draftIndex[k]!)
            }
            // The head's row of that draft, run once more on its own output
            // (its position, the next step's first, must be in the caches).
            if e.secondDraft, maxVerifyTokens >= 3, s.position < config.maxContext, r.confidence ?? 1 >= e.secondDraftFrom {
                let last = mtpRow[k]! + (e.verify ? r.accepted! : e.tokens.count - 1)
                again.append((results.count, Batch.MTPEntry(session: s, row: last, tokens: 1, start: s.position, headRows: 1,
                                                            draftIndex: again.count, sampling: sm.params), r.draft!))
            }
            lastOutcome[e.requestID] = (kinds[k], e.verify ? e.tokens.count - r.tokens.count : 0)
            track.generated += r.tokens.count
            tracks[e.requestID] = track
            results.append(r)
        }
        if !again.isEmpty {
            try batch.draftAgain(again.map(\.head), drafts: again.map(\.draft), vocabulary: config.draftVocabulary)
            for (i, a) in again.enumerated() {
                results[a.result].secondDraft = batch.draft(i)
                if draftConfidence { results[a.result].secondConfidence = batch.confidence(i) }
                if recordDraftLogits { results[a.result].secondDraftLogits = batch.logitsHash(row: i, count: draftVocabulary) }
            }
        }
        return results
    }
}
