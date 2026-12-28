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
        /// Tokens kept, in order: none (no sample), one, or two (a verify
        /// entry whose draft was kept: the draft, then the second sample).
        public var tokens: [Int] = []
        /// Their log-probabilities, if the entry asked.
        public var logprobs: [TokenLogprobs] = []
        /// Verify entries: whether the draft was kept.
        public var accepted: Bool? = nil
        /// The head's draft of the token after the last kept (entries with
        /// `draft` or `verify`).
        public var draft: Int? = nil
        /// Tests (`recordDraftLogits`): a hash of the draft's logits row.
        public var draftLogits: Int? = nil
    }

    public let model: Model
    public let config: Config
    /// Whether sessions are speculative (model with an MTP head and
    /// `Config.speculative`).
    public let speculative: Bool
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
    private var pool: [Session] = []
    private var sessions: [Int: Session] = [:]
    private var reserved = 0
    private var sessionCount = 0
    private var perSessionBytes: Int? = nil
    private struct Track {
        var generated = 0, verifies = 0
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
        let v = model.arch.vocabSize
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
                                      speculative: speculative, batch: batch)
        if perSessionBytes == nil { perSessionBytes = max(1, model.context.device.currentAllocatedSize - before) }
        sessionCount += 1
        pool.append(s)
        reserved += 1
        return true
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
                guard e.tokens.count == 2, e.sample != nil, speculative else {
                    throw ManifestError.unsupported("a verify entry is [last, draft], sampled, in a speculative session")
                }
            }
            if e.draft && (!speculative || e.sample == nil) {
                throw ManifestError.unsupported("drafts need a sampled entry in a speculative session")
            }
            if let s = e.sample, !s.masks.isEmpty, s.masks.count != (e.verify ? 2 : 1) {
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

    private func step(_ es: [StepManifest.Entry]) throws -> [EntryResult] {
        let ss = es.map { sessions[$0.requestID]! }

        // The MTP head's rows (speculative sessions: every entry): drafting
        // entries first (verify entries draft both outcomes), then the
        // rest, which only fill its cache.
        func drafts(_ e: StepManifest.Entry) -> Int { e.verify ? 2 : e.draft ? 1 : 0 }
        let idx = Array(es.indices)
        let mtpOrder = speculative ? idx.filter { drafts(es[$0]) > 0 } + idx.filter { drafts(es[$0]) == 0 } : []
        var mtpRow: [Int: Int] = [:], draftIndex: [Int: Int] = [:]
        var mtpRows = 0, draftCount = 0
        for k in mtpOrder {
            mtpRow[k] = mtpRows
            mtpRows += es[k].tokens.count
            if drafts(es[k]) > 0 { draftIndex[k] = draftCount; draftCount += drafts(es[k]) }
        }

        let slot = steps % 2, nextSlot = (steps + 1) % 2
        var entries: [Batch.Entry] = []
        var heads: [Batch.MTPEntry] = []
        var headByIndex: [Int: Batch.MTPEntry] = [:]
        var row = 0, logitRow = 0
        for (k, e) in es.enumerated() {
            let s = ss[k], track = tracks[e.requestID]!
            let n = e.tokens.count
            let sampleRows = e.sample == nil ? 0 : e.verify ? 2 : 1
            s.writeInputs(slot: slot, row: row, tokens: e.tokens, startPosition: s.position)
            var target: Session.SampleTarget? = nil
            if let sm = e.sample {
                target = Session.SampleTarget(nextSlot: nextSlot, outIndex: track.generated, nextRow: row,
                                              sampling: sm.params, rows: sampleRows, logprobs: sm.logprobs,
                                              masks: sm.masks)
            }
            if let m = mtpRow[k] {
                // The head's next tokens: the entry's own, then `next` where
                // known; the samplers write the rest.
                var known = Array(e.tokens.dropFirst().prefix(n - max(sampleRows, 1)))
                if sampleRows == 0 { known.append(e.next!) }
                let p = (batch.mtp!.ids.contents() + m * 4).bindMemory(to: Int32.self, capacity: max(1, known.count))
                for (j, t) in known.enumerated() { p[j] = Int32(t) }
                target?.nextIDs = batch.mtpInput(row: m + n - sampleRows)
                headByIndex[k] = Batch.MTPEntry(session: s, row: row, tokens: n, start: s.position, headRows: drafts(e),
                                                draftIndex: draftIndex[k] ?? 0, sampling: e.sample?.params)
            }
            let mid = e.verify ? s.hybrid!.midSlots[track.verifies % 2] : nil
            let be = s.stepEntry(row: row, tokens: n, headRows: sampleRows, logitRow: logitRow, sample: target, mid: mid)
            logitRow += be.headRows
            entries.append(be)
            row += n
        }
        heads = mtpOrder.map { headByIndex[$0]! }
        try batch.finish(try batch.encodeStep(entries, slot: slot, mtp: heads, draftVocabulary: config.draftVocabulary))
        steps += 1

        // Prompt tokens for snapshot keys, and the snapshots.
        for (k, e) in es.enumerated() where e.sample == nil {
            tracks[e.requestID]!.tokens += e.tokens
            guard e.snapshot, let pc = prefixCache, tracks[e.requestID]!.tokens.count == ss[k].position else { continue }
            let key = tracks[e.requestID]!.tokens + [e.next!]
            if !pc.contains(key) { pc.insert(key: key, data: ss[k].capturePrefix()) }
        }

        var results: [EntryResult] = []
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
                if recordDraftLogits { r.draftLogits = batch.logitsHash(row: logitRow + d, count: draftVocabulary) }
            }
            keep(0)
            if e.verify {
                track.verifies += 1
                let accepted = r.tokens[0] == e.tokens[1]
                r.accepted = accepted
                if accepted { keep(1) } else { s.rollBack(from: be.from, to: be.to, mid: be.mid!) }
                headDraft(draftIndex[k]! + (accepted ? 1 : 0))
            } else if e.draft {
                headDraft(draftIndex[k]!)
            }
            track.generated += r.tokens.count
            tracks[e.requestID] = track
            results.append(r)
        }
        return results
    }
}
