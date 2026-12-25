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

        public init(maxContext: Int, chunkTokens: Int = 512, stepTokens: Int? = nil, maxSessions: Int? = nil) {
            self.maxContext = maxContext
            self.chunkTokens = chunkTokens
            self.stepTokens = stepTokens
            self.maxSessions = maxSessions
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
        case token(request: Int, token: Int)
        case finished(request: Int, reason: FinishReason)
    }

    /// One step's work, for diagnostics and tests: (request, tokens) in row order.
    public private(set) var lastStep: [(request: Int, tokens: Int)] = []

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
        var session: Session? = nil
        var fed = 0                    // prompt tokens run
        var out: [Int] = []
    }
    private let lock = NSLock()
    private var nextID = 0
    private var waiting: [Request] = []        // guarded by lock
    private var cancelled = Set<Int>()         // guarded by lock
    private var running = 0                    // guarded by lock: active.count
    private var active: [Request] = []         // stepping thread only
    private var steps = 0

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
        batch = try model.makeBatch(maxRows: rows, maxContext: config.maxContext, maxWindow: 1)
    }

    /// Queues a request; returns its id. Throws if it cannot fit in a
    /// session (prompt + maxNewTokens - 1 > maxContext). `sampling` nil:
    /// greedy.
    public func submit(prompt: [Int], maxNewTokens: Int, sampling: SamplingParams? = nil, stopAtEOS: Bool = true,
                       stopTokens: Set<Int> = []) throws -> Int {
        precondition(!prompt.isEmpty, "empty prompt")
        precondition(maxNewTokens >= 1, "maxNewTokens must be at least 1")
        let need = prompt.count + maxNewTokens - 1
        guard need <= config.maxContext else { throw EngineError.contextFull(need, config.maxContext) }
        let stops = stopTokens.union(stopAtEOS ? Set(model.arch.eosTokenIDs) : [])
        lock.lock(); defer { lock.unlock() }
        let id = nextID
        nextID += 1
        waiting.append(Request(id: id, prompt: prompt, maxNewTokens: maxNewTokens, stops: stops, sampling: sampling))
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

        // Decode rows first (every decoding request), then prompt chunks in
        // arrival order while they fit; each chunk ends at the next multiple
        // of chunkTokens or the prompt's end.
        var take = [Int](repeating: 0, count: active.count)
        var rows = 0
        for (i, r) in active.enumerated() where r.fed == r.prompt.count {
            take[i] = 1
            rows += 1
        }
        for (i, r) in active.enumerated() where r.fed < r.prompt.count {
            let n = min(config.chunkTokens - r.fed % config.chunkTokens, r.prompt.count - r.fed)
            guard rows + n <= stepTokens else { break }
            take[i] = n
            rows += n
        }

        let slot = steps % 2, nextSlot = (steps + 1) % 2
        var entries: [Batch.Entry] = []
        var sampled: [Int] = []
        var plan: [(request: Int, tokens: Int)] = []
        var row = 0
        var fed = active.map(\.fed)
        for i in active.indices where take[i] > 0 {
            let r = active[i], s = r.session!
            let tokens = r.fed < r.prompt.count ? Array(r.prompt[r.fed..<(r.fed + take[i])]) : [r.out.last!]
            let last = r.fed + take[i] >= r.prompt.count
            s.writeInputs(slot: slot, row: row, tokens: tokens, startPosition: s.position)
            entries.append(s.stepEntry(row: row, tokens: tokens.count, headRows: last ? 1 : 0, logitRow: sampled.count,
                                       sample: last ? .init(nextSlot: nextSlot, outIndex: r.out.count, nextRow: row,
                                                                   sampling: r.sampling) : nil))
            if last { sampled.append(i) }
            if r.fed < r.prompt.count { fed[i] += take[i] }
            plan.append((r.id, tokens.count))
            row += tokens.count
        }
        try batch.finish(try batch.encodeStep(entries, slot: slot))
        steps += 1
        lastStep = plan
        for i in active.indices { active[i].fed = fed[i] }
        var ended: [(Int, FinishReason)] = []
        for i in sampled {
            let r = active[i]
            let tok = Int(r.session!.generated.contents().load(fromByteOffset: r.out.count * 4, as: Int32.self))
            active[i].out.append(tok)
            onEvent(.token(request: r.id, token: tok))
            if r.stops.contains(tok) { ended.append((i, .stop)) }
            else if active[i].out.count == r.maxNewTokens { ended.append((i, .length)) }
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
                                      speculative: false, batch: batch)
        if perSessionBytes == nil { perSessionBytes = max(1, model.context.device.currentAllocatedSize - before) }
        sessionCount += 1
        return s
    }
}
