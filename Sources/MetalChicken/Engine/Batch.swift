import Foundation
import Metal

/// Step execution for one or more sessions of a model: the activation
/// scratch of a step (sized for `maxRows` rows), the step input slots (ids
/// and positions), the logits, and the event chain of the step's command
/// buffers. A `Session` holds only its own sequence: caches, recurrent
/// state, token history, position. Every session runs its steps through a
/// batch; `Model.makeSession` gives each session its own unless one is
/// passed in.
public final class Batch: @unchecked Sendable {
    public let model: Model
    /// Rows (tokens of all sequences) per step, at most.
    public let maxRows: Int
    /// Longest sequence a session of this batch may hold (attention scratch).
    public let maxContext: Int
    /// Most decode steps that may be in flight at once.
    public let maxWindow: Int
    /// Reduces the partial results of every step (one node: a no-op).
    public let collective: Collective
    /// Tokens x layers per command buffer, at most (at least one layer
    /// each; 0: one buffer per step). From `performance`; results do not
    /// depend on it.
    public var commandBufferTokenLayers: Int
    /// Linears and experts run the kernels of single tokens, however many an
    /// entry has: one session's rows then cost what as many decoding sessions'
    /// do (`StepRunner.measureStepTimes`).
    var decodeKernels = false
    /// The last layer's FFN runs only for the rows whose logits are asked for
    /// (`headRuns`). Same bits; tests turn it off to compare.
    var shortensLastLayer = true

    /// How the last step was executed (diagnostics and tests).
    public internal(set) var lastStats = Session.ExecutionStats()
    /// GPU start of the last step's first command buffer and end of its
    /// last (host seconds; diagnostics).
    public internal(set) var lastGPUInterval: (start: Double, end: Double) = (0, 0)

    // Event-gated segment chain (multi-node, host actions). Values only increase.
    let event: MTLSharedEvent
    var eventValue: UInt64 = 0
    /// `ready` value of the previous step's last sync; the next step waits on it.
    var lastReady: UInt64? = nil
    let syncQueue: DispatchQueue

    let attnScratch: MLAScratch!
    let hybrid: HybridScratch?
    let mlpScratch: SwiGLUScratch?
    let moeScratch: MoEScratch?
    /// What the blocks' scratch lies in.
    let scratchPool: ScratchPool
    /// Tests: `spoilScratch` copies it.
    var scratchJunk: MTLBuffer?
    let x, normed, attnOut, ffnOut: MTLBuffer
    /// Logits rows ([rows, vocab]): a few to start with (decode, speculative
    /// steps, a chunk's last row), grown when a step asks for more (logits
    /// for every row of a chunk). Sized for whole chunks it was most of a
    /// session's memory (Qwen4: 485 MB at 512-token chunks).
    private(set) var logits: MTLBuffer
    static let initialLogitRows = 4
    /// Per-step input slots: `slotCount` x maxRows Int32 ids and positions.
    let ids, positions: MTLBuffer
    let slotCount: Int
    /// The MTP head's inputs and drafts (models with a head).
    let mtp: BatchMTPBuffers?
    /// The draft model's, once asked for (`useBlockDraft`): steps then feed it.
    var blockDraft: BlockDraftScratch?
    /// GPU time of the last pass of guesses.
    var lastDraftSeconds = 0.0
    /// ... and from its commit to its end.
    var lastDraftWait = 0.0
    /// The head also reports how sure it is of its drafts (`confidence`).
    var draftConfidence = false
    /// Log-probabilities of sampled tokens, one row per logits row.
    let logprobResults: MTLBuffer
    /// Token masks of a step's sampled rows (`SampleTarget.masks`), grown
    /// as needed.
    var maskBuffer: MTLBuffer?
    /// States being redone after the last step (`redo`).
    var redoing: MTLCommandBuffer?

    init(model: Model, maxRows: Int, maxContext: Int, maxWindow: Int, collective: Collective, sharesScratch: Bool = true) throws {
        precondition(maxWindow >= 1, "window must be at least 1")
        precondition(collective.rank == model.plan.rank && collective.worldSize == model.plan.worldSize,
                     "collective \(collective.rank)/\(collective.worldSize) does not match plan \(model.plan)")
        self.collective = collective
        let maxRows = max(2, maxRows)
        self.model = model
        self.maxRows = maxRows
        self.maxContext = maxContext
        self.maxWindow = maxWindow
        commandBufferTokenLayers = model.context.tuning.performance.commandBufferTokenLayers
        guard let ev = model.context.device.makeSharedEvent() else {
            throw EngineError.bufferCreationFailed("shared event")
        }
        event = ev
        syncQueue = DispatchQueue(label: "metalchicken.sync.rank\(model.plan.rank)", qos: .userInteractive)
        let ctx = model.context, a = model.arch, h = a.hiddenSize
        let denseInter = a.layers.compactMap { l -> Int? in
            if case .dense(let i) = l.ffn { return i } else { return nil }
        }.max()
        let pool = try ScratchPool(ctx, shares: sharesScratch)
        scratchPool = pool
        let mlpOf = denseInter.map { i in { (b: BufferSource) in try SwiGLUScratch(context: ctx, maxTokens: maxRows, intermediate: i, from: b) } }
        let moeOf = model.moe.map { m in { (b: BufferSource) in try MoEScratch(context: ctx, spec: m.spec, hidden: h, maxTokens: maxRows, from: b) } }
        try mlpOf.map { try pool.plan($0) }
        try moeOf.map { try pool.plan($0) }
        if model.isHybrid {
            attnScratch = nil
            hybrid = try HybridScratch(model: model, maxContext: maxContext, maxRows: maxRows, pool: pool)
        } else {
            attnScratch = try MLAScratch(context: ctx, spec: model.mla, maxTokens: maxRows, maxContext: maxContext)
            hybrid = nil
        }
        mlpScratch = try mlpOf.map { try pool.make($0) }
        moeScratch = try moeOf.map { try pool.make($0) }
        x = try ctx.floatBuffer(count: maxRows * h)
        normed = try ctx.floatBuffer(count: maxRows * h)
        attnOut = try ctx.floatBuffer(count: maxRows * h)
        ffnOut = try ctx.floatBuffer(count: maxRows * h)
        logits = try ctx.floatBuffer(count: min(maxRows, Self.initialLogitRows) * a.vocabSize)
        // A step in flight reads slot k and its sampler writes slot k+1; with up
        // to maxWindow in flight the CPU must be able to fill one more.
        slotCount = maxWindow + 2
        ids = try ctx.floatBuffer(count: slotCount * maxRows)
        positions = try ctx.floatBuffer(count: slotCount * maxRows)
        mtp = try model.mtp.map { _ in try BatchMTPBuffers(context: ctx, maxRows: maxRows) }
        logprobResults = try ctx.floatBuffer(count: maxRows * TokenLogprobs.words)
    }

    /// Makes room for `rows` logits rows. The buffer is replaced, so only
    /// between steps whose logits have been read (steps in flight keep the
    /// old one alive, as Metal retains it).
    func ensureLogitRows(_ rows: Int) throws {
        let v = model.arch.vocabSize
        if logits.length < rows * v * 4 { logits = try model.context.floatBuffer(count: rows * v) }
    }

    /// Whether that would keep the buffer.
    func holdsLogitRows(_ rows: Int) -> Bool { logits.length >= rows * model.arch.vocabSize * 4 }

    func idsSlot(_ s: Int) -> BufferSlice { BufferSlice(ids, offset: (s % slotCount) * maxRows * 4) }
    func positionsSlot(_ s: Int) -> BufferSlice { BufferSlice(positions, offset: (s % slotCount) * maxRows * 4) }
}

extension Model {
    /// A batch for sessions of this model: steps of up to `maxRows` rows,
    /// sequences of up to `maxContext` positions. Several sequences' rows may
    /// add up to more than one context, so only the default is cut to it.
    public func makeBatch(maxRows: Int? = nil, maxContext: Int, maxWindow: Int = 3,
                          collective: Collective = LocalCollective()) throws -> Batch {
        try Batch(model: self, maxRows: maxRows ?? min(1024, max(maxContext, 2)), maxContext: maxContext, maxWindow: maxWindow,
                  collective: collective)
    }
}
