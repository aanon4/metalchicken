import Foundation
import Metal

/// A loaded model: architecture plus GPU weight views for every layer.
/// Built entirely from `ModelArchitecture`; nothing model-specific here.
/// `plan` says which share of the work this node computes (everything on a
/// single machine).
public final class Model: @unchecked Sendable {
    public enum FFN: Sendable {
        case dense(SwiGLUWeights)
        case moe(MoEWeights)
    }
    public struct Layer: Sendable {
        public let index: Int
        public let attnNorm: GPUTensor
        public let attention: MLAWeights
        public let ffnNorm: GPUTensor
        public let ffn: FFN
    }

    public let arch: ModelArchitecture
    public let plan: PartitionPlan
    public let mla: MLASpec
    public let context: MetalContext
    public let ops: Ops
    public let weights: ModelWeights
    public let embedding: GPUTensor
    public let layers: [Layer]
    public let finalNorm: GPUTensor
    public let head: GPUTensor
    let attention: MLAAttention
    let moe: MoEFFN?

    public convenience init(directory: URL, context: MetalContext, plan: PartitionPlan = .single) throws {
        let arch = try ModelArchitecture.load(contentsOf: directory.appendingPathComponent("config.json"))
        try self.init(arch: arch, store: WeightStore(directory: directory), context: context, plan: plan)
    }

    public init(arch: ModelArchitecture, store: WeightStore, context: MetalContext,
                plan: PartitionPlan = .single) throws {
        guard case .mla(let mla) = arch.attention else { throw ConfigError.unsupported("attention type") }
        self.arch = arch
        self.plan = plan
        self.mla = mla
        self.context = context
        self.ops = Ops(context: context)
        let w = ModelWeights(store: store, device: context.device)
        self.weights = w
        let h = arch.hiddenSize
        embedding = try w.tensor("model.embed_tokens.weight", shape: [arch.vocabSize, h])
        layers = try arch.layers.map { l in
            let p = "model.layers.\(l.index)"
            let ffn: FFN
            switch l.ffn {
            case .dense(let inter):
                ffn = .dense(try SwiGLUWeights(weights: w, prefix: "\(p).mlp", hidden: h, intermediate: inter))
            case .moe(let spec):
                ffn = .moe(try MoEWeights(weights: w, layer: l.index, spec: spec, hidden: h, plan: plan))
            }
            return Layer(index: l.index,
                         attnNorm: try w.tensor("\(p).input_layernorm.weight", shape: [h]),
                         attention: try MLAWeights(weights: w, layer: l.index, spec: mla, hidden: h),
                         ffnNorm: try w.tensor("\(p).post_attention_layernorm.weight", shape: [h]),
                         ffn: ffn)
        }
        finalNorm = try w.tensor("model.norm.weight", shape: [h])
        head = arch.tieWordEmbeddings ? embedding
            : try w.tensor("lm_head.weight", shape: [arch.vocabSize, h])
        attention = try MLAAttention(context: context, spec: mla, rope: arch.rope, eps: arch.rmsNormEps)
        // All MoE layers share one spec in this architecture description.
        moe = try arch.layers.lazy.compactMap { l -> MoESpec? in
            if case .moe(let s) = l.ffn { return s } else { return nil }
        }.first.map { try MoEFFN(spec: $0, hidden: h) }
    }

    public func makeSession(maxContext: Int, maxChunk: Int = 512, requestID: Int = 0,
                            collective: Collective = LocalCollective()) throws -> Session {
        try Session(model: self, maxContext: maxContext, maxChunk: maxChunk, requestID: requestID,
                    collective: collective)
    }
}

/// One sequence being processed: its KV cache, position, and scratch.
/// Work arrives as `StepManifest`s (`run`); `forward` is a convenience that
/// makes the manifest itself.
public final class Session: @unchecked Sendable {
    public let model: Model
    public let maxContext: Int
    public let maxChunk: Int
    public let collective: Collective
    public let requestID: Int
    /// Number of tokens already in the cache.
    public private(set) var position = 0
    /// Steps run so far (manifest step numbers are informational for now).
    public private(set) var stepCount = 0

    /// How the last chunk was executed (diagnostics and tests).
    public struct ExecutionStats: Sendable, Equatable {
        public var segments = 0
        public var commandBuffers = 0
        public var syncs = 0
    }
    public private(set) var lastStats = ExecutionStats()

    // Event-gated segment chain (multi-node). Values only ever increase.
    let event: MTLSharedEvent
    var eventValue: UInt64 = 0
    let syncQueue: DispatchQueue

    let cache: KVCache
    let attnScratch: MLAScratch
    let mlpScratch: SwiGLUScratch?
    let moeScratch: MoEScratch?
    let x, normed, attnOut, ffnOut, logits: MTLBuffer
    let ids, positions: MTLBuffer

    init(model: Model, maxContext: Int, maxChunk: Int, requestID: Int, collective: Collective) throws {
        precondition(collective.rank == model.plan.rank && collective.worldSize == model.plan.worldSize,
                     "collective \(collective.rank)/\(collective.worldSize) does not match plan \(model.plan)")
        self.model = model
        self.collective = collective
        self.requestID = requestID
        guard let ev = model.context.device.makeSharedEvent() else {
            throw EngineError.bufferCreationFailed("shared event")
        }
        event = ev
        syncQueue = DispatchQueue(label: "metalchicken.sync.rank\(collective.rank)", qos: .userInteractive)
        self.maxContext = maxContext
        self.maxChunk = maxChunk
        let ctx = model.context, a = model.arch, h = a.hiddenSize
        cache = try KVCache(context: ctx, spec: model.mla, numLayers: a.numLayers, maxPositions: maxContext)
        attnScratch = try MLAScratch(context: ctx, spec: model.mla, maxTokens: maxChunk, maxContext: maxContext)
        let denseInter = a.layers.compactMap { l -> Int? in
            if case .dense(let i) = l.ffn { return i } else { return nil }
        }.max()
        mlpScratch = try denseInter.map { try SwiGLUScratch(context: ctx, maxTokens: maxChunk, intermediate: $0) }
        moeScratch = try model.moe.map { try MoEScratch(context: ctx, spec: $0.spec, hidden: h, maxTokens: maxChunk) }
        x = try ctx.floatBuffer(count: maxChunk * h)
        normed = try ctx.floatBuffer(count: maxChunk * h)
        attnOut = try ctx.floatBuffer(count: maxChunk * h)
        ffnOut = try ctx.floatBuffer(count: maxChunk * h)
        logits = try ctx.floatBuffer(count: maxChunk * a.vocabSize)
        ids = try ctx.floatBuffer(count: maxChunk)
        positions = try ctx.floatBuffer(count: maxChunk)
    }

    public func reset() { position = 0 }

    public enum LogitsMode { case last, all }

    /// Appends `tokens` to the sequence and returns logits: for the last token
    /// ([vocab]) or for every token ([tokens * vocab]).
    public func forward(_ tokens: [Int], logits mode: LogitsMode = .last) throws -> [Float] {
        try run(StepManifest(step: stepCount, entries: [
            .init(requestID: requestID, tokens: tokens, startPosition: position,
                  logits: mode == .all ? .all : .last)
        ]))
    }

    /// Runs one step. The manifest must describe this session's request at its
    /// current position (a node whose state disagrees with the manifest fails
    /// loudly instead of computing something different from its peers).
    /// Returns the requested logits. Long inputs run in chunks of `maxChunk`.
    public func run(_ manifest: StepManifest) throws -> [Float] {
        guard manifest.entries.count == 1, let e = manifest.entries.first else {
            throw manifest.entries.isEmpty ? ManifestError.empty
                : ManifestError.unsupported("\(manifest.entries.count) requests in one step")
        }
        guard !e.tokens.isEmpty else { throw ManifestError.empty }
        guard e.requestID == requestID else { throw ManifestError.wrongRequest(expected: requestID, got: e.requestID) }
        guard e.startPosition == position else {
            throw ManifestError.positionMismatch(requestID: e.requestID, cached: position, manifest: e.startPosition)
        }
        guard position + e.tokens.count <= maxContext else {
            throw EngineError.contextFull(position + e.tokens.count, maxContext)
        }
        var all: [Float] = []
        var start = 0
        while start < e.tokens.count {
            let n = min(maxChunk, e.tokens.count - start)
            let isLast = start + n == e.tokens.count
            let rows: Int
            switch e.logits {
            case .none: rows = 0
            case .last: rows = isLast ? 1 : 0
            case .all: rows = n
            }
            all += try forwardChunk(Array(e.tokens[start..<(start + n)]), headRows: rows)
            start += n
        }
        stepCount += 1
        return all
    }

    /// GPU work between two sync points, and the partial result to all-reduce
    /// once it has run.
    struct Segment {
        var label: String
        var work: [(MTLComputeCommandEncoder) throws -> Void] = []
        var allReduce: (slice: BufferSlice, count: Int)? = nil
    }

    /// Builds one chunk's work as segments separated by sync points: per layer,
    /// [norm, attention partial] -> all-reduce -> [residual, norm, FFN partial]
    /// -> all-reduce (Layout A: 2 syncs per layer). Residual adds, norms,
    /// routers, embedding and head are replicated on every node.
    func buildSegments(tokens n: Int, startPosition start: Int, headRows: Int) -> [Segment] {
        let m = model, a = m.arch, ops = m.ops, h = a.hiddenSize, plan = m.plan
        let heads = plan.heads(m.mla.numHeads)
        var segs: [Segment] = []
        var cur = Segment(label: "embed")
        cur.work.append { enc in
            try ops.embedding(enc, table: m.embedding, ids: BufferSlice(self.ids), out: BufferSlice(self.x), tokens: n)
        }
        for layer in m.layers {
            cur.work.append { enc in
                try ops.rmsNorm(enc, x: BufferSlice(self.x), weight: layer.attnNorm, out: BufferSlice(self.normed),
                                rows: n, eps: a.rmsNormEps)
                try m.attention.encode(enc, ops: ops, weights: layer.attention, x: BufferSlice(self.normed),
                                       out: BufferSlice(self.attnOut), tokens: n, startPosition: start,
                                       positions: BufferSlice(self.positions), cache: self.cache.layers[layer.index],
                                       scratch: self.attnScratch, heads: heads)
            }
            cur.allReduce = (BufferSlice(attnOut), n * h)
            segs.append(cur)
            cur = Segment(label: "layer \(layer.index) ffn")
            cur.work.append { enc in
                try ops.add(enc, BufferSlice(self.x), BufferSlice(self.attnOut), out: BufferSlice(self.x), count: n * h)
                try ops.rmsNorm(enc, x: BufferSlice(self.x), weight: layer.ffnNorm, out: BufferSlice(self.normed),
                                rows: n, eps: a.rmsNormEps)
                switch layer.ffn {
                case .dense(let w):
                    try ops.swiGLUMLP(enc, weights: w, x: BufferSlice(self.normed), out: BufferSlice(self.ffnOut),
                                      rows: n, scratch: self.mlpScratch!, intermediate: plan.intermediate(w.intermediate))
                case .moe(let w):
                    try m.moe!.encode(enc, ops: ops, weights: w, x: BufferSlice(self.normed),
                                      out: BufferSlice(self.ffnOut), tokens: n, scratch: self.moeScratch!)
                }
            }
            cur.allReduce = (BufferSlice(ffnOut), n * h)
            segs.append(cur)
            cur = Segment(label: layer.index + 1 < m.layers.count ? "layer \(layer.index + 1) attention" : "head")
            cur.work.append { enc in
                try ops.add(enc, BufferSlice(self.x), BufferSlice(self.ffnOut), out: BufferSlice(self.x), count: n * h)
            }
        }
        if headRows > 0 {
            let first = n - headRows
            cur.work.append { enc in
                try ops.rmsNorm(enc, x: BufferSlice(self.x, offset: first * h * 4), weight: m.finalNorm,
                                out: BufferSlice(self.normed), rows: headRows, eps: a.rmsNormEps)
                try ops.linear(enc, x: BufferSlice(self.normed), weight: m.head, out: BufferSlice(self.logits),
                               rows: headRows)
            }
        }
        segs.append(cur)
        return segs
    }

    /// Runs one chunk; computes logits for the last `headRows` tokens.
    func forwardChunk(_ tokens: [Int], headRows: Int) throws -> [Float] {
        let m = model, n = tokens.count
        let start = position
        let idp = ids.contents().bindMemory(to: Int32.self, capacity: n)
        let pp = positions.contents().bindMemory(to: Int32.self, capacity: n)
        for i in 0..<n {
            idp[i] = Int32(tokens[i])
            pp[i] = Int32(start + i)
        }
        let segments = buildSegments(tokens: n, startPosition: start, headRows: headRows)
        if collective.worldSize == 1 {
            // Gates are trivially satisfied: run everything in one command buffer.
            try m.context.run { enc in
                for seg in segments { for w in seg.work { try w(enc) } }
            }
            lastStats = ExecutionStats(segments: segments.count, commandBuffers: 1, syncs: 0)
        } else {
            try runGated(segments)
        }
        position += n
        return headRows > 0 ? logits.floats(count: headRows * m.arch.vocabSize) : []
    }
}

extension Session {
    /// Multi-node execution: one command buffer per segment, all committed up
    /// front. Segment k signals `done_k` on the shared event when it finishes;
    /// the sync queue then all-reduces its partial and signals `ready_k`,
    /// which segment k+1 waits for. The GPU never waits inside a kernel and
    /// the CPU only handles data at sync points.
    func runGated(_ segments: [Segment]) throws {
        let ctx = model.context
        let state = GatedRunState()
        var buffers: [MTLCommandBuffer] = []
        var waitFor: UInt64? = nil
        for seg in segments {
            guard let cmd = ctx.queue.makeCommandBuffer() else {
                throw MetalChickenError.commandBufferFailed("could not create command buffer")
            }
            cmd.label = seg.label
            if let w = waitFor { cmd.encodeWaitForEvent(event, value: w) }
            guard let enc = cmd.makeComputeCommandEncoder() else {
                throw MetalChickenError.commandBufferFailed("could not create encoder")
            }
            do { for w in seg.work { try w(enc) } } catch { enc.endEncoding(); throw error }
            enc.endEncoding()
            if let r = seg.allReduce {
                eventValue += 1
                let done = eventValue
                eventValue += 1
                let ready = eventValue
                cmd.encodeSignalEvent(event, value: done)
                let collective = self.collective
                let event = self.event
                // Runs on the sync queue once the GPU reaches `done`.
                event.notify(Session.listener, atValue: done) { ev, _ in
                    self.syncQueue.async {
                        if state.error == nil {
                            do { try collective.allReduceSum(r.slice, count: r.count) }
                            catch { state.fail(error) }
                        }
                        state.syncs += 1
                        // Always release the GPU, even after a failure, so no
                        // command buffer is left waiting forever.
                        ev.signaledValue = ready
                    }
                }
                waitFor = ready
            }
            buffers.append(cmd)
        }
        // Pre-queue the whole chain, then wait only for its end.
        for cmd in buffers { cmd.commit() }
        buffers.last?.waitUntilCompleted()
        // Drain the sync queue so stats and errors are final.
        syncQueue.sync {}
        for cmd in buffers where cmd.error != nil {
            throw MetalChickenError.commandBufferFailed(cmd.error!.localizedDescription)
        }
        if let e = state.error { throw e }
        lastStats = ExecutionStats(segments: segments.count, commandBuffers: buffers.count, syncs: state.syncs)
    }

    static let listener = MTLSharedEventListener(dispatchQueue: DispatchQueue(label: "metalchicken.events"))

    /// Bookkeeping for one gated run, touched from the caller and sync queue.
    final class GatedRunState: @unchecked Sendable {
        private let lock = NSLock()
        private var _syncs = 0
        private var _error: Error?
        var syncs: Int {
            get { lock.lock(); defer { lock.unlock() }; return _syncs }
            set { lock.lock(); _syncs = newValue; lock.unlock() }
        }
        var error: Error? { lock.lock(); defer { lock.unlock() }; return _error }
        func fail(_ e: Error) { lock.lock(); if _error == nil { _error = e }; lock.unlock() }
    }

    /// Greedy decoding: argmax with lowest-index tie-breaking. Stops after
    /// `maxNewTokens` or at an EOS token (which is included in the result).
    public func generateGreedy(prompt: [Int], maxNewTokens: Int, stopAtEOS: Bool = true,
                               onToken: ((Int) -> Void)? = nil) throws -> [Int] {
        var logits = try forward(prompt)
        var out: [Int] = []
        let eos = Set(model.arch.eosTokenIDs)
        for i in 0..<maxNewTokens {
            let next = argmax(logits)
            out.append(next)
            onToken?(next)
            if stopAtEOS && eos.contains(next) { break }
            if i + 1 < maxNewTokens { logits = try forward([next]) }
        }
        return out
    }
}

/// Index of the largest value; the lowest index wins ties. NaN never wins.
public func argmax(_ v: [Float]) -> Int {
    var best = 0
    for i in 1..<v.count where v[i] > v[best] || (v[best].isNaN && !v[i].isNaN) { best = i }
    return best
}
