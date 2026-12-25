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
    /// The token-mixing block of a layer.
    public enum Mixer: Sendable {
        case mla(MLAWeights)
        case indexedAttention(IndexedAttentionWeights)
        case gatedDeltaNet(DeltaNetWeights)
    }
    /// Hyper-connection weights around the two blocks of a layer.
    public struct HyperPair: Sendable {
        public let attn: HyperWeights
        public let ffn: HyperWeights
    }
    public struct Layer: Sendable {
        public let index: Int
        public let mixer: Mixer
        public let ffn: FFN
        /// Single-stream models: the norms before the two blocks.
        public let attnNorm: GPUTensor!
        public let ffnNorm: GPUTensor!
        /// Hyper-connection models.
        public let hyper: HyperPair?
        /// MLA layers: the attention weights (as `mixer`).
        public var attention: MLAWeights! { if case .mla(let w) = mixer { w } else { nil } }
    }
    /// The n-gram embedding of models that have one.
    public struct NGram: Sendable {
        public let spec: NGramSpec
        public let weights: NGramWeights
        public let table: NGramTable
    }

    public let arch: ModelArchitecture
    public let plan: PartitionPlan
    /// MLA models (DeepSeek-shaped): the shared MLA spec.
    public let mla: MLASpec!
    public let context: MetalContext
    public let ops: Ops
    public let weights: ModelWeights
    public let embedding: GPUTensor
    public let layers: [Layer]
    /// Single-stream models: the norm before the head.
    public let finalNorm: GPUTensor!
    /// Hyper-connection models: the stream mix before the head.
    public let finalMixer: HyperWeights?
    /// Multi-token prediction head (hyper-connection models that have one).
    public let mtp: MTPHead?
    public let ngram: NGram?
    public let head: GPUTensor
    let attention: MLAAttention!
    let moe: MoEFFN?
    /// Rope inverse frequencies (hybrid models; MLA keeps its own).
    let invFreq: MTLBuffer?
    /// Whether this model runs the hyper-connection (Qwen4-style) step.
    public var isHybrid: Bool { !arch.isDeepseekShaped }

    public convenience init(directory: URL, context: MetalContext, plan: PartitionPlan = .single) throws {
        let arch = try ModelArchitecture.load(directory: directory)
        try self.init(arch: arch, store: WeightStore(directory: directory), context: context, plan: plan)
    }

    public init(arch: ModelArchitecture, store: WeightStore, context: MetalContext,
                plan: PartitionPlan = .single) throws {
        if case .unsupported(let q) = arch.quantization { throw ConfigError.unsupported("quantization \(q)") }
        self.arch = arch
        self.plan = plan
        self.context = context
        self.ops = Ops(context: context)
        let w = ModelWeights(store: store, device: context.device)
        self.weights = w
        let h = arch.hiddenSize
        guard arch.isDeepseekShaped, let mla = arch.mla else {
            // Hyper-connection models (Qwen4): DeltaNet / indexed-attention
            // layers, MoE FFNs, n-gram embedding. Single node only for now.
            guard case .hyper(let streams, let rank) = arch.residual else {
                throw ConfigError.unsupported("\(arch.modelType): non-MLA layers need hyper-connections so far")
            }
            guard plan.worldSize == 1 else {
                throw ConfigError.unsupported("\(arch.modelType) on several nodes (partitioning not designed yet)")
            }
            let root = weightRoot(w)
            mla = nil
            attention = nil
            finalNorm = nil
            embedding = try w.tensor("\(root)embed_tokens.weight", shape: [arch.vocabSize, h])
            layers = try arch.layers.map { l in
                let p = "\(root)layers.\(l.index)"
                let mixer: Mixer
                switch l.mixer {
                case .mla: throw ConfigError.unsupported("MLA layers in a hyper-connection model")
                case .indexedAttention(let a):
                    mixer = .indexedAttention(try IndexedAttentionWeights(weights: w, prefix: "\(p).self_attn", spec: a, hidden: h))
                case .gatedDeltaNet(let d):
                    mixer = .gatedDeltaNet(try DeltaNetWeights(weights: w, prefix: "\(p).linear_attn", spec: d, hidden: h))
                }
                guard case .moe(let spec) = l.ffn else { throw ConfigError.unsupported("dense FFN in a hyper-connection model") }
                let ffn = FFN.moe(try MoEWeights(weights: w, layer: l.index, spec: spec, hidden: h, plan: plan,
                                                 quantization: arch.quantization, prefix: "\(p).mlp"))
                let pair = HyperPair(
                    attn: try HyperWeights(weights: w, prefix: "\(p).attn_hyper_connection", hidden: h, streams: streams,
                                           rank: rank, inject: true),
                    ffn: try HyperWeights(weights: w, prefix: "\(p).mlp_hyper_connection", hidden: h, streams: streams,
                                          rank: rank, inject: true))
                return Layer(index: l.index, mixer: mixer, ffn: ffn, attnNorm: nil, ffnNorm: nil, hyper: pair)
            }
            finalMixer = try HyperWeights(weights: w, prefix: "\(root)hyper_connection_mixer", hidden: h, streams: streams,
                                          rank: rank, inject: false)
            mtp = try MTPHead.load(weights: w, arch: arch, plan: plan)
            if let g = arch.ngram {
                let p = "\(root)layers.\(g.layer).ple"
                ngram = NGram(spec: g, weights: try NGramWeights(weights: w, prefix: p, spec: g, hidden: h, streams: streams),
                              table: try NGramTable(store: w.store, prefix: p, spec: g))
            } else {
                ngram = nil
            }
            head = arch.tieWordEmbeddings ? embedding : try w.tensor("lm_head.weight", shape: [arch.vocabSize, h])
            moe = try arch.layers.lazy.compactMap { l -> MoESpec? in
                if case .moe(let s) = l.ffn { return s } else { return nil }
            }.first.map { try MoEFFN(spec: $0, hidden: h, tuning: context.tuning) }
            invFreq = try context.floatBuffer(arch.rope.inverseFrequencies().map(Float.init))
                return
        }
        self.mla = mla
        finalMixer = nil
        mtp = nil
        ngram = nil
        invFreq = nil
        embedding = try w.tensor("model.embed_tokens.weight", shape: [arch.vocabSize, h])
        layers = try arch.layers.map { l in
            let p = "model.layers.\(l.index)"
            let ffn: FFN
            switch l.ffn {
            case .dense(let inter):
                ffn = .dense(try SwiGLUWeights(weights: w, prefix: "\(p).mlp", hidden: h, intermediate: inter))
            case .moe(let spec):
                ffn = .moe(try MoEWeights(weights: w, layer: l.index, spec: spec, hidden: h, plan: plan,
                                               quantization: arch.quantization))
            }
            return Layer(index: l.index,
                         mixer: .mla(try MLAWeights(weights: w, layer: l.index, spec: mla, hidden: h)),
                         ffn: ffn,
                         attnNorm: try w.tensor("\(p).input_layernorm.weight", shape: [h]),
                         ffnNorm: try w.tensor("\(p).post_attention_layernorm.weight", shape: [h]),
                         hyper: nil)
        }
        finalNorm = try w.tensor("model.norm.weight", shape: [h])
        head = arch.tieWordEmbeddings ? embedding
            : try w.tensor("lm_head.weight", shape: [arch.vocabSize, h])
        attention = try MLAAttention(context: context, spec: mla, rope: arch.rope, eps: arch.rmsNormEps)
        // All MoE layers share one spec in this architecture description.
        moe = try arch.layers.lazy.compactMap { l -> MoESpec? in
            if case .moe(let s) = l.ffn { return s } else { return nil }
        }.first.map { try MoEFFN(spec: $0, hidden: h, tuning: context.tuning) }
    }

    /// Chunks of at most `maxChunk` tokens (capped at the context; at least
    /// 2 for speculative steps). 1024 (2026-12-24, M1 Pro prefill of 2048
    /// tokens): Moonlight 274 -> 290 tok/s and Qwen4 256 -> 264 vs 512; 2048
    /// adds 2-3% more for +0.5-0.8 GB of scratch.
    public func makeSession(maxContext: Int, maxChunk: Int = 1024, requestID: Int = 0, maxWindow: Int = 3,
                            collective: Collective = LocalCollective()) throws -> Session {
        try Session(model: self, maxContext: maxContext, maxChunk: maxChunk, requestID: requestID,
                    collective: collective, maxWindow: maxWindow)
    }
}

/// One sequence being processed: its KV cache, position, and scratch.
/// Work arrives as `StepManifest`s (`run`); `forward` is a convenience that
/// makes the manifest itself. `generateGreedy` pre-queues decode steps with
/// GPU-side sampling.
public final class Session: @unchecked Sendable {
    public let model: Model
    public let maxContext: Int
    public let maxChunk: Int
    public let collective: Collective
    public let requestID: Int
    /// Most decode steps `generateGreedy` may keep in flight.
    public let maxWindow: Int
    /// Number of tokens already in the cache.
    public internal(set) var position = 0
    /// Steps run so far (manifest step numbers are informational for now).
    public internal(set) var stepCount = 0

    /// How the last step was executed (diagnostics and tests).
    public struct ExecutionStats: Sendable, Equatable {
        public var segments = 0
        public var commandBuffers = 0
        public var syncs = 0
    }
    public private(set) var lastStats = ExecutionStats()
    /// Largest number of steps that were in flight at once during the last
    /// `generateGreedy` (diagnostics and tests).
    public private(set) var lastMaxInFlight = 0
    /// Verify steps and accepted drafts of the last `generateSpeculative`.
    public internal(set) var lastSpeculativeStats = SpeculativeStats()
    /// Tokens x layers per command buffer, at most (at least one layer
    /// each; 0: one buffer per step). From `performance`; results do not
    /// depend on it.
    public var commandBufferTokenLayers: Int

    // Event-gated segment chain (multi-node). Values only ever increase.
    let event: MTLSharedEvent
    var eventValue: UInt64 = 0
    /// `ready` value of the previous step's last sync; the next step waits on it.
    var lastReady: UInt64? = nil
    let syncQueue: DispatchQueue

    let cache: KVCache!
    let attnScratch: MLAScratch!
    /// Hyper-connection models: streams, caches and slotted recurrent state.
    let hybrid: HybridResources?
    /// Recurrent-state transitions so far (one per encoded chunk): a chunk
    /// reads slot stateIndex % slots and writes the next one.
    internal(set) var stateIndex = 0
    /// If set, the next chunk reads its recurrent state from this slot
    /// instead of stateIndex % slots (a rolled-back speculative step).
    var stateFromOverride: Int? = nil
    let mlpScratch: SwiGLUScratch?
    let moeScratch: MoEScratch?
    let x, normed, attnOut, ffnOut: MTLBuffer
    /// Logits rows ([rows, vocab]): a few to start with (decode, speculative
    /// steps, a chunk's last row), grown when a step asks for more (logits
    /// for every row of a chunk). Sized for whole chunks it was most of a
    /// session's memory (Qwen4: 485 MB at 512-token chunks).
    private(set) var logits: MTLBuffer
    static let initialLogitRows = 4

    /// Makes room for `rows` logits rows. The buffer is replaced, so only
    /// between steps whose logits have been read (steps in flight keep the
    /// old one alive, as Metal retains it).
    func ensureLogitRows(_ rows: Int) throws {
        let v = model.arch.vocabSize
        if logits.length < rows * v * 4 { logits = try model.context.floatBuffer(count: rows * v) }
    }
    /// Per-step input slots: `slotCount` x maxChunk Int32 ids and positions.
    let ids, positions: MTLBuffer
    let slotCount: Int
    /// Tokens sampled on the GPU by `generateGreedy`, Int32 [maxContext].
    let generated: MTLBuffer

    init(model: Model, maxContext: Int, maxChunk: Int, requestID: Int, collective: Collective,
         maxWindow: Int = 3) throws {
        let maxChunk = max(2, min(maxChunk, maxContext))
        commandBufferTokenLayers = model.context.tuning.performance.commandBufferTokenLayers
        precondition(collective.rank == model.plan.rank && collective.worldSize == model.plan.worldSize,
                     "collective \(collective.rank)/\(collective.worldSize) does not match plan \(model.plan)")
        precondition(maxWindow >= 1, "window must be at least 1")
        self.model = model
        self.collective = collective
        self.requestID = requestID
        self.maxWindow = maxWindow
        guard let ev = model.context.device.makeSharedEvent() else {
            throw EngineError.bufferCreationFailed("shared event")
        }
        event = ev
        syncQueue = DispatchQueue(label: "metalchicken.sync.rank\(collective.rank)", qos: .userInteractive)
        self.maxContext = maxContext
        self.maxChunk = maxChunk
        let ctx = model.context, a = model.arch, h = a.hiddenSize
        if model.isHybrid {
            cache = nil
            attnScratch = nil
            // Up to maxWindow steps are dropped past a stop: keep one more copy.
            hybrid = try HybridResources(model: model, maxContext: maxContext, maxChunk: maxChunk, slots: maxWindow + 1)
        } else {
            cache = try KVCache(context: ctx, spec: model.mla, numLayers: a.numLayers, maxPositions: maxContext)
            attnScratch = try MLAScratch(context: ctx, spec: model.mla, maxTokens: maxChunk, maxContext: maxContext)
            hybrid = nil
        }
        let denseInter = a.layers.compactMap { l -> Int? in
            if case .dense(let i) = l.ffn { return i } else { return nil }
        }.max()
        mlpScratch = try denseInter.map { try SwiGLUScratch(context: ctx, maxTokens: maxChunk, intermediate: $0) }
        moeScratch = try model.moe.map { try MoEScratch(context: ctx, spec: $0.spec, hidden: h, maxTokens: maxChunk) }
        x = try ctx.floatBuffer(count: maxChunk * h)
        normed = try ctx.floatBuffer(count: maxChunk * h)
        attnOut = try ctx.floatBuffer(count: maxChunk * h)
        ffnOut = try ctx.floatBuffer(count: maxChunk * h)
        logits = try ctx.floatBuffer(count: min(maxChunk, Self.initialLogitRows) * a.vocabSize)
        // A step in flight reads slot k and its sampler writes slot k+1; with up
        // to maxWindow in flight the CPU must be able to fill one more.
        slotCount = maxWindow + 2
        ids = try ctx.floatBuffer(count: slotCount * maxChunk)
        positions = try ctx.floatBuffer(count: slotCount * maxChunk)
        generated = try ctx.floatBuffer(count: maxContext)
    }

    public func reset() {
        position = 0
        stateIndex = 0
        stateFromOverride = nil
        hybrid?.clear(slot: 0)
    }

    func idsSlot(_ s: Int) -> BufferSlice { BufferSlice(ids, offset: (s % slotCount) * maxChunk * 4) }
    func positionsSlot(_ s: Int) -> BufferSlice { BufferSlice(positions, offset: (s % slotCount) * maxChunk * 4) }

    public enum LogitsMode { case last, all }

    /// Appends `tokens` to the sequence and returns logits: for the last token
    /// ([vocab]) or for every token ([tokens * vocab]).
    public func forward(_ tokens: [Int], logits mode: LogitsMode = .last) throws -> [Float] {
        try run(StepManifest(step: stepCount, entries: [
            .init(requestID: requestID, tokens: tokens, startPosition: position,
                  logits: mode == .all ? .all : .last)
        ]))
    }

    /// Checks a manifest against this session's state; returns its entry.
    func validate(_ manifest: StepManifest) throws -> StepManifest.Entry {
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
        return e
    }

    /// Runs one step. The manifest must describe this session's request at its
    /// current position (a node whose state disagrees with the manifest fails
    /// loudly instead of computing something different from its peers).
    /// Returns the requested logits. Long inputs run in chunks of `maxChunk`.
    public func run(_ manifest: StepManifest) throws -> [Float] {
        let e = try validate(manifest)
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
            writeInputs(slot: 0, tokens: Array(e.tokens[start..<(start + n)]), startPosition: position)
            let step = try encodeStep(tokens: n, slot: 0, headRows: rows, sample: nil)
            try finish(step)
            all += rows > 0 ? logits.floats(count: rows * model.arch.vocabSize) : []
            start += n
        }
        stepCount += 1
        return all
    }

    /// CPU-written step inputs. Token ids may instead come from the GPU sampler.
    func writeInputs(slot: Int, tokens: [Int]?, startPosition: Int, count: Int? = nil) {
        let n = tokens?.count ?? count!
        let pp = (positions.contents() + positionsSlot(slot).offset).bindMemory(to: Int32.self, capacity: n)
        for i in 0..<n { pp[i] = Int32(startPosition + i) }
        if let tokens {
            let idp = (ids.contents() + idsSlot(slot).offset).bindMemory(to: Int32.self, capacity: n)
            for i in 0..<n { idp[i] = Int32(tokens[i]) }
        }
    }

    /// GPU work between two sync points, and the partial result to all-reduce
    /// once it has run.
    /// One block of encoded GPU work, labelled for profiling, with the
    /// weight bytes it reads (0 if not meaningful).
    struct Work {
        let label: String
        let bytes: Int
        let body: (MTLComputeCommandEncoder) throws -> Void
    }

    struct Segment {
        var label: String
        var work: [Work] = []

        mutating func add(_ label: String, bytes: Int = 0, _ body: @escaping (MTLComputeCommandEncoder) throws -> Void) {
            work.append(Work(label: label, bytes: bytes, body: body))
        }
        var allReduce: (slice: BufferSlice, count: Int)? = nil
        /// CPU work run at the sync point after this segment, before the
        /// next one starts (e.g. the n-gram lookup).
        var host: (() throws -> Void)? = nil
        /// Starts a layer (the embedding counts with layer 0): where a long
        /// chunk may be split into command buffers.
        var startsLayer = false
    }

    /// Greedy sampling of the last logits row into the next step's slot.
    struct SampleTarget {
        let nextSlot: Int
        let outIndex: Int
    }

    /// Builds one chunk's work as segments separated by sync points: per layer,
    /// [norm, attention partial] -> all-reduce -> [residual, norm, FFN partial]
    /// -> all-reduce (Layout A: 2 syncs per layer). Residual adds, norms,
    /// routers, embedding, head and sampler are replicated on every node.
    func buildSegments(tokens n: Int, slot: Int, startPosition start: Int, headRows: Int,
                       sample: SampleTarget?, mid: Int? = nil) -> [Segment] {
        if let r = hybrid {
            let from = stateFromOverride ?? stateIndex % r.slots
            stateFromOverride = nil
            return buildHybridSegments(tokens: n, slot: slot, startPosition: start, headRows: headRows, sample: sample,
                                       from: from, to: (stateIndex + 1) % r.slots, mid: mid)
        }
        precondition(mid == nil, "mid states are for hybrid models")
        let m = model, a = m.arch, ops = m.ops, h = a.hiddenSize, plan = m.plan
        let heads = plan.heads(m.mla.numHeads)
        let idsIn = idsSlot(slot), posIn = positionsSlot(slot)
        var segs: [Segment] = []
        var cur = Segment(label: "embed", startsLayer: true)
        cur.add("embed") { enc in
            try ops.embedding(enc, table: m.embedding, ids: idsIn, out: BufferSlice(self.x), tokens: n)
        }
        // Each residual add is done with the norm that follows it: `pending`
        // is the block output still to be added to x (nil before layer 0).
        var pending: MTLBuffer? = nil
        for layer in m.layers {
            let delta = pending
            cur.add("attention") { enc in
                try ops.residualNorm(enc, x: BufferSlice(self.x), delta: delta.map { BufferSlice($0) },
                                     weight: layer.attnNorm, out: BufferSlice(self.normed), rows: n, eps: a.rmsNormEps)
                try m.attention.encode(enc, ops: ops, weights: layer.attention, x: BufferSlice(self.normed),
                                       out: BufferSlice(self.attnOut), tokens: n, startPosition: start,
                                       positions: posIn, cache: self.cache.layers[layer.index],
                                       scratch: self.attnScratch, heads: heads)
            }
            cur.allReduce = (BufferSlice(attnOut), n * h)
            segs.append(cur)
            cur = Segment(label: "layer \(layer.index) ffn")
            cur.add("ffn") { enc in
                try ops.residualNorm(enc, x: BufferSlice(self.x), delta: BufferSlice(self.attnOut), weight: layer.ffnNorm,
                                     out: BufferSlice(self.normed), rows: n, eps: a.rmsNormEps)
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
            let more = layer.index + 1 < m.layers.count
            cur = Segment(label: more ? "layer \(layer.index + 1) attention" : "head", startsLayer: more)
            pending = ffnOut
        }
        if headRows > 0 {
            let first = n - headRows
            let v = a.vocabSize
            let delta = pending
            cur.add("head") { enc in
                // Only the head rows of x are still needed: add and norm just those.
                try ops.residualNorm(enc, x: BufferSlice(self.x, offset: first * h * 4),
                                     delta: delta.map { BufferSlice($0, offset: first * h * 4) }, weight: m.finalNorm,
                                     out: BufferSlice(self.normed), rows: headRows, eps: a.rmsNormEps)
                try ops.linear(enc, x: BufferSlice(self.normed), weight: m.head, out: BufferSlice(self.logits),
                               rows: headRows)
                if let sample {
                    try ops.argmaxSample(enc, logits: BufferSlice(self.logits, offset: (headRows - 1) * v * 4),
                                         vocab: v, nextID: self.idsSlot(sample.nextSlot),
                                         generated: BufferSlice(self.generated), outIndex: sample.outIndex)
                }
            }
        }
        segs.append(cur)
        return segs
    }

    /// A committed step whose GPU work may still be running.
    struct InFlight {
        let buffers: [MTLCommandBuffer]
        let state: GatedRunState
        let stats: ExecutionStats
    }

    /// Encodes and commits one chunk of `tokens` positions starting at the
    /// session position, reading ids/positions from `slot`. Advances
    /// `position` immediately; does not wait for the GPU.
    func encodeStep(tokens n: Int, slot: Int, headRows: Int, sample: SampleTarget?,
                    mid: Int? = nil, extra: [Work] = []) throws -> InFlight {
        precondition(sample == nil || headRows > 0, "sampling needs logits")
        try ensureLogitRows(headRows)
        var segments = buildSegments(tokens: n, slot: slot, startPosition: position, headRows: headRows,
                                     sample: sample, mid: mid)
        segments[segments.count - 1].work += extra
        let ctx = model.context
        let state = GatedRunState()
        var buffers: [MTLCommandBuffer] = []
        func newEncoder(_ label: String, waitFor: UInt64?) throws -> (MTLCommandBuffer, MTLComputeCommandEncoder) {
            guard let cmd = ctx.queue.makeCommandBuffer() else {
                throw MetalChickenError.commandBufferFailed("could not create command buffer")
            }
            cmd.label = label
            if let w = waitFor { cmd.encodeWaitForEvent(event, value: w) }
            guard let enc = cmd.makeComputeCommandEncoder() else {
                throw MetalChickenError.commandBufferFailed("could not create encoder")
            }
            return (cmd, enc)
        }
        // Group segments into command buffers. A group ends at a sync point
        // (host action, or all-reduce across nodes), or before a layer that
        // would take it past `commandBufferTokenLayers` tokens x layers (at
        // least one layer each), so long chunks stay under the GPU watchdog.
        // Buffers without a sync between them follow in queue order (tracked
        // resources); after a sync point the next one waits on the event:
        // segment k signals `done`, the sync queue runs the host action /
        // all-reduce and signals `ready`. The first buffer of a step with
        // sync points waits on the previous one's last `ready`.
        let reduces = collective.worldSize > 1
        func syncs(_ s: Segment) -> Bool { s.host != nil || (reduces && s.allReduce != nil) }
        let budget = commandBufferTokenLayers
        var groups: [[Segment]] = [], group: [Segment] = [], layers = 0
        for seg in segments {
            if seg.startsLayer {
                if budget > 0 && layers > 0 && (layers + 1) * n > budget {
                    groups.append(group); group = []; layers = 0
                }
                layers += 1
            }
            group.append(seg)
            if syncs(seg) { groups.append(group); group = []; layers = 0 }
        }
        if !group.isEmpty { groups.append(group) }
        let chained = segments.contains(where: syncs)
        var waitFor = chained ? lastReady : nil
        for g in groups {
            let (cmd, enc) = try newEncoder(groups.count == 1 ? "step" : g[0].label, waitFor: waitFor)
            do { for seg in g { for w in seg.work { try w.body(enc) } } } catch { enc.endEncoding(); throw error }
            enc.endEncoding()
            if let seg = g.last, syncs(seg) {
                let reduce = reduces ? seg.allReduce : nil
                let host = seg.host
                eventValue += 1
                let done = eventValue
                eventValue += 1
                let ready = eventValue
                cmd.encodeSignalEvent(event, value: done)
                let collective = self.collective
                let syncQueue = self.syncQueue
                event.notify(Session.listener, atValue: done) { ev, _ in
                    syncQueue.async {
                        if state.error == nil {
                            do {
                                try host?()
                                if let r = reduce { try collective.allReduceSum(r.slice, count: r.count) }
                            } catch { state.fail(error) }
                        }
                        state.syncs += 1
                        // Always release the GPU, even after a failure, so
                        // no command buffer is left waiting forever.
                        ev.signaledValue = ready
                    }
                }
                waitFor = ready
            }
            buffers.append(cmd)
        }
        if chained {
            lastReady = waitFor
            // The sync queue's actions read what this thread wrote (inputs,
            // the run state) once the GPU signals; that order goes through
            // the GPU, which the thread sanitizer cannot see. A block queued
            // here first orders them on the serial queue as well, so its
            // reports stay meaningful (ConcurrentSessionTests).
            syncQueue.async {}
        }
        // Pre-queue the whole chain; callers wait only for its end.
        for cmd in buffers { cmd.commit() }
        position += n
        stateIndex += 1
        return InFlight(buffers: buffers, state: state,
                        stats: ExecutionStats(segments: segments.count, commandBuffers: buffers.count, syncs: 0))
    }

    /// Waits for a committed step and surfaces GPU or collective errors.
    func finish(_ step: InFlight) throws {
        step.buffers.last?.waitUntilCompleted()
        if step.buffers.count > 1 { syncQueue.sync {} }   // syncs / host actions of this step are done
        for cmd in step.buffers where cmd.error != nil {
            throw MetalChickenError.commandBufferFailed(cmd.error!.localizedDescription)
        }
        if let e = step.state.error { throw e }
        var stats = step.stats
        stats.syncs = step.state.syncs
        lastStats = stats
    }
}

extension Session {
    static let listener = MTLSharedEventListener(dispatchQueue: DispatchQueue(label: "metalchicken.events"))

    /// Bookkeeping for one step's syncs, touched from the caller and sync queue.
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

    /// Greedy decoding with GPU-side sampling: each step's argmax is written
    /// straight into the next step's input slot, so up to `window` decode steps
    /// are queued ahead without waiting for the CPU. Tokens are delivered to
    /// `onToken` in order as their steps complete. Stops after `maxNewTokens`
    /// or at a stop token (EOS by default; included in the result). Steps
    /// queued past a stop are discarded: afterwards `position` counts exactly
    /// the prompt plus the generated tokens that were fed back.
    /// Every node of a group must call this with the same arguments; they make
    /// identical stop decisions because they sample identical logits.
    public func generateGreedy(prompt: [Int], maxNewTokens: Int, stopAtEOS: Bool = true,
                               stopTokens: Set<Int> = [], window: Int = 2,
                               onToken: ((Int) -> Void)? = nil) throws -> [Int] {
        precondition(window >= 1 && window <= maxWindow, "window must be in 1...\(maxWindow)")
        guard maxNewTokens > 0 else { return [] }
        precondition(!prompt.isEmpty, "empty prompt")
        guard position + prompt.count + maxNewTokens - 1 <= maxContext else {
            throw EngineError.contextFull(position + prompt.count + maxNewTokens - 1, maxContext)
        }
        let stops = stopTokens.union(stopAtEOS ? Set(model.arch.eosTokenIDs) : [])
        var inFlight: [(step: InFlight, token: Int)] = []
        var out: [Int] = []
        var stopped = false
        lastMaxInFlight = 0

        // Waits for the oldest step and delivers its token.
        func retireOldest() throws {
            let (step, k) = inFlight.removeFirst()
            try finish(step)
            guard !stopped else { return }
            let tok = Int(generated.contents().load(fromByteOffset: k * 4, as: Int32.self))
            out.append(tok)
            onToken?(tok)
            if stops.contains(tok) { stopped = true }
        }
        do {
            // Prefill; its last chunk samples token 0 into slot 1.
            var start = 0
            while start < prompt.count {
                let n = min(maxChunk, prompt.count - start)
                let isLast = start + n == prompt.count
                writeInputs(slot: 0, tokens: Array(prompt[start..<(start + n)]), startPosition: position)
                let step = try encodeStep(tokens: n, slot: 0, headRows: isLast ? 1 : 0,
                                          sample: isLast ? SampleTarget(nextSlot: 1, outIndex: 0) : nil)
                if isLast { inFlight.append((step, 0)) } else { try finish(step) }
                start += n
            }
            let fedBase = position   // position of the first generated token when fed back
            let stateBase = stateIndex
            // Decode step k feeds token k-1 (from slot k) and samples token k.
            var k = 1
            while k < maxNewTokens && !stopped {
                if inFlight.count >= window { try retireOldest(); if stopped { break } }
                writeInputs(slot: k, tokens: nil, startPosition: position, count: 1)
                let step = try encodeStep(tokens: 1, slot: k, headRows: 1,
                                          sample: SampleTarget(nextSlot: k + 1, outIndex: k))
                inFlight.append((step, k))
                lastMaxInFlight = max(lastMaxInFlight, inFlight.count)
                k += 1
            }
            while !inFlight.isEmpty { try retireOldest() }
            // Tokens fed back: all generated tokens but the last one delivered.
            position = fedBase + out.count - 1
            stateIndex = stateBase + out.count - 1
            stepCount += 1
            return out
        } catch {
            // Never leave GPU work running against buffers we hand back.
            for (step, _) in inFlight { step.buffers.last?.waitUntilCompleted() }
            if collective.worldSize > 1 { syncQueue.sync {} }
            throw error
        }
    }
}

/// Index of the largest value; the lowest index wins ties. NaN never wins.
public func argmax(_ v: [Float]) -> Int {
    var best = 0
    for i in 1..<v.count where v[i] > v[best] || (v[best].isNaN && !v[i].isNaN) { best = i }
    return best
}
