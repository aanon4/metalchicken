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
        case attention(AttentionWeights)
        case gatedDeltaNet(DeltaNetWeights)
        case mamba2(Mamba2Weights)
        /// Gated DeltaNet with several updates per token (Dory2).
        case deltaProduct(DeltaProductWeights)
    }
    /// Hyper-connection weights around the two blocks of a layer.
    public struct HyperPair: Sendable {
        public let attn: HyperWeights
        public let ffn: HyperWeights
    }
    public struct Layer: Sendable {
        /// One mixer of the layer's mixer block (`MixerBranch`).
        public struct Branch: Sendable {
            public let mixer: Mixer
            public let inputScale: Float?
            public let outputScale: Float?
        }
        public let index: Int
        /// The mixer block: none (an FFN-only layer), one, or several summed.
        public let mixers: [Branch]
        /// The FFN block, if the layer has one.
        public let ffn: FFN?
        /// Single-stream models: the norms before the two blocks (each nil
        /// without its block).
        public let attnNorm: GPUTensor!
        public let ffnNorm: GPUTensor!
        /// Sandwich placement (Gemma): the norms of the two blocks' outputs.
        public var attnOutNorm: GPUTensor? = nil
        /// LayerNorm models with norm biases: those of attnNorm / ffnNorm.
        public var attnNormBias: GPUTensor? = nil
        public var ffnNormBias: GPUTensor? = nil
        public var ffnOutNorm: GPUTensor? = nil
        /// Hyper-connection models.
        public let hyper: HyperPair?
        /// Looped models: the conditioning of the layer in its pass.
        public var condition: LayerCondition? = nil
        /// MLA layers: the attention weights (as `mixer`).
        public var attention: MLAWeights! { if case .mla(let w) = mixers.first?.mixer { w } else { nil } }
        /// The mixer of a layer with exactly one (every layer outside the
        /// general single-stream path).
        public var mixer: Mixer {
            precondition(mixers.count == 1, "layer \(index) has \(mixers.count) mixers")
            return mixers[0].mixer
        }

        init(index: Int, mixers: [Branch], ffn: FFN?, attnNorm: GPUTensor?, ffnNorm: GPUTensor?, hyper: HyperPair?) {
            self.index = index; self.mixers = mixers; self.ffn = ffn
            self.attnNorm = attnNorm; self.ffnNorm = ffnNorm; self.hyper = hyper
        }
        init(index: Int, mixer: Mixer, ffn: FFN, attnNorm: GPUTensor?, ffnNorm: GPUTensor?, hyper: HyperPair?) {
            self.init(index: index, mixers: [Branch(mixer: mixer, inputScale: nil, outputScale: nil)], ffn: ffn,
                      attnNorm: attnNorm, ffnNorm: ffnNorm, hyper: hyper)
        }
    }
    /// The n-gram embedding of models that have one.
    public struct NGram: Sendable {
        public let spec: NGramSpec
        public let weights: NGramWeights
        public let table: NGramTable
    }
    /// Read a prompt's next chunk of n-gram rows while the GPU runs the
    /// current one (`NGramTable.readAhead`; same results). Settable to
    /// compare, not while steps run.
    public var nGramReadAhead = true

    /// The tokens at `range` of `sequence` come in a later step.
    func readAhead(_ sequence: [Int], range: Range<Int>) {
        if nGramReadAhead { ngram?.table.readAhead(sequence, range: range) }
    }

    /// As the engine runs it: a loop's layers once per pass (`unrolled`).
    public let arch: ModelArchitecture
    /// The user's choices it was loaded with.
    public private(set) var options: [String: ModelOption.Value] = [:]
    public let plan: PartitionPlan
    /// MLA models (DeepSeek-shaped): the shared MLA spec.
    public let mla: MLASpec!
    public let context: MetalContext
    public let ops: Ops
    /// `performance.overlappingLaunches`, for models with DeltaNet layers:
    /// others have little to run side by side and lose 1-2% to the barriers
    /// (gpt-oss, Moonlight on M5 Max). Settable to compare (same bits).
    /// Not while steps are being encoded.
    public var overlappingLaunches: Bool
    public let weights: ModelWeights
    public let embedding: GPUTensor
    public let layers: [Layer]
    /// Single-stream models: the norm before the head.
    public let finalNorm: GPUTensor!
    /// LayerNorm models with norm biases: the final norm's.
    public private(set) var finalNormBias: GPUTensor? = nil
    /// `arch.embeddingNorm`: ones, the weight of the embeddings' plain RMSNorm.
    public private(set) var embeddingNormWeight: GPUTensor? = nil
    /// Hyper-connection models: the stream mix before the head.
    public let finalMixer: HyperWeights?
    /// Multi-token prediction head (hyper-connection models that have one).
    public let mtp: MTPHead?
    /// A draft model beside this one, in place of its own head (`BlockDraft`).
    public let blockDraft: BlockDraft?
    public let ngram: NGram?
    /// Looped models (`arch.loop`): the steps around each pass.
    public private(set) var loop: LoopWeights? = nil
    /// Every hyper-connection has its projections in 8 bits too (`numerics.hyperBits`).
    private(set) var narrowsHyper = false
    public let head: GPUTensor
    let attention: MLAAttention!
    let moe: MoEFFN?
    /// Rope inverse frequencies (general path; MLA keeps its own).
    let invFreq: MTLBuffer?
    /// General path: attention layers whose rope differs from the model's
    /// (Gemma's local layers), by layer index.
    let layerInvFreq: [Int: MTLBuffer]

    /// The rope table and rotary width of an attention layer.
    func rope(layer: Int, spec: AttentionSpec) -> (invFreq: MTLBuffer, dim: Int) {
        (layerInvFreq[layer] ?? invFreq!, spec.rope?.dim ?? arch.rope.dim)
    }
    /// Whether this model runs the general step (`HybridSession.swift`:
    /// attention / DeltaNet layers) rather than the MLA step.
    public var isHybrid: Bool { !arch.isDeepseekShaped }

    /// Refuses (`MetalChickenError.outOfMemory`) a model the Mac has no free
    /// memory for now, whatever holds it.
    /// `loops`: passes of a looped model (nil: its description's). `options`:
    /// the user's choices (`ModelArchitecture.options(directory:)`). `draft`: the
    /// folder of its draft model; the model's own head is then left out.
    public convenience init(directory: URL, context: MetalContext, plan: PartitionPlan = .single, loops: Int? = nil, draft: URL? = nil,
                            options: [String: ModelOption.Value] = [:], memory: SystemMemory = .current) throws {
        let arch = try ModelArchitecture.load(directory: directory, options: options)
        let store = try WeightStore(directory: directory)
        let bytes = store.files.filter { ModelWeights.staysInMemory($0) && !(draft != nil && $0.url.lastPathComponent.hasPrefix("mtp-")) }
            .reduce(try draft.map(BlockDraft.byteCount) ?? 0) { $0 + $1.mappedByteCount }
            + (context.tuning.numerics.int8Hyper ? HyperCodes.byteCount(arch) : 0)
        // A small model needs no session reserve.
        let need = bytes < memory.ignoreBelow ? bytes : bytes + ModelCatalog.sessionReserve
        if let why = memory.shortage(adding: need, waiting: 5) { throw MetalChickenError.outOfMemory(why) }
        try self.init(arch: arch, store: store, context: context, plan: plan, loops: loops, draft: draft)
        if weights.narrowed != nil {        // what it came to
            let all = weights.keptBytes + (blockDraft?.weights.keptBytes ?? 0) + (narrowsHyper ? HyperCodes.byteCount(arch) : 0)
            if let why = memory.shortage(adding: all + need - bytes, waiting: 5) { throw MetalChickenError.outOfMemory(why) }
        }
        weights.memory = memory
        blockDraft?.weights.memory = memory
        self.options = options
    }

    public init(arch: ModelArchitecture, store: WeightStore, context: MetalContext,
                plan: PartitionPlan = .single, loops: Int? = nil, draft: URL? = nil) throws {
        let gaps = arch.unsupportedFeatures
        guard gaps.isEmpty else { throw ConfigError.unsupported(gaps.joined(separator: "; ")) }
        let arch = try arch.unrolled(loops: loops)
        self.arch = arch
        self.plan = plan
        self.context = context
        self.ops = Ops(context: context)
        guard draft == nil || plan.worldSize == 1 else { throw ConfigError.unsupported("a draft model on several nodes") }
        blockDraft = try draft.map { try BlockDraft(directory: $0, for: arch, context: context) }
        overlappingLaunches = context.tuning.performance.overlappingLaunches && arch.layers.contains {
            $0.mixers.contains { if case .gatedDeltaNet = $0.mixer { true } else { false } }
        }
        let w = ModelWeights(store: store, device: context.device)
        if case .hyper = arch.residual, context.tuning.numerics.int8Hyper, context.hasHyperLayout {
            w.narrowsHyper = context
            w.apart = HyperWeights.isProjection
        }
        self.weights = w
        let h = arch.hiddenSize
        let names = arch.names
        let root = names.root(w.contains)
        guard arch.isDeepseekShaped, let mla = arch.mla else {
            // The general path: attention / DeltaNet layers, dense or MoE
            // FFNs, one residual stream (pre-norms) or hyper-connections
            // (Qwen4, with the n-gram embedding and MTP head). Single node
            // only for now.
            guard plan.worldSize == 1 else {
                throw ConfigError.unsupported("\(arch.modelType) on several nodes (partitioning not designed yet)")
            }
            var hyperShape: (streams: Int, rank: Int)? = nil
            if case .hyper(let n, let r) = arch.residual { hyperShape = (n, r) }
            mla = nil
            attention = nil
            embedding = try w.tensor("\(root)\(names.embed).weight", shape: [arch.vocabSize, h])
            if arch.embeddingNorm { embeddingNormWeight = try w.constant("embedding norm (none)", value: 1, count: h) }
            let looped = try arch.loop.map { try LoopLoader(weights: w, root: root, spec: $0, hidden: h) }
            layers = try arch.layers.map { l in
                let p = names.layer(root, l.source ?? l.index)
                let mixers: [Layer.Branch] = try l.mixers.map { b in
                    let mixer: Mixer
                    switch b.mixer {
                    case .mla: throw ConfigError.unsupported("MLA layers on the general path")
                    case .attention(let a):
                        mixer = .attention(try AttentionWeights(weights: w, prefix: "\(p).\(names.attention)", spec: a,
                                                                hidden: h, quantization: arch.quantization,
                                                                fusedQKV: names.fusedQKV,
                                                                normOffset: arch.norm.weightOffset))
                    case .gatedDeltaNet(let d) where d.isProduct:
                        mixer = .deltaProduct(try DeltaProductWeights(weights: w, prefix: "\(p).\(names.linearAttention)",
                                                                      spec: d, hidden: h, quantization: arch.quantization))
                    case .gatedDeltaNet(let d):
                        mixer = .gatedDeltaNet(try DeltaNetWeights(weights: w, prefix: "\(p).\(names.linearAttention)",
                                                                   spec: d, hidden: h, quantization: arch.quantization))
                    case .mamba2(let m):
                        mixer = .mamba2(try Mamba2Weights(weights: w, prefix: "\(p).\(names.mamba)", spec: m, hidden: h,
                                                          quantization: arch.quantization))
                    }
                    return Layer.Branch(mixer: mixer, inputScale: b.inputScale, outputScale: b.outputScale)
                }
                var ffn: FFN? = nil
                switch l.ffn {
                case .dense(let inter):
                    ffn = .dense(try SwiGLUWeights(weights: w, prefix: "\(p).\(names.mlp)", hidden: h, intermediate: inter,
                                               quantization: arch.quantization, names: names, gated: arch.gatedFFN,
                                               bias: arch.mlpBias))
                case .moe(let spec):
                    ffn = .moe(try MoEWeights(weights: w, layer: l.index, spec: spec, hidden: h, plan: plan,
                                              quantization: arch.quantization, prefix: "\(p).\(names.moeBlock)", names: names))
                case nil:
                    break
                }
                if let looped, let k = l.pass {
                    // One block per layer (`unsupportedFeatures`), its norm scaled by the pass.
                    let (norm, condition) = try looped.condition(layer: p, norm: names.inputNorm, pass: k,
                                                                 quantization: arch.quantization)
                    var layer = Layer(index: l.index, mixers: mixers, ffn: ffn, attnNorm: mixers.isEmpty ? nil : norm,
                                      ffnNorm: mixers.isEmpty ? norm : nil, hyper: nil)
                    layer.condition = condition
                    return layer
                }
                guard let (streams, rank) = hyperShape else {
                    // A layer's first block reads `inputNorm` (an FFN-only layer's FFN too).
                    let ffnNormName = mixers.isEmpty ? names.inputNorm : names.ffnNorm
                    // Post placement (OLMo 2): only the blocks' output norms.
                    let pre = arch.norm.placement != .post
                    // Parallel blocks share the mixer's norm (no FFN norm).
                    let ffnNormed = pre && !(arch.parallelBlocks && !mixers.isEmpty)
                    var layer = Layer(index: l.index, mixers: mixers, ffn: ffn,
                                      attnNorm: mixers.isEmpty || !pre ? nil
                                          : try w.tensor("\(p).\(names.inputNorm).weight", shape: [h]),
                                      ffnNorm: ffn == nil || !ffnNormed ? nil
                                          : try w.tensor("\(p).\(ffnNormName).weight", shape: [h]),
                                      hyper: nil)
                    if arch.norm.kind == .layer && arch.norm.bias {
                        if layer.attnNorm != nil { layer.attnNormBias = try w.tensor("\(p).\(names.inputNorm).bias", shape: [h]) }
                        if layer.ffnNorm != nil { layer.ffnNormBias = try w.tensor("\(p).\(ffnNormName).bias", shape: [h]) }
                    }
                    if arch.norm.placement != .pre, let a = names.attnOutNorm, let f = names.ffnOutNorm {
                        layer.attnOutNorm = try w.tensor("\(p).\(a).weight", shape: [h])
                        layer.ffnOutNorm = try w.tensor("\(p).\(f).weight", shape: [h])
                    }
                    return layer
                }
                let pair = HyperPair(
                    attn: try HyperWeights(weights: w, prefix: "\(p).attn_hyper_connection", hidden: h, streams: streams,
                                           rank: rank, inject: true, quantization: arch.quantization),
                    ffn: try HyperWeights(weights: w, prefix: "\(p).mlp_hyper_connection", hidden: h, streams: streams,
                                          rank: rank, inject: true, quantization: arch.quantization))
                return Layer(index: l.index, mixers: mixers, ffn: ffn, attnNorm: nil, ffnNorm: nil, hyper: pair)
            }
            if context.tuning.numerics.linearCodes, context.hasInt8Layout, plan.worldSize == 1 {
                try w.narrow(Self.largeLinears(layers), limit: context.tuning.numerics.linearCodesMB << 20)
            }
            narrowsHyper = hyperShape != nil && layers.allSatisfy { l in l.hyper.map { $0.attn.codes != nil && $0.ffn.codes != nil } ?? false }
            if let (streams, rank) = hyperShape {
                finalMixer = try HyperWeights(weights: w, prefix: "\(root)hyper_connection_mixer", hidden: h,
                                              streams: streams, rank: rank, inject: false, quantization: arch.quantization)
                finalNorm = nil
                // Their BF16 forms were only needed to make those in 8 bits. (The MTP head's reads still take them.)
                for h in layers.flatMap({ [$0.hyper?.attn, $0.hyper?.ffn] }) + [finalMixer] {
                    if let h, h.readsOnlyCodes(ops, hidden: arch.hiddenSize, streams: streams) { w.release(h.down); w.release(h.up) }
                }
                mtp = blockDraft != nil ? nil : try MTPHead.load(weights: w, arch: arch, plan: plan)
                if let g = arch.ngram {
                    let p = "\(root)layers.\(g.layer).ple"
                    ngram = NGram(spec: g, weights: try NGramWeights(weights: w, prefix: p, spec: g, hidden: h,
                                                                    streams: streams),
                                  table: try NGramTable(store: w.store, prefix: p, spec: g))
                } else {
                    ngram = nil
                }
            } else {
                finalMixer = nil
                finalNorm = try w.tensor("\(root)\(names.finalNorm).weight", shape: [h])
                if arch.norm.kind == .layer && arch.norm.bias {
                    finalNormBias = try w.tensor("\(root)\(names.finalNorm).bias", shape: [h])
                }
                mtp = nil
                ngram = nil
            }
            head = arch.tieWordEmbeddings ? embedding
                : try w.linear(names.head(root: root), out: arch.vocabSize, in: h, quantization: arch.quantization)
            moe = try arch.layers.lazy.compactMap { l -> MoESpec? in
                if case .moe(let s) = l.ffn { return s } else { return nil }
            }.first.map { try MoEFFN(spec: $0, hidden: h, tuning: context.tuning) }
            moe?.batchMinTokens = Self.batchedExpertsFrom(layers, context.tuning)
            invFreq = try context.floatBuffer(arch.rope.frequencyTable())
            var tables: [Int: MTLBuffer] = [:], made: [(RopeSpec, MTLBuffer)] = []
            for l in arch.layers {
                guard let a = l.mixers.lazy.compactMap({ b -> AttentionSpec? in
                    if case .attention(let a) = b.mixer { a } else { nil }
                }).first, let r = a.rope, r != arch.rope else { continue }
                if let b = made.first(where: { $0.0 == r })?.1 {
                    tables[l.index] = b
                } else {
                    let b = try context.floatBuffer(r.frequencyTable())
                    made.append((r, b))
                    tables[l.index] = b
                }
            }
            layerInvFreq = tables
            loop = try looped?.loop(quantization: arch.quantization)
            return
        }
        self.mla = mla
        finalMixer = nil
        mtp = nil
        ngram = nil
        invFreq = nil
        layerInvFreq = [:]
        embedding = try w.tensor("\(root)\(names.embed).weight", shape: [arch.vocabSize, h])
        layers = try arch.layers.map { l in
            let p = names.layer(root, l.index)
            let ffn: FFN
            switch l.ffn {
            case .dense(let inter):
                ffn = .dense(try SwiGLUWeights(weights: w, prefix: "\(p).\(names.mlp)", hidden: h, intermediate: inter,
                                               quantization: arch.quantization))
            case .moe(let spec):
                ffn = .moe(try MoEWeights(weights: w, layer: l.index, spec: spec, hidden: h, plan: plan,
                                          quantization: arch.quantization, prefix: "\(p).\(names.moeBlock)", names: names))
            case nil:
                throw ConfigError.unsupported("MLA layers without an FFN")
            }
            return Layer(index: l.index,
                         mixer: .mla(try MLAWeights(weights: w, prefix: "\(p).\(names.attention)", spec: mla, hidden: h)),
                         ffn: ffn,
                         attnNorm: try w.tensor("\(p).\(names.inputNorm).weight", shape: [h]),
                         ffnNorm: try w.tensor("\(p).\(names.ffnNorm).weight", shape: [h]),
                         hyper: nil)
        }
        finalNorm = try w.tensor("\(root)\(names.finalNorm).weight", shape: [h])
        head = arch.tieWordEmbeddings ? embedding
            : try w.linear(names.head(root: root), out: arch.vocabSize, in: h, quantization: arch.quantization)
        attention = try MLAAttention(context: context, spec: mla, rope: arch.rope, eps: arch.rmsNormEps)
        // All MoE layers share one spec in this architecture description.
        moe = try arch.layers.lazy.compactMap { l -> MoESpec? in
            if case .moe(let s) = l.ffn { return s } else { return nil }
        }.first.map { try MoEFFN(spec: $0, hidden: h, tuning: context.tuning) }
        moe?.batchMinTokens = Self.batchedExpertsFrom(layers, context.tuning)
    }

    /// Chunks of at most `maxChunk` tokens (capped at the context; at least
    /// 2 for speculative steps); nil: the chip's `numerics.prefillChunk`.
    /// 1024 by default (2026-12-24, M1 Pro prefill of 2048
    /// tokens): Moonlight 274 -> 290 tok/s and Qwen4 256 -> 264 vs 512; 2048
    /// adds 2-3% more for +0.5-0.8 GB of scratch.
    /// With `batch`, the session runs its steps through that batch (shared
    /// with other sessions; maxChunk, maxWindow and the collective are the
    /// batch's), else through a batch of its own.
    /// `maxWindow`: most steps the session keeps in flight (nil: the
    /// batch's, else 3); each needs a copy of the recurrent state, so
    /// sessions of a batch run one step at a time (`Batch.generateGreedy`)
    /// need only 1. `speculative: false` leaves out the rollback copies and
    /// the MTP cache (`generateSpeculative` and `mtpAcceptance` then throw).
    /// On Qwen4 a copy of the DeltaNet state is 60 MB.
    /// `capacity`: positions to hold at first (nil: maxContext; see `Session.resize`).
    public func makeSession(maxContext: Int, maxChunk: Int? = nil, requestID: Int = 0, maxWindow: Int? = nil,
                            speculative: Bool = true, collective: Collective? = nil,
                            batch: Batch? = nil, capacity: Int? = nil) throws -> Session {
        try Session(model: self, maxContext: maxContext, maxChunk: maxChunk ?? context.tuning.numerics.prefillChunk,
                    requestID: requestID, collective: collective, maxWindow: maxWindow, speculative: speculative, batch: batch,
                    capacity: capacity)
    }
}

/// One sequence being processed: its caches, recurrent state, history and
/// position. Its steps run through `batch` (scratch, step inputs, logits).
/// Work arrives as `StepManifest`s (`run`); `forward` is a convenience that
/// makes the manifest itself. `generateGreedy` pre-queues decode steps with
/// GPU-side sampling.
public final class Session: @unchecked Sendable {
    public let model: Model
    public let batch: Batch
    public let maxContext: Int
    public var maxChunk: Int { batch.maxRows }
    /// The batch's: every session of a step reduces through it.
    public var collective: Collective { batch.collective }
    public let requestID: Int
    /// Most decode steps `generateGreedy` may keep in flight (at most the
    /// batch's, whose input slots they use).
    public let maxWindow: Int
    /// Whether the session can roll back a rejected draft and run the MTP
    /// head (`generateSpeculative`).
    public let speculative: Bool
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
    public internal(set) var lastStats: ExecutionStats {
        get { batch.lastStats }
        set { batch.lastStats = newValue }
    }
    /// Largest number of steps that were in flight at once during the last
    /// `generateGreedy` (diagnostics and tests).
    public private(set) var lastMaxInFlight = 0
    /// Verify steps and accepted drafts of the last `generateSpeculative`.
    public internal(set) var lastSpeculativeStats = SpeculativeStats()
    /// Tests: the MTP head's drafts in the last `generateSpeculative`, by
    /// the index of the token drafted: the token and a hash of the logits
    /// row it came from (the draft vocabulary's part).
    var lastSpeculativeDrafts: [Int: DraftRecord] = [:]
    var recordDrafts = false
    /// Tokens x layers per command buffer, at most: the batch's.
    public var commandBufferTokenLayers: Int {
        get { batch.commandBufferTokenLayers }
        set { batch.commandBufferTokenLayers = newValue }
    }

    // The batch's event chain and scratch (see Batch).
    var event: MTLSharedEvent { batch.event }
    var eventValue: UInt64 {
        get { batch.eventValue }
        set { batch.eventValue = newValue }
    }
    var lastReady: UInt64? {
        get { batch.lastReady }
        set { batch.lastReady = newValue }
    }
    var syncQueue: DispatchQueue { batch.syncQueue }

    let cache: KVCache!
    var attnScratch: MLAScratch! { batch.attnScratch }
    /// Hyper-connection models: streams, caches and slotted recurrent state.
    let hybrid: HybridResources?
    /// What the draft model remembers of the sequence (batches with `useBlockDraft`).
    let blockDraft: BlockDraftCache?
    /// Recurrent-state transitions so far (one per encoded chunk): a chunk
    /// reads slot stateIndex % slots and writes the next one.
    var stateIndex = 0
    /// If set, the next chunk reads its recurrent state from this slot
    /// instead of stateIndex % slots (a rolled-back speculative step).
    var stateFromOverride: Int? = nil
    /// Verify steps of the last `generateSpeculative` encoded before the
    /// step ahead of them had finished (tests).
    var preparedAhead = 0
    var mlpScratch: SwiGLUScratch? { batch.mlpScratch }
    var moeScratch: MoEScratch? { batch.moeScratch }
    var x: MTLBuffer { batch.x }
    var normed: MTLBuffer { batch.normed }
    var attnOut: MTLBuffer { batch.attnOut }
    var ffnOut: MTLBuffer { batch.ffnOut }
    var logits: MTLBuffer { batch.logits }
    func ensureLogitRows(_ rows: Int) throws { try batch.ensureLogitRows(rows) }
    var ids: MTLBuffer { batch.ids }
    var positions: MTLBuffer { batch.positions }
    var slotCount: Int { batch.slotCount }
    /// Positions the caches hold now, at most maxContext: a step's must fit (`resize`).
    public private(set) var capacity: Int
    /// Tokens sampled on the GPU by `generateGreedy`, Int32 [maxContext].
    let generated: MTLBuffer

    init(model: Model, maxContext: Int, maxChunk: Int, requestID: Int, collective: Collective?,
         maxWindow: Int? = nil, speculative: Bool = true, batch: Batch? = nil, capacity: Int? = nil) throws {
        precondition((maxWindow ?? 1) >= 1, "window must be at least 1")
        if let batch {
            precondition((maxWindow ?? 1) <= batch.maxWindow, "window beyond the batch's \(batch.maxWindow)")
            precondition(batch.model === model, "batch of another model")
            precondition(maxContext <= batch.maxContext, "context \(maxContext) beyond the batch's \(batch.maxContext)")
            precondition(collective.map { $0 === batch.collective } ?? true, "the collective is the batch's")
        }
        let b = try batch ?? Batch(model: model, maxRows: min(maxChunk, maxContext), maxContext: maxContext,
                                   maxWindow: maxWindow ?? 3, collective: collective ?? LocalCollective())
        self.batch = b
        self.maxWindow = maxWindow ?? b.maxWindow
        self.speculative = speculative
        self.model = model
        self.requestID = requestID
        self.maxContext = maxContext
        let ctx = model.context, a = model.arch
        let capacity = Self.wholeBlocks(capacity ?? maxContext, maxContext: maxContext)
        self.capacity = capacity
        if model.isHybrid {
            cache = nil
            // Up to maxWindow steps are dropped past a stop: keep one more copy.
            hybrid = try HybridResources(model: model, scratch: b.hybrid!, maxContext: maxContext, capacity: capacity,
                                         slots: self.maxWindow + 1, speculative: speculative)
        } else {
            cache = try KVCache(context: ctx, spec: model.mla, numLayers: a.numLayers, maxPositions: capacity)
            hybrid = nil
        }
        generated = try ctx.floatBuffer(count: maxContext)
        blockDraft = try !speculative || b.blockDraft == nil ? nil
            : BlockDraftCache(context: ctx, spec: model.blockDraft!.spec, maxRows: b.maxRows, maxContext: maxContext,
                              spare: model.blockDraft!.spareRows)
    }

    /// `positions` rounded up to whole key blocks, at most maxContext.
    static func wholeBlocks(_ positions: Int, maxContext: Int) -> Int {
        min(maxContext, AttentionCache.paddedPositions(max(positions, 1)))
    }

    private var caches: [AttentionCache] {
        guard let r = hybrid else { return [] }
        return r.attnCaches.sorted { $0.key < $1.key }.map(\.value) + [r.mtp?.cache].compactMap { $0 }
    }

    /// Bytes of the positional caches for `positions`.
    func cacheBytes(_ positions: Int) -> Int {
        caches.reduce(cache?.byteCount(positions) ?? 0) { $0 + $1.byteCount(positions) }
    }

    /// Makes the caches hold `positions` (rounded up), a layer at a time,
    /// keeping their first `rows` rows. Results do not depend on the size.
    /// Steps encoded before (and not finished) must not be used afterwards.
    func resize(to positions: Int, keeping rows: Int) throws {
        let new = Self.wholeBlocks(positions, maxContext: maxContext)
        guard new != capacity else { return }
        precondition(rows <= min(new, capacity), "rows beyond the cache")
        capacity = min(capacity, new)       // should a layer fail
        try cache.map { c in try autoreleasepool { try c.resize(model.context, to: new, keeping: rows) } }
        for c in caches { try autoreleasepool { try c.resize(model.context, to: new, keeping: rows) } }
        capacity = new
    }

    public func reset() {
        batch.settle()
        position = 0
        stateIndex = 0
        stateFromOverride = nil
        hybrid?.clear(slot: 0)
        blockDraft?.reset()
    }

    func idsSlot(_ s: Int) -> BufferSlice { batch.idsSlot(s) }
    func positionsSlot(_ s: Int) -> BufferSlice { batch.positionsSlot(s) }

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
                : ManifestError.unsupported("\(manifest.entries.count) requests in one step of one session")
        }
        try validate(entry: e)
        return e
    }

    /// Checks one manifest entry against this session's state.
    func validate(entry e: StepManifest.Entry) throws {
        guard !e.tokens.isEmpty else { throw ManifestError.empty }
        guard e.requestID == requestID else { throw ManifestError.wrongRequest(expected: requestID, got: e.requestID) }
        guard e.startPosition == position else {
            throw ManifestError.positionMismatch(requestID: e.requestID, cached: position, manifest: e.startPosition)
        }
        guard position + e.tokens.count <= maxContext else {
            throw EngineError.contextFull(position + e.tokens.count, maxContext)
        }
        precondition(position + e.tokens.count <= capacity, "the session must grow first")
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
    /// `row`: first row of the slot (a step with several sessions).
    func writeInputs(slot: Int, row: Int = 0, tokens: [Int]?, startPosition: Int, count: Int? = nil) {
        let n = tokens?.count ?? count!
        let pp = (positions.contents() + positionsSlot(slot).offset + row * 4).bindMemory(to: Int32.self, capacity: n)
        for i in 0..<n { pp[i] = Int32(startPosition + i) }
        if let tokens {
            let idp = (ids.contents() + idsSlot(slot).offset + row * 4).bindMemory(to: Int32.self, capacity: n)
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

    /// Sampling of the last `rows` logits rows (row j: the token at the
    /// position after its row) into the next step's slot and
    /// generated[outIndex + j].
    struct SampleTarget {
        let nextSlot: Int
        let outIndex: Int
        /// Row of the next step's slot that receives the (first) token.
        var nextRow = 0
        /// nil: greedy (argmax).
        var sampling: SamplingParams? = nil
        var rows = 1
        /// Where the tokens go instead of the next step's slot (e.g. the MTP
        /// head's inputs).
        var nextIDs: BufferSlice? = nil
        /// Log-probabilities of the sampled tokens with this many
        /// alternatives (nil: none), at the batch's results row of each
        /// sampled logits row (`Batch.logprobs(row:top:)`).
        var logprobs: Int? = nil
        /// Allowed ids per sampled row (one bit each, `GrammarMatcher.mask`;
        /// nil: all), or empty for none. Copied into the batch's mask
        /// buffer as the step is encoded: no other step using masks may be
        /// in flight (the scheduler runs one step at a time).
        var masks: [[UInt32]?] = []
    }

    /// This session's part of a step: `tokens` rows from `row` of the step,
    /// at the session's position, its logits from `logitRow`. Takes the
    /// recurrent state slots (and a pending rollback override). `rollback`:
    /// a verify step (`Model.maxVerifyTokens`), which also keeps the
    /// recurrent state, if any, after each token but the last, in copies not
    /// in use (`rollBack` picks one).
    func stepEntry(row: Int = 0, tokens n: Int, headRows: Int, logitRow: Int = 0, sample: SampleTarget?,
                   mid: Int? = nil, rollback: Bool = false) -> Batch.Entry {
        var from = 0, to = 0, mid = mid, mid2: Int? = nil
        let redo = rollback && n > model.midTokens
        if let r = hybrid {
            let copies = r.slots + r.midSlots.count, next = (stateIndex + 1) % r.slots
            from = stateFromOverride ?? stateIndex % r.slots
            // After a rollback the state may be in the slot this step would write.
            to = next != from ? next : (0..<copies).first { $0 != from }!
            stateFromOverride = to == next ? nil : to
            if rollback && model.keepsRecurrentState {
                let free = (0..<copies).filter { $0 != from && $0 != to }
                mid = free[0]
                mid2 = n == 3 && !redo ? free[1] : nil
            }
        } else {
            precondition(mid == nil, "mid states are for hybrid models")
        }
        return Batch.Entry(session: self, row: row, tokens: n, start: position, headRows: headRows,
                           logitRow: logitRow, sample: sample, from: from, to: to, mid: mid, mid2: mid2, redo: redo, decode: rollback)
    }

    /// One chunk of this session alone (see `Batch.buildSegments`).
    func buildSegments(tokens n: Int, slot: Int, startPosition start: Int, headRows: Int,
                       sample: SampleTarget?, mid: Int? = nil) -> [Segment] {
        precondition(start == position, "chunks start at the session position")
        return batch.buildSegments([stepEntry(tokens: n, headRows: headRows, sample: sample, mid: mid)], slot: slot)
    }

    /// A committed step whose GPU work may still be running.
    struct InFlight {
        let buffers: [MTLCommandBuffer]
        let state: GatedRunState
        /// Host actions or all-reduces run beside it.
        let hasSyncs: Bool
        let stats: ExecutionStats
    }

    /// Encodes and commits one chunk of `tokens` positions starting at the
    /// session position, reading ids/positions from `slot`. Advances
    /// `position` immediately; does not wait for the GPU.
    func encodeStep(tokens n: Int, slot: Int, headRows: Int, sample: SampleTarget?,
                    mid: Int? = nil, extra: [Work] = [], idsKnown: Bool = false) throws -> InFlight {
        try batch.encodeStep([stepEntry(tokens: n, headRows: headRows, sample: sample, mid: mid)], slot: slot,
                             extra: extra, idsKnown: idsKnown)
    }

    /// Waits for a committed step and surfaces GPU or collective errors.
    func finish(_ step: InFlight) throws { try batch.finish(step) }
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
        try generate(prompt: prompt, maxNewTokens: maxNewTokens, sampling: nil, stopAtEOS: stopAtEOS,
                     stopTokens: stopTokens, window: window, onToken: onToken)
    }

    /// As `generateGreedy`, sampling each token with `sampling` (nil: greedy)
    /// on the GPU; the tokens depend only on the prompt, the parameters and
    /// the seed (see `SamplingParams`).
    public func generate(prompt: [Int], maxNewTokens: Int, sampling: SamplingParams?, stopAtEOS: Bool = true,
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
                model.readAhead(prompt, range: (start + n)..<min(start + n + maxChunk, prompt.count))
                writeInputs(slot: 0, tokens: Array(prompt[start..<(start + n)]), startPosition: position)
                let step = try encodeStep(tokens: n, slot: 0, headRows: isLast ? 1 : 0,
                                          sample: isLast ? SampleTarget(nextSlot: 1, outIndex: 0, sampling: sampling) : nil)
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
                                          sample: SampleTarget(nextSlot: k + 1, outIndex: k, sampling: sampling))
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
