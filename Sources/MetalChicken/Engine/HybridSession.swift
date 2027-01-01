import Foundation
import Metal

/// Step scratch of a general-path model (attention / DeltaNet layers, one
/// residual stream or hyper-connections), owned by a `Batch`: streams
/// (hyper-connections; a single stream lives in the batch's `x`), block
/// inputs and outputs and each block's scratch, for `maxRows` rows; the
/// MTP head's stream buffers.
final class HybridScratch: @unchecked Sendable {
    let streams, mixed, blockOut: MTLBuffer
    /// The streams in BF16, where prompt chunks' reads run in 8 bits (`Ops.takesInt8Hyper`): then `streams` hold
    /// such a run's rows only while something else needs them.
    let streams16: MTLBuffer?
    /// Layers with several or scaled mixers (Falcon-H1): a branch's scaled
    /// input and its output before the sum; nil when no layer needs them.
    let branchIn, branchOut: MTLBuffer?
    let hyper: HyperScratch?
    let delta: DeltaNetScratch?
    let mamba: Mamba2Scratch?
    let product: DeltaProductScratch?
    let loop: LoopScratch?
    let attn: AttentionScratch?
    let ngram: NGramScratch?
    let mtpA, mtpB: MTLBuffer?   // [maxRows, streams * hidden]
    /// `mixed` as split rows (`Ops.InputRows`), where linears may read them (tests unset it).
    var inputSplit: Ops.SplitRows?
    let hidden, streamCount: Int
    private(set) var normOffset: Float = 0
    /// Recurrence inputs of a step's first rows, by layer (`Batch.keepInputs`).
    var kept: [Int: Ops.RecurrentInputs] = [:]
    var keptNGram: MTLBuffer? = nil

    /// `pool`: for the scratch of the blocks; its other users are planned.
    init(model m: Model, maxContext: Int, maxRows t: Int, pool: ScratchPool) throws {
        let a = m.arch, ctx = m.context, h = a.hiddenSize
        let n = a.residual.streams
        (hidden, streamCount, normOffset) = (h, n, a.norm.weightOffset)
        mixed = try ctx.floatBuffer(count: t * h)
        blockOut = try ctx.floatBuffer(count: t * h)
        let tile = Ops.tensorLinearTile
        inputSplit = m.ops.linearKernels == .tensor && h % tile == 0
            ? try Ops.SplitRows(ctx, rows: t + Ops.tensorTileRows, inDim: h) : nil   // the last rows' tile reads whole
        let hyperOf: ((BufferSource) throws -> HyperScratch)?
        if case .hyper(_, let rank) = a.residual {
            streams = try ctx.floatBuffer(count: t * n * h)
            streams16 = m.narrowsHyper ? try ctx.floatBuffer(count: (t * n * h + 1) / 2) : nil
            hyperOf = { try HyperScratch(context: ctx, maxTokens: t, hidden: h, streams: n, rank: rank, from: $0) }
        } else {
            streams = try ctx.floatBuffer(count: 1)
            streams16 = nil
            hyperOf = nil
        }
        let branched = a.parallelBlocks || a.layers.contains { l in
            l.mixers.count > 1 || l.mixers.contains { $0.inputScale != nil || $0.outputScale != nil }
        }
        branchIn = branched ? try ctx.floatBuffer(count: t * h) : nil
        branchOut = branched ? try ctx.floatBuffer(count: t * h) : nil
        var deltaSpec: GatedDeltaNetSpec? = nil, attnSpec: AttentionSpec? = nil, mambaSpec: Mamba2Spec? = nil
        for l in a.layers { for b in l.mixers {
            switch b.mixer {
            case .mamba2(let m):
                guard mambaSpec == nil || mambaSpec == m else { throw ConfigError.unsupported("Mamba2 layers of different shapes") }
                mambaSpec = m
            case .gatedDeltaNet(let d):
                guard deltaSpec == nil || deltaSpec == d else { throw ConfigError.unsupported("DeltaNet layers of different shapes") }
                deltaSpec = d
            case .attention(var s):
                // Layers may differ in their window and rope (each block runs
                // its own spec); the shared scratch needs only the shapes.
                s.slidingWindow = nil
                s.rope = nil
                guard attnSpec == nil || attnSpec == s else { throw ConfigError.unsupported("attention layers of different shapes") }
                attnSpec = s
            case .mla:
                throw ConfigError.unsupported("MLA layers on the general path")
            }
        } }
        loop = try a.loop.map { try LoopScratch(context: ctx, spec: $0, hidden: h, maxTokens: t) }   // kept from layer to layer
        let productOf = deltaSpec.flatMap { d in !d.isProduct ? nil : { (b: BufferSource) in try DeltaProductScratch(context: ctx, spec: d, maxTokens: t, from: b) } }
        let deltaOf = deltaSpec.flatMap { d in d.isProduct ? nil : { (b: BufferSource) in try DeltaNetScratch(context: ctx, spec: d, maxTokens: t, from: b) } }
        let mambaOf = mambaSpec.map { s in { (b: BufferSource) in try Mamba2Scratch(context: ctx, spec: s, maxTokens: t, from: b) } }
        let attnOf = attnSpec.map { s in { (b: BufferSource) in try AttentionScratch(context: ctx, spec: s, maxTokens: t, maxPositions: maxContext, from: b) } }
        let ngramOf = a.ngram.map { g in { (b: BufferSource) in try NGramScratch(context: ctx, spec: g, maxTokens: t, hidden: h, streams: n, from: b) } }
        try hyperOf.map { try pool.plan($0) }
        try productOf.map { try pool.plan($0) }
        try deltaOf.map { try pool.plan($0) }
        try mambaOf.map { try pool.plan($0) }
        try attnOf.map { try pool.plan($0) }
        try ngramOf.map { try pool.plan($0) }
        hyper = try hyperOf.map { try pool.make($0) }
        product = try productOf.map { try pool.make($0) }
        delta = try deltaOf.map { try pool.make($0) }
        mamba = try mambaOf.map { try pool.make($0) }
        attn = try attnOf.map { try pool.make($0) }
        ngram = try ngramOf.map { try pool.make($0) }
        if m.mtp != nil {
            mtpA = try ctx.floatBuffer(count: t * n * h)
            mtpB = try ctx.floatBuffer(count: t * n * h)
        } else {
            mtpA = nil
            mtpB = nil
        }
    }
}

/// Per-session state of a general-path model: attention caches, the
/// recurrent state in `slots` copies (step k reads slot k % slots and
/// writes slot (k + 1) % slots, so decode steps queued past a stop can be
/// dropped without corrupting it), and the token history. Two more copies
/// (`midSlots`, only for speculative sessions) hold the state after the
/// first token(s) of a speculative step, for rolling back rejected drafts
/// (a 3-token step uses all four copies: `Session.stepEntry(rollback:)`);
/// those sessions also get the MTP head's cache. The batch's scratch is
/// reached through it under the same names.
final class HybridResources: @unchecked Sendable {
    let scratch: HybridScratch
    let slots: Int
    let midSlots: [Int]
    var streams: MTLBuffer { scratch.streams }
    var mixed: MTLBuffer { scratch.mixed }
    var blockOut: MTLBuffer { scratch.blockOut }
    /// Hyper-connection models only.
    var hyper: HyperScratch { scratch.hyper! }
    var delta: DeltaNetScratch? { scratch.delta }
    var mamba: Mamba2Scratch? { scratch.mamba }
    var attn: AttentionScratch? { scratch.attn }
    var ngram: NGramScratch? { scratch.ngram }
    let mtp: MTPResources?
    let deltaStates: [Int: DeltaNetState]
    let attnCaches: [Int: AttentionCache]
    /// N-gram convolution history, one per slot.
    let ngramConv: [MTLBuffer]
    /// Tokens by position (the n-gram hashes look back across chunks).
    let history: UnsafeMutablePointer<Int32>
    let maxContext: Int

    /// `capacity`: positions the caches hold at first (`Session.resize`).
    init(model m: Model, scratch: HybridScratch, maxContext: Int, capacity: Int, slots: Int, speculative: Bool) throws {
        let a = m.arch, ctx = m.context, h = a.hiddenSize
        let n = a.residual.streams
        self.scratch = scratch
        self.slots = slots
        midSlots = speculative ? [slots, slots + 1] : []
        let copies = slots + midSlots.count
        self.maxContext = maxContext
        var states: [Int: DeltaNetState] = [:], caches: [Int: AttentionCache] = [:]
        let attention = Dictionary(uniqueKeysWithValues: m.attentionWeights.map { ($0.layer, $0.weights) })
        // Keyed by layer: a layer has at most one recurrent mixer and one
        // attention mixer (`unsupportedFeatures`).
        for l in a.layers { for b in l.mixers {
            switch b.mixer {
            case .gatedDeltaNet(let d): states[l.index] = try DeltaNetState(context: ctx, spec: d, slots: copies)
            case .mamba2(let m): states[l.index] = try DeltaNetState(context: ctx, spec: m, slots: copies)
            case .attention(let s):
                let format = attention[l.index].flatMap { w in scratch.attn.map { m.ops.cacheFormat(w, scratch: $0) } } ?? .floats
                caches[l.index] = try AttentionCache(context: ctx, spec: s, maxPositions: capacity, format: format)
            case .mla: throw ConfigError.unsupported("MLA layers on the general path")
            }
        } }
        deltaStates = states
        attnCaches = caches
        if let g = a.ngram {
            ngramConv = try (0..<copies).map { _ in try ctx.floatBuffer(count: (g.convKernel - 1) * g.convDilation * n * h) }
        } else {
            ngramConv = []
        }
        mtp = try (speculative ? m.mtp : nil).map { try MTPResources(model: m, head: $0, capacity: capacity, scratch: scratch) }
        history = .allocate(capacity: max(maxContext, 1))
        history.initialize(repeating: 0, count: max(maxContext, 1))
        for s in 0..<slots { clear(slot: s) }
    }

    deinit { history.deallocate() }

    /// Zeroes the recurrent state in `slot` (the start of a sequence).
    func clear(slot: Int) {
        for s in deltaStates.values { s.clear(slot: slot) }
        if slot < ngramConv.count { memset(ngramConv[slot].contents(), 0, ngramConv[slot].length) }
    }
}

extension Session {
    /// Looks up the n-gram rows of a chunk on the CPU, once its token ids
    /// are final (they may come from the GPU sampler of the previous step).
    /// Records the chunk's ids in the n-gram history and returns its part
    /// of the step's lookup (embedding rows from `row`).
    func ngramLookup(slot: Int, row: Int, start: Int, count n: Int) -> NGramTable.Lookup? {
        guard let g = model.ngram, let r = hybrid, let scratch = r.ngram else { return nil }
        let ids = (self.ids.contents() + idsSlot(slot).offset + row * 4).bindMemory(to: Int32.self, capacity: n)
        for i in 0..<n { r.history[start + i] = ids[i] }
        let emb = scratch.embedding.contents().bindMemory(to: Float.self, capacity: (row + n) * g.spec.embedDim)
        return NGramTable.Lookup(history: r.history, positions: start..<(start + n), out: emb + row * g.spec.embedDim)
    }
}

extension Batch {
    /// One chunk of a general-path model. Per layer: [n-gram injection],
    /// mixer, FFN, each between a read of the residual and a write back:
    /// with hyper-connections streams -> mixed (hyper read) and the block
    /// output into every stream (hyper write); with one stream the pending
    /// block output is added to x by the norm before the next block (as
    /// the MLA step). The n-gram rows are looked up on the CPU between the
    /// segment before their layer and the rest (a host action at a sync
    /// point). Each entry's recurrent state goes from its slot `from` to `to`.
    func buildHybridSegments(_ es: [Entry], slot: Int) -> [Session.Segment] {
        let m = model, a = m.arch, ops = m.ops, h = a.hiddenSize, r = hybrid!, sN = a.residual.streams
        let eps = a.rmsNormEps
        // The model's norms; DeltaNet's gated norm is plain RMS (eps only).
        let norm = a.norm
        let hyperModel = r.hyper != nil
        let n = es.reduce(0) { $0 + $1.tokens }
        let runs = runs(es)
        let idsIn = idsSlot(slot), posIn = positionsSlot(slot)
        let streams = BufferSlice(r.streams), mixed = BufferSlice(r.mixed), y = BufferSlice(r.blockOut)
        let x = BufferSlice(self.x)
        func streamRows(_ row: Int) -> BufferSlice { BufferSlice(r.streams, offset: row * sN * h * 4) }
        func rows(_ b: BufferSlice, _ row: Int) -> BufferSlice { b.advanced(byBytes: row * h * 4) }
        // Runs whose reads are in 8 bits: their streams are in BF16 between the blocks.
        func narrow(_ run: Run) -> Bool {
            guard m.narrowsHyper, let w = m.layers.first?.hyper?.attn else { return false }
            return run.ops.takesInt8Hyper(w, rows: run.tokens, hidden: h, streams: sN)
        }
        func narrowRows(_ row: Int) -> BufferSlice { BufferSlice(r.streams16!, offset: row * sN * h * 2) }
        func toNarrow(_ enc: MTLComputeCommandEncoder, _ runs: [Run]) throws {
            for run in runs where narrow(run) { try ops.narrowStreams(enc, streamRows(run.row0), to: narrowRows(run.row0), count: run.tokens * sN * h) }
        }
        func toWide(_ enc: MTLComputeCommandEncoder, _ runs: [Run]) throws {
            for run in runs where narrow(run) { try ops.widenStreams(enc, narrowRows(run.row0), to: streamRows(run.row0), count: run.tokens * sN * h) }
        }
        var segs: [Session.Segment] = []
        var cur = Session.Segment(label: "embed", startsLayer: true)
        cur.add("embed") { enc in
            try ops.embedding(enc, table: m.embedding, ids: idsIn, out: x, tokens: n)
            if let s = a.embeddingScale { try ops.scale(enc, x: x, by: s, count: n * h) }
            if let w = m.embeddingNormWeight { try ops.rmsNorm(enc, x: x, weight: w, out: x, rows: n, eps: eps) }
            if hyperModel {
                for run in runs {
                    try ops.hyperExpand(enc, x: rows(x, run.row0), streams: narrow(run) ? narrowRows(run.row0) : streamRows(run.row0),
                                        tokens: run.tokens, hidden: h, count: sN, narrow: narrow(run))
                }
            }
        }
        // The rows the blocks still run on: all, until the last layer's FFN,
        // which only has to give the head its rows (`headRuns`).
        var live = runs, spans = [0..<n]
        // Whether y holds a block output not yet added to x (one stream),
        // or not yet written into the streams (hyper-connections).
        var pending = false
        // Its last run's is still that run's experts' rows (`expertSum`).
        var pendingSum: MoEWeights? = nil
        // After it `streams` hold every live row, the last block's output included: but for narrow runs if
        // `onlyWide`, whose streams and block output stay as they are.
        func flushStreams(onlyWide: Bool = false) {
            guard hyperModel, pending || live.contains(where: narrow) else { return }
            precondition(onlyWide || pendingSum == nil, "a block output in pieces that no read takes")
            let runs = onlyWide ? live.filter { !narrow($0) } : live
            let spans = !pending ? [] : onlyWide ? runs.map { $0.row0..<($0.row0 + $0.tokens) } : spans
            if onlyWide, spans.isEmpty { return }
            pending = false
            cur.add("hyper write") { enc in
                try toWide(enc, runs)
                for s in spans {
                    try ops.hyperWrite(enc, streams: streamRows(s.lowerBound), y: rows(y, s.lowerBound), tokens: s.count, hidden: h,
                                       count: sN, scratch: r.hyper!, injectRow: s.lowerBound)
                }
            }
        }
        // The block input in `mixed`: a hyper read, or x (+ pending) normed.
        let layerNorm = norm.kind == .layer
        func read(_ hp: HyperWeights?, _ w: GPUTensor?, bias: GPUTensor? = nil, onlySplit: @escaping (Ops, Int) -> Bool = { _, _ in false }) {
            let runs = live, spans = spans
            if let hp {
                let write = pending ? y : nil, last = runs.last!.row0, sum = pendingSum
                pending = false
                pendingSum = nil
                cur.add("hyper read", bytes: hp.byteCount * runs.count) { enc in
                    for run in runs {
                        if narrow(run) {
                            try run.ops.int8HyperRead(enc, w: hp, streams: narrowRows(run.row0), mixed: rows(mixed, run.row0), rows: run.tokens,
                                                      hidden: h, streams: sN, norm: norm, scratch: r.hyper!, injectRow: run.row0,
                                                      write: write.map { rows($0, run.row0) },
                                                      sum: run.row0 == last ? sum.map { try m.moe!.sum($0, m.context, scratch: self.moeScratch!) } : nil,
                                                      split: r.hyperSplit(run, hp, onlySplit: onlySplit))
                            continue
                        }
                        try run.ops.hyperRead(enc, w: hp, streams: streamRows(run.row0), mixed: rows(mixed, run.row0),
                                              tokens: run.tokens, hidden: h, count: sN, norm: norm, scratch: r.hyper!,
                                              injectRow: run.row0, write: write.map { rows($0, run.row0) },
                                              split: r.hyperSplit(run, hp, onlySplit: onlySplit))
                    }
                }
            } else if let w {
                let delta = pending ? y : nil
                cur.add("norm") { enc in
                    for s in spans {
                        let at = s.lowerBound
                        try ops.residualNorm(enc, x: rows(x, at), delta: delta.map { rows($0, at) }, weight: w, out: rows(mixed, at),
                                             rows: s.count, eps: eps, offset: norm.weightOffset, layerNorm: layerNorm, bias: bias)
                    }
                }
            } else {
                // Post placement (OLMo 2): no norm before the block; x itself.
                let delta = pending ? y : nil
                cur.add("residual") { enc in
                    for s in spans {
                        let at = s.lowerBound, x = rows(x, at)
                        if let delta { try ops.add(enc, x, rows(delta, at), out: x, count: s.count * h) }
                        try ops.copy(enc, x, to: rows(mixed, at), count: s.count * h)
                    }
                }
            }
        }
        // The block output in y (normed first with the sandwich placement), into the residual.
        func write(_ outNorm: GPUTensor? = nil) {
            let spans = spans
            if let outNorm {
                cur.add("norm") { enc in
                    for s in spans {
                        let y = rows(y, s.lowerBound)
                        try ops.normRows(enc, x: y, weight: outNorm, out: y, rows: s.count, dim: h, eps: norm.afterEps,
                                         offset: norm.weightOffset)
                    }
                }
            }
            if let s = a.residualScale {   // Granite: the block output times residual_multiplier
                cur.add("residual scale") { enc in
                    for r in spans { try ops.scale(enc, x: rows(y, r.lowerBound), by: s, count: r.count * h) }
                }
            }
            pending = true   // the next read writes it
        }
        // Rows a draft model reads, once `read` has brought the residual up to date (`layer`: the block's; at a block's start).
        // `flushed`: `flushStreams` did, so `streams` are newer than `streams16`.
        func capture(_ source: BlockDraftSpec.Source, _ layer: Int, flushed: Bool = false) {
            guard draftReads(source, layer: layer) else { return }
            cur.add("draft rows") { enc in
                if source == .residual, !flushed { try toWide(enc, runs) }
                try self.captureForDraft(enc, source, layer: layer, x: source == .mixerInput ? mixed : hyperModel ? streams : x,
                                         streams: source == .mixerInput ? 1 : sN, rows: n)
            }
        }
        // Whether the next thing after a layer is the next one's hyper read, over the same rows.
        func readsNext(_ layer: Model.Layer) -> Bool {
            guard let i = m.layers.firstIndex(where: { $0.index == layer.index }), i + 1 < m.layers.count, m.loop == nil else { return false }
            let next = m.layers[i + 1]
            return !next.mixers.isEmpty && next.hyper != nil && (m.ngram?.spec.layer != next.index || m.ngram?.weights.codes != nil)
        }
        for layer in m.layers {
            let parallel = a.parallelBlocks && !layer.mixers.isEmpty && layer.ffn != nil
            if let g = m.ngram, g.spec.layer == layer.index {
                let inNarrow = g.weights.codes != nil                  // narrow runs' streams stay so
                let write = pending ? y : nil, sum = pendingSum, last = live.last!.row0
                flushStreams(onlyWide: inNarrow)
                (pending, pendingSum) = (false, nil)
                cur.host = {
                    g.table.embed(es.compactMap {
                        $0.session.ngramLookup(slot: slot, row: $0.row, start: $0.start, count: $0.tokens)
                    })
                }
                segs.append(cur)
                cur = Session.Segment(label: "layer \(layer.index) n-gram",
                                      startsLayer: layer.index != m.layers.first!.index)
                cur.add("n-gram inject", bytes: g.weights.byteCount * runs.count) { enc in
                    for run in runs {
                        let sequences = run.entries.map {
                            Ops.NGramSequence(row: $0.row, tokens: $0.tokens,
                                              convIn: BufferSlice($0.session.hybrid!.ngramConv[$0.from]),
                                              convOut: BufferSlice($0.session.hybrid!.ngramConv[$0.to]))
                        }
                        if inNarrow, narrow(run) {
                            precondition(!run.keeps, "a prompt chunk whose inputs are kept")
                            try run.ops.int8NGramInject(enc, w: g.weights, spec: g.spec, streams: narrowRows(run.row0), rows: run.tokens, hidden: h,
                                                        count: sN, norm: norm, sequences: sequences, embeddingRow: run.row0, scratch: r.ngram!,
                                                        logits: BufferSlice(r.hyper!.inject, offset: run.row0 * sN * 4), write: write.map { rows($0, run.row0) },
                                                        sum: run.row0 == last ? sum.map { try m.moe!.sum($0, m.context, scratch: self.moeScratch!) } : nil)
                            continue
                        }
                        try run.ops.ngramInject(enc, w: g.weights, spec: g.spec, streams: streamRows(run.row0),
                                                tokens: run.tokens, hidden: h, count: sN, norm: norm, sequences: sequences,
                                                embeddingRow: run.row0, scratch: r.ngram!,
                                                keep: !run.keeps ? nil : BufferSlice(r.keptNGram!, offset: run.row0 * sN * h * 4))
                    }
                    if !inNarrow { try toNarrow(enc, runs) }
                }
            } else if layer.index != m.layers.first!.index {
                segs.append(cur)
                cur = Session.Segment(label: "layer \(layer.index)", startsLayer: true)
            }
            let loopRuns = runs.map { (ops: $0.ops, row0: $0.row0, rows: $0.tokens) }
            // Looped models: the pending output joins x, then a pass begins or ends.
            func loopStep(_ label: String, bytes: Int = 0, _ step: @escaping (MTLComputeCommandEncoder) throws -> Void) {
                let delta = pending ? y : nil
                pending = false
                cur.add(label, bytes: bytes) { enc in
                    if let delta { try ops.add(enc, x, delta, out: x, count: n * h) }
                    try step(enc)
                }
            }
            let pass = m.loop.flatMap { l in (0..<l.spec.count).first { l.layers($0).contains(layer.index) } }
            if let l = m.loop, let k = pass, l.layers(k).first == layer.index {
                loopStep("loop entry") { enc in
                    try ops.loopEnter(enc, w: l, pass: k, x: x, rows: n, hidden: h, eps: eps, scratch: r.loop!)
                }
            }
            func condition() {
                guard let c = layer.condition else { return }
                cur.add("conditioning", bytes: totalBytes([c.adapter?.down, c.adapter?.up]) * runs.count) { enc in
                    try ops.conditionInput(enc, c, u: mixed, runs: loopRuns, hidden: h, scratch: r.loop!)
                }
            }
            func conditionOutput() {
                guard let c = layer.condition else { return }
                cur.add("conditioning") { enc in try ops.scaleColumns(enc, x: y, by: c.outputScale, cols: h, count: n * h) }
            }
            // The rows of a block's input, which `hp` (its hyper read) may have split already.
            func split(_ run: Run, _ hp: HyperWeights?) -> Ops.InputRows? {
                r.inputRows(run.ops, row: run.row0, rows: run.tokens, hp)
            }
            // One mixer, reading `input` and writing `output` (rows of the step).
            func addMixer(_ mixer: Model.Mixer, input: BufferSlice, output: BufferSlice) {
                func keep(_ run: Run) -> Ops.RecurrentInputs? {
                    guard run.keeps, var k = r.kept[layer.index] else { return nil }
                    k.row = run.row0
                    return k
                }
                switch mixer {
                case .gatedDeltaNet(let w):
                    cur.add("DeltaNet", bytes: w.byteCount * runs.count) { enc in
                        for run in runs {
                            let sequences = run.entries.map {
                                Ops.DeltaNetSequence(row: $0.row, tokens: $0.tokens,
                                                     state: $0.session.hybrid!.deltaStates[layer.index]!,
                                                     from: $0.from, to: $0.to, mid: $0.redo ? nil : $0.mid, mid2: $0.mid2)
                            }
                            try run.ops.deltaNet(enc, w: w, x: rows(input, run.row0), out: rows(output, run.row0), tokens: run.tokens,
                                                 sequences: sequences, eps: eps, scratch: r.delta!, keep: keep(run),
                                                 input: split(run, layer.hyper?.attn))
                        }
                    }
                case .deltaProduct(let w):
                    cur.add("DeltaProduct", bytes: w.byteCount * runs.count) { enc in
                        for run in runs {
                            let sequences = run.entries.map {
                                Ops.DeltaNetSequence(row: $0.row, tokens: $0.tokens,
                                                     state: $0.session.hybrid!.deltaStates[layer.index]!,
                                                     from: $0.from, to: $0.to, mid: $0.redo ? nil : $0.mid, mid2: $0.mid2)
                            }
                            try run.ops.deltaProduct(enc, w: w, x: rows(input, run.row0), out: rows(output, run.row0),
                                                     tokens: run.tokens, sequences: sequences, eps: eps, scratch: r.product!,
                                                     keep: keep(run), input: split(run, nil))
                        }
                    }
                case .mamba2(let w):
                    cur.add("Mamba2", bytes: w.byteCount * runs.count) { enc in
                        for run in runs {
                            let sequences = run.entries.map {
                                Ops.DeltaNetSequence(row: $0.row, tokens: $0.tokens,
                                                     state: $0.session.hybrid!.deltaStates[layer.index]!,
                                                     from: $0.from, to: $0.to, mid: $0.redo ? nil : $0.mid, mid2: $0.mid2)
                            }
                            try run.ops.mamba2(enc, w: w, x: rows(input, run.row0), out: rows(output, run.row0), tokens: run.tokens,
                                               sequences: sequences, scratch: r.mamba!, keep: keep(run))
                        }
                    }
                case .attention(let w):
                    cur.add("attention", bytes: w.byteCount * runs.count) { enc in
                        for run in runs {
                            let sequences = run.entries.map {
                                Ops.AttentionSequence(row: $0.row, tokens: $0.tokens, start: $0.start,
                                                      cache: $0.session.hybrid!.attnCaches[layer.index]!,
                                                      context: $0.session.maxContext)
                            }
                            let rope = m.rope(layer: layer.index, spec: w.spec)
                            try run.ops.attention(enc, w: w, x: rows(input, run.row0), out: rows(output, run.row0),
                                                  tokens: run.tokens, sequences: sequences,
                                                  positions: posIn.advanced(byBytes: run.row0 * 4), invFreq: rope.invFreq,
                                                  ropeDim: rope.dim, norm: norm, scratch: r.attn!,
                                                  input: split(run, layer.hyper?.attn))
                        }
                    }
                case .mla:
                    cur.add("unsupported") { _ in throw ConfigError.unsupported("MLA layer on the general path") }
                }
            }
            if !layer.mixers.isEmpty {
                let whole = draftReads(.mixerInput, layer: layer.index)
                read(layer.hyper?.attn, layer.attnNorm, bias: layer.attnNormBias) { !whole && layer.mixers[0].mixer.readsOnlySplit($0, rows: $1) }
                capture(.residual, layer.index)
                capture(.mixerInput, layer.index)
                condition()
                if layer.mixers.count == 1, layer.mixers[0].inputScale == nil, layer.mixers[0].outputScale == nil {
                    addMixer(layer.mixers[0].mixer, input: mixed, output: y)
                } else {
                    // Several or scaled mixers (Falcon-H1): each reads the
                    // normed input (scaled into branchIn), its output scaled,
                    // the outputs summed in order into y.
                    let bIn = BufferSlice(r.branchIn!), bOut = BufferSlice(r.branchOut!)
                    for (i, b) in layer.mixers.enumerated() {
                        var input = mixed
                        if let s = b.inputScale {
                            cur.add("mixer input scale") { enc in
                                try ops.copy(enc, mixed, to: bIn, count: n * h)
                                try ops.scale(enc, x: bIn, by: s, count: n * h)
                            }
                            input = bIn
                        }
                        let output = i == 0 ? y : bOut
                        addMixer(b.mixer, input: input, output: output)
                        if let s = b.outputScale {
                            cur.add("mixer output scale") { enc in try ops.scale(enc, x: output, by: s, count: n * h) }
                        }
                        if i > 0 {
                            cur.add("mixer sum") { enc in try ops.add(enc, y, bOut, out: y, count: n * h) }
                        }
                    }
                }
                conditionOutput()
                if !parallel { write(layer.attnOutNorm) }
            }
            if layer.index == m.layers.last!.index, layer.ffn != nil, !parallel, m.loop == nil, let few = headRuns(es, runs) {
                live = few
                spans = few.map { $0.row0..<($0.row0 + $0.tokens) }
            }
            if let ffn = layer.ffn, !live.isEmpty {
                let runs = live
                // Parallel blocks: the FFN reads the mixer's input (still in
                // `mixed`) into branchOut, then joins the mixer's output in y.
                if !parallel {
                    read(layer.hyper?.ffn, layer.ffnNorm, bias: layer.ffnNormBias) { ops, rows in
                        if case .moe(let w) = ffn { m.moe!.readsOnlySplit(w, ops, tokens: rows) } else { false }
                    }
                    if layer.mixers.isEmpty { capture(.residual, layer.index) }
                }
                condition()
                let ffnOut = parallel ? BufferSlice(r.branchOut!) : y
                switch ffn {
                case .moe(let w):
                    // The next layer's read adds up the last run's experts itself, if it is in 8 bits.
                    let leaves = !parallel && layer.ffnOutNorm == nil && a.residualScale == nil && layer.condition == nil && narrow(runs.last!)
                        && readsNext(layer) && m.moe!.leavesSum(w, runs.last!.ops, tokens: runs.last!.tokens)
                    if leaves { pendingSum = w }
                    cur.add("MoE", bytes: runs.reduce(0) { $0 + w.bytesRead(tokens: $1.tokens) }) { enc in
                        for run in runs {
                            try m.moe!.encode(enc, ops: run.ops, weights: w, x: rows(mixed, run.row0), out: rows(ffnOut, run.row0),
                                              tokens: run.tokens, scratch: self.moeScratch!,
                                              input: split(run, layer.hyper?.ffn), leavesSum: leaves && run.row0 == runs.last!.row0)
                        }
                    }
                case .dense(let w):
                    cur.add("MLP", bytes: w.byteCount * runs.count) { enc in
                        for run in runs {
                            try run.ops.swiGLUMLP(enc, weights: w, x: rows(mixed, run.row0), out: rows(ffnOut, run.row0),
                                                  rows: run.tokens, scratch: self.mlpScratch!,
                                                  intermediate: m.plan.intermediate(w.intermediate),
                                                  activation: a.activation, gateScale: a.mlpGateScale,
                                                  outputScale: a.mlpOutputScale, input: split(run, layer.hyper?.ffn))
                        }
                    }
                }
                if parallel {
                    cur.add("parallel sum") { enc in try ops.add(enc, y, ffnOut, out: y, count: n * h) }
                }
                conditionOutput()
                write(layer.ffnOutNorm)
            }
            if let l = m.loop, let k = pass, l.layers(k).last == layer.index {
                loopStep("loop exit", bytes: l.update.byteCount * runs.count) { enc in
                    try ops.loopLeave(enc, w: l, pass: k, x: x, runs: loopRuns, hidden: h, scratch: r.loop!)
                }
            }
        }
        flushStreams()
        if draftReadsLastOutput {
            if pending {
                pending = false
                cur.add("residual") { enc in try ops.add(enc, x, y, out: x, count: n * h) }
            }
            capture(.residual, m.layers.count, flushed: true)
        }
        let headRows = es.reduce(0) { $0 + $1.headRows }
        if headRows > 0 {
            let delta = pending ? y : nil
            cur.add("head", bytes: m.head.byteCount + (m.finalMixer?.byteCount ?? 0)) { enc in
                // Each entry's head rows, reduced (hyper-connections) or added
                // and normed (one stream) into consecutive rows of normed.
                // Entries whose rows follow each other (decode) go together,
                // as long as their rows add up to the same kind of kernels.
                var spans: [(first: Int, logitRow: Int, rows: Int, kind: Ops.LinearClass)] = []
                for e in es where e.headRows > 0 {
                    let first = e.row + e.tokens - e.headRows, kind = self.linearClass(e, rows: e.headRows)
                    if let s = spans.last, s.first + s.rows == first, s.kind == kind,
                       kind == .perRow || ops.linearClass(rows: s.rows + e.headRows) == kind {
                        spans[spans.count - 1].rows += e.headRows
                    } else {
                        spans.append((first, e.logitRow, e.headRows, kind))
                    }
                }
                for (first, logitRow, headRows, kind) in spans {
                    let ops = self.headOps(kind, rows: headRows)
                    let out = rows(BufferSlice(self.normed), logitRow)
                    if let mixer = m.finalMixer {
                        try ops.hyperRead(enc, w: mixer, streams: streamRows(first), mixed: out, tokens: headRows,
                                          hidden: h, count: sN, norm: norm, scratch: r.hyper!)
                    } else {
                        try ops.residualNorm(enc, x: rows(x, first), delta: delta.map { rows($0, first) },
                                             weight: m.finalNorm, out: out, rows: headRows, eps: eps,
                                             offset: norm.finalOffset, layerNorm: layerNorm, bias: m.finalNormBias)
                    }
                }
                try self.encodeHead(enc, es, power: m.finalMixer?.rowPower(offset: norm.weightOffset, hidden: h) ?? 0)
                try self.encodeSamples(enc, es)
            }
        }
        segs.append(cur)
        return segs
    }
}
