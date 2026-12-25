import Foundation
import Metal

/// Step scratch of a hyper-connection (Qwen4-style) model, owned by a
/// `Batch`: streams, block outputs and each block's scratch, for `maxRows`
/// rows; the MTP head's stream buffers.
final class HybridScratch: @unchecked Sendable {
    let streams, mixed, blockOut: MTLBuffer
    let hyper: HyperScratch
    let delta: DeltaNetScratch?
    let attn: IndexedAttentionScratch?
    let ngram: NGramScratch?
    let mtpA, mtpB: MTLBuffer?   // [maxRows, streams * hidden]

    init(model m: Model, maxContext: Int, maxRows t: Int) throws {
        let a = m.arch, ctx = m.context, h = a.hiddenSize
        guard case .hyper(let n, let rank) = a.residual else { throw ConfigError.unsupported("hybrid without streams") }
        streams = try ctx.floatBuffer(count: t * n * h)
        mixed = try ctx.floatBuffer(count: t * h)
        blockOut = try ctx.floatBuffer(count: t * h)
        hyper = try HyperScratch(context: ctx, maxTokens: t, hidden: h, streams: n, rank: rank)
        var deltaSpec: GatedDeltaNetSpec? = nil, attnSpec: IndexedAttentionSpec? = nil
        for l in a.layers {
            switch l.mixer {
            case .gatedDeltaNet(let d):
                guard deltaSpec == nil || deltaSpec == d else { throw ConfigError.unsupported("DeltaNet layers of different shapes") }
                deltaSpec = d
            case .indexedAttention(let s):
                guard attnSpec == nil || attnSpec == s else { throw ConfigError.unsupported("attention layers of different shapes") }
                attnSpec = s
            case .mla:
                throw ConfigError.unsupported("MLA layers in a hyper-connection model")
            }
        }
        delta = try deltaSpec.map { try DeltaNetScratch(context: ctx, spec: $0, maxTokens: t) }
        attn = try attnSpec.map { try IndexedAttentionScratch(context: ctx, spec: $0, maxTokens: t, maxPositions: maxContext) }
        ngram = try a.ngram.map { try NGramScratch(context: ctx, spec: $0, maxTokens: t, hidden: h, streams: n) }
        if m.mtp != nil {
            mtpA = try ctx.floatBuffer(count: t * n * h)
            mtpB = try ctx.floatBuffer(count: t * n * h)
        } else {
            mtpA = nil
            mtpB = nil
        }
    }
}

/// Per-session state of a hyper-connection model: attention caches, the
/// recurrent state in `slots` copies (step k reads slot k % slots and
/// writes slot (k + 1) % slots, so decode steps queued past a stop can be
/// dropped without corrupting it), and the token history. Two more copies
/// (`midSlots`) hold the state after the first token of a speculative
/// 2-token step, for rolling back a rejected draft. The batch's scratch is
/// reached through it under the same names.
final class HybridResources: @unchecked Sendable {
    let scratch: HybridScratch
    let slots: Int
    var midSlots: [Int] { [slots, slots + 1] }
    var streams: MTLBuffer { scratch.streams }
    var mixed: MTLBuffer { scratch.mixed }
    var blockOut: MTLBuffer { scratch.blockOut }
    var hyper: HyperScratch { scratch.hyper }
    var delta: DeltaNetScratch? { scratch.delta }
    var attn: IndexedAttentionScratch? { scratch.attn }
    var ngram: NGramScratch? { scratch.ngram }
    let mtp: MTPResources?
    let deltaStates: [Int: DeltaNetState]
    let attnCaches: [Int: IndexedAttentionCache]
    /// N-gram convolution history, one per slot.
    let ngramConv: [MTLBuffer]
    /// Tokens by position (the n-gram hashes look back across chunks).
    let history: UnsafeMutablePointer<Int32>
    let maxContext: Int

    init(model m: Model, scratch: HybridScratch, maxContext: Int, slots: Int) throws {
        let a = m.arch, ctx = m.context, h = a.hiddenSize
        let n = a.residual.streams
        self.scratch = scratch
        self.slots = slots
        self.maxContext = maxContext
        var states: [Int: DeltaNetState] = [:], caches: [Int: IndexedAttentionCache] = [:]
        for l in a.layers {
            switch l.mixer {
            case .gatedDeltaNet(let d): states[l.index] = try DeltaNetState(context: ctx, spec: d, slots: slots + 2)
            case .indexedAttention(let s): caches[l.index] = try IndexedAttentionCache(context: ctx, spec: s, maxPositions: maxContext)
            case .mla: throw ConfigError.unsupported("MLA layers in a hyper-connection model")
            }
        }
        deltaStates = states
        attnCaches = caches
        if let g = a.ngram {
            ngramConv = try (0..<(slots + 2)).map { _ in try ctx.floatBuffer(count: (g.convKernel - 1) * g.convDilation * n * h) }
        } else {
            ngramConv = []
        }
        mtp = try m.mtp.map { try MTPResources(model: m, head: $0, maxContext: maxContext, scratch: scratch) }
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
    func lookupNGrams(slot: Int, start: Int, count n: Int) {
        guard let g = model.ngram, let r = hybrid, let scratch = r.ngram else { return }
        let ids = (self.ids.contents() + idsSlot(slot).offset).bindMemory(to: Int32.self, capacity: n)
        for i in 0..<n { r.history[start + i] = ids[i] }
        let emb = scratch.embedding.contents().bindMemory(to: Float.self, capacity: n * g.spec.embedDim)
        g.table.embed(history: r.history, positions: start..<(start + n), out: emb)
    }

    /// One chunk of a hyper-connection model. Per layer: [n-gram injection],
    /// streams -> mixed -> mixer -> streams, streams -> mixed -> MoE ->
    /// streams. The n-gram rows are looked up on the CPU between the segment
    /// before their layer and the rest (a host action at a sync point).
    /// Recurrent state goes from slot `from` to slot `to`.
    func buildHybridSegments(tokens n: Int, slot: Int, startPosition start: Int, headRows: Int,
                             sample: SampleTarget?, from: Int, to: Int, mid: Int? = nil) -> [Segment] {
        let m = model, a = m.arch, ops = m.ops, h = a.hiddenSize, r = hybrid!, sN = a.residual.streams
        let eps = a.rmsNormEps
        let idsIn = idsSlot(slot), posIn = positionsSlot(slot)
        let streams = BufferSlice(r.streams), mixed = BufferSlice(r.mixed), y = BufferSlice(r.blockOut)
        var segs: [Segment] = []
        var cur = Segment(label: "embed", startsLayer: true)
        cur.add("embed") { enc in
            try ops.embedding(enc, table: m.embedding, ids: idsIn, out: BufferSlice(self.x), tokens: n)
            try ops.hyperExpand(enc, x: BufferSlice(self.x), streams: streams, tokens: n, hidden: h, count: sN)
        }
        for layer in m.layers {
            if let g = m.ngram, g.spec.layer == layer.index {
                cur.host = { [unowned self] in self.lookupNGrams(slot: slot, start: start, count: n) }
                segs.append(cur)
                cur = Segment(label: "layer \(layer.index) n-gram", startsLayer: layer.index != m.layers.first!.index)
                cur.add("n-gram inject", bytes: g.weights.byteCount) { enc in
                    try ops.ngramInject(enc, w: g.weights, spec: g.spec, streams: streams, tokens: n, hidden: h, count: sN,
                                        eps: eps, convIn: BufferSlice(r.ngramConv[from]),
                                        convOut: BufferSlice(r.ngramConv[to]), scratch: r.ngram!)
                }
            } else if layer.index != m.layers.first!.index {
                segs.append(cur)
                cur = Segment(label: "layer \(layer.index)", startsLayer: true)
            }
            let hp = layer.hyper!
            cur.add("hyper read", bytes: hp.attn.byteCount) { enc in
                try ops.hyperRead(enc, w: hp.attn, streams: streams, mixed: mixed, tokens: n, hidden: h, count: sN,
                                  eps: eps, scratch: r.hyper)
            }
            switch layer.mixer {
            case .gatedDeltaNet(let w):
                cur.add("DeltaNet", bytes: w.byteCount) { enc in
                    try ops.deltaNet(enc, w: w, x: mixed, out: y, tokens: n, state: r.deltaStates[layer.index]!,
                                     from: from, to: to, eps: eps, scratch: r.delta!, mid: mid)
                }
            case .indexedAttention(let w):
                cur.add("attention", bytes: w.byteCount) { enc in
                    try ops.indexedAttention(enc, w: w, x: mixed, out: y, tokens: n, start: start, positions: posIn,
                                             invFreq: m.invFreq!, ropeDim: a.rope.dim, cache: r.attnCaches[layer.index]!,
                                             eps: eps, scratch: r.attn!)
                }
            case .mla:
                cur.add("unsupported") { _ in throw ConfigError.unsupported("MLA layer in a hyper-connection model") }
            }
            cur.add("hyper write") { enc in
                try ops.hyperWrite(enc, streams: streams, y: y, tokens: n, hidden: h, count: sN, scratch: r.hyper)
            }
            cur.add("hyper read", bytes: hp.ffn.byteCount) { enc in
                try ops.hyperRead(enc, w: hp.ffn, streams: streams, mixed: mixed, tokens: n, hidden: h, count: sN,
                                  eps: eps, scratch: r.hyper)
            }
            if case .moe(let w) = layer.ffn {
                cur.add("MoE", bytes: w.bytesRead(tokens: n)) { enc in
                    try m.moe!.encode(enc, ops: ops, weights: w, x: mixed, out: y, tokens: n, scratch: self.moeScratch!)
                }
            } else {
                cur.add("unsupported") { _ in throw ConfigError.unsupported("dense FFN in a hybrid model") }
            }
            cur.add("hyper write") { enc in
                try ops.hyperWrite(enc, streams: streams, y: y, tokens: n, hidden: h, count: sN, scratch: r.hyper)
            }
        }
        if headRows > 0 {
            let first = n - headRows, v = a.vocabSize
            cur.add("head", bytes: m.head.byteCount + m.finalMixer!.byteCount) { enc in
                try ops.hyperRead(enc, w: m.finalMixer!, streams: BufferSlice(r.streams, offset: first * sN * h * 4),
                                  mixed: BufferSlice(self.normed), tokens: headRows, hidden: h, count: sN, eps: eps,
                                  scratch: r.hyper)
                try ops.linear(enc, x: BufferSlice(self.normed), weight: m.head, out: BufferSlice(self.logits), rows: headRows)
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
}
