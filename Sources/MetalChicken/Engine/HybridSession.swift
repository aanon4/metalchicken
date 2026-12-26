import Foundation
import Metal

/// Step scratch of a hyper-connection (Qwen4-style) model, owned by a
/// `Batch`: streams, block outputs and each block's scratch, for `maxRows`
/// rows; the MTP head's stream buffers.
final class HybridScratch: @unchecked Sendable {
    let streams, mixed, blockOut: MTLBuffer
    let hyper: HyperScratch
    let delta: DeltaNetScratch?
    let attn: AttentionScratch?
    let ngram: NGramScratch?
    let mtpA, mtpB: MTLBuffer?   // [maxRows, streams * hidden]

    init(model m: Model, maxContext: Int, maxRows t: Int) throws {
        let a = m.arch, ctx = m.context, h = a.hiddenSize
        guard case .hyper(let n, let rank) = a.residual else { throw ConfigError.unsupported("hybrid without streams") }
        streams = try ctx.floatBuffer(count: t * n * h)
        mixed = try ctx.floatBuffer(count: t * h)
        blockOut = try ctx.floatBuffer(count: t * h)
        hyper = try HyperScratch(context: ctx, maxTokens: t, hidden: h, streams: n, rank: rank)
        var deltaSpec: GatedDeltaNetSpec? = nil, attnSpec: AttentionSpec? = nil
        for l in a.layers {
            switch l.mixer {
            case .gatedDeltaNet(let d):
                guard deltaSpec == nil || deltaSpec == d else { throw ConfigError.unsupported("DeltaNet layers of different shapes") }
                deltaSpec = d
            case .attention(let s):
                guard attnSpec == nil || attnSpec == s else { throw ConfigError.unsupported("attention layers of different shapes") }
                attnSpec = s
            case .mla:
                throw ConfigError.unsupported("MLA layers in a hyper-connection model")
            }
        }
        delta = try deltaSpec.map { try DeltaNetScratch(context: ctx, spec: $0, maxTokens: t) }
        attn = try attnSpec.map { try AttentionScratch(context: ctx, spec: $0, maxTokens: t, maxPositions: maxContext) }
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
/// (`midSlots`, only for speculative sessions) hold the state after the
/// first token of a speculative 2-token step, for rolling back a rejected
/// draft; those sessions also get the MTP head's cache. The batch's scratch is
/// reached through it under the same names.
final class HybridResources: @unchecked Sendable {
    let scratch: HybridScratch
    let slots: Int
    let midSlots: [Int]
    var streams: MTLBuffer { scratch.streams }
    var mixed: MTLBuffer { scratch.mixed }
    var blockOut: MTLBuffer { scratch.blockOut }
    var hyper: HyperScratch { scratch.hyper }
    var delta: DeltaNetScratch? { scratch.delta }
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

    init(model m: Model, scratch: HybridScratch, maxContext: Int, slots: Int, speculative: Bool) throws {
        let a = m.arch, ctx = m.context, h = a.hiddenSize
        let n = a.residual.streams
        self.scratch = scratch
        self.slots = slots
        midSlots = speculative ? [slots, slots + 1] : []
        let copies = slots + midSlots.count
        self.maxContext = maxContext
        var states: [Int: DeltaNetState] = [:], caches: [Int: AttentionCache] = [:]
        for l in a.layers {
            switch l.mixer {
            case .gatedDeltaNet(let d): states[l.index] = try DeltaNetState(context: ctx, spec: d, slots: copies)
            case .attention(let s): caches[l.index] = try AttentionCache(context: ctx, spec: s, maxPositions: maxContext)
            case .mla: throw ConfigError.unsupported("MLA layers in a hyper-connection model")
            }
        }
        deltaStates = states
        attnCaches = caches
        if let g = a.ngram {
            ngramConv = try (0..<copies).map { _ in try ctx.floatBuffer(count: (g.convKernel - 1) * g.convDilation * n * h) }
        } else {
            ngramConv = []
        }
        mtp = try (speculative ? m.mtp : nil).map { try MTPResources(model: m, head: $0, maxContext: maxContext, scratch: scratch) }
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
    /// One chunk of a hyper-connection model. Per layer: [n-gram injection],
    /// streams -> mixed -> mixer -> streams, streams -> mixed -> MoE ->
    /// streams. The n-gram rows are looked up on the CPU between the segment
    /// before their layer and the rest (a host action at a sync point).
    /// Recurrent state goes from slot `from` to slot `to`.
    /// Each entry's recurrent state goes from its slot `from` to `to`.
    func buildHybridSegments(_ es: [Entry], slot: Int) -> [Session.Segment] {
        let m = model, a = m.arch, ops = m.ops, h = a.hiddenSize, r = hybrid!, sN = a.residual.streams
        let eps = a.rmsNormEps
        // The model's norms; DeltaNet's gated norm is plain RMS (eps only).
        let norm = a.norm
        let n = es.reduce(0) { $0 + $1.tokens }
        let runs = runs(es)
        let idsIn = idsSlot(slot), posIn = positionsSlot(slot)
        let streams = BufferSlice(r.streams), mixed = BufferSlice(r.mixed), y = BufferSlice(r.blockOut)
        func streamRows(_ row: Int) -> BufferSlice { BufferSlice(r.streams, offset: row * sN * h * 4) }
        func rows(_ b: BufferSlice, _ row: Int) -> BufferSlice { b.advanced(byBytes: row * h * 4) }
        var segs: [Session.Segment] = []
        var cur = Session.Segment(label: "embed", startsLayer: true)
        cur.add("embed") { enc in
            try ops.embedding(enc, table: m.embedding, ids: idsIn, out: BufferSlice(self.x), tokens: n)
            try ops.hyperExpand(enc, x: BufferSlice(self.x), streams: streams, tokens: n, hidden: h, count: sN)
        }
        for layer in m.layers {
            if let g = m.ngram, g.spec.layer == layer.index {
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
                        try run.ops.ngramInject(enc, w: g.weights, spec: g.spec, streams: streamRows(run.row0),
                                                tokens: run.tokens, hidden: h, count: sN, norm: norm, sequences: sequences,
                                                embeddingRow: run.row0, scratch: r.ngram!)
                    }
                }
            } else if layer.index != m.layers.first!.index {
                segs.append(cur)
                cur = Session.Segment(label: "layer \(layer.index)", startsLayer: true)
            }
            let hp = layer.hyper!
            cur.add("hyper read", bytes: hp.attn.byteCount * runs.count) { enc in
                for run in runs {
                    try run.ops.hyperRead(enc, w: hp.attn, streams: streamRows(run.row0), mixed: rows(mixed, run.row0),
                                          tokens: run.tokens, hidden: h, count: sN, norm: norm, scratch: r.hyper,
                                          injectRow: run.row0)
                }
            }
            switch layer.mixer {
            case .gatedDeltaNet(let w):
                cur.add("DeltaNet", bytes: w.byteCount * runs.count) { enc in
                    for run in runs {
                        let sequences = run.entries.map {
                            Ops.DeltaNetSequence(row: $0.row, tokens: $0.tokens,
                                                 state: $0.session.hybrid!.deltaStates[layer.index]!,
                                                 from: $0.from, to: $0.to, mid: $0.mid)
                        }
                        try run.ops.deltaNet(enc, w: w, x: rows(mixed, run.row0), out: rows(y, run.row0), tokens: run.tokens,
                                             sequences: sequences, eps: eps, scratch: r.delta!)
                    }
                }
            case .attention(let w):
                cur.add("attention", bytes: w.byteCount * runs.count) { enc in
                    for run in runs {
                        let sequences = run.entries.map {
                            Ops.AttentionSequence(row: $0.row, tokens: $0.tokens, start: $0.start,
                                                  cache: $0.session.hybrid!.attnCaches[layer.index]!)
                        }
                        try run.ops.attention(enc, w: w, x: rows(mixed, run.row0), out: rows(y, run.row0),
                                                     tokens: run.tokens, sequences: sequences,
                                                     positions: posIn.advanced(byBytes: run.row0 * 4), invFreq: m.invFreq!,
                                                     ropeDim: a.rope.dim, norm: norm, scratch: r.attn!)
                    }
                }
            case .mla:
                cur.add("unsupported") { _ in throw ConfigError.unsupported("MLA layer in a hyper-connection model") }
            }
            cur.add("hyper write") { enc in
                try ops.hyperWrite(enc, streams: streams, y: y, tokens: n, hidden: h, count: sN, scratch: r.hyper)
            }
            cur.add("hyper read", bytes: hp.ffn.byteCount * runs.count) { enc in
                for run in runs {
                    try run.ops.hyperRead(enc, w: hp.ffn, streams: streamRows(run.row0), mixed: rows(mixed, run.row0),
                                          tokens: run.tokens, hidden: h, count: sN, norm: norm, scratch: r.hyper,
                                          injectRow: run.row0)
                }
            }
            if case .moe(let w) = layer.ffn {
                cur.add("MoE", bytes: runs.reduce(0) { $0 + w.bytesRead(tokens: $1.tokens) }) { enc in
                    for run in runs {
                        try m.moe!.encode(enc, ops: run.ops, weights: w, x: rows(mixed, run.row0), out: rows(y, run.row0),
                                          tokens: run.tokens, scratch: self.moeScratch!)
                    }
                }
            } else {
                cur.add("unsupported") { _ in throw ConfigError.unsupported("dense FFN in a hybrid model") }
            }
            cur.add("hyper write") { enc in
                try ops.hyperWrite(enc, streams: streams, y: y, tokens: n, hidden: h, count: sN, scratch: r.hyper)
            }
        }
        let headRows = es.reduce(0) { $0 + $1.headRows }
        if headRows > 0 {
            cur.add("head", bytes: m.head.byteCount + m.finalMixer!.byteCount) { enc in
                // Each entry's head rows, reduced into consecutive rows of normed.
                for e in es where e.headRows > 0 {
                    try ops.hyperRead(enc, w: m.finalMixer!, streams: streamRows(e.row + e.tokens - e.headRows),
                                      mixed: rows(BufferSlice(self.normed), e.logitRow), tokens: e.headRows, hidden: h,
                                      count: sN, norm: norm, scratch: r.hyper)
                }
                try self.encodeHead(enc, es)
                try self.encodeSamples(enc, es)
            }
        }
        segs.append(cur)
        return segs
    }
}
