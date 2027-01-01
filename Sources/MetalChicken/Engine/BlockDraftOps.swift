import Foundation
import Metal

/// Buffers of a batch for its block draft: the rows read from the main model
/// in a step, and a pass over the blocks of all drafting sessions.
final class BlockDraftScratch: @unchecked Sendable {
    let maxRows: Int
    /// The rows read, side by side [maxRows, reads, hidden].
    let read: MTLBuffer
    let context: MTLBuffer      // [maxRows, hidden]
    let keys, values: [MTLBuffer]   // a layer's new keys and values, before rounding
    private(set) var pass: Pass? = nil

    init(context c: MetalContext, draft d: BlockDraft, maxRows t: Int) throws {
        let s = d.spec, row = s.attention.numKVHeads * s.attention.headDim
        maxRows = t
        read = try c.floatBuffer(count: t * s.reads.count * s.hidden)
        context = try c.floatBuffer(count: t * s.hidden)
        keys = try (0..<s.layers).map { _ in try c.floatBuffer(count: t * row) }
        values = try (0..<s.layers).map { _ in try c.floatBuffer(count: t * row) }
    }

    /// Buffers for blocks of `blocks` sessions at once.
    final class Pass: @unchecked Sendable {
        let blocks: Int
        let ids, positions: MTLBuffer               // [rows]
        let x, normed, mixed, out, dynamic: MTLBuffer
        let keysValues: MTLBuffer                   // the keys of every row, then the values
        let attention: AttentionScratch
        let mlp: SwiGLUScratch
        let hidden: MTLBuffer                       // the rows of the guesses after the last norm
        let logits, maxima, projected: MTLBuffer
        /// Where the blocks' rows lie in each layer's caches (`BlockDraftTables`), and the steps they follow.
        let sequences, targets, follow: MTLBuffer
        /// Ids scored.
        let vocabulary: Int

        init(context c: MetalContext, draft d: BlockDraft, blocks n: Int, positions capacity: Int, vocabulary v: Int) throws {
            let s = d.spec, rows = n * s.blockSize
            (blocks, vocabulary) = (n, v)
            ids = try c.floatBuffer(count: rows)
            positions = try c.floatBuffer(count: rows)
            func hidden() throws -> MTLBuffer { try c.floatBuffer(count: rows * s.hidden) }
            (x, normed, mixed, out, self.hidden) = (try hidden(), try hidden(), try hidden(), try hidden(), try hidden())
            dynamic = try c.floatBuffer(count: rows * 2 * s.convTaps * s.hidden / max(s.convGroup, 1))
            keysValues = try c.floatBuffer(count: 2 * rows * s.attention.numKVHeads * s.attention.headDim)
            attention = try AttentionScratch(context: c, spec: s.attention, maxTokens: rows, maxPositions: capacity, splitTokens: rows)
            mlp = try SwiGLUScratch(context: c, maxTokens: rows, intermediate: s.intermediate)
            logits = try c.floatBuffer(count: rows * v)
            maxima = try c.floatBuffer(count: rows * ((v + Ops.draftMaximaBlock - 1) / Ops.draftMaximaBlock))
            projected = try c.floatBuffer(count: rows * max(s.selectorRank, 1))
            sequences = try c.floatBuffer(count: s.layers * rows * MemoryLayout<Ops.QSASequence>.stride / 4)
            targets = try c.floatBuffer(count: s.layers * 2 * n * MemoryLayout<Ops.ScatterTarget>.stride / 4)
            follow = try c.floatBuffer(count: n * MemoryLayout<Ops.DraftFollow>.stride / 4)
        }
    }

    /// The buffers for at least `blocks` sessions.
    func pass(_ c: MetalContext, draft d: BlockDraft, blocks n: Int, positions: Int, vocabulary: Int) throws -> Pass {
        if let p = pass, p.blocks >= n, p.vocabulary == vocabulary { return p }
        let p = try Pass(context: c, draft: d, blocks: n, positions: positions, vocabulary: vocabulary)
        pass = p
        return p
    }
}

extension Ops {
    /// Ids per block of `draftMaxima` (= kDraftMaximaBlock).
    static let draftMaximaBlock = 128

    /// Copies `rows` rows (the mean of `streams` side by side) to column `column` of the draft's rows of `width`.
    func draftCapture(_ enc: MTLComputeCommandEncoder, x: BufferSlice, streams: Int, out: BufferSlice, column: Int, width: Int, rows: Int, hidden h: Int) throws {
        struct Params { var rows, hidden, streams, outStride: UInt32 }
        let p = try pipeline("draft_capture")
        enc.setComputePipelineState(p)
        bind(enc, x, 0); bind(enc, out.advanced(byBytes: column * 4), 1)
        set(enc, Params(rows: UInt32(rows), hidden: UInt32(h), streams: UInt32(streams), outStride: UInt32(width)), index: 2)
        grid(enc, p, h / 4, rows)
    }

    private func draftConv(_ enc: MTLComputeCommandEncoder, _ c: BlockDraft.Conv, x: BufferSlice, dynamic: BufferSlice, out: BufferSlice, stage: Int, add: Bool,
                           rows: Int, spec s: BlockDraftSpec) throws {
        struct Params { var rows, hidden, taps, group, block, stage, add: UInt32 }
        let p = try pipeline("draft_conv")
        enc.setComputePipelineState(p)
        for (i, b) in [x, c.base.slice, dynamic, out].enumerated() { bind(enc, b, i) }
        set(enc, Params(rows: UInt32(rows), hidden: UInt32(s.hidden), taps: UInt32(s.convTaps), group: UInt32(s.convGroup), block: UInt32(s.blockSize),
                        stage: UInt32(stage), add: add ? 1 : 0), index: 4)
        grid(enc, p, s.hidden / 4, rows)
    }

    /// One session's tokens of a step, as a draft's context: `start`: their first position.
    struct DraftTokens {
        let row, tokens, start: Int
        let cache: BlockDraftCache
    }

    /// The keys and values of `n` rows read from the main model, into each session's cache.
    /// `positions`: every row's.
    func draftContext(_ enc: MTLComputeCommandEncoder, _ d: BlockDraft, sessions: [DraftTokens], rows n: Int, positions: BufferSlice,
                      scratch s: BlockDraftScratch) throws {
        guard !sessions.isEmpty else { return }
        let spec = d.spec, a = spec.attention, h = spec.hidden, kvh = a.numKVHeads, hd = a.headDim, row = kvh * hd
        let x = BufferSlice(s.context)
        try linear(enc, x: BufferSlice(s.read), weight: d.fc, out: x, rows: n)
        try rmsNorm(enc, x: x, weight: d.contextNorm, out: x, rows: n, eps: spec.normEps)
        // All linears here read the same rows.
        let split = try inputSplit(enc, InputRows(split: try splitRows(rows: n, inDim: h), ready: false), x: x, rows: n,
                                   for: d.layers.flatMap { [$0.attention.k, $0.attention.v] })
        func store(_ x: BufferSlice, _ to: @escaping (AttentionCache) -> MTLBuffer, _ layer: Int) -> LaunchStep {
            { try self.scatterRows(enc, x, width: row, rows: n, targets: sessions.map {
                let c = $0.cache.layers[layer]
                return ($0.row, $0.tokens, BufferSlice(to(c), offset: ($0.start - $0.cache.base) * c.keyRowBytes))
            }) }
        }
        let ready = try decodeRows(enc, x: x, rows: n, for: d.layers.flatMap { [$0.attention.k, $0.attention.v] })
        var lanes: [[LaunchStep]] = []
        for (i, l) in d.layers.enumerated() {
            let k = BufferSlice(s.keys[i]), v = BufferSlice(s.values[i])
            func bias(_ b: GPUTensor?, _ x: BufferSlice) -> [LaunchStep] { b.map { b in [{ try self.addBias(enc, x: x, bias: b, rows: n) }] } ?? [] }
            lanes.append([
                { try self.linear(enc, x: x, weight: l.attention.k, out: k, rows: n, split: split, ready: ready) },
            ] + bias(l.attention.kBias, k) + [
                { try self.normRows(enc, x: k, weight: l.attention.kNorm!, out: k, rows: n * kvh, dim: hd, eps: spec.normEps, offset: 0) },
                { try self.ropeHalf(enc, x: k, positions: positions, invFreq: d.invFreq, rows: n, heads: kvh, headStride: hd, dim: hd, rowStride: row,
                                    attnFactor: Float(a.rope!.attentionFactor)) },
                store(k, { $0.keys }, i),
            ])
            lanes.append([{ try self.linear(enc, x: x, weight: l.attention.v, out: v, rows: n, split: split, ready: ready) }] + bias(l.attention.vBias, v) + [store(v, { $0.values }, i)])
        }
        try enc.launchLanes(lanes)
    }

    /// A block after a step whose results are not known yet (= DraftFollow, block_draft.h).
    struct DraftFollow {
        var generated: UInt64
        var row, tokens, start, base, verify: UInt32
        var pad: UInt32 = 0
    }

    /// Writes where each block's rows lie in the caches: its first `rows[b]` rows after the cache's first.
    func draftTables(_ d: BlockDraft, blocks: [DraftTokens], rows: [Int], scratch s: BlockDraftScratch.Pass) {
        let causal = d.spec.causal, size = d.spec.blockSize, n = blocks.count, all = n * size
        let sequences = s.sequences.contents().assumingMemoryBound(to: QSASequence.self)
        let targets = s.targets.contents().assumingMemoryBound(to: ScatterTarget.self)
        for l in 0..<d.spec.layers {
            for (i, b) in blocks.enumerated() {
                let c = b.cache.layers[l]
                for (part, buffer) in [c.keys, c.values].enumerated() {
                    targets[(2 * l + part) * n + i] = ScatterTarget(dst: buffer.gpuAddress + UInt64(rows[i] * c.keyRowBytes),
                                                                   srcRow: UInt32(part * all + b.row), rows: UInt32(size))
                }
                // A causal row looks back from its own position, else every row from the block's last.
                let each = causal ? 1 : size
                for j in 0..<each {
                    sequences[(l * n + i) * each + j] = QSASequence(
                        keys: c.keys.gpuAddress, values: c.values.gpuAddress, selected: c.keys.gpuAddress, row0: UInt32(b.row + j),
                        tokens: UInt32(causal ? size : 1), startPos: UInt32(rows[i] + (causal ? 0 : size - 1)), groups: 1, hasIndexer: 0, pad: 0)
                }
            }
        }
    }

    /// Finds where the blocks start once the step before has sampled (`checked`: its ids) and fills in the ids, the positions and the tables.
    func draftFollow(_ enc: MTLComputeCommandEncoder, _ d: BlockDraft, sessions: [Session], checked: BufferSlice, scratch s: BlockDraftScratch.Pass) throws {
        struct Params { var block, mask, layers, blocks, sequences, rowBytes: UInt32 }
        let spec = d.spec, p = try pipeline("draft_follow")
        enc.setComputePipelineState(p)
        for (i, b) in [s.follow, checked.buffer, s.ids, s.positions, s.sequences, s.targets].enumerated() {
            enc.setBuffer(b, offset: i == 1 ? checked.offset : 0, index: i)
        }
        for x in sessions { enc.useResource(x.generated, usage: .read) }
        set(enc, Params(block: UInt32(spec.blockSize), mask: UInt32(spec.maskToken), layers: UInt32(spec.layers), blocks: UInt32(sessions.count),
                        sequences: UInt32(spec.causal ? 1 : spec.blockSize), rowBytes: UInt32(sessions[0].blockDraft!.layers[0].keyRowBytes)), index: 6)
        grid(enc, p, sessions.count)
    }

    /// Runs `blocks` blocks (ids, positions and tables in `s`; a block's `start`: the last it may have): the rows of the guesses
    /// after the last norm, their logits, the logits' maxima by blocks of ids and their selector rows.
    /// Block b's guess j is row b * blockSize + j. The blocks' own keys and values lie in the caches past their context,
    /// where the next step writes its tokens'.
    func draftBlocks(_ enc: MTLComputeCommandEncoder, _ d: BlockDraft, model m: Model, blocks: [DraftTokens], scratch s: BlockDraftScratch.Pass) throws {
        let spec = d.spec, h = spec.hidden, rows = blocks.count * spec.blockSize, eps = spec.normEps
        let x = BufferSlice(s.x), normed = BufferSlice(s.normed), out = BufferSlice(s.out), dynamic = BufferSlice(s.dynamic)
        try embedding(enc, table: m.embedding, ids: BufferSlice(s.ids), out: x, tokens: rows)
        func around(_ c: BlockDraft.Conv?, norm: GPUTensor, _ block: (BufferSlice) throws -> Void) throws {
            try rmsNorm(enc, x: x, weight: norm, out: normed, rows: rows, eps: eps)
            guard let c else {
                try block(normed)
                return try add(enc, x, out, out: x, count: rows * h)
            }
            try linear(enc, x: normed, weight: c.projection, out: dynamic, rows: rows)
            try draftConv(enc, c, x: normed, dynamic: dynamic, out: BufferSlice(s.mixed), stage: 0, add: false, rows: rows, spec: spec)
            try block(BufferSlice(s.mixed))
            try draftConv(enc, c, x: out, dynamic: dynamic, out: x, stage: 1, add: true, rows: rows, spec: spec)
        }
        for (i, l) in d.layers.enumerated() {
            try around(l.attentionConv, norm: l.attentionNorm) { x in
                try draftAttention(enc, d, l.attention, layer: i, x: x, out: out, blocks: blocks, rows: rows, scratch: s)
            }
            try around(l.mlpConv, norm: l.mlpNorm) { x in
                try swiGLUMLP(enc, weights: l.mlp, x: x, out: out, rows: rows, scratch: s.mlp)
            }
        }
        // Every row but the first, which holds a token known already.
        let v = s.vocabulary, n = rows - 1, hidden = BufferSlice(s.hidden, offset: h * 4), logits = BufferSlice(s.logits, offset: v * 4)
        try rmsNorm(enc, x: x.advanced(byBytes: h * 4), weight: d.norm, out: hidden, rows: n, eps: eps)
        let head = v == m.head.shape[0] ? m.head : m.head.rows(0..<v)
        let ready = try decodeRows(enc, x: hidden, rows: n, for: [head, d.selector?.projection])
        var lanes: [[LaunchStep]] = [[{ try self.linear(enc, x: hidden, weight: head, out: logits, rows: n, split: nil, ready: ready) }]]
        if let f = m.arch.logitScale { lanes[0].append { try self.scale(enc, x: logits, by: f, count: n * v) } }
        if let c = m.arch.finalLogitSoftcap { lanes[0].append { try self.softcap(enc, x: logits, cap: c, count: n * v) } }
        let maxima = BufferSlice(s.maxima, offset: (v + Self.draftMaximaBlock - 1) / Self.draftMaximaBlock * 4)
        lanes[0].append { try self.draftMaxima(enc, logits: logits, out: maxima, rows: n, vocabulary: v) }
        if let sel = d.selector {
            lanes.append([{ try self.linear(enc, x: hidden, weight: sel.projection, out: BufferSlice(s.projected, offset: spec.selectorRank * 4), rows: n, split: nil, ready: ready) }])
        }
        try enc.launchLanes(lanes)
    }

    /// The largest of every `draftMaximaBlock` logits of each row.
    func draftMaxima(_ enc: MTLComputeCommandEncoder, logits: BufferSlice, out: BufferSlice, rows: Int, vocabulary v: Int) throws {
        struct Params { var rows, vocab: UInt32 }
        let p = try pipeline("draft_maxima")
        enc.setComputePipelineState(p)
        bind(enc, logits, 0); bind(enc, out, 1)
        set(enc, Params(rows: UInt32(rows), vocab: UInt32(v)), index: 2)
        grid(enc, p, (v + Self.draftMaximaBlock - 1) / Self.draftMaximaBlock, rows)
    }

    private func draftAttention(_ enc: MTLComputeCommandEncoder, _ d: BlockDraft, _ w: AttentionWeights, layer: Int, x: BufferSlice, out: BufferSlice,
                                blocks: [DraftTokens], rows: Int, scratch s: BlockDraftScratch.Pass) throws {
        let spec = d.spec, a = spec.attention, hd = a.headDim, row = a.numKVHeads * hd, t = s.attention
        // Raw q and k in halves of qg.
        let qRaw = BufferSlice(t.qg), kRaw = BufferSlice(t.qg, offset: rows * a.numHeads * hd * 4)
        let k = BufferSlice(s.keysValues), v = BufferSlice(s.keysValues, offset: rows * row * 4)
        try linears(enc, x: x, [(w.q, qRaw), (w.k, kRaw), (w.v, v)], rows: rows)
        for (b, x) in [(w.qBias, qRaw), (w.kBias, kRaw), (w.vBias, v)] { if let b { try addBias(enc, x: x, bias: b, rows: rows) } }
        try headNormRope(enc, q: qRaw, qOut: BufferSlice(t.q), qInStride: hd, qHeads: a.numHeads, k: kRaw, kOut: k, kHeads: a.numKVHeads,
                         qNorm: w.qNorm, kNorm: w.kNorm, rows: rows, headDim: hd, eps: spec.normEps, offset: 0, positions: BufferSlice(s.positions),
                         invFreq: d.invFreq, ropeDim: hd, attnFactor: Float(a.rope!.attentionFactor), interleaved: false, longFrom: nil)
        let caches = blocks.map { $0.cache.layers[layer] }
        try scatterRows(enc, k, width: row, rows: 2 * rows,
                        table: BufferSlice(s.targets, offset: layer * 2 * blocks.count * MemoryLayout<ScatterTarget>.stride), count: 2 * blocks.count,
                        into: caches.flatMap { [$0.keys, $0.values] })
        // What the table says (`draftTables`), as far as the launch must know it.
        let each = spec.causal ? 1 : spec.blockSize
        let sequences = blocks.flatMap { b in
            (0..<each).map { AttentionSequence(row: b.row + $0, tokens: b.tokens / each, start: b.start - b.cache.base + (spec.causal ? 0 : b.tokens - 1),
                                               cache: b.cache.layers[layer]) }
        }
        try qsaAttentionMulti(enc, sequences: sequences, selections: sequences.map { _ in (1, 0) }, rows: rows, spec: a, scratch: t,
                              table: BufferSlice(s.sequences, offset: layer * sequences.count * MemoryLayout<QSASequence>.stride))
        try linear(enc, x: BufferSlice(t.out), weight: w.o, out: out, rows: rows)
        if let b = w.oBias { try addBias(enc, x: out, bias: b, rows: rows) }
    }
}
