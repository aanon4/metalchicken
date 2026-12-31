import Foundation
import Metal

/// The MTP head over several sessions' rows of a step (speculative decoding
/// in batched steps). Its rows are the entries' rows side by side in their
/// order ("head rows", counted from 0, apart from the main step's rows);
/// per entry, row i is position start + i: the hidden streams of the main
/// step's row `row + i` and the next token from `mtpIDs` row i. Entries
/// that draft (headRows > 0) come first; the rest only fill the head's
/// attention cache (input and attention, no MoE or logits), so it has every
/// position when that session drafts again.
///
/// Weight-only work runs once over all rows; attention runs per session
/// over its own MTP cache. Kernels are chosen by each entry's tokens as in
/// `runs`, so an entry gets the bits of `Session.buildMTPWork` alone.
extension Batch {
    struct MTPEntry {
        let session: Session
        /// The main step's row of its first token, and its rows.
        let row: Int
        let tokens: Int
        /// Position of its first row (the main entry's start).
        let start: Int
        /// Drafts for the last `headRows` rows (0: fill only).
        let headRows: Int
        /// Of a verify entry: its rows as in steps of their own (`Entry.decode`).
        var decode = false
        /// Where the drafts go: `drafts` index of the first, and greedy (nil)
        /// or the draw of the request's sampling parameters at the drafted
        /// token's position (row at position q drafts q + 2), so a draft is
        /// the token the main model would sample if it agreed with the head.
        let draftIndex: Int
        let sampling: SamplingParams?
    }

    /// Ids input of the MTP head's row `row` (next tokens: written by the CPU
    /// when known, else by the main step's samplers via SampleTarget.nextIDs).
    func mtpInput(row: Int) -> BufferSlice {
        BufferSlice(mtp!.ids, offset: row * 4)
    }

    /// Tests: a hash of the first `count` floats of logits row `row` (bits).
    func logitsHash(row: Int, count: Int) -> Int {
        let p = (logits.contents() + row * model.arch.vocabSize * 4).bindMemory(to: UInt32.self, capacity: count)
        var h = Hasher()
        for i in 0..<count { h.combine(p[i]) }
        return h.finalize()
    }

    /// Draft `i` of the last finished step.
    func draft(_ i: Int) -> Int {
        Int(mtp!.drafts.contents().load(fromByteOffset: i * 4, as: Int32.self))
    }

    /// The head's probability of draft `i` among the ids it scores (steps
    /// with `draftConfidence`).
    func confidence(_ i: Int) -> Double {
        Double(exp(TokenLogprobs(results: mtp!.logprobs, row: i, top: 0).logprob))
    }

    /// The drafts after those just read (the first ones, or this call's before), after a finished step whose drafts have been read:
    /// the head runs on its own output, one row per entry. `es`: `row` is the
    /// head row of the last step whose draft was used, `start` the position
    /// after that row's; `drafts`: that draft. Results as `draft(i)`. The
    /// rows it leaves in the sessions' MTP caches, at positions not run yet,
    /// are written again by their next step.
    func draftAgain(_ es: [MTPEntry], drafts: [Int], vocabulary: Int?) throws {
        precondition(es.count == drafts.count && es.allSatisfy { $0.tokens == 1 && $0.headRows == 1 }, "one row per draft")
        let ids = mtp!.ids.contents().bindMemory(to: Int32.self, capacity: es.count)
        for (i, d) in drafts.enumerated() { ids[i] = Int32(d) }
        try ensureLogitRows(es.count)
        let work = try buildMTPWork(es, firstLogitRow: 0, vocabulary: vocabulary, chained: true)
        writeMTPPositions(es)
        guard let cmd = model.context.queue.makeCommandBuffer(), let enc = model.stepEncoder(cmd, tokens: 1) else {
            throw MetalChickenError.commandBufferFailed("could not create command buffer")
        }
        cmd.label = "further drafts"
        do { for w in work { try spoilScratch(enc); try w.body(enc) } } catch { enc.endEncoding(); throw error }
        enc.endEncoding()
        cmd.commit()
        cmd.waitUntilCompleted()
        if let e = cmd.error { throw MetalChickenError.commandBufferFailed(e.localizedDescription) }
    }

    /// The positions of the head's rows. Not while a step that reads them runs.
    func writeMTPPositions(_ es: [MTPEntry]) {
        guard !es.isEmpty, let mb = mtp else { return }
        let p = mb.positions.contents().bindMemory(to: Int32.self, capacity: maxRows)
        var row = 0
        for e in es { for i in 0..<e.tokens { p[row] = Int32(e.start + i); row += 1 } }
    }

    /// The head's work over `es` (its positions: `writeMTPPositions`), logits from row `firstLogitRow`. Empty when
    /// `es` is. `chained`: the entries' rows are the head's own output rows
    /// (its streams of the last run) instead of the main step's.
    func buildMTPWork(_ es: [MTPEntry], firstLogitRow: Int, vocabulary: Int?, chained: Bool = false) throws -> [Session.Work] {
        guard !es.isEmpty else { return [] }
        let m = model, a = m.arch, h = a.hiddenSize, sN = a.residual.streams, norm = a.norm
        guard let head = m.mtp, let r = hybrid, let mb = mtp else { throw ConfigError.unsupported("model without MTP head") }
        guard case .attention(let att) = head.layer.mixer, case .moe(let moe) = head.layer.ffn,
              let hp = head.layer.hyper else { throw ConfigError.unsupported("MTP layer") }
        let v = a.vocabSize, k = min(vocabulary.flatMap { $0 > 0 ? $0 : nil } ?? v, v)
        let headWeight = k == v ? m.head : m.head.rows(0..<k)
        // Compact rows; drafting entries first.
        var mains: [Entry] = []
        var row = 0, drafting = true
        var heads = 0
        for e in es {
            precondition(e.session.hybrid?.mtp != nil, "MTP entry of a session made with speculative: false")
            precondition(e.headRows >= 0 && e.headRows <= e.tokens, "head rows")
            precondition(drafting || e.headRows == 0, "drafting MTP entries must come first")
            drafting = e.headRows > 0
            // As main-step entries (rows, logit rows) so `runs` can group them.
            mains.append(Entry(session: e.session, row: row, tokens: e.tokens, start: e.start, headRows: e.headRows,
                               logitRow: heads, sample: nil, from: 0, to: 0, mid: nil, decode: e.decode))
            row += e.tokens
            heads += e.headRows
        }
        precondition(row <= maxRows, "MTP rows exceed the batch")
        let n = row
        let draftEntries = Array(mains.prefix { $0.headRows > 0 })
        let draftRows = draftEntries.reduce(0) { $0 + $1.tokens }
        let all = runs(mains), wide = runs(mains, scale: sN), drafted = runs(draftEntries)
        let A = BufferSlice(r.mtpA!), B = BufferSlice(r.mtpB!)
        let mixed = BufferSlice(r.mixed), y = BufferSlice(r.blockOut)
        let ids = BufferSlice(mb.ids), positions = BufferSlice(mb.positions)
        func rows(_ b: MTLBuffer, _ i: Int) -> BufferSlice { BufferSlice(b, offset: i * h * 4) }
        func rows(_ b: BufferSlice, _ i: Int) -> BufferSlice { b.advanced(byBytes: i * h * 4) }
        func streamRows(_ b: BufferSlice, _ i: Int) -> BufferSlice { b.advanced(byBytes: i * sN * h * 4) }
        let ops = m.ops
        var seg = Session.Segment(label: "mtp")
        seg.add("mtp input", bytes: (head.fcHidden.byteCount + head.fcEmbedding.byteCount) * all.count) { enc in
            // Hidden part, per stream: B = fc_hidden(norm(H)), H from the main step's rows.
            // (All rows go to A before B, which chained rows read, is written.)
            for (e, d) in zip(mains, es) {
                try ops.normRows(enc, x: streamRows(chained ? B : BufferSlice(r.streams), d.row), weight: head.normHidden,
                                 out: streamRows(A, e.row), rows: e.tokens * sN, dim: h, eps: norm.eps, offset: norm.weightOffset)
            }
            for run in wide {
                try run.ops.linear(enc, x: streamRows(A, run.row0), weight: head.fcHidden, out: streamRows(B, run.row0),
                                   rows: run.tokens * sN)
            }
            // Embedding part, added to every stream.
            try ops.embedding(enc, table: m.embedding, ids: ids, out: BufferSlice(self.x), tokens: n)
            try ops.normRows(enc, x: BufferSlice(self.x), weight: head.normEmbedding, out: BufferSlice(self.normed),
                             rows: n, dim: h, eps: norm.eps, offset: norm.weightOffset)
            for run in all {
                try run.ops.linear(enc, x: rows(self.normed, run.row0), weight: head.fcEmbedding,
                                   out: rows(self.attnOut, run.row0), rows: run.tokens)
            }
            try ops.hyperExpand(enc, x: BufferSlice(self.attnOut), streams: A, tokens: n, hidden: h, count: sN)
            try ops.add(enc, B, A, out: B, count: n * sN * h)
        }
        seg.add("mtp attention", bytes: (hp.attn.byteCount + att.byteCount) * all.count) { enc in
            for run in all {
                try run.ops.hyperRead(enc, w: hp.attn, streams: streamRows(B, run.row0), mixed: rows(mixed, run.row0),
                                      tokens: run.tokens, hidden: h, count: sN, norm: norm, scratch: r.hyper!,
                                      injectRow: run.row0, split: r.hyperSplit(run, hp.attn, onlySplit: { $0.readsOnlySplit(att.inputLinears, rows: $1) }))
            }
            for run in all {
                let sequences = run.entries.map {
                    Ops.AttentionSequence(row: $0.row, tokens: $0.tokens, start: $0.start, cache: $0.session.hybrid!.mtp!.cache)
                }
                try run.ops.attention(enc, w: att, x: rows(mixed, run.row0), out: rows(y, run.row0),
                                             tokens: run.tokens, sequences: sequences,
                                             positions: positions.advanced(byBytes: run.row0 * 4), invFreq: m.invFreq!,
                                             ropeDim: a.rope.dim, norm: norm, scratch: r.attn!,
                                             input: r.inputRows(run.ops, row: run.row0, rows: run.tokens, hp.attn))
            }
            if draftRows > 0 {
                try ops.hyperWrite(enc, streams: B, y: y, tokens: draftRows, hidden: h, count: sN, scratch: r.hyper!)
            }
        }
        guard draftRows > 0 else { return seg.work }
        seg.add("mtp MoE", bytes: drafted.reduce(hp.ffn.byteCount * drafted.count) { $0 + moe.bytesRead(tokens: $1.tokens) }) { enc in
            for run in drafted {
                try run.ops.hyperRead(enc, w: hp.ffn, streams: streamRows(B, run.row0), mixed: rows(mixed, run.row0),
                                      tokens: run.tokens, hidden: h, count: sN, norm: norm, scratch: r.hyper!,
                                      injectRow: run.row0, split: r.hyperSplit(run, hp.ffn, onlySplit: { m.moe!.readsOnlySplit(moe, $0, tokens: $1) }))
            }
            for run in drafted {
                try m.moe!.encode(enc, ops: run.ops, weights: moe, x: rows(mixed, run.row0), out: rows(y, run.row0),
                                  tokens: run.tokens, scratch: self.moeScratch!,
                                  input: r.inputRows(run.ops, row: run.row0, rows: run.tokens, hp.ffn))
            }
            try ops.hyperWrite(enc, streams: B, y: y, tokens: draftRows, hidden: h, count: sN, scratch: r.hyper!)
        }
        seg.add("mtp head", bytes: head.mixer.byteCount + headWeight.byteCount) { enc in
            for e in draftEntries {
                try ops.hyperRead(enc, w: head.mixer, streams: streamRows(B, e.row + e.tokens - e.headRows),
                                  mixed: rows(self.normed, e.logitRow), tokens: e.headRows, hidden: h, count: sN,
                                  norm: norm, scratch: r.hyper!)
            }
            try self.encodeHead(enc, draftEntries, weight: headWeight, firstLogitRow: firstLogitRow,
                                power: head.mixer.rowPower(offset: norm.weightOffset, hidden: h))
            var greedy: [ArgmaxRow] = []
            var sampled: [SampleRow] = []
            for (e, d) in zip(draftEntries, es) {
                for j in 0..<e.headRows {
                    let logitRow = firstLogitRow + e.logitRow + j, out = d.draftIndex + j
                    let dummy = BufferSlice(mb.drafts, offset: (self.maxRows + out) * 4)
                    if let params = d.sampling {
                        sampled.append(SampleRow(logitsRow: logitRow, params: params,
                                                 position: e.start + e.tokens - e.headRows + j + 2, nextID: dummy,
                                                 generated: BufferSlice(mb.drafts), outIndex: out))
                    } else {
                        greedy.append(ArgmaxRow(logitsRow: logitRow, nextID: dummy, generated: BufferSlice(mb.drafts), outIndex: out))
                    }
                }
            }
            try ops.argmax(enc, logits: BufferSlice(self.logits), vocab: k, stride: v, rows: greedy)
            if !sampled.isEmpty {
                try ops.sample(enc, logits: BufferSlice(self.logits), vocab: k, stride: v, rows: sampled)
            }
            if self.draftConfidence {
                let rows = zip(draftEntries, es).flatMap { e, d in
                    (0..<e.headRows).map { j in
                        LogprobRow(logitsRow: firstLogitRow + e.logitRow + j,
                                   chosen: BufferSlice(mb.drafts, offset: (d.draftIndex + j) * 4), top: 0, out: d.draftIndex + j)
                    }
                }
                try ops.tokenLogprobs(enc, logits: BufferSlice(self.logits), vocab: k, stride: v, rows: rows, results: mb.logprobs)
            }
        }
        return seg.work
    }
}

/// Tests: an MTP draft and a hash of its logits row.
struct DraftRecord: Equatable, CustomStringConvertible {
    let token: Int
    let logits: Int
    var description: String { "\(token)/\(String(UInt(bitPattern: logits) % 1_000_000))" }
}

/// A batch's MTP head inputs and drafts.
final class BatchMTPBuffers: @unchecked Sendable {
    /// Next-token ids and positions of the head's rows ([maxRows] Int32).
    let ids, positions: MTLBuffer
    /// Drafts ([maxRows] Int32), then as many slots for the samplers'
    /// unused next-id writes.
    let drafts: MTLBuffer
    /// Their log-probabilities ([maxRows] rows of `TokenLogprobs.words`).
    let logprobs: MTLBuffer

    init(context: MetalContext, maxRows: Int) throws {
        ids = try context.floatBuffer(count: maxRows)
        positions = try context.floatBuffer(count: maxRows)
        drafts = try context.floatBuffer(count: 2 * maxRows)
        logprobs = try context.floatBuffer(count: maxRows * TokenLogprobs.words)
    }
}
