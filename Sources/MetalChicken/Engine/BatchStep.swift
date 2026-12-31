import Foundation
import Metal

/// Steps over several sessions: each entry is one session's consecutive
/// rows. Weight-only work (embedding, norms, every projection, hyper-
/// connection reads and writes, FFN / MoE, the head projection) runs once
/// over all rows; work with per-sequence state (attention over its cache
/// and the cache writes, DeltaNet convolution and recurrence, n-gram
/// injection and lookup) runs per entry on its rows with its session's
/// state, one after another on the batch's scratch. A one-entry step
/// encodes the same dispatches as before batching.
extension Batch {
    struct Entry {
        let session: Session
        /// First row of the step, and rows (positions start ..< start + tokens).
        let row: Int
        let tokens: Int
        let start: Int
        /// Logits for the last `headRows` rows, at logits row `logitRow`.
        let headRows: Int
        let logitRow: Int
        let sample: Session.SampleTarget?
        /// Recurrent state slots (hybrid models), and the mid-state slots
        /// after the first and second tokens (speculative steps).
        let from: Int
        let to: Int
        let mid: Int?
        var mid2: Int? = nil
        /// `mid` is not written: should the step keep only some of its tokens,
        /// their states are redone into it (`Batch.redo`).
        var redo = false
        /// A verify entry: each row gets the bits of a step of its own,
        /// so the kernels of one token at a time, however many rows it has.
        var decode = false

        /// The same entry with its rows counted from `row0`.
        func rebased(by row0: Int) -> Entry {
            Entry(session: session, row: row - row0, tokens: tokens, start: start, headRows: headRows,
                  logitRow: logitRow, sample: sample, from: from, to: to, mid: mid, mid2: mid2, redo: redo, decode: decode)
        }
    }

    /// Consecutive entries of a step whose kernels are chosen alike, rows
    /// counted from `row0`, and the Ops to encode their rows with.
    struct Run {
        let entries: [Entry]
        let row0, tokens: Int
        let ops: Ops
        /// Its recurrence inputs stay (`HybridScratch.kept`) for entries with `redo`.
        var keeps = false
        /// What its entries' tokens decide: the class of linears, and whether experts are batched.
        var linears = Ops.LinearClass.perRow, batched = false
    }

    /// The class of linears `rows` rows of an entry take.
    func linearClass(_ e: Entry, rows: Int) -> Ops.LinearClass {
        e.decode || decodeKernels ? .perRow : model.ops.linearClass(rows: rows)
    }

    /// The Ops for `rows` rows together of entries of the class `kind`.
    func headOps(_ kind: Ops.LinearClass, rows: Int) -> Ops {
        kind != model.ops.linearClass(rows: rows) ? model.ops.view(linears: kind) : model.ops
    }

    /// The rows whose logits a step gives, as runs with the kernels (so the
    /// bits) they get among all of `runs`' rows: what is left to do from the
    /// last layer's FFN on, whose other rows nothing reads. nil: all rows are
    /// needed, by the head or by the MTP head, which reads every token's streams.
    func headRuns(_ es: [Entry], _ runs: [Run]) -> [Run]? {
        guard shortensLastLayer, collective.worldSize == 1, es.contains(where: { $0.headRows < $0.tokens }),
              es.allSatisfy({ $0.session.hybrid?.mtp == nil }), !draftReadsLastOutput else { return nil }
        return runs.flatMap { run -> [Run] in
            var spans: [Range<Int>] = []
            for e in run.entries where e.headRows > 0 {
                let end = run.row0 + e.row + e.tokens, first = end - e.headRows
                if let last = spans.last, last.upperBound == first { spans[spans.count - 1] = last.lowerBound..<end } else { spans.append(first..<end) }
            }
            let ops = spans.isEmpty || run.ops.decodesRows ? run.ops : model.ops.view(linears: run.linears, batchedExperts: run.batched)
            return spans.map { Run(entries: [], row0: $0.lowerBound, tokens: $0.count, ops: ops, linears: run.linears, batched: run.batched) }
        }
    }

    /// A step's entries in runs of the same kind: the class of linears their
    /// tokens select (`Ops.linearClass`) and
    /// batched MoE experts (batchedExpertMinTokens) or not. Each run's rows
    /// are encoded with the kernels its entries would get alone (a run whose
    /// rows add up to another class gets a view of the Ops), so every entry gets its
    /// solo bits whatever the step holds. One run: the step's own encoding.
    /// `scale`: linear rows per token (the MTP head's per-stream fc_hidden
    /// runs on tokens x streams rows); the expert kernels go by tokens.
    func runs(_ es: [Entry], scale: Int = 1) -> [Run] {
        let ops = model.ops, expertsFrom = model.moe?.batchMinTokens ?? Int.max
        let redo = es.contains { $0.redo }
        func kind(_ e: Entry) -> (Ops.LinearClass, Bool, Bool) {
            (linearClass(e, rows: e.tokens * scale), !decodeKernels && !e.decode && e.tokens >= expertsFrom, redo && e.row + e.tokens <= keptRows)
        }
        var out: [Run] = []
        var i = 0
        while i < es.count {
            let k = kind(es[i])
            var j = i + 1
            while j < es.count && kind(es[j]) == k { j += 1 }
            let row0 = es[i].row, tokens = es[i..<j].reduce(0) { $0 + $1.tokens }
            let linears = k.0 != ops.linearClass(rows: tokens * scale), experts = !k.1 && tokens >= expertsFrom
            // Entries that decode more tokens than these settings would.
            let decodes = es[i..<j].contains { ($0.decode || decodeKernels) && !ops.decodesAlone($0.tokens) }
            let v = decodes ? ops.decodeView() : linears || experts ? ops.view(linears: k.0, batchedExperts: experts ? false : nil) : ops
            out.append(Run(entries: es[i..<j].map { $0.rebased(by: row0) }, row0: row0, tokens: tokens, ops: v, keeps: k.2,
                           linears: k.0, batched: k.1))
            i = j
        }
        return out
    }

    /// The head projection of the entries' rows of `normed` (gathered at
    /// their logit rows) into logits, in runs as `runs`: each entry's
    /// head rows select its class of linears.
    /// `weight`: the head's rows to compute (default all of it), into rows
    /// of the full vocabulary's stride from logits row `firstLogitRow`.
    /// `power`: of the normed rows (`Ops.decodeLinear`).
    func encodeHead(_ enc: MTLComputeCommandEncoder, _ es: [Entry], weight: GPUTensor? = nil,
                    firstLogitRow: Int = 0, power: Float = 0) throws {
        let ops = model.ops, h = model.arch.hiddenSize, v = model.arch.vocabSize, w = weight ?? model.head
        let heads = es.filter { $0.headRows > 0 }
        var i = 0
        while i < heads.count {
            let kind = linearClass(heads[i], rows: heads[i].headRows)
            var j = i + 1
            while j < heads.count && linearClass(heads[j], rows: heads[j].headRows) == kind { j += 1 }
            let rows = heads[i..<j].reduce(0) { $0 + $1.headRows }, first = heads[i].logitRow
            let o = headOps(kind, rows: rows)
            try o.linear(enc, x: BufferSlice(normed, offset: first * h * 4), weight: w,
                         out: BufferSlice(logits, offset: (firstLogitRow + first) * v * 4), rows: rows,
                         outStride: w.shape[0] == v ? nil : v, split: nil, power: power)
            if let s = model.arch.logitScale {   // Granite: logits / logits_scaling
                try ops.scale(enc, x: BufferSlice(logits, offset: (firstLogitRow + first) * v * 4), by: s,
                              count: rows * v)
            }
            if let c = model.arch.finalLogitSoftcap {   // c * tanh(logits / c)
                try ops.softcap(enc, x: BufferSlice(logits, offset: (firstLogitRow + first) * v * 4), cap: c,
                                count: rows * v)
            }
            i = j
        }
    }

    /// A step encoded but not committed: dropped, it leaves no trace.
    struct Prepared {
        fileprivate struct Gate {
            /// nil: the host action starts at commit, not when the GPU gets there.
            let done: UInt64?
            let ready: UInt64
            let host: (() throws -> Void)?
            let reduce: (slice: BufferSlice, count: Int)?
        }
        fileprivate let buffers: [MTLCommandBuffer]
        fileprivate let gates: [Gate]
        var bufferCount: Int { buffers.count }
        fileprivate let entries: [Entry]
        fileprivate let mtp: [MTPEntry]
        fileprivate let segments: Int
        /// The batch's event values the step was encoded after, and leaves.
        fileprivate let firstValue, lastValue: UInt64
        fileprivate let lastReady: UInt64?
    }

    /// Encodes and commits one step of `entries` (see `prepareStep`).
    /// Advances each session's position immediately; does not wait for the GPU.
    func encodeStep(_ es: [Entry], slot: Int, extra: [Session.Work] = [], mtp: [MTPEntry] = [],
                    draftVocabulary: Int? = nil, idsKnown: Bool = false) throws -> Session.InFlight {
        commit(try prepareStep(es, slot: slot, extra: extra, mtp: mtp, draftVocabulary: draftVocabulary, idsKnown: idsKnown))
    }

    /// Encodes one step of `entries` (rows side by side from
    /// row 0), reading ids/positions from `slot` (which may be written until
    /// the step is committed). `idsKnown`: the CPU has written the ids by
    /// then and no other step is in flight, so host actions (the n-gram
    /// lookup) start at the commit instead of when the GPU reaches them.
    /// `mtp`: the MTP head over some of the entries' rows after the main
    /// model (see `MTPEntry`), drafting from the first `draftVocabulary`
    /// token ids (nil: all).
    func prepareStep(_ es: [Entry], slot: Int, extra: [Session.Work] = [], mtp: [MTPEntry] = [],
                     draftVocabulary: Int? = nil, idsKnown: Bool = false) throws -> Prepared {
        try encode(es, slot: slot, extra: extra, mtp: mtp, draftVocabulary: draftVocabulary, idsKnown: idsKnown, start: nil)
    }

    /// `encodeStep` for a step whose ids the CPU has written, with no other in flight: the first
    /// `performance.startLayers` layers go to the GPU as soon as they are encoded, then four times as many, then
    /// the rest, so that the GPU does not wait for all of it. The same launches in the same order: the same bits.
    func startStep(_ es: [Entry], slot: Int, mtp: [MTPEntry] = [], draftVocabulary: Int? = nil) throws -> Session.InFlight {
        guard startLayers > 0, collective.worldSize == 1 else {
            return try encodeStep(es, slot: slot, mtp: mtp, draftVocabulary: draftVocabulary, idsKnown: true)
        }
        writeMTPPositions(mtp)
        let start = Start(layers: startLayers)
        do {
            return commit(try encode(es, slot: slot, extra: [], mtp: mtp, draftVocabulary: draftVocabulary, idsKnown: true, start: start),
                          state: start.state)
        } catch {
            // What is on the GPU ends before anyone reuses its buffers.
            syncQueue.sync {}
            start.last?.waitUntilCompleted()
            eventValue = max(eventValue, start.ready)
            throw error
        }
    }

    /// A step whose command buffers are committed while the rest is encoded.
    private final class Start {
        let state = Session.GatedRunState()
        /// Layers of the buffer being encoded.
        var layers: Int
        var last: MTLCommandBuffer?
        var ready: UInt64 = 0
        init(layers: Int) { self.layers = layers }
    }

    private func encode(_ es: [Entry], slot: Int, extra: [Session.Work], mtp: [MTPEntry], draftVocabulary: Int?, idsKnown: Bool,
                        start: Start?) throws -> Prepared {
        precondition(!es.isEmpty, "empty step")
        var next = 0, nextLogit = 0
        for e in es {
            precondition(e.sample == nil || e.headRows > 0, "sampling needs logits")
            precondition(e.row == next && e.logitRow == nextLogit, "entries must be side by side")
            precondition(e.session.batch === self, "session of another batch")
            next += e.tokens
            nextLogit += e.headRows
        }
        let n = next
        precondition(n <= maxRows, "\(n) rows in a step of at most \(maxRows)")
        try ensureLogitRows(nextLogit + mtp.reduce(0) { $0 + $1.headRows })
        var segments = buildSegments(es, slot: slot)
        segments[segments.count - 1].work += extra + blockDraftWork(es, slot: slot, rows: n)
        segments[segments.count - 1].work += try buildMTPWork(mtp, firstLogitRow: nextLogit, vocabulary: draftVocabulary)
        let ctx = model.context
        var buffers: [MTLCommandBuffer] = [], gates: [Prepared.Gate] = []
        let firstValue = eventValue
        var value = eventValue
        func newEncoder(_ label: String, waitFor: UInt64?, in open: MTLCommandBuffer?) throws -> (MTLCommandBuffer, MTLComputeCommandEncoder) {
            guard let cmd = open ?? ctx.queue.makeCommandBuffer() else {
                throw MetalChickenError.commandBufferFailed("could not create command buffer")
            }
            if open == nil { cmd.label = label }
            if let w = waitFor { cmd.encodeWaitForEvent(event, value: w) }
            guard let enc = model.stepEncoder(cmd, tokens: decodeKernels ? 1 : es.map { $0.decode ? 1 : $0.tokens }.max()!) else {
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
        func syncs(_ s: Session.Segment) -> Bool { s.host != nil || (reduces && s.allReduce != nil) }
        let budget = commandBufferTokenLayers
        var groups: [[Session.Segment]] = [], group: [Session.Segment] = [], layers = 0
        var started = 0     // layers of the buffer, host actions or not
        for seg in segments {
            if seg.startsLayer {
                if let s = start, started >= s.layers, !group.isEmpty {
                    groups.append(group); group = []; layers = 0; started = 0
                    s.layers = s.layers == startLayers ? 4 * startLayers : .max
                }
                started += 1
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
        /// The buffer the next group continues (after a host action that
        /// does not wait for the GPU).
        var open: MTLCommandBuffer? = nil
        for g in groups {
            let (cmd, enc) = try newEncoder(groups.count == 1 ? "step" : g[0].label, waitFor: waitFor, in: open)
            if open == nil { buffers.append(cmd) }
            open = nil
            do { for seg in g { for w in seg.work { try spoilScratch(enc); try w.body(enc) } } } catch { enc.endEncoding(); throw error }
            enc.endEncoding()
            defer { if let s = start, open == nil { cmd.commit(); s.last = cmd } }
            if let seg = g.last, syncs(seg) {
                let reduce = reduces ? seg.allReduce : nil
                let early = idsKnown && reduce == nil
                let done = value + 1, ready = value + 2
                value = ready
                if early { open = cmd } else { cmd.encodeSignalEvent(event, value: done) }
                let gate = Prepared.Gate(done: early ? nil : done, ready: ready, host: seg.host, reduce: reduce)
                gates.append(gate)
                if let s = start { s.ready = ready; run(gate, s.state) }
                waitFor = ready
            }
        }
        return Prepared(buffers: buffers, gates: gates, entries: es, mtp: mtp, segments: segments.count,
                        firstValue: firstValue, lastValue: value, lastReady: chained ? waitFor : lastReady)
    }

    /// Commits a prepared step; its inputs must be written. No other step
    /// may have been committed since it was prepared.
    func commit(_ p: Prepared) -> Session.InFlight { commit(p, state: nil) }

    /// Has a gate's work done when the GPU gets there, or now.
    private func run(_ g: Prepared.Gate, _ state: Session.GatedRunState) {
        let syncQueue = self.syncQueue, collective = self.collective, event = self.event
        // Runs on the sync queue only, one gate after another.
        nonisolated(unsafe) let g = g
        let run: @Sendable () -> Void = {
            if state.error == nil {
                do {
                    try g.host?()
                    if let r = g.reduce { try collective.allReduceSum(r.slice, count: r.count) }
                } catch { state.fail(error) }
            }
            state.syncs += 1
            // Always release the GPU, even after a failure, so
            // no command buffer is left waiting forever.
            event.signaledValue = g.ready
        }
        if let done = g.done {
            event.notify(Session.listener, atValue: done) { _, _ in syncQueue.async(execute: run) }
        } else {
            syncQueue.async(execute: run)
        }
    }

    /// `state`: of a step whose buffers and gates run already (`startStep`).
    private func commit(_ p: Prepared, state running: Session.GatedRunState?) -> Session.InFlight {
        precondition(p.firstValue == eventValue, "a step was committed after this one was prepared")
        let state = running ?? Session.GatedRunState()
        eventValue = p.lastValue
        if running == nil {
            writeMTPPositions(p.mtp)
            for g in p.gates { run(g, state) }
        }
        if !p.gates.isEmpty {
            lastReady = p.lastReady
            // The sync queue's actions read what this thread wrote (inputs,
            // the run state) once the GPU signals; that order goes through
            // the GPU, which the thread sanitizer cannot see. A block queued
            // here first orders them on the serial queue as well, so its
            // reports stay meaningful (ConcurrentSessionTests).
            syncQueue.async {}
        }
        // Pre-queue the whole chain; callers wait only for its end.
        if running == nil { for cmd in p.buffers { cmd.commit() } }
        for e in p.entries {
            e.session.position += e.tokens
            e.session.stateIndex += 1
        }
        return Session.InFlight(buffers: p.buffers, state: state, hasSyncs: !p.gates.isEmpty,
                                stats: Session.ExecutionStats(segments: p.segments, commandBuffers: p.buffers.count, syncs: 0))
    }


    /// Waits for a committed step and surfaces GPU or collective errors.
    func finish(_ step: Session.InFlight) throws {
        defer { redoing = nil }
        step.buffers.last?.waitUntilCompleted()
        if step.hasSyncs { syncQueue.sync {} }   // syncs / host actions of this step are done
        for cmd in step.buffers where cmd.error != nil {
            throw MetalChickenError.commandBufferFailed(cmd.error!.localizedDescription)
        }
        settle()
        if let e = redoing?.error { throw MetalChickenError.commandBufferFailed(e.localizedDescription) }
        if let e = step.state.error { throw e }
        var stats = step.stats
        stats.syncs = step.state.syncs
        lastStats = stats
        if let f = step.buffers.first, let l = step.buffers.last { lastGPUInterval = (f.gpuStartTime, l.gpuEndTime) }
    }

    /// Builds one step's work as segments separated by sync points: per layer,
    /// [norm, attention partial] -> all-reduce -> [residual, norm, FFN partial]
    /// -> all-reduce (Layout A: 2 syncs per layer). Residual adds, norms,
    /// routers, embedding, head and sampler are replicated on every node.
    func buildSegments(_ es: [Entry], slot: Int) -> [Session.Segment] {
        if model.isHybrid { return buildHybridSegments(es, slot: slot) }
        precondition(es.allSatisfy { $0.mid == nil }, "mid states are for hybrid models")
        let m = model, a = m.arch, ops = m.ops, h = a.hiddenSize, plan = m.plan
        let heads = plan.heads(m.mla.numHeads)
        let n = es.reduce(0) { $0 + $1.tokens }
        let runs = runs(es)
        let idsIn = idsSlot(slot), posIn = positionsSlot(slot)
        func rows(_ b: MTLBuffer, _ r: Int) -> BufferSlice { BufferSlice(b, offset: r * h * 4) }
        var segs: [Session.Segment] = []
        var cur = Session.Segment(label: "embed", startsLayer: true)
        cur.add("embed") { enc in
            try ops.embedding(enc, table: m.embedding, ids: idsIn, out: BufferSlice(self.x), tokens: n)
        }
        // Each residual add is done with the norm that follows it: `pending`
        // is the block output still to be added to x (nil before layer 0).
        var pending: MTLBuffer? = nil
        for layer in m.layers {
            let delta = pending, live = (layer.index + 1 == m.layers.count ? headRuns(es, runs) : nil)
            cur.add("attention") { enc in
                try ops.residualNorm(enc, x: BufferSlice(self.x), delta: delta.map { BufferSlice($0) },
                                     weight: layer.attnNorm, out: BufferSlice(self.normed), rows: n, eps: a.rmsNormEps)
                try self.captureForDraft(enc, .residual, layer: layer.index, x: BufferSlice(self.x), rows: n)
                try self.captureForDraft(enc, .mixerInput, layer: layer.index, x: BufferSlice(self.normed), rows: n)
                for run in runs {
                    let sequences = run.entries.map {
                        MLAAttention.Sequence(row: $0.row, tokens: $0.tokens, start: $0.start,
                                              cache: $0.session.cache.layers[layer.index])
                    }
                    try m.attention.encode(enc, ops: run.ops, weights: layer.attention, x: rows(self.normed, run.row0),
                                           out: rows(self.attnOut, run.row0), tokens: run.tokens, sequences: sequences,
                                           positions: posIn.advanced(byBytes: run.row0 * 4), scratch: self.attnScratch,
                                           heads: heads)
                }
            }
            cur.allReduce = (BufferSlice(attnOut), n * h)
            segs.append(cur)
            cur = Session.Segment(label: "layer \(layer.index) ffn")
            cur.add("ffn") { enc in
                for s in live?.map({ (row0: $0.row0, rows: $0.tokens) }) ?? [(0, n)] {
                    try ops.residualNorm(enc, x: rows(self.x, s.row0), delta: rows(self.attnOut, s.row0), weight: layer.ffnNorm,
                                         out: rows(self.normed, s.row0), rows: s.rows, eps: a.rmsNormEps)
                }
                for run in live ?? runs {
                    switch layer.ffn {
                    case .dense(let w):
                        try run.ops.swiGLUMLP(enc, weights: w, x: rows(self.normed, run.row0), out: rows(self.ffnOut, run.row0),
                                              rows: run.tokens, scratch: self.mlpScratch!,
                                              intermediate: plan.intermediate(w.intermediate))
                    case .moe(let w):
                        try m.moe!.encode(enc, ops: run.ops, weights: w, x: rows(self.normed, run.row0),
                                          out: rows(self.ffnOut, run.row0), tokens: run.tokens, scratch: self.moeScratch!)
                        case nil:   // MLA layers always have one (Model refuses others)
                        preconditionFailure("MLA layer without an FFN")
                    }
                }
            }
            cur.allReduce = (BufferSlice(ffnOut), n * h)
            segs.append(cur)
            let more = layer.index + 1 < m.layers.count
            cur = Session.Segment(label: more ? "layer \(layer.index + 1) attention" : "head", startsLayer: more)
            pending = ffnOut
        }
        let headRows = es.reduce(0) { $0 + $1.headRows }
        if draftReadsLastOutput, let delta = pending {
            pending = nil
            cur.add("draft rows") { enc in
                try ops.add(enc, BufferSlice(self.x), BufferSlice(delta), out: BufferSlice(self.x), count: n * h)
                try self.captureForDraft(enc, .residual, layer: m.layers.count, x: BufferSlice(self.x), rows: n)
            }
        }
        if headRows > 0 {
            let delta = pending
            cur.add("head") { enc in
                // Only the head rows of x are still needed: add and norm just
                // those, gathered into consecutive rows of normed.
                for e in es where e.headRows > 0 {
                    let first = e.row + e.tokens - e.headRows
                    try ops.residualNorm(enc, x: rows(self.x, first), delta: delta.map { rows($0, first) },
                                         weight: m.finalNorm, out: rows(self.normed, e.logitRow), rows: e.headRows,
                                         eps: a.rmsNormEps)
                }
                try self.encodeHead(enc, es)
                try self.encodeSamples(enc, es)
            }
        }
        segs.append(cur)
        return segs
    }

    /// Samples of each entry's last logits row: greedy (argmax), or with the
    /// entry's sampling parameters for the token after its rows (all such
    /// rows in one dispatch).
    func encodeSamples(_ enc: MTLComputeCommandEncoder, _ es: [Entry]) throws {
        let v = model.arch.vocabSize
        var greedy: [ArgmaxRow] = []
        var sampled: [SampleRow] = []
        var logprobRows: [LogprobRow] = []
        // Masks: copied in order into the batch's mask buffer.
        let words = (v + 31) / 32
        let maskCount = es.reduce(0) { $0 + ($1.sample?.masks.reduce(0) { $0 + ($1 == nil ? 0 : 1) } ?? 0) }
        if maskCount > 0 && (maskBuffer?.length ?? 0) < maskCount * words * 4 {
            maskBuffer = try model.context.floatBuffer(count: max(maskCount, 4) * words)
        }
        var maskIndex = 0
        func maskSlice(_ m: [UInt32]?) -> BufferSlice? {
            guard let m, let buf = maskBuffer else { return nil }
            precondition(m.count == words, "a mask must have \(words) words")
            let offset = maskIndex * words * 4
            m.withUnsafeBytes { (buf.contents() + offset).copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            maskIndex += 1
            return BufferSlice(buf, offset: offset)
        }
        for e in es {
            guard let s = e.sample else { continue }
            precondition(s.rows >= 1 && s.rows <= e.headRows, "samples beyond the entry's logits rows")
            precondition(s.masks.isEmpty || s.masks.count == s.rows, "one mask (or nil) per sampled row")
            let next = s.nextIDs ?? idsSlot(s.nextSlot).advanced(byBytes: s.nextRow * 4)
            for j in 0..<s.rows {
                let row = e.logitRow + e.headRows - s.rows + j
                let position = e.start + e.tokens - s.rows + j + 1
                let mask = s.masks.isEmpty ? nil : maskSlice(s.masks[j])
                if let top = s.logprobs {
                    logprobRows.append(LogprobRow(logitsRow: row,
                                                  chosen: BufferSlice(e.session.generated, offset: (s.outIndex + j) * 4),
                                                  top: top, out: row))
                }
                if let params = s.sampling {
                    sampled.append(SampleRow(logitsRow: row, params: params, position: position,
                                             nextID: next.advanced(byBytes: j * 4),
                                             generated: BufferSlice(e.session.generated), outIndex: s.outIndex + j,
                                             mask: mask))
                } else {
                    greedy.append(ArgmaxRow(logitsRow: row, nextID: next.advanced(byBytes: j * 4),
                                            generated: BufferSlice(e.session.generated), outIndex: s.outIndex + j, mask: mask))
                }
            }
        }
        try model.ops.argmax(enc, logits: BufferSlice(logits), vocab: v, rows: greedy)
        try model.ops.sample(enc, logits: BufferSlice(logits), vocab: v, rows: sampled)
        if !logprobRows.isEmpty {
            try model.ops.tokenLogprobs(enc, logits: BufferSlice(logits), vocab: v, rows: logprobRows,
                                        results: logprobResults)
        }
    }

    /// Log-probabilities of the token sampled from logits row `row` in the
    /// last finished step (its target asked for them, with `top` or more).
    func logprobs(row: Int, top: Int) -> TokenLogprobs {
        TokenLogprobs(results: logprobResults, row: row, top: top)
    }
}
