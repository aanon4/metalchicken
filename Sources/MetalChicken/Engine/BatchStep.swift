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
        /// Recurrent state slots (hybrid models), and the mid-state slot
        /// after the first token (speculative steps).
        let from: Int
        let to: Int
        let mid: Int?
    }

    /// Encodes and commits one step of `entries` (rows side by side from
    /// row 0), reading ids/positions from `slot`. Advances each session's
    /// position immediately; does not wait for the GPU.
    func encodeStep(_ es: [Entry], slot: Int, extra: [Session.Work] = []) throws -> Session.InFlight {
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
        try ensureLogitRows(nextLogit)
        var segments = buildSegments(es, slot: slot)
        segments[segments.count - 1].work += extra
        let ctx = model.context
        let state = Session.GatedRunState()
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
        func syncs(_ s: Session.Segment) -> Bool { s.host != nil || (reduces && s.allReduce != nil) }
        let budget = commandBufferTokenLayers
        var groups: [[Session.Segment]] = [], group: [Session.Segment] = [], layers = 0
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
                let syncQueue = self.syncQueue, collective = self.collective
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
        for e in es {
            e.session.position += e.tokens
            e.session.stateIndex += 1
        }
        return Session.InFlight(buffers: buffers, state: state,
                        stats: Session.ExecutionStats(segments: segments.count, commandBuffers: buffers.count, syncs: 0))
    }


    /// Waits for a committed step and surfaces GPU or collective errors.
    func finish(_ step: Session.InFlight) throws {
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
            let delta = pending
            cur.add("attention") { enc in
                try ops.residualNorm(enc, x: BufferSlice(self.x), delta: delta.map { BufferSlice($0) },
                                     weight: layer.attnNorm, out: BufferSlice(self.normed), rows: n, eps: a.rmsNormEps)
                let sequences = es.map {
                    MLAAttention.Sequence(row: $0.row, tokens: $0.tokens, start: $0.start,
                                          cache: $0.session.cache.layers[layer.index])
                }
                try m.attention.encode(enc, ops: ops, weights: layer.attention, x: BufferSlice(self.normed),
                                       out: BufferSlice(self.attnOut), tokens: n, sequences: sequences, positions: posIn,
                                       scratch: self.attnScratch, heads: heads)
            }
            cur.allReduce = (BufferSlice(attnOut), n * h)
            segs.append(cur)
            cur = Session.Segment(label: "layer \(layer.index) ffn")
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
            cur = Session.Segment(label: more ? "layer \(layer.index + 1) attention" : "head", startsLayer: more)
            pending = ffnOut
        }
        let headRows = es.reduce(0) { $0 + $1.headRows }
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
                try ops.linear(enc, x: BufferSlice(self.normed), weight: m.head, out: BufferSlice(self.logits),
                               rows: headRows)
                try self.encodeSamples(enc, es)
            }
        }
        segs.append(cur)
        return segs
    }

    /// Greedy samples of each entry's last logits row.
    func encodeSamples(_ enc: MTLComputeCommandEncoder, _ es: [Entry]) throws {
        let v = model.arch.vocabSize
        for e in es {
            guard let s = e.sample else { continue }
            try model.ops.argmaxSample(enc, logits: BufferSlice(logits, offset: (e.logitRow + e.headRows - 1) * v * 4),
                                       vocab: v, nextID: idsSlot(s.nextSlot).advanced(byBytes: s.nextRow * 4),
                                       generated: BufferSlice(e.session.generated), outIndex: s.outIndex)
        }
    }
}
