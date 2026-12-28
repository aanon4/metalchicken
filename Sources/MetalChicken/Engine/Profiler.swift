import Foundation
import Metal

/// GPU-time breakdown of one decode step (one token, single node), built from
/// the model's real weights and shapes, timed with command buffers' GPU
/// timestamps, so only GPU work is counted. A block's executions (one per
/// layer) run once each per pass, among the other blocks', so weights are
/// read from memory as in a real step: a layer repeated back to back finds
/// them in the system-level cache (Qwen4 int4-linears on M5 Max: blocks
/// summed to 8.6 ms of an 11.6 ms step). The sum is compared with a measured
/// full step, which shows whether the breakdown accounts for all of it.
public struct DecodeProfile: CustomStringConvertible, Sendable {
    public struct Entry: Sendable {
        public let name: String
        /// Mean GPU time of one execution, seconds.
        public let seconds: Double
        /// Executions per decode step.
        public let count: Int
        /// Weight bytes read per execution (0 if not meaningful).
        public let bytes: Int
        /// Part of the previous block (shown, not added to the sum).
        public var isPart = false
        public var total: Double { seconds * Double(count) }
    }
    public let entries: [Entry]
    /// Measured GPU time of a whole decode step, seconds.
    public let stepSeconds: Double
    /// Wall time of a step (encode on the CPU, GPU, wait), seconds.
    public let wallSeconds: Double
    /// Prefill of `prefillTokens` tokens from an empty cache (one chunk), wall seconds.
    public let prefillTokens: Int
    public let prefillSeconds: Double
    /// The same blocks for one prefill chunk of `prefillTokens` tokens (head: last row only).
    public let prefillEntries: [Entry]
    public let context: Int

    public var description: String {
        let sum = entries.filter { !$0.isPart }.reduce(0) { $0 + $1.total }
        var lines = [String(format: "decode step at context %d: %.1f ms GPU, %.1f ms wall (%.2f tok/s); blocks below sum to %.1f ms",
                            context, stepSeconds * 1e3, wallSeconds * 1e3, 1 / wallSeconds, sum * 1e3)]
        if prefillTokens > 0 {
            lines.append(String(format: "prefill of %d tokens: %.0f ms (%.0f tok/s)",
                                prefillTokens, prefillSeconds * 1e3, Double(prefillTokens) / prefillSeconds))
        }
        lines += table(entries, total: stepSeconds)
        if !prefillEntries.isEmpty {
            lines.append(String(format: "prefill chunk of %d tokens, by block:", prefillTokens))
            lines += table(prefillEntries, total: prefillSeconds)
        }
        lines.append("(each layer is timed once per pass, so weights are read from memory as in a real step)")
        return lines.joined(separator: "\n")
    }

    func table(_ entries: [Entry], total stepSeconds: Double) -> [String] {
        var lines = ["block                         each ms   x  total ms   share   weights   GB/s"]
        for e in entries {
            let gbs = e.bytes > 0 ? String(format: "%6.1f", Double(e.bytes) / e.seconds / 1e9) : "     -"
            let mb = e.bytes > 0 ? String(format: "%7.1f MB", Double(e.bytes) / 1e6) : "         -"
            let name = e.name.padding(toLength: 28, withPad: " ", startingAt: 0)
            lines.append(name + String(format: " %8.3f %3d %9.1f %6.1f%% %@ %@",
                                       e.seconds * 1e3, e.count, e.total * 1e3,
                                       100 * e.total / stepSeconds, mb, gbs))
        }
        return lines
    }
}

extension Model {
    /// Profiles a decode step at `context` cached positions (single node).
    public func profileDecode(context ctxLen: Int = 32, reps: Int = 5, prefill: Int = 512) throws -> DecodeProfile {
        precondition(plan.worldSize == 1, "profile on a single-node model")
        if isHybrid { return try profileSteps(context: ctxLen, reps: reps, prefill: prefill) }
        let ctx = context, h = arch.hiddenSize, v = arch.vocabSize
        func bytes(_ ts: GPUTensor?...) -> Int { ts.compactMap { $0 }.reduce(0) { $0 + $1.byteCount } }

        // Whole step, as a session runs it.
        let session = try makeSession(maxContext: ctxLen + 1 + reps + 1, maxChunk: 256)
        _ = try session.forward([Int](repeating: 1, count: ctxLen))   // fill the cache
        var stepTimes: [Double] = [], wallTimes: [Double] = []
        for _ in 0...reps {
            let t0 = Date()
            session.writeInputs(slot: 0, tokens: [1], startPosition: session.position)
            let s = try session.encodeStep(tokens: 1, slot: 0, headRows: 1, sample: nil)
            try session.finish(s)
            wallTimes.append(Date().timeIntervalSince(t0))
            stepTimes.append(s.buffers[0].gpuEndTime - s.buffers[0].gpuStartTime)
        }
        let step = stepTimes.dropFirst().sorted()[reps / 2]
        let wall = wallTimes.dropFirst().sorted()[reps / 2]

        // Prefill: one chunk of `prefill` tokens into an empty cache (after a warm-up run).
        var prefillTime = 0.0
        if prefill > 0 {
            let pre = try makeSession(maxContext: prefill, maxChunk: prefill)
            let prompt = (0..<prefill).map { 2 + ($0 * 7919) % max(arch.vocabSize - 2, 1) }
            _ = try pre.forward(prompt)
            pre.reset()
            let p0 = Date()
            _ = try pre.forward(prompt)
            prefillTime = Date().timeIntervalSince(p0)
        }

        // Building blocks, on real weights: `n` tokens at positions start..<start+n.
        func blocks(_ n: Int, start ctxLen: Int) throws -> [DecodeProfile.Entry] {
            let x = try ctx.floatBuffer((0..<(n * h)).map { Float(($0 % 7) - 3) * 0.1 })
            let out = try ctx.floatBuffer(count: max(v, n * h * 8))
            let ops = self.ops
            var timed: [TimedBlock] = []

            // Attention block (norm + MLA) at this context, each layer on its own cache.
            let cache = try KVCache(context: ctx, spec: mla, numLayers: layers.count, maxPositions: ctxLen + n)
            let scratch = try MLAScratch(context: ctx, spec: mla, maxTokens: n, maxContext: ctxLen + n)
            let pos = try ctx.int32Buffer((0..<n).map { Int32(ctxLen + $0) })
            func queryBytes(_ w: MLAWeights) -> Int {
                switch w.query {
                case .direct(let q): return q.byteCount
                case .compressed(let a, _, let b): return a.byteCount + b.byteCount
                }
            }
            timed.append(.init(name: "attention (norm + MLA)",
                               bytes: layers.reduce(0) { $0 + queryBytes($1.attention) + bytes($1.attention.kvA, $1.attention.kvB, $1.attention.o) },
                               runs: layers.enumerated().map { i, layer in { enc in
                try ops.rmsNorm(enc, x: BufferSlice(x), weight: layer.attnNorm, out: BufferSlice(out), rows: n,
                                eps: self.arch.rmsNormEps)
                try self.attention.encode(enc, ops: ops, weights: layer.attention, x: BufferSlice(out),
                                          out: BufferSlice(out, offset: n * h * 4), tokens: n, startPosition: ctxLen,
                                          positions: BufferSlice(pos), cache: cache.layers[i], scratch: scratch)
            } }))
            // Its projections alone, to separate weight streaming from the attention core.
            func projection(_ name: String, _ ws: [GPUTensor]) {
                guard !ws.isEmpty else { return }
                timed.append(.init(name: name, bytes: ws.reduce(0) { $0 + $1.byteCount }, isPart: true,
                                   runs: ws.map { w in { enc in
                    try ops.linear(enc, x: BufferSlice(x), weight: w, out: BufferSlice(out), rows: n)
                } }))
            }
            projection("  of which q_proj", layers.compactMap { if case .direct(let q) = $0.attention.query { return q } else { return nil } })
            projection("  of which o_proj", layers.map(\.attention.o))

            // FFNs.
            let moeLayers = layers.compactMap { l -> MoEWeights? in if case .moe(let w) = l.ffn { return w } else { return nil } }
            let denseLayers = layers.compactMap { l -> SwiGLUWeights? in if case .dense(let w) = l.ffn { return w } else { return nil } }
            func mlps(_ name: String, _ ws: [SwiGLUWeights], _ s: SwiGLUScratch) {
                timed.append(.init(name: name, bytes: ws.reduce(0) { $0 + bytes($1.gate, $1.up, $1.down) },
                                   runs: ws.map { w in { enc in
                    try ops.swiGLUMLP(enc, weights: w, x: BufferSlice(x), out: BufferSlice(out), rows: n, scratch: s)
                } }))
            }
            if let w = denseLayers.first {
                mlps("dense MLP", denseLayers, try SwiGLUScratch(context: ctx, maxTokens: n, intermediate: w.intermediate))
            }
            let whole = "MoE", routed = "MoE routed experts (rest)", shared = "MoE shared experts", router = "MoE router + select"
            if let w = moeLayers.first, let moe {
                let s = try MoEScratch(context: ctx, spec: w.spec, hidden: h, maxTokens: n)
                // Routed experts actually read: topK experts x (gate, up, down).
                let perMatrix: Double
                switch w.expertFormat {
                case .f32: perMatrix = 4
                case .bf16: perMatrix = 2
                case .int4(let g), .fp4(let g): perMatrix = 0.5 + 2 / Double(g)
                }
                let expertBytes = Int(Double(w.spec.topK * 3 * h * w.spec.expertIntermediateSize) * perMatrix)
                timed.append(.init(name: whole, bytes: expertBytes * moeLayers.count, runs: moeLayers.map { w in { enc in
                    try moe.encode(enc, ops: ops, weights: w, x: BufferSlice(x), out: BufferSlice(out), tokens: n, scratch: s)
                } }))
                if let ss = s.shared { mlps(shared, moeLayers.compactMap(\.shared), ss) }
                timed.append(.init(name: router, bytes: moeLayers.reduce(0) { $0 + $1.router.byteCount },
                                   runs: moeLayers.map { w in { enc in
                    try ops.linear(enc, x: BufferSlice(x), weight: w.router, out: BufferSlice(s.logits), rows: n)
                    try moe.encodeSelect(enc, ops: ops, logits: BufferSlice(s.logits), bias: w.bias,
                                         indices: BufferSlice(s.indices), weights: BufferSlice(s.weights), tokens: n)
                } }))
            }

            // Head.
            timed.append(.init(name: "final norm + lm_head", bytes: head.byteCount, runs: [{ enc in
                try ops.rmsNorm(enc, x: BufferSlice(x), weight: self.finalNorm, out: BufferSlice(out, offset: v * 4 - h * 4),
                                rows: 1, eps: self.arch.rmsNormEps)
                try ops.linear(enc, x: BufferSlice(x), weight: self.head, out: BufferSlice(out), rows: 1)
            }]))
            var entries = try passTimes(timed, tokens: n, passes: reps)
            // The routed experts are what is left of the whole MoE block.
            if let i = entries.firstIndex(where: { $0.name == whole }) {
                let rest = entries.filter { $0.name == shared || $0.name == router }.reduce(entries[i].seconds) { $0 - $1.seconds }
                entries[i] = .init(name: routed, seconds: max(rest, 0), count: entries[i].count, bytes: entries[i].bytes)
            }
            return entries
        }
        let entries = try blocks(1, start: ctxLen)
        let prefillEntries = prefill > 0 ? try blocks(prefill, start: 0) : []

        return DecodeProfile(entries: entries, stepSeconds: step, wallSeconds: wall, prefillTokens: prefill,
                             prefillSeconds: prefillTime, prefillEntries: prefillEntries, context: ctxLen)
    }

    /// A block of the breakdown: its executions in one step, in layer
    /// order, and the weight bytes they read in all.
    struct TimedBlock {
        let name: String
        var bytes = 0
        var isPart = false
        var runs: [(MTLComputeCommandEncoder) throws -> Void] = []
    }

    /// Median GPU time of each block over `passes` passes (after one warm-up
    /// pass: pipelines, page-in). A pass runs every block's executions once
    /// each, so a block's weights are as cold as in a step: block after
    /// block, or in `order` (the block of each execution, in step order).
    /// Neighbours of one block share a command buffer, up to
    /// `commandBufferTokenLayers` as in a step (GPU watchdog).
    func passTimes(_ blocks: [TimedBlock], order: [Int]? = nil, tokens: Int, passes: Int) throws -> [DecodeProfile.Entry] {
        let budget = context.tuning.performance.commandBufferTokenLayers
        let per = budget > 0 ? max(budget / tokens, 1) : Int.max
        let order = order ?? blocks.indices.flatMap { [Int](repeating: $0, count: blocks[$0].runs.count) }
        var groups: [(block: Int, runs: Range<Int>)] = [], next = [Int](repeating: 0, count: blocks.count)
        for b in order {
            if let g = groups.last, g.block == b, g.runs.count < per {
                groups[groups.count - 1].runs = g.runs.lowerBound..<g.runs.upperBound + 1
            } else {
                groups.append((b, next[b]..<next[b] + 1))
            }
            next[b] += 1
        }
        precondition(next == blocks.map(\.runs.count), "order must name every execution once")
        var times = [[Double]](repeating: [], count: blocks.count)
        for pass in 0...max(passes, 1) {
            var seconds = [Double](repeating: 0, count: blocks.count)
            for g in groups {
                guard let cmd = context.queue.makeCommandBuffer(), let enc = stepEncoder(cmd, tokens: tokens) else {
                    throw MetalChickenError.commandBufferFailed("profile")
                }
                do { for run in blocks[g.block].runs[g.runs] { try run(enc) } } catch { enc.endEncoding(); throw error }
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
                if let e = cmd.error { throw MetalChickenError.commandBufferFailed(e.localizedDescription) }
                seconds[g.block] += cmd.gpuEndTime - cmd.gpuStartTime
            }
            if pass > 0 { for i in blocks.indices { times[i].append(seconds[i]) } }
        }
        return zip(blocks, times).map { b, t in
            .init(name: b.name, seconds: t.sorted()[t.count / 2] / Double(b.runs.count), count: b.runs.count,
                  bytes: b.bytes / b.runs.count, isPart: b.isPart)
        }
    }

    /// GPU time of a step's labelled work items by label (`passTimes`), and
    /// CPU time of its host actions.
    func profileItems(_ segs: [Session.Segment], tokens: Int, stepOrder: Bool, reps: Int) throws -> [DecodeProfile.Entry] {
        var blocks: [TimedBlock] = [], order: [Int] = [], hosts: [() throws -> Void] = []
        for seg in segs {
            for w in seg.work {
                let i = blocks.firstIndex { $0.name == w.label } ?? blocks.count
                if i == blocks.count { blocks.append(.init(name: w.label)) }
                blocks[i].runs.append(w.body)
                blocks[i].bytes += w.bytes
                order.append(i)
            }
            if let host = seg.host { hosts.append(host) }
        }
        for host in hosts { try host() }   // the GPU items after it read its output
        var entries = try passTimes(blocks, order: stepOrder ? order : nil, tokens: tokens, passes: reps)
        if !hosts.isEmpty {
            let t0 = Date()
            for _ in 0..<reps { for host in hosts { try host() } }
            entries.append(.init(name: "n-gram lookup (CPU)", seconds: Date().timeIntervalSince(t0) / Double(reps * hosts.count),
                                 count: hosts.count, bytes: 0))
        }
        return entries
    }

    /// Profile from the session's own labelled work items (hybrid models):
    /// the items of one real step are timed by label (`passTimes`; replaying
    /// an item is harmless: recurrent state goes slot to slot, caches are
    /// positional). Host actions (the CPU n-gram lookup)
    /// are timed on the CPU.
    func profileSteps(context ctxLen: Int, reps: Int, prefill: Int) throws -> DecodeProfile {
        // Whole step, as a session runs it.
        let session = try makeSession(maxContext: ctxLen + 1 + reps + 2, maxChunk: 256)
        let fill = (0..<ctxLen).map { 2 + ($0 * 7919) % max(arch.vocabSize - 2, 1) }
        _ = try session.forward(fill)
        var stepTimes: [Double] = [], wallTimes: [Double] = []
        for _ in 0...reps {
            let t0 = Date()
            session.writeInputs(slot: 0, tokens: [1], startPosition: session.position)
            let s = try session.encodeStep(tokens: 1, slot: 0, headRows: 1, sample: nil)
            try session.finish(s)
            wallTimes.append(Date().timeIntervalSince(t0))
            stepTimes.append(s.buffers.reduce(0) { $0 + $1.gpuEndTime - $1.gpuStartTime })
        }
        let step = stepTimes.dropFirst().sorted()[reps / 2]
        let wall = wallTimes.dropFirst().sorted()[reps / 2]

        func items(_ s: Session, tokens: [Int]) throws -> [DecodeProfile.Entry] {
            s.writeInputs(slot: 0, tokens: tokens, startPosition: s.position)
            let segs = s.buildSegments(tokens: tokens.count, slot: 0, startPosition: s.position, headRows: 1, sample: nil)
            // A chunk's time depends on its data (which experts its tokens
            // choose), so it runs in step order, each layer on its own
            // input. One token's does not, and its items are so short that a
            // command buffer each (~2 us) would show: block after block.
            return try profileItems(segs, tokens: tokens.count, stepOrder: tokens.count > 1, reps: reps)
        }
        let entries = try items(session, tokens: [1])

        var prefillTime = 0.0, prefillEntries: [DecodeProfile.Entry] = []
        if prefill > 0 {
            let pre = try makeSession(maxContext: prefill, maxChunk: prefill)
            let prompt = (0..<prefill).map { 2 + ($0 * 7919) % max(arch.vocabSize - 2, 1) }
            _ = try pre.forward(prompt)
            pre.reset()
            let p0 = Date()
            _ = try pre.forward(prompt)
            prefillTime = Date().timeIntervalSince(p0)
            pre.reset()
            prefillEntries = try items(pre, tokens: prompt)
        }
        return DecodeProfile(entries: entries, stepSeconds: step, wallSeconds: wall, prefillTokens: prefill,
                             prefillSeconds: prefillTime, prefillEntries: prefillEntries, context: ctxLen)
    }
}
