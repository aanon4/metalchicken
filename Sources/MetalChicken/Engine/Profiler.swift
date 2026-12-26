import Foundation
import Metal

/// GPU-time breakdown of one decode step (one token, single node), built from
/// the model's real weights and shapes. Each block is encoded `reps` times in
/// one command buffer and timed with the command buffer's GPU timestamps, so
/// launch overhead is excluded and only GPU work is counted. The blocks are
/// then weighted by how often a step runs them and compared with a measured
/// full step, which shows whether the breakdown accounts for the whole step.
public struct DecodeProfile: CustomStringConvertible, Sendable {
    public struct Entry: Sendable {
        public let name: String
        /// GPU time of one execution, seconds.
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
        lines.append("(blocks are timed repeated back to back, so weights small enough for the system-level")
        lines.append(" cache can show more GB/s than DRAM delivers; the whole-step time is the real figure)")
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
        func time(_ body: (MTLComputeCommandEncoder) throws -> Void) throws -> Double {
            try gpuTime(reps: reps, body)
        }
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
            var entries: [DecodeProfile.Entry] = []
            let attnLayer = layers[min(1, layers.count - 1)]

            // Attention block (norm + MLA) at this context.
            let cache = try KVCache(context: ctx, spec: mla, numLayers: 1, maxPositions: ctxLen + n)
            let scratch = try MLAScratch(context: ctx, spec: mla, maxTokens: n, maxContext: ctxLen + n)
            let pos = try ctx.int32Buffer((0..<n).map { Int32(ctxLen + $0) })
            let aw: MLAWeights = attnLayer.attention
            let qBytes: Int
            switch aw.query {
            case .direct(let q): qBytes = q.byteCount
            case .compressed(let a, _, let b): qBytes = a.byteCount + b.byteCount
            }
            entries.append(.init(name: "attention (norm + MLA)", seconds: try time { enc in
                try ops.rmsNorm(enc, x: BufferSlice(x), weight: attnLayer.attnNorm, out: BufferSlice(out), rows: n,
                                eps: arch.rmsNormEps)
                try attention.encode(enc, ops: ops, weights: aw, x: BufferSlice(out), out: BufferSlice(out, offset: n * h * 4),
                                     tokens: n, startPosition: ctxLen, positions: BufferSlice(pos),
                                     cache: cache.layers[0], scratch: scratch)
            }, count: layers.count, bytes: qBytes + bytes(aw.kvA, aw.kvB, aw.o)))
            // Its projections alone, to separate weight streaming from the attention core.
            if case .direct(let q) = aw.query {
                entries.append(.init(name: "  of which q_proj", seconds: try time { enc in
                    try ops.linear(enc, x: BufferSlice(x), weight: q, out: BufferSlice(out), rows: n)
                }, count: layers.count, bytes: q.byteCount, isPart: true))
            }
            entries.append(.init(name: "  of which o_proj", seconds: try time { enc in
                try ops.linear(enc, x: BufferSlice(x), weight: aw.o, out: BufferSlice(out), rows: n)
            }, count: layers.count, bytes: aw.o.byteCount, isPart: true))

            // FFNs.
            let moeLayers = layers.compactMap { l -> MoEWeights? in if case .moe(let w) = l.ffn { return w } else { return nil } }
            let denseLayers = layers.compactMap { l -> SwiGLUWeights? in if case .dense(let w) = l.ffn { return w } else { return nil } }
            if let w = denseLayers.first {
                let s = try SwiGLUScratch(context: ctx, maxTokens: n, intermediate: w.intermediate)
                entries.append(.init(name: "dense MLP", seconds: try time { enc in
                    try ops.swiGLUMLP(enc, weights: w, x: BufferSlice(x), out: BufferSlice(out), rows: n, scratch: s)
                }, count: denseLayers.count, bytes: bytes(w.gate, w.up, w.down)))
            }
            if let w = moeLayers.first, let moe {
                let s = try MoEScratch(context: ctx, spec: w.spec, hidden: h, maxTokens: n)
                let moeTime = try time { enc in
                    try moe.encode(enc, ops: ops, weights: w, x: BufferSlice(x), out: BufferSlice(out), tokens: n, scratch: s)
                }
                let router = try time { enc in
                    try ops.linear(enc, x: BufferSlice(x), weight: w.router, out: BufferSlice(s.logits), rows: n)
                    try moe.encodeSelect(enc, ops: ops, logits: BufferSlice(s.logits), bias: w.bias,
                                         indices: BufferSlice(s.indices), weights: BufferSlice(s.weights), tokens: 1)
                }
                var shared = 0.0, sharedBytes = 0
                if let sw = w.shared, let ss = s.shared {
                    shared = try time { enc in
                        try ops.swiGLUMLP(enc, weights: sw, x: BufferSlice(x), out: BufferSlice(out), rows: n, scratch: ss)
                    }
                    sharedBytes = bytes(sw.gate, sw.up, sw.down)
                }
                // Routed experts actually read: topK experts x (gate, up, down).
                let perMatrix: Double
                switch w.expertFormat {
                case .f32: perMatrix = 4
                case .bf16: perMatrix = 2
                case .int4(let g), .fp4(let g): perMatrix = 0.5 + 2 / Double(g)
                }
                let expertBytes = Int(Double(w.spec.topK * 3 * h * w.spec.expertIntermediateSize) * perMatrix)
                entries.append(.init(name: "MoE routed experts (rest)", seconds: max(moeTime - router - shared, 0),
                                     count: moeLayers.count, bytes: expertBytes))
                entries.append(.init(name: "MoE shared experts", seconds: shared, count: moeLayers.count, bytes: sharedBytes))
                entries.append(.init(name: "MoE router + select", seconds: router, count: moeLayers.count,
                                     bytes: w.router.byteCount))
            }

            // Head.
            entries.append(.init(name: "final norm + lm_head", seconds: try time { enc in
                try ops.rmsNorm(enc, x: BufferSlice(x), weight: finalNorm, out: BufferSlice(out, offset: v * 4 - h * 4),
                                rows: 1, eps: arch.rmsNormEps)
                try ops.linear(enc, x: BufferSlice(x), weight: head, out: BufferSlice(out), rows: 1)
            }, count: 1, bytes: head.byteCount))
            return entries
        }
        let entries = try blocks(1, start: ctxLen)
        let prefillEntries = prefill > 0 ? try blocks(prefill, start: 0) : []

        return DecodeProfile(entries: entries, stepSeconds: step, wallSeconds: wall, prefillTokens: prefill,
                             prefillSeconds: prefillTime, prefillEntries: prefillEntries, context: ctxLen)
    }

    /// GPU time of `body`, encoded `reps` times in one command buffer, per
    /// repetition (after one warm-up run: pipelines, page-in).
    func gpuTime(reps: Int, _ body: (MTLComputeCommandEncoder) throws -> Void) throws -> Double {
        func once(_ n: Int) throws -> Double {
            guard let cmd = context.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
                throw MetalChickenError.commandBufferFailed("profile")
            }
            do { for _ in 0..<n { try body(enc) } } catch { enc.endEncoding(); throw error }
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            if let e = cmd.error { throw MetalChickenError.commandBufferFailed(e.localizedDescription) }
            return cmd.gpuEndTime - cmd.gpuStartTime
        }
        _ = try once(1)
        return try once(reps) / Double(reps)
    }

    /// Profile from the session's own labelled work items (hybrid models):
    /// every item of one real step is timed on its own (replaying an item is
    /// harmless: recurrent state goes slot to slot, caches are positional),
    /// then items are summed by label. Host actions (the CPU n-gram lookup)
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
            var order: [String] = []
            var sums: [String: (seconds: Double, count: Int, bytes: Int)] = [:]
            func add(_ label: String, _ seconds: Double, _ bytes: Int) {
                if sums[label] == nil { order.append(label) }
                let e = sums[label] ?? (0, 0, 0)
                sums[label] = (e.seconds + seconds, e.count + 1, e.bytes + bytes)
            }
            for seg in segs {
                for w in seg.work { add(w.label, try gpuTime(reps: reps) { try w.body($0) }, w.bytes) }
                if let host = seg.host {
                    try host()
                    let t0 = Date()
                    for _ in 0..<reps { try host() }
                    add("n-gram lookup (CPU)", Date().timeIntervalSince(t0) / Double(reps), 0)
                }
            }
            return order.map { l in
                let e = sums[l]!
                return .init(name: l, seconds: e.seconds / Double(e.count), count: e.count, bytes: e.bytes / e.count)
            }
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
