import Foundation
import Metal

/// Measures `KernelTuning.performance` settings on this Mac with a real
/// model's shapes (`metalchicken tune`). Only performance settings are tuned:
/// each value gives identical results, so any node may tune for itself
/// without disturbing a cluster's agreement (`numerics` never change here).
/// A value replaces the starting one only if it is more than `margin`
/// faster, so measurement noise does not flip settings from run to run.
public struct Tuner {
    public let directory: URL
    public let start: KernelTuning
    /// Relative speed-up a candidate needs to replace the current value.
    public var margin = 0.02
    /// Context lengths (cached positions) for the attention shape sweep.
    public var contexts = [32, 500, 1000, 2000, 4000, 8000]
    /// Progress lines as measurements finish.
    public var log: (String) -> Void = { print($0) }

    public init(directory: URL, start: KernelTuning) {
        self.directory = directory
        self.start = start
    }

    public struct Result: Sendable {
        public var tuning: KernelTuning
        /// One line per decision.
        public var report: [String]
    }

    public func run() throws -> Result {
        let arch = try ModelArchitecture.load(contentsOf: directory.appendingPathComponent("config.json"))
        guard arch.isDeepseekShaped else {
            throw ConfigError.unsupported("tuning \(arch.modelType): only MLA models are tuned so far")
        }
        var t = start
        var report: [String] = []
        try tuneExpertTiles(&t, &report)
        try tuneAttentionShapes(&t, &report)
        try tuneTokensPerGroup(&t, &report)
        try tuneFusedDecode(&t, &report)
        return Result(tuning: t, report: report)
    }

    // MARK: Timing

    /// GPU seconds per repetition of `body`: median of `samples` command
    /// buffers of `reps` repetitions each (after one warm-up buffer).
    static func gpuTime(_ ctx: MetalContext, reps: Int = 4, samples: Int = 5,
                        _ body: (MTLComputeCommandEncoder) throws -> Void) throws -> Double {
        func once() throws -> Double {
            guard let cmd = ctx.queue.makeCommandBuffer(), let enc = cmd.makeComputeCommandEncoder() else {
                throw MetalChickenError.commandBufferFailed("tune")
            }
            do { for _ in 0..<reps { try body(enc) } } catch { enc.endEncoding(); throw error }
            enc.endEncoding()
            cmd.commit()
            cmd.waitUntilCompleted()
            if let e = cmd.error { throw MetalChickenError.commandBufferFailed(e.localizedDescription) }
            return (cmd.gpuEndTime - cmd.gpuStartTime) / Double(reps)
        }
        _ = try once()
        let times = try (0..<samples).map { _ in try once() }.sorted()
        return times[samples / 2]
    }

    /// The candidate to keep: the fastest, unless the current value is within `margin` of it.
    func pick<T: Equatable>(_ times: [(T, Double)], current: T) -> T {
        guard let best = times.min(by: { $0.1 < $1.1 }) else { return current }
        guard let cur = times.first(where: { $0.0 == current }) else { return best.0 }
        return best.1 < cur.1 * (1 - margin) ? best.0 : current
    }

    func ms(_ s: Double) -> String { String(format: "%.3f ms", s * 1e3) }

    func load(_ t: KernelTuning) throws -> Model {
        try Model(directory: directory, context: MetalContext(tuning: t))
    }

    // MARK: Sweeps

    /// Batched expert tile (EMM_ROWS x EMM_K): one MoE layer, a 512-token chunk.
    func tuneExpertTiles(_ t: inout KernelTuning, _ report: inout [String]) throws {
        let probe = try load(t)
        guard let li = probe.layers.firstIndex(where: { if case .moe = $0.ffn { true } else { false } }) else {
            report.append("expert tile: no MoE layers, kept \(t.performance.expertTileRows)x\(t.performance.expertTileK)")
            return
        }
        let tokens = 512, h = probe.arch.hiddenSize
        var times: [([Int], Double)] = []
        for rows in [16, 32, 64] {
            for k in [8, 16, 32] {
                var c = t
                c.performance.expertTileRows = rows
                c.performance.expertTileK = k
                // TensorOps tiles ignore these: measure the kernels that use them.
                if c.numerics.expertKernels == .tensor { c.numerics.expertKernels = .fast }
                let model = try load(c)
                guard case .moe(let w) = model.layers[li].ffn, let moe = model.moe else { continue }
                let ctx = model.context
                let s = try MoEScratch(context: ctx, spec: w.spec, hidden: h, maxTokens: tokens)
                let x = try ctx.floatBuffer((0..<(tokens * h)).map { Float(($0 * 7919) % 13) * 0.1 - 0.6 })
                let out = try ctx.floatBuffer(count: tokens * h)
                let sec = try Self.gpuTime(ctx, reps: 2) { enc in
                    try moe.encode(enc, ops: model.ops, weights: w, x: BufferSlice(x), out: BufferSlice(out),
                                   tokens: tokens, scratch: s)
                }
                log("  expert tile \(rows)x\(k): \(ms(sec))")
                times.append(([rows, k], sec))
            }
        }
        let cur = [t.performance.expertTileRows, t.performance.expertTileK]
        let best = pick(times, current: cur)
        t.performance.expertTileRows = best[0]
        t.performance.expertTileK = best[1]
        report.append("expert tile: \(best[0])x\(best[1]) (was \(cur[0])x\(cur[1]))")
    }

    /// Head-batched attention: time each (paired, threads) shape at each
    /// context, then choose the thresholds and thread counts that minimise
    /// the summed time relative to the best shape at each context.
    func tuneAttentionShapes(_ t: inout KernelTuning, _ report: inout [String]) throws {
        let model = try load(t)
        let ctx = model.context, m = model.mla!, h = model.arch.hiddenSize
        guard m.numHeads % 8 == 0 else {
            report.append("attention shape: heads \(m.numHeads) not a multiple of 8 (no head-batched kernel), kept")
            return
        }
        let maxThreads = ctx.info.maxThreadsPerThreadgroup / 32 * 32
        let threads = [256, 512, 1024].filter { $0 <= maxThreads }
        let attn = model.attention!, w = model.layers[min(1, model.layers.count - 1)].attention!
        let contexts = contexts.filter { $0 + 1 <= model.arch.maxPositionEmbeddings }
        let x = try ctx.floatBuffer((0..<h).map { Float(($0 * 31) % 17) * 0.1 - 0.8 })
        let out = try ctx.floatBuffer(count: h)
        struct Shape: Hashable { let paired: Bool, threads: Int }
        var timing: [Shape: [Double]] = [:]
        var groups: [Int] = []
        for c in contexts {
            let cache = try KVCache(context: ctx, spec: m, numLayers: 1, maxPositions: c + 1)
            let scratch = try MLAScratch(context: ctx, spec: m, maxTokens: 1, maxContext: c + 1)
            let pos = try ctx.int32Buffer([Int32(c)])
            groups.append((c + 1 + MLAAttention.splitKeys - 1) / MLAAttention.splitKeys)
            for paired in [false, true] {
                for th in threads {
                    attn.headBatchedShape = (paired, th)
                    defer { attn.headBatchedShape = nil }
                    let sec = try Self.gpuTime(ctx) { enc in
                        try attn.encode(enc, ops: model.ops, weights: w, x: BufferSlice(x), out: BufferSlice(out),
                                        tokens: 1, startPosition: c, positions: BufferSlice(pos),
                                        cache: cache.layers[0], scratch: scratch)
                    }
                    timing[Shape(paired: paired, threads: th), default: []].append(sec)
                }
            }
            log("  attention at context \(c): " + threads.flatMap { th in [false, true].map { p in
                "\(p ? "paired" : "single")/\(th) \(ms(timing[Shape(paired: p, threads: th)]!.last!))" } }
                .joined(separator: ", "))
        }
        typealias Performance = KernelTuning.Performance
        let best = contexts.indices.map { i in timing.values.map { $0[i] }.min()! }
        // Cost of a rule: sum over contexts of its shape's time / best time.
        func cost(_ p: Performance) -> Double {
            contexts.indices.reduce(0) { acc, i in
                let g = groups[i]
                let shape = Shape(paired: g >= p.attentionPairedFrom,
                                  threads: g < p.attentionNarrowFrom ? p.attentionWideThreads : p.attentionNarrowThreads)
                return acc + (timing[shape]?[i] ?? .infinity) / best[i]
            }
        }
        let cuts = Array(Set(groups + [Int.max / 2])).sorted()
        var bestRule = t.performance, bestCost = cost(t.performance)
        let startCost = bestCost
        for pairedFrom in cuts {
            for narrowFrom in cuts {
                for wide in threads {
                    for narrow in threads {
                        var p = t.performance
                        p.attentionPairedFrom = pairedFrom
                        p.attentionNarrowFrom = narrowFrom
                        p.attentionWideThreads = wide
                        p.attentionNarrowThreads = narrow
                        let c = cost(p)
                        if c < bestCost - 1e-12 { bestCost = c; bestRule = p }
                    }
                }
            }
        }
        let n = Double(contexts.count)
        if bestCost < startCost * (1 - margin) {
            t.performance = bestRule
            report.append(String(format: "attention shape: paired from %d threadgroups, %d threads below %d, %d from it (%.1f%% over the best per context; was %.1f%%)",
                                 bestRule.attentionPairedFrom, bestRule.attentionWideThreads, bestRule.attentionNarrowFrom,
                                 bestRule.attentionNarrowThreads, 100 * (bestCost / n - 1), 100 * (startCost / n - 1)))
        } else {
            report.append(String(format: "attention shape: kept (%.1f%% over the best per context)", 100 * (startCost / n - 1)))
        }
    }

    /// Tokens per head-batched threadgroup in a 512-token prefill chunk.
    func tuneTokensPerGroup(_ t: inout KernelTuning, _ report: inout [String]) throws {
        let model = try load(t)
        let ctx = model.context, m = model.mla!, h = model.arch.hiddenSize
        let maxPer = max(1, MLAAttention.headBatchedMaxRows / m.numHeads)
        guard m.numHeads % 8 == 0, maxPer > 1 else {
            report.append("attention tokens per group: one fits (heads \(m.numHeads)), kept")
            return
        }
        let tokens = min(512, model.arch.maxPositionEmbeddings)
        let cache = try KVCache(context: ctx, spec: m, numLayers: 1, maxPositions: tokens)
        let scratch = try MLAScratch(context: ctx, spec: m, maxTokens: tokens, maxContext: tokens)
        let pos = try ctx.int32Buffer((0..<tokens).map(Int32.init))
        let x = try ctx.floatBuffer((0..<(tokens * h)).map { Float(($0 * 31) % 17) * 0.1 - 0.8 })
        let out = try ctx.floatBuffer(count: tokens * h)
        let w = model.layers[min(1, model.layers.count - 1)].attention!
        var times: [(Int, Double)] = []
        for per in [1, 2, 4, 8, 16, 32, 64] where per <= maxPer {
            model.attention.attentionTokensPerGroup = per
            let sec = try Self.gpuTime(ctx, reps: 2) { enc in
                try model.attention.encode(enc, ops: model.ops, weights: w, x: BufferSlice(x), out: BufferSlice(out),
                                           tokens: tokens, startPosition: 0, positions: BufferSlice(pos),
                                           cache: cache.layers[0], scratch: scratch)
            }
            log("  attention tokens per group \(per): \(ms(sec))")
            times.append((per, sec))
        }
        let cur = min(t.performance.attentionTokensPerGroup, maxPer)
        let best = pick(times, current: cur)
        let was = t.performance.attentionTokensPerGroup
        report.append("attention tokens per group: \(best) (was \(was)" + (cur != was ? ", \(cur) effective with \(m.numHeads) heads)" : ")"))
        t.performance.attentionTokensPerGroup = best
    }

    /// Fused decode kernels: whole decode steps, alternating on and off.
    func tuneFusedDecode(_ t: inout KernelTuning, _ report: inout [String]) throws {
        let model = try load(t)
        let session = try model.makeSession(maxContext: 200, maxChunk: 64)
        _ = try session.forward([Int](repeating: 1, count: 32))
        var times: [Bool: [Double]] = [true: [], false: []]
        for round in 0..<20 {
            let fused = round % 2 == 0
            model.ops.fusedDecode = fused
            for _ in 0..<4 {
                session.writeInputs(slot: 0, tokens: [1], startPosition: session.position)
                let s = try session.encodeStep(tokens: 1, slot: 0, headRows: 1, sample: nil)
                try session.finish(s)
                times[fused]!.append(s.buffers[0].gpuEndTime - s.buffers[0].gpuStartTime)
            }
        }
        let med = times.mapValues { v in v.sorted()[v.count / 2] }
        log("  decode step fused \(ms(med[true]!)), separate \(ms(med[false]!))")
        let best = pick([(true, med[true]!), (false, med[false]!)], current: t.performance.fusedDecode)
        report.append("fused decode: \(best) (was \(t.performance.fusedDecode))")
        t.performance.fusedDecode = best
    }
}

extension KernelTuning {
    /// JSON holding only the `performance` section (what `metalchicken tune` writes).
    public var performanceJSON: String {
        let e = JSONEncoder()
        e.outputFormatting = [.prettyPrinted, .sortedKeys]
        struct Only: Encodable { let performance: Performance }
        return String(decoding: try! e.encode(Only(performance: performance)), as: UTF8.self)
    }
}
