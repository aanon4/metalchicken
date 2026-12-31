import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Attention caches of split rows (`AttentionCache.Format.split`): the bits of
/// float32 caches from every kernel that reads them, and from whole requests.
@Suite struct SplitCacheTests {
    typealias Shape = FastIndexedAttentionTests.Shape
    /// Rows of `width` floats as split rows, in as many floats. `rest`: NaN
    /// instead of what rounding left.
    static func split(_ x: [Float], width: Int, rest: Bool = true) -> [Float] {
        var out = [Float](repeating: 0, count: x.count)
        out.withUnsafeMutableBytes { raw in
            let h = raw.bindMemory(to: Float16.self)
            for i in x.indices {
                let r = i / width, c = i % width, a = Float16(x[i])
                h[r * 2 * width + c] = a
                h[r * 2 * width + width + c] = rest ? Float16(x[i] - Float(a)) : .nan
            }
        }
        return out
    }
    static func bits(_ x: [Float]) -> [UInt32] { x.map(\.bitPattern) }

    /// Rows of several sequences, each to its own place and nowhere else.
    @Test func scatter() throws {
        let ctx = try MetalContext(), ops = Ops(context: ctx), width = 136, rows = 9
        let x = SharedRowsTests.randoms(rows * width, 5).enumerated().map { $1 * [1, 1e-6, 300][$0 % 3] }
        let targets = [(srcRow: 4, rows: 5, at: 2), (srcRow: 0, rows: 1, at: 0), (srcRow: 1, rows: 3, at: 7)]
        let xb = try ctx.floatBuffer(x), out = try targets.map { _ in try ctx.floatBuffer([Float](repeating: 7, count: 12 * width)) }
        try ctx.run { enc in
            try ops.scatterRows(enc, BufferSlice(xb), width: width, rows: rows, targets: zip(targets, out).map {
                ($0.srcRow, $0.rows, BufferSlice($1, offset: $0.at * width * 4))
            }, split: true)
        }
        for (t, b) in zip(targets, out) {
            var want = [Float](repeating: 7, count: 12 * width)
            want.replaceSubrange(t.at * width..<(t.at + t.rows) * width, with: Self.split(Array(x[(t.srcRow * width)..<((t.srcRow + t.rows) * width)]), width: width))
            #expect(Self.bits(b.floats(count: 12 * width)) == Self.bits(want))
        }
    }

    @Test(arguments: AttendTensorTests.shapes + [Shape(heads: 16, kvHeads: 2, headDim: 256, ratio: 4), Shape(heads: 8, kvHeads: 8, headDim: 64, ratio: 4, sinks: true)])
    func promptChunks(_ sh: Shape) throws {
        let c = AttendTensorTests.Case(sh, n: 401, pick: { p, g in g == 0 || FastIndexedAttentionTests.selected(pos: p, group: g) })
        let chunks = [66, 17, 230, 88]
        #expect(try Self.bits(c.run(chunks: chunks, format: .split)) == Self.bits(c.run(chunks: chunks)))
    }

    @Test(arguments: StepAttentionTests.shapes) func steps(_ sh: Shape) throws {
        let c = StepAttentionTests.Case(sh, n: 1500, pick: StepAttentionTests.pick)
        let parts = [StepAttentionTests.Part(at: 0, tokens: 3), .init(at: 61, tokens: 6), .init(at: 1277, tokens: 8)]
        let plain = try StepAttentionTests.run(c, parts, budget: 1500)
        #expect(try StepAttentionTests.run(c, parts, budget: 1500, format: .split).map(Self.bits) == plain.map(Self.bits))
    }

    /// This chip's own settings in 16 bits, with caches of either format.
    static func model(_ m: ReferenceHarnessTests.Model, split: Bool, _ change: (inout KernelTuning) -> Void = { _ in }) throws -> MetalChicken.Model {
        var t = KernelTuning.builtIn(for: try MetalContext().info)
        t.numerics.attentionBits = 16
        change(&t)
        let model = try MetalChicken.Model(directory: m.weights, context: MetalContext(tuning: t))
        model.ops.narrowCaches = split
        return model
    }
    static let models = ReferenceHarnessTests.endToEndModels.filter { m in ["synthetic-qwen4-wide", "synthetic-qwen3", "synthetic-gpt-oss"].contains(m.name) }

    /// Which sessions have them: only where nothing else reads the cache.
    @Test func whichCaches() throws {
        let wide = try #require(Self.models.first { $0.name == "synthetic-qwen4-wide" })
        func splits(_ change: (inout KernelTuning) -> Void, ops: (Ops) -> Void = { _ in }) throws -> [Bool] {
            let model = try Self.model(wide, split: true, change)
            ops(model.ops)
            let r = try model.makeSession(maxContext: 64).hybrid!
            return r.attnCaches.values.map { $0.format == .split } + [r.mtp.map { $0.cache.format == .split }].compactMap { $0 }
        }
        let m5 = try MetalContext().tuning.numerics.attentionTensorFrom > 0
        let own = try splits { _ in }
        #expect(own.allSatisfy { $0 == m5 } && own.count >= 2)
        #expect(try splits { $0.numerics.tensorHalves = 2 }.allSatisfy { !$0 })
        #expect(try splits { $0.numerics.decodeKernels = .fast }.allSatisfy { !$0 })
        #expect(try splits { $0.numerics.attentionKernels = .reference }.allSatisfy { !$0 })
        #expect(try splits { $0.numerics.matmulMinRows = 9 }.allSatisfy { !$0 }, "chunks of 9 to 23 tokens run elsewhere")
        #expect(try splits({ _ in }, ops: { $0.fusedDecode = false }).allSatisfy { !$0 })
    }

    /// Chunks of every kind beside sessions that decode: the same logits.
    @Test(arguments: ReferenceHarnessTests.endToEndModels) func sameLogits(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        func logits(_ split: Bool) throws -> [[UInt32]] {
            let model = try Self.model(m, split: split), batch = try model.makeBatch(maxContext: 192)
            let s = try (0..<4).map { try model.makeSession(maxContext: 192, requestID: $0, maxWindow: 1, speculative: false, batch: batch) }
            var out: [[UInt32]] = []
            func step(_ entries: [(Int, Int)]) throws {
                let rows = entries.map { e -> StepManifest.Entry in
                    let at = s[e.0].position
                    return .init(requestID: e.0, tokens: (0..<e.1).map { (at + $0) * 17 % 190 + e.0 + 2 }, startPosition: at, logits: .all)
                }
                out += try batch.run(StepManifest(step: out.count, entries: rows), sessions: entries.map { s[$0.0] }).map { $0.map(\.bitPattern) }
            }
            for entries in [[(0, 40)], [(0, 25), (1, 3), (2, 1)], [(2, 9), (0, 1), (1, 47), (3, 24)], [(1, 1), (3, 2), (0, 33)], [(0, 1), (1, 1), (2, 1), (3, 7)], [(1, 1)]] {
                try step(entries)
            }
            return out
        }
        #expect(try logits(true) == logits(false), "\(m.name)")
    }

    /// Requests whose sessions grow, are paused, saved to disk and restored, with
    /// drafts kept and dropped: the same tokens and log-probabilities.
    @Test(arguments: models) func sameRequests(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        let ids = try ReferenceFixture(m.name).inputIDs
        func run(_ split: Bool, truth: [[Int]] = []) throws -> (tokens: [[Int]], logprobs: [[UInt32]]) {
            let dir = PrefixCacheTests.tempDir()
            defer { try? FileManager.default.removeItem(at: dir) }
            let model = try Self.model(m, split: split)
            var tokens: [Int: [Int]] = [:], logprobs: [Int: [UInt32]] = [:]
            var c = Scheduler.Config(maxContext: 256, chunkTokens: 40, maxSessions: 2,
                                     prefixCache: .init(memoryBytes: 0, directory: dir, diskBytes: 1 << 30, minTokens: 1), decodeStepCosts: [])
            c.growBy = 64
            c.preemption = .init(timeSlice: nil, store: .init(memoryBytes: 0, directory: dir, diskBytes: 1 << 30))
            let s = try Scheduler(model: model, config: c, onEvent: { e in
                if case .token(let id, let t, let l) = e {
                    tokens[id, default: []].append(t)
                    logprobs[id, default: []].append(l!.logprob.bitPattern)
                }
            }).scrubbing()
            s.draftOverride = { id, out in !truth.isEmpty && out.count % 3 != 0 && out.count < truth[id].count ? truth[id][out.count] : 1 }
            let first = SchedulerTests.prompt(ids, 0, 90)
            for (i, n) in [90, 45].enumerated() {
                _ = try s.submit(prompt: i == 0 ? first : SchedulerTests.prompt(ids, i, n), maxNewTokens: i == 0 ? 120 : 60, stopAtEOS: false, logprobs: 0, priority: 1)
            }
            for _ in 0..<12 { try s.step() }
            _ = try s.submit(prompt: SchedulerTests.prompt(ids, 2, 70), maxNewTokens: 20, stopAtEOS: false, logprobs: 0, priority: 0)
            try s.runUntilIdle()
            _ = try s.submit(prompt: first + tokens[0]! + [5, 6, 7], maxNewTokens: 30, stopAtEOS: false, logprobs: 0, priority: 0)
            try s.runUntilIdle()
            #expect(s.pauses > 0 && s.runner.grown > 0 && s.prefixCacheStats!.hits > 0, "\(s.pauses) \(s.runner.grown) \(s.prefixCacheStats!)")
            return ((0..<4).map { tokens[$0]! }, (0..<4).map { logprobs[$0]! })
        }
        let truth = try run(false).tokens, a = try run(true, truth: truth), b = try run(false, truth: truth)
        #expect(a.tokens == truth && b.tokens == truth && a.logprobs == b.logprobs, "\(m.name)")
        #expect(a.tokens.map(\.count) == [120, 60, 20, 30])
    }
}
