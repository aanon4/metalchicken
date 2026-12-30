import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Looped models (`LoopSpec`, Dory2) on the synthetic-dory2 fixture; the
/// whole-model tests run it too, at its config's 3 loops.
@Suite struct LoopTests {
    static let model = ReferenceHarnessTests.Model(
        name: "synthetic-dory2", weights: TestPaths.fixtures.appendingPathComponent("models/synthetic-dory2"), available: true)

    static func load(loops: Int?) throws -> Model {
        try Model(directory: model.weights, context: MetalContext.accurate(), loops: loops)
    }

    @Test(arguments: [1, 2, 4])
    func everyLoopCountMatchesTheReference(_ loops: Int) throws {
        let m = try Self.load(loops: loops), ref = try ReferenceFixture(Self.model.name)
        #expect(m.arch.loop?.count == loops && m.layers.count == 8 + 3 * (loops - 1))
        let logits = try m.makeSession(maxContext: 64).forward(ref.inputIDs, logits: .all)
        let c = Comparison(logits, try ref.activation("logits.loops\(loops)").values, atol: 1e-4, rtol: 1e-3)
        #expect(c.passed, "\(loops) loops: \(c)")
    }

    @Test func unrollingKeepsSourcesAndPasses() throws {
        let arch = try ModelArchitecture.load(directory: Self.model.weights)
        #expect(arch.numLayers == 8 && arch.loop?.count == 3)
        let u = try arch.unrolled(loops: 2)
        #expect(u.layers.map(\.index) == Array(0..<11))
        #expect(u.layers.map(\.source) == [0, 1, 2, 3, 4, 2, 3, 4, 5, 6, 7])
        #expect(u.layers.map(\.pass) == [nil, nil, 0, 0, 0, 1, 1, 1, 1, 1, 1])
        #expect(try arch.unrolled().numLayers == 14)
    }

    @Test func badLoopCountsAreRefused() throws {
        for n in [0, 5] { #expect(throws: ConfigError.self) { try Self.load(loops: n) } }
        let other = TestPaths.fixtures.appendingPathComponent("models/synthetic-llama")
        #expect(throws: ConfigError.self) { try Model(directory: other, context: MetalContext.accurate(), loops: 2) }
        var c = try JSONSerialization.jsonObject(with: Data(contentsOf: Self.model.weights.appendingPathComponent("config.json"))) as! [String: Any]
        c["recurrent_kv_cache_mode"] = "last_loop"
        let json = try JSONSerialization.data(withJSONObject: c)
        #expect(throws: ConfigError.self) { try ModelArchitecture.parse(json: json) }
    }

    /// Long prompts through the matrix and chunked kernels against one token at a time.
    @Test(arguments: [7, 40, 130])
    func chunksAgreeWithSingleTokens(_ chunk: Int) throws {
        let m = try Self.load(loops: 2)
        let ids = (0..<130).map { ($0 * 37 + $0 * $0) % 254 + 2 }
        let a = try m.makeSession(maxContext: 160, maxChunk: chunk), b = try m.makeSession(maxContext: 160, maxChunk: 8)
        var x: [Float] = [], y: [Float] = []
        for s in stride(from: 0, to: ids.count, by: chunk) { x = try a.forward(Array(ids[s..<min(s + chunk, ids.count)])) }
        for t in ids { y = try b.forward([t]) }
        let c = Comparison(x, y, atol: 2e-3, rtol: 1e-3)
        #expect(c.passed, "chunks of \(chunk): \(c)")
    }

    /// Decode-sized steps give the same bits in any split: the recurrence is
    /// chosen by a step's tokens, not by the updates they make (3 each).
    @Test func decodeSizedSplitsKeepTheBits() throws {
        let m = try Self.load(loops: 2), ids = (0..<24).map { ($0 * 37 + 5) % 254 + 2 }
        func run(_ n: Int) throws -> [UInt32] {
            let s = try m.makeSession(maxContext: 64)
            var x: [Float] = []
            for i in stride(from: 0, to: ids.count, by: n) { x = try s.forward(Array(ids[i..<(i + n)])) }
            return x.map(\.bitPattern)
        }
        let one = try run(1)
        for n in [3, 8, 12] { #expect(try run(n) == one, "\(n) tokens at a time") }
    }

    /// A snapshot of one loop count is not another's.
    @Test func prefixCacheKnowsTheLoopCount() throws {
        let dir = PrefixCacheTests.tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let ids = try [2, 3, 2].map {
            try PrefixCacheTests.scheduler(Self.load(loops: $0), dir, log: SchedulerTests.Log()).runner.prefixCache!.identity
        }
        #expect(ids[0] == ids[2] && ids[0] != ids[1])
    }

    /// DeltaProduct steps of 2 and 3 tokens that keep the states inside them
    /// (drafts): the outputs and states of single-token steps, bit for bit.
    @Test(arguments: [KernelFamily.fast, .reference])
    func statesInsideAStep(_ kernels: KernelFamily) throws {
        let m = try Self.load(loops: 1), ops = Ops(context: m.context), h = m.arch.hiddenSize
        ops.deltaNetKernels = kernels
        guard case .deltaProduct(let w) = m.layers[0].mixer else { Issue.record("layer 0"); return }
        var rng = SplitMix(seed: 12)
        let x = try m.context.floatBuffer((0..<(3 * h)).map { _ in Float(rng.normal()) })
        let scratch = try DeltaProductScratch(context: m.context, spec: w.spec, maxTokens: 3)
        func run(_ state: DeltaNetState, _ out: MTLBuffer, first: Int, tokens: Int, from: Int, to: Int, mid: Int? = nil, mid2: Int? = nil) throws {
            try m.context.run { enc in
                try ops.deltaProduct(enc, w: w, x: BufferSlice(x, offset: first * h * 4), out: BufferSlice(out, offset: first * h * 4),
                                     tokens: tokens, sequences: [.init(row: 0, tokens: tokens, state: state, from: from, to: to,
                                                                       mid: mid, mid2: mid2)], eps: 1e-5, scratch: scratch)
            }
        }
        let one = try DeltaNetState(context: m.context, spec: w.spec, slots: 4), y1 = try m.context.floatBuffer(count: 3 * h)
        one.clear(slot: 0)
        for t in 0..<3 { try run(one, y1, first: t, tokens: 1, from: t, to: t + 1) }
        let count = one.recurrent[0].length / 4
        func bits(_ b: MTLBuffer, _ n: Int) -> [UInt32] { b.floats(count: n).map(\.bitPattern) }
        for n in [2, 3] {
            let s = try DeltaNetState(context: m.context, spec: w.spec, slots: 4), y = try m.context.floatBuffer(count: 3 * h)
            s.clear(slot: 0)
            try run(s, y, first: 0, tokens: n, from: 0, to: 3, mid: 1, mid2: n == 3 ? 2 : nil)
            #expect(bits(y, n * h) == bits(y1, n * h), "\(n) tokens: outputs")
            for (slot, t) in [(1, 1), (2, 2), (3, n)] where slot != 2 || n == 3 {
                #expect(bits(s.recurrent[slot], count) == bits(one.recurrent[t], count), "\(n) tokens: state after \(t)")
            }
            #expect(bits(s.conv[3], 1) == bits(one.conv[n], 1))
        }
    }
}
