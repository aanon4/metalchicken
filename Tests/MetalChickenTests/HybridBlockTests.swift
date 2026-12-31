import Foundation
import Metal
import Testing
@testable import MetalChicken

/// GPU reference kernels for the Qwen4 blocks, each fed the fixture's own
/// inputs and compared with the fixture's outputs (synthetic-qwen4).
@Suite struct HybridBlockTests {
    final class Setup {
        let ctx: MetalContext
        let ops: Ops
        let arch: ModelArchitecture
        let w: ModelWeights
        let ref: ReferenceFixture
        let invFreq: MTLBuffer
        var h: Int { arch.hiddenSize }
        var n: Int { arch.residual.streams }
        var t: Int { ref.inputIDs.count }
        var eps: Float { arch.rmsNormEps }

        init() throws {
            ctx = try MetalContext.accurate()
            ops = Ops(context: ctx)
            ops.linearKernels = .reference
            let dir = Qwen4ReferenceTests.weights
            arch = try ModelArchitecture.load(contentsOf: dir.appendingPathComponent("config.json"))
            w = ModelWeights(store: try WeightStore(directory: dir), device: ctx.device)
            ref = try ReferenceFixture(Qwen4ReferenceTests.name)
            invFreq = try ctx.floatBuffer(arch.rope.inverseFrequencies().map(Float.init))
        }
        func act(_ name: String) throws -> [Float] { try ref.activation(name).values }
        func run(_ body: (MTLComputeCommandEncoder) throws -> Void) throws {
            let cmd = ctx.queue.makeCommandBuffer()!, enc = cmd.makeComputeCommandEncoder()!
            try body(enc)
            enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
            if let e = cmd.error { throw e }
        }
        func positions(_ range: Range<Int>) throws -> MTLBuffer { try ctx.int32Buffer(range.map(Int32.init)) }
    }

    /// 4-bit hyper-connections have no kernels (Archive/Kernels/hyper): refused, by name.
    @Test func int4HyperConnectionsAreRefused() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("int4-hyper-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let h = 32, n = 2, rank = 32, ctx = try MetalContext.accurate()
        func floats(_ name: String, _ shape: [Int]) -> SafeTensorsWriter.Tensor {
            .init(name: "x.\(name)", dtype: .bf16, shape: shape, data: Data(count: 2 * shape.reduce(1, *)))
        }
        func load(int4: Bool) throws -> HyperWeights {
            var t = [floats("hc_norm.weight", [n * h]), floats("block_inject_weight.weight", [n, n * h]), floats("input_mix_weight_up.weight", [n * h, rank])]
            t += int4 ? [.init(name: "x.input_mix_weight_down.weight_packed", dtype: .i32, shape: [rank, n * h / 8], data: Data(count: rank * n * h / 2)),
                         floats("input_mix_weight_down.weight_scale", [rank, n * h / 32])] : [floats("input_mix_weight_down.weight", [rank, n * h])]
            try SafeTensorsWriter.write(t, to: dir.appendingPathComponent("model.safetensors"))
            return try HyperWeights(weights: ModelWeights(store: try WeightStore(directory: dir), device: ctx.device), prefix: "x", hidden: h, streams: n,
                                    rank: rank, inject: true, quantization: .int4Grouped(groupSize: 32, ignore: []))
        }
        _ = try load(int4: false)
        let e = #expect(throws: ConfigError.self) { try load(int4: true) }
        #expect("\(try #require(e))".contains("hyper-connections must be float"))
    }

    @Test func hyperConnections() throws {
        let s = try Setup()
        guard case .hyper(let n, let rank) = s.arch.residual else { Issue.record("residual"); return }
        let scratch = try HyperScratch(context: s.ctx, maxTokens: s.t, hidden: s.h, streams: n, rank: rank)
        let mixed = try s.ctx.floatBuffer(count: s.t * s.h)
        for l in s.arch.layers {
            let a = "layers.\(l.index)", p = "model.layers.\(l.index)"
            var input = try s.act("\(a).input")
            if s.arch.ngram?.layer == l.index { input = zip(input, try s.act("\(a).ple_out")).map(+) }
            let streams = try s.ctx.floatBuffer(input)
            let hw = try HyperWeights(weights: s.w, prefix: "\(p).attn_hyper_connection", hidden: s.h, streams: n,
                                      rank: rank, inject: true)
            try s.run { enc in
                try s.ops.hyperRead(enc, w: hw, streams: BufferSlice(streams), mixed: BufferSlice(mixed), tokens: s.t,
                                    hidden: s.h, count: n, norm: s.arch.norm, scratch: scratch)
            }
            expectClose(mixed.floats(count: s.t * s.h), try s.act("\(a).attn_in"), atol: 1e-5, rtol: 1e-4, "\(a) attn_in")
            let inj = scratch.inject.floats(count: s.t * n).map { 2 / (1 + exp(-$0 / Float(n))) }
            expectClose(inj, try s.act("\(a).attn_inject"), atol: 1e-6, rtol: 1e-5, "\(a) attn_inject")
            // Write the reference block output back with these weights.
            let y = try s.ctx.floatBuffer(try s.act("\(a).attn_out"))
            try s.run { enc in
                try s.ops.hyperWrite(enc, streams: BufferSlice(streams), y: BufferSlice(y), tokens: s.t, hidden: s.h,
                                     count: n, scratch: scratch)
            }
            let want = Qwen4ReferenceTests.hyperWrite(input, try s.act("\(a).attn_out"), try s.act("\(a).attn_inject"),
                                                      h: s.h, n: n)
            expectClose(streams.floats(count: s.t * n * s.h), want, atol: 1e-5, rtol: 1e-5, "\(a) write")
        }
    }

    /// Runs `body(start, count, from, to)` over the sequence in these chunks.
    static func chunks(_ sizes: [Int], total: Int) -> [(start: Int, count: Int)] {
        var out: [(Int, Int)] = [], start = 0
        for c in sizes where start < total { out.append((start, min(c, total - start))); start += min(c, total - start) }
        while start < total { out.append((start, 1)); start += 1 }
        return out
    }

    @Test(arguments: [[40], [7, 9, 4], [13, 2]])
    func deltaNet(chunking: [Int]) throws {
        let s = try Setup()
        for l in s.arch.layers {
            guard case .gatedDeltaNet(let d) = l.mixer else { continue }
            let a = "layers.\(l.index)"
            let dw = try DeltaNetWeights(weights: s.w, prefix: "model.layers.\(l.index).linear_attn", spec: d, hidden: s.h)
            let state = try DeltaNetState(context: s.ctx, spec: d, slots: 3)
            for k in 0..<3 { state.clear(slot: k) }
            let scratch = try DeltaNetScratch(context: s.ctx, spec: d, maxTokens: s.t)
            let x = try s.ctx.floatBuffer(try s.act("\(a).attn_in"))
            let out = try s.ctx.floatBuffer(count: s.t * s.h)
            for (i, c) in Self.chunks(chunking, total: s.t).enumerated() {
                try s.run { enc in
                    try s.ops.deltaNet(enc, w: dw, x: BufferSlice(x, offset: c.start * s.h * 4),
                                       out: BufferSlice(out, offset: c.start * s.h * 4), tokens: c.count, state: state,
                                       from: i % 3, to: (i + 1) % 3, eps: s.eps, scratch: scratch)
                }
            }
            expectClose(out.floats(count: s.t * s.h), try s.act("\(a).attn_out"), atol: 1e-4, rtol: 1e-3,
                        "\(a) deltanet \(chunking)")
        }
    }

    @Test(arguments: [[40], [7, 9, 4], [13, 2]])
    func attention(chunking: [Int]) throws {
        let s = try Setup()
        for l in s.arch.layers {
            guard case .attention(let spec) = l.mixer else { continue }
            let a = "layers.\(l.index)"
            let aw = try AttentionWeights(weights: s.w, prefix: "model.layers.\(l.index).self_attn", spec: spec,
                                                 hidden: s.h)
            let cache = try AttentionCache(context: s.ctx, spec: spec, maxPositions: 64)
            let scratch = try AttentionScratch(context: s.ctx, spec: spec, maxTokens: s.t, maxPositions: 64)
            let x = try s.ctx.floatBuffer(try s.act("\(a).attn_in"))
            let out = try s.ctx.floatBuffer(count: s.t * s.h)
            for c in Self.chunks(chunking, total: s.t) {
                let pos = try s.positions(c.start..<(c.start + c.count))
                try s.run { enc in
                    try s.ops.attention(enc, w: aw, x: BufferSlice(x, offset: c.start * s.h * 4),
                                               out: BufferSlice(out, offset: c.start * s.h * 4), tokens: c.count,
                                               start: c.start, positions: BufferSlice(pos), invFreq: s.invFreq,
                                               ropeDim: s.arch.rope.dim, cache: cache, norm: s.arch.norm, scratch: scratch)
                }
            }
            expectClose(out.floats(count: s.t * s.h), try s.act("\(a).attn_out"), atol: 1e-4, rtol: 1e-3,
                        "\(a) attention \(chunking)")
        }
    }

    @Test func moe() throws {
        let s = try Setup()
        for l in s.arch.layers {
            guard case .moe(let spec) = l.ffn else { continue }
            let a = "layers.\(l.index)"
            let mw = try MoEWeights(weights: s.w, layer: l.index, spec: spec, hidden: s.h)
            let ffn = try MoEFFN(spec: spec, hidden: s.h)
            ffn.expertKernels = .reference
            let scratch = try MoEScratch(context: s.ctx, spec: spec, hidden: s.h, maxTokens: s.t)
            let x = try s.ctx.floatBuffer(try s.act("\(a).ffn_in"))
            let out = try s.ctx.floatBuffer(count: s.t * s.h)
            try s.run { enc in
                try ffn.encode(enc, ops: s.ops, weights: mw, x: BufferSlice(x), out: BufferSlice(out), tokens: s.t,
                               scratch: scratch)
            }
            let (idx, wts) = scratch.routedExperts(tokens: s.t, topK: spec.topK)
            #expect(idx.map(Int.init) == (try s.act("\(a).router.indices")).map(Int.init), "\(a) router indices")
            expectClose(wts, try s.act("\(a).router.weights"), atol: 1e-6, rtol: 1e-5, "\(a) router weights")
            expectClose(out.floats(count: s.t * s.h), try s.act("\(a).ffn_out"), atol: 1e-5, rtol: 1e-4, "\(a) ffn")
        }
    }

    @Test(arguments: [[40], [7, 9, 4]])
    func ngramEmbedding(chunking: [Int]) throws {
        let s = try Setup()
        let g = try #require(s.arch.ngram)
        let p = "model.layers.\(g.layer).ple", a = "layers.\(g.layer)"
        let table = try NGramTable(store: s.w.store, prefix: p, spec: g)
        let nw = try NGramWeights(weights: s.w, prefix: p, spec: g, hidden: s.h, streams: s.n)
        let scratch = try NGramScratch(context: s.ctx, spec: g, maxTokens: s.t, hidden: s.h, streams: s.n)
        let stateRows = (g.convKernel - 1) * g.convDilation
        let states = try (0..<2).map { _ in try s.ctx.floatBuffer(count: stateRows * s.n * s.h) }
        let ids = s.ref.inputIDs.map(Int32.init)
        let input = try s.act("\(a).input")
        let streams = try s.ctx.floatBuffer(input)
        var rows: [Float] = []
        for (i, c) in Self.chunks(chunking, total: s.t).enumerated() {
            let emb = scratch.embedding.contents().bindMemory(to: Float.self, capacity: c.count * g.embedDim)
            ids.withUnsafeBufferPointer { hist in
                for r in 0..<c.count { table.embed(history: hist.baseAddress!, pos: c.start + r, out: emb + r * g.embedDim) }
            }
            rows += scratch.embedding.floats(count: c.count * g.embedDim)
            try s.run { enc in
                try s.ops.ngramInject(enc, w: nw, spec: g, streams: BufferSlice(streams, offset: c.start * s.n * s.h * 4),
                                      tokens: c.count, hidden: s.h, count: s.n, norm: s.arch.norm,
                                      convIn: BufferSlice(states[i % 2]), convOut: BufferSlice(states[(i + 1) % 2]),
                                      scratch: scratch)
            }
        }
        expectClose(rows, try s.act("\(a).ple.ngram"), atol: 0, rtol: 0, "n-gram rows")
        expectClose(streams.floats(count: s.t * s.n * s.h), zip(input, try s.act("\(a).ple_out")).map(+),
                    atol: 1e-5, rtol: 1e-4, "streams after n-gram injection \(chunking)")
    }

    /// The converted model's int8 n-gram table lives in its own file, read on
    /// the CPU: that file never becomes a GPU buffer (the real table is ~20 GB).
    @Test func int8TableStaysOffTheGPU() throws {
        let dir = TestPaths.fixtures.appendingPathComponent("models/synthetic-qwen4-int4")
        let model = try MetalChicken.Model(directory: dir, context: MetalContext.accurate())
        guard case .int4Grouped(_, _, let rows, _) = model.arch.quantization else { Issue.record("not int4"); return }
        #expect(!rows.isEmpty)
        _ = try model.makeSession(maxContext: 64).forward(try ReferenceFixture("synthetic-qwen4-int4").inputIDs)
        #expect(Set(model.weights.gpuFileNames) == ["model.safetensors", "embed-model.safetensors", "mtp-mtp.safetensors"])
        #expect(FileManager.default.fileExists(atPath: dir.appendingPathComponent("ngram-model.safetensors").path))
        #expect(model.ngram?.table.shards.allSatisfy { $0.dtype == .i8 && $0.scales == nil } == true)
    }

    /// Locking wires exactly the GPU files except the token embedding (not
    /// the CPU-side n-gram table either; the MTP head's file is locked) and
    /// changes no result.
    @Test func lockingWeightsLocksGPUFilesOnly() throws {
        let dir = TestPaths.fixtures.appendingPathComponent("models/synthetic-qwen4-int4")
        let ids = try ReferenceFixture("synthetic-qwen4-int4").inputIDs
        let model = try MetalChicken.Model(directory: dir, context: MetalContext.accurate())
        let before = try model.makeSession(maxContext: 64).forward(ids)
        let r = model.weights.lockGPUFiles()
        let page = Int(getpagesize())
        let expected = try ["model.safetensors", "mtp-mtp.safetensors"].reduce(0) { acc, f in
            let size = try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent(f).path)[.size] as! Int
            return acc + (size + page - 1) / page * page
        }
        #expect(r.locked == expected && r.refused == 0)
        #expect(try model.makeSession(maxContext: 64).forward(ids) == before)
    }
}
