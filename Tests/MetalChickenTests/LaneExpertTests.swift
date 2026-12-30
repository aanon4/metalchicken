import Foundation
import Testing
@testable import MetalChicken

/// What moe/experts_lanes.metal's 16-bit rows add to TensorExpertTests, on
/// one-layer checkpoints of its shapes.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU"))
struct LaneExpertTests {
    typealias Entry = (String, String, [Int], [UInt8])
    static let mlp = "model.layers.0.mlp"

    /// Random int4 weights; output rows in `zero` have scales of 0.
    static func int4(_ name: String, _ out: Int, _ inn: Int, zero: Range<Int> = 0..<0, _ rng: inout SplitMix) -> [Entry] {
        let packed = (0..<(out * inn / 8)).map { _ in Int32(truncatingIfNeeded: rng.next()) }
        let scales = (0..<(out * inn / 32)).map { g -> UInt16 in
            zero.contains(g / (inn / 32)) ? 0 : UInt16((0.005 + 0.01 * Float(rng.next() % 1000) / 1000).bitPattern >> 16) }
        return [("\(name).weight_packed", "I32", [out, inn / 8], rawBytes(packed)),
                ("\(name).weight_scale", "BF16", [out, inn / 32], rawBytes(scales))]
    }
    static func bf16(_ name: String, _ out: Int, _ inn: Int, _ rng: inout SplitMix) -> Entry {
        (name + ".weight", "BF16", [out, inn], rawBytes((0..<(out * inn)).map { _ in UInt16((Float(rng.normal()) * 0.05).bitPattern >> 16) }))
    }

    static func load(_ entries: [Entry], _ spec: MoESpec, hidden: Int) throws -> (MetalContext, Ops, MoEWeights) {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        try writeSafetensors(dir.appendingPathComponent("model.safetensors"), entries)
        let ctx = try MetalContext.accurate(), weights = ModelWeights(store: try WeightStore(directory: dir), device: ctx.device)
        let w = try MoEWeights(weights: weights, layer: 0, spec: spec, hidden: hidden, quantization: .int4Grouped(groupSize: 32, ignore: []))
        try #require(try MoEFFN(spec: spec, hidden: hidden).runsLanes(w.expertFormat, ctx))
        return (ctx, Ops(context: ctx), w)
    }

    /// The layer's outputs with the reference kernels and in registers.
    static func outputs(_ entries: [Entry], _ spec: MoESpec, hidden: Int, x: [Float]) throws -> (ref: [Float], lanes: [Float]) {
        let (ctx, ops, w) = try load(entries, spec, hidden: hidden), moe = try MoEFFN(spec: spec, hidden: hidden)
        let run = { try BatchedExpertTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: x.count / hidden, kernels: $0, batchMin: 1) }
        return (try run(.reference), try run(.tensor))
    }

    static let router = RouterSpec(scoring: .sigmoid, usesCorrectionBias: false, normalizeTopK: true,
                                   routedScalingFactor: 1, numGroups: 1, topKGroups: 1)

    /// 32 zeros in a row of h or y have no size: they must not decide the
    /// power of two of the row's small other values.
    @Test func zerosDoNotSetTheScale() throws {
        let hidden = 128, inter = 128, experts = 4
        var rng = SplitMix(seed: 5)
        var entries = [Self.bf16("\(Self.mlp).gate", experts, hidden, &rng)]
        for e in 0..<experts {
            let p = "\(Self.mlp).experts.\(e)"
            entries += Self.int4("\(p).gate_proj", inter, hidden, zero: 32..<64, &rng)
            entries += Self.int4("\(p).up_proj", inter, hidden, zero: 32..<64, &rng)
            entries += Self.int4("\(p).down_proj", hidden, inter, zero: 64..<96, &rng)
        }
        let spec = MoESpec(numRoutedExperts: experts, numSharedExperts: 0, topK: 2, expertIntermediateSize: inter, router: Self.router)
        let t = 40
        let x = BatchedExpertTests.input(t, hidden, seed: 6).map { $0 * 1e-3 }      // h ~ 1e-7: nothing in half as it is
        let (ref, out) = try Self.outputs(entries, spec, hidden: hidden, x: x)
        for r in 0..<t {
            let a = out[(r * hidden)..<((r + 1) * hidden)], b = ref[(r * hidden)..<((r + 1) * hidden)]
            let size = b.map(abs).max()!, error = zip(a, b).map { abs($0 - $1) }.max()!
            #expect(size > 0 && error < 2e-5 * size, "row \(r): \(error) of \(size)")
            #expect(a.dropFirst(64).prefix(32).allSatisfy { $0 == 0 })
        }
    }

    /// LatentMoE: the experts read other rows than the router and the shared
    /// expert, of another width.
    @Test func latentExpertsReadTheirOwnRows() throws {
        let hidden = 256, latent = 64, inter = 128, experts = 4, shared = 512
        var rng = SplitMix(seed: 7)
        var entries = [Self.bf16("\(Self.mlp).gate", experts, hidden, &rng),
                       Self.bf16("\(Self.mlp).fc1_latent_proj", latent, hidden, &rng),
                       Self.bf16("\(Self.mlp).fc2_latent_proj", hidden, latent, &rng),
                       Self.bf16("\(Self.mlp).shared_experts.gate_proj", shared, hidden, &rng),
                       Self.bf16("\(Self.mlp).shared_experts.up_proj", shared, hidden, &rng),
                       Self.bf16("\(Self.mlp).shared_experts.down_proj", hidden, shared, &rng)]
        for e in 0..<experts {
            let p = "\(Self.mlp).experts.\(e)"
            entries += Self.int4("\(p).gate_proj", inter, latent, &rng) + Self.int4("\(p).up_proj", inter, latent, &rng)
            entries += Self.int4("\(p).down_proj", latent, inter, &rng)
        }
        let spec = MoESpec(numRoutedExperts: experts, numSharedExperts: 1, topK: 2, expertIntermediateSize: inter,
                           router: Self.router, sharedIntermediateSize: shared, latentSize: latent)
        let (ref, out) = try Self.outputs(entries, spec, hidden: hidden, x: BatchedExpertTests.input(130, hidden, seed: 8))
        let c = Comparison(out, ref, atol: 1e-5, rtol: 1e-4)
        #expect(c.passed, "\(c)")
    }

    /// A shared expert of the routed ones' shape is each token's last slot:
    /// as the reference kernels, and close to its own linears.
    @Test(arguments: [(true, true), (true, false), (false, false)])
    func sharedExpertIsOneMore(gated: Bool, sigmoid: Bool) throws {
        let hidden = 256, inter = 128, experts = 4, t = 130
        var rng = SplitMix(seed: 9)
        var entries = [Self.bf16("\(Self.mlp).gate", experts, hidden, &rng)]
        let name = sigmoid ? "shared_expert" : "shared_experts"
        if sigmoid { entries.append(Self.bf16("\(Self.mlp).shared_expert_gate", 1, hidden, &rng)) }
        for p in (0..<experts).map({ "experts.\($0)" }) + [name] {
            for m in gated ? ["gate_proj", "up_proj"] : ["up_proj"] { entries += Self.int4("\(Self.mlp).\(p).\(m)", inter, hidden, &rng) }
            entries += Self.int4("\(Self.mlp).\(p).down_proj", hidden, inter, &rng)
        }
        let spec = MoESpec(numRoutedExperts: experts, numSharedExperts: 1, topK: 2, expertIntermediateSize: inter, router: Self.router,
                           sharedExpertGate: sigmoid, expertActivation: gated ? .silu : .relu2Ungated)
        let (ctx, ops, w) = try Self.load(entries, spec, hidden: hidden)
        #expect(w.laneShared)
        let moe = try MoEFFN(spec: spec, hidden: hidden), x = BatchedExpertTests.input(t, hidden, seed: 10)
        func run(_ k: KernelFamily, _ x: [Float]) throws -> [Float] {
            try BatchedExpertTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: x.count / hidden, kernels: k, batchMin: 1)
        }
        let out = try run(.tensor, x)
        #expect(!ops.pipelineNames.contains("linear_lanes_r32_int4"), "the shared expert ran by itself")
        let ref = try run(.reference, x)
        #expect(Comparison(out, ref, atol: 1e-5, rtol: 1e-4).passed)
        // A token's bits do not depend on the others.
        for (start, n) in [(0, 1), (33, 37)] {
            #expect(try run(.tensor, Array(x[(start * hidden)..<((start + n) * hidden)])) == Array(out[(start * hidden)..<((start + n) * hidden)]))
        }
        moe.laneSharedExpert = false
        let apart = try run(.tensor, x)
        #expect(ops.pipelineNames.contains("linear_lanes_r32_int4"))
        #expect(Comparison(apart, out, atol: 1e-5, rtol: 1e-4).passed)
    }

    /// `moe_lane_bounds` against a plain loop: the largest scale to 2^11, unless a
    /// product with the smallest would lose bits in half.
    @Test func boundsOfTheWeights() throws {
        let hidden = 128, inter = 96, experts = 3
        var rng = SplitMix(seed: 11), expected: [Float] = []
        var entries = [Self.bf16("\(Self.mlp).gate", experts, hidden, &rng)]
        for e in 0..<experts {
            for (name, out, inn) in [("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter)] {
                var scales = (0..<(out * inn / 32)).map { _ in Float(bitPattern: UInt32((Float(rng.normal()) * 0.01).bitPattern >> 16) << 16) }
                let largest = scales.map(abs).max()!, power = Float(sign: .plus, exponent: 11 - Int(largest.exponent), significand: 1)
                // Expert 1: one scale at the limit; expert 2: one below it; both have a zero.
                if e > 0 { scales[5] = (e == 1 ? 0x1p-17 : 0x1.fep-18) / power; scales[7] = 0 }
                for i in scales.indices where e < 2 && scales[i] != 0 && abs(scales[i]) * power < 0x1p-17 { scales[i] = 0x1p-17 / power }
                let sums = (0..<out).map { o in (0..<(inn / 32)).reduce(Float(0)) { $0 + abs(scales[o * (inn / 32) + $1]) } }
                let lengths = (0..<out).map { o in (0..<(inn / 32)).reduce(Float(0)) { $0 + scales[o * (inn / 32) + $1] * scales[o * (inn / 32) + $1] } }
                expected += [e == 2 ? 0 : power, 256 * sums.max()!, 8 * (32 * lengths.max()!).squareRoot()]
                let p = "\(Self.mlp).experts.\(e).\(name)"
                entries += [("\(p).weight_packed", "I32", [out, inn / 8], rawBytes([Int32](repeating: 0x1234567, count: out * inn / 8))),
                            ("\(p).weight_scale", "BF16", [out, inn / 32], rawBytes(scales.map { UInt16($0.bitPattern >> 16) }))]
            }
        }
        let spec = MoESpec(numRoutedExperts: experts, numSharedExperts: 0, topK: 2, expertIntermediateSize: inter, router: Self.router)
        let (_, ops, w) = try Self.load(entries, spec, hidden: hidden)
        let b = try w.laneBounds(ops, params: .init(tokens: 1, topK: 2, hidden: UInt32(hidden), inter: UInt32(inter), group: 32)).floats(count: experts * 7)
        for e in 0..<experts {
            let q = Array(expected[(9 * e)..<(9 * e + 9)]), got = Array(b[(7 * e)..<(7 * e + 7)])
            #expect(Array(got[..<3]) == [q[0], q[3], q[6]], "expert \(e): powers")
            #expect(zip(got[3...], [q[1], q[4], q[2], q[5]]).allSatisfy { abs($0 - $1) < 1e-6 * $1 }, "expert \(e): sums and lengths")
        }
    }

    /// The bound holds where every product has one sign and the largest size.
    @Test(arguments: [0x1p-10, 1, 0x1p10] as [Float]) func largestValuesFit(_ size: Float) throws {
        let hidden = 512, inter = 128, experts = 2
        var rng = SplitMix(seed: 12)
        var entries = [Self.bf16("\(Self.mlp).gate", experts, hidden, &rng)]
        for e in 0..<experts {
            for (name, out, inn) in [("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter)] {
                let p = "\(Self.mlp).experts.\(e).\(name)", s = UInt16((0.996 * 0x1p-6 as Float).bitPattern >> 16)
                entries += [("\(p).weight_packed", "I32", [out, inn / 8], rawBytes([Int32](repeating: 0, count: out * inn / 8))),      // q = -8
                            ("\(p).weight_scale", "BF16", [out, inn / 32], rawBytes([UInt16](repeating: s, count: out * inn / 32)))]
            }
        }
        let spec = MoESpec(numRoutedExperts: experts, numSharedExperts: 0, topK: 2, expertIntermediateSize: inter, router: Self.router)
        let (ref, out) = try Self.outputs(entries, spec, hidden: hidden, x: [Float](repeating: -1.999 * size, count: 20 * hidden))
        let c = Comparison(out, ref, atol: 0, rtol: 3e-5)      // the reference adds 512 equal terms one by one
        #expect(ref[0].isFinite && ref[0] != 0 && c.passed, "\(c)")
    }

    /// Rows whose power of two bounds their length (`InputRows.ready`: a hyper-connection
    /// read's, 16 times too long here as large norm weights make it): h keeps
    /// its bits, and the values that reach the bound fit.
    @Test(arguments: [true, false]) func rowsBoundByLength(aligned: Bool) throws {
        let hidden = 2048, inter = 128, experts = 2, t = 20
        var rng = SplitMix(seed: 13)
        var entries = [Self.bf16("\(Self.mlp).gate", experts, hidden, &rng)]
        for e in 0..<experts {
            for (name, out, inn) in [("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter)] {
                let p = "\(Self.mlp).experts.\(e).\(name)", s = UInt16((0.996 * 0x1p-6 as Float).bitPattern >> 16)
                entries += !aligned ? Self.int4(p, out, inn, &rng)
                    : [("\(p).weight_packed", "I32", [out, inn / 8], rawBytes([Int32](repeating: 0, count: out * inn / 8))),      // q = -8
                       ("\(p).weight_scale", "BF16", [out, inn / 32], rawBytes([UInt16](repeating: s, count: out * inn / 32)))]
            }
        }
        let spec = MoESpec(numRoutedExperts: experts, numSharedExperts: 0, topK: 2, expertIntermediateSize: inter, router: Self.router)
        let (ctx, ops, w) = try Self.load(entries, spec, hidden: hidden), moe = try MoEFFN(spec: spec, hidden: hidden)
        let x = aligned ? [Float](repeating: -1.4, count: t * hidden) : BatchedExpertTests.input(t, hidden, seed: 14)
        let split = try Ops.SplitRows(ctx, rows: t + 32, inDim: hidden)
        let h = split.halves.buffer.contents().assumingMemoryBound(to: Float16.self)
        let scales = (split.scale.buffer.contents() + split.scale.offset).assumingMemoryBound(to: Float.self)
        let sums = (split.sums.buffer.contents() + split.sums.offset).assumingMemoryBound(to: Float.self)
        for r in 0..<t {
            let row = x[(r * hidden)..<((r + 1) * hidden)], length = row.reduce(0) { $0 + $1 * $1 }.squareRoot() * (aligned ? 1 : 16)
            let scale = Float(sign: .plus, exponent: 14 - Int(length.exponent), significand: 1)
            scales[r] = scale
            for (i, v) in row.enumerated() {
                let hi = Float16(v * scale)
                h[2 * r * hidden + i] = hi
                h[(2 * r + 1) * hidden + i] = Float16(v * scale - Float(hi))
            }
            for g in 0..<(hidden / 32) { sums[r * hidden / 32 + g] = row.dropFirst(g * 32).prefix(32).reduce(0, +) * scale }
        }
        let ref = try BatchedExpertTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: .reference, batchMin: 1)
        moe.expertKernels = .tensor
        moe.batchMinTokens = 1
        let s = try MoEScratch(context: ctx, spec: spec, hidden: hidden, maxTokens: t), out = try ctx.floatBuffer(count: t * hidden)
        let xb = try ctx.floatBuffer(x)     // for the router, too small for split rows
        try ctx.run { enc in
            try moe.encode(enc, ops: ops, weights: w, x: BufferSlice(xb), out: BufferSlice(out), tokens: t, scratch: s, input: .init(split: split, ready: true))
        }
        let got = out.floats(count: t * hidden), size = (ref.reduce(0) { $0 + $1 * $1 } / Float(ref.count)).squareRoot()
        let error = zip(got, ref).map { abs($0 - $1) }.max()!
        #expect(size > 0 && size.isFinite && error < 1e-4 * size, "\(error) of \(size)")
    }
}
