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

    /// The layer's outputs with the reference kernels and in registers.
    static func outputs(_ entries: [Entry], _ spec: MoESpec, hidden: Int, x: [Float]) throws -> (ref: [Float], lanes: [Float]) {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        try writeSafetensors(dir.appendingPathComponent("model.safetensors"), entries)
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        let weights = ModelWeights(store: try WeightStore(directory: dir), device: ctx.device)
        let moe = try MoEFFN(spec: spec, hidden: hidden)
        let w = try MoEWeights(weights: weights, layer: 0, spec: spec, hidden: hidden,
                               quantization: .int4Grouped(groupSize: 32, ignore: []))
        try #require(moe.runsLanes(w.expertFormat, ctx))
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
}
