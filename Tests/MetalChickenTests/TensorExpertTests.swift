import Foundation
import Metal
import Testing
@testable import MetalChicken

let hasNeuralAccelerators = (try? MetalContext().info.supports("apple10")) ?? false

/// Routed experts on TensorOps (`KernelFamily.tensor`, moe/experts_tensor.metal)
/// against the reference kernels. GPUs without neural accelerators skip the
/// suite: `KernelTuning.validate` refuses the family there.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU"))
struct TensorExpertTests {
    struct Layer {
        let moe: MoEFFN, w: MoEWeights, index: Int
        var tensor: Bool { w.expertFormat.groupSize != nil }
    }
    static func layers(_ s: GPUOpsTests.Setup, plan: PartitionPlan = PartitionPlan(rank: 0, worldSize: 1)) throws -> [Layer] {
        try s.arch.layers.compactMap { layer in
            guard case .moe(let spec) = layer.ffn else { return nil }
            return Layer(moe: try MoEFFN(spec: spec, hidden: s.hidden),
                         w: try MoEWeights(weights: s.weights, layer: layer.index, spec: spec, hidden: s.hidden, plan: plan,
                                           quantization: s.arch.quantization, prefix: s.moePrefix(layer.index),
                                           names: s.arch.names),
                         index: layer.index)
        }
    }
    static func run(_ l: Layer, _ s: GPUOpsTests.Setup, _ x: [Float], _ kernels: KernelFamily) throws -> [Float] {
        try BatchedExpertTests.run(l.moe, l.w, ctx: s.ctx, ops: s.ops, x: x, tokens: x.count / s.hidden,
                                   kernels: kernels, batchMin: 1)
    }

    /// Against the reference, with the same bits for every tile height; float
    /// experts run the `fast` kernels.
    @Test(arguments: GPUOpsTests.moeModels)
    func matchesReference(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        for l in try Self.layers(s) {
            let x = BatchedExpertTests.input(70, s.hidden, seed: UInt64(l.index))
            let ref = try Self.run(l, s, x, .reference), fast = try Self.run(l, s, x, .fast)
            // In registers, if the shapes allow.
            let lanes = try Self.run(l, s, x, .tensor)
            #expect(Comparison(lanes, ref, atol: 1e-5, rtol: 1e-4).passed, "\(model.name) layer \(l.index) lanes")
            l.moe.laneKernels = false
            var first: [Float]?
            for rows in MoEFFN.tensorRowChoices {
                l.moe.tensorRows = rows
                let out = try Self.run(l, s, x, .tensor)
                let c = Comparison(out, ref, atol: 1e-5, rtol: 1e-4)
                #expect(c.passed, "\(model.name) layer \(l.index) rows \(rows): \(c)")
                #expect(out == first ?? out, "\(model.name) layer \(l.index): \(rows)-row tiles differ")
                first = first ?? out
            }
            #expect((first == fast) == !l.tensor, "\(model.name) layer \(l.index): wrong kernels ran")
        }
    }

    /// One product per activation (`tensorHalves` 1): every kernel rounds
    /// (it is not the two-product result) and by no more than 11 bits give.
    @Test(arguments: GPUOpsTests.moeModels)
    func oneProductIsClose(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model, tensorHalves: 1), exact = try GPUOpsTests.Setup(model)
        for (l, e) in zip(try Self.layers(s), try Self.layers(exact)) where l.tensor {
            let x = BatchedExpertTests.input(70, s.hidden, seed: UInt64(l.index)), ref = try Self.run(e, exact, x, .reference)
            for lanes in [true, false] {
                l.moe.laneKernels = lanes
                let out = try Self.run(l, s, x, .tensor)
                let d = zip(out, ref).reduce(0.0) { $0 + pow(Double($1.0 - $1.1), 2) }, n = ref.reduce(0.0) { $0 + pow(Double($1), 2) }
                let error = (d / n).squareRoot()
                #expect(error > 1e-5 && error < 1e-3, "\(model.name) layer \(l.index) lanes \(lanes): \(error)")
                #expect(try Self.run(l, s, Array(x[(33 * s.hidden)...]), .tensor) == Array(out[(33 * s.hidden)...]), "rows are not independent")
            }
        }
    }

    /// This GPU lays its matrix registers out as include/lanes.h assumes, and
    /// some fixtures' experts run there (else they would go untested).
    @Test func laneKernelsRun() throws {
        #expect(try MetalContext.accurate().hasLaneLayout)
        var ran: Set<Bool> = []       // gated or not
        for model in GPUOpsTests.moeModels where model.available {
            let s = try GPUOpsTests.Setup(model)
            for l in try Self.layers(s) where l.moe.runsLanes(l.w.expertFormat, s.ctx) { ran.insert(l.w.spec.gatedExperts) }
        }
        #expect(ran == [true, false])
    }

    /// The up-only kernels give the gated kernels' bits with gate = up.
    @Test(arguments: GPUOpsTests.moeModels)
    func ungatedMatchesGateEqualsUp(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        for l in try Self.layers(s) where !l.w.spec.gatedExperts {
            let x = BatchedExpertTests.input(70, s.hidden, seed: 9)
            l.moe.ungatedKernels = false
            let gated = try Self.run(l, s, x, .tensor)
            l.moe.ungatedKernels = true
            #expect(try Self.run(l, s, x, .tensor) == gated, "\(model.name) layer \(l.index)")
        }
    }

    /// A token's bits do not depend on which tokens share its tiles.
    @Test(arguments: GPUOpsTests.moeModels)
    func rowsAreIndependent(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        s.ops.matmulMinRows = Int.max
        guard let l = try Self.layers(s).first else { return }
        let h = s.hidden, x = BatchedExpertTests.input(70, h, seed: 3)
        let all = try Self.run(l, s, x, .tensor)
        #expect(try Self.run(l, s, x, .tensor) == all, "\(model.name): not repeatable")
        for (start, n) in [(0, 1), (10, 5), (33, 37)] {
            let part = try Self.run(l, s, Array(x[(start * h)..<((start + n) * h)]), .tensor)
            #expect(part == Array(all[(start * h)..<((start + n) * h)]), "\(model.name) rows \(start)..<\(start + n)")
        }
    }

    /// `Model.prepareKernels` compiles exactly the tensor kernels a chunk runs.
    @Test(arguments: GPUOpsTests.moeModels)
    func preparedKernelsAreTheOnesUsed(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        guard let l = try Self.layers(s).first else { return }
        let before = s.ops.pipelineNames
        _ = try Self.run(l, s, BatchedExpertTests.input(20, s.hidden, seed: 1), .tensor)
        let used = s.ops.pipelineNames.subtracting(before).filter {   // but for the shared expert's
            MetalContext.tensorKernelFiles.contains(MetalContext.kernelIndex[$0]?.first ?? "") && !$0.hasPrefix("linear_decode")
        }
        #expect(used == (l.tensor ? Set(l.moe.tensorPipelines(l.w.expertFormat, s.ctx)) : []), "\(model.name)")
    }

    /// Slots of experts another rank owns add zero.
    @Test(arguments: ["synthetic-int4", "synthetic-gpt-oss-mxfp4"])
    func partitionedRanksMatch(_ name: String) throws {
        let model = try #require(GPUOpsTests.moeModels.first { $0.name == name })
        let s = try GPUOpsTests.Setup(model)
        for rank in 0..<2 {
            for l in try Self.layers(s, plan: PartitionPlan(rank: rank, worldSize: 2)) {
                let x = BatchedExpertTests.input(40, s.hidden, seed: 5)
                let c = Comparison(try Self.run(l, s, x, .tensor), try Self.run(l, s, x, .reference), atol: 1e-5, rtol: 1e-4)
                #expect(c.passed, "rank \(rank) layer \(l.index): \(c)")
            }
        }
    }

    /// One relative tolerance everywhere: `x` rows and weight rows of any size
    /// go through half without overflow or lost precision, at every scale
    /// group size (one-layer checkpoint; SiLU keeps outputs in proportion).
    @Test(arguments: [8, 16, 32, 64, 128].map { (WeightQuantization.int4Grouped(groupSize: $0, ignore: []), $0) }
        + [(.int4Grouped(groupSize: 32, ignore: [], fp4: true), 32)])
    func extremeMagnitudes(quantization: WeightQuantization, group: Int) throws {
        let hidden = 256, inter = 128, experts = 4
        var rng = SplitMix(seed: UInt64(group))
        func rowSize(_ o: Int) -> Float { Float(sign: .plus, exponent: 2 * (o % 20) - 24, significand: 1) }   // 2^-24 to 2^14
        var entries: [(String, String, [Int], [UInt8])] = [
            ("model.layers.0.mlp.gate.weight", "F32", [experts, hidden],
             rawBytes((0..<(experts * hidden)).map { _ in Float(rng.normal()) * 1e-3 }))]
        for e in 0..<experts {
            for (name, out, inn) in [("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter)] {
                let packed: [Int32] = (0..<(out * inn / 8)).map { _ in Int32(truncatingIfNeeded: rng.next()) }
                // Each up / down row its own size (gate rows alike, so SiLU keeps x's proportions).
                let scales: [UInt16] = (0..<out).flatMap { o -> [UInt16] in
                    let size: Float = name == "gate_proj" ? 0.01 : rowSize(o)
                    return (0..<(inn / group)).map { _ in
                        UInt16((size * (0.5 + 0.5 * Float(rng.next() % 1000) / 1000)).bitPattern >> 16) }
                }
                let p = "model.layers.0.mlp.experts.\(e).\(name)"
                entries.append((p + ".weight_packed", "I32", [out, inn / 8], rawBytes(packed)))
                entries.append((p + ".weight_scale", "BF16", [out, inn / group], rawBytes(scales)))
            }
        }
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        try writeSafetensors(dir.appendingPathComponent("model.safetensors"), entries)
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        let weights = ModelWeights(store: try WeightStore(directory: dir), device: ctx.device)
        let spec = MoESpec(numRoutedExperts: experts, numSharedExperts: 0, topK: 2, expertIntermediateSize: inter,
                           router: RouterSpec(scoring: .sigmoid, usesCorrectionBias: false, normalizeTopK: true,
                                              routedScalingFactor: 1, numGroups: 1, topKGroups: 1))
        let moe = try MoEFFN(spec: spec, hidden: hidden)
        let w = try MoEWeights(weights: weights, layer: 0, spec: spec, hidden: hidden,
                               quantization: quantization)
        // Rows from 1e-4 to 1e5, one with a single large outlier, one zero.
        let sizes: [Float] = [1e-4, 1e-2, 1, 30, 1e3, 1e5, 1, 0]
        let t = 40
        var x = (0..<(t * hidden)).map { sizes[$0 / hidden % 8] * Float(rng.normal()) }
        for r in stride(from: 6, to: t, by: 8) { x[r * hidden + 17] = 5e4 }
        let ref = try BatchedExpertTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: .reference, batchMin: 16)
        let out = try BatchedExpertTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: .tensor, batchMin: 16)
        #expect(moe.runsLanes(w.expertFormat, ctx) == (w.expertFormat.kernelSuffix == "int4" && group >= 32))
        moe.laneWideDownFrom = 1        // 4 output tiles by one threadgroup
        #expect(try BatchedExpertTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: .tensor, batchMin: 16) == out)
        for r in 0..<t {
            // Each output relative to its own weight row's size; in registers 32
            // outputs share a power of two, so nothing is lost but what is
            // under 2^-35 of the largest of them (include/tensor.h).
            let a = (0..<hidden).map { out[r * hidden + $0] / rowSize($0) }
            let b = (0..<hidden).map { ref[r * hidden + $0] / rowSize($0) }
            let size = b.map(abs).max()!
            let lost = (0..<hidden).map { o -> Float in
                guard moe.runsLanes(w.expertFormat, ctx) else { return 0 }
                let first = r * hidden + o / 32 * 32
                return Float(spec.topK) * ref[first..<(first + 32)].map(abs).max()! * 0x1p-35 / rowSize(o)
            }
            let err = (0..<hidden).map { max(0, abs(a[$0] - b[$0]) - lost[$0]) }.max()!
            #expect(b.allSatisfy(\.isFinite) && err <= 2e-5 * size, "group \(group) row \(r): error \(err) of \(size)")
        }
    }

    /// Real Moonlight int4 shapes.
    @Test(.enabled(if: QuantizedExpertTests.runSlow, "slow in debug: set METALCHICKEN_SLOW_TESTS=1 or use -c release"))
    func matchesReferenceOnMoonlight() throws {
        try #require(TestPaths.hasMoonlightInt4, "Moonlight int4 not downloaded")
        let dir = TestPaths.moonlightInt4
        let arch = try ModelArchitecture.load(contentsOf: dir.appendingPathComponent("config.json"))
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        let weights = ModelWeights(store: try WeightStore(directory: dir), device: ctx.device)
        guard case .moe(let spec) = arch.layers[3].ffn else { return }
        let moe = try MoEFFN(spec: spec, hidden: arch.hiddenSize)
        let w = try MoEWeights(weights: weights, layer: 3, spec: spec, hidden: arch.hiddenSize, quantization: arch.quantization)
        let x = BatchedExpertTests.input(40, arch.hiddenSize, seed: 12)
        func out(_ k: KernelFamily) throws -> [Float] {
            try BatchedExpertTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: 40, kernels: k, batchMin: 16)
        }
        let ref = try out(.reference)
        let c = Comparison(try out(.tensor), ref, atol: 1e-4, rtol: 1e-4)
        #expect(c.passed, "Moonlight layer 3: \(c)")
        print("Moonlight layer 3, tensor: \(c); fast: \(Comparison(try out(.fast), ref, atol: 1e-4, rtol: 1e-4))")
    }
}
