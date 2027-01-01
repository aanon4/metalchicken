import Foundation
import Metal
import Testing
@testable import MetalChicken

@Suite struct MoETests {
    typealias Model = ReferenceHarnessTests.Model

    @Test(arguments: GPUOpsTests.moeModels)
    func moeLayersMatchReference(_ model: Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        let t = s.tokens
        for layer in s.arch.layers {
            guard case .moe(let spec) = layer.ffn else { continue }
            let p = "layers.\(layer.index)"
            let moe = try MoEFFN(spec: spec, hidden: s.hidden)
            let w = try MoEWeights(weights: s.weights, layer: layer.index, spec: spec, hidden: s.hidden,
                                   quantization: s.arch.quantization, prefix: s.moePrefix(layer.index), names: s.arch.names)
            let scratch = try MoEScratch(context: s.ctx, spec: spec, hidden: s.hidden, maxTokens: t)
            let x = try s.input("\(p).ffn_norm")
            let out = try s.ctx.floatBuffer(count: t * s.hidden)
            try s.ctx.run { enc in
                try moe.encode(enc, ops: s.ops, weights: w, x: BufferSlice(x), out: BufferSlice(out),
                               tokens: t, scratch: scratch)
            }
            expectClose(scratch.routerLogits(tokens: t, experts: spec.numRoutedExperts),
                        try s.expected("\(p).router.logits"), atol: 1e-5, rtol: 1e-4, "\(model.name) \(p) router logits")
            let routed = scratch.routedExperts(tokens: t, topK: spec.topK)
            let refIdx = try s.expected("\(p).router.indices").map { Int32($0) }
            #expect(routed.indices == refIdx, "\(model.name) \(p) chosen experts")
            expectClose(routed.weights, try s.expected("\(p).router.weights"), atol: 1e-6, rtol: 1e-5,
                        "\(model.name) \(p) routing weights")
            expectClose(out.floats(count: t * s.hidden), try s.expected("\(p).ffn_out"), atol: 2e-5, rtol: 1e-4,
                        "\(model.name) \(p) moe output")
        }
    }

    // MARK: Router selection on constructed logits

    static func spec(experts: Int, topK: Int, groups: Int, topKGroups: Int, normalize: Bool = true,
                     scaling: Float = 1) -> MoESpec {
        MoESpec(numRoutedExperts: experts, numSharedExperts: 0, topK: topK, expertIntermediateSize: 1,
                router: RouterSpec(scoring: .sigmoid, usesCorrectionBias: false, normalizeTopK: normalize,
                                   routedScalingFactor: scaling, numGroups: groups, topKGroups: topKGroups))
    }

    /// Runs router selection only, on the given logits rows.
    static func select(_ spec: MoESpec, logits: [[Float]]) throws -> (indices: [[Int32]], weights: [[Float]]) {
        let ctx = try MetalContext.accurate()
        let ops = Ops(context: ctx)
        let moe = try MoEFFN(spec: spec, hidden: 1)
        let t = logits.count, k = spec.topK
        let lb = try ctx.floatBuffer(logits.flatMap { $0 })
        let ib = try ctx.floatBuffer(count: t * k), wb = try ctx.floatBuffer(count: t * k)
        try ctx.run { enc in
            try moe.encodeSelect(enc, ops: ops, logits: BufferSlice(lb), bias: nil,
                                 indices: BufferSlice(ib), weights: BufferSlice(wb), tokens: t)
        }
        let ip = ib.contents().bindMemory(to: Int32.self, capacity: t * k)
        let idx = Array(UnsafeBufferPointer(start: ip, count: t * k))
        let w = wb.floats(count: t * k)
        return ((0..<t).map { Array(idx[($0 * k)..<($0 * k + k)]) }, (0..<t).map { Array(w[($0 * k)..<($0 * k + k)]) })
    }

    @Test func tiesBreakTowardLowestIndex() throws {
        // K2-shaped: 384 experts, top-8, one group; all scores equal.
        let k2 = try Self.select(Self.spec(experts: 384, topK: 8, groups: 1, topKGroups: 1, scaling: 2.827),
                                 logits: [[Float](repeating: 0, count: 384)])
        #expect(k2.indices[0] == Array(0..<8))
        #expect(k2.weights[0].allSatisfy { abs($0 - 2.827 / 8) < 1e-6 })

        // Partial tie: experts 5 and 9 tie for best, 2 and 7 tie for next.
        var row = [Float](repeating: -5, count: 16)
        row[9] = 3; row[5] = 3; row[7] = 1; row[2] = 1
        let r = try Self.select(Self.spec(experts: 16, topK: 3, groups: 1, topKGroups: 1), logits: [row])
        #expect(r.indices[0] == [2, 5, 9])   // 5, 9 then the lower of 2/7; emitted sorted
    }

    @Test func groupLimitUsesTopTwoSum() throws {
        // Two groups of four. Expert 4 has the single best score, but group 0's
        // top-2 sum is larger, so with topk_group = 1 only group 0 is eligible.
        let row: [Float] = [2, 2, -9, -9, 3, -9, -9, -9]
        let r = try Self.select(Self.spec(experts: 8, topK: 2, groups: 2, topKGroups: 1), logits: [row])
        #expect(r.indices[0] == [0, 1])
        // With both groups eligible, expert 4 wins outright.
        let all = try Self.select(Self.spec(experts: 8, topK: 2, groups: 2, topKGroups: 2), logits: [row])
        #expect(all.indices[0] == [0, 4])
        // Group ties go to the lower group.
        let tied = try Self.select(Self.spec(experts: 8, topK: 1, groups: 2, topKGroups: 1),
                                   logits: [[1, 0, -9, -9, 1, 0, -9, -9]])
        #expect(tied.indices[0] == [0])
    }

    /// DeepSeek-V2's group_limited_greedy: groups by their best softmax
    /// probability (the best logit), lowest index on ties, then top-k
    /// within them; weights are the plain probabilities. Both kernels.
    @Test(arguments: [KernelFamily.reference, .fast])
    func softmaxGroupsUseTheirBest(_ kernels: KernelFamily) throws {
        func select(_ row: [Float], topK: Int, topKGroups: Int) throws -> (indices: [Int32], weights: [Float]) {
            let spec = MoESpec(numRoutedExperts: 8, numSharedExperts: 0, topK: topK, expertIntermediateSize: 1,
                               router: RouterSpec(scoring: .softmax, usesCorrectionBias: false, normalizeTopK: false,
                                                  routedScalingFactor: 1.5, numGroups: 2, topKGroups: topKGroups,
                                                  groupScore: .max))
            let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
            let moe = try MoEFFN(spec: spec, hidden: 1)
            moe.routerKernels = kernels
            let lb = try ctx.floatBuffer(row)
            let ib = try ctx.floatBuffer(count: topK), wb = try ctx.floatBuffer(count: topK)
            try ctx.run { enc in
                try moe.encodeSelect(enc, ops: ops, logits: BufferSlice(lb), bias: nil,
                                     indices: BufferSlice(ib), weights: BufferSlice(wb), tokens: 1)
            }
            let ip = ib.contents().bindMemory(to: Int32.self, capacity: topK)
            return (Array(UnsafeBufferPointer(start: ip, count: topK)), wb.floats(count: topK))
        }
        // Group 0's top-2 sum is larger, but group 1 holds the single best expert (4).
        let row: [Float] = [2, 2, -9, -9, 3, -9, -9, -9]
        let r = try select(row, topK: 2, topKGroups: 1)
        #expect(r.indices == [4, 5])
        let z = row.map { exp(Double($0)) }.reduce(0, +)
        expectClose(r.weights, [Float(1.5 * exp(3) / z), Float(1.5 * exp(-9) / z)], atol: 1e-7, rtol: 1e-5, "weights")
        // Group ties go to the lower group.
        #expect(try select([1, 0, -9, -9, 1, 0, -9, -9], topK: 1, topKGroups: 1).indices == [0])
        #expect(try select(row, topK: 2, topKGroups: 2).indices == [0, 4])
    }

    @Test func weightsUseUnbiasedScoresAndNormalization() throws {
        let row: [Float] = [0.5, -1, 2, 0]
        let r = try Self.select(Self.spec(experts: 4, topK: 2, groups: 1, topKGroups: 1, normalize: false, scaling: 2),
                                logits: [row])
        func sig(_ x: Float) -> Float { 1 / (1 + exp(-x)) }
        #expect(r.indices[0] == [0, 2])
        expectClose(r.weights[0], [2 * sig(0.5), 2 * sig(2)], atol: 1e-6, rtol: 1e-6, "unnormalized weights")
        let n = try Self.select(Self.spec(experts: 4, topK: 2, groups: 1, topKGroups: 1, normalize: true, scaling: 2),
                                logits: [row])
        let sum = sig(0.5) + sig(2)
        expectClose(n.weights[0], [2 * sig(0.5) / sum, 2 * sig(2) / sum], atol: 1e-6, rtol: 1e-6, "normalized weights")
    }
}

/// Fast routed-expert kernels against the reference kernels on the same
/// inputs (summation order differs, so close rather than bit-identical).
@Suite struct FastExpertKernelTests {
    static func run(_ moe: MoEFFN, _ w: MoEWeights, ctx: MetalContext, ops: Ops, x: [Float], tokens t: Int,
                    kernels: KernelFamily, poisonScratch: Bool = false) throws -> [Float] {
        moe.expertKernels = kernels
        let s = try MoEScratch(context: ctx, spec: w.spec, hidden: moe.hidden, maxTokens: t)
        if poisonScratch {   // stale values from earlier calls must never leak into the result
            for b in [s.h, s.y] {
                let p = b.contents().bindMemory(to: Float.self, capacity: b.length / 4)
                for i in 0..<(b.length / 4) { p[i] = .nan }
            }
        }
        let xb = try ctx.floatBuffer(x), out = try ctx.floatBuffer(count: t * moe.hidden)
        try ctx.run { enc in
            try moe.encode(enc, ops: ops, weights: w, x: BufferSlice(xb), out: BufferSlice(out), tokens: t, scratch: s)
        }
        return out.floats(count: t * moe.hidden)
    }

    @Test(arguments: GPUOpsTests.moeModels)
    func fastMatchesReference(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        for layer in s.arch.layers {
            guard case .moe(let spec) = layer.ffn else { continue }
            let moe = try MoEFFN(spec: spec, hidden: s.hidden)
            let w = try MoEWeights(weights: s.weights, layer: layer.index, spec: spec, hidden: s.hidden,
                                   quantization: s.arch.quantization, prefix: s.moePrefix(layer.index), names: s.arch.names)
            #expect(moe.fastSupported(w.expertFormat, inter: w.localExpertIntermediate), "\(model.name): fast path not used")
            let x = try s.input("layers.\(layer.index).ffn_norm").floats(count: s.tokens * s.hidden)
            let ref = try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: x, tokens: s.tokens, kernels: .reference)
            let fast = try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: x, tokens: s.tokens, kernels: .fast)
            let c = Comparison(fast, ref, atol: 1e-5, rtol: 1e-4)
            #expect(c.passed, "\(model.name) layer \(layer.index): \(c)")
        }
    }

    /// Real Moonlight int4 shapes (2048 x 1408, 64 experts, top-6).
    @Test func fastMatchesReferenceOnMoonlight() throws {
        try #require(TestPaths.hasMoonlightInt4, "Moonlight int4 not downloaded")
        let dir = TestPaths.moonlightInt4
        let arch = try ModelArchitecture.load(contentsOf: dir.appendingPathComponent("config.json"))
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        let weights = ModelWeights(store: try WeightStore(directory: dir), device: ctx.device)
        guard case .moe(let spec) = arch.layers[3].ffn else { return }
        let moe = try MoEFFN(spec: spec, hidden: arch.hiddenSize)
        let w = try MoEWeights(weights: weights, layer: 3, spec: spec, hidden: arch.hiddenSize,
                               quantization: arch.quantization)
        var rng = SplitMix(seed: 11)
        let t = 5
        let x = (0..<(t * arch.hiddenSize)).map { _ in Float(rng.normal()) }
        let ref = try Self.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: .reference)
        let fast = try Self.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: .fast)
        let c = Comparison(fast, ref, atol: 1e-4, rtol: 1e-4)
        #expect(c.passed, "Moonlight layer 3: \(c)")
    }
}

/// Fast router selection is bit-identical to the reference kernel.
@Suite struct FastRouterTests {
    struct Config: Sendable, CustomTestStringConvertible {
        let experts, topK, groups, topKGroups: Int
        let bias: Bool, ties: Bool
        var softmax = false
        var normalize = true
        /// Softmax groups ranked by their best score (DeepSeek-V2).
        var groupMax = false
        var testDescription: String {
            "E\(experts) top\(topK) G\(groups)/\(topKGroups)" + (bias ? " bias" : "") + (ties ? " ties" : "")
                + (softmax ? " softmax" : "") + (normalize ? "" : " unnormalised") + (groupMax ? " group max" : "")
        }
    }
    static let configs: [Config] = [
        .init(experts: 256, topK: 8, groups: 1, topKGroups: 1, bias: false, ties: false, softmax: true),
        .init(experts: 256, topK: 8, groups: 1, topKGroups: 1, bias: false, ties: true, softmax: true),
        .init(experts: 128, topK: 8, groups: 1, topKGroups: 1, bias: false, ties: false, softmax: true, normalize: false),
        .init(experts: 1024, topK: 16, groups: 1, topKGroups: 1, bias: false, ties: true, softmax: true),
        .init(experts: 8, topK: 2, groups: 1, topKGroups: 1, bias: false, ties: true, softmax: true),
        .init(experts: 4, topK: 1, groups: 1, topKGroups: 1, bias: true, ties: false),
        .init(experts: 250, topK: 16, groups: 1, topKGroups: 1, bias: false, ties: true, softmax: true),
        .init(experts: 33, topK: 16, groups: 1, topKGroups: 1, bias: true, ties: true),
        .init(experts: 8, topK: 2, groups: 2, topKGroups: 1, bias: true, ties: false),
        .init(experts: 64, topK: 6, groups: 1, topKGroups: 1, bias: true, ties: false),
        .init(experts: 64, topK: 6, groups: 1, topKGroups: 1, bias: false, ties: true),
        .init(experts: 384, topK: 8, groups: 1, topKGroups: 1, bias: true, ties: false),
        .init(experts: 384, topK: 8, groups: 1, topKGroups: 1, bias: true, ties: true),
        .init(experts: 256, topK: 8, groups: 8, topKGroups: 4, bias: true, ties: false),
        .init(experts: 160, topK: 6, groups: 8, topKGroups: 3, bias: true, ties: true),
        .init(experts: 1024, topK: 16, groups: 64, topKGroups: 8, bias: false, ties: true),
        .init(experts: 33, topK: 5, groups: 1, topKGroups: 1, bias: false, ties: false),
        // DeepSeek-V2 group_limited_greedy: 160 experts in 8 groups, 3 chosen, top-6, unnormalised.
        .init(experts: 160, topK: 6, groups: 8, topKGroups: 3, bias: false, ties: false, softmax: true,
              normalize: false, groupMax: true),
        .init(experts: 160, topK: 6, groups: 8, topKGroups: 3, bias: false, ties: true, softmax: true,
              normalize: false, groupMax: true),
        .init(experts: 64, topK: 4, groups: 64, topKGroups: 5, bias: false, ties: true, softmax: true,
              normalize: false, groupMax: true),
    ]

    @Test(arguments: configs)
    func fastMatchesReferenceExactly(_ c: Config) throws {
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        let spec = MoESpec(numRoutedExperts: c.experts, numSharedExperts: 0, topK: c.topK, expertIntermediateSize: 1,
                           router: RouterSpec(scoring: c.softmax ? .softmax : .sigmoid, usesCorrectionBias: c.bias,
                                              normalizeTopK: c.normalize, routedScalingFactor: c.softmax ? 1 : 2.5,
                                              numGroups: c.groups, topKGroups: c.topKGroups,
                                              groupScore: c.groupMax ? .max : .sumOfTopTwo))
        let moe = try MoEFFN(spec: spec, hidden: 1)
        var rng = SplitMix(seed: UInt64(c.experts * 31 + c.topK))
        let t = 9
        let logits = (0..<(t * c.experts)).map { _ -> Float in
            let v = Float(rng.normal()) * 2
            return c.ties ? (v * 2).rounded() / 2 : v
        }
        let biasValues = (0..<c.experts).map { _ in UInt16((Float(rng.normal()) * 0.05).bitPattern >> 16) }
        let biasBuf = ctx.device.makeBuffer(bytes: biasValues, length: biasValues.count * 2, options: .storageModeShared)!
        let bias = c.bias ? GPUTensor(name: "bias", dtype: .bf16, shape: [c.experts], slice: BufferSlice(biasBuf)) : nil
        let lb = try ctx.floatBuffer(logits)
        func run(_ k: KernelFamily) throws -> ([Int32], [Float]) {
            moe.routerKernels = k
            let ib = try ctx.floatBuffer(count: t * c.topK), wb = try ctx.floatBuffer(count: t * c.topK)
            try ctx.run { enc in
                try moe.encodeSelect(enc, ops: ops, logits: BufferSlice(lb), bias: bias,
                                     indices: BufferSlice(ib), weights: BufferSlice(wb), tokens: t)
            }
            let ip = ib.contents().bindMemory(to: Int32.self, capacity: t * c.topK)
            return (Array(UnsafeBufferPointer(start: ip, count: t * c.topK)), wb.floats(count: t * c.topK))
        }
        let ref = try run(.reference)
        let fast = try run(.fast)      // moe/router_lanes without groups, moe/router_fast
        #expect(fast.0 == ref.0, "\(c.testDescription) indices")
        #expect(fast.1 == ref.1, "\(c.testDescription) weights")
        #expect(ops.pipelineNames.contains { $0.hasPrefix("router_select_lanes") } == (c.topKGroups >= c.groups))
    }

    /// Whatever the scores are, topK different experts come out, in order.
    @Test(arguments: [false, true]) func brokenScoresStayInRange(softmax: Bool) throws {
        var rows = [[Float]](repeating: (0..<256).map { Float($0 % 7) }, count: 4)
        for i in 100..<120 { rows[0][i] = .nan }
        rows[1] = [Float](repeating: .nan, count: 256)
        rows[2] = [Float](repeating: -.infinity, count: 256)
        rows[3][255] = .infinity; rows[3][31] = .nan
        let spec = MoESpec(numRoutedExperts: 256, numSharedExperts: 0, topK: 8, expertIntermediateSize: 1,
                           router: RouterSpec(scoring: softmax ? .softmax : .sigmoid, usesCorrectionBias: false, normalizeTopK: true, routedScalingFactor: 1,
                                              numGroups: 1, topKGroups: 1, groupScore: .sumOfTopTwo))
        for row in rows {
            let r = try MoETests.select(spec, logits: [row])
            #expect(r.indices[0] == Array(Set(r.indices[0])).sorted() && r.indices[0].count == 8)
            #expect(r.indices[0].allSatisfy { (0..<256).contains($0) })
        }
    }
}

/// Routed experts batched by expert (prefill path: moe_worklist_* + moe_*_mm).
@Suite struct BatchedExpertTests {
    static func run(_ moe: MoEFFN, _ w: MoEWeights, ctx: MetalContext, ops: Ops, x: [Float], tokens t: Int,
                    kernels: KernelFamily, batchMin: Int) throws -> [Float] {
        moe.batchMinTokens = batchMin
        defer { moe.batchMinTokens = 16 }
        return try FastExpertKernelTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: kernels,
                                             poisonScratch: true)
    }

    static func input(_ tokens: Int, _ hidden: Int, seed: UInt64) -> [Float] {
        var rng = SplitMix(seed: seed)
        return (0..<(tokens * hidden)).map { _ in Float(rng.normal()) }
    }

    /// Many tokens, so experts get several rows and some get more than one tile.
    @Test(arguments: GPUOpsTests.moeModels)
    func batchedMatchesReference(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        let t = 70
        for layer in s.arch.layers {
            guard case .moe(let spec) = layer.ffn else { continue }
            let moe = try MoEFFN(spec: spec, hidden: s.hidden)
            let w = try MoEWeights(weights: s.weights, layer: layer.index, spec: spec, hidden: s.hidden,
                                   quantization: s.arch.quantization, prefix: s.moePrefix(layer.index), names: s.arch.names)
            let x = Self.input(t, s.hidden, seed: UInt64(layer.index))
            let ref = try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: x, tokens: t, kernels: .reference, batchMin: 16)
            // Default tiles and thin tiles (bit-identical to each other).
            moe.thinBelow = 0
            let batched = try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: x, tokens: t, kernels: .fast, batchMin: 16)
            moe.thinBelow = .max / 1024
            let thin = try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: x, tokens: t, kernels: .fast, batchMin: 16)
            let c = Comparison(batched, ref, atol: 1e-5, rtol: 1e-4)
            #expect(c.passed, "\(model.name) layer \(layer.index): \(c)")
            #expect(thin == batched, "\(model.name) layer \(layer.index): thin tiles differ from default tiles")
        }
    }

    /// Ungated (relu2) experts: the up-only kernels give the bits of the gated
    /// kernels run with gate = up, for every kernel path (reference, per-token
    /// fast, default tiles, thin tiles, thin tiles with half staging).
    @Test(arguments: GPUOpsTests.moeModels)
    func ungatedKernelsMatchGateEqualsUp(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        let t = 70
        var checked = 0
        for layer in s.arch.layers {
            guard case .moe(let spec) = layer.ffn, !spec.gatedExperts else { continue }
            let moe = try MoEFFN(spec: spec, hidden: s.hidden)
            let w = try MoEWeights(weights: s.weights, layer: layer.index, spec: spec, hidden: s.hidden,
                                   quantization: s.arch.quantization, prefix: s.moePrefix(layer.index), names: s.arch.names)
            if case .int4 = w.expertFormat { _ = w.checkHalfExactScales() }
            let x = Self.input(t, s.hidden, seed: UInt64(layer.index))
            // (kernels, batchMin, thinBelow, halfStaging)
            let paths: [(String, KernelFamily, Int, Int, Bool)] = [
                ("reference", .reference, 16, 0, false), ("per-token fast", .fast, .max, 0, false),
                ("default tiles", .fast, 16, 0, false), ("thin tiles", .fast, 16, .max / 1024, false),
                ("thin half", .fast, 16, .max / 1024, true)]
            for (name, kernels, batchMin, thin, half) in paths {
                moe.thinBelow = thin
                moe.halfStaging = half
                var out: [[UInt32]] = []
                for ungated in [false, true] {
                    moe.ungatedKernels = ungated
                    out.append(try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: x, tokens: t, kernels: kernels,
                                            batchMin: batchMin).map(\.bitPattern))
                }
                #expect(out[0].contains { $0 != 0 })
                #expect(out[1] == out[0], "\(model.name) layer \(layer.index) \(name): up-only kernels differ")
            }
            checked += 1
        }
        if s.arch.layers.contains(where: { if case .moe(let m) = $0.ffn { !m.gatedExperts } else { false } }) {
            #expect(checked > 0)
        }
    }

    /// A token's result does not depend on which other tokens share its tiles.
    @Test(arguments: GPUOpsTests.moeModels)
    func rowsAreIndependent(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        s.ops.matmulMinRows = Int.max   // same router and shared-expert kernels for every row count
        guard let layer = s.arch.layers.first(where: { if case .moe = $0.ffn { true } else { false } }),
              case .moe(let spec) = layer.ffn else { return }
        let moe = try MoEFFN(spec: spec, hidden: s.hidden)
        let w = try MoEWeights(weights: s.weights, layer: layer.index, spec: spec, hidden: s.hidden,
                               quantization: s.arch.quantization, prefix: s.moePrefix(layer.index), names: s.arch.names)
        let t = 70, h = s.hidden
        let x = Self.input(t, h, seed: 3)
        let all = try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: x, tokens: t, kernels: .fast, batchMin: 1)
        for (start, n) in [(0, 1), (10, 5), (33, 37)] {
            let part = try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: Array(x[(start * h)..<((start + n) * h)]),
                                    tokens: n, kernels: .fast, batchMin: 1)
            #expect(part == Array(all[(start * h)..<((start + n) * h)]), "\(model.name) rows \(start)..<\(start + n)")
        }
    }

    /// Tokens that read an expert they share once (moe/experts_shared) get the
    /// bits of tokens on their own: any number of them, alike or not, more tokens than
    /// one tile looks through, any length of runs, experts another rank owns.
    @Test(arguments: GPUOpsTests.moeModels)
    func sharedReadsKeepTheBits(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        guard let layer = s.arch.layers.first(where: { if case .moe = $0.ffn { true } else { false } }),
              case .moe(let own) = layer.ffn else { return }
        // Choices are looked through eight at a time: also with 8 and more per token, as real models have.
        let r = own.router, choice = r.topKGroups >= r.numGroups ? own.numRoutedExperts : own.numRoutedExperts / r.numGroups * r.topKGroups
        let most = min(choice, 16)
        for (topK, plan) in [(own.topK, PartitionPlan.single), (own.topK, PartitionPlan(rank: 1, worldSize: 2)), (8, .single), (most, .single)]
        where topK <= choice {
            var spec = own
            spec.topK = topK
            let moe = try MoEFFN(spec: spec, hidden: s.hidden)
            #expect(moe.sharedFrom == 0)
            // Refused partitions: `partitionedRanksMatch`.
            guard let w = try? MoEWeights(weights: s.weights, layer: layer.index, spec: spec, hidden: s.hidden, plan: plan,
                                          quantization: s.arch.quantization, prefix: s.moePrefix(layer.index), names: s.arch.names)
            else { #expect(plan.worldSize == 2); continue }
            moe.sharedFrom = 1
            guard moe.sharesReads(w, tokens: 1) else {
                #expect(!["int4", "fp4"].contains(w.expertFormat.kernelSuffix) || !spec.gatedExperts, "\(model.name): shared reads not used")
                continue
            }
            for t in [1, 2, 5, 10, 33, 300] {
                for alike in [false, true] {
                    var x = Self.input(t, s.hidden, seed: UInt64(t))
                    if alike {   // three different rows: every expert chosen many times
                        for i in x.indices { x[i] = x[i % (3 * s.hidden)] }
                    }
                    func out(_ from: Int, runs: Int? = nil) throws -> [UInt32] {
                        moe.sharedFrom = from
                        moe.sharedRuns = runs
                        return try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: x, tokens: t, kernels: .fast, batchMin: .max).map(\.bitPattern)
                    }
                    let own = try out(0)
                    #expect(own.contains { $0 != 0 } || plan.worldSize > 1)
                    #expect(try out(t) == own, "\(model.name) \(t) tokens, best \(topK), alike \(alike)")
                    for runs in [1, 3, 8] {
                        #expect(try out(1, runs: runs) == own, "\(model.name) \(t) tokens, best \(topK), alike \(alike), \(runs) runs")
                    }
                }
            }
        }
    }

    /// Under a partition, slots routed to experts this rank does not own add zero.
    @Test(arguments: GPUOpsTests.moeModels)
    func partitionedRanksMatch(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let s = try GPUOpsTests.Setup(model)
        guard let layer = s.arch.layers.first(where: { if case .moe = $0.ffn { true } else { false } }),
              case .moe(let spec) = layer.ffn else { return }
        let moe = try MoEFFN(spec: spec, hidden: s.hidden)
        let t = 40
        let x = Self.input(t, s.hidden, seed: 5)
        for rank in 0..<2 {
            // Latent experts are refused on several nodes (single node only for now).
            if spec.latentSize != nil {
                #expect(throws: ConfigError.self) {
                    _ = try MoEWeights(weights: s.weights, layer: layer.index, spec: spec, hidden: s.hidden,
                                       plan: PartitionPlan(rank: rank, worldSize: 2), quantization: s.arch.quantization,
                                       prefix: s.moePrefix(layer.index), names: s.arch.names)
                }
                continue
            }
            // An int4 shared expert splits only at whole scale groups
            // (synthetic-qwen2-moe-int4: 96 units, groups of 32): refused at load.
            if let q = s.arch.quantization, case .int4Grouped(let g, _, _, _) = q, spec.numSharedExperts > 0,
               (spec.sharedIntermediateSize / 2) % g != 0, s.weights.contains("\(s.moePrefix(layer.index)).shared_expert.down_proj.weight_packed") {
                #expect(throws: ConfigError.self) {
                    _ = try MoEWeights(weights: s.weights, layer: layer.index, spec: spec, hidden: s.hidden,
                                       plan: PartitionPlan(rank: rank, worldSize: 2), quantization: q,
                                       prefix: s.moePrefix(layer.index), names: s.arch.names)
                }
                continue
            }
            let w = try MoEWeights(weights: s.weights, layer: layer.index, spec: spec, hidden: s.hidden,
                                   plan: PartitionPlan(rank: rank, worldSize: 2), quantization: s.arch.quantization,
                                   prefix: s.moePrefix(layer.index), names: s.arch.names)
            let ref = try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: x, tokens: t, kernels: .reference, batchMin: 16)
            let batched = try Self.run(moe, w, ctx: s.ctx, ops: s.ops, x: x, tokens: t, kernels: .fast, batchMin: 16)
            let c = Comparison(batched, ref, atol: 1e-5, rtol: 1e-4)
            #expect(c.passed, "\(model.name) rank \(rank): \(c)")
        }
    }

    /// Real Moonlight int4 shapes, 40 tokens (batched path). The reference
    /// kernels on real weights can trip the GPU watchdog in a busy debug
    /// suite, so in debug only with METALCHICKEN_SLOW_TESTS=1.
    @Test(.enabled(if: QuantizedExpertTests.runSlow, "slow in debug: set METALCHICKEN_SLOW_TESTS=1 or use -c release"))
    func batchedMatchesReferenceOnMoonlight() throws {
        try #require(TestPaths.hasMoonlightInt4, "Moonlight int4 not downloaded")
        let dir = TestPaths.moonlightInt4
        let arch = try ModelArchitecture.load(contentsOf: dir.appendingPathComponent("config.json"))
        let ctx = try MetalContext.accurate(), ops = Ops(context: ctx)
        let weights = ModelWeights(store: try WeightStore(directory: dir), device: ctx.device)
        guard case .moe(let spec) = arch.layers[3].ffn else { return }
        let moe = try MoEFFN(spec: spec, hidden: arch.hiddenSize)
        let w = try MoEWeights(weights: weights, layer: 3, spec: spec, hidden: arch.hiddenSize,
                               quantization: arch.quantization)
        let t = 40
        let x = Self.input(t, arch.hiddenSize, seed: 12)
        let ref = try Self.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: .reference, batchMin: 16)
        let batched = try Self.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: .fast, batchMin: 16)
        let c = Comparison(batched, ref, atol: 1e-4, rtol: 1e-4)
        #expect(c.passed, "Moonlight layer 3: \(c)")
    }
}

/// Fast int4 expert kernels (decode and batched) at scale-group sizes other
/// than the fixtures' 32, on a one-layer checkpoint written here.
@Suite struct Int4GroupSizeTests {
    @Test(arguments: [8, 16, 64, 128])
    func fastMatchesReference(group: Int) throws {
        let hidden = 256, inter = 128, experts = 4, topK = 2
        var rng = SplitMix(seed: UInt64(group))
        func bf16(_ v: Float) -> UInt16 { UInt16(v.bitPattern >> 16) }
        var entries: [(String, String, [Int], [UInt8])] = [
            ("model.layers.0.mlp.gate.weight", "F32", [experts, hidden],
             rawBytes((0..<(experts * hidden)).map { _ in Float(rng.normal()) * 0.1 })),
        ]
        for e in 0..<experts {
            for (name, out, inn) in [("gate_proj", inter, hidden), ("up_proj", inter, hidden), ("down_proj", hidden, inter)] {
                let packed: [Int32] = (0..<(out * inn / 8)).map { _ in Int32(truncatingIfNeeded: rng.next()) }
                let scales: [UInt16] = (0..<(out * inn / group)).map { _ in bf16(0.01 + abs(Float(rng.normal())) * 0.02) }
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
        let spec = MoESpec(numRoutedExperts: experts, numSharedExperts: 0, topK: topK, expertIntermediateSize: inter,
                           router: RouterSpec(scoring: .sigmoid, usesCorrectionBias: false, normalizeTopK: true,
                                              routedScalingFactor: 1, numGroups: 1, topKGroups: 1))
        let moe = try MoEFFN(spec: spec, hidden: hidden)
        let w = try MoEWeights(weights: weights, layer: 0, spec: spec, hidden: hidden,
                               quantization: .int4Grouped(groupSize: group, ignore: []))
        #expect(w.expertFormat == .int4(groupSize: group))
        #expect(moe.fastSupported(w.expertFormat, inter: inter))
        for t in [3, 40] {   // decode kernels, batched (prefill) kernels
            let x = (0..<(t * hidden)).map { _ in Float(rng.normal()) }
            let ref = try FastExpertKernelTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: .reference)
            let fast = try FastExpertKernelTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: t, kernels: .fast)
            let c = Comparison(fast, ref, atol: 1e-4, rtol: 1e-4)
            #expect(c.passed, "group \(group) tokens \(t): \(c)")
        }
    }

    /// Groups the shift-indexed kernels cannot take fall back to the reference.
    @Test func nonPowerOfTwoGroupsUseReference() throws {
        let spec = MoESpec(numRoutedExperts: 4, numSharedExperts: 0, topK: 2, expertIntermediateSize: 96,
                           router: RouterSpec(scoring: .sigmoid, usesCorrectionBias: false, normalizeTopK: true,
                                              routedScalingFactor: 1, numGroups: 1, topKGroups: 1))
        let moe = try MoEFFN(spec: spec, hidden: 192)
        for g in [24, 40, 4] { #expect(!moe.fastSupported(.int4(groupSize: g), inter: 96)) }
        for g in [8, 32] { #expect(moe.fastSupported(.int4(groupSize: g), inter: 96)) }
    }
}
