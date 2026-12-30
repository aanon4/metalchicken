import Foundation
import Testing
@testable import MetalChicken

/// Int4 routed experts on the real Moonlight checkpoint (skipped when absent),
/// against CPU maths that decodes the packed bytes independently. The CPU
/// side takes ~15 s unoptimised, so in debug builds it runs only with
/// METALCHICKEN_SLOW_TESTS=1 (`swift test -c release` always runs it).
@Suite(.serialized) struct QuantizedExpertTests {
    static var runSlow: Bool {
        #if DEBUG
        ProcessInfo.processInfo.environment["METALCHICKEN_SLOW_TESTS"] == "1"
        #else
        true
        #endif
    }

    /// CPU decode of a compressed-tensors int4 matrix to [out * in].
    static func dequantize(_ store: WeightStore, _ prefix: String, out: Int, in inn: Int, group: Int) throws -> [Float] {
        let packed = try store.bytes(prefix + ".weight_packed").bindMemory(to: UInt32.self)
        let scales = try store.bytes(prefix + ".weight_scale").bindMemory(to: UInt16.self)
        return [Float](unsafeUninitializedCapacity: out * inn) { w, count in
            for r in 0..<out {
                for c in 0..<inn {
                    let word = packed[(r * inn + c) / 8]
                    let q = Int((word >> UInt32(4 * (c % 8))) & 0xF) - 8
                    let s = Float(bitPattern: UInt32(scales[r * (inn / group) + c / group]) << 16)
                    w[r * inn + c] = Float(q) * s
                }
            }
            count = out * inn
        }
    }

    /// y[o] = sum_i w[o, i] x[i], accumulated in order with fma (as the kernels do).
    static func matvec(_ w: [Float], _ x: ArraySlice<Float>, out: Int) -> [Float] {
        let n = x.count, xs = Array(x)
        return w.withUnsafeBufferPointer { wp in
            xs.withUnsafeBufferPointer { xp in
                (0..<out).map { o in
                    var acc: Float = 0
                    let row = wp.baseAddress! + o * n
                    for i in 0..<n { acc = acc.addingProduct(xp[i], row[i]) }
                    return acc
                }
            }
        }
    }

    static func swiglu(gate: [Float], up: [Float], down: [Float], x: ArraySlice<Float>, inter: Int, hidden: Int) -> [Float] {
        let g = matvec(gate, x, out: inter), u = matvec(up, x, out: inter)
        let h = (0..<inter).map { (g[$0] / (1 + exp(-g[$0]))) * u[$0] }
        return matvec(down, h[...], out: hidden)
    }

    /// The whole model maps with no copies; every MoE layer reads int4 experts.
    @Test func moonlightLoads() throws {
        try #require(TestPaths.hasMoonlightInt4, "Moonlight int4 not downloaded (tools/fetch_models.sh moonlight)")
        let model = try MetalChicken.Model(directory: TestPaths.moonlightInt4, context: MetalContext.accurate())
        #expect(model.weights.copiedTensorCount == 0)
        let formats = model.layers.compactMap { l -> ExpertFormat? in
            if case .moe(let w) = l.ffn { return w.expertFormat } else { return nil }
        }
        #expect(formats.count == 26 && formats.allSatisfy { $0 == .int4(groupSize: 32) })
    }

    /// A checkpoint with an unsupported scheme is rejected at load.
    @Test func unsupportedQuantizationIsRejected() throws {
        var arch = try ModelArchitecture.load(contentsOf: TestPaths.syntheticModel.appendingPathComponent("config.json"))
        arch.quantization = .unsupported("fp8")
        #expect(throws: ConfigError.self) {
            try MetalChicken.Model(arch: arch, store: WeightStore(directory: TestPaths.syntheticModel),
                                   context: MetalContext.accurate())
        }
    }

    @Test(.enabled(if: runSlow, "slow in debug: set METALCHICKEN_SLOW_TESTS=1 or use -c release"))
    func moonlightMoELayerMatchesCPUDequant() throws {
        try #require(TestPaths.hasMoonlightInt4, "Moonlight int4 not downloaded (tools/fetch_models.sh moonlight)")
        let dir = TestPaths.moonlightInt4
        let arch = try ModelArchitecture.load(contentsOf: dir.appendingPathComponent("config.json"))
        guard case .int4Grouped(let group, _, _, _) = arch.quantization else { Issue.record("not int4"); return }
        let store = try WeightStore(directory: dir)
        let ctx = try MetalContext.accurate()
        let ops = Ops(context: ctx)
        let weights = ModelWeights(store: store, device: ctx.device)
        let layer = 5
        guard case .moe(let spec) = arch.layers[layer].ffn else { Issue.record("layer \(layer) not MoE"); return }
        let h = arch.hiddenSize, inter = spec.expertIntermediateSize, t = 1, e = spec.numRoutedExperts
        let w = try MoEWeights(weights: weights, layer: layer, spec: spec, hidden: h, quantization: arch.quantization)
        #expect(w.expertFormat == .int4(groupSize: 32))
        #expect(weights.copiedTensorCount == 0)

        var rng = SplitMix(seed: 7)
        let x = (0..<(t * h)).map { _ in Float(rng.normal()) }
        let moe = try MoEFFN(spec: spec, hidden: h)
        let scratch = try MoEScratch(context: ctx, spec: spec, hidden: h, maxTokens: t)
        let xb = try ctx.floatBuffer(x), out = try ctx.floatBuffer(count: t * h)
        try ctx.run { enc in
            try moe.encode(enc, ops: ops, weights: w, x: BufferSlice(xb), out: BufferSlice(out), tokens: t, scratch: scratch)
        }
        let gpu = out.floats(count: t * h)
        let routed = scratch.routedExperts(tokens: t, topK: spec.topK)

        // CPU router: sigmoid + bias for choice, unbiased weights, normalised, scaled.
        let p = "model.layers.\(layer).mlp"
        let router = try store.floats("\(p).gate.weight"), bias = try store.floats("\(p).gate.e_score_correction_bias")
        var cache: [Int: [[Float]]] = [:]
        func expert(_ i: Int) throws -> [[Float]] {
            if let c = cache[i] { return c }
            let q = "\(p).experts.\(i)"
            let m = [try Self.dequantize(store, q + ".gate_proj", out: inter, in: h, group: group),
                     try Self.dequantize(store, q + ".up_proj", out: inter, in: h, group: group),
                     try Self.dequantize(store, q + ".down_proj", out: h, in: inter, group: group)]
            cache[i] = m
            return m
        }
        let sharedInter = spec.sharedIntermediateSize
        let shared = [try store.floats("\(p).shared_experts.gate_proj.weight"),
                      try store.floats("\(p).shared_experts.up_proj.weight"),
                      try store.floats("\(p).shared_experts.down_proj.weight")]
        var cpu: [Float] = []
        for tok in 0..<t {
            let xt = x[(tok * h)..<((tok + 1) * h)]
            let logits = Self.matvec(router, xt, out: e)
            let scores = logits.map { 1 / (1 + exp(-$0)) }
            let order = (0..<e).sorted { (scores[$0] + bias[$0], -$0) > (scores[$1] + bias[$1], -$1) }
            let chosen = order.prefix(spec.topK).sorted()
            #expect(routed.indices[(tok * spec.topK)..<((tok + 1) * spec.topK)].map(Int.init) == chosen, "token \(tok) experts")
            let sum = chosen.reduce(Float(0)) { $0 + scores[$1] } + 1e-20
            var y = [Float](repeating: 0, count: h)
            for i in chosen {
                let m = try expert(i)
                let ye = Self.swiglu(gate: m[0], up: m[1], down: m[2], x: xt, inter: inter, hidden: h)
                let wgt = scores[i] / sum * spec.router.routedScalingFactor
                for o in 0..<h { y[o] += wgt * ye[o] }
            }
            let ys = Self.swiglu(gate: shared[0], up: shared[1], down: shared[2], x: xt, inter: sharedInter, hidden: h)
            for o in 0..<h { y[o] += ys[o] }
            cpu += y
        }
        expectClose(gpu, cpu, atol: 1e-4, rtol: 1e-3, "Moonlight layer \(layer) MoE (int4)")
    }
}

/// Small deterministic RNG for tests.
struct SplitMix {
    var state: UInt64
    init(seed: UInt64) { state = seed }
    mutating func next() -> UInt64 {
        state &+= 0x9E3779B97F4A7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    mutating func uniform() -> Double { Double(next() >> 11) / Double(1 << 53) }
    mutating func normal() -> Double {
        let u1 = max(uniform(), 1e-300), u2 = uniform()
        return (-2 * Foundation.log(u1)).squareRoot() * cos(2 * .pi * u2)
    }
}
