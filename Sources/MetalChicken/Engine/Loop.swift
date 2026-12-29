import Accelerate
import Foundation
import Metal

// Looped layers (`LoopSpec`, Dory2): the conditioning of every (layer, pass)
// worked out once when the model is loaded, and the steps before and after a
// pass. The passes themselves are ordinary layers (`ModelArchitecture.unrolled`).

/// A layer's conditioning in one pass: constants of a given loop count.
/// Its norm weight, (1 + gamma) * w, is the layer's `attnNorm` / `ffnNorm`.
public struct LayerCondition: @unchecked Sendable {
    /// Low-rank step on the normed input: u += up(gate * down(u)).
    struct Adapter { let down, up: GPUTensor; let gate: BufferSlice }
    /// Added to the normed input (F32 [hidden]).
    let shift: GPUTensor
    let adapter: Adapter?
    /// 1 + the output gate (F32 [hidden]): the block's output times this.
    let outputScale: BufferSlice
}

/// The loop's own weights: what happens around the passes.
public struct LoopWeights: @unchecked Sendable {
    struct Entry { let norm, shift: GPUTensor; let inputMix: BufferSlice? }
    public let spec: LoopSpec
    /// Pass k's entry step (nil for the first: it reads state + h as is).
    let entries: [Entry?]
    /// Per pass and channel: exit gate * softplus(alpha).
    let exitScale: [BufferSlice]
    /// The state update's gate projection.
    let update, updateBias: GPUTensor

    /// Unrolled layer indices of pass k.
    func layers(_ k: Int) -> Range<Int> {
        let a = spec.firstLayer + k * spec.layerCount
        return a..<(a + spec.layerCount)
    }
}

/// Reads the conditioning weights and works out the constants for `spec.count` passes.
final class LoopLoader {
    private let w: ModelWeights
    private let root: String
    private let spec: LoopSpec
    private let hidden: Int
    /// [conditioningSize, count]: the vector of pass k in column k.
    private var vectors: [Float] = []
    /// Heads' outputs by name (a layer's are asked for once per pass).
    private var heads: [String: [[Float]]] = [:]

    init(weights: ModelWeights, root: String, spec: LoopSpec, hidden: Int) throws {
        w = weights; self.root = root; self.spec = spec; self.hidden = hidden
        let n = spec.conditioningSize, half = n / 2
        guard n > 0, n % 2 == 0 else { throw ConfigError.badField("loop conditioningSize") }
        func embed(_ v: Double) -> [Float] {
            let args = (0..<half).map { v * exp(-log(100.0) * Double($0) / Double(half)) * 100 }
            return args.map { Float(cos($0)) } + args.map { Float(sin($0)) }
        }
        let budget = embed(Double(min(spec.count, spec.maxCount)) / Double(spec.maxCount))
        let inputs = (0..<spec.count).map { embed(Double($0 + 1) / Double(spec.count)) + budget }
        let p = "\(root)loop_conditioner.mlp."
        let middle = try apply(p + "0", to: Self.columns(inputs), out: n, inn: 2 * n).map { $0.map { $0 / (1 + exp(-$0)) } }
        vectors = Self.columns(try apply(p + "2", to: Self.columns(middle), out: n, inn: n))
    }

    private static func columns(_ v: [[Float]]) -> [Float] { v[0].indices.flatMap { i in v.map { $0[i] } } }

    /// A Linear with bias on the CPU: x [inn, passes] -> per pass [out].
    private func apply(_ name: String, to x: [Float], out: Int, inn: Int) throws -> [[Float]] {
        _ = try w.tensor(name + ".weight", shape: [out, inn])
        _ = try w.tensor(name + ".bias", shape: [out])
        let m = try w.store.floats(name + ".weight"), b = try w.store.floats(name + ".bias"), k = spec.count
        var y = [Float](repeating: 0, count: out * k)
        vDSP_mmul(m, 1, x, 1, &y, 1, vDSP_Length(out), vDSP_Length(k), vDSP_Length(inn))
        return (0..<k).map { j in (0..<out).map { y[$0 * k + j] + b[$0] } }
    }

    /// Head `name` of the conditioning vector of pass `k`.
    private func head(_ name: String, _ k: Int, out: Int) throws -> [Float] {
        if heads[name] == nil { heads[name] = try apply(name, to: vectors, out: out, inn: spec.conditioningSize) }
        return heads[name]![k]
    }

    private func tensor(_ v: [Float], _ name: String) throws -> GPUTensor {
        guard let b = w.device.makeBuffer(bytes: v, length: v.count * 4, options: .storageModeShared) else {
            throw EngineError.bufferCreationFailed(name)
        }
        return GPUTensor(name: name, dtype: .f32, shape: [v.count], slice: BufferSlice(b))
    }

    private func scaledNorm(_ name: String, by gamma: [Float]) throws -> GPUTensor {
        _ = try w.tensor(name, shape: [hidden])
        return try tensor(zip(try w.store.floats(name), gamma).map { $0 * (1 + $1) }, name + " (conditioned)")
    }

    /// Layer `p`'s conditioning in pass `k`, and its norm's weight.
    func condition(layer p: String, norm: String, pass k: Int, quantization: WeightQuantization?) throws
        -> (norm: GPUTensor, condition: LayerCondition) {
        let l = p + ".loop_conditioning.", r = spec.adapterRank
        let adapter = r == 0 ? nil : LayerCondition.Adapter(
            down: try w.linear(l + "down_proj", out: r, in: hidden, quantization: quantization),
            up: try w.linear(l + "up_proj", out: hidden, in: r, quantization: quantization),
            gate: try tensor(try head(l + "adapter_gate", k, out: r), l + "adapter_gate").slice)
        return (try scaledNorm("\(p).\(norm).weight", by: try head(l + "gamma_head", k, out: hidden)),
                LayerCondition(shift: try tensor(try head(l + "beta_head", k, out: hidden), l + "beta_head"),
                               adapter: adapter,
                               outputScale: try tensor(try head(l + "gate_head", k, out: hidden).map { 1 + $0 },
                                                       l + "gate_head").slice))
    }

    func loop(quantization: WeightQuantization?) throws -> LoopWeights {
        let s = "\(root)loop_seam.", u = "\(root)state_update."
        _ = try w.tensor(u + "base_alpha_raw", shape: [hidden])
        let alpha = try w.store.floats(u + "base_alpha_raw").map { x in max(x, 0) + log1p(exp(-abs(x))) }   // softplus
        // A single pass never enters again, but the weights must still be there.
        _ = try w.tensor(s + "entry_norm.weight", shape: [hidden])
        return LoopWeights(
            spec: spec,
            entries: try (0..<spec.count).map { k in
                if k == 0 { return nil }
                return .init(norm: try scaledNorm(s + "entry_norm.weight", by: try head(s + "entry_gamma", k, out: hidden)),
                             shift: try tensor(try head(s + "entry_beta", k, out: hidden), s + "entry_beta"),
                             inputMix: spec.inputMixing
                                 ? try tensor(try head(s + "input_mix", k, out: hidden), s + "input_mix").slice : nil)
            },
            exitScale: try (0..<spec.count).map { k in
                let g = try head(s + "exit_gate", k, out: hidden)
                return try tensor(zip(g, alpha).map { ((k == 0 ? 1 : 0) + $0) * $1 }, s + "exit_gate").slice
            },
            update: try w.linear(u + "proj", out: hidden, in: hidden, quantization: quantization),
            updateBias: try w.tensor(u + "proj.bias", shape: [hidden]))
    }
}

/// Step scratch of a looped model, [rows, hidden] each.
final class LoopScratch: @unchecked Sendable {
    /// The state, the first layers' output h, a pass's input state + h, and work space.
    let state, base, input, work: MTLBuffer
    let adapter: MTLBuffer
    init(context c: MetalContext, spec: LoopSpec, hidden h: Int, maxTokens t: Int) throws {
        state = try c.floatBuffer(count: t * h)
        base = try c.floatBuffer(count: t * h)
        input = try c.floatBuffer(count: t * h)
        work = try c.floatBuffer(count: t * h)
        adapter = try c.floatBuffer(count: t * max(spec.adapterRank, 1))
    }
}

extension Ops {
    /// Rows [row0, row0 + rows) of a step whose linears run with `ops` (`Batch.runs`).
    typealias LoopRun = (ops: Ops, row0: Int, rows: Int)

    /// Before pass `k`: x (the first layers' output when k = 0; the state
    /// after) becomes the pass's input.
    func loopEnter(_ enc: MTLComputeCommandEncoder, w: LoopWeights, pass k: Int, x: BufferSlice, rows n: Int, hidden h: Int,
                   eps: Float, scratch s: LoopScratch) throws {
        let input = BufferSlice(s.input), base = BufferSlice(s.base), work = BufferSlice(s.work)
        if k == 0 {
            try copy(enc, x, to: BufferSlice(s.state), count: n * h)
            try copy(enc, x, to: base, count: n * h)
        }
        try add(enc, BufferSlice(s.state), base, out: input, count: n * h)
        guard let e = w.entries[k] else { return try copy(enc, input, to: x, count: n * h) }
        try rmsNorm(enc, x: input, weight: e.norm, out: x, rows: n, eps: eps)
        try addBias(enc, x: x, bias: e.shift, rows: n)
        if let mix = e.inputMix {
            try copy(enc, base, to: work, count: n * h)
            try scaleColumns(enc, x: work, by: mix, cols: h, count: n * h)
            try add(enc, x, work, out: x, count: n * h)
        }
    }

    /// After pass `k`: the state moves towards the pass's output x, and x becomes the state.
    func loopLeave(_ enc: MTLComputeCommandEncoder, w: LoopWeights, pass k: Int, x: BufferSlice, runs: [LoopRun], hidden h: Int,
                   scratch s: LoopScratch) throws {
        let n = runs.reduce(0) { $0 + $1.rows }, gate = BufferSlice(s.work)
        for r in runs {
            try r.ops.linear(enc, x: BufferSlice(s.input, offset: r.row0 * h * 4), weight: w.update,
                             out: gate.advanced(byBytes: r.row0 * h * 4), rows: r.rows)
        }
        try addBias(enc, x: gate, bias: w.updateBias, rows: n)
        let p = try pipeline("loop_update")
        enc.setComputePipelineState(p)
        bind(enc, BufferSlice(s.state), 0); bind(enc, x, 1); bind(enc, gate, 2); bind(enc, w.exitScale[k], 3)
        set(enc, UInt32(h), index: 4)
        grid(enc, p, h, n)
    }

    /// The normed input u of a conditioned layer: shifted, then through the adapter.
    func conditionInput(_ enc: MTLComputeCommandEncoder, _ c: LayerCondition, u: BufferSlice, runs: [LoopRun], hidden h: Int,
                        scratch s: LoopScratch) throws {
        let n = runs.reduce(0) { $0 + $1.rows }
        try addBias(enc, x: u, bias: c.shift, rows: n)
        guard let a = c.adapter else { return }
        let rank = a.down.shape[0], low = BufferSlice(s.adapter), work = BufferSlice(s.work)
        for r in runs {
            try r.ops.linear(enc, x: u.advanced(byBytes: r.row0 * h * 4), weight: a.down,
                             out: low.advanced(byBytes: r.row0 * rank * 4), rows: r.rows)
        }
        try scaleColumns(enc, x: low, by: a.gate, cols: rank, count: n * rank)
        for r in runs {
            try r.ops.linear(enc, x: low.advanced(byBytes: r.row0 * rank * 4), weight: a.up,
                             out: work.advanced(byBytes: r.row0 * h * 4), rows: r.rows)
        }
        try add(enc, u, work, out: u, count: n * h)
    }
}
