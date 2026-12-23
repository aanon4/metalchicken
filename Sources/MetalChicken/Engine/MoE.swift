import Foundation
import Metal

// MARK: - SwiGLU MLP (dense FFN and shared experts)

public struct SwiGLUWeights: Sendable {
    public let gate: GPUTensor   // [inter, hidden]
    public let up: GPUTensor     // [inter, hidden]
    public let down: GPUTensor   // [hidden, inter]
    public var intermediate: Int { gate.shape[0] }

    init(gate: GPUTensor, up: GPUTensor, down: GPUTensor) {
        self.gate = gate; self.up = up; self.down = down
    }

    public init(weights: ModelWeights, prefix: String, hidden: Int, intermediate: Int) throws {
        gate = try weights.tensor("\(prefix).gate_proj.weight", shape: [intermediate, hidden])
        up = try weights.tensor("\(prefix).up_proj.weight", shape: [intermediate, hidden])
        down = try weights.tensor("\(prefix).down_proj.weight", shape: [hidden, intermediate])
    }
}

/// Scratch for a SwiGLU MLP of up to `maxTokens` rows.
public final class SwiGLUScratch: @unchecked Sendable {
    let gate, up, act: MTLBuffer
    public let maxTokens: Int
    public let intermediate: Int

    public init(context: MetalContext, maxTokens: Int, intermediate: Int) throws {
        self.maxTokens = maxTokens
        self.intermediate = intermediate
        gate = try context.floatBuffer(count: maxTokens * intermediate)
        up = try context.floatBuffer(count: maxTokens * intermediate)
        act = try context.floatBuffer(count: maxTokens * intermediate)
    }
}

extension Ops {
    /// out = down(silu(gate(x)) * up(x)). With `intermediate`, only that
    /// slice of the intermediate units is computed and `out` is this node's
    /// partial sum (the sum over a partition of slices is the full output).
    public func swiGLUMLP(_ enc: MTLComputeCommandEncoder, weights w: SwiGLUWeights, x: BufferSlice,
                          out: BufferSlice, rows: Int, scratch s: SwiGLUScratch,
                          intermediate range: Range<Int>? = nil) throws {
        let r = range ?? 0..<w.intermediate
        precondition(r.lowerBound >= 0 && r.upperBound <= w.intermediate, "intermediate range out of bounds")
        precondition(rows <= s.maxTokens && r.count <= s.intermediate, "MLP scratch too small")
        guard !r.isEmpty else {
            try zero(enc, out: out, count: rows * w.down.shape[0])
            return
        }
        let gate = w.gate.rows(r), up = w.up.rows(r)
        if fusedDecode && fastLinear && rows < matmulMinRows && fastLinearSupported(gate) && fastLinearSupported(up)
            && gate.dtype == up.dtype && gate.rowStride == up.rowStride {
            try linearSwiGLU(enc, x: x, gate: gate, up: up, out: BufferSlice(s.act), rows: rows)
        } else {
            try linear(enc, x: x, weight: gate, out: BufferSlice(s.gate), rows: rows)
            try linear(enc, x: x, weight: up, out: BufferSlice(s.up), rows: rows)
            try swiglu(enc, gate: BufferSlice(s.gate), up: BufferSlice(s.up), out: BufferSlice(s.act),
                       count: rows * r.count)
        }
        try linear(enc, x: BufferSlice(s.act), weight: w.down.columns(r), out: out, rows: rows)
    }
}

// MARK: - Mixture of experts

/// Storage format of routed-expert matrices (the same for every expert of a
/// model).
public enum ExpertFormat: Sendable, Equatable {
    case f32, bf16
    /// Packed int4 with BF16 scales per `groupSize` inputs (`WeightQuantization`).
    case int4(groupSize: Int)

    var kernelSuffix: String {
        switch self {
        case .f32: "f32"
        case .bf16: "bf16"
        case .int4: "int4"
        }
    }
}

/// One routed-expert matrix [out, in]: plain weights, or packed int4 values
/// plus scales.
struct ExpertMatrix {
    let values: GPUTensor
    let scales: GPUTensor?
    let format: ExpertFormat

    /// Loads `<prefix>.weight`, or its int4 form when the checkpoint stores
    /// one. Checks every shape against [out, in].
    static func load(_ weights: ModelWeights, prefix: String, out: Int, in inn: Int,
                     quantization: WeightQuantization?) throws -> ExpertMatrix {
        let packedName = prefix + ".weight_packed"
        guard weights.contains(packedName) else {
            let t = try weights.tensor(prefix + ".weight", shape: [out, inn])
            switch t.dtype {
            case .f32: return ExpertMatrix(values: t, scales: nil, format: .f32)
            case .bf16: return ExpertMatrix(values: t, scales: nil, format: .bf16)
            default: throw EngineError.unsupportedDType(t.name, t.dtype)
            }
        }
        guard case .int4Grouped(let group, _, _) = quantization else {
            throw ConfigError.unsupported("'\(packedName)' present but config has no int4 quantization_config")
        }
        guard inn % 8 == 0, inn % group == 0 else {
            throw ConfigError.unsupported("int4 '\(prefix)': input size \(inn) not a multiple of 8 and \(group)")
        }
        let packed = try weights.tensor(packedName, shape: [out, inn / 8])
        let scale = try weights.tensor(prefix + ".weight_scale", shape: [out, inn / group])
        guard packed.dtype == .i32 else { throw EngineError.unsupportedDType(packed.name, packed.dtype) }
        guard scale.dtype == .bf16 else { throw EngineError.unsupportedDType(scale.name, scale.dtype) }
        let shapeName = prefix + ".weight_shape"
        if weights.contains(shapeName) {
            let file = try weights.store.file(for: shapeName)
            let info = try file.info(shapeName)
            let raw = try file.bytes(shapeName)
            let stored: [Int]
            switch info.dtype {
            case .i32: stored = raw.withMemoryRebound(to: Int32.self) { $0.map(Int.init) }
            case .i64: stored = raw.withMemoryRebound(to: Int64.self) { $0.map(Int.init) }
            default: throw EngineError.unsupportedDType(shapeName, info.dtype)
            }
            guard stored == [out, inn] else { throw EngineError.shapeMismatch(shapeName, expected: [out, inn], actual: stored) }
        }
        return ExpertMatrix(values: packed, scales: scale, format: .int4(groupSize: group))
    }
}

/// Router and expert weights of one MoE layer. Routed experts are reached
/// through a table of GPU addresses (gate, up, down per expert), so experts
/// may live anywhere in any shard file without copying. Under a partition
/// plan, entries of experts this node does not own are null (they contribute
/// zero); owned experts are whole.
public final class MoEWeights: @unchecked Sendable {
    public let spec: MoESpec
    public let router: GPUTensor           // [experts, hidden]
    public let bias: GPUTensor?            // [experts] e_score_correction_bias
    public let expertFormat: ExpertFormat
    public let shared: SwiGLUWeights?
    /// [1, hidden]: the shared expert output is scaled by sigmoid(gate . x).
    public let sharedGate: GPUTensor?
    /// experts x 6 UInt64 addresses: (values, scales) for gate, up, down;
    /// 0 = not owned / no scales.
    let expertTable: MTLBuffer
    let expertBuffers: [MTLBuffer]         // buffers the table points into (made resident)
    /// Intermediate units computed per routed expert: the full size, or 0 if
    /// this node owns no routed experts.
    public let localExpertIntermediate: Int
    /// This node's slice of the shared experts' intermediate dimension.
    public let sharedIntermediate: Range<Int>
    public let plan: PartitionPlan

    public init(weights: ModelWeights, layer: Int, spec: MoESpec, hidden: Int,
                plan: PartitionPlan = .single, quantization: WeightQuantization? = nil,
                prefix: String? = nil) throws {
        self.spec = spec
        self.plan = plan
        let p = prefix ?? "model.layers.\(layer).mlp"
        let e = spec.numRoutedExperts, inter = spec.expertIntermediateSize
        router = try weights.tensor("\(p).gate.weight", shape: [e, hidden])
        bias = spec.router.usesCorrectionBias
            ? try weights.tensor("\(p).gate.e_score_correction_bias", shape: [e]) : nil
        // DeepSeek: "shared_experts"; Qwen: "shared_expert" with a sigmoid gate.
        let sharedPrefix = weights.contains("\(p).shared_expert.gate_proj.weight") ? "\(p).shared_expert"
            : "\(p).shared_experts"
        shared = spec.numSharedExperts > 0
            ? try SwiGLUWeights(weights: weights, prefix: sharedPrefix, hidden: hidden,
                                intermediate: spec.sharedIntermediateSize) : nil
        sharedGate = spec.sharedExpertGate
            ? try weights.tensor("\(p).shared_expert_gate.weight", shape: [1, hidden]) : nil

        var addresses: [UInt64] = []
        addresses.reserveCapacity(e * 6)
        var buffers: [ObjectIdentifier: MTLBuffer] = [:]
        var format: ExpertFormat? = nil
        let owned = plan.experts(e)
        for i in 0..<e {
            let q = "\(p).experts.\(i)"
            let mats = [
                try ExpertMatrix.load(weights, prefix: q + ".gate_proj", out: inter, in: hidden, quantization: quantization),
                try ExpertMatrix.load(weights, prefix: q + ".up_proj", out: inter, in: hidden, quantization: quantization),
                try ExpertMatrix.load(weights, prefix: q + ".down_proj", out: hidden, in: inter, quantization: quantization),
            ]
            if format == nil { format = mats[0].format }
            for m in mats where m.format != format {
                throw ConfigError.unsupported("expert '\(m.values.name)' stored as \(m.format), others as \(format!)")
            }
            guard owned.contains(i) else {
                addresses += [0, 0, 0, 0, 0, 0]
                continue
            }
            for m in mats {
                for t in [m.values, m.scales] {
                    guard let t else { addresses.append(0); continue }
                    addresses.append(t.buffer.gpuAddress + UInt64(t.offset))
                    buffers[ObjectIdentifier(t.buffer)] = t.buffer
                }
            }
        }
        expertFormat = format!
        localExpertIntermediate = owned.isEmpty ? 0 : inter
        sharedIntermediate = plan.intermediate(spec.sharedIntermediateSize)
        guard let table = weights.device.makeBuffer(bytes: addresses, length: addresses.count * 8,
                                                    options: .storageModeShared)
        else { throw EngineError.bufferCreationFailed("expert table") }
        expertTable = table
        expertBuffers = Array(buffers.values)
    }
}

/// Scratch for one MoE call of up to `maxTokens` tokens.
public final class MoEScratch: @unchecked Sendable {
    public let maxTokens: Int
    let logits, indices, weights, h, y, sharedOut, sharedGate: MTLBuffer
    /// Batched (prefill) path: slots by expert, tiles, indirect dispatch sizes.
    let slotList, tiles, dispatchArgs: MTLBuffer
    let shared: SwiGLUScratch?

    public init(context: MetalContext, spec: MoESpec, hidden: Int, maxTokens: Int) throws {
        self.maxTokens = maxTokens
        let t = maxTokens, k = spec.topK
        logits = try context.floatBuffer(count: t * spec.numRoutedExperts)
        indices = try context.floatBuffer(count: t * k)   // Int32 storage, same size
        weights = try context.floatBuffer(count: t * k)
        h = try context.floatBuffer(count: t * k * spec.expertIntermediateSize)
        y = try context.floatBuffer(count: t * k * hidden)
        sharedOut = try context.floatBuffer(count: t * hidden)
        sharedGate = try context.floatBuffer(count: t)
        slotList = try context.floatBuffer(count: t * k)
        let rows = MoEFFN.batchRows(context)
        tiles = try context.floatBuffer(count: 4 * ((t * k + rows - 1) / rows + spec.numRoutedExperts))
        dispatchArgs = try context.floatBuffer(count: 6)
        shared = spec.numSharedExperts > 0
            ? try SwiGLUScratch(context: context, maxTokens: t, intermediate: spec.sharedIntermediateSize) : nil
    }

    /// Router outputs of the last call (for tests and diagnostics).
    public func routedExperts(tokens: Int, topK: Int) -> (indices: [Int32], weights: [Float]) {
        let ip = indices.contents().bindMemory(to: Int32.self, capacity: tokens * topK)
        return (Array(UnsafeBufferPointer(start: ip, count: tokens * topK)), weights.floats(count: tokens * topK))
    }
    public func routerLogits(tokens: Int, experts: Int) -> [Float] { logits.floats(count: tokens * experts) }
}

/// Reference MoE FFN: router, routed experts, shared experts, combine.
public final class MoEFFN: @unchecked Sendable {
    public let spec: MoESpec
    public let hidden: Int

    struct RouterParams {
        var tokens, experts, topK, groups, topKGroups, hasBias, normalize: UInt32
        var scaling: Float
        var softmax: UInt32 = 0
    }
    struct ExpertParams { var tokens, topK, hidden, inter, group: UInt32 }

    static let file = "moe_ref"
    static let fastFile = "moe_fast"
    static let maxTopK = 16, maxGroups = 64

    // Defaults come from the tuning given at init; tests override them per object.
    /// Which routed-expert kernels to run. `.fast` (moe_fast.metal, one
    /// simdgroup per output row) is used when the shapes allow it; the
    /// reference kernels (moe_ref.metal) remain the oracle in tests.
    public var expertKernels: KernelFamily
    /// Router selection kernel: `.fast` (one simdgroup per token,
    /// bit-identical to the reference) or `.reference`.
    public var routerKernels: KernelFamily
    static let fastRouterMaxExperts = 1024   // kRouterMaxExperts in moe_fast.metal
    /// From this many tokens, `.fast` runs the routed experts batched by
    /// expert (moe_worklist + moe_*_mm): each expert's weights are read once
    /// per tile of `batchRows` of its tokens. `Int.max` disables it.
    public var batchMinTokens: Int
    /// Batched tile rows: EMM_ROWS, which the context compiled moe_fast.metal with.
    static func batchRows(_ context: MetalContext) -> Int { context.tuning.performance.expertTileRows }
    static let batchOuts = 32                // kEMMOuts
    static let worklistMaxExperts = 1024     // kWorklistMaxExperts

    /// Whether the fast kernels can run these shapes: row lengths in whole
    /// 8-element words, and int4 scale groups that never split a word and
    /// are a power of two (the kernels index scales by shift).
    func fastSupported(_ format: ExpertFormat, inter: Int) -> Bool {
        guard hidden % 8 == 0, inter % 8 == 0 else { return false }
        if case .int4(let g) = format { return g >= 8 && g & (g - 1) == 0 }
        return true
    }

    public init(spec: MoESpec, hidden: Int, tuning: KernelTuning = .defaults) throws {
        if spec.router.scoring == .softmax, spec.router.usesCorrectionBias || spec.router.numGroups > 1 {
            throw ConfigError.unsupported("softmax router with correction bias or expert groups")
        }
        guard spec.topK <= Self.maxTopK, spec.router.numGroups <= Self.maxGroups else {
            throw ConfigError.unsupported("top-k \(spec.topK) / groups \(spec.router.numGroups) above kernel limits")
        }
        self.spec = spec
        self.hidden = hidden
        expertKernels = tuning.numerics.expertKernels
        routerKernels = tuning.performance.routerKernels
        batchMinTokens = tuning.numerics.batchedExpertMinTokens
    }

    public func encode(_ enc: MTLComputeCommandEncoder, ops: Ops, weights w: MoEWeights, x: BufferSlice,
                       out: BufferSlice, tokens: Int, scratch s: MoEScratch) throws {
        precondition(tokens <= s.maxTokens, "MoE scratch too small")
        try ops.linear(enc, x: x, weight: w.router, out: BufferSlice(s.logits), rows: tokens)
        try encodeSelect(enc, ops: ops, logits: BufferSlice(s.logits), bias: w.bias,
                         indices: BufferSlice(s.indices), weights: BufferSlice(s.weights), tokens: tokens)

        let ep = ExpertParams(tokens: UInt32(tokens), topK: UInt32(spec.topK), hidden: UInt32(hidden),
                              inter: UInt32(w.localExpertIntermediate), group: 0)
        var groupParams = ep
        if case .int4(let g) = w.expertFormat { groupParams.group = UInt32(g) }
        let suffix = w.expertFormat.kernelSuffix
        enc.useResources(w.expertBuffers, usage: .read)
        let fast: Bool
        switch expertKernels {
        case .reference: fast = false
        case .fast: fast = fastSupported(w.expertFormat, inter: w.localExpertIntermediate)
        }

        let batched = fast && tokens >= batchMinTokens && spec.numRoutedExperts <= Self.worklistMaxExperts
        if batched {
            struct WorklistParams { var slots, experts, gateUpTilesX, downTilesX: UInt32 }
            let b = Self.batchOuts
            let pw = try ops.pipeline("moe_worklist", file: Self.fastFile)
            enc.setComputePipelineState(pw)
            ops.bind(enc, BufferSlice(s.indices), 0)
            ops.bind(enc, BufferSlice(s.slotList), 1)
            ops.bind(enc, BufferSlice(s.tiles), 2)
            ops.bind(enc, BufferSlice(s.dispatchArgs), 3)
            ops.set(enc, WorklistParams(slots: UInt32(tokens * spec.topK), experts: UInt32(spec.numRoutedExperts),
                                        gateUpTilesX: UInt32((w.localExpertIntermediate + b - 1) / b),
                                        downTilesX: UInt32((hidden + b - 1) / b)), index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: min(256, pw.maxTotalThreadsPerThreadgroup),
                                                                    height: 1, depth: 1))
            let tg = MTLSize(width: 4 * Self.batchRows(ops.context), height: 1, depth: 1)   // kEMMThreads
            for (name, input, output, argOffset) in [("moe_gate_up_mm_", x, BufferSlice(s.h), 0),
                                                      ("moe_down_mm_", BufferSlice(s.h), BufferSlice(s.y), 12)] {
                let pm = try ops.pipeline(name + suffix, file: Self.fastFile)
                enc.setComputePipelineState(pm)
                ops.bind(enc, input, 0)
                enc.setBuffer(w.expertTable, offset: 0, index: 1)
                ops.bind(enc, BufferSlice(s.slotList), 2)
                ops.bind(enc, BufferSlice(s.tiles), 3)
                ops.bind(enc, output, 4)
                ops.set(enc, groupParams, index: 5)
                enc.dispatchThreadgroups(indirectBuffer: s.dispatchArgs, indirectBufferOffset: argOffset,
                                         threadsPerThreadgroup: tg)
            }
        } else if fast {
            let rows = 4   // kRowsPerGroup in moe_fast.metal
            let tg = MTLSize(width: 32 * rows, height: 1, depth: 1)
            let pg = try ops.pipeline("moe_gate_up_fast_" + suffix, file: Self.fastFile)
            enc.setComputePipelineState(pg)
            ops.bind(enc, x, 0)
            enc.setBuffer(w.expertTable, offset: 0, index: 1)
            ops.bind(enc, BufferSlice(s.indices), 2)
            ops.bind(enc, BufferSlice(s.h), 3)
            ops.set(enc, groupParams, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (max(w.localExpertIntermediate, 1) + rows - 1) / rows,
                                             height: spec.topK, depth: tokens), threadsPerThreadgroup: tg)
            let pd = try ops.pipeline("moe_down_fast_" + suffix, file: Self.fastFile)
            enc.setComputePipelineState(pd)
            ops.bind(enc, BufferSlice(s.h), 0)
            enc.setBuffer(w.expertTable, offset: 0, index: 1)
            ops.bind(enc, BufferSlice(s.indices), 2)
            ops.bind(enc, BufferSlice(s.y), 3)
            ops.set(enc, groupParams, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (hidden + rows - 1) / rows, height: spec.topK, depth: tokens),
                                     threadsPerThreadgroup: tg)
        } else {
            let pg = try ops.pipeline("moe_gate_up_" + suffix, file: Self.file)
            enc.setComputePipelineState(pg)
            ops.bind(enc, x, 0)
            enc.setBuffer(w.expertTable, offset: 0, index: 1)
            ops.bind(enc, BufferSlice(s.indices), 2)
            ops.bind(enc, BufferSlice(s.h), 3)
            ops.set(enc, groupParams, index: 4)
            dispatch3D(enc, pg, max(w.localExpertIntermediate, 1), spec.topK, tokens)

            let pd = try ops.pipeline("moe_down_" + suffix, file: Self.file)
            enc.setComputePipelineState(pd)
            ops.bind(enc, BufferSlice(s.h), 0)
            enc.setBuffer(w.expertTable, offset: 0, index: 1)
            ops.bind(enc, BufferSlice(s.indices), 2)
            ops.bind(enc, BufferSlice(s.y), 3)
            ops.set(enc, groupParams, index: 4)
            dispatch3D(enc, pd, hidden, spec.topK, tokens)
        }

        if let shared = w.shared, let ss = s.shared {
            try ops.swiGLUMLP(enc, weights: shared, x: x, out: BufferSlice(s.sharedOut), rows: tokens, scratch: ss,
                              intermediate: w.sharedIntermediate)
        }
        if let g = w.sharedGate {
            try ops.linear(enc, x: x, weight: g, out: BufferSlice(s.sharedGate), rows: tokens)
        }

        let pc = try ops.pipeline("moe_combine", file: Self.file)
        enc.setComputePipelineState(pc)
        ops.bind(enc, BufferSlice(s.y), 0)
        ops.bind(enc, BufferSlice(s.weights), 1)
        ops.bind(enc, BufferSlice(s.sharedOut), 2)
        ops.bind(enc, out, 3)
        ops.set(enc, ep, index: 4)
        ops.set(enc, SIMD2<UInt32>(w.shared != nil ? 1 : 0, w.sharedGate != nil ? 1 : 0), index: 5)
        ops.bind(enc, BufferSlice(s.sharedGate), 6)
        dispatch3D(enc, pc, hidden, tokens, 1)
    }

    /// Router selection from precomputed logits [tokens, experts]. Writes
    /// Int32 indices and float weights [tokens, topK], sorted by expert index.
    public func encodeSelect(_ enc: MTLComputeCommandEncoder, ops: Ops, logits: BufferSlice, bias: GPUTensor?,
                             indices: BufferSlice, weights: BufferSlice, tokens: Int) throws {
        let r = spec.router
        let fast: Bool
        switch routerKernels {
        case .reference: fast = false
        // The fast router is sigmoid-only so far: softmax uses the reference.
        case .fast: fast = spec.numRoutedExperts <= Self.fastRouterMaxExperts && r.scoring == .sigmoid
        }
        let (name, file) = fast ? ("router_select_fast_", Self.fastFile) : ("router_select_", Self.file)
        let p: MTLComputePipelineState
        if let bias {
            switch bias.dtype {
            case .f32: p = try ops.pipeline(name + "f32", file: file)
            case .bf16: p = try ops.pipeline(name + "bf16", file: file)
            default: throw EngineError.unsupportedDType(bias.name, bias.dtype)
            }
        } else {
            p = try ops.pipeline(name + "f32", file: file)
        }
        enc.setComputePipelineState(p)
        ops.bind(enc, logits, 0)
        if let bias { enc.setBuffer(bias.buffer, offset: bias.offset, index: 1) }
        else { ops.bind(enc, logits, 1) }   // unused when hasBias == 0
        ops.bind(enc, indices, 2)
        ops.bind(enc, weights, 3)
        ops.set(enc, RouterParams(tokens: UInt32(tokens), experts: UInt32(spec.numRoutedExperts),
                                  topK: UInt32(spec.topK), groups: UInt32(r.numGroups),
                                  topKGroups: UInt32(r.topKGroups), hasBias: bias != nil ? 1 : 0,
                                  normalize: r.normalizeTopK ? 1 : 0, scaling: r.routedScalingFactor,
                                  softmax: r.scoring == .softmax ? 1 : 0), index: 4)
        if fast {
            enc.dispatchThreadgroups(MTLSize(width: tokens, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        } else {
            dispatch3D(enc, p, tokens, 1, 1)
        }
    }

    func dispatch3D(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ x: Int, _ y: Int, _ z: Int) {
        let w = min(p.threadExecutionWidth, max(x, 1))
        let hh = max(1, min(p.maxTotalThreadsPerThreadgroup / w, y))
        enc.dispatchThreads(MTLSize(width: x, height: y, depth: z),
                            threadsPerThreadgroup: MTLSize(width: w, height: hh, depth: 1))
    }
}
