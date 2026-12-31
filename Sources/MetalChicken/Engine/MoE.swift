import Foundation
import Metal

// MARK: - SwiGLU MLP (dense FFN and shared experts)

public struct SwiGLUWeights: Sendable {
    /// nil: an ungated MLP, down(act(up x)) (Nemotron-H).
    public let gate: GPUTensor?  // [inter, hidden]
    public let up: GPUTensor     // [inter, hidden]
    public let down: GPUTensor   // [hidden, inter]
    public var intermediate: Int { up.shape[0] }
    /// Projection biases (`mlp_bias` / StarCoder2's `use_bias`), nil when absent.
    public private(set) var gateBias: GPUTensor? = nil, upBias: GPUTensor? = nil, downBias: GPUTensor? = nil
    public var hasBias: Bool { gateBias != nil || upBias != nil || downBias != nil }

    init(gate: GPUTensor?, up: GPUTensor, down: GPUTensor) {
        self.gate = gate; self.up = up; self.down = down
    }

    /// Projections may be int4 under an int4 `quantization` (`ModelWeights.linear`).
    /// `names` gives the projections' names (a fused gate / up tensor is
    /// read as two row views).
    public init(weights: ModelWeights, prefix: String, hidden: Int, intermediate: Int,
                quantization: WeightQuantization? = nil, names: WeightNames = .standard, gated: Bool = true,
                bias: Bool = false) throws {
        if !gated {
            gate = nil
            up = try weights.linear("\(prefix).\(names.up)", out: intermediate, in: hidden, quantization: quantization)
        } else if let gu = names.gateUp {
            let both = try weights.linear("\(prefix).\(gu)", out: 2 * intermediate, in: hidden, quantization: quantization)
            gate = both.rows(0..<intermediate)
            up = both.rows(intermediate..<(2 * intermediate))
        } else {
            gate = try weights.linear("\(prefix).\(names.gate)", out: intermediate, in: hidden, quantization: quantization)
            up = try weights.linear("\(prefix).\(names.up)", out: intermediate, in: hidden, quantization: quantization)
        }
        down = try weights.linear("\(prefix).\(names.down)", out: hidden, in: intermediate, quantization: quantization)
        if bias {
            guard names.gateUp == nil else { throw ConfigError.unsupported("fused gate / up with biases") }
            if gated { gateBias = try weights.tensor("\(prefix).\(names.gate).bias", shape: [intermediate]) }
            upBias = try weights.tensor("\(prefix).\(names.up).bias", shape: [intermediate])
            downBias = try weights.tensor("\(prefix).\(names.down).bias", shape: [hidden])
        }
    }
}

/// Scratch for a SwiGLU MLP of up to `maxTokens` rows.
public final class SwiGLUScratch: @unchecked Sendable {
    let gate, up, act: MTLBuffer
    public let maxTokens: Int
    public let intermediate: Int

    public init(context: MetalContext, maxTokens: Int, intermediate: Int, from buffers: BufferSource? = nil) throws {
        let source = buffers ?? context
        self.maxTokens = maxTokens
        self.intermediate = intermediate
        gate = try source.floatBuffer(count: maxTokens * intermediate)
        up = try source.floatBuffer(count: maxTokens * intermediate)
        act = try source.floatBuffer(count: maxTokens * intermediate)
    }
}

extension Ops {
    /// out = down(act(gate(x)) * up(x)), act SiLU unless given. With `intermediate`, only that
    /// slice of the intermediate units is computed and `out` is this node's
    /// partial sum (the sum over a partition of slices is the full output).
    public func swiGLUMLP(_ enc: MTLComputeCommandEncoder, weights w: SwiGLUWeights, x: BufferSlice,
                          out: BufferSlice, rows: Int, scratch s: SwiGLUScratch,
                          intermediate range: Range<Int>? = nil, activation: Activation = .silu,
                          gateScale: Float? = nil, outputScale: Float? = nil) throws {
        try swiGLUMLP(enc, weights: w, x: x, out: out, rows: rows, scratch: s, intermediate: range, activation: activation,
                      gateScale: gateScale, outputScale: outputScale, input: nil)
    }

    func swiGLUMLP(_ enc: MTLComputeCommandEncoder, weights w: SwiGLUWeights, x: BufferSlice, out: BufferSlice, rows: Int,
                   scratch s: SwiGLUScratch, intermediate range: Range<Int>? = nil, activation: Activation = .silu,
                   gateScale: Float? = nil, outputScale: Float? = nil, input: InputRows?) throws {
        let split = try inputSplit(enc, input, x: x, rows: rows, for: [w.gate, w.up])
        for step in swiGLUSteps(enc, weights: w, x: x, out: out, rows: rows, scratch: s, intermediate: range,
                                activation: activation, gateScale: gateScale, outputScale: outputScale, split: split, power: input?.power ?? 0) { try step() }
    }

    /// `swiGLUMLP` as a lane: its launches in order, one per step.
    func swiGLUSteps(_ enc: MTLComputeCommandEncoder, weights w: SwiGLUWeights, x: BufferSlice,
                     out: BufferSlice, rows: Int, scratch s: SwiGLUScratch,
                     intermediate range: Range<Int>? = nil, activation: Activation = .silu,
                     gateScale: Float? = nil, outputScale: Float? = nil, split: SplitRows? = nil, power: Float = 0) -> [LaunchStep] {
        let r = range ?? 0..<w.intermediate
        precondition(r.lowerBound >= 0 && r.upperBound <= w.intermediate, "intermediate range out of bounds")
        precondition(rows <= s.maxTokens && r.count <= s.intermediate, "MLP scratch too small")
        guard !r.isEmpty else {
            return [{ try self.zero(enc, out: out, count: rows * w.down.shape[0]) }]
        }
        // Biases: the down bias belongs to the whole sum, so only unsplit MLPs have them.
        precondition(!w.hasBias || r == 0..<w.intermediate, "MLP biases with a partial intermediate range")
        var steps: [LaunchStep] = []
        func bias(_ b: GPUTensor?, _ y: BufferSlice) {
            if let b { steps.append { try self.addBias(enc, x: y, bias: b, rows: rows) } }
        }
        func project(_ x: BufferSlice, _ w: GPUTensor, _ y: BufferSlice, split: SplitRows? = nil, power: Float = 0) {
            steps.append { try self.linear(enc, x: x, weight: w, out: y, rows: rows, split: split, power: power) }
        }
        let act = BufferSlice(s.act)
        if let fullGate = w.gate {
            let gate = fullGate.rows(r), up = w.up.rows(r)
            let kernel = linearKernel(gate, rows: rows)
            let fuse = gateScale == nil && !w.hasBias && fusedDecode && linearKernel(up, rows: rows) == kernel
                && gate.dtype == up.dtype && gate.rowStride == up.rowStride && gate.int4?.groupSize == up.int4?.groupSize
            if fuse && kernel == .decode {
                steps.append { try self.decodeSwiGLU(enc, x: x, gate: gate, up: up, out: act, rows: rows, activation: activation, power: power) }
            } else if fuse && kernel == .perRow {
                steps.append { try self.linearSwiGLU(enc, x: x, gate: gate, up: up, out: act, rows: rows, activation: activation) }
            } else {
                let g = BufferSlice(s.gate), u = BufferSlice(s.up)
                project(x, gate, g, split: split, power: power)
                bias(w.gateBias, g)
                if let f = gateScale { steps.append { try self.scale(enc, x: g, by: f, count: rows * r.count) } }
                project(x, up, u, split: split, power: power)
                bias(w.upBias, u)
                steps.append { try self.swiglu(enc, gate: g, up: u, out: act, count: rows * r.count, activation: activation) }
            }
        } else {   // ungated: down(act(up x))
            project(x, w.up.rows(r), act, split: split, power: power)
            bias(w.upBias, act)
            steps.append { try self.activate(enc, act, count: rows * r.count, activation: activation) }
        }
        project(act, w.down.columns(r), out)
        bias(w.downBias, out)
        if let o = outputScale { steps.append { try self.scale(enc, x: out, by: o, count: rows * w.down.shape[0]) } }
        return steps
    }
}

// MARK: - Mixture of experts

/// Storage format of routed-expert matrices (the same for every expert of a
/// model).
public enum ExpertFormat: Sendable, Equatable {
    case f32, bf16
    /// Packed int4 with BF16 scales per `groupSize` inputs (`WeightQuantization`).
    case int4(groupSize: Int)
    /// Packed e2m1 (MXFP4 codes, same packing) with BF16 scales per `groupSize` inputs.
    case fp4(groupSize: Int)

    var kernelSuffix: String {
        switch self {
        case .f32: "f32"
        case .bf16: "bf16"
        case .int4: "int4"
        case .fp4: "fp4"
        }
    }

    /// The scale group of a packed format (nil for float formats).
    var groupSize: Int? {
        switch self {
        case .int4(let g), .fp4(let g): g
        case .f32, .bf16: nil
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
        guard case .int4Grouped(let group, _, _, let fp4) = quantization else {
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
        return ExpertMatrix(values: packed, scales: scale, format: fp4 ? .fp4(groupSize: group) : .int4(groupSize: group))
    }

    /// Whether every BF16 scale s makes q * s exact in half precision for
    /// all int4 values q in [-8, 7]: s is +-0, or 2^-17 <= |s| < 2^13 (the
    /// products then have at most 11 significant bits, no bit below 2^-24
    /// and magnitude at most 65280). Then staging the decoded weights as half
    /// changes no product (moe_*_thinh).
    static func scalesExactInHalf(_ bits: UnsafeBufferPointer<UInt16>) -> Bool {
        var bad: UInt16 = 0
        for b in bits {
            let mag = b & 0x7FFF, e = mag >> 7
            // Out of range unless zero: exponent field below 110 (2^-17) or above 139 (2^12).
            bad |= (mag != 0 && (e < 110 || e > 139)) ? 1 : 0
        }
        return bad == 0
    }

    /// `scalesExactInHalf` for this matrix's scales (false without int4 scales).
    var scalesExactInHalf: Bool {
        guard let sc = scales, case .int4 = format else { return false }
        let p = (sc.buffer.contents() + sc.offset).bindMemory(to: UInt16.self, capacity: sc.elementCount)
        return Self.scalesExactInHalf(UnsafeBufferPointer(start: p, count: sc.elementCount))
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
    /// [experts]: added to the router logits (`spec.router.logitBias`).
    public let routerBias: GPUTensor?
    public let expertFormat: ExpertFormat
    public let shared: SwiGLUWeights?
    /// [1, hidden]: the shared expert output is scaled by sigmoid(gate . x).
    public let sharedGate: GPUTensor?
    /// LatentMoE (`spec.latentSize`): fc1 [latent, hidden] before the
    /// experts, fc2 [hidden, latent] after their sum.
    public let latentIn: GPUTensor?, latentOut: GPUTensor?
    /// experts x 9 UInt64 addresses: (values, scales) for gate, up, down,
    /// then the gate / up / down biases (`spec.expertBias`, F32 copies in
    /// `expertBiases`); 0 = not owned / no scales / no biases.
    let expertTable: MTLBuffer
    static let tableEntries = 9   // ExpertPtrs in include/moe.h
    /// The owned experts' biases as F32: per expert gate [inter], up [inter], down [hidden].
    let expertBiases: MTLBuffer?
    let expertBuffers: [MTLBuffer]         // buffers the table points into (made resident)
    /// Whether `moe_*_lanes` may take the shared expert as one more expert,
    /// the table's last: int4 like the routed ones, as wide, and all here.
    let laneShared: Bool
    private let boundsLock = NSLock()
    private var bounds: MTLBuffer?
    /// Intermediate units computed per routed expert: the full size, or 0 if
    /// this node owns no routed experts.
    public let localExpertIntermediate: Int
    /// Whether the owned int4 experts' every scale passes
    /// `ExpertMatrix.scalesExactInHalf`, so the thin prefill tiles may stage
    /// their weights as half (bit-identically). False until
    /// `checkHalfExactScales` has run: scanning the scales reads every scale
    /// page (Qwen4: ~2 GB, 11 s at load, before the weights are resident),
    /// so the first thin-tile chunk starts it in the background
    /// (`halfExactScalesOrStartCheck`); results are the same either way.
    public var halfExactScales: Bool { exactLock.withLock { exact ?? false } }
    private let exactLock = NSLock()
    private var exact: Bool?
    private var checkStarted = false
    private let int4Matrices: [ExpertMatrix]

    /// `halfExactScales`, starting the scan in the background if it has not run.
    func halfExactScalesOrStartCheck() -> Bool {
        let (known, start) = exactLock.withLock { () -> (Bool?, Bool) in
            defer { checkStarted = true }
            return (exact, exact == nil && !checkStarted)
        }
        if start { DispatchQueue.global(qos: .utility).async { [self] in checkHalfExactScales() } }
        return known ?? false
    }

    /// Scans the scales once (later calls return the stored answer).
    @discardableResult public func checkHalfExactScales() -> Bool {
        if let e = exactLock.withLock({ exact }) { return e }
        let e = !int4Matrices.isEmpty && int4Matrices.allSatisfy(\.scalesExactInHalf)
        exactLock.withLock { exact = e }
        return e
    }
    /// This node's slice of the shared experts' intermediate dimension.
    public let sharedIntermediate: Range<Int>
    public let plan: PartitionPlan

    public init(weights: ModelWeights, layer: Int, spec: MoESpec, hidden: Int,
                plan: PartitionPlan = .single, quantization: WeightQuantization? = nil,
                prefix: String? = nil, names: WeightNames = .standard) throws {
        self.spec = spec
        self.plan = plan
        let p = prefix ?? "model.layers.\(layer).mlp"
        let e = spec.numRoutedExperts, inter = spec.expertIntermediateSize
        router = try weights.tensor("\(p).\(names.router).weight", shape: [e, hidden])
        bias = spec.router.usesCorrectionBias
            ? try weights.tensor("\(p).\(names.router).e_score_correction_bias", shape: [e]) : nil
        routerBias = spec.router.logitBias ? try weights.tensor("\(p).\(names.router).bias", shape: [e]) : nil
        // DeepSeek: "shared_experts"; Qwen: "shared_expert" with a sigmoid gate.
        // (Either stored form: float `weight`, or int4 `weight_packed`.)
        // Or beside the block (`names.layerSharedExpert`, Granite), with the MLP names.
        let layerShared = names.layerSharedExpert.flatMap { s -> String? in
            p.hasSuffix(".\(names.moeBlock)") ? "\(p.dropLast(names.moeBlock.count + 1)).\(s)" : nil
        }
        let single = ["weight", "weight_packed"].contains { weights.contains("\(p).shared_expert.gate_proj.\($0)") }
        let sharedPrefix = layerShared ?? (single ? "\(p).shared_expert" : "\(p).shared_experts")
        shared = spec.numSharedExperts > 0
            ? try SwiGLUWeights(weights: weights, prefix: sharedPrefix, hidden: hidden,
                                intermediate: spec.sharedIntermediateSize, quantization: quantization,
                                names: layerShared == nil ? .standard : names, gated: spec.gatedExperts) : nil
        let ed = spec.expertDim(hidden: hidden)
        if let l = spec.latentSize {
            guard plan.worldSize == 1 else { throw ConfigError.unsupported("latent experts on several nodes") }
            latentIn = try weights.linear("\(p).fc1_latent_proj", out: l, in: hidden, quantization: quantization)
            latentOut = try weights.linear("\(p).fc2_latent_proj", out: hidden, in: l, quantization: quantization)
        } else {
            latentIn = nil
            latentOut = nil
        }
        sharedGate = spec.sharedExpertGate
            ? try weights.tensor("\(p).shared_expert_gate.weight", shape: [1, hidden]) : nil

        var addresses: [UInt64] = []
        addresses.reserveCapacity(e * Self.tableEntries)
        let owned = plan.experts(e)
        // Biases: read as floats into one buffer (they are small), owned experts in order.
        let biasPer = 2 * inter + ed
        var biasBuffer: MTLBuffer? = nil
        if spec.expertBias, !owned.isEmpty {
            var values: [Float] = []
            values.reserveCapacity(owned.count * biasPer)
            for i in owned {
                let q = "\(p).experts.\(i)"
                for (name, n) in [(names.expertGate, inter), (names.expertUp, inter), (names.expertDown, ed)] {
                    let v = try weights.store.floats("\(q).\(name).bias")
                    guard v.count == n else { throw EngineError.shapeMismatch("\(q).\(name).bias", expected: [n], actual: [v.count]) }
                    values += v
                }
            }
            guard let b = weights.device.makeBuffer(bytes: values, length: values.count * 4, options: .storageModeShared)
            else { throw EngineError.bufferCreationFailed("expert biases") }
            biasBuffer = b
        }
        expertBiases = biasBuffer
        var buffers: [ObjectIdentifier: MTLBuffer] = [:]
        var format: ExpertFormat? = nil
        var int4: [ExpertMatrix] = []
        // Fused 3-D experts (Granite), viewed per expert as [E * rows, cols].
        var fused: (gateUp: GPUTensor, down: GPUTensor)? = nil
        if let gu = names.fusedExpertGateUp, let dn = names.fusedExpertDown, weights.contains("\(p).\(gu).weight") {
            let a = try weights.tensor("\(p).\(gu).weight", shape: [e, 2 * inter, hidden])
            let b = try weights.tensor("\(p).\(dn).weight", shape: [e, hidden, inter])
            for t in [a, b] where t.dtype != .bf16 && t.dtype != .f32 { throw EngineError.unsupportedDType(t.name, t.dtype) }
            guard !spec.expertBias else { throw ConfigError.unsupported("expert biases with fused 3-D experts") }
            guard spec.gatedExperts, spec.latentSize == nil else {
                throw ConfigError.unsupported("ungated or latent experts stored as fused 3-D tensors")
            }
            fused = (a.reshaped([e * 2 * inter, hidden]), b.reshaped([e * hidden, inter]))
        }
        for i in 0..<e {
            let q = "\(p).experts.\(i)"
            let mats = try fused.map { f -> [ExpertMatrix] in
                let format: ExpertFormat = f.gateUp.dtype == .bf16 ? .bf16 : .f32
                return [ExpertMatrix(values: f.gateUp.rows((2 * i * inter)..<((2 * i + 1) * inter)), scales: nil, format: format),
                        ExpertMatrix(values: f.gateUp.rows(((2 * i + 1) * inter)..<((2 * i + 2) * inter)), scales: nil, format: format),
                        ExpertMatrix(values: f.down.rows((i * hidden)..<((i + 1) * hidden)), scales: nil, format: format)]
            } ?? {
                let up = try ExpertMatrix.load(weights, prefix: "\(q).\(names.expertUp)", out: inter, in: ed,
                                               quantization: quantization)
                // Ungated experts: the gate slot points at the up rows (see ExpertActivation.relu2Ungated).
                let gate = spec.gatedExperts
                    ? try ExpertMatrix.load(weights, prefix: "\(q).\(names.expertGate)", out: inter, in: ed,
                                            quantization: quantization) : up
                return [gate, up,
                        try ExpertMatrix.load(weights, prefix: "\(q).\(names.expertDown)", out: ed, in: inter,
                                              quantization: quantization)]
            }()
            if format == nil { format = mats[0].format }
            for m in mats where m.format != format {
                throw ConfigError.unsupported("expert '\(m.values.name)' stored as \(m.format), others as \(format!)")
            }
            guard owned.contains(i) else {
                addresses += [UInt64](repeating: 0, count: Self.tableEntries)
                continue
            }
            for (j, m) in mats.enumerated() {
                if case .int4 = m.format, j != 0 || spec.gatedExperts { int4.append(m) }
                for t in [m.values, m.scales] {
                    guard let t else { addresses.append(0); continue }
                    addresses.append(t.buffer.gpuAddress + UInt64(t.offset))
                    buffers[ObjectIdentifier(t.buffer)] = t.buffer
                }
            }
            if let b = biasBuffer {
                let base = b.gpuAddress + UInt64((i - owned.lowerBound) * biasPer * 4)
                addresses += [base, base + UInt64(inter * 4), base + UInt64(2 * inter * 4)]
                buffers[ObjectIdentifier(b)] = b
            } else {
                addresses += [0, 0, 0]
            }
        }
        expertFormat = format!
        var oneMore = false
        if let sh = shared, let g = format!.groupSize, case .int4 = format!, MoEScratch.sharedFits(spec),
           plan.worldSize == 1, !sh.hasBias, (sh.gate != nil) == spec.gatedExperts, e < MoEFFN.worklistMaxExperts {
            let mats = [sh.gate ?? sh.up, sh.up, sh.down]
            oneMore = mats.allSatisfy { $0.int4?.groupSize == g && $0.rowStride == $0.shape[1] }
            if oneMore {
                for m in mats {
                    let scales = m.int4!.scales
                    addresses += [m.buffer.gpuAddress + UInt64(m.offset), scales.buffer.gpuAddress + UInt64(scales.offset)]
                    for b in [m.buffer, scales.buffer] { buffers[ObjectIdentifier(b)] = b }
                }
                addresses += [0, 0, 0]
            }
        }
        laneShared = oneMore
        int4Matrices = int4
        localExpertIntermediate = owned.isEmpty ? 0 : inter
        sharedIntermediate = plan.intermediate(spec.sharedIntermediateSize)
        if let g = shared?.down.int4?.groupSize, sharedIntermediate.lowerBound % g != 0 || sharedIntermediate.count % g != 0 {
            throw ConfigError.unsupported("int4 shared experts split \(sharedIntermediate) across ranks: not whole groups of \(g)")
        }
        guard let table = weights.device.makeBuffer(bytes: addresses, length: addresses.count * 8,
                                                    options: .storageModeShared)
        else { throw EngineError.bufferCreationFailed("expert table") }
        expertTable = table
        expertBuffers = Array(buffers.values)
    }

    /// What bounds each expert of the table (LaneBounds in moe/experts_lanes.metal),
    /// from its scales: worked out by the GPU at the first chunk that needs it.
    func laneBounds(_ ops: Ops, params: MoEFFN.ExpertParams) throws -> MTLBuffer {
        try boundsLock.withLock {
            if let bounds { return bounds }
            let experts = expertTable.length / (Self.tableEntries * 8)
            let b = try ops.context.floatBuffer(count: experts * 7)
            try ops.context.run { enc in
                enc.setComputePipelineState(try ops.pipeline("moe_lane_bounds"))
                enc.useResources(expertBuffers, usage: .read)
                enc.setBuffer(expertTable, offset: 0, index: 0)
                enc.setBuffer(b, offset: 0, index: 1)
                ops.set(enc, params, index: 2)
                enc.launchThreadgroups(MTLSize(width: experts, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
            bounds = b
            return b
        }
    }
}

/// Scratch for one MoE call of up to `maxTokens` tokens.
public final class MoEScratch: @unchecked Sendable {
    public let maxTokens: Int
    let logits, indices, weights, h, y, sharedOut, sharedGate: MTLBuffer
    /// LatentMoE: the experts' input fc1(x) and their weighted sum [tokens, latent].
    let latentX, latentSum: MTLBuffer?
    /// Batched (prefill) path: slots by expert, each expert's range of them,
    /// tiles, indirect dispatch sizes.
    let slotList, slotRow, slotRanges, tiles, dispatchArgs: MTLBuffer
    /// TensorOps tiles: the power of two of each input row (tokens, then slots).
    let rowScale: MTLBuffer
    let shared: SwiGLUScratch?
    /// What only `moe_*_lanes` need: made at their first use.
    let lanes: LaneExpertScratch

    public init(context: MetalContext, spec: MoESpec, hidden: Int, maxTokens: Int, from buffers: BufferSource? = nil) throws {
        let source = buffers ?? context
        self.maxTokens = maxTokens
        lanes = LaneExpertScratch(slots: maxTokens * (spec.topK + (Self.sharedFits(spec) ? 1 : 0)), hidden: hidden, expertDim: spec.expertDim(hidden: hidden), tokens: maxTokens)
        let t = maxTokens, k = spec.topK, most = k + (Self.sharedFits(spec) ? 1 : 0)   // slots per token
        logits = try source.floatBuffer(count: t * spec.numRoutedExperts)
        indices = try source.floatBuffer(count: t * k)   // Int32 storage, same size
        weights = try source.floatBuffer(count: t * k)
        let slots = t * most + MoEFFN.directRows - 1   // a short last tile reads whole tiles of rows
        h = try source.floatBuffer(count: slots * spec.expertIntermediateSize)
        y = try source.floatBuffer(count: slots * spec.expertDim(hidden: hidden))
        if let l = spec.latentSize {
            latentX = try source.floatBuffer(count: t * l)
            latentSum = try source.floatBuffer(count: t * l)
        } else {
            latentX = nil
            latentSum = nil
        }
        sharedOut = try source.floatBuffer(count: t * hidden)
        sharedGate = try source.floatBuffer(count: t)
        slotList = try source.floatBuffer(count: t * most)
        slotRow = try source.floatBuffer(count: t * most)
        slotRanges = try source.floatBuffer(count: 2 * (spec.numRoutedExperts + 1))
        let rows = min(MoEFFN.batchRows(context), MoEFFN.thinRows)   // the most tiles either shape cuts
        tiles = try source.floatBuffer(count: 4 * ((t * most + rows - 1) / rows + spec.numRoutedExperts + 1))
        dispatchArgs = try source.floatBuffer(count: 6)
        rowScale = try source.floatBuffer(count: t * k)
        shared = spec.numSharedExperts > 0
            ? try SwiGLUScratch(context: context, maxTokens: t, intermediate: spec.sharedIntermediateSize, from: source) : nil
    }

    /// Whether a shared expert has the routed ones' shape (`MoEWeights.laneShared`).
    static func sharedFits(_ spec: MoESpec) -> Bool {
        spec.numSharedExperts > 0 && spec.latentSize == nil && spec.sharedIntermediateSize == spec.expertIntermediateSize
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
        var groupMax: UInt32 = 0
    }
    struct ExpertParams {
        var tokens, topK, hidden, inter, group: UInt32
        var act: UInt32 = 0          // ExpertParams in include/moe.h: 0 SiLU GLU, 1 gpt-oss clamped
        var alpha: Float = 0, limit: Float = 0
        var xLength: UInt32 = 0
    }

    static let maxTopK = 16, maxGroups = 64

    // Defaults come from the tuning given at init; tests override them per object.
    /// Which routed-expert kernels to run. `.fast` (moe/experts_fast.metal, one
    /// simdgroup per output row) is used when the shapes allow it; the
    /// reference kernels (moe/experts_ref.metal) remain the oracle in tests.
    public var expertKernels: KernelFamily
    /// Router selection kernel: `.fast` (one simdgroup per token,
    /// bit-identical to the reference) or `.reference`.
    public var routerKernels: KernelFamily
    static let fastRouterMaxExperts = 1024   // kRouterMaxExperts in moe/router_fast.metal
    /// From this many tokens, `.fast` runs the routed experts batched by
    /// expert (moe_worklist_* + moe_*_mm): each expert's weights are read once
    /// per tile of `batchRows` of its tokens. `Int.max` disables it.
    public var batchMinTokens: Int
    /// Batched tile rows: EMM_ROWS, which the context compiled moe/experts_mm.metal with.
    static func batchRows(_ context: MetalContext) -> Int { context.tuning.performance.expertTileRows }
    static let batchOuts = 32                // kEMMOuts
    /// Thin tiles (moe_*_thin): rows, gate_up and down outputs, threads (kETRows, 2 / 4 x kETSubOuts, kETThreads).
    static let thinRows = 16, thinGateUpOuts = 64, thinDownOuts = 128, thinThreads = 128
    /// TensorOps tiles (moe_*_tensor): rows (16 or 32, bit-identical; 32 is faster from 3 to 96
    /// slots per expert, 48 was no faster) and outputs (kXTOuts).
    var tensorRows = 32
    static let tensorRowChoices = [16, 32]
    static let tensorOuts = 64
    /// FP4 experts read their weights in place (moe_*_direct): rows and outputs per tile.
    static let directRows = 32, directOuts = 32
    /// Int4 experts with operands in registers (moe_*_lanes): rows per tile; its
    /// gate / up outputs (the ungated kernel and down: twice as many) and threads.
    static let laneRows = 32, laneOuts = 32, laneThreads = 64
    /// From this many slots a down threadgroup computes 4 of a tile's output tiles
    /// (M5 Max: 512 tokens x 8 0.65 -> 0.68 ms, 1024 1.12 -> 1.05, 2048 2.07 -> 1.76).
    var laneWideDownFrom = 8192
    /// Tests turn it off: `.tensor` then stages int4 experts whatever their shape.
    public var laneKernels = true
    /// They take a shared expert of the routed ones' shape as one more expert (tests turn it off).
    public var laneSharedExpert = true
    /// Whether they can run: whole 32s, no biases or clamped activation (`lane_h_scale`
    /// bounds neither), and registers laid out as they assume.
    func runsLanes(_ format: ExpertFormat, _ context: MetalContext) -> Bool {
        guard laneKernels, case .int4(let group) = format, group >= 32, group & (group - 1) == 0,
              !spec.expertBias, spec.expertActivation == .silu || spec.expertActivation == .relu2Ungated else { return false }
        return spec.expertIntermediateSize % 32 == 0 && spec.expertDim(hidden: hidden) % 32 == 0 && context.hasLaneLayout
    }
    /// Whether `.tensor` has kernels for a format (else `.fast` runs): int4 in
    /// registers or staged, fp4 in place, one 32-wide product per scale group.
    func runsTensor(_ format: ExpertFormat) -> Bool {
        switch format {
        case .f32, .bf16: false
        case .int4: true
        case .fp4(let group):
            group == 32 && spec.expertIntermediateSize % 32 == 0 && spec.expertDim(hidden: hidden) % 32 == 0
        }
    }
    /// The kernels a TensorOps chunk runs (`Model.prepareKernels`).
    func tensorPipelines(_ format: ExpertFormat, _ context: MetalContext) -> [String] {
        if case .fp4 = format { return ["moe_split_rows", "moe_gate_up_direct_fp4", "moe_down_direct_fp4"] }
        let gateUp = !spec.gatedExperts && ungatedKernels ? "moe_up_" : "moe_gate_up_"
        let kind = runsLanes(format, context) ? "lanes" : "tensor_r\(tensorRows)"
        let codes = kind == "lanes" && format.groupSize == 32 && context.tuning.numerics.int8Activations && context.hasInt8Layout ? [gateUp + "codes_int4", "int8_rows"] : []
        return codes + (kind == "lanes" ? ["linear_split_rows", "moe_lane_bounds", "moe_combine_lanes"] : ["moe_row_scale"]) + [gateUp, "moe_down_"].map { "\($0)\(kind)_\(format.kernelSuffix)" }
    }
    /// Batched chunks whose average slots per expert (tokens x topK / experts)
    /// are below this use thin tiles; 0: never. Bit-identical either way.
    public var thinBelow: Int
    /// Decode-sized steps of at least this many tokens read experts they share
    /// once (Engine/SharedExperts.swift); 0: never. Bit-identical either way.
    public var sharedFrom: Int
    /// ... each simdgroup computing this many runs of outputs (nil: by the tokens). Bit-identical.
    var sharedRuns: Int?
    /// Up to `rankRouterMaxExperts` experts without groups are ranked at once
    /// (moe/router_rank); off: picked one by one. Bit-identical; tests turn it off to compare.
    var ranksExperts = true
    static let rankRouterMaxExperts = 256   // kRankExperts in moe/router_rank.metal
    /// Thin tiles stage weights as half when `MoEWeights.halfExactScales`
    /// (bit-identical; tests turn it off to compare).
    public var halfStaging = true
    /// Ungated experts (relu2) run the up-only kernels (moe_up_*); off, the
    /// gated kernels with gate = up (the expert table's gate slot points at
    /// the up rows). Bit-identical; tests turn it off to compare.
    public var ungatedKernels = true
    static let worklistMaxExperts = 1024     // kWorklistMaxExperts

    /// Whether the fast kernels can run these shapes: row lengths in whole
    /// 8-element words, and int4 scale groups that never split a word and
    /// are a power of two (the kernels index scales by shift).
    func fastSupported(_ format: ExpertFormat, inter: Int) -> Bool {
        guard hidden % 8 == 0, inter % 8 == 0 else { return false }
        if let g = format.groupSize { return g >= 8 && g & (g - 1) == 0 }
        return true
    }

    public init(spec: MoESpec, hidden: Int, tuning: KernelTuning = .defaults) throws {
        // Softmax routers take groups ranked by their best score only (DeepSeek-V2).
        if spec.router.scoring == .softmax,
           spec.router.usesCorrectionBias || (spec.router.numGroups > 1 && spec.router.groupScore != .max) {
            throw ConfigError.unsupported("softmax router with correction bias or top-2 expert groups")
        }
        if spec.router.numGroups > 1,
           spec.topK > spec.router.topKGroups * (spec.numRoutedExperts / spec.router.numGroups) {
            throw ConfigError.unsupported("top-k above the experts of the chosen groups")
        }
        guard spec.topK <= Self.maxTopK, spec.router.numGroups <= Self.maxGroups else {
            throw ConfigError.unsupported("top-k \(spec.topK) / groups \(spec.router.numGroups) above kernel limits")
        }
        self.spec = spec
        self.hidden = hidden
        expertKernels = tuning.numerics.expertKernels
        routerKernels = tuning.performance.routerKernels
        batchMinTokens = tuning.numerics.batchedExpertMinTokens   // by format: `Model.batchedExpertsFrom`
        thinBelow = tuning.performance.expertThinBelow
        sharedFrom = tuning.performance.expertSharedFrom
    }

    public func encode(_ enc: MTLComputeCommandEncoder, ops: Ops, weights w: MoEWeights, x: BufferSlice,
                       out: BufferSlice, tokens: Int, scratch s: MoEScratch) throws {
        try encode(enc, ops: ops, weights: w, x: x, out: out, tokens: tokens, scratch: s, input: nil)
    }

    /// What the experts of `tokens` tokens run on: any but the reference
    /// kernels, by expert, TensorOps tiles (4-bit experts only: their values
    /// are exact in half), those reading in place (fp4) or through registers (int4).
    private func kinds(_ w: MoEWeights, _ ops: Ops, tokens: Int) -> (fast: Bool, batched: Bool, tensor: Bool, direct: Bool, lanes: Bool) {
        let fast = expertKernels != .reference && fastSupported(w.expertFormat, inter: w.localExpertIntermediate)
            && spec.expertDim(hidden: hidden) % 8 == 0
        let batched = fast && (ops.expertBatching ?? (tokens >= batchMinTokens)) && spec.numRoutedExperts <= Self.worklistMaxExperts
        let tensor = batched && expertKernels == .tensor && runsTensor(w.expertFormat)
        let direct = tensor && w.expertFormat.kernelSuffix == "fp4"
        return (fast, batched, tensor, direct, tensor && !direct && runsLanes(w.expertFormat, ops.context))
    }

    /// Whether experts on lanes take their activations in 8 bits (moe/experts_int8).
    func runsCodes(_ format: ExpertFormat, _ ops: Ops, tokens: Int) -> Bool {
        format.groupSize == 32 && ops.takesInt8Rows(tokens, width: spec.expertDim(hidden: hidden))
    }

    /// Whether everything here reads x's split rows (written before: `InputRows.ready`), nothing x itself.
    func readsOnlySplit(_ w: MoEWeights, _ ops: Ops, tokens: Int) -> Bool {
        guard kinds(w, ops, tokens: tokens).lanes, w.latentIn == nil, w.sharedGate.map(ops.takesOneSplit) ?? true else { return false }
        let shared = w.laneShared && laneSharedExpert ? [] : [w.shared?.gate, w.shared?.up]
        return ops.readsOnlySplit([w.router] + shared, rows: tokens)
    }

    func encode(_ enc: MTLComputeCommandEncoder, ops: Ops, weights w: MoEWeights, x: BufferSlice,
                out: BufferSlice, tokens: Int, scratch s: MoEScratch, input: Ops.InputRows?) throws {
        precondition(tokens <= s.maxTokens, "MoE scratch too small")
        let ed = spec.expertDim(hidden: hidden)
        let (fast, batched, tensor, direct, lanes) = kinds(w, ops, tokens: tokens)
        // moe_*_lanes read x as 16-bit rows, which the router and the shared
        // expert's linears can read too (not LatentMoE: its experts read fc1(x)).
        let yInverse = lanes ? try s.lanes.yInverse(ops.context) : nil
        let direct16 = lanes && w.latentIn == nil
        let laneRows = lanes ? try (direct16 ? input?.split : nil) ?? s.lanes.rows(ops.context) : nil
        let codes = lanes && runsCodes(w.expertFormat, ops, tokens: tokens)
        let split = direct16 ? laneRows
            : try ops.inputSplit(enc, input, x: x, rows: tokens, for: [w.router, w.latentIn, w.shared?.gate, w.shared?.up])
        // The shared expert as each token's last slot.
        let oneMore = lanes && w.laneShared && laneSharedExpert, slotsPerToken = spec.topK + (oneMore ? 1 : 0)
        if direct16, let split, input?.ready != true { try ops.encodeSplit(enc, x: x, into: split, rows: tokens, width: hidden) }

        // Three independent lanes: router and routed experts, the shared
        // expert, its gate. They only read x and meet in the combine; aligned
        // at their ends, so the shared expert runs beside the routed ones.
        var routedLane: [LaunchStep] = [], sharedLane: [LaunchStep] = [], gateLane: [LaunchStep] = []
        routedLane.append { try ops.linear(enc, x: x, weight: w.router, out: BufferSlice(s.logits), rows: tokens, split: split, power: input?.power ?? 0) }
        if let b = w.routerBias { routedLane.append { try ops.addBias(enc, x: BufferSlice(s.logits), bias: b, rows: tokens) } }
        routedLane.append { [self] in
            try encodeSelect(enc, ops: ops, logits: BufferSlice(s.logits), bias: w.bias,
                             indices: BufferSlice(s.indices), weights: BufferSlice(s.weights), tokens: tokens)
        }

        // LatentMoE: the experts read fc1(x) and work in the latent width.
        let expertX = w.latentIn != nil && s.latentX != nil ? BufferSlice(s.latentX!) : x
        if let fc1 = w.latentIn, s.latentX != nil {
            routedLane.append { try ops.linear(enc, x: x, weight: fc1, out: expertX, rows: tokens, split: split) }
            if let laneRows { routedLane.append { try ops.encodeSplit(enc, x: expertX, into: laneRows, rows: tokens, width: ed) } }
        }
        let ep = ExpertParams(tokens: UInt32(tokens), topK: UInt32(spec.topK), hidden: UInt32(hidden),
                              inter: UInt32(w.localExpertIntermediate), group: 0)
        var groupParams = ep
        groupParams.hidden = UInt32(ed)
        if let g = w.expertFormat.groupSize { groupParams.group = UInt32(g) }
        if case .clampedSwiGLU(let alpha, let limit) = spec.expertActivation {
            (groupParams.act, groupParams.alpha, groupParams.limit) = (1, alpha, limit)
        }
        if spec.expertActivation == .relu2Ungated { groupParams.act = 2 }
        if direct16, input?.ready == true { groupParams.xLength = 1 }
        let bounds = lanes && !codes ? try w.laneBounds(ops, params: groupParams) : nil
        if oneMore { groupParams.topK = UInt32(slotsPerToken) }
        let suffix = w.expertFormat.kernelSuffix
        let ungated = ungatedKernels && !spec.gatedExperts
        var gateUp = ungated ? "moe_up_" : "moe_gate_up_"
        enc.useResources(w.expertBuffers, usage: .read)
        if batched {
            struct WorklistParams { var slots, experts, gateUpTilesX, downTilesX, tileRows, topK: UInt32 }
            let thin = !tensor && tokens * spec.topK < thinBelow * spec.numRoutedExperts
            if direct { gateUp = "moe_gate_up_" }   // ungated experts: gate = up
            let rows = direct ? Self.directRows : lanes ? Self.laneRows : tensor ? tensorRows : thin ? Self.thinRows : Self.batchRows(ops.context)
            let gateUpOuts = direct ? Self.directOuts : lanes ? (ungated ? 2 : 1) * Self.laneOuts : tensor ? Self.tensorOuts
                : thin ? (ungated ? Self.thinDownOuts : Self.thinGateUpOuts) : Self.batchOuts
            let wideDown = tokens * slotsPerToken >= laneWideDownFrom ? 4 : 1
            let downOuts = direct ? Self.directOuts : lanes ? 2 * Self.laneOuts * wideDown : tensor ? Self.tensorOuts : thin ? Self.thinDownOuts : Self.batchOuts
            let listed = spec.numRoutedExperts + (oneMore ? 1 : 0)
            let worklist = WorklistParams(slots: UInt32(tokens * spec.topK), experts: UInt32(listed),
                                          gateUpTilesX: UInt32((w.localExpertIntermediate + gateUpOuts - 1) / gateUpOuts),
                                          downTilesX: UInt32((ed + downOuts - 1) / downOuts), tileRows: UInt32(rows),
                                          topK: oneMore ? UInt32(spec.topK) : 0)
            routedLane.append {
                enc.setComputePipelineState(try ops.pipeline("moe_worklist_slots"))
                ops.bind(enc, BufferSlice(s.indices), 0)
                ops.bind(enc, BufferSlice(s.slotList), 1)
                ops.bind(enc, BufferSlice(s.slotRanges), 2)
                ops.set(enc, worklist, index: 3)
                ops.bind(enc, BufferSlice(s.slotRow), 4)
                enc.launchThreadgroups(MTLSize(width: listed, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            }
            routedLane.append {
                let pw = try ops.pipeline("moe_worklist_tiles")
                enc.setComputePipelineState(pw)
                ops.bind(enc, BufferSlice(s.slotRanges), 0)
                ops.bind(enc, BufferSlice(s.tiles), 1)
                ops.bind(enc, BufferSlice(s.dispatchArgs), 2)
                ops.set(enc, worklist, index: 3)
                enc.launchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: min(256, pw.maxTotalThreadsPerThreadgroup),
                                                                      height: 1, depth: 1))
            }
            // kXTSimdgroups x 32 (rows / 16 x 2 simdgroups) and kEMMThreads are both 4 per row; kETThreads
            let tg = MTLSize(width: direct ? 32 : lanes ? Self.laneThreads : thin ? Self.thinThreads : 4 * rows, height: 1, depth: 1)
            let kind = direct ? "direct_" : codes ? "codes_" : lanes ? "lanes_" : tensor ? "tensor_r\(rows)_" : !thin ? "mm_" : halfStaging && w.halfExactScalesOrStartCheck() ? "thinh_" : "thin_"
            for (name, input, output, argOffset) in [(gateUp + kind, expertX, BufferSlice(s.h), 0),
                                                      ("moe_down_" + kind, BufferSlice(s.h), BufferSlice(s.y), 12)] {
                let rowHalves = argOffset != 0 ? BufferSlice(s.h) : BufferSlice(s.y)
                if direct {   // each slot's input row as halves, by expert: x into y's buffer, h in place
                    routedLane.append { [self] in
                        struct SplitParams { var cols, topK: UInt32 }
                        let slots = argOffset != 0
                        enc.setComputePipelineState(try ops.pipeline("moe_split_rows"))
                        ops.bind(enc, input, 0)
                        ops.bind(enc, rowHalves, 1)
                        ops.bind(enc, BufferSlice(s.rowScale), 2)
                        ops.bind(enc, BufferSlice(s.slotList), 3)
                        ops.set(enc, SplitParams(cols: UInt32(slots ? w.localExpertIntermediate : ed),
                                                 topK: slots ? 0 : UInt32(spec.topK)), index: 4)
                        enc.launchThreadgroups(MTLSize(width: tokens * spec.topK, height: 1, depth: 1),
                                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    }
                } else if tensor && !lanes {   // each input row's power of two: x per token, h per slot
                    routedLane.append { [self] in
                        let slots = argOffset != 0
                        let ps = try ops.pipeline("moe_row_scale")
                        enc.setComputePipelineState(ps)
                        ops.bind(enc, input, 0)
                        ops.bind(enc, BufferSlice(s.rowScale), 1)
                        ops.set(enc, UInt32(slots ? w.localExpertIntermediate : ed), index: 2)
                        enc.launchThreadgroups(MTLSize(width: slots ? tokens * spec.topK : tokens, height: 1, depth: 1),
                                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    }
                }
                routedLane.append {
                    let x8 = codes && argOffset == 0 ? try ops.int8Rows(enc, laneRows!, rows: tokens, width: ed) : nil
                    let pm = try ops.pipeline(name + suffix)
                    enc.setComputePipelineState(pm)
                    if codes, let yInverse {
                        if let x8 { ops.bind(enc, x8.scales, 6) }
                        ops.bind(enc, BufferSlice(yInverse), 8)
                    } else if let yInverse, let laneRows, let bounds {   // x's powers of two (and h's, with the bounds), y's
                        ops.bind(enc, laneRows.scale, 6)
                        ops.bind(enc, BufferSlice(bounds), 7)
                        if argOffset != 0 { ops.bind(enc, BufferSlice(yInverse), 8) }
                    } else if tensor {
                        ops.bind(enc, BufferSlice(s.rowScale), 6)
                    }
                    ops.bind(enc, direct ? rowHalves : argOffset == 0 ? x8?.values ?? laneRows?.halves ?? input : input, 0)
                    enc.setBuffer(w.expertTable, offset: 0, index: 1)
                    ops.bind(enc, BufferSlice(s.slotList), 2)
                    ops.bind(enc, BufferSlice(s.tiles), 3)
                    ops.bind(enc, output, 4)
                    ops.set(enc, groupParams, index: 5)
                    enc.launchThreadgroups(indirectBuffer: s.dispatchArgs, indirectBufferOffset: argOffset,
                                           threadsPerThreadgroup: tg)
                }
            }
        } else if fast && sharesReads(w, tokens: tokens) {
            routedLane += sharedReads(enc, ops: ops, weights: w, x: expertX, tokens: tokens, scratch: s, params: groupParams)
        } else if fast {
            let rows = 4   // kRowsPerGroup in include/moe_fast.h
            let tg = MTLSize(width: 32 * rows, height: 1, depth: 1)
            routedLane.append { [self] in
                let pg = try ops.pipeline(gateUp + "fast_" + suffix)
                enc.setComputePipelineState(pg)
                ops.bind(enc, expertX, 0)
                enc.setBuffer(w.expertTable, offset: 0, index: 1)
                ops.bind(enc, BufferSlice(s.indices), 2)
                ops.bind(enc, BufferSlice(s.h), 3)
                ops.set(enc, groupParams, index: 4)
                enc.launchThreadgroups(MTLSize(width: (max(w.localExpertIntermediate, 1) + rows - 1) / rows,
                                               height: spec.topK, depth: tokens), threadsPerThreadgroup: tg)
            }
            routedLane.append { [self] in
                let pd = try ops.pipeline("moe_down_fast_" + suffix)
                enc.setComputePipelineState(pd)
                ops.bind(enc, BufferSlice(s.h), 0)
                enc.setBuffer(w.expertTable, offset: 0, index: 1)
                ops.bind(enc, BufferSlice(s.indices), 2)
                ops.bind(enc, BufferSlice(s.y), 3)
                ops.set(enc, groupParams, index: 4)
                enc.launchThreadgroups(MTLSize(width: (ed + rows - 1) / rows, height: spec.topK, depth: tokens),
                                       threadsPerThreadgroup: tg)
            }
        } else {
            routedLane.append { [self] in
                let pg = try ops.pipeline(gateUp + suffix)
                enc.setComputePipelineState(pg)
                ops.bind(enc, expertX, 0)
                enc.setBuffer(w.expertTable, offset: 0, index: 1)
                ops.bind(enc, BufferSlice(s.indices), 2)
                ops.bind(enc, BufferSlice(s.h), 3)
                ops.set(enc, groupParams, index: 4)
                dispatch3D(enc, pg, max(w.localExpertIntermediate, 1), spec.topK, tokens)
            }
            routedLane.append { [self] in
                let pd = try ops.pipeline("moe_down_" + suffix)
                enc.setComputePipelineState(pd)
                ops.bind(enc, BufferSlice(s.h), 0)
                enc.setBuffer(w.expertTable, offset: 0, index: 1)
                ops.bind(enc, BufferSlice(s.indices), 2)
                ops.bind(enc, BufferSlice(s.y), 3)
                ops.set(enc, groupParams, index: 4)
                dispatch3D(enc, pd, ed, spec.topK, tokens)
            }
        }

        if !oneMore, let shared = w.shared, let ss = s.shared {
            sharedLane = ops.swiGLUSteps(enc, weights: shared, x: x, out: BufferSlice(s.sharedOut), rows: tokens, scratch: ss,
                                         intermediate: w.sharedIntermediate,
                                         activation: spec.gatedExperts ? .silu : .relu2, split: split, power: input?.power ?? 0)
        }
        if let g = w.sharedGate {
            gateLane.append {
                if direct16, let split, input?.ready == true, ops.takesOneSplit(g) {
                    try ops.linearOne(enc, split, weight: g, out: BufferSlice(s.sharedGate), rows: tokens)
                } else {
                    try ops.linear(enc, x: x, weight: g, out: BufferSlice(s.sharedGate), rows: tokens)
                }
            }
        }
        // The short ones first: behind the routed experts, which fill the
        // GPU, they would start late and end last. (The shared expert beside the router
        // and the choice, which leave the memory idle: 9 us a layer slower, M5 Max. One
        // expert is a wait for memory, 17 + 11 us, that nothing else then hides.)
        try enc.launchLanes(gateLane, sharedLane, routedLane)
        // LatentMoE: out = fc2(sum of the routed experts) + shared (transformers' order).
        if let fc2 = w.latentOut, let sum = s.latentSum {
            try combine(enc, ops: ops, weights: w, out: BufferSlice(sum), width: ed, tokens: tokens, shared: 0, yInverse: yInverse, scratch: s)
            try ops.linear(enc, x: BufferSlice(sum), weight: fc2, out: out, rows: tokens)
            if w.shared != nil {
                try ops.add(enc, out, BufferSlice(s.sharedOut), out: out, count: tokens * hidden)
            }
            precondition(w.sharedGate == nil, "latent experts with a gated shared expert")
            return
        }

        try combine(enc, ops: ops, weights: w, out: out, width: hidden, tokens: tokens, shared: oneMore ? 2 : w.shared != nil ? 1 : 0, yInverse: yInverse, scratch: s)
    }

    /// out = the routed experts' rows by their weights, plus the shared expert's
    /// (`shared` as in moe_combine_lanes: 0 none, 1 from `sharedOut`, 2 a slot).
    private func combine(_ enc: MTLComputeCommandEncoder, ops: Ops, weights w: MoEWeights, out: BufferSlice, width: Int,
                         tokens: Int, shared: Int, yInverse: MTLBuffer?, scratch s: MoEScratch) throws {
        let pc = try ops.pipeline(yInverse != nil ? "moe_combine_lanes" : "moe_combine")
        enc.setComputePipelineState(pc)
        ops.bind(enc, BufferSlice(s.y), 0)
        ops.bind(enc, BufferSlice(s.weights), 1)
        ops.bind(enc, BufferSlice(s.sharedOut), 2)
        ops.bind(enc, out, 3)
        ops.set(enc, ExpertParams(tokens: UInt32(tokens), topK: UInt32(spec.topK + (shared == 2 ? 1 : 0)), hidden: UInt32(width),
                                  inter: UInt32(w.localExpertIntermediate), group: 0), index: 4)
        ops.set(enc, SIMD2<UInt32>(UInt32(shared), shared != 0 && w.sharedGate != nil ? 1 : 0), index: 5)
        ops.bind(enc, BufferSlice(s.sharedGate), 6)
        guard let yInverse else { return dispatch3D(enc, pc, width, tokens, 1) }
        ops.bind(enc, BufferSlice(yInverse), 7)
        ops.bind(enc, BufferSlice(s.slotRow), 8)
        enc.launchThreadgroups(MTLSize(width: (width + 127) / 128, height: tokens, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }

    /// Router selection from precomputed logits [tokens, experts]. Writes
    /// Int32 indices and float weights [tokens, topK], sorted by expert index.
    public func encodeSelect(_ enc: MTLComputeCommandEncoder, ops: Ops, logits: BufferSlice, bias: GPUTensor?,
                             indices: BufferSlice, weights: BufferSlice, tokens: Int) throws {
        let r = spec.router
        let fast: Bool
        switch routerKernels {
        case .reference: fast = false
        case .fast, .tensor: fast = spec.numRoutedExperts <= Self.fastRouterMaxExperts
        }
        // Every group chosen: no groups to rank.
        let flat = r.topKGroups >= r.numGroups, ranks = fast && flat && ranksExperts && spec.numRoutedExperts <= Self.rankRouterMaxExperts
        let name = !fast ? "router_select_" : ranks ? "router_select_rank_" : flat ? "router_select_flat_" : "router_select_fast_"
        let p: MTLComputePipelineState
        if let bias {
            switch bias.dtype {
            case .f32: p = try ops.pipeline(name + "f32")
            case .bf16: p = try ops.pipeline(name + "bf16")
            default: throw EngineError.unsupportedDType(bias.name, bias.dtype)
            }
        } else {
            p = try ops.pipeline(name + "f32")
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
                                  softmax: r.scoring == .softmax ? 1 : 0,
                                  groupMax: r.groupScore == .max ? 1 : 0), index: 4)
        if fast {
            enc.launchThreadgroups(MTLSize(width: tokens, height: 1, depth: 1),
                                   threadsPerThreadgroup: MTLSize(width: ranks ? (spec.numRoutedExperts + 31) / 32 * 32 : 32, height: 1, depth: 1))
        } else {
            dispatch3D(enc, p, tokens, 1, 1)
        }
    }

    func dispatch3D(_ enc: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, _ x: Int, _ y: Int, _ z: Int) {
        let w = min(p.threadExecutionWidth, max(x, 1))
        let hh = max(1, min(p.maxTotalThreadsPerThreadgroup / w, y))
        enc.launchThreads(MTLSize(width: x, height: y, depth: z),
                          threadsPerThreadgroup: MTLSize(width: w, height: hh, depth: 1))
    }
}

extension Model {
    /// Tokens from which these layers' experts run batched: their format decides.
    static func batchedExpertsFrom(_ layers: [Layer], _ t: KernelTuning) -> Int {
        let first = layers.lazy.compactMap { layer -> ExpertFormat? in
            if case .moe(let w) = layer.ffn { w.expertFormat } else { nil }
        }.first
        if case .fp4 = first { return t.numerics.batchedExpertMinTokensFP4 }
        return t.numerics.batchedExpertMinTokens
    }
}
