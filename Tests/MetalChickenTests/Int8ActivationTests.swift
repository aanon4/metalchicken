import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Int4 products of prompt chunks with activations in 8 bits (`numerics.activationBits`;
/// core/linear_int8, moe/experts_int8) against plain loops over the same codes.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU"))
struct Int8ActivationTests {
    typealias Shape = TensorLinearTests.Shape
    static func context(bits: Int = 8, halves: Int = 1) throws -> MetalContext {
        var t = KernelTuning.builtIn(for: try MetalContext().info)
        (t.numerics.tensorHalves, t.numerics.activationBits) = (halves, bits)
        return try MetalContext(tuning: t)
    }
    /// What the codes of `x`'s rows stand for, in the values' own order.
    static func coded(_ o: Ops, _ x: [Float], width: Int) throws -> [Double] {
        let rows = x.count / width, split = try Ops.SplitRows(o.context, rows: rows, inDim: width), xb = try o.context.floatBuffer(x)
        var c: (values: BufferSlice, scales: BufferSlice)!
        try o.context.run { enc in
            try o.encodeSplit(enc, x: BufferSlice(xb), into: split, rows: rows, width: width)
            c = try o.int8Rows(enc, split, rows: rows, width: width)
        }
        return decoded(c, count: x.count)
    }
    static func decoded(_ c: (values: BufferSlice, scales: BufferSlice), count: Int) -> [Double] {
        let codes = (c.values.buffer.contents() + c.values.offset).assumingMemoryBound(to: Int8.self)
        let scales = (c.scales.buffer.contents() + c.scales.offset).assumingMemoryBound(to: Float.self)
        return (0..<count).map { Double(codes[$0 / 8 * 8 + [0, 4, 1, 5, 2, 6, 3, 7][$0 % 8]]) * Double(scales[$0 / 64]) }
    }
    /// Rows with the largest of every `group` as 127, the others rounded to that scale.
    static func rounded(_ x: [Double], group: Int) -> [Double] {
        stride(from: 0, to: x.count, by: group).flatMap { at -> [Double] in
            let v = x[at..<(at + group)], m = v.map(abs).max()!
            return v.map { m == 0 ? 0 : ($0 * 127 / m).rounded(.toNearestOrEven) * m / 127 }
        }
    }
    static func values(_ w: GPUTensor) -> [Double] {
        let q = w.int4!, words = (w.buffer.contents() + w.offset).assumingMemoryBound(to: UInt32.self)
        let scales = (q.scales.buffer.contents() + q.scales.offset).assumingMemoryBound(to: UInt16.self)
        return (0..<w.shape[0]).flatMap { o in (0..<w.shape[1]).map { k in
            let at = o * w.rowStride + k
            return Double(Int((words[at / 8] >> (4 * UInt32(at % 8))) & 15) - 8) * Double(Float(bitPattern: UInt32(scales[at / 32]) << 16))
        } }
    }
    static func product(_ x: [Double], _ w: [Double], inner: Int) -> [Double] {
        let rows = x.count / inner, outs = w.count / inner
        var y = [Double](repeating: 0, count: rows * outs)
        x.withUnsafeBufferPointer { x in w.withUnsafeBufferPointer { w in
            for r in 0..<rows { for o in 0..<outs {
                var t = 0.0
                for k in 0..<inner { t += x[r * inner + k] * w[o * inner + k] }
                y[r * outs + o] = t
            } }
        } }
        return y
    }
    /// The largest error of a row, of that row's largest value.
    static func error(_ a: [Float], _ b: [Double], width: Int) -> Double {
        (0..<a.count / width).map { r in
            let i = (r * width)..<((r + 1) * width), size = b[i].map(abs).max()!
            let e = zip(a[i], b[i]).map { abs(Double($0) - $1) }.max()!
            return size == 0 ? (e == 0 ? 0 : .infinity) : e.isNaN ? .infinity : e / size
        }.max()!
    }

    /// Codes in their order, with a scale per 64 values; groups of zeros, and of very different sizes.
    @Test func codesOfRows() throws {
        let ctx = try Self.context(), o = TensorLinearTests.ops(ctx, .tensor), rows = 5, width = 320
        var x = BatchedExpertTests.input(rows, width, seed: 1)
        for i in x.indices { x[i] *= [1, 1e-3, 40, 0, 7][(i % width) / 64] * (i / width == 3 ? 0 : i / width == 4 ? 1e4 : 1) }
        let split = try Ops.SplitRows(ctx, rows: rows + 2, inDim: width), xb = try ctx.floatBuffer(x), at = split.from(2)
        memset(split.halves.buffer.contents(), 0x55, split.halves.buffer.length)
        var c: (values: BufferSlice, scales: BufferSlice)!
        try ctx.run { enc in
            try o.encodeSplit(enc, x: BufferSlice(xb), into: at, rows: rows, width: width)
            c = try o.int8Rows(enc, at, rows: rows, width: width)
        }
        // Each the nearest there is, the largest of 64 as it is (but for the halves' own rounding).
        let got = Self.decoded(c, count: x.count)
        for g in stride(from: 0, to: x.count, by: 64) {
            let m = Double(x[g..<(g + 64)].map(abs).max()!)
            for i in g..<(g + 64) {
                let v = Double(x[i]), off = abs(got[i] - v)
                #expect(off <= m * (0.5 / 127 + 1e-3) && (abs(v) < m || off <= 1e-3 * m), "\(i): \(got[i]), not \(v)")
            }
        }
        let codes = (c.values.buffer.contents() + c.values.offset).assumingMemoryBound(to: Int8.self)
        #expect((0..<2 * width).allSatisfy { codes[$0 - 2 * width] == 0x55 }, "wrote rows before its own")
    }

    static let shapes: [Shape] = [
        .init(out: 512, inDim: 64, rows: 64, group: 32),
        .init(out: 640, inDim: 2048, rows: 100, group: 32),
        .init(out: 516, inDim: 192, rows: 65, group: 32),                                 // last tiles move back, both ways
        .init(out: 700, inDim: 256, rows: 70, group: 32, rowView: 17..<641),
        .init(out: 512, inDim: 256, rows: 97, group: 32, columns: 64..<192),              // stride > inDim
    ]
    static func weights(_ ctx: MetalContext, _ s: Shape) throws -> GPUTensor {
        var w = try Int4LinearTests.weights(ctx, out: s.out, inDim: s.inDim, group: 32, seed: 3).int4
        if let r = s.rowView { w = w.rows(r) }
        if let c = s.columns { w = w.columns(c) }
        return w
    }

    @Test(arguments: shapes) func linears(_ s: Shape) throws {
        let ctx = try Self.context(), o = TensorLinearTests.ops(ctx, .tensor), w = try Self.weights(ctx, s), h = w.shape[1], v = w.shape[0]
        var x = BatchedExpertTests.input(s.rows, h, seed: 4)
        for i in 0..<h { x[3 * h + i] = 0; x[5 * h + i] *= 1e5; x[6 * h + i] *= 1e-6 }
        let all = try TensorLinearTests.run(o, w, x, rows: s.rows, gap: 8)
        #expect(o.pipelineNames == ["linear_split_rows", "int8_rows", "linear_int8_int4"])
        let e = Self.error(all, Self.product(try Self.coded(o, x, width: h), Self.values(w), inner: h), width: v)
        #expect(e < 3e-6, "\(e)")
        // A row's bits do not depend on the others, nor on how many of a long sequence's rows are asked for.
        let class64 = o.view(linears: o.linearClass(rows: s.rows))
        for (first, n) in [(0, 1), (s.rows / 3, 33), (s.rows - 5, 5), (0, 64)] {
            let part = try TensorLinearTests.run(class64, w, Array(x[(first * h)..<((first + n) * h)]), rows: n)
            #expect(part == Array(all[(first * v)..<((first + n) * v)]), "\(n) rows from \(first)")
        }
        #expect(o.pipelineNames.contains("linear_int8_short_int4"))
    }

    /// Several linears share a set's codes; rows written again get codes again.
    @Test func codesAreMadeOnce() throws {
        let ctx = try Self.context(), o = TensorLinearTests.ops(ctx, .tensor), s = Self.shapes[0], w = try Self.weights(ctx, s), h = 64, v = 512
        let x = [4, 5].map { BatchedExpertTests.input(64, h, seed: $0) }, xb = try x.map { try ctx.floatBuffer($0) }
        let y = try (0..<3).map { _ in try ctx.floatBuffer(count: 64 * v) }, rows = try Ops.SplitRows(ctx, rows: 64, inDim: h)
        try ctx.run { enc in
            try o.encodeSplit(enc, x: BufferSlice(xb[0]), into: rows, rows: 64, width: h)
            for i in 0..<3 {
                if i == 2 { try o.encodeSplit(enc, x: BufferSlice(xb[1]), into: rows, rows: 64, width: h) }
                try o.linear(enc, x: BufferSlice(xb[i / 2]), weight: w, out: BufferSlice(y[i]), rows: 64, split: rows)
            }
        }
        let alone = try x.map { try TensorLinearTests.run(o, w, $0, rows: 64) }
        #expect(y.map { $0.floats(count: 64 * v) } == [alone[0], alone[0], alone[1]])
    }

    struct Gate: Sendable, CustomTestStringConvertible {
        var heads = 4, headDim = 128, silu: Bool? = nil, norm = DType.bf16, kernel = ""      // silu nil: attention's gate
        var testDescription: String { "\(kernel) \(heads) x \(headDim) \(silu == true ? "silu" : "sigmoid")" }
    }
    static let gates = [Gate(headDim: 256, kernel: "qsa_gate_codes_n1"), Gate(heads: 9, headDim: 256, kernel: "qsa_gate_codes_n2"), Gate(heads: 35, kernel: "qsa_gate_codes_n4"),
                        Gate(heads: 5, silu: false, kernel: "deltanet_gate_codes_n1_bf16"), Gate(heads: 20, silu: true, kernel: "deltanet_gate_codes_n2_bf16"),
                        Gate(heads: 36, silu: false, kernel: "deltanet_gate_codes_n4_bf16"), Gate(silu: true, norm: .f32, kernel: "deltanet_gate_codes_n1_f32"),
                        Gate(heads: 32, silu: false, norm: .f32, kernel: "deltanet_gate_codes_n2_f32"), Gate(heads: 33, silu: true, norm: .f32, kernel: "deltanet_gate_codes_n4_f32")]
    /// The gates before an output projection write its rows as codes at once: the product is that of
    /// the gated values, each 64 rounded to their own scale.
    @Test(arguments: gates) func gatesWriteCodes(_ g: Gate) throws {
        let ctx = try Self.context(), o = TensorLinearTests.ops(ctx, .tensor), rows = 65, hd = g.headDim, width = g.heads * hd
        let out = try Int4LinearTests.weights(ctx, out: 512, inDim: width, group: 32, seed: 7).int4, y = try ctx.floatBuffer(count: rows * 512)
        var x = BatchedExpertTests.input(rows, width, seed: 5)
        for i in 0..<width { x[2 * width + i] *= 1e5; x[7 * width + i] *= 1e-6; x[4 * width + i] = i < 128 ? 0 : x[4 * width + i] }
        let z = BatchedExpertTests.input(rows, width, seed: 6).map { 2 * $0 }, norm = (0..<hd).map { Float($0 % 33 - 16) / 8 }, eps: Float = 1e-6
        let want: [Double]
        if let silu = g.silu {
            var d = GatedDeltaNetSpec(numKeyHeads: 1, numValueHeads: g.heads, keyHeadDim: 64, valueHeadDim: hd, convKernel: 4)
            d.outputGate = silu ? .silu : .sigmoid
            let any = FusedKernelTests.weight(ctx, norm, dtype: g.norm, shape: [hd])
            let w = DeltaNetWeights(spec: d, qkv: any, z: any, b: any, a: any, conv: any, aLog: any, dtBias: any, norm: any, out: out)
            let s = try DeltaNetScratch(context: ctx, spec: d, maxTokens: rows)
            for (b, v) in [(s.core, x), (s.z, z)] { v.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) } }
            try ctx.run { let ran = try o.tensorGate($0, w: w, eps: eps, scratch: s, out: BufferSlice(y), rows: rows); #expect(ran) }
            want = stride(from: 0, to: x.count, by: hd).flatMap { at -> [Double] in
                let v = x[at..<(at + hd)].map(Double.init), rms = (v.map { $0 * $0 }.reduce(0, +) / Double(hd) + Double(eps)).squareRoot()
                return (0..<hd).map { let b = Double(z[at + $0]), s = 1 / (1 + exp(-b)); return v[$0] / rms * Double(norm[$0]) * (silu ? b * s : s) }
            }
        } else {
            let a = AttentionSpec(numHeads: g.heads, numKVHeads: 1, headDim: hd, softmaxScale: 1, outputGate: true, qkNorm: false, rope: nil)
            let w = AttentionWeights(spec: a, q: out, k: out, v: out, o: out, qNorm: nil, kNorm: nil)
            let xb = try ctx.floatBuffer(x), zb = try ctx.floatBuffer(z)
            try ctx.run {
                let ran = try o.gateAndProject($0, w: w, x: BufferSlice(xb), gate: BufferSlice(zb), gateStride: hd, out: BufferSlice(y), rows: rows)
                #expect(ran)
            }
            want = zip(x, z).map { Double($0) / (1 + exp(-Double($1))) }
        }
        #expect(o.pipelineNames == [g.kernel, "linear_int8_int4"])
        // The codes themselves, from the shared scratch, which only the GPU can read.
        let to = o.rowsTarget(try o.splitRows(rows: rows, inDim: width), for: out, rows: rows)
        let codes = try ctx.floatBuffer(count: rows * width / 4), scales = try ctx.floatBuffer(count: rows * width / 64)
        try ctx.run {
            try o.copy($0, to.values, to: BufferSlice(codes), count: rows * width / 4)
            try o.copy($0, to.scales, to: BufferSlice(scales), count: rows * width / 64)
        }
        let got = Self.decoded((BufferSlice(codes), BufferSlice(scales)), count: want.count)
        for at in stride(from: 0, to: want.count, by: 64) {
            let m = want[at..<(at + 64)].map(abs).max()!
            let off = (at..<(at + 64)).map { abs(got[$0] - want[$0]) }.max()!, top = got[at..<(at + 64)].map(abs).max()!
            #expect(off <= m * (0.5 / 127 + 1e-5) && abs(top - m) <= 1e-5 * m, "values \(at) on: off by \(off) of \(m)")
        }
        let e = Self.error(y.floats(count: rows * 512), Self.product(got, Self.values(out), inner: width), width: 512)
        #expect(e < 3e-6, "\(e)")
    }

    /// Only long enough chunks, of int4 weights with many outputs, with one product per activation.
    @Test func selection() throws {
        let on = try Self.context(), w = try Self.weights(on, Self.shapes[1])
        func uses(_ c: MetalContext, _ w: GPUTensor, rows: Int) -> Bool { TensorLinearTests.ops(c, .tensor).usesInt8(w, rows: rows) }
        #expect(uses(on, w, rows: 64) && !uses(on, w, rows: 63))
        #expect(try !uses(Self.context(bits: 16), w, rows: 64) && !uses(Self.context(halves: 2), w, rows: 64))
        #expect(!uses(on, w.rows(0..<508), rows: 64) && !uses(on, w.columns(0..<96), rows: 64) && uses(on, w.columns(0..<128), rows: 64))
        #expect(try !uses(on, MatmulLinearTests.weights(on, out: 512, inDim: 64, dtype: .bf16, seed: 1), rows: 64))
        let o = TensorLinearTests.ops(on, .tensor)
        #expect(!o.decodeView().usesInt8(w, rows: 64))
        // The settings that turn it off run what ran before.
        let x = BatchedExpertTests.input(100, 2048, seed: 2), plain = TensorLinearTests.ops(try Self.context(bits: 16), .tensor)
        _ = try TensorLinearTests.run(plain, try Self.weights(plain.context, Self.shapes[1]), x, rows: 100)
        #expect(!plain.pipelineNames.contains { $0.contains("int8") })
    }

    // MARK: experts

    struct Layer: Sendable, CustomTestStringConvertible {
        var hidden = 256, inter = 128, gated = true, shared = true, sigmoid = true, latent: Int? = nil, tokens = 130
        var testDescription: String { "\(hidden)x\(inter)\(gated ? "" : " ungated")\(shared ? " shared" : "")\(sigmoid ? " gate" : "")\(latent.map { " latent \($0)" } ?? "") \(tokens) tokens" }
    }
    static let layers: [Layer] = [
        .init(), .init(hidden: 192, inter: 96, shared: false, sigmoid: false, tokens: 200), .init(gated: false, sigmoid: false),
        .init(hidden: 320, inter: 160, gated: false, shared: false, sigmoid: false, tokens: 64),
        .init(shared: false, sigmoid: false, latent: 64), .init(inter: 320),      // 320: three threadgroups, the last with two pieces of four
    ]
    static let count = 4
    static func layer(_ l: Layer) -> (entries: [LaneExpertTests.Entry], spec: MoESpec) {
        let mlp = LaneExpertTests.mlp, name = l.sigmoid ? "shared_expert" : "shared_experts"
        var rng = SplitMix(seed: 9), entries = [LaneExpertTests.bf16("\(mlp).gate", count, l.hidden, &rng)]
        if l.sigmoid { entries.append(LaneExpertTests.bf16("\(mlp).shared_expert_gate", 1, l.hidden, &rng)) }
        if let n = l.latent {
            entries += [LaneExpertTests.bf16("\(mlp).fc1_latent_proj", n, l.hidden, &rng), LaneExpertTests.bf16("\(mlp).fc2_latent_proj", l.hidden, n, &rng)]
        }
        let width = l.latent ?? l.hidden
        for p in (0..<count).map({ "experts.\($0)" }) + (l.shared ? [name] : []) {
            for m in l.gated ? ["gate_proj", "up_proj"] : ["up_proj"] { entries += LaneExpertTests.int4("\(mlp).\(p).\(m)", l.inter, width, &rng) }
            entries += LaneExpertTests.int4("\(mlp).\(p).down_proj", width, l.inter, &rng)
        }
        return (entries, MoESpec(numRoutedExperts: count, numSharedExperts: l.shared ? 1 : 0, topK: 2, expertIntermediateSize: l.inter,
                                 router: LaneExpertTests.router, sharedExpertGate: l.sigmoid,
                                 expertActivation: l.gated ? .silu : .relu2Ungated, latentSize: l.latent))
    }
    static func load(_ entries: [LaneExpertTests.Entry], _ spec: MoESpec, hidden: Int, _ ctx: MetalContext) throws -> MoEWeights {
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        try writeSafetensors(dir.appendingPathComponent("model.safetensors"), entries)
        return try MoEWeights(weights: ModelWeights(store: try WeightStore(directory: dir), device: ctx.device), layer: 0, spec: spec, hidden: hidden,
                              quantization: .int4Grouped(groupSize: 32, ignore: []))
    }
    /// An entry's int4 rows (packed values, then scales) as numbers.
    static func numbers(_ entries: [LaneExpertTests.Entry], _ name: String) -> [Double]? {
        guard let w = entries.first(where: { $0.0 == "\(LaneExpertTests.mlp).\(name).weight_packed" }),
              let s = entries.first(where: { $0.0 == "\(LaneExpertTests.mlp).\(name).weight_scale" }) else { return nil }
        let scales = s.3.withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }.map { Double(Float(bitPattern: UInt32($0) << 16)) }
        return (0..<w.3.count * 2).map { Double(Int(w.3[$0 / 2] >> (4 * UInt8($0 % 2)) & 15) - 8) * scales[$0 / 32] }
    }

    /// Each token's experts by the loop above: codes of x (a scale per 64) times gate (as halves) and up,
    /// codes of h (per 32) times down; each output within half a step of its code (per 32), and the codes summed by the router's weights.
    @Test(arguments: layers) func experts(_ l: Layer) throws {
        let ctx = try Self.context(), ops = TensorLinearTests.ops(ctx, .tensor), (entries, spec) = Self.layer(l), w = try Self.load(entries, spec, hidden: l.hidden, ctx)
        let moe = try MoEFFN(spec: spec, hidden: l.hidden), t = l.tokens, width = l.latent ?? l.hidden
        #expect(w.laneShared == l.shared)
        moe.expertKernels = .tensor
        moe.batchMinTokens = 1
        let s = try MoEScratch(context: ctx, spec: spec, hidden: l.hidden, maxTokens: t), out = try ctx.floatBuffer(count: t * l.hidden)
        let y8 = try s.lanes.codes(ctx)
        for b in [s.h, s.y, y8.codes, y8.scales] { memset(b.contents(), 0xff, b.length) }
        let x = BatchedExpertTests.input(t, l.hidden, seed: 10), xb = try ctx.floatBuffer(x)
        try ctx.run { enc in try moe.encode(enc, ops: ops, weights: w, x: BufferSlice(xb), out: BufferSlice(out), tokens: t, scratch: s) }
        #expect(ops.pipelineNames.isSuperset(of: [l.gated ? "moe_gate_up_codes_int4" : "moe_up_codes_int4", "moe_down_codes_int4", "moe_combine_codes", "int8_rows"]))
        let got = l.latent == nil ? out.floats(count: t * l.hidden) : s.latentSum!.floats(count: t * width)
        let input = try Self.coded(ops, l.latent == nil ? x : s.latentX!.floats(count: t * width), width: width)
        let indices = s.indices.contents().assumingMemoryBound(to: Int32.self), weights = s.weights.floats(count: 2 * t), gates = s.sharedGate.floats(count: t)
        // `tied`: rows with a gate so near the middle of two halves that float32 may round it the other way (4e-4 of all gates).
        func output(_ name: String, _ rows: [Int]) -> (values: [Double], tied: [Bool]) {
            let xs = rows.flatMap { input[($0 * width)..<(($0 + 1) * width)] }
            let up = Self.product(xs, Self.numbers(entries, "\(name).up_proj")!, inner: width)
            let exact = Self.numbers(entries, "\(name).gate_proj").map { Self.product(xs, $0, inner: width) }, gate = exact.map { $0.map { Double(Float16($0)) } }
            let tied = rows.indices.map { n in exact.map { $0[(n * l.inter)..<((n + 1) * l.inter)].contains { abs(abs($0 - Double(Float16($0))) / Double(Float16($0).ulp) - 0.5) < 2e-4 } } ?? false }
            let h = up.indices.map { i in gate.map { $0[i] / (1 + exp(-$0[i])) * up[i] } ?? max(up[i], 0) * up[i] }
            return (Self.product(Self.rounded(h, group: 32), Self.numbers(entries, "\(name).down_proj")!, inner: l.inter), tied)
        }
        let each = l.shared ? 3 : 2, slotRow = s.slotRow.contents().assumingMemoryBound(to: Int32.self)
        let codes = y8.codes.contents().assumingMemoryBound(to: Int8.self), scales = y8.scales.contents().assumingMemoryBound(to: UInt16.self)
        var want = [Double](repeating: 0, count: t * width), off = 0.0, steps = 0.0, checked = 0
        /// `exact`: the outputs of the tokens' slot k; what is stored for them, times `weight`, joins the sum.
        func add(_ exact: (values: [Double], tied: [Bool]), slots: [(token: Int, k: Int)], weight: (Int) -> Double) {
            for (n, slot) in slots.enumerated() {
                let row = Int(slotRow[slot.token * each + slot.k])
                checked += exact.tied[n] ? 0 : 1
                for g in stride(from: 0, to: width, by: 32) {
                    let scale = Double(Float(bitPattern: UInt32(scales[g / 32 * t * each + row]) << 16)), v = exact.values[(n * width + g)..<(n * width + g + 32)]
                    let largest = v.map(abs).max()!
                    if !exact.tied[n] { steps = max(steps, scale * 127 / largest) }
                    for i in 0..<32 {
                        let stored = Double(codes[row * width + g + i]) * scale
                        if !exact.tied[n] { off = max(off, abs(stored - v[v.startIndex + i]) / (0.5 * scale + 1e-5 * largest)) }
                        want[slot.token * width + g + i] += weight(n) * stored
                    }
                }
            }
        }
        for e in 0..<Self.count {
            let slots = (0..<2 * t).filter { indices[$0] == e }
            add(output("experts.\(e)", slots.map { $0 / 2 }), slots: slots.map { ($0 / 2, $0 % 2) }) { Double(weights[slots[$0]]) }
        }
        if l.shared {
            add(output(l.sigmoid ? "shared_expert" : "shared_experts", Array(0..<t)), slots: (0..<t).map { ($0, 2) }) {
                l.sigmoid ? 1 / (1 + exp(-Double(gates[$0]))) : 1
            }
        }
        #expect(off <= 1 && steps < 1.02 && checked * 10 > t * each * 8, "\(off) of half a step, steps \(steps), \(checked) rows checked")
        let e = Self.error(got, want, width: width)
        #expect(e < 1e-6, "\(e)")
    }

    /// A token's bits do not depend on the others, nor on how many of its chunk's rows run.
    @Test(arguments: layers) func expertRowsAreTheirOwn(_ l: Layer) throws {
        let ctx = try Self.context(), ops = TensorLinearTests.ops(ctx, .tensor), (entries, spec) = Self.layer(l), w = try Self.load(entries, spec, hidden: l.hidden, ctx)
        let moe = try MoEFFN(spec: spec, hidden: l.hidden), h = l.hidden, x = BatchedExpertTests.input(l.tokens, h, seed: 10)
        let all = try BatchedExpertTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: l.tokens, kernels: .tensor, batchMin: 1)
        let same = ops.view(linears: ops.linearClass(rows: l.tokens))
        for (first, n) in [(0, 1), (l.tokens / 4, 37)] {
            let part = try BatchedExpertTests.run(moe, w, ctx: ctx, ops: same, x: Array(x[(first * h)..<((first + n) * h)]), tokens: n, kernels: .tensor, batchMin: 1)
            #expect(part == Array(all[(first * h)..<((first + n) * h)]), "\(n) tokens from \(first)")
        }
        // Few tokens on their own keep the kernels of short chunks.
        let short = TensorLinearTests.ops(ctx, .tensor)
        _ = try BatchedExpertTests.run(moe, w, ctx: ctx, ops: short, x: Array(x[..<(63 * h)]), tokens: 63, kernels: .tensor, batchMin: 1)
        #expect(!short.pipelineNames.contains { $0.contains("codes") })
    }
}
