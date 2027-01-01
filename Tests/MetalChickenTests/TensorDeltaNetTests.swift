import Foundation
import Metal
import Testing
@testable import MetalChicken

/// DeltaNet layers of prompt chunks on the neural accelerators
/// (recurrent/deltanet_tensor_prep, deltanet_tensor, deltanet_gate_tensor) against the other kernels.
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU")) struct TensorDeltaNetTests {
    typealias Fast = FastDeltaNetTests
    static let shapes: [Fast.Shape] = [
        .init(kHeads: 16, vHeads: 32, kDim: 128, vDim: 128),   // Qwen4
        .init(kHeads: 2, vHeads: 12, kDim: 64, vDim: 32),      // more value heads per key head than simdgroups
        .init(kHeads: 3, vHeads: 3, kDim: 128, vDim: 16),
    ]

    /// The recurrence on FastDeltaNetTests' inputs. With one half per operand
    /// it is close to the recurrence of the rounded keys and queries.
    @Test(arguments: shapes.indices, [Float(0.3), 30])
    func recurrenceMatches(_ i: Int, decayScale: Float) throws {
        let sh = Self.shapes[i], n = 300
        for halves in [2, 1] {
            let want = try Fast.run(sh, tokens: n, chunks: [n], fast: i == 0, decayScale: decayScale, roundKeys: halves == 1)
            for chunks in [[n], [1, 130, 1, 64, 104], [17, 33, 250]] {
                let got = try Fast.run(sh, tokens: n, chunks: chunks, fast: true, chunked: true, decayScale: decayScale,
                                       tensorHalves: halves, roundKeys: halves == 1)
                let c = Comparison(got, want, atol: halves == 2 ? 2e-6 : 1.5e-3, rtol: 2e-5)
                #expect(c.passed, "shape \(i) decay \(decayScale) halves \(halves) chunks \(chunks.prefix(3)): \(c)")
            }
        }
    }

    /// Powers of two pass through exactly, and tiny betas (1e-6) keep their
    /// digits: every operand is scaled into half's range.
    @Test func magnitudes() throws {
        let sh = Self.shapes[1], n = 40
        func run(scale: Float = 1, shift: Float = 0, tensor: Bool = true) throws -> [Float] {
            try Fast.run(sh, tokens: n, chunks: [n], fast: true, chunked: true, tensorHalves: tensor ? 2 : nil,
                         scale: scale, betaShift: shift)
        }
        let one = try run()
        for s in [Float(0x1p30), 0x1p-30] { #expect(try run(scale: s) == one.map { $0 * s }, "\(s)") }
        let small = try run(shift: 14), want = try run(shift: 14, tensor: false)
        let largest = want.map(abs).max()!
        #expect(largest > 1e-8 && largest < 1e-3)
        let c = Comparison(small, want, atol: 2e-6 * largest, rtol: 2e-5)
        #expect(c.passed, "\(c)")
    }

    // MARK: - Whole layers

    struct Layer: CustomTestStringConvertible {
        var dtype = DType.bf16, normDType = DType.bf16, int4 = false
        var hidden = 256, kHeads = 2, vHeads = 4, kDim = 128, vDim = 128, taps = 4
        var gate = GatedDeltaNetSpec.Gate.sigmoid
        var testDescription: String { "\(dtype.rawValue)/\(normDType.rawValue)\(int4 ? " int4" : "") k \(kHeads)x\(kDim) v \(vHeads)x\(vDim) taps \(taps) \(gate)" }
        var spec: GatedDeltaNetSpec {
            var d = GatedDeltaNetSpec(numKeyHeads: kHeads, numValueHeads: vHeads, keyHeadDim: kDim, valueHeadDim: vDim, convKernel: taps)
            d.outputGate = gate
            return d
        }
    }
    static let layers = [Layer(), Layer(int4: true, gate: .silu), Layer(normDType: .f32, vHeads: 20, gate: .silu),
                         Layer(dtype: .f32, normDType: .f32),          // F32 projections: not the gate
                         Layer(kHeads: 3, vHeads: 36, kDim: 64),       // the gate's four heads per simdgroup
                         Layer(vDim: 64), Layer(taps: 3),              // only the recurrence, only the gate and recurrence
                         Layer(vDim: 48), Layer(vDim: 192)]            // values in parts of passes, and in several

    static func weights(_ ctx: MetalContext, _ l: Layer) throws -> DeltaNetWeights {
        var rng = SplitMix(seed: 3), seed: UInt64 = 10
        let d = l.spec, h = l.hidden
        func wt(_ shape: [Int], _ s: Float, _ dtype: DType? = nil) -> GPUTensor {
            FusedKernelTests.weight(ctx, (0..<shape.reduce(1, *)).map { _ in Float(rng.normal()) * s }, dtype: dtype ?? l.dtype, shape: shape)
        }
        func linear(_ out: Int, _ inDim: Int) throws -> GPUTensor {
            seed += 1
            return l.int4 ? try Int4LinearTests.weights(ctx, out: out, inDim: inDim, group: 32, seed: seed).int4
                : wt([out, inDim], 1 / Float(inDim).squareRoot())
        }
        return DeltaNetWeights(spec: d, qkv: try linear(d.convDim, h), z: try linear(d.valueDim, h),
                               b: wt([l.vHeads, h], 0.06), a: wt([l.vHeads, h], 0.06), conv: wt([d.convDim, 1, l.taps], 0.5),
                               aLog: wt([l.vHeads], 0.5), dtBias: wt([l.vHeads], 0.5), norm: wt([l.vDim], 0.5, l.normDType),
                               out: try linear(h, d.valueDim))
    }

    struct Result { var out: [Float], conv: [[Float]], state: [[Float]], names: Set<String> }

    /// Sequences of `tokens` side by side, each with inputs and states of its own number (`ids`).
    static func run(_ ctx: MetalContext, _ w: DeltaNetWeights, _ kernels: KernelFamily, tokens: [Int], ids: [Int]? = nil,
                    kept: Bool = false, scale: Float = 1) throws -> Result {
        let ops = TensorLinearTests.ops(ctx, .tensor), d = w.spec, h = w.z.shape[1], n = tokens.reduce(0, +)
        ops.deltaNetKernels = kernels
        ops.deltaNetChunkFrom = 16
        var x: [Float] = [], seqs: [Ops.DeltaNetSequence] = [], row = 0
        let recurrent = d.numValueHeads * d.keyHeadDim * d.valueHeadDim, history = (d.convKernel - 1) * d.convDim
        for (i, t) in tokens.enumerated() {
            var rng = SplitMix(seed: UInt64(50 + (ids?[i] ?? i)))
            func rand(_ n: Int, _ s: Float) -> [Float] { (0..<n).map { _ in Float(rng.normal()) * s } }
            let state = try DeltaNetState(context: ctx, spec: d, slots: 2)
            for (b, v) in [(state.recurrent[0], rand(recurrent, 0.3)), (state.conv[0], rand(history, 1))] {
                v.withUnsafeBytes { b.contents().copyMemory(from: $0.baseAddress!, byteCount: $0.count) }
            }
            x += rand(t * h, scale)
            seqs.append(.init(row: row, tokens: t, state: state, from: 0, to: 1, mid: nil))
            row += t
        }
        let scratch = try DeltaNetScratch(context: ctx, spec: d, maxTokens: n)
        // Kept inputs are float32: the layer then passes its rows so too.
        let keep = !kept ? nil : Ops.RecurrentInputs(x: try ctx.floatBuffer(count: n * d.convDim), a: try ctx.floatBuffer(count: n * d.numValueHeads),
                                                     b: try ctx.floatBuffer(count: n * d.numValueHeads))
        let xb = try ctx.floatBuffer(x), out = try ctx.floatBuffer([Float](repeating: -7, count: (n + 1) * h))
        try ctx.run { enc in
            try ops.deltaNet(enc, w: w, x: BufferSlice(xb), out: BufferSlice(out), tokens: n, sequences: seqs, eps: 1e-6, scratch: scratch, keep: keep)
        }
        #expect(out.floats(count: (n + 1) * h)[(n * h)...].allSatisfy { $0 == -7 }, "wrote past the rows")
        return Result(out: Array(out.floats(count: n * h)), conv: seqs.map { $0.state.conv[1].floats(count: history) },
                      state: seqs.map { $0.state.recurrent[1].floats(count: recurrent) }, names: Set(ops.pipelineNames))
    }

    /// The layer's outputs and next states are the separate kernels', for
    /// long and short sequences in one step.
    @Test(arguments: layers, [2, 1])
    func layerMatchesSeparateKernels(_ l: Layer, halves: Int) throws {
        let ctx = try MetalContext.accurate(tensorHalves: halves), w = try Self.weights(ctx, l), tokens = [40, 5, 129]
        let got = try Self.run(ctx, w, .tensor, tokens: tokens), want = try Self.run(ctx, w, .fast, tokens: tokens)
        func ran(_ r: Result, _ prefix: String) -> Bool { r.names.contains { $0.hasPrefix(prefix) } }
        #expect(ran(got, "deltanet_tensor_scan") && !ran(want, "deltanet_tensor"))
        #expect(got.names.contains { $0.hasPrefix("deltanet_tensor_scan") && $0.contains("_conv") } == (l.taps == 4))
        #expect(ran(got, "deltanet_gate_split") == (l.vDim == 128 && l.dtype == .bf16) && !ran(want, "deltanet_gate_split"))
        let out = Comparison(got.out, want.out, atol: halves == 2 ? 1e-5 : 5e-3, rtol: 2e-5)
        #expect(out.passed, "out: \(out)")
        #expect(want.out.contains { abs($0) > 0.1 })
        for i in tokens.indices {
            #expect(got.conv[i] == want.conv[i], "history \(i)")
            let state = Comparison(got.state[i], want.state[i], atol: halves == 2 ? 5e-6 : 2e-3, rtol: 2e-5)
            #expect(state.passed, "state \(i): \(state)")
        }
    }

    /// A sequence's bits do not depend on those beside it.
    @Test(arguments: layers[..<3])
    func sequencesKeepTheirBits(_ l: Layer) throws {
        let ctx = try MetalContext(), w = try Self.weights(ctx, l), h = l.hidden
        let all = try Self.run(ctx, w, .tensor, tokens: [40, 70, 33])
        let own = try Self.run(ctx, w, .tensor, tokens: [70], ids: [1])
        #expect(own.out == Array(all.out[40 * h..<110 * h]))
        #expect(own.state[0] == all.state[1] && own.conv[0] == all.conv[1])
    }

    // MARK: - Rows in 16 bits from launch to launch

    struct Narrow: CustomTestStringConvertible {
        var layer: Layer, codes = false
        var testDescription: String { "\(layer)\(codes ? ", weights in 8 bits" : "")" }
    }
    static let narrow = [Narrow(layer: Layer(int4: true, hidden: 512, gate: .silu)), Narrow(layer: Layer(int4: true, hidden: 512, vHeads: 20), codes: true),
                         Narrow(layer: Layer(normDType: .f32, int4: true, hidden: 576, kHeads: 3, vHeads: 9, kDim: 64, gate: .silu), codes: true)]
    static func narrowWeights(_ ctx: MetalContext, _ n: Narrow) throws -> DeltaNetWeights {
        let w = try weights(ctx, n.layer)
        if n.codes { for m in [w.qkv, w.z, w.out] { _ = try LinearCodesTests.narrow(ctx, m) } }
        return w
    }

    /// Close to the same kernels on float32 rows, for sequences of whole and partial blocks side by side.
    @Test(arguments: narrow) func narrowRowsMatch(_ n: Narrow) throws {
        let ctx = try LinearCodesTests.context(), w = try Self.narrowWeights(ctx, n), tokens = [70, 129, 64, 79]
        let got = try Self.run(ctx, w, .tensor, tokens: tokens), want = try Self.run(ctx, w, .tensor, tokens: tokens, kept: true)
        let k = n.layer.kDim, products = n.codes ? "linear_codes" : "linear_int8_int4"
        #expect(got.names.isSuperset(of: ["\(products)_half", products, "conv_state_update_half", "deltanet_tensor_prep_k\(k)_conv_bf16_half",
                                          "deltanet_tensor_scan_k\(k)_conv_half", "deltanet_gate_blocks_\(n.layer.normDType == .f32 ? "f32" : "bf16")"]))
        #expect(!want.names.contains { $0.contains("half") || $0.contains("blocks") } && want.names.contains(products))
        // Rounded to 11 bits, a value moves by 5e-4 of itself at most. About 2% of the output projection's codes, steps
        // of 0.024 of a typical value, then become the next: 0.0034.
        func error(_ a: [Float], _ b: [Float]) -> Double {
            (zip(a, b).reduce(0.0) { $0 + pow(Double($1.0 - $1.1), 2) } / b.reduce(0.0) { $0 + Double($1 * $1) }).squareRoot()
        }
        var row = 0
        for (i, t) in tokens.enumerated() {
            #expect(got.conv[i] == want.conv[i].map { Float(Float16($0)) }, "history \(i)")
            let h = n.layer.hidden, rows = (row * h)..<((row + t) * h)
            let e = (error(got.state[i], want.state[i]), error(Array(got.out[rows]), Array(want.out[rows])))
            #expect(e.0 < 6e-4 && e.1 < 5e-3, "sequence \(i): state \(e.0), out \(e.1)")
            row += t
        }
    }

    /// Whatever runs beside a sequence.
    @Test(arguments: narrow) func narrowSequencesKeepTheirBits(_ n: Narrow) throws {
        let ctx = try LinearCodesTests.context(), w = try Self.narrowWeights(ctx, n), h = n.layer.hidden, tokens = [67, 150, 64]
        let all = try Self.run(ctx, w, .tensor, tokens: tokens)
        var row = 0
        for (i, t) in tokens.enumerated() {
            let own = try Self.run(ctx, w, .tensor, tokens: [t], ids: [i])
            #expect(own.out == Array(all.out[row * h..<(row + t) * h]), "\(i)")
            #expect(own.state[0] == all.state[i] && own.conv[0] == all.conv[i], "\(i)")
            row += t
        }
    }

    /// Projections past half's range stay finite.
    @Test func narrowRowsAreBounded() throws {
        let ctx = try LinearCodesTests.context(), w = try Self.narrowWeights(ctx, Self.narrow[0])
        let r = try Self.run(ctx, w, .tensor, tokens: [90], scale: 3e5)
        #expect(r.names.contains("deltanet_tensor_scan_k128_conv_half"))
        #expect(r.conv[0].contains { abs($0) == 65504 } && r.out.allSatisfy(\.isFinite) && r.state[0].allSatisfy(\.isFinite))
    }

    /// What lies past a chunk's rows, which end inside a block, is neither used nor overwritten.
    @Test(arguments: ["convolved", "float rows", "half rows"]) func rowsPastTheChunk(_ kind: String) throws {
        let ctx = try LinearCodesTests.context(), l = Layer(), d = l.spec, w = try Self.weights(ctx, l), t = 67, room = 80, narrow = kind == "half rows"
        let ops = TensorLinearTests.ops(ctx, .tensor), dp = ops.deltaParams(d, tokens: t), states = d.numValueHeads * d.keyHeadDim * d.valueHeadDim
        func run(past: Float) throws -> (core: [Float], state: [Float], rest: [Float]) {
            var rng = SplitMix(seed: 21)
            func rows(_ width: Int, _ scale: Float, shift: Float = 0) throws -> BufferSlice {
                var v = (0..<t * width).map { _ in Float(rng.normal()) * scale + shift }
                v += [Float](repeating: past, count: (room - t) * width)
                guard narrow && width == d.convDim else { return BufferSlice(try ctx.floatBuffer(v)) }
                let h = v.map { Float16($0) }
                return BufferSlice(ctx.device.makeBuffer(bytes: h, length: h.count * 2, options: .storageModeShared)!)
            }
            let input: Ops.DeltaNetInput = kind == "convolved"
                ? .convolved(q: try rows(d.keyDim, 0.1), k: try rows(d.keyDim, 0.1), v: try rows(d.convDim, 1))     // v: in rows of q | k | v
                : .projected(qkv: try rows(d.convDim, 1), history: BufferSlice(try ctx.floatBuffer([Float](repeating: 0.5, count: 3 * d.convDim))), conv: w.conv, narrow: narrow)
            let beta = try rows(d.numValueHeads, 0.05, shift: 0.5), decay = try rows(d.numValueHeads, 0.01, shift: 0.9)
            let from = try ctx.floatBuffer([Float](repeating: 0.1, count: states)), to = try ctx.floatBuffer(count: states)
            let core = try ctx.floatBuffer([Float](repeating: -7, count: (room + 16) * d.valueDim))
            let scratch = try ctx.floatBuffer([Float](repeating: past, count: Ops.deltaNetTensorBytes(dp, halves: 1).total / 4))
            try ctx.run {
                try ops.deltaNetTensor($0, input, beta: beta, decay: decay, stateIn: from, stateOut: to, core: BufferSlice(core), params: dp, scratch: scratch)
            }
            // Halves come by whole blocks of 16 tokens.
            let used = narrow ? room * d.valueDim / 2 : t * d.valueDim, all = core.floats(count: (room + 16) * d.valueDim)
            return (Array(all[..<used]), to.floats(count: states), Array(all[used...]))
        }
        let want = try run(past: 0), got = try run(past: .nan)
        #expect(got.state == want.state && got.state.allSatisfy(\.isFinite) && got.state.contains { $0 != 0.1 })
        #expect(got.rest.allSatisfy { $0 == -7 } && want.rest.allSatisfy { $0 == -7 }, "wrote past the rows")
        if narrow {
            func halves(_ v: [Float]) -> [Float16] { v.flatMap { [Float16(bitPattern: UInt16($0.bitPattern & 0xFFFF)), Float16(bitPattern: UInt16($0.bitPattern >> 16))] } }
            let (a, b) = (halves(got.core), halves(want.core)), blocks = 4 * 16 * d.valueDim
            #expect(a[..<blocks].elementsEqual(b[..<blocks]) && a[..<blocks].allSatisfy(\.isFinite))
            #expect((blocks..<a.count).allSatisfy { $0 % 16 >= t % 16 || a[$0] == b[$0] && a[$0].isFinite })
        } else {
            #expect(got.core == want.core && got.core.allSatisfy(\.isFinite))
        }
    }

    /// A step with a sequence too short for 8 bits keeps float32 rows.
    @Test func shortSequencesKeepFloatRows() throws {
        let ctx = try LinearCodesTests.context(), w = try Self.narrowWeights(ctx, Self.narrow[0])
        #expect(!(try Self.run(ctx, w, .tensor, tokens: [70, 40]).names.contains { $0.contains("half") }))
    }

    /// Only where all three products run in 8 bits, by a sequence's rows.
    @Test func whenRowsAreNarrow() throws {
        let ctx = try LinearCodesTests.context(), ops = TensorLinearTests.ops(ctx, .tensor)
        ops.deltaNetKernels = .tensor
        func narrow(_ l: Layer, rows: Int = 64) throws -> Bool { ops.usesNarrowDeltaNet(try Self.weights(ctx, l), rows: rows) }
        let l = Self.narrow[0].layer
        #expect(try narrow(l) && narrow(l, rows: 200) && !narrow(l, rows: 63))
        #expect(try !narrow(Layer(hidden: 512)) && !narrow(Layer(int4: true, hidden: 256)) && !narrow(Layer(int4: true, hidden: 512, vHeads: 2)))
        #expect(try !narrow(Layer(int4: true, hidden: 512, vHeads: 8, vDim: 64)) && !narrow(Layer(int4: true, hidden: 512, taps: 3)))
        ops.deltaNetKernels = .fast
        #expect(try !narrow(l))
        for halves in [1, 2] {
            let full = try MetalContext.accurate(tensorHalves: halves), o = TensorLinearTests.ops(full, .tensor)
            o.deltaNetKernels = .tensor
            #expect(o.usesNarrowDeltaNet(try Self.weights(full, l), rows: 64) == full.tuning.numerics.int8Activations)
        }
    }

    @Test func shapesItLeavesToTheOthers() throws {
        let ops = Ops(context: try MetalContext())
        ops.deltaNetKernels = .tensor
        func takes(_ kDim: UInt32, _ vDim: UInt32, _ vHeads: UInt32 = 4) -> Bool {
            ops.usesTensorDeltaNet(.init(tokens: 64, kHeads: 2, vHeads: vHeads, kDim: kDim, vDim: vDim, convDim: 4 * kDim + vHeads * vDim))
        }
        #expect(takes(128, 128) && takes(64, 16))
        #expect(!takes(96, 128) && !takes(256, 128) && !takes(128, 24) && !takes(128, 128, 5))
        ops.deltaNetKernels = .fast
        #expect(!takes(128, 128))
    }
}
