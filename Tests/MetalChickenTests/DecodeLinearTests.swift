import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Linears and hyper-connection reads of decode-sized steps on the neural
/// accelerators (core/linear_decode.metal, hyper/hyper_decode.metal).
@Suite(.enabled(if: hasNeuralAccelerators, "needs an apple10 GPU"))
struct DecodeLinearTests {
    typealias Shape = TensorLinearTests.Shape
    static let shapes: [Shape] = [
        .init(out: 64, inDim: 32, rows: 16),                        // fewer steps of k than runs
        .init(out: 64, inDim: 544, rows: 9),                        // runs of one and of two steps
        .init(out: 300, inDim: 224, rows: 23),                      // the last tile moves back
        .init(out: 97, inDim: 1024, rows: 5),
        .init(out: 290, inDim: 256, rows: 8, rowView: 17..<280),
        .init(out: 140, inDim: 256, rows: 7, columns: 6..<198),     // stride > inDim
        .init(out: 256, inDim: 8192, rows: 3),
        .init(out: 64, inDim: 32, rows: 16, group: 32),
        .init(out: 64, inDim: 544, rows: 9, group: 32),
        .init(out: 300, inDim: 224, rows: 23, group: 32),
        .init(out: 97, inDim: 1024, rows: 5, group: 32),
        .init(out: 290, inDim: 256, rows: 8, group: 32, rowView: 17..<280),
        .init(out: 140, inDim: 256, rows: 7, group: 32, columns: 64..<192),
        .init(out: 2048, inDim: 4096, rows: 3, group: 32),
    ]

    static func ops(_ ctx: MetalContext, _ kernels: KernelFamily = .tensor) -> Ops {
        let o = Ops(context: ctx)
        o.linearKernels = kernels
        o.decodeKernels = kernels
        o.tensorLinearMinRows = 1 << 20      // no chunk kernels
        return o
    }
    static func weight(_ ctx: MetalContext, _ s: Shape, seed: UInt64 = 3) throws -> GPUTensor {
        var w = try s.group.map { try Int4LinearTests.weights(ctx, out: s.out, inDim: s.inDim, group: $0, seed: seed).int4 }
            ?? MatmulLinearTests.weights(ctx, out: s.out, inDim: s.inDim, dtype: .bf16, seed: seed)
        if let r = s.rowView { w = w.rows(r) }
        if let c = s.columns { w = w.columns(c) }
        return w
    }

    /// Float32 accuracy with two products per activation, and the same bits for a
    /// row in every number of rows, wherever it lies.
    @Test(arguments: shapes)
    func matchesReference(_ s: Shape) throws {
        let ctx = try MetalContext.accurate(), w = try Self.weight(ctx, s), h = w.shape[1], v = w.shape[0]
        let x = BatchedExpertTests.input(s.rows, h, seed: 4), o = Self.ops(ctx)
        let all = try TensorLinearTests.run(o, w, x, rows: s.rows, gap: 8)
        #expect(o.pipelineNames == ["linear_decode_\(s.group == nil ? "bf16" : "int4")"])
        let want = try TensorLinearTests.run(Self.ops(ctx, .reference), w, x, rows: s.rows)
        let c = Comparison(all, want, atol: 2e-6, rtol: 2e-5)
        #expect(c.passed, "\(c)")
        for n in 1...s.rows {
            let first = s.rows - n
            let part = try TensorLinearTests.run(o, w, Array(x[(first * h)...]), rows: n)
            #expect(part == Array(all[(first * v)...]), "\(n) rows")
        }
    }

    /// This Mac's kernels with one or two products per activation of the decode linears.
    static func context(halves: Int) throws -> MetalContext {
        var t = KernelTuning.builtIn(for: try MetalContext().info)
        (t.numerics.tensorHalves, t.numerics.decodeHalves) = (1, halves)
        return try MetalContext(tuning: t)
    }
    /// To the 11 bits of a half, whatever the size.
    static func rounded(_ x: Float) -> Float {
        guard x != 0 else { return 0 }
        let e = Float(sign: .plus, exponent: x.exponent, significand: 1)
        return Float(Float16(x / e)) * e
    }

    /// `numerics.decodeHalves` 1: the bits two products give for activations rounded beforehand, and a row's the same in
    /// every number of rows, wherever it lies. Rows of very different sizes; also with a power known beforehand.
    @Test(arguments: shapes + [.init(out: 96, inDim: 256, rows: 33), .init(out: 96, inDim: 256, rows: 33, group: 32), .init(out: 2080, inDim: 128, rows: 18, group: 32)])
    func oneProductRoundsActivations(_ s: Shape) throws {
        let one = try Self.context(halves: 1), two = try Self.context(halves: 2)
        let w1 = try Self.weight(one, s), w2 = try Self.weight(two, s), h = w1.shape[1], v = w1.shape[0]
        var x = BatchedExpertTests.input(s.rows, h, seed: 4)
        for i in x.indices { x[i] *= [1, 1e-6, 300, 1e4, 1][i / h % 5] }
        let o = Self.ops(one), all = try TensorLinearTests.run(o, w1, x, rows: s.rows, gap: 8)
        let format = s.group == nil ? "bf16" : "int4"
        #expect(Set(o.pipelineNames) == (s.rows <= 8 ? ["linear_decode_\(format)"] : v >= 2048 ? ["linear_decode_rows", "linear_decode_ready_\(format)"]
                                         : ["linear_decode_two_\(format)"]))
        #expect(try all == TensorLinearTests.run(Self.ops(two), w2, x.map(Self.rounded), rows: s.rows))
        #expect(try all != TensorLinearTests.run(Self.ops(two), w2, x, rows: s.rows))
        for n in 1...s.rows {
            let first = s.rows - n
            let part = try TensorLinearTests.run(o, w1, Array(x[(first * h)...]), rows: n)
            #expect(part == Array(all[(first * v)...]), "\(n) rows")
        }
        for from in [0, 1000] {      // rows prepared always, or never
            o.decodeRowsFrom = (from, 0)
            for n in [1, 8, 9, s.rows] where n <= s.rows {
                #expect(try TensorLinearTests.run(o, w1, Array(x[..<(n * h)]), rows: n) == Array(all[..<(n * v)]), "\(n) rows, prepared from \(from)")
            }
        }
        #expect(Set(o.pipelineNames) == Set(["linear_decode_rows", "linear_decode_ready_\(format)", "linear_decode_\(format)"] + (s.rows <= 8 ? [] : ["linear_decode_two_\(format)"])))
        func known(_ c: MetalContext, _ w: GPUTensor, _ x: [Float], rows: Int) throws -> [Float] {
            let y = try c.floatBuffer(count: rows * v), b = try c.floatBuffer(x), o = Self.ops(c)
            try c.run { enc in try o.linear(enc, x: BufferSlice(b), weight: w, out: BufferSlice(y), rows: rows, split: nil, power: 16) }
            return y.floats(count: rows * v)
        }
        let even = BatchedExpertTests.input(s.rows, h, seed: 7), by = try known(one, w1, even, rows: s.rows)
        #expect(try by == known(two, w2, even.map(Self.rounded), rows: s.rows))
        for n in [1, 8, 9, 16] where n < s.rows { #expect(try known(one, w1, Array(even[..<(n * h)]), rows: n) == Array(by[..<(n * v)]), "\(n) rows") }
    }

    /// Activation rows from 1e-9 to 1e5, with zeros and an outlier; weight rows (float) or
    /// scale groups (int4) of very different sizes. A known power of two is as good as a
    /// measured one, even one far too small.
    @Test(arguments: [nil, 32] as [Int?])
    func extremeMagnitudes(group: Int?) throws {
        let ctx = try MetalContext.accurate(), out = 96, inDim = 256, rows = 16
        // int4: one power per matrix, so a group 2^-24 of the largest is still exact.
        func size(_ o: Int) -> Float { Float(sign: .plus, exponent: group == nil ? 2 * (o % 23) - 30 : 2 * (o % 13) - 20, significand: 1) }
        var rng = SplitMix(seed: 8)
        let w: GPUTensor
        if let group {
            let words = (0..<(out * inDim / 8)).map { _ in UInt32(truncatingIfNeeded: rng.next()) }
            let scales = (0..<(out * inDim / group)).map { i -> UInt16 in
                let sign: UInt16 = i % 3 == 0 ? 0x8000 : 0   // fitted scales may be negative
                return sign | UInt16((size(i / (inDim / group)) * (0.5 + 0.5 * Float(rng.next() % 1000) / 1000)).bitPattern >> 16)
            }
            w = GPUTensor(name: "w", dtype: .i32, shape: [out, inDim],
                          slice: BufferSlice(ctx.device.makeBuffer(bytes: words, length: words.count * 4)!),
                          int4: .init(scales: BufferSlice(ctx.device.makeBuffer(bytes: scales, length: scales.count * 2)!), groupSize: group))
        } else {
            let v = (0..<(out * inDim)).map { UInt16((size($0 / inDim) * Float(rng.normal())).bitPattern >> 16) }
            w = GPUTensor(name: "w", dtype: .bf16, shape: [out, inDim],
                          slice: BufferSlice(ctx.device.makeBuffer(bytes: v, length: v.count * 2)!))
        }
        let sizes: [Float] = [1e-9, 1e-4, 1, 30, 1e3, 1e5, 1, 0]
        var x = (0..<(rows * inDim)).map { sizes[$0 / inDim % 8] * Float(rng.normal()) }
        for r in stride(from: 6, to: rows, by: 8) { x[r * inDim + 17] = 5e4 }
        func check(_ x: [Float], power: Float, _ tolerance: Float) throws {
            let o = Self.ops(ctx), y = try ctx.floatBuffer(count: rows * out), xb = try ctx.floatBuffer(x)
            try ctx.run { enc in
                try o.linear(enc, x: BufferSlice(xb), weight: w, out: BufferSlice(y), rows: rows, split: nil, power: power)
            }
            let a = y.floats(count: rows * out), b = try TensorLinearTests.run(Self.ops(ctx, .reference), w, x, rows: rows)
            for r in 0..<rows {
                let n = (0..<out).map { b[r * out + $0] / size($0) }, largest = n.map(abs).max()!
                let err = (0..<out).map { abs(a[r * out + $0] / size($0) - n[$0]) }.max()!
                #expect(n.allSatisfy(\.isFinite) && err <= tolerance * largest, "row \(r), power \(power): error \(err) of \(largest)")
            }
        }
        try check(x, power: 0, 1e-5)
        let even = (0..<(rows * inDim)).map { _ in Float(rng.normal()) }      // below 8
        try check(even, power: 0, 1e-5)
        try check(even, power: 4096, 1e-5)
        try check(even, power: 64, 1e-5)
    }

    /// Rows prepared once (`decodeRows`) give each product the bits it has when its tiles prepare them: runs of zeros, of values far
    /// apart, infinities and NaNs; more runs than blocks of k; several products of one preparation, and one in a lane, which makes none.
    /// Also with a power known beforehand, here one so small that halves lose bits by it.
    @Test(arguments: [nil, 32] as [Int?], [32, 224, 544, 2048])
    func preparedRows(group: Int?, inDim h: Int) throws {
        let free = try preparedRows(group: group, inDim: h, power: 0), known = try preparedRows(group: group, inDim: h, power: 0x1p-10)
        #expect(free != known)
    }
    private func preparedRows(group: Int?, inDim h: Int, power: Float) throws -> [UInt32] {
        let ctx = try Self.context(halves: 1), rows = 27, outs = [64, 290, 512]
        var x = BatchedExpertTests.input(rows, h, seed: 9)
        let sizes: [Float] = power == 0 ? [1, 1e-20, 3e4, 1e12] : [1, 1e-2, 30, 0.1]
        for i in x.indices { x[i] *= sizes[(i / h + i % h / 32) % 4] }
        for k in 0..<h where k % 64 < 32 { x[2 * h + k] = 0 }
        for k in 0..<h { x[3 * h + k] = 0 }
        (x[5 * h + 7], x[11 * h + h - 1], x[26 * h]) = (.infinity, .nan, -.infinity)
        let ws = try outs.map { try Self.weight(ctx, .init(out: $0, inDim: h, rows: rows, group: group), seed: UInt64($0)) }, xb = try ctx.floatBuffer(x)
        func run(_ prepared: Bool, lanes: Bool = false) throws -> (bits: [[UInt32]], names: Set<String>) {
            let o = Self.ops(ctx), ys = try outs.map { try ctx.floatBuffer([Float](repeating: -7, count: rows * $0 + 8)) }
            o.decodeRowsFrom = (prepared ? 1 : 1000, 0)
            try ctx.run { enc in
                if lanes { try enc.launchLanes(zip(ws, ys).map { w, y in [{ try o.linear(enc, x: BufferSlice(xb), weight: w, out: BufferSlice(y), rows: rows, split: nil, power: power) }] }) }
                else { try o.linears(enc, x: BufferSlice(xb), zip(ws, ys).map { ($0, BufferSlice($1)) }, rows: rows, split: nil, power: power) }
            }
            for (y, v) in zip(ys, outs) { #expect(y.floats(count: rows * v + 8)[(rows * v)...].allSatisfy { $0 == -7 }) }
            return (zip(ys, outs).map { y, v in y.floats(count: rows * v).map { $0.isNaN ? 1 : $0.bitPattern } }, o.pipelineNames)
        }
        let own = try run(false), ready = try run(true), lane = try run(true, lanes: true), f = group == nil ? "bf16" : "int4"
        #expect(own.names == ["linear_decode_two_\(f)"] && lane.names == own.names && ready.names == ["linear_decode_rows", "linear_decode_ready_\(f)"])
        for (i, v) in outs.enumerated() { #expect(own.bits[i] == ready.bits[i] && own.bits[i] == lane.bits[i], "\(v) outputs") }
        #expect(own.bits[0].contains { $0 != 1 && Float(bitPattern: $0) != 0 } && own.bits[0].contains(1))
        return own.bits[0]
    }

    /// gate, up and their product in one launch, a row's bits the same in any number of rows.
    @Test(arguments: [nil, 32] as [Int?], [Activation.silu, .geluTanh])
    func swiGLU(group: Int?, activation: Activation) throws {
        for halves in [1, 2] { try swiGLU(group: group, activation: activation, halves: halves) }
    }
    private func swiGLU(group: Int?, activation: Activation, halves: Int) throws {
        let ctx = try Self.context(halves: halves), s = Shape(out: 144, inDim: 256, rows: 21, group: group)
        let gate = try Self.weight(ctx, s, seed: 5), up = try Self.weight(ctx, s, seed: 6)
        if let q = up.int4 {    // 64 times gate's: each matrix has a power of two of its own
            let v = (q.scales.buffer.contents() + q.scales.offset).assumingMemoryBound(to: UInt16.self)
            for i in 0..<(s.out * s.inDim / q.groupSize) where v[i] & 0x7FFF != 0 { v[i] += 6 << 7 }
        }
        let x = BatchedExpertTests.input(s.rows, s.inDim, seed: 4), xb = try ctx.floatBuffer(x), o = Self.ops(ctx)
        func fused(_ rows: Int, from r: Int = 0) throws -> [Float] {
            let y = try ctx.floatBuffer([Float](repeating: -7, count: (rows + 1) * s.out))
            try ctx.run { enc in
                try o.decodeSwiGLU(enc, x: BufferSlice(xb, offset: r * s.inDim * 4), gate: gate, up: up, out: BufferSlice(y), rows: rows,
                                   activation: activation, power: 0)
            }
            let all = y.floats(count: (rows + 1) * s.out)
            #expect(all[(rows * s.out)...].allSatisfy { $0 == -7 })
            return Array(all[..<(rows * s.out)])
        }
        let g = try TensorLinearTests.run(o, gate, x, rows: s.rows), u = try TensorLinearTests.run(o, up, x, rows: s.rows)
        let want = zip(g, u).map { g, u -> Float in
            let a = Double(g), act = activation == .silu ? a / (1 + exp(-a)) : a * 0.5 * (1 + tanh((2 / Double.pi).squareRoot() * (a + 0.044715 * a * a * a)))
            return Float(act * Double(u))
        }
        let all = try fused(s.rows), c = Comparison(all, want, atol: group == nil ? 2e-6 : 1e-4, rtol: 1e-5)
        #expect(c.passed, "\(c)")
        if halves == 1 { for from in [0, 1000] { o.decodeRowsFrom = (from, 0); #expect(try fused(s.rows) == all) } }
        for n in 1..<s.rows { #expect(try fused(n, from: s.rows - n) == Array(all[((s.rows - n) * s.out)...]), "\(n) rows") }
    }

    /// The largest scale of the whole matrix, signs aside, also in its views.
    @Test func largestScales() throws {
        let ctx = try MetalContext(), n = 37
        var scales = (0..<n).map { UInt16((Float($0 % 5) * 0.001 + 0.002).bitPattern >> 16) }
        scales[35] = UInt16(Float(-0.75).bitPattern >> 16)
        let words = [UInt32](repeating: 0, count: n * 4)
        let w = GPUTensor(name: "w", dtype: .i32, shape: [n, 32], slice: BufferSlice(ctx.device.makeBuffer(bytes: words, length: n * 16)!),
                          int4: .init(scales: BufferSlice(ctx.device.makeBuffer(bytes: scales, length: n * 2)!), groupSize: 32))
        #expect(w.decodePower == 4096 && w.rows(0..<4).decodePower == 4096 && w.columns(0..<32).decodePower == 4096)     // 0.75 -> 3072
        #expect(try MatmulLinearTests.weights(ctx, out: 64, inDim: 32, dtype: .bf16, seed: 1).decodePower == 1)
    }

    /// Weights and shapes these kernels leave to the others.
    @Test func selection() throws {
        let ctx = try MetalContext()
        func kernel(_ out: Int, _ inDim: Int, rows: Int = 3, _ dtype: DType? = .bf16, group: Int = 32, _ change: (Ops) -> Void = { _ in }) throws -> Ops.LinearKernel {
            let o = Self.ops(ctx)
            change(o)
            let w = try dtype.map { try MatmulLinearTests.weights(ctx, out: out, inDim: inDim, dtype: $0, seed: 1) }
                ?? Int4LinearTests.weights(ctx, out: out, inDim: inDim, group: group, seed: 1).int4
            return o.linearKernel(w, rows: rows)
        }
        #expect(try kernel(64, 64) == .decode && kernel(63, 64) == .perRow && kernel(64, 512) == .decode && kernel(32, 512) == .wide)
        #expect(try kernel(64, 64, nil) == .decode && kernel(64, 64, nil, group: 16) == .perRow)
        #expect(try kernel(64, 64, .f32) == .perRow && kernel(64, 72) == .perRow)
        #expect(try kernel(64, 64) { $0.decodeKernels = .fast } == .perRow && kernel(64, 64) { $0.linearKernels = .fast } == .perRow)
        #expect(try kernel(64, 64, rows: 200) { $0.tensorLinearMinRows = 1; $0.tensorLinearMinWork = 1 } == .tensor)
        let o = Self.ops(ctx)
        #expect(o.view(linears: .perRow).decodeKernels == .tensor)
        o.decodeKernels = .fast
        #expect(o.view(linears: .perRow).decodeKernels == .fast)
    }

    /// The first question about the registers' layout may come from inside a lane.
    @Test func layoutAskedWithinALane() throws {
        let ctx = try MetalContext(), o = Self.ops(ctx), s = Shape(out: 64, inDim: 64, rows: 2)
        let w = try Self.weight(ctx, s), x = try ctx.floatBuffer(BatchedExpertTests.input(2, 64, seed: 1)), y = try ctx.floatBuffer(count: 128)
        let step = { (enc: MTLComputeCommandEncoder) in { try o.linear(enc, x: BufferSlice(x), weight: w, out: BufferSlice(y), rows: 2) } }
        try ctx.run { enc in try enc.launchLanes([step(enc)]) }
        #expect(o.pipelineNames == ["linear_decode_bf16"])
    }

    // MARK: - Hyper-connections

    static let hyperShapes: [TensorHyperTests.Shape] = [
        .init(hidden: 2048, streams: 4, rank: 256, rows: 9),               // Qwen4
        .init(hidden: 64, streams: 3, rank: 64, rows: 16),                 // a stream ends inside a simdgroup
        .init(hidden: 96, streams: 3, rank: 64, rows: 8, dtype: .f32),
        .init(hidden: 704, streams: 3, rank: 96, rows: 5, dtype: .f32),
        .init(hidden: 4096, streams: 2, rank: 64, rows: 17),               // four values of four per thread
        .init(hidden: 8192, streams: 1, rank: 64, rows: 2),
        .init(hidden: 256, streams: 2, rank: 64, rows: 7, inject: false),
        .init(hidden: 256, streams: 4, rank: 64, rows: 7, write: false),
        .init(hidden: 256, streams: 4, rank: 64, rows: 7, inject: false, write: false),
    ]

    static func read(_ ctx: MetalContext, _ w: HyperWeights, _ s: TensorHyperTests.Shape, _ kernels: KernelFamily,
                     rows range: Range<Int>? = nil, at: Int = 0) throws -> TensorHyperTests.Result {
        try TensorHyperTests.run(ctx, w, s, .fast, rows: range, at: at, ops: Self.ops(ctx, kernels))
    }

    /// The separate reference kernels' results: streams exactly; and a row's bits in any number of rows.
    @Test(arguments: hyperShapes)
    func hyperReads(_ s: TensorHyperTests.Shape) throws {
        let ctx = try MetalContext(), w = try TensorHyperTests.weights(ctx, s)
        let got = try Self.read(ctx, w, s, .tensor, at: 2), want = try Self.read(ctx, w, s, .reference)
        #expect(got.streams.map(\.bitPattern) == want.streams.map(\.bitPattern))
        let mixed = Comparison(got.mixed, want.mixed, atol: 2e-6, rtol: 2e-5)
        #expect(mixed.passed, "mixed: \(mixed)")
        let inject = Comparison(got.inject, want.inject, atol: 3e-5, rtol: 2e-5)
        #expect(inject.passed, "inject: \(inject)")
        #expect(want.mixed.contains { abs($0) > 0.1 } && (!s.inject || want.inject.contains { abs($0) > 0.1 }))
        for n in 1..<s.rows {
            let part = s.rows - n..<s.rows, own = try Self.read(ctx, w, s, .tensor, rows: part, at: n % 3)
            #expect(own.mixed == Array(got.mixed[(part.lowerBound * s.hidden)...]), "\(n) rows")
            #expect(own.streams == Array(got.streams[(part.lowerBound * s.streams * s.hidden)...]), "\(n) rows")
            #expect(own.inject == Array(got.inject[(part.lowerBound * s.streams)...]), "\(n) rows")
        }
    }

    /// Streams of zeros, far from 1 in size, and with one value 30000 times the others, wherever
    /// it lies in the 64 that share a power of two.
    @Test func hyperReadsOfExtremeStreams() throws {
        let s = TensorHyperTests.Shape(hidden: 256, streams: 4, rank: 64, rows: 12, write: false), width = s.hidden * s.streams
        let ctx = try MetalContext(), w = try TensorHyperTests.weights(ctx, s)
        var rng = SplitMix(seed: 9)
        var x = (0..<s.rows * width).map { Float([0, 1e-19, 1e14, 1][min($0 / width, 3)]) * Float(rng.normal()) }
        for r in 3..<s.rows {
            for n in 0..<s.streams { x[r * width + n * s.hidden + (r - 3) * 7 + 64 * (n % 3)] = r % 2 == 0 ? 3e4 : -3e4 }
        }
        func read(_ k: KernelFamily) throws -> TensorHyperTests.Result {
            try TensorHyperTests.run(ctx, w, s, .fast, ops: Self.ops(ctx, k), streams: x)
        }
        let got = try read(.tensor), want = try read(.reference)
        #expect(got.streams == x && want.mixed.allSatisfy(\.isFinite))
        for r in 0..<s.rows {
            let row = r * s.hidden..<(r + 1) * s.hidden, most = want.mixed[row].map(abs).max()!
            let c = Comparison(Array(got.mixed[row]), Array(want.mixed[row]), atol: 1e-6 * max(most, 1e-13), rtol: 2e-5)
            #expect(c.passed, "row \(r), largest \(most): \(c)")
        }
        let inject = Comparison(got.inject, want.inject, atol: 3e-5, rtol: 2e-5)
        #expect(inject.passed, "inject: \(inject)")
    }

    @Test func hyperReadsLeftToTheOthers() throws {
        let ctx = try MetalContext(), o = Self.ops(ctx)
        func takes(_ s: TensorHyperTests.Shape) throws -> Bool {
            o.takesDecodeHyper(try TensorHyperTests.weights(ctx, s), rows: 3, hidden: s.hidden, streams: s.streams)
        }
        #expect(try takes(.init(hidden: 64, streams: 4, rank: 64, rows: 1)) && takes(.init(hidden: 8192, streams: 1, rank: 64, rows: 1)))
        #expect(try !takes(.init(hidden: 64, streams: 5, rank: 64, rows: 1)) && !takes(.init(hidden: 80, streams: 4, rank: 64, rows: 1)))
        #expect(try !takes(.init(hidden: 64, streams: 4, rank: 32, rows: 1)) && !takes(.init(hidden: 8192 + 32, streams: 1, rank: 64, rows: 1)))
        o.decodeKernels = .fast
        #expect(try !takes(.init(hidden: 64, streams: 4, rank: 64, rows: 1)))
    }

    // MARK: - Whole models

    static func model(_ decode: KernelFamily = .tensor, fused: Bool = true) throws -> MetalChicken.Model {
        var t = KernelTuning.defaults
        t.numerics.linearKernels = .tensor
        t.numerics.decodeKernels = decode
        let m = try MetalChicken.Model(directory: TensorHyperTests.widened(to: 64), context: MetalContext(tuning: t))
        m.ops.fusedDecode = fused
        return m
    }

    /// Transformers' logits token by token, and in steps of any size the same bits, fused or not.
    @Test func modelMatchesTransformers() throws {
        let model = try Self.model(), ref = try ReferenceFixture(Qwen4ReferenceTests.name), ids = ref.inputIDs
        func logits(_ m: MetalChicken.Model, _ step: Int) throws -> [Float] {
            let s = try m.makeSession(maxContext: 64)
            return try stride(from: 0, to: ids.count, by: step).flatMap { try s.forward(Array(ids[$0..<min($0 + step, ids.count)]), logits: .all) }
        }
        let one = try logits(model, 1)
        let c = Comparison(one, try ref.activation("logits").values, atol: 1e-4, rtol: 1e-3)
        #expect(c.passed, "\(c)")
        for name in ["linear_decode_bf16", "hc_norm_decode", "hc_down_decode", "hc_up_mix_decode"] {
            #expect(model.ops.pipelineNames.contains { $0.hasPrefix(name) }, "\(name) never ran")
        }
        for step in [2, 3, 5, 8] { #expect(try logits(model, step) == one, "steps of \(step)") }
        #expect(try logits(Self.model(fused: false), 1) == one, "not fused")
        #expect(try logits(Self.model(.fast), 1) != one)
    }

    /// Sessions side by side keep their solo bits.
    @Test func batchedStepsKeepSoloBits() throws {
        let model = try Self.model(), ids = try ReferenceFixture(Qwen4ReferenceTests.name).inputIDs
        let lengths = [1, 1, 3, 8, 1, 2, 7, 1, 1, 5, 40, 1]
        let batch = try model.makeBatch(maxContext: 100)
        let shared = try lengths.indices.map { try model.makeSession(maxContext: 100, requestID: $0, batch: batch) }
        let tokens = lengths.enumerated().map { i, n in (0..<n).map { ids[($0 * 5 + i) % ids.count] } }
        let together = try batch.run(StepManifest(step: 0, entries: lengths.indices.map {
            .init(requestID: $0, tokens: tokens[$0], startPosition: 0, logits: .all)
        }), sessions: shared)
        for i in lengths.indices {
            #expect(try together[i] == model.makeSession(maxContext: 100).forward(tokens[i], logits: .all), "\(lengths[i]) tokens")
        }
    }
}
