import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Overlapping launches (`Engine/Overlap.swift`): decode steps give the same
/// bits whether independent kernels run side by side or one after another.
@Suite struct OverlapTests {
    /// Every launch goes through `launch...`, which keeps the order on
    /// concurrent encoders; a raw dispatch would race with its neighbours.
    /// (The tuner and `VectorAdd` make serial encoders of their own.)
    @Test func engineHasNoRawDispatches() throws {
        let dir = TestPaths.root.appendingPathComponent("Sources/MetalChicken/Engine")
        for f in try FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil)
        where f.pathExtension == "swift" && f.lastPathComponent != "Overlap.swift" {
            let text = try String(contentsOf: f, encoding: .utf8)
            #expect(!text.contains(".dispatchThread"), "\(f.lastPathComponent): use launchThreadgroups / launchThreads")
        }
    }

    /// Lanes run side by side and end together.
    @Test func lanesInterleaveInOrder() throws {
        let ctx = try MetalContext.accurate()
        var ran: [String] = []
        func lane(_ name: String, _ n: Int) -> [LaunchStep] { (0..<n).map { i in { ran.append("\(name)\(i)") } } }
        try ctx.run { enc in try enc.launchLanes(lane("a", 3), lane("b", 1), [], lane("c", 2)) }
        #expect(ran == ["a0", "a1", "c0", "a2", "b0", "c1"])
    }

    /// Dependent launches keep their order on a concurrent encoder, in
    /// lanes and outside: long chains x -> 2x + 1 (mod 2^32) over two buffers.
    @Test func dependentLaunchesKeepTheirOrder() throws {
        let ctx = try MetalContext.accurate()
        let lib = try ctx.device.makeLibrary(source: """
        #include <metal_stdlib>
        using namespace metal;
        kernel void chain_step(device uint *a [[buffer(0)]], constant uint &k [[buffer(1)]], uint i [[thread_position_in_grid]]) {
            uint v = a[(i + k) % 65536];
            for (uint j = 0; j < 64; ++j) v = v * 1664525u + 1013904223u;
            a[65536 + i] = v;
        }
        kernel void chain_back(device uint *a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = a[65536 + i]; }
        """, options: nil)
        let step = try ctx.device.makeComputePipelineState(function: lib.makeFunction(name: "chain_step")!)
        let back = try ctx.device.makeComputePipelineState(function: lib.makeFunction(name: "chain_back")!)
        func run(_ type: MTLDispatchType, lanes: Bool) throws -> [[UInt32]] {
            let bufs = try (0..<2).map { b in try ctx.int32Buffer((0..<131072).map { Int32($0 * (b + 1)) }) }
            let cmd = ctx.queue.makeCommandBuffer()!, enc = cmd.makeComputeCommandEncoder(dispatchType: type)!
            func chain(_ b: MTLBuffer) -> [LaunchStep] {
                (0..<100).flatMap { k -> [LaunchStep] in
                    [step, back].map { p in {
                        enc.setComputePipelineState(p)
                        enc.setBuffer(b, offset: 0, index: 0)
                        var kk = UInt32(k); enc.setBytes(&kk, length: 4, index: 1)
                        enc.launchThreads(MTLSize(width: 65536, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    } }
                }
            }
            if lanes { try enc.launchLanes(chain(bufs[0]), chain(bufs[1])) }
            else { for b in bufs { for s in chain(b) { try s() } } }
            enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
            #expect(cmd.error == nil)
            return bufs.map { Array(UnsafeBufferPointer(start: $0.contents().assumingMemoryBound(to: UInt32.self), count: 65536)) }
        }
        let expected = try run(.serial, lanes: false)
        #expect(try run(.concurrent, lanes: false) == expected)
        #expect(try run(.concurrent, lanes: true) == expected)
    }

    /// Decode steps on every fixture model: the same logits, bit for bit,
    /// with every kernel setting; chunks stay serial.
    @Test(arguments: ReferenceHarnessTests.endToEndModels, BatchTests.Kernels.allCases)
    func sameBits(_ m: ReferenceHarnessTests.Model, _ kernels: BatchTests.Kernels) throws {
        try #require(m.available, "model weights not downloaded")
        let model = try BatchTests.load(m, kernels)
        func logits(_ overlap: Bool) throws -> [[Float]] {
            model.overlappingLaunches = overlap
            let s = try model.makeSession(maxContext: 64)
            var out = [try s.forward([3, 5, 7, 11, 13])]
            for t in 0..<12 { out.append(try s.forward([(t * 17 + 2) % 200])) }
            return out
        }
        let serial = try logits(false), overlapped = try logits(true)
        #expect(serial.map { $0.map(\.bitPattern) } == overlapped.map { $0.map(\.bitPattern) })
    }

    /// Outputs per simdgroup of the decode linears, and the order of their
    /// loops, change no bit: whole
    /// models over steps of 1 to 8 rows (every row block).
    @Test(arguments: ReferenceHarnessTests.endToEndModels)
    func linearOutsKeepTheBits(_ m: ReferenceHarnessTests.Model) throws {
        try #require(m.available, "model weights not downloaded")
        func logits(_ fast: Int, _ glu: Int, inside: Bool = false) throws -> [[UInt32]] {
            var t = KernelTuning.defaults
            t.performance.linearFastOuts = fast
            t.performance.linearSwigluOuts = glu
            t.performance.linearRowsInside = inside
            let s = try MetalChicken.Model(directory: m.weights, context: MetalContext(tuning: t)).makeSession(maxContext: 64)
            return try [[3, 5, 7, 11, 13, 17, 19, 23], [2], [4, 6], [8, 9, 10], [12, 14, 15, 16]].map {
                try s.forward($0, logits: .all).map(\.bitPattern)
            }
        }
        let expected = try logits(4, 4)
        for (fast, glu) in [(2, 1), (1, 2)] { #expect(try logits(fast, glu) == expected, "outs \(fast), \(glu)") }
        #expect(try logits(2, 1, inside: true) == expected, "rows inside")
    }

    /// Row counts that do not fill the last simdgroup or threadgroup.
    @Test(arguments: [1, 2, 5, 37, 130]) func partialOutputGroups(_ outDim: Int) throws {
        func run(_ outs: Int, rows: Int = 3, inside: Bool = false) throws -> [UInt32] {
            var t = KernelTuning.defaults
            t.performance.linearFastOuts = outs
            t.performance.linearRowsInside = inside
            let ctx = try MetalContext(tuning: t), ops = Ops(context: ctx), inDim = 72
            ops.linearWideRatio = 0
            var rng = SplitMix(seed: 5)
            let w = try ctx.floatBuffer((0..<(outDim * inDim)).map { _ in Float(rng.normal()) })
            let x = try ctx.floatBuffer((0..<(rows * inDim)).map { _ in Float(rng.normal()) })
            let y = try ctx.floatBuffer([Float](repeating: -7, count: rows * outDim + 64))
            let tensor = GPUTensor(name: "w", dtype: .f32, shape: [outDim, inDim], slice: BufferSlice(w))
            #expect(ops.usesFastLinear(tensor, rows: rows))
            try ctx.run { enc in try ops.linear(enc, x: BufferSlice(x), weight: tensor, out: BufferSlice(y), rows: rows) }
            return y.floats(count: rows * outDim + 64).map(\.bitPattern)
        }
        let expected = try run(4)
        #expect(expected.suffix(64).allSatisfy { $0 == Float(-7).bitPattern } && !expected.prefix(3 * outDim).contains(Float(-7).bitPattern))
        for outs in [1, 2] { #expect(try run(outs) == expected, "outs \(outs)") }
        for rows in 1...15 { #expect(try run(2, rows: rows, inside: true) == run(4, rows: rows), "\(rows) rows, inside") }
    }

    /// On only where asked for and where the model gains (DeltaNet layers).
    @Test func chosenByTuningAndModel() throws {
        func overlaps(_ name: String, _ on: Bool) throws -> Bool {
            var t = KernelTuning.defaults
            t.performance.overlappingLaunches = on
            return try MetalChicken.Model(directory: TestPaths.fixtures.appendingPathComponent("models/\(name)"),
                                          context: MetalContext(tuning: t)).overlappingLaunches
        }
        #expect(try overlaps("synthetic-qwen4", true) && overlaps("synthetic-qwen3_5", true))
        #expect(try !overlaps("synthetic-qwen4", false) && !overlaps("synthetic-gpt-oss", true))
    }
}
