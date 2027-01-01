import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Device description and kernel tuning (Device/).
@Suite struct DeviceInfoTests {
    static func info(_ name: String, maxThreads: Int = 1024) -> DeviceInfo {
        DeviceInfo(name: name, architecture: "test", gpuCores: 10, families: name.contains("M5") ? ["apple7", "apple10"] : ["apple7"], maxThreadgroupMemory: 32768,
                   maxThreadsPerThreadgroup: maxThreads, recommendedWorkingSet: 1 << 30)
    }

    @Test func chipFromName() {
        let cases: [(String, Int?, DeviceInfo.Tier?)] = [
            ("Apple M1 Pro", 1, .pro), ("Apple M2", 2, .base), ("Apple M3 Max", 3, .max),
            ("Apple M5 Ultra", 5, .ultra), ("Apple M10 Pro", 10, .pro), ("AMD Radeon Pro 5500M", nil, nil),
        ]
        for (name, gen, tier) in cases {
            let d = Self.info(name)
            #expect(d.generation == gen && d.tier == tier, "\(name)")
        }
        #expect(Self.info("Apple M1 Pro").identifier == "Apple-M1-Pro-10c")
    }

    @Test func thisDevice() throws {
        let ctx = try MetalContext()
        let d = ctx.info
        #expect(d.supports("apple7"), "engine kernels assume apple7 or later")
        #expect(d.maxThreadsPerThreadgroup >= 256 && d.maxThreadgroupMemory >= 16384)
        if let cores = d.gpuCores { #expect(cores > 0) }
        #expect(ctx.deviceSummary.contains(d.name))
    }
}

@Suite struct KernelTuningTests {
    @Test func defaultsValidateAndRoundTrip() throws {
        let d = DeviceInfoTests.info("Apple M1 Pro")
        try KernelTuning.defaults.validate(for: d)
        let back = try JSONDecoder().decode(KernelTuning.self, from: Data(KernelTuning.defaults.json.utf8))
        #expect(back == .defaults)
    }

    @Test func partialOverlay() throws {
        let t = try KernelTuning.defaults.overlaid(with: Data("""
            {"performance": {"expertTileK": 8, "attentionWideThreads": 256}, "numerics": {"linearKernels": "reference"}}
            """.utf8))
        #expect(t.performance.expertTileK == 8 && t.performance.attentionWideThreads == 256)
        #expect(t.numerics.linearKernels == .reference)
        var expected = KernelTuning.defaults
        expected.performance.expertTileK = 8
        expected.performance.attentionWideThreads = 256
        expected.numerics.linearKernels = .reference
        #expect(t == expected, "keys not in the file keep their values")
    }

    @Test func badFilesAreRejected() {
        for (json, what) in [(#"{"performance": {"expertTileKK": 8}}"#, "unknown key"),
                             (#"{"perf": {}}"#, "unknown section"),
                             (#"{"performance": 3}"#, "section not an object"),
                             (#"{"numerics": {"linearKernels": "warp"}}"#, "unknown kernel family"),
                             (#"{"numerics": {"matmulMinRows": "16"}}"#, "wrong type"),
                             ("[1]", "not an object")] {
            #expect(throws: KernelTuning.TuningError.self, "\(what)") {
                _ = try KernelTuning.defaults.overlaid(with: Data(json.utf8))
            }
        }
    }

    @Test func validationChecksKernelsAndDevice() {
        let d = DeviceInfoTests.info("Apple M1 Pro", maxThreads: 512)
        func invalid(_ change: (inout KernelTuning) -> Void) -> Bool {
            var t = KernelTuning.defaults
            change(&t)
            return (try? t.validate(for: d)) == nil
        }
        #expect(invalid { $0.performance.expertTileRows = 48 })
        #expect(invalid { $0.performance.expertTileK = 64 })
        #expect(invalid { $0.performance.attentionWideThreads = 500 })
        #expect(invalid { $0.performance.attentionWideThreads = 1024 })   // above this device's limit
        #expect(invalid { $0.numerics.matmulMinRows = 0 })
        #expect(invalid { $0.numerics.normThreads = 384 } && invalid { $0.numerics.normThreads = 1024 })   // 512 threads here
        #expect(invalid { $0.numerics.serveChunk = 0 } && invalid { $0.performance.attentionPickedFrom = -1 } && invalid { $0.numerics.prefillChunk = 0 } && invalid { $0.performance.sampleSplitFrom = -1 } && invalid { $0.performance.expertSharedFrom = -1 })
        #expect(invalid { $0.numerics.tensorHalves = 0 } && invalid { $0.numerics.tensorHalves = 3 } && !invalid { $0.numerics.tensorHalves = 1 })
        #expect(invalid { $0.numerics.decodeHalves = 0 } && invalid { $0.numerics.decodeHalves = 3 } && !invalid { $0.numerics.decodeHalves = 1 })
        #expect(invalid { $0.numerics.activationBits = 4 } && !invalid { $0.numerics.activationBits = 8 })
        #expect(invalid { $0.numerics.linearCodesMB = -1 } && !invalid { $0.numerics.linearCodesMB = 2048 })
        #expect(invalid { $0.numerics.hyperBits = 4 } && !invalid { $0.numerics.hyperBits = 8 })
        #expect(invalid { $0.numerics.attentionBits = 32 } && !invalid { $0.numerics.attentionBits = 8 })
        #expect(!invalid { $0.performance.expertTileRows = 64 })
    }

    /// TensorOps kernels: only for routed experts and linears, only on GPUs with neural accelerators.
    @Test func tensorKernelsAreGated() throws {
        var t = KernelTuning.defaults
        let m5 = DeviceInfoTests.info("Apple M5 Max", maxThreads: 1024)
        for path in [\KernelTuning.numerics.expertKernels, \.numerics.linearKernels, \.numerics.hyperKernels,
                     \.numerics.deltaNetKernels, \.numerics.decodeKernels] {
            t = .defaults
            t[keyPath: path] = .tensor
            #expect(throws: (any Error).self) { try t.validate(for: DeviceInfoTests.info("Apple M1 Pro")) }
            try t.validate(for: m5)
        }
        t = .defaults
        t.numerics.attentionTensorFrom = 64
        #expect(throws: (any Error).self) { try t.validate(for: DeviceInfoTests.info("Apple M1 Pro")) }
        try t.validate(for: m5)
        t.numerics.attentionTensorFrom = 15
        #expect(throws: (any Error).self) { try t.validate(for: m5) }
        let others: [WritableKeyPath<KernelTuning, KernelFamily>] = [
            \.numerics.attentionKernels, \.numerics.mamba2Kernels, \.performance.routerKernels]
        for path in others {
            var o = KernelTuning.defaults
            o[keyPath: path] = .tensor
            #expect(throws: (any Error).self) { try o.validate(for: m5) }
        }
    }

    /// The M1 Pro built-ins are pinned: tuning for another chip must add an
    /// entry for it in `builtIn(for:)`, not change these. (A new setting
    /// changes the file too: decide its M1 Pro value and update it.)
    @Test func m1ProBuiltInsArePinned() throws {
        let file = TestPaths.fixtures.appendingPathComponent("tuning/apple-m1-pro.json")
        let pinned = try JSONDecoder().decode(KernelTuning.self, from: Data(contentsOf: file))
        for name in ["Apple M1 Pro", "Apple M1 Max"] {
            #expect(KernelTuning.builtIn(for: DeviceInfoTests.info(name)) == pinned, "\(name)")
        }
    }

    /// The M5 Max built-ins are pinned likewise, and are its alone: chips
    /// not measured keep the defaults. Its numerics are the defaults' but for
    /// the routed experts and prefill linears (TensorOps, one product), decode linears, hyper-connections, DeltaNet, prefill attention
    /// (whole keys, long chunks on TensorOps), the row counts these start at, norm threads and chunk size.
    @Test func m5MaxBuiltInsArePinned() throws {
        let file = TestPaths.fixtures.appendingPathComponent("tuning/apple-m5-max.json")
        let pinned = try JSONDecoder().decode(KernelTuning.self, from: Data(contentsOf: file))
        let d = DeviceInfoTests.info("Apple M5 Max", maxThreads: 1024)
        #expect(KernelTuning.builtIn(for: d) == pinned)
        var numerics = KernelTuning.defaults.numerics
        numerics.expertKernels = .tensor
        numerics.linearKernels = .tensor
        numerics.hyperKernels = .tensor
        numerics.decodeKernels = .tensor
        numerics.deltaNetKernels = .tensor
        numerics.tensorHalves = 1
        numerics.decodeHalves = 1
        numerics.activationBits = 8
        numerics.hyperBits = 8
        numerics.linearCodesMB = 2048
        numerics.attentionBits = 8
        numerics.attentionSmallTilesFrom = 8192
        numerics.attentionWholeFrom = 16
        numerics.attentionTensorFrom = 24
        numerics.matmulMinRows = 24
        numerics.batchedExpertMinTokens = 24
        numerics.batchedExpertMinTokensFP4 = 13
        numerics.deltaNetChunkFrom = 16
        numerics.mamba2ChunkFrom = 40
        numerics.tensorLinearMinRows = 9
        numerics.tensorLinearMinWork = 20480
        numerics.tensorLinearMinWorkWide = 6144
        numerics.tensorLinearTallFrom = 1 << 20
        numerics.tensorLinearOneRunFrom = 1 << 19
        numerics.normThreads = 512
        numerics.prefillChunk = 2048
        numerics.serveChunk = 2048
        #expect(pinned.numerics == numerics)
        try pinned.validate(for: d)
        #expect(KernelTuning.measured(for: d).chip == "Apple M5 Max")
        for name in ["Apple M1 Pro", "Apple M4 Max", "Apple M5", "Apple M5 Pro", "Apple M5 Ultra"] {
            let other = DeviceInfoTests.info(name, maxThreads: 1024)
            #expect(KernelTuning.builtIn(for: other) == KernelTuning.defaults, "\(name)")
            #expect(KernelTuning.measured(for: other).chip == "Apple M1 Pro", "\(name)")
        }
    }

    @Test func builtInRespectsDeviceLimits() throws {
        let small = DeviceInfoTests.info("Apple M9", maxThreads: 384)
        let t = KernelTuning.builtIn(for: small)
        #expect(t.performance.attentionWideThreads == 384 && t.performance.attentionNarrowThreads == 256)
        try t.validate(for: small)
    }

    @Test func resolveReadsTheEnvironmentFile() throws {
        let d = DeviceInfoTests.info("Apple M1 Pro")
        let dir = try tempDir()
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("t.json")
        try Data(#"{"performance": {"attentionPairedFrom": 7}}"#.utf8).write(to: file)
        let (t, source) = try KernelTuning.resolve(for: d, environment: ["METALCHICKEN_TUNING": file.path])
        #expect(t.performance.attentionPairedFrom == 7 && source.contains(file.path))
        // A named file that is missing or invalid is an error, not a silent fallback.
        #expect(throws: (any Error).self) {
            _ = try KernelTuning.resolve(for: d, environment: ["METALCHICKEN_TUNING": dir.appendingPathComponent("none").path])
        }
        try Data(#"{"performance": {"expertTileRows": 48}}"#.utf8).write(to: file)
        #expect(throws: KernelTuning.TuningError.self) {
            _ = try KernelTuning.resolve(for: d, environment: ["METALCHICKEN_TUNING": file.path])
        }
    }

    /// Ops, MLAAttention and MoEFFN take their defaults from the context's tuning.
    @Test func objectsFollowTheContextTuning() throws {
        var t = KernelTuning.defaults
        t.numerics.linearKernels = .reference
        t.numerics.matmulMinRows = 99
        t.numerics.attentionKernels = .reference
        t.numerics.expertKernels = .reference
        t.numerics.batchedExpertMinTokens = 77
        t.numerics.batchedExpertMinTokensFP4 = 66
        t.performance.fusedDecode = false
        t.performance.routerKernels = .reference
        t.performance.attentionTokensPerGroup = 3
        let ctx = try MetalContext(tuning: t)
        #expect(ctx.tuning == t && ctx.tuningSource == "explicit")
        let model = try MetalChicken.Model(directory: TestPaths.syntheticModel, context: ctx)
        #expect(model.ops.linearKernels == .reference && model.ops.matmulMinRows == 99 && !model.ops.fusedDecode)
        #expect(model.attention.kernels == .reference && model.attention.attentionTokensPerGroup == 3)
        let moe = try #require(model.moe)
        #expect(moe.expertKernels == .reference && moe.routerKernels == .reference && moe.batchMinTokens == 77)
        let fp4 = TestPaths.fixtures.appendingPathComponent("models/synthetic-gpt-oss-mxfp4")
        #expect(try MetalChicken.Model(directory: fp4, context: ctx).moe?.batchMinTokens == 66)
        // And the defaults when nothing is said.
        let plain = try MetalChicken.Model(directory: TestPaths.syntheticModel, context: MetalContext(tuning: .defaults))
        #expect(plain.ops.linearKernels == .fast && plain.attention.kernels == .fast && plain.moe?.expertKernels == .fast)
    }

    /// The expert tile shape (EMM_ROWS x EMM_K, compiled per context, or the
    /// thin tiles) does not change a bit of the batched expert results: the
    /// evidence for listing it under `performance`.
    @Test(arguments: GPUOpsTests.models)
    func expertTileShapesAreBitIdentical(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let arch = try ModelArchitecture.load(contentsOf: model.weights.appendingPathComponent("config.json"))
        guard let layer = arch.layers.first(where: { $0.ffn?.isMoE == true }), case .moe(let spec) = layer.ffn else { return }
        let x = BatchedExpertTests.input(70, arch.hiddenSize, seed: 5)
        var results: [String: [UInt32]] = [:]
        for rows in [16, 32, 64] {
            for k in [8, 16, 32] {
              for thin in [0, 1, 2] where thin == 0 || (rows == 32 && k == 16) {   // default, thin, thin + half
                var t = KernelTuning.defaults
                t.performance.expertTileRows = rows
                t.performance.expertTileK = k
                let ctx = try MetalContext(tuning: t), ops = Ops(context: ctx)
                let weights = ModelWeights(store: try WeightStore(directory: model.weights), device: ctx.device)
                let moe = try MoEFFN(spec: spec, hidden: arch.hiddenSize, tuning: t)
                moe.thinBelow = thin > 0 ? .max / 1024 : 0
                moe.halfStaging = thin == 2
                let w = try MoEWeights(weights: weights, layer: layer.index, spec: spec, hidden: arch.hiddenSize,
                                       quantization: arch.quantization)
                if thin == 2, case .int4 = w.expertFormat {
                    #expect(!w.halfExactScales, "unknown until checked")
                    #expect(w.checkHalfExactScales(), "\(model.name): random int4 scales are in the half-exact range")
                }
                let out = try BatchedExpertTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: 70, kernels: .fast,
                                                     batchMin: 16)
                results[["\(rows)x\(k)", "thin", "thin half"][thin]] = out.map(\.bitPattern)
              }
            }
        }
        let base = try #require(results["32x16"])
        #expect(base.contains { $0 != 0 })
        for (shape, r) in results.sorted(by: { $0.key < $1.key }) {
            #expect(r == base, "\(model.name): tile \(shape) differs from 32x16")
        }
    }
}

@Suite struct TunerTests {
    /// A short tuning run on a real model: only performance settings move,
    /// the result validates, and every sweep reports.
    @Test func tunesOnlyPerformance() throws {
        let m = ReferenceHarnessTests.models.first { $0.available && $0.name.hasPrefix("tiny") }
            ?? ReferenceHarnessTests.models[0]
        let start = try MetalContext(tuning: .defaults)
        var tuner = Tuner(directory: m.weights, start: start.tuning)
        tuner.contexts = [16, 200]
        tuner.log = { _ in }
        let r = try tuner.run()
        #expect(r.tuning.numerics == start.tuning.numerics)
        try r.tuning.validate(for: start.info)
        #expect(r.report.count == 4, "\(r.report)")
        let file = try KernelTuning.defaults.overlaid(with: Data(r.tuning.performanceJSON.utf8))
        #expect(file.performance == r.tuning.performance && file.numerics == KernelTuning.defaults.numerics,
                "the written file holds only the performance section")
    }

    @Test func keepsCurrentUnlessClearlyFaster() {
        let t = Tuner(directory: URL(fileURLWithPath: "/"), start: .defaults)   // margin 2%
        #expect(t.pick([(1, 0.99), (2, 1.0)], current: 2) == 2)    // 1% faster: noise
        #expect(t.pick([(1, 0.97), (2, 1.0)], current: 2) == 1)    // 3% faster
        #expect(t.pick([(1, 1.2), (2, 1.0)], current: 2) == 2)
        #expect(t.pick([(1, 1.0), (3, 2.0)], current: 2) == 1)     // current not measured: fastest
    }
}

@Suite struct FingerprintTests {
    @Test func coversNumericsOnly() throws {
        let a = try MetalContext(tuning: .defaults).numericsFingerprint
        #expect(a.count == 64)
        #expect(try MetalContext(tuning: .defaults).numericsFingerprint == a, "stable")
        var perf = KernelTuning.defaults
        perf.performance.expertTileK = 8
        perf.performance.fusedDecode = false
        #expect(try MetalContext(tuning: perf).numericsFingerprint == a, "performance settings are left out")
        var num = KernelTuning.defaults
        num.numerics.matmulMinRows = 32
        #expect(try MetalContext(tuning: num).numericsFingerprint != a, "numerics are in it")
        var fam = KernelTuning.defaults
        fam.numerics.attentionKernels = .reference
        #expect(try MetalContext(tuning: fam).numericsFingerprint != a)
    }
}

@Suite struct HalfExactScaleTests {
    /// The scan starts on first use, in the background: unknown (false)
    /// at first, then the answer.
    @Test func checkStartsInBackground() throws {
        let dir = TestPaths.fixtures.appendingPathComponent("models/synthetic-int4")
        let arch = try ModelArchitecture.load(contentsOf: dir.appendingPathComponent("config.json"))
        guard let layer = arch.layers.first(where: { $0.ffn?.isMoE == true }), case .moe(let spec) = layer.ffn else {
            Issue.record("no MoE layer"); return
        }
        let ctx = try MetalContext()
        let mw = ModelWeights(store: try WeightStore(directory: dir), device: ctx.device)
        let w = try MoEWeights(weights: mw,
                               layer: layer.index, spec: spec, hidden: arch.hiddenSize, quantization: arch.quantization)
        #expect(!w.halfExactScalesOrStartCheck())
        // The scan runs at utility QoS: alone it takes ~20 ms, but under the
        // whole parallel suite it waited 7-13 s for a thread (measured).
        let deadline = Date().addingTimeInterval(60)
        while !w.halfExactScales && Date() < deadline { usleep(1000) }
        #expect(w.halfExactScales && w.halfExactScalesOrStartCheck())
    }

    /// The condition holds exactly where it should: for every BF16 pattern
    /// it accepts, q * s is exact in half for every int4 q; boundary
    /// patterns are refused.
    @Test func acceptedScalesAreExactInHalf() {
        var accepted = 0
        for bits in 0...UInt16.max {
            let ok = [bits].withUnsafeBufferPointer { ExpertMatrix.scalesExactInHalf($0) }
            guard ok else { continue }
            accepted += 1
            let s = Float(bitPattern: UInt32(bits) << 16)
            for q in -8...7 {
                let v = Float(q) * s
                #expect(Float(Float16(v)) == v, "scale bits \(String(bits, radix: 16)), q \(q)")
            }
        }
        #expect(accepted == 2 * (30 * 128) + 2)   // 30 exponents x 128 mantissas, both signs, and +-0
        func ok(_ b: UInt16) -> Bool { [b].withUnsafeBufferPointer { ExpertMatrix.scalesExactInHalf($0) } }
        #expect(ok(0x3700) && ok(0x45FF) && ok(0x8000) && ok(0xC5FF))   // 2^-17, 8160, -0, -8160
        #expect(!ok(0x36FF) && !ok(0x4600) && !ok(0x0001) && !ok(0x7F80) && !ok(0x7FC0))   // below, 8192, subnormal, inf, nan
        // One bad scale among good ones refuses the whole matrix.
        let good = [UInt16](repeating: 0x3C00, count: 99)
        #expect(good.withUnsafeBufferPointer { ExpertMatrix.scalesExactInHalf($0) })
        #expect(!(good + [0x0001]).withUnsafeBufferPointer { ExpertMatrix.scalesExactInHalf($0) })
    }
}

