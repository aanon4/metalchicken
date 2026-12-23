import Foundation
import Metal
import Testing
@testable import MetalChicken

/// Device description and kernel tuning (Device/).
@Suite struct DeviceInfoTests {
    static func info(_ name: String, maxThreads: Int = 1024) -> DeviceInfo {
        DeviceInfo(name: name, architecture: "test", gpuCores: 10, families: ["apple7"], maxThreadgroupMemory: 32768,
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
                             (#"{"numerics": {"linearKernels": "tensor"}}"#, "unknown kernel family"),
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
        #expect(!invalid { $0.performance.expertTileRows = 64 })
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
        // And the defaults when nothing is said.
        let plain = try MetalChicken.Model(directory: TestPaths.syntheticModel, context: MetalContext(tuning: .defaults))
        #expect(plain.ops.linearKernels == .fast && plain.attention.kernels == .fast && plain.moe?.expertKernels == .fast)
    }

    /// The expert tile shape (EMM_ROWS x EMM_K, compiled per context) does not
    /// change a bit of the batched expert results: the evidence for listing
    /// it under `performance`.
    @Test(arguments: GPUOpsTests.models)
    func expertTileShapesAreBitIdentical(_ model: ReferenceHarnessTests.Model) throws {
        try #require(model.available, "model weights not downloaded")
        let arch = try ModelArchitecture.load(contentsOf: model.weights.appendingPathComponent("config.json"))
        guard let layer = arch.layers.first(where: \.ffn.isMoE), case .moe(let spec) = layer.ffn else { return }
        let x = BatchedExpertTests.input(70, arch.hiddenSize, seed: 5)
        var results: [String: [UInt32]] = [:]
        for rows in [16, 32, 64] {
            for k in [8, 16, 32] {
                var t = KernelTuning.defaults
                t.performance.expertTileRows = rows
                t.performance.expertTileK = k
                let ctx = try MetalContext(tuning: t), ops = Ops(context: ctx)
                let weights = ModelWeights(store: try WeightStore(directory: model.weights), device: ctx.device)
                let moe = try MoEFFN(spec: spec, hidden: arch.hiddenSize, tuning: t)
                let w = try MoEWeights(weights: weights, layer: layer.index, spec: spec, hidden: arch.hiddenSize,
                                       quantization: arch.quantization)
                let out = try BatchedExpertTests.run(moe, w, ctx: ctx, ops: ops, x: x, tokens: 70, kernels: .fast,
                                                     batchMin: 16)
                results["\(rows)x\(k)"] = out.map(\.bitPattern)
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
