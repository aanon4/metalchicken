import Foundation
import Testing
@testable import MetalChicken

/// Locations of test data.
extension MetalContext {
    /// This Mac's kernels at float32 accuracy (`numerics.tensorHalves` 2), as
    /// comparisons with transformers need; `MetalContext()` may round activations.
    /// With 1, in 16 bits whatever this Mac's tuning says (8: Int8ActivationTests, Int8AttentionTests, Int8HyperTests).
    static func accurate(tensorHalves: Int = 2) throws -> MetalContext {
        var t = KernelTuning.builtIn(for: try MetalContext().info)
        t.numerics.tensorHalves = tensorHalves
        (t.numerics.activationBits, t.numerics.attentionBits, t.numerics.hyperBits) = (16, 16, 16)
        t.numerics.linearCodesMB = 0
        return try MetalContext(tuning: t)
    }
}

enum TestPaths {
    /// Bundled fixtures (committed, small).
    static var fixtures: URL {
        Bundle.module.url(forResource: "Fixtures", withExtension: nil)!
    }
    static func config(_ name: String) -> URL {
        fixtures.appendingPathComponent("configs/\(name).json")
    }
    static func reference(_ name: String) -> URL {
        fixtures.appendingPathComponent("reference/\(name)")
    }
    static var syntheticModel: URL { fixtures.appendingPathComponent("models/synthetic-mla") }

    /// The repository (for files outside the test bundle, e.g. tools/).
    static var root: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
    }

    /// Downloaded models (git-ignored): $METALCHICKEN_MODELS or <repo>/Models.
    static var models: URL {
        if let env = ProcessInfo.processInfo.environment["METALCHICKEN_MODELS"] {
            return URL(fileURLWithPath: env)
        }
        return root.appendingPathComponent("Models")
    }
    static var tinyModel: URL { models.appendingPathComponent("tinydeepseekv3-3m/hf") }

    /// A real checkpoint "org/name@revision" on this Mac: its instance's
    /// published-float copy in the models folder (`metalchicken get NAME`;
    /// bf16, else f32), else nil (the test skips).
    static func checkpoint(_ id: String) -> URL? {
        let parts = id.split(separator: "@", maxSplits: 1).map(String.init)
        guard parts.count == 2 else { return nil }
        let book = (try? InstanceBook.standard()) ?? (try! InstanceBook(directories: []))
        guard let inst = book.instance(repo: parts[0], revision: parts[1]) else { return nil }
        let entry = ModelCatalog(instances: book, gpuBudget: Int.max / 2).entries.first { $0.id == inst.name }
        return (entry?.copy(format: "bf16") ?? entry?.copy(format: "f32"))?.directory
    }

    static var hasTinyModel: Bool {
        FileManager.default.fileExists(atPath: tinyModel.appendingPathComponent("model.safetensors").path)
    }
    /// Moonlight-16B-A3B with int4 experts (tools/fetch_models.sh moonlight).
    static var moonlightInt4: URL { models.appendingPathComponent("moonlight-16b-a3b/int4") }
    /// tools/reference/moonlight_reference.py output.
    static var moonlightReference: URL { models.appendingPathComponent("moonlight-16b-a3b/reference") }
    static var hasMoonlightInt4: Bool {
        FileManager.default.fileExists(atPath: moonlightInt4.appendingPathComponent("model.safetensors.index.json").path)
    }
    /// Qwen4-35B-A3B converted (tools/fetch_models.sh qwen4).
    static var qwen4Int4: URL { models.appendingPathComponent("qwen4-35b-a3b/int4") }
    /// tools/reference/qwen4_reference.py output.
    static var qwen4Reference: URL { models.appendingPathComponent("qwen4-35b-a3b/reference") }
    static var hasQwen4Int4: Bool {
        FileManager.default.fileExists(atPath: qwen4Int4.appendingPathComponent("model.safetensors.index.json").path)
    }
}

/// A reference run produced by tools/reference/make_fixtures.py.
struct ReferenceFixture {
    let name: String
    let manifest: [String: Any]
    let tensors: SafeTensorsFile

    init(_ name: String) throws { try self.init(name: name, directory: TestPaths.reference(name)) }

    init(name: String, directory dir: URL) throws {
        self.name = name
        let data = try Data(contentsOf: dir.appendingPathComponent("manifest.json"))
        self.manifest = try JSONSerialization.jsonObject(with: data) as! [String: Any]
        self.tensors = try SafeTensorsFile(url: dir.appendingPathComponent("forward.safetensors"))
    }

    var inputIDs: [Int] { (manifest["input_ids"] as! [NSNumber]).map(\.intValue) }
    func double(_ key: String) -> Double { (manifest[key] as! NSNumber).doubleValue }

    /// A captured activation as row-major [rows, cols].
    func activation(_ name: String) throws -> (rows: Int, cols: Int, values: [Float]) {
        let info = try tensors.info(name)
        let cols = info.shape.last ?? 1
        return (info.elementCount / max(cols, 1), cols, try tensors.floats(name))
    }
}

/// Element-wise comparison with combined absolute/relative tolerance:
/// |a - e| <= atol + rtol * |e|. Reports the worst element on failure.
struct Comparison: CustomStringConvertible {
    let count: Int
    let maxAbsError: Float
    let maxRelError: Float
    let worstIndex: Int
    let failures: Int

    var passed: Bool { failures == 0 }
    var description: String {
        "n=\(count) maxAbs=\(maxAbsError) maxRel=\(maxRelError) worst@\(worstIndex) failures=\(failures)"
    }

    init(_ actual: [Float], _ expected: [Float], atol: Float = 1e-5, rtol: Float = 1e-4) {
        precondition(actual.count == expected.count, "length \(actual.count) vs \(expected.count)")
        var maxAbs: Float = 0, maxRel: Float = 0, worst = 0, fails = 0
        var worstExcess: Float = -.infinity
        for i in actual.indices {
            let err = abs(actual[i] - expected[i])
            let limit = atol + rtol * abs(expected[i])
            if !(err <= limit) { fails += 1 }
            if err - limit > worstExcess { worstExcess = err - limit; worst = i }
            maxAbs = max(maxAbs, err)
            maxRel = max(maxRel, err / max(abs(expected[i]), 1e-12))
        }
        count = actual.count; maxAbsError = maxAbs; maxRelError = maxRel
        worstIndex = worst; failures = fails
    }
}

func expectClose(_ actual: [Float], _ expected: [Float], atol: Float = 1e-5, rtol: Float = 1e-4,
                 _ what: String, sourceLocation: SourceLocation = #_sourceLocation) {
    let c = Comparison(actual, expected, atol: atol, rtol: rtol)
    #expect(c.passed, "\(what): \(c)", sourceLocation: sourceLocation)
}

// MARK: - Plain CPU references (deliberately naive; used only in tests)

/// y[r, o] = sum_i x[r, i] * w[o, i]  (PyTorch Linear layout: w is [out, in]).
func linear(_ x: [Float], rows: Int, inDim: Int, _ w: [Float], outDim: Int) -> [Float] {
    var y = [Float](repeating: 0, count: rows * outDim)
    for r in 0..<rows {
        for o in 0..<outDim {
            var acc: Double = 0
            for i in 0..<inDim { acc += Double(x[r * inDim + i]) * Double(w[o * inDim + i]) }
            y[r * outDim + o] = Float(acc)
        }
    }
    return y
}

/// RMSNorm over each row: w * x / sqrt(mean(x^2) + eps), computed in float32 like transformers.
func rmsNorm(_ x: [Float], rows: Int, dim: Int, _ w: [Float], eps: Float) -> [Float] {
    var y = x
    for r in 0..<rows {
        var ss: Float = 0
        for i in 0..<dim { ss += x[r * dim + i] * x[r * dim + i] }
        let inv = 1 / (ss / Float(dim) + eps).squareRoot()
        for i in 0..<dim { y[r * dim + i] = w[i] * (x[r * dim + i] * inv) }
    }
    return y
}
