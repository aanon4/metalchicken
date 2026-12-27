import Foundation
import Testing
@testable import MetalChicken

/// The architecture description's JSON form (Config/ArchitectureJSON.swift).
@Suite struct ArchitectureJSONTests {
    /// Every model directory here: the committed fixtures, our models
    /// folder (Models/), converted models and the Hugging Face cache.
    static func modelDirectories() -> [URL] {
        let fm = FileManager.default
        func configs(under root: URL, depth: Int) -> [URL] {
            guard depth >= 0, let items = try? fm.contentsOfDirectory(at: root, includingPropertiesForKeys: nil) else { return [] }
            var out: [URL] = []
            for d in items {
                if fm.fileExists(atPath: d.appendingPathComponent("config.json").path) { out.append(d) }
                out += configs(under: d, depth: depth - 1)
            }
            return out
        }
        var dirs = configs(under: TestPaths.fixtures.appendingPathComponent("models"), depth: 0)
        dirs += configs(under: TestPaths.models, depth: 1)
        dirs += TestPaths.hubSnapshots
        dirs += ModelCatalog(gpuBudget: 1 << 40).entries.flatMap(\.copies).map(\.directory)
        var seen = Set<String>()
        return dirs.filter { seen.insert($0.resolvingSymlinksInPath().path).inserted }
    }

    /// Every architecture we can read survives JSON unchanged, and its JSON
    /// is stable (encode, decode, encode gives the same bytes).
    /// Every architecture we can read: model directories, and the config
    /// fixtures (Fixtures/configs: real models' config.json alone).
    static func architectures() -> [(String, ModelArchitecture)] {
        let configs = (try? FileManager.default.contentsOfDirectory(
            at: TestPaths.fixtures.appendingPathComponent("configs"), includingPropertiesForKeys: nil)) ?? []
        return modelDirectories().compactMap { d in (try? ModelArchitecture.load(directory: d)).map { (d.path, $0) } }
            + configs.compactMap { f in (try? ModelArchitecture.load(contentsOf: f)).map { (f.path, $0) } }
    }

    @Test func everyModelRoundTrips() throws {
        var checked: [String] = []
        for (dir, arch) in Self.architectures() {
            let json = try arch.jsonData()
            let back = try ModelArchitecture.fromJSON(json)
            #expect(back == arch, "\(dir)")
            #expect(try back.jsonData() == json, "\(dir): stable")
            checked.append(arch.modelType)
        }
        let fixtures = try FileManager.default.contentsOfDirectory(atPath: TestPaths.fixtures.appendingPathComponent("models").path)
        #expect(checked.count >= fixtures.count)
        // Every family's switches are exercised.
        #expect(Set(ModelArchitecture.supportedFamilies.flatMap(\.modelTypes)).subtracting(checked)
                    .isEmpty, "model types without a local model or config fixture")
    }

    /// The smallest document: every key left out takes its default.
    static let minimal = """
    {"format": 1, "family": "test", "modelType": "llama", "vocabSize": 100, "hiddenSize": 64,
     "maxPositionEmbeddings": 128, "norm": {"eps": 1e-5}, "rope": {"theta": 10000, "dim": 16},
     "layers": [{"mixer": {"attention": {"numHeads": 4, "numKVHeads": 2, "headDim": 16, "softmaxScale": 0.25,
                                         "rope": {"theta": 10000, "dim": 16}}},
                 "ffn": {"dense": {"intermediateSize": 128}}}]}
    """

    @Test func defaults() throws {
        let a = try ModelArchitecture.fromJSON(Data(Self.minimal.utf8))
        #expect(a.names == .standard && a.activation == .silu && a.gatedFFN && !a.tieWordEmbeddings)
        #expect(a.norm == NormSpec(eps: 1e-5) && a.residual == .single && a.eosTokenIDs.isEmpty)
        guard case .attention(let att) = a.layers[0].mixer else { Issue.record("not attention"); return }
        #expect(!att.qkNorm && !att.sinks && att.slidingWindow == nil && att.rope?.kind == .standard)
        #expect(a.layers[0].index == 0 && a.layers[0].isClassic)
    }

    /// Unknown keys anywhere, a wrong format, an unknown case: refused.
    @Test(arguments: [
        ("\"norm\": {\"eps\": 1e-5}", "\"norm\": {\"eps\": 1e-5, \"epsilon\": 1}"),
        ("\"headDim\": 16,", "\"headDim\": 16, \"qkNorms\": true,"),
        ("\"format\": 1", "\"format\": 2"),
        ("{\"dense\": {\"intermediateSize\": 128}}", "{\"sparse\": {\"intermediateSize\": 128}}"),
        ("\"family\": \"test\",", "\"family\": \"test\", \"names\": {\"embedTokens\": \"x\"},"),
        ("\"rope\": {\"theta\": 10000, \"dim\": 16}}}", "\"rope\": {\"theta\": 10000, \"dim\": 16, \"scaling\": {\"ntk\": {}}}}}"),
    ])
    func refusesUnknown(_ change: (String, String)) throws {
        let text = Self.minimal.replacingOccurrences(of: change.0, with: change.1)
        #expect(text != Self.minimal)
        #expect(throws: (any Error).self) { try ModelArchitecture.fromJSON(Data(text.utf8)) }
    }
}
