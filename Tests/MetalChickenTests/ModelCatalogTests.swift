import Foundation
import Testing
@testable import MetalChicken

/// The model catalog over a fake Hugging Face hub cache (snapshots of
/// symlinks into blobs, as huggingface_hub writes them) and a converted
/// models folder: supported entries, each reason for refusing one, names
/// and resolution.
@Suite struct ModelCatalogTests {
    final class Tree {
        let root = PrefixCacheTests.tempDir()
        var hub: URL { root.appendingPathComponent("hub") }
        var models: URL { root.appendingPathComponent("Models") }
        let fm = FileManager.default
        deinit { try? FileManager.default.removeItem(at: root) }

        func write(_ text: String, _ url: URL) throws {
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(text.utf8).write(to: url)
        }

        /// A hub snapshot: files from a fixture model (config, weights) as
        /// symlinks into blobs, plus extra files.
        @discardableResult
        func snapshot(_ repo: String, rev: String, main: Bool = true, fixture: String? = nil,
                      files: [String: String] = [:], tokenizer: Bool = true) throws -> URL {
            let dir = hub.appendingPathComponent("models--" + repo.replacingOccurrences(of: "/", with: "--"))
            let snap = dir.appendingPathComponent("snapshots/\(rev)")
            try fm.createDirectory(at: snap, withIntermediateDirectories: true)
            try fm.createDirectory(at: dir.appendingPathComponent("blobs"), withIntermediateDirectories: true)
            if main { try write(rev, dir.appendingPathComponent("refs/main")) }
            var all = files
            if tokenizer { all["tokenizer.json"] = "{}" }
            if let f = fixture {
                let src = TestPaths.fixtures.appendingPathComponent("models/\(f)")
                for name in try fm.contentsOfDirectory(atPath: src.path) {
                    let blob = dir.appendingPathComponent("blobs/\(UUID().uuidString)")
                    try fm.copyItem(at: src.appendingPathComponent(name), to: blob)
                    try fm.createSymbolicLink(atPath: snap.appendingPathComponent(name).path,
                                              withDestinationPath: "../../blobs/\(blob.lastPathComponent)")
                }
            }
            for (name, text) in all {
                let blob = dir.appendingPathComponent("blobs/\(UUID().uuidString)")
                try write(text, blob)
                try fm.createSymbolicLink(atPath: snap.appendingPathComponent(name).path,
                                          withDestinationPath: "../../blobs/\(blob.lastPathComponent)")
            }
            return snap
        }

        /// A converted model folder (copies of a fixture).
        @discardableResult
        func converted(_ path: String, fixture: String, info: ModelCatalog.ConvertedInfo? = nil) throws -> URL {
            let dir = models.appendingPathComponent(path)
            try fm.createDirectory(at: dir.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: TestPaths.fixtures.appendingPathComponent("models/\(fixture)"), to: dir)
            try write("{}", dir.appendingPathComponent("tokenizer.json"))
            if let info {
                try JSONEncoder().encode(info).write(to: dir.appendingPathComponent(ModelCatalog.convertedInfoFile))
            }
            return dir
        }

        func catalog(budget: Int = 64 << 30) -> ModelCatalog {
            ModelCatalog(huggingFaceCache: hub, modelsDirectories: [models], gpuBudget: budget)
        }
    }

    @Test func supportedEntriesAndReasons() throws {
        let t = Tree()
        try t.snapshot("test/mla", rev: "aaa111", fixture: "synthetic-mla")
        try t.snapshot("test/mla", rev: "old999", main: false, fixture: "synthetic-mla")
        try t.snapshot("tii/falcon-like", rev: "bbb", files: ["config.json": #"{"model_type": "falcon"}"#, "model.safetensors": "x"])
        var fp8 = try JSONSerialization.jsonObject(with: Data(contentsOf: TestPaths.fixtures
            .appendingPathComponent("models/synthetic-mla/config.json"))) as! [String: Any]
        fp8["quantization_config"] = ["quant_method": "fp8"]
        try t.snapshot("test/fp8", rev: "ccc", files: [
            "config.json": String(decoding: try JSONSerialization.data(withJSONObject: fp8), as: UTF8.self),
            "model.safetensors": "x"])
        try t.snapshot("test/partial", rev: "ddd", fixture: "synthetic-mla", files: [
            "model.safetensors.index.json": #"{"weight_map": {"a": "model.safetensors", "b": "model-00002.safetensors"}}"#])
        try t.snapshot("test/notok", rev: "eee", fixture: "synthetic-mla", tokenizer: false)
        try t.snapshot("test/tokenizer-only", rev: "fff", files: ["tokenizer_config.json": "{}"])
        try t.converted("qwen4/int4", fixture: "synthetic-qwen4-int4",
                        info: .init(source: "Qwen/Qwen4-35B-A3B", revision: "c93e56b8"))
        try t.converted("plain-mla", fixture: "synthetic-mla")

        let c = t.catalog()
        func entry(_ id: String) -> ModelCatalog.Entry? { c.entries.first { $0.id == id } }
        #expect(c.entries.count == 8, "\(c.entries.map(\.id))")        // tokenizer-only repo skipped
        let mla = try #require(entry("test/mla@aaa111"))
        #expect(mla.support == .supported && mla.isMain && mla.source == .huggingFace)
        #expect(mla.format == "BF16" && mla.modelType == "deepseek_v3" && mla.gpuBytes == mla.diskBytes && mla.diskBytes > 0)
        #expect(entry("test/mla@old999")?.isMain == false)
        #expect(entry("tii/falcon-like@bbb")?.support.reason?.contains("model family 'falcon' is not supported yet") == true)
        #expect(entry("test/fp8@ccc")?.support.reason?.contains("fp8") == true)
        #expect(entry("test/partial@ddd")?.support.reason == "download incomplete: 1 of 2 weight files missing")
        #expect(entry("test/notok@eee")?.support.reason?.contains("no tokenizer") == true)
        let q = try #require(c.entries.first { $0.source == .converted && $0.name == "Qwen/Qwen4-35B-A3B" })
        #expect(q.support == .supported && q.format == "int4" && q.revision == "c93e56b8" && q.modelType == "qwen4_moe_text")
        #expect(c.entries.contains { $0.source == .converted && $0.name == "plain-mla" && $0.support == .supported })
    }

    /// Too large for the GPU budget; CPU-side n-gram files do not count.
    @Test func gpuBudgetAndCPUTables() throws {
        let t = Tree()
        let dir = try t.converted("mla", fixture: "synthetic-mla")
        let weights = try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent("model.safetensors").path)[.size] as! NSNumber
        try t.write(#"{"weight_map": {"a": "model.safetensors", "t": "ngram-00001.safetensors"}}"#,
                    dir.appendingPathComponent("model.safetensors.index.json"))
        try t.write(String(repeating: "z", count: 5000), dir.appendingPathComponent("ngram-00001.safetensors"))
        let e = try #require(t.catalog().entries.first)
        #expect(e.diskBytes == weights.intValue + 5000 && e.gpuBytes == weights.intValue)
        let small = try #require(t.catalog(budget: ModelCatalog.sessionReserve + weights.intValue - 1).entries.first)
        #expect(small.support.reason?.hasPrefix("needs about") == true)
        let fits = try #require(t.catalog(budget: ModelCatalog.sessionReserve + weights.intValue).entries.first)
        #expect(fits.support == .supported)
    }

    @Test func resolveNames() throws {
        let t = Tree()
        try t.snapshot("Qwen/Qwen4-35B-A3B", rev: "c93e56b8", fixture: "synthetic-qwen4")
        try t.snapshot("test/mla", rev: "aaa", main: false, fixture: "synthetic-mla")
        try t.snapshot("test/mla", rev: "bbb", fixture: "synthetic-mla")
        try t.converted("qwen4/int4", fixture: "synthetic-qwen4-int4", info: .init(source: "Qwen/Qwen4-35B-A3B"))
        let c = t.catalog()
        // A repo name: the converted model before the hub download.
        #expect(c.resolve("Qwen/Qwen4-35B-A3B")?.source == .converted)
        // Of hub revisions, main.
        #expect(c.resolve("test/mla")?.revision == "bbb")
        #expect(c.resolve("test/mla@aaa")?.revision == "aaa")
        #expect(c.resolve("qwen4/int4")?.source == .converted)
        // Without metalchicken.json: named by the path under the models folder.
        try t.converted("moon/int4", fixture: "synthetic-int4")
        #expect(t.catalog().entries.contains { $0.name == "moon/int4" && $0.source == .converted })
        #expect(c.resolve("nothing/here") == nil)
        // A missing cache or folder is just empty.
        let none = ModelCatalog(huggingFaceCache: t.root.appendingPathComponent("absent"),
                                modelsDirectories: [t.root.appendingPathComponent("also-absent")], gpuBudget: 1 << 30)
        #expect(none.entries.isEmpty)
    }
}
