import Foundation
import Testing
@testable import MetalChicken

/// The model catalog: one entry per instance, its copies found in the
/// models folder by metalchicken.json (folders of no instance hidden,
/// partial fetches skipped, the fetcher's place preferred), each copy's
/// support and the reasons for refusing one, offered formats, resolution.
@Suite struct ModelCatalogTests {
    static let revA = String(repeating: "a1", count: 20), revB = String(repeating: "b2", count: 20)

    static func book(_ files: [String: String]) throws -> InstanceBook {
        let dir = PrefixCacheTests.tempDir()
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        for (name, text) in files { try Data(text.utf8).write(to: dir.appendingPathComponent("\(name).json")) }
        return try InstanceBook(directories: [dir])
    }

    static func instance(_ repo: String, _ rev: String, recipe: String, formats: String, verified: [String]) -> String {
        let v = verified.map { #"{"format": "\#($0)", "against": "test"}"# }.joined(separator: ", ")
        return #"{"instance": 1, "repo": "\#(repo)", "revision": "\#(rev)", "recipe": "\#(recipe)", "formats": \#(formats), "verified": [\#(v)]}"#
    }

    final class Tree {
        let root = PrefixCacheTests.tempDir()
        var models: URL { root.appendingPathComponent("Models") }
        let fm = FileManager.default
        deinit { try? FileManager.default.removeItem(at: root) }

        func write(_ text: String, _ url: URL) throws {
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data(text.utf8).write(to: url)
        }

        /// A model folder (copies of a fixture) with a metalchicken.json.
        @discardableResult
        func copy(_ path: String, fixture: String, info: ModelCatalog.ConvertedInfo?, tokenizer: Bool = true) throws -> URL {
            let dir = models.appendingPathComponent(path)
            try fm.createDirectory(at: dir.deletingLastPathComponent(), withIntermediateDirectories: true)
            try fm.copyItem(at: TestPaths.fixtures.appendingPathComponent("models/\(fixture)"), to: dir)
            if tokenizer { try write("{}", dir.appendingPathComponent("tokenizer.json")) }
            if let info { try JSONEncoder().encode(info).write(to: dir.appendingPathComponent(ModelCatalog.convertedInfoFile)) }
            return dir
        }

        func catalog(_ book: InstanceBook, budget: Int = 64 << 30) -> ModelCatalog {
            ModelCatalog(instances: book, modelsDirectories: [models], gpuBudget: budget)
        }
    }

    static func testBook() throws -> InstanceBook {
        try book([
            "mla": instance("test/mla", revA, recipe: "deepseek_v3", formats: #"{"bf16": {}, "int4": {}}"#, verified: ["bf16", "int4"]),
            "qwen4": instance("Qwen/Qwen4-35B-A3B", revB, recipe: "qwen4_moe_text", formats: #"{"int4": {}}"#, verified: ["int4"]),
            "fresh": instance("test/fresh", revA, recipe: "llama", formats: #"{"bf16": {}, "int4": {}}"#, verified: ["bf16"]),
        ])
    }

    @Test func entriesAreInstances() throws {
        let t = Tree()
        let book = try Self.testBook()
        try t.copy("mla/bf16", fixture: "synthetic-mla", info: .init(source: "test/mla", revision: Self.revA, format: "bf16"))
        try t.copy("mla/int4", fixture: "synthetic-int4", info: .init(source: "TEST/MLA", revision: Self.revA, format: "int4"))
        // An older conversion's folder, named its own way: found by its source.
        try t.copy("Qwen4-int4", fixture: "synthetic-qwen4-int4", info: .init(source: "Qwen/Qwen4-35B-A3B", revision: Self.revB, format: "int4"))
        // Not listed: no metalchicken.json, another revision, an unknown repo, a partial fetch.
        try t.copy("plain", fixture: "synthetic-mla", info: nil)
        try t.copy("other-rev", fixture: "synthetic-mla", info: .init(source: "test/mla", revision: Self.revB, format: "bf16"))
        try t.copy("unknown", fixture: "synthetic-mla", info: .init(source: "x/y", revision: Self.revA))
        try t.copy("fresh/int4.partial", fixture: "synthetic-llama", info: .init(source: "test/fresh", revision: Self.revA))

        let c = t.catalog(book)
        #expect(c.entries.map(\.id) == ["fresh", "mla", "qwen4"])
        let mla = try #require(c.entries.first { $0.id == "mla" })
        #expect(mla.copies.map(\.id) == ["mla:bf16", "mla:int4"])
        #expect(mla.copies.allSatisfy { $0.support == .supported && $0.verified && $0.gpuBytes > 0 && $0.gpuBytes == $0.diskBytes })
        #expect(mla.formats == ["bf16", "int4"] && mla.repo == "test/mla" && mla.recipe == "deepseek_v3")
        let q = try #require(c.entries.first { $0.id == "qwen4" }?.copies.first)
        #expect(q.id == "qwen4:int4" && q.support == .supported && q.directory.lastPathComponent == "Qwen4-int4")
        // No copy yet; only verified formats offered.
        let fresh = try #require(c.entries.first { $0.id == "fresh" })
        #expect(fresh.copies.isEmpty && fresh.formats == ["bf16"])
    }

    /// Two int4 formats of one instance ("int4", "int4-linears"): a copy is
    /// named by the instance format whose options give its recorded scope,
    /// wherever its folder is; a scope no format gives keeps "int4".
    @Test func int4VariantsByScope() throws {
        let t = Tree()
        let book = try Self.book(["q": Self.instance("test/q", Self.revA, recipe: "llama",
                                                     formats: #"{"int4": {}, "int4-linears": {"linears": true, "head": true}}"#,
                                                     verified: ["int4", "int4-linears"])])
        func info(_ scope: String) -> ModelCatalog.ConvertedInfo {
            .init(source: "test/q", revision: Self.revA, format: "int4", int4: scope)
        }
        try t.copy("q/int4", fixture: "synthetic-llama-int4", info: info("experts"))
        try t.copy("elsewhere", fixture: "synthetic-llama-int4", info: info("experts+linears+head"))
        let e = try #require(t.catalog(book).entries.first)
        #expect(e.formats == ["int4", "int4-linears"])
        #expect(e.copies.map(\.id) == ["q:int4", "q:int4-linears"] && e.copies.allSatisfy(\.verified))
        #expect(e.copy(format: "int4-linears")?.directory.lastPathComponent == "elsewhere")
        let i = try #require(book.instances.first)
        #expect(i.formatName(recorded: "int4", int4: "experts+linears") == "int4")
        #expect(i.formatName(recorded: "BF16", int4: nil) == "bf16")
        #expect(i.formats["int4-linears"] == ConversionOptions(linears: true, head: true))
    }

    /// Reasons a copy cannot run; the GPU budget (CPU-side n-gram files
    /// do not count); two copies of one format: the fetcher's place wins.
    @Test func supportAndDuplicates() throws {
        let t = Tree()
        let book = try Self.testBook()
        let info = ModelCatalog.ConvertedInfo(source: "test/mla", revision: Self.revA, format: "bf16")
        try t.copy("older-bf16", fixture: "synthetic-mla", info: info, tokenizer: false)
        let canonical = try t.copy("mla/bf16", fixture: "synthetic-mla", info: info)
        let copies = try #require(t.catalog(book).entries.first { $0.id == "mla" }?.copies)
        #expect(copies.count == 1 && copies[0].directory.standardizedFileURL == canonical.standardizedFileURL)
        // The other one alone: no tokenizer.
        try FileManager.default.removeItem(at: canonical)
        #expect(t.catalog(book).entries.first { $0.id == "mla" }?.copies.first?.support.reason?.contains("no tokenizer") == true)

        let dir = try t.copy("mla/int4", fixture: "synthetic-mla", info: .init(source: "test/mla", revision: Self.revA, format: "int4"))
        let weights = (try FileManager.default.attributesOfItem(atPath: dir.appendingPathComponent("model.safetensors").path)[.size] as! NSNumber).intValue
        try t.write(#"{"weight_map": {"a": "model.safetensors", "t": "ngram-00001.safetensors"}}"#,
                    dir.appendingPathComponent("model.safetensors.index.json"))
        try t.write(String(repeating: "z", count: 5000), dir.appendingPathComponent("ngram-00001.safetensors"))
        func int4(_ budget: Int) -> ModelCatalog.Copy? { t.catalog(book, budget: budget).resolve("mla:int4") }
        #expect(int4(64 << 30)?.diskBytes == weights + 5000 && int4(64 << 30)?.gpuBytes == weights)
        #expect(int4(ModelCatalog.sessionReserve + weights - 1)?.support.reason?.hasPrefix("needs about") == true)
        #expect(int4(ModelCatalog.sessionReserve + weights)?.support == .supported)
        try t.write(#"{"weight_map": {"a": "model.safetensors", "b": "model-00002.safetensors"}}"#,
                    dir.appendingPathComponent("model.safetensors.index.json"))
        #expect(int4(64 << 30)?.support.reason == "download incomplete: 1 of 2 weight files missing")
    }

    @Test func resolveNames() throws {
        let t = Tree()
        let book = try Self.testBook()
        let bf16 = try t.copy("mla/bf16", fixture: "synthetic-mla", info: .init(source: "test/mla", revision: Self.revA, format: "bf16"),
                              tokenizer: false)
        try t.copy("mla/int4", fixture: "synthetic-int4", info: .init(source: "test/mla", revision: Self.revA, format: "int4"))
        let c = t.catalog(book)
        #expect(c.resolve("mla:bf16")?.directory.standardizedFileURL == bf16.standardizedFileURL)
        // An instance's name: its first copy that runs here.
        #expect(c.resolve("mla")?.id == "mla:int4")
        #expect(c.resolve(bf16.path)?.id == "mla:bf16")
        #expect(c.resolve("mla:f32") == nil && c.resolve("nothing") == nil && c.resolve("fresh") == nil)
        // A missing folder is just no copies.
        #expect(ModelCatalog(instances: book, modelsDirectories: [t.root.appendingPathComponent("absent")], gpuBudget: 1 << 30)
            .entries.allSatisfy { $0.copies.isEmpty })
    }
}
