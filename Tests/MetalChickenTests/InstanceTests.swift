import Foundation
import Testing
@testable import MetalChicken

/// Model instance files (Config/Instance.swift, Instances/*.json) and user
/// recipe folders.
@Suite struct InstanceTests {
    static let llamaConfig = TestPaths.fixtures.appendingPathComponent("architectures/synthetic-llama/config.json")
    static let revision = String(repeating: "ab12", count: 10)

    static func temp() throws -> URL {
        let d = FileManager.default.temporaryDirectory.appendingPathComponent("instances-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: d, withIntermediateDirectories: true)
        return d
    }

    /// A hub-cache-shaped snapshot of the synthetic Llama config (model_type
    /// replaced if given).
    static func hubSnapshot(in root: URL, repo: String = "Org/Model", modelType: String? = nil) throws -> URL {
        let dir = root.appendingPathComponent("models--" + repo.replacingOccurrences(of: "/", with: "--"))
            .appendingPathComponent("snapshots/\(revision)")
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        var c = try JSONSerialization.jsonObject(with: Data(contentsOf: llamaConfig)) as! [String: Any]
        if let modelType { c["model_type"] = modelType }
        try JSONSerialization.data(withJSONObject: c).write(to: dir.appendingPathComponent("config.json"))
        return dir
    }

    static func book(_ files: [String: String]) throws -> InstanceBook {
        let d = try temp()
        for (name, text) in files { try Data(text.utf8).write(to: d.appendingPathComponent("\(name).json")) }
        return try InstanceBook(directories: [d])
    }

    @Test func bundledInstancesAreConsistent() throws {
        let book = try InstanceBook.bundled.get()
        let recipes = try RecipeBook.bundled.get()
        #expect(book.instances.count >= 21)
        for i in book.instances {
            #expect(recipes.recipe(named: i.recipe) != nil, "\(i.name): recipe \(i.recipe)")
            #expect(!i.verified.isEmpty, "\(i.name): bundled instances record what they were checked against")
            #expect(i.license != nil, "\(i.name)")
        }
    }

    /// Every model here that matches an instance is read through it (and,
    /// with no overrides or config values, exactly as by its model_type).
    @Test func localModelsMatchTheirInstances() throws {
        let book = try InstanceBook.bundled.get()
        let none = try InstanceBook(directories: [])
        var matched: [String] = []
        for dir in ArchitectureJSONTests.modelDirectories() {
            guard let i = book.instance(for: dir) else { continue }
            matched.append(i.name)
            // The recipe it names is the one that claims its model_type.
            let config = try ModelArchitecture.configParts(Data(contentsOf: dir.appendingPathComponent("config.json")))
            let type = try #require(config.root["model_type"] as? String)
            #expect(try RecipeBook.bundled.get().recipe(modelType: type)?.name == i.recipe, "\(i.name): \(type)")
            let via = try ModelArchitecture.load(directory: dir, instances: book)
            if !i.hasOverrides, i.config.isEmpty { #expect(via == (try ModelArchitecture.load(directory: dir, instances: none)), "\(i.name)") }
        }
        print("INSTANCES matched here: \(Set(matched).sorted())")
    }

    @Test func sourcesOfFolders() throws {
        let root = try Self.temp()
        let snap = try Self.hubSnapshot(in: root, repo: "Some-Org/Name--With-Dashes")
        #expect(ModelSource.of(directory: snap) == ModelSource(repo: "Some-Org/Name/With-Dashes", revision: Self.revision))
        let converted = root.appendingPathComponent("converted")
        try FileManager.default.createDirectory(at: converted, withIntermediateDirectories: true)
        #expect(ModelSource.of(directory: converted) == nil)
        try Data(#"{"source": "Org/Model", "revision": "\#(Self.revision)", "format": "int4"}"#.utf8)
            .write(to: converted.appendingPathComponent("metalchicken.json"))
        #expect(ModelSource.of(directory: converted) == ModelSource(repo: "Org/Model", revision: Self.revision))
    }

    /// Overrides change this model only; a named recipe reads a model_type
    /// no recipe claims; other revisions are not matched.
    @Test func overridesAndNamedRecipes() throws {
        let root = try Self.temp()
        let snap = try Self.hubSnapshot(in: root)
        let plain = try ModelArchitecture.load(directory: snap, instances: InstanceBook(directories: []))
        let book = try Self.book(["model": #"""
            {"instance": 1, "repo": "org/model", "revision": "\#(Self.revision)", "recipe": "llama", "formats": {"bf16": {}}, "license": "MIT",
             "overrides": {"let": {"eps": 0.001}, "architecture": {"names": {"mlp": "ffn"}}}}
            """#])
        let a = try ModelArchitecture.load(directory: snap, instances: book)
        #expect(a.norm.eps == 0.001 && plain.norm.eps != 0.001)
        #expect(a.names.mlp == "ffn" && plain.names.mlp == "mlp")
        #expect(a.layers.count == plain.layers.count && a.vocabSize == plain.vocabSize)

        // Another revision of the repo: no instance.
        #expect(book.instance(repo: "Org/Model", revision: String(repeating: "0", count: 40)) == nil)

        // A model_type without a recipe, read by the one the instance names.
        let other = try Self.temp()
        let renamed = try Self.hubSnapshot(in: other, modelType: "my_llama")
        #expect(throws: ConfigError.self) { try ModelArchitecture.load(directory: renamed, instances: InstanceBook(directories: [])) }
        let named = try Self.book(["model": #"""
            {"instance": 1, "repo": "Org/Model", "revision": "\#(Self.revision)", "recipe": "llama", "formats": {"bf16": {}}}
            """#])
        let r = try ModelArchitecture.load(directory: renamed, instances: named)
        #expect(r.modelType == "my_llama" && r.family == plain.family && r.layers == plain.layers)
    }

    /// `config` values are merged over config.json before the recipe reads
    /// it (what transformers' class resolves and the file leaves out).
    @Test func configValues() throws {
        let root = try Self.temp()
        let snap = try Self.hubSnapshot(in: root)
        let plain = try ModelArchitecture.load(directory: snap, instances: InstanceBook(directories: []))
        let book = try Self.book(["model": #"""
            {"instance": 1, "repo": "Org/Model", "revision": "\#(Self.revision)", "recipe": "llama", "formats": {"bf16": {}},
             "config": {"rms_norm_eps": 0.002, "tie_word_embeddings": true}}
            """#])
        let a = try ModelArchitecture.load(directory: snap, instances: book)
        #expect(a.norm.eps == 0.002 && plain.norm.eps != 0.002)
        #expect(a.tieWordEmbeddings && !plain.tieWordEmbeddings)
        #expect(a.layers.count == plain.layers.count)
        #expect(throws: InstanceError.self) {
            try ModelInstance(name: "x", json: Data(#"{"instance": 1, "repo": "a/b", "revision": "\#(Self.revision)", "recipe": "llama", "formats": {"bf16": {}}, "config": 3}"#.utf8))
        }
    }

    @Test func malformedInstancesAreRefused() throws {
        let rev = Self.revision
        let bad = [
            #"{"instance": 2, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}}"#,
            #"{"instance": 1, "repo": "ab", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "main", "recipe": "llama", "formats": {"bf16": {}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}, "verifed": []}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}, "overrides": {"lets": {}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}, "verified": [{"format": "bf16"}]}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}, "gated": "yes"}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)"}"#,
            #"{"instance": 1, "repo": "a/b""#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama"}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"fp8": {}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {"head": true}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4": {"heads": true}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4": {"head": 1}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}, "verified": [{"format": "int4", "against": "x"}]}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}, "fetch": "x"}"#,
            // int4 variants: lower case letters, digits and "-"; no two alike; options only for int4.
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4-": {}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4": {}}, "thinking": [{"name": "Normal"}]}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4": {}}, "thinking": [{"name": "A", "set": {"x": 1}}, {"name": "B", "set": {"x": 2}}]}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4": {}}, "thinking": [{"name": "A"}, {"name": "B"}]}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4": {}}, "thinking": [{"name": "A"}, {"name": "A", "set": {"x": 1}}]}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4": {}}, "thinking": [{"name": "A"}, {"name": "B", "set": {"x": [1]}}]}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4-Big": {}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4x": {}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16-x": {}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4": {}, "int4-same": {}}}"#,
            #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4-a": {"head": true}, "int4-b": {"head": true}}}"#,
        ]
        let variants = #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"int4": {}, "int4-all-2": {"linears": true}, "int4-fit": {"linears": true, "fitted": true}}}"#
        #expect(try Self.book(["v": variants]).instances.first?.formats.keys.sorted() == ["int4", "int4-all-2", "int4-fit"])
        let made = try #require(try Self.book(["v": variants]).instances.first)
        #expect(made.formats["int4-fit"] == ConversionOptions(linears: true, fitted: true))
        #expect(made.formatName(recorded: "int4", int4: "experts+linears+fitted") == "int4-fit")
        #expect(made.formatName(recorded: "int4", int4: "experts+linears") == "int4-all-2")
        for text in bad { #expect(throws: InstanceError.self, "\(text)") { try Self.book(["x": text]) } }
        // One instance per repo and revision.
        let one = #"{"instance": 1, "repo": "a/b", "revision": "\#(rev)", "recipe": "llama", "formats": {"bf16": {}}}"#
        #expect(throws: InstanceError.self) { try Self.book(["x": one, "y": one.replacingOccurrences(of: "a/b", with: "A/B")]) }
        // A recipe that does not exist is the instance's mistake.
        let root = try Self.temp()
        let snap = try Self.hubSnapshot(in: root)
        let missing = try Self.book(["m": #"{"instance": 1, "repo": "Org/Model", "revision": "\#(rev)", "recipe": "nope", "formats": {"bf16": {}}}"#])
        #expect(throws: InstanceError.self) { try ModelArchitecture.load(directory: snap, instances: missing) }
    }

    /// A user folder adds recipes (extending the library's), never replaces one.
    @Test func userRecipes() throws {
        let library = try RecipeBook.bundled.get()
        let user = try Self.temp()
        try Data(#"{"recipe": 1, "extends": "llama", "modelTypes": ["my_llama"]}"#.utf8)
            .write(to: user.appendingPathComponent("my_llama.json"))
        let recipesDir = RecipeBook.bundledDirectory
        let book = try RecipeBook(directories: [recipesDir, user])
        var c = try JSONSerialization.jsonObject(with: Data(contentsOf: Self.llamaConfig)) as! [String: Any]
        let base = try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: c), recipes: library)
        c["model_type"] = "my_llama"
        let mine = try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: c), recipes: book)
        #expect(mine.modelType == "my_llama" && mine.family == base.family && mine.layers == base.layers)

        try Data(#"{"recipe": 1, "family": "X", "modelTypes": ["llama"]}"#.utf8).write(to: user.appendingPathComponent("llama.json"))
        #expect(throws: RecipeError.self) { try RecipeBook(directories: [recipesDir, user]) }
    }
}
