import Foundation
import Testing
@testable import MetalChicken

/// JSON recipes (Config/Recipe.swift, Recipes/*.json).
@Suite struct RecipeTests {
    static func book() throws -> RecipeBook { try RecipeBook.bundled.get() }

    /// Each config here read by its recipe and by the Swift adapter.
    static func bothWays() throws -> [(source: String, adapter: Result<ModelArchitecture, Error>,
                                       recipe: Result<ModelArchitecture, Error>?)] {
        let book = try book()
        var out: [(String, Result<ModelArchitecture, Error>, Result<ModelArchitecture, Error>?)] = []
        for dir in ArchitectureJSONTests.modelDirectories() {
            let config = try Data(contentsOf: dir.appendingPathComponent("config.json"))
            let type = (try? ModelArchitecture.configParts(config))?.root["model_type"] as? String
            let adapter = Result { try ModelArchitecture.load(directory: dir) }
            let recipe = type.flatMap(book.recipe(modelType:)) == nil ? nil
                : Result { try ModelArchitecture.load(directory: dir, recipes: book) }
            out.append((dir.path, adapter, recipe))
        }
        let configs = try FileManager.default.contentsOfDirectory(
            at: TestPaths.fixtures.appendingPathComponent("configs"), includingPropertiesForKeys: nil)
        for f in configs {
            let data = try Data(contentsOf: f)
            let type = (try? ModelArchitecture.configParts(data))?.root["model_type"] as? String
            out.append((f.path, Result { try ModelArchitecture.parse(json: data) },
                        type.flatMap(book.recipe(modelType:)) == nil ? nil : Result { try ModelArchitecture.parse(json: data, recipes: book) }))
        }
        return out
    }

    /// Wherever a recipe exists, it gives exactly the adapter's description
    /// (or fails where the adapter fails).
    @Test func recipesMatchAdapters() throws {
        var matched: Set<String> = [], missing: Set<String> = []
        for (source, adapter, recipe) in try Self.bothWays() {
            guard let recipe else {
                if case .success(let a) = adapter { missing.insert(a.modelType) }
                continue
            }
            switch (adapter, recipe) {
            case (.success(let a), .success(let r)):
                if a != r {
                    let aj = String(decoding: try a.jsonData(), as: UTF8.self)
                    let rj = String(decoding: try r.jsonData(), as: UTF8.self)
                    Issue.record("\(source): recipe differs\n\(Self.diff(aj, rj))")
                } else {
                    matched.insert(a.modelType)
                }
            case (.failure, .failure): break
            case (.success, .failure(let e)): Issue.record("\(source): recipe failed: \(e)")
            case (.failure(let e), .success): Issue.record("\(source): adapter failed (\(e)), recipe did not")
            }
        }
        print("RECIPES matched: \(matched.sorted()); no recipe yet: \(missing.sorted())")
    }

    /// The lines of two pretty-printed JSON texts that differ.
    static func diff(_ a: String, _ b: String) -> String {
        let x = a.split(separator: "\n"), y = b.split(separator: "\n")
        var out: [String] = []
        for i in 0..<max(x.count, y.count) where (i < x.count ? x[i] : "") != (i < y.count ? y[i] : "") {
            out.append("  line \(i): adapter \(i < x.count ? x[i] : "-") | recipe \(i < y.count ? y[i] : "-")")
            if out.count > 12 { break }
        }
        return out.joined(separator: "\n")
    }
}
