import Foundation
import Testing
@testable import MetalChicken

/// JSON recipes (Config/Recipe.swift, Recipes/*.json).
@Suite struct RecipeTests {
    static let goldens = TestPaths.fixtures.appendingPathComponent("architectures")

    /// Each folder of Fixtures/architectures holds a config.json (plus
    /// generation_config.json when the model has one) and the description
    /// the Swift family adapters gave for it before the recipes replaced
    /// them: the recipes must keep giving exactly that.
    @Test func recipesGiveTheRecordedDescriptions() throws {
        let dirs = try FileManager.default.contentsOfDirectory(at: Self.goldens, includingPropertiesForKeys: nil)
            .filter { $0.hasDirectoryPath }.sorted { $0.path < $1.path }
        #expect(dirs.count >= 80)
        var types: Set<String> = []
        for dir in dirs {
            let want = try ModelArchitecture.fromJSON(Data(contentsOf: dir.appendingPathComponent("architecture.json")))
            do {
                let got = try ModelArchitecture.load(directory: dir)
                if got != want {
                    Issue.record("\(dir.lastPathComponent): recipe differs\n\(Self.diff(try want.jsonData(), try got.jsonData()))")
                }
                types.insert(got.modelType)
            } catch {
                Issue.record("\(dir.lastPathComponent): \(error)")
            }
        }
        // Every model type a recipe reads has a recorded description.
        let book = try RecipeBook.bundled.get()
        #expect(Set(book.recipes.flatMap(\.modelTypes)).subtracting(types).isEmpty)
    }

    /// The lines of two pretty-printed JSON texts that differ.
    static func diff(_ a: Data, _ b: Data) -> String {
        let x = String(decoding: a, as: UTF8.self).split(separator: "\n")
        let y = String(decoding: b, as: UTF8.self).split(separator: "\n")
        var out: [String] = []
        for i in 0..<max(x.count, y.count) where (i < x.count ? x[i] : "") != (i < y.count ? y[i] : "") {
            out.append("  line \(i): want \(i < x.count ? x[i] : "-") | got \(i < y.count ? y[i] : "-")")
            if out.count > 12 { break }
        }
        return out.joined(separator: "\n")
    }

    @Test func bookIsConsistent() throws {
        let book = try RecipeBook.bundled.get()
        for r in book.recipes where !r.modelTypes.isEmpty {
            #expect(!r.family.isEmpty, "\(r.name)")
            #expect(book.recipe(modelType: r.modelTypes[0])?.name == r.name)
        }
        #expect(ModelArchitecture.supportedFamilies.contains { $0.name == "DeepSeek-V2" && $0.modelTypes == ["deepseek_v2"] })
        #expect(ModelArchitecture.supportedFamilies.flatMap(\.modelTypes).count == 29)
    }

    @Test func unknownModelTypeIsUnsupported() throws {
        let config = Data(#"{"model_type": "no_such_model", "hidden_size": 8}"#.utf8)
        #expect(throws: ConfigError.self) { try ModelArchitecture.parse(json: config) }
    }

    // MARK: - The evaluator, on small recipes

    /// A recipe from inline files (the first is the one evaluated).
    static func recipe(_ files: [(String, String)]) throws -> Recipe {
        var parsed: [String: Recipe.File] = [:]
        for (name, text) in files { parsed[name] = try Recipe.File(name: name, json: Data(text.utf8)) }
        return try Recipe(parsed[files[0].0]!, files: parsed)
    }

    /// `expr` evaluated as let "x" of a recipe with `lets`, over `config`.
    static func eval(_ expr: String, lets: String = "", config: [String: Any] = [:]) throws -> RValue {
        let r = try recipe([("t", #"{"recipe": 1, "let": {"x": \#(expr)\#(lets.isEmpty ? "" : ", " + lets)}}"#)])
        return try RecipeEvaluator(recipe: r, root: config, outer: nil, wrapperModelType: nil).value(named: "x")
    }

    @Test func operations() throws {
        let c: [String: Any] = ["a": 3, "f": 0.5, "s": "full", "l": [1, 2], "o": ["k": 7], "n": NSNull()]
        #expect(try Self.eval("\"@a\"", config: c) == .num(3))
        #expect(try Self.eval("\"@o.k\"", config: c) == .num(7))
        #expect(try Self.eval("\"@missing\"", config: c) == .null)
        #expect(try Self.eval(#"{"$config": ["missing", "a"], "type": "int"}"#, config: c) == .num(3))
        #expect(try Self.eval(#"{"$config": "f", "type": "int", "default": 9}"#, config: c) == .num(9))
        #expect(try Self.eval(#"{"$config": "n", "type": "int", "default": 9}"#, config: c) == .num(9))
        #expect(throws: ConfigError.self) { try Self.eval(#"{"$config": "missing", "required": true}"#, config: c) }
        #expect(try Self.eval(#"{"$has": "n"}"#, config: c) == .bool(true))
        #expect(try Self.eval(#"{"$add": [1, "@a", {"$mul": [2, 4]}]}"#, config: c) == .num(12))
        #expect(try Self.eval(#"{"$floor": {"$div": [7, 2]}}"#) == .num(3))
        #expect(try Self.eval(#"{"$mod": [7, 3]}"#) == .num(1))
        #expect(try Self.eval(#"{"$if": {"$gt": ["@a", 2]}, "then": "big"}"#, config: c) == .str("big"))
        #expect(try Self.eval(#"{"$if": false, "then": 1}"#) == .null)
        #expect(try Self.eval(#"{"$switch": "@s", "cases": {"full": 1, "sliding": 2}}"#, config: c) == .num(1))
        #expect(throws: ConfigError.self) {
            try Self.eval(#"{"$switch": "other", "cases": {"full": 1}, "unsupported": "kind"}"#)
        }
        // Cases by name: only the chosen case is evaluated.
        #expect(try Self.eval(#"{"$switch": "a", "cases": "$cs"}"#,
                              lets: #""cs": {"a": 1, "b": {"$bad": "never"}}"#) == .num(1))
        #expect(try Self.eval(#"{"$map": {"$range": 3}, "as": "i", "to": {"$mul": ["$i", "$k"]}}"#,
                              lets: #""k": 10"#) == .list([.num(0), .num(10), .num(20)]))
        #expect(try Self.eval(#"{"$map": {"$chars": "M*"}, "as": "c", "to": "$c"}"#) == .list([.str("M"), .str("*")]))
        #expect(try Self.eval(#"{"$at": ["@l", 1]}"#, config: c) == .num(2))
        #expect(try Self.eval(#"{"$at": ["@missing", 1]}"#, config: c) == .null)
        #expect(try Self.eval(#"{"$list": "@a"}"#, config: c) == .list([.num(3)]))
        #expect(try Self.eval(#"{"$list": "@missing"}"#, config: c) == .list([]))
        #expect(try Self.eval(#"{"$first": [null, "@missing", 4]}"#, config: c) == .num(4))
        #expect(try Self.eval(#"{"$nullIf": [1, 1]}"#) == .null)
        #expect(try Self.eval(#"{"$concat": ["a ", 3, "/", 1.5]}"#) == .str("a 3/1.5"))
        #expect(try Self.eval(#"{"$get": [{"p": {"q": 2}}, "p.q"]}"#) == .num(2))
        #expect(try Self.eval(#"{"$and": [false, {"$bad": "never"}]}"#) == .bool(false))
        #expect(try Self.eval(#""$$literal""#) == .str("$literal"))
        #expect(try Self.eval(#""@@literal""#) == .str("@literal"))
        #expect(try Self.eval(#"{"$float": 0.1}"#) == .num(Double(Float(0.1))))
        #expect(throws: ConfigError.self) { try Self.eval(#"{"$require": false, "field": "f"}"#) }
        #expect(throws: ConfigError.self) { try Self.eval(#"{"$unsupported": "thing"}"#) }
    }

    @Test func recipeMistakesAreRecipeErrors() throws {
        #expect(throws: RecipeError.self) { try Self.eval(#"{"$nope": 1}"#) }
        #expect(throws: RecipeError.self) { try Self.eval(#""$undefined""#) }
        #expect(throws: RecipeError.self) { try Self.eval(#""$y""#, lets: #""y": "$x""#) }          // cycle
        #expect(throws: RecipeError.self) { try Self.eval(#"{"$add": ["text"]}"#) }
        #expect(throws: RecipeError.self) { try Recipe.File(name: "t", json: Data(#"{"recipe": 1, "lets": {}}"#.utf8)) }
        #expect(throws: RecipeError.self) { try Recipe.File(name: "t", json: Data(#"{"recipe": 2}"#.utf8)) }
        #expect(throws: RecipeError.self) { try Self.recipe([("t", #"{"recipe": 1, "extends": "u"}"#)]) }
        #expect(throws: RecipeError.self) {
            try Self.recipe([("t", #"{"recipe": 1, "extends": "u"}"#), ("u", #"{"recipe": 1, "extends": "t"}"#)])
        }
    }

    /// Options: expressions over the config, inherited by key, strict.
    @Test func options() throws {
        func options(_ o: String, parent: String = "{}", config: [String: Any] = ["n": 2, "top": 6]) throws -> [ModelOption] {
            try Self.recipe([("child", #"{"recipe": 1, "extends": "base", "options": \#(o)}"#),
                             ("base", #"{"recipe": 1, "let": {"n": "@n"}, "options": \#(parent)}"#)])
                .options(root: config, outer: nil, wrapperModelType: nil)
        }
        let n = #""n": {"title": "N", "type": "int", "min": 1, "max": {"$add": ["@top", 1]}, "default": "$n"}"#
        let all = try options(#"{\#(n), "b": {"title": "B", "description": "d", "type": "bool", "default": false}, "gone": null}"#,
                              parent: #"{"c": {"title": "C", "type": "choice", "values": ["x", "y"], "default": "y"}, "gone": 1}"#)
        #expect(all == [
            ModelOption(id: "b", title: "B", description: "d", kind: .bool, defaultValue: .bool(false)),
            ModelOption(id: "c", title: "C", description: nil, kind: .choice(["x", "y"]), defaultValue: .text("y")),
            ModelOption(id: "n", title: "N", description: nil, kind: .int(min: 1, max: 7), defaultValue: .int(2)),
        ])
        #expect(try JSONDecoder().decode([ModelOption].self, from: JSONEncoder().encode(all)) == all)
        #expect(all[1].accepts(.text("x")) && !all[1].accepts(.text("z")) && !all[0].accepts(.int(1)) && !all[2].accepts(.int(8)))
        for bad in [#"{"type": "bool", "default": true}"#, #"{"title": "A", "type": "float", "default": 1}"#,
                    #"{"title": "A", "type": "int", "min": 1, "default": 1}"#, #"{"title": "A", "type": "int", "min": 1, "max": 2, "default": 3}"#,
                    #"{"title": "A", "type": "choice", "values": [1], "default": "1"}"#, #"{"title": "A", "type": "bool"}"#,
                    #"{"title": "A", "type": "bool", "default": true, "extra": 1}"#] {
            #expect(throws: RecipeError.self, "\(bad)") { try options(#"{"a": \#(bad)}"#) }
        }
    }

    /// Every recorded config's options can be read, and each value they
    /// allow (an int's ends) gives a description.
    @Test func recordedOptionsRead() throws {
        var found: Set<String> = []
        for dir in try FileManager.default.contentsOfDirectory(at: Self.goldens, includingPropertiesForKeys: nil) where dir.hasDirectoryPath {
            for o in try ModelArchitecture.options(directory: dir) {
                found.insert(o.id)
                let values: [ModelOption.Value] = switch o.kind {
                case .bool: [.bool(false), .bool(true)]
                case .int(let lo, let hi): [.int(lo), .int(hi)]
                case .choice(let c): c.map { .text($0) }
                }
                let read = try values.map { try ModelArchitecture.load(directory: dir, options: [o.id: $0]) }
                #expect(read[0] != read.last, "\(dir.lastPathComponent): \(o.id) changes nothing")
                #expect(throws: ConfigError.self) { try ModelArchitecture.load(directory: dir, options: ["nothing": .int(1)]) }
            }
        }
        #expect(found == ["n_recurrent_loops"])
    }

    /// Lets and checks replaced by name (a null check removed), architecture
    /// objects merged, and a child's value seen by its parent's templates.
    @Test func extendsMerges() throws {
        let r = try Self.recipe([
            ("child", #"""
                {"recipe": 1, "extends": ["base", "mixin"], "family": "F", "modelTypes": ["m"],
                 "let": {"width": 4}, "checks": {"no": null}, "architecture": {"names": {"mlp": "ffn"}}}
                """#),
            ("base", #"""
                {"recipe": 1, "family": "B", "modelTypes": ["b"],
                 "let": {"width": 2, "doubled": {"$mul": ["$width", 2]}},
                 "checks": {"no": {"$bad": "x"}, "ok": true},
                 "architecture": {"names": {"embed": "tok"}, "v": "$doubled"}}
                """#),
            ("mixin", #"{"recipe": 1, "let": {"extra": 1}}"#),
        ])
        #expect(r.family == "F" && r.modelTypes == ["m"])
        #expect(r.checks.keys.sorted() == ["ok"])
        #expect(r.architecture.members?["names"] == RValue.obj(["embed": .str("tok"), "mlp": .str("ffn")]))
        let e = RecipeEvaluator(recipe: r, root: [:], outer: nil, wrapperModelType: nil)
        #expect(try e.value(named: "doubled") == .num(8))
        #expect(try e.value(named: "extra") == .num(1))
        // family is inherited, modelTypes are not.
        let s = try Self.recipe([("s", #"{"recipe": 1, "extends": "base"}"#),
                                 ("base", #"{"recipe": 1, "family": "B", "modelTypes": ["b"]}"#)])
        #expect(s.family == "B" && s.modelTypes.isEmpty)
    }

    /// Refusals come out as the same errors the adapters gave: the reason
    /// is a ConfigError, not a recipe mistake.
    @Test func refusalsAreConfigErrors() throws {
        let base = try JSONSerialization.jsonObject(with: Data(contentsOf: Self.goldens
            .appendingPathComponent("synthetic-llama/config.json"))) as! [String: Any]
        func parse(_ change: (inout [String: Any]) -> Void) throws {
            var c = base; change(&c)
            _ = try ModelArchitecture.parse(json: JSONSerialization.data(withJSONObject: c))
        }
        try parse { _ in }
        #expect(throws: ConfigError.self) { try parse { $0["num_key_value_heads"] = 3 } }
        #expect(throws: ConfigError.self) { try parse { $0["hidden_act"] = "tanh" } }
        #expect(throws: ConfigError.self) { try parse { $0["rope_parameters"] = ["rope_type": "dynamic", "factor": 2, "rope_theta": 10000] } }
        #expect(throws: ConfigError.self) { try parse { $0.removeValue(forKey: "hidden_size") } }
    }
}
